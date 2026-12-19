#pragma once

// The occupied neighbours of every occupied cell of a sparse grid, closest first.
//
// The phases of grid DBSCAN walk these short lists instead of every possible cell offset, empty or not.
// There are three ways to find them, and they produce the same lists:
//
//   * `table`   - a table over every cell of the padded grid, so a neighbour is a single read. Used
//                 while the grid is small enough (the 2-D case).
//   * `rows`    - a table over the rows of the grid plus a two-pointer sweep along the last axis,
//                 because the cells of a row are contiguous and sorted along that axis. Each occupied
//                 row looks at its neighbouring rows once instead of once per cell.
//   * `cursors` - one forward-only cursor per row offset over the sorted keys. No table, no hashing,
//                 still linear. Used when even the rows are too many.
//
// The strategy is chosen from the grid's size, or forced, which the tests need.

#include "ffcl/common/Parallel.hpp"

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/algorithms/Sorting.hpp"

#include "ffcl/datastruct/grid/CellStencil.hpp"
#include "ffcl/datastruct/grid/Constants.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace ffcl::datastruct::grid {

// What a cell adjacency needs from the grid it walks: the occupied cells, their rows and last-axis
// coordinates, the sample ranges of a cell, and the padded-grid geometry the stencil offsets are
// applied to.
template <typename Grid, typename = void>
struct is_cell_grid : std::false_type {};

template <typename Grid>
struct is_cell_grid<Grid,
                    std::void_t<typename Grid::CellType,
                                decltype(std::declval<const Grid&>().size()),
                                decltype(std::declval<const Grid&>().table_cells()),
                                decltype(std::declval<const Grid&>().n_rows()),
                                decltype(std::declval<const Grid&>().reach()),
                                decltype(std::declval<const Grid&>().gap_limit()),
                                decltype(std::declval<const Grid&>().dim()),
                                decltype(std::declval<const Grid&>().cell_key()),
                                decltype(std::declval<const Grid&>().cell_row()),
                                decltype(std::declval<const Grid&>().cell_last()),
                                decltype(std::declval<const Grid&>().cell_start()),
                                decltype(std::declval<const Grid&>().cell_items()),
                                decltype(std::declval<const Grid&>().cell_size(std::size_t{})),
                                decltype(std::declval<const Grid&>().last_axis_gap(std::uint32_t{}, std::uint32_t{}))>>
  : std::true_type {};

template <typename Grid>
inline constexpr bool is_cell_grid_v = is_cell_grid<Grid>::value;

template <typename Grid>
class CellAdjacency {
  public:
    using GridType = Grid;
    using CellType = typename GridType::CellType;

    static_assert(is_cell_grid_v<GridType>,
                  "GridType must provide CellType, size(), the cell arrays and the padded-grid geometry");
    static_assert(std::is_same_v<CellType, std::uint32_t>, "GridType must name its cell index type, 32 bits wide");

    enum class Strategy { automatic, table, rows, cursors };

    struct Options {
        Options& strategy(Strategy strategy) {
            strategy_ = strategy;
            return *this;
        }

        // Below this many samples the thread team costs more than the loop it splits.
        Options& min_parallel_samples(std::size_t min_parallel_samples) {
            min_parallel_samples_ = min_parallel_samples;
            return *this;
        }

        Strategy    strategy_             = Strategy::automatic;
        std::size_t min_parallel_samples_ = kMinParallelSamples;
    };

    static constexpr std::size_t kMaxTableCellCount = 1 << 16;
    static constexpr std::size_t kMaxTableRowCount  = 1 << 16;

    void build(const GridType& grid, const CellStencil& stencil, const Options& options = Options());

    // The strategy `automatic` picks for this grid.
    static auto choose(const GridType& grid) -> Strategy;

    auto neighbour_start() const -> const std::vector<std::size_t>&;

    auto neighbour_cells() const -> const std::vector<std::uint32_t>&;

    auto strategy() const -> Strategy;

  private:
    // One directed pair of neighbouring cells, collected before the lists are counted into place.
    struct CellPair {
        CellType cell_index;
        CellType neighbour_cell_index;
        // squared gap between the two cells, in units of squared cell widths: the sum over the axes of
        // max(0, |offset| - 1)^2
        std::uint32_t gap;
    };

    void build_table(const GridType& grid, const CellStencil& stencil);
    void build_rows(const GridType& grid, const CellStencil& stencil);
    void build_cursors(const GridType& grid, const CellStencil& stencil);

    void sweep_rows(const GridType&        grid,
                    const CellStencil&     stencil,
                    std::size_t            first_cell_index,
                    std::size_t            last_cell_index,
                    std::size_t            first_other_cell_index,
                    std::size_t            last_other_cell_index,
                    int                    row_gap,
                    bool                   same_row,
                    std::vector<CellPair>& pairs) const;

    // Run `body(index, pairs)` over [0, count) on several threads, then counting-sort the collected
    // pairs into the neighbour lists. Every index fills its own list, so the order the pairs arrive in
    // does not matter.
    template <typename Body>
    void collect_pairs(const GridType& grid,
                       std::size_t     count,
                       std::size_t     expected_pairs,
                       std::size_t     min_parallel_samples,
                       const Body&     body);

    void sort_pairs(const GridType& grid, std::vector<CellPair>& pairs);

    Strategy                   strategy_             = Strategy::automatic;
    std::size_t                min_parallel_samples_ = kMinParallelSamples;
    std::vector<std::size_t>   neighbour_start_;
    std::vector<std::uint32_t> neighbour_cells_;
};

template <typename Grid>
void CellAdjacency<Grid>::build(const GridType& grid, const CellStencil& stencil, const Options& options) {
    strategy_             = options.strategy_ == Strategy::automatic ? choose(grid) : options.strategy_;
    min_parallel_samples_ = options.min_parallel_samples_;

    switch (strategy_) {
    case Strategy::table:
        build_table(grid, stencil);
        break;
    case Strategy::rows:
        build_rows(grid, stencil);
        break;
    default:
        build_cursors(grid, stencil);
        break;
    }
}

template <typename Grid>
auto CellAdjacency<Grid>::choose(const GridType& grid) -> Strategy {
    if (grid.table_cells() <= kMaxTableCellCount) {
        return Strategy::table;
    }
    if (grid.n_rows() <= kMaxTableRowCount) {
        return Strategy::rows;
    }
    return Strategy::cursors;
}

template <typename Grid>
auto CellAdjacency<Grid>::neighbour_start() const -> const std::vector<std::size_t>& {
    return neighbour_start_;
}

template <typename Grid>
auto CellAdjacency<Grid>::neighbour_cells() const -> const std::vector<std::uint32_t>& {
    return neighbour_cells_;
}

template <typename Grid>
auto CellAdjacency<Grid>::strategy() const -> Strategy {
    return strategy_;
}

template <typename Grid>
void CellAdjacency<Grid>::build_table(const GridType& grid, const CellStencil& stencil) {
    const auto n_cells = grid.size();

    auto table = std::vector<CellType>(grid.table_cells(), GridType::kNoCell);
    for (std::size_t cell_index = 0; cell_index < n_cells; ++cell_index) {
        table[grid.cell_key()[cell_index]] = static_cast<CellType>(cell_index);
    }

    neighbour_start_.assign(n_cells + 1, 0);
    neighbour_cells_.resize(n_cells * stencil.offset_keys().size());

    std::size_t write_index = 0;
    for (std::size_t cell_index = 0; cell_index < n_cells; ++cell_index) {
        neighbour_start_[cell_index] = write_index;
        const auto base_key          = static_cast<std::ptrdiff_t>(grid.cell_key()[cell_index]);
        for (const auto offset_key : stencil.offset_keys()) {
            // Whether a neighbouring cell is occupied is close to a coin toss on a sparse grid, so the
            // append is branch-free.
            const auto neighbour_cell_index = table[static_cast<std::size_t>(base_key + offset_key)];
            neighbour_cells_[write_index]   = neighbour_cell_index;
            write_index += neighbour_cell_index != GridType::kNoCell ? 1 : 0;
        }
    }
    neighbour_start_[n_cells] = write_index;
    neighbour_cells_.resize(write_index);
}

template <typename Grid>
void CellAdjacency<Grid>::sweep_rows(const GridType&        grid,
                                     const CellStencil&     stencil,
                                     const std::size_t      first_cell_index,
                                     const std::size_t      last_cell_index,
                                     const std::size_t      first_other_cell_index,
                                     const std::size_t      last_other_cell_index,
                                     const int              row_gap,
                                     const bool             same_row,
                                     std::vector<CellPair>& pairs) const {
    // Both ranges are sorted along the last axis, so one forward pass pairs every cell of the first
    // range with the cells of the second one that are within reach.
    auto low  = first_other_cell_index;
    auto high = first_other_cell_index;

    for (auto cell_index = first_cell_index; cell_index < last_cell_index; ++cell_index) {
        const auto centre = static_cast<std::ptrdiff_t>(grid.cell_last()[cell_index]);
        const auto limit  = static_cast<std::ptrdiff_t>(grid.reach());

        while (low < last_other_cell_index && static_cast<std::ptrdiff_t>(grid.cell_last()[low]) < centre - limit) {
            ++low;
        }
        if (high < low) {
            high = low;
        }
        while (high < last_other_cell_index && static_cast<std::ptrdiff_t>(grid.cell_last()[high]) <= centre + limit) {
            ++high;
        }

        for (auto other_cell_index = low; other_cell_index < high; ++other_cell_index) {
            if (same_row && other_cell_index <= cell_index) {
                continue;
            }
            // A cell beyond the reach on the last axis is not a neighbour whatever the other axes say,
            // so the -1 of `last_axis_gap` has to be checked before the gaps are added up.
            const auto last_gap = grid.last_axis_gap(grid.cell_last()[cell_index], grid.cell_last()[other_cell_index]);
            if (last_gap < 0) {
                continue;
            }
            const auto gap = row_gap + last_gap;
            if (!stencil.reachable(gap)) {
                continue;
            }
            const auto neighbour_cell_index = static_cast<CellType>(other_cell_index);
            pairs.push_back({static_cast<CellType>(cell_index), neighbour_cell_index, static_cast<std::uint32_t>(gap)});
            if (same_row) {
                // a row is swept against itself, so the mirrored pair has to be added here
                pairs.push_back(
                    {neighbour_cell_index, static_cast<CellType>(cell_index), static_cast<std::uint32_t>(gap)});
            }
        }
    }
}

template <typename Grid>
template <typename Body>
void CellAdjacency<Grid>::collect_pairs(const GridType&   grid,
                                        const std::size_t count,
                                        const std::size_t expected_pairs,
                                        const std::size_t min_parallel_samples,
                                        const Body&       body) {
    static_assert(std::is_invocable_r_v<void, Body&, std::size_t, std::vector<CellPair>&>,
                  "Body must be callable as body(index, pairs)");
    common::ignore_parameters(min_parallel_samples);

    const auto n_threads = common::thread_count();

    auto thread_pairs = std::vector<std::vector<CellPair>>(n_threads);
    for (auto& pairs : thread_pairs) {
        pairs.reserve(expected_pairs / n_threads + 1);
    }

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 8) if (count >= n_threads && grid.size() >= min_parallel_samples)
#endif
    for (std::ptrdiff_t task_index = 0; task_index < static_cast<std::ptrdiff_t>(count); ++task_index) {
        auto& pairs = thread_pairs[common::thread_index()];
        body(task_index, pairs);
    }

    auto total = std::size_t{0};
    for (const auto& pairs : thread_pairs) {
        total += pairs.size();
    }

    auto pairs = std::vector<CellPair>{};
    pairs.reserve(total);
    for (auto& local : thread_pairs) {
        pairs.insert(pairs.end(), local.begin(), local.end());
    }
    sort_pairs(grid, pairs);
}

template <typename Grid>
void CellAdjacency<Grid>::build_rows(const GridType& grid, const CellStencil& stencil) {
    const auto n_cells = grid.size();

    auto row_start = std::vector<std::uint32_t>(grid.n_rows() + 1, 0);
    for (std::size_t cell_index = 0; cell_index < n_cells; ++cell_index) {
        ++row_start[grid.cell_row()[cell_index] + 1];
    }
    for (std::size_t row_index = 0; row_index < grid.n_rows(); ++row_index) {
        row_start[row_index + 1] += row_start[row_index];
    }

    // Only the occupied rows have cells to sweep, and on a sparse grid they are a small fraction of the
    // rows of the padded grid.
    auto occupied_rows = std::vector<std::uint32_t>{};
    occupied_rows.reserve(n_cells);
    for (std::size_t row_index = 0; row_index < grid.n_rows(); ++row_index) {
        if (row_start[row_index + 1] != row_start[row_index]) {
            occupied_rows.push_back(static_cast<std::uint32_t>(row_index));
        }
    }

    const auto& row_offset_keys = stencil.row_offset_keys();
    const auto& row_offset_gaps = stencil.row_offset_gaps();

    collect_pairs(grid,
                  occupied_rows.size(),
                  n_cells * stencil.offset_keys().size(),
                  min_parallel_samples_,
                  [&](const std::size_t task_index, std::vector<CellPair>& pairs) {
                      const auto row_index  = static_cast<std::size_t>(occupied_rows[task_index]);
                      const auto first_cell = static_cast<std::size_t>(row_start[row_index]);
                      const auto last_cell  = static_cast<std::size_t>(row_start[row_index + 1]);
                      // Each occupied row looks at its neighbouring rows once, instead of once per cell.
                      for (std::size_t offset_index = 0; offset_index < row_offset_keys.size(); ++offset_index) {
                          const auto target_row =
                              static_cast<std::ptrdiff_t>(row_index) + row_offset_keys[offset_index];
                          const auto first_other_cell = static_cast<std::size_t>(row_start[target_row]);
                          const auto last_other_cell  = static_cast<std::size_t>(row_start[target_row + 1]);
                          if (first_other_cell == last_other_cell) {
                              continue;
                          }
                          sweep_rows(grid,
                                     stencil,
                                     first_cell,
                                     last_cell,
                                     first_other_cell,
                                     last_other_cell,
                                     row_offset_gaps[offset_index],
                                     target_row == static_cast<std::ptrdiff_t>(row_index),
                                     pairs);
                      }
                  });
}

template <typename Grid>
void CellAdjacency<Grid>::build_cursors(const GridType& grid, const CellStencil& stencil) {
    const auto n_cells = grid.size();

    const auto& row_offset_keys = stencil.row_offset_keys();
    const auto& row_offset_gaps = stencil.row_offset_gaps();

    // One offset per task: the cursor of an offset only walks forward over the cells, so the offsets are
    // independent of each other.
    collect_pairs(
        grid,
        row_offset_keys.size(),
        n_cells * stencil.offset_keys().size(),
        min_parallel_samples_,
        [&](const std::size_t offset_index, std::vector<CellPair>& pairs) {
            const auto row_key_delta = row_offset_keys[offset_index];
            const auto row_gap       = row_offset_gaps[offset_index];

            if (row_key_delta == 0) {
                // The row against itself. The cells of a row are sorted along the last axis, so the first
                // cell beyond the reach ends the walk: every later one is further still.
                for (std::size_t cell_index = 0; cell_index < n_cells; ++cell_index) {
                    for (auto other_cell_index = cell_index + 1;
                         other_cell_index < n_cells && grid.cell_row()[other_cell_index] == grid.cell_row()[cell_index];
                         ++other_cell_index) {
                        const auto last_gap =
                            grid.last_axis_gap(grid.cell_last()[cell_index], grid.cell_last()[other_cell_index]);
                        if (last_gap < 0) {
                            break;
                        }
                        const auto gap = row_gap + last_gap;
                        if (!stencil.reachable(gap)) {
                            continue;
                        }
                        pairs.push_back({static_cast<CellType>(cell_index),
                                         static_cast<CellType>(other_cell_index),
                                         static_cast<std::uint32_t>(gap)});
                        pairs.push_back({static_cast<CellType>(other_cell_index),
                                         static_cast<CellType>(cell_index),
                                         static_cast<std::uint32_t>(gap)});
                    }
                }
                return;
            }

            // One forward-only cursor per row offset: the cells are walked in key order, so the
            // target row only ever moves forward, and within one target row so does the first cell
            // within reach on the last axis. The cursor skips the cells behind that reach and the
            // inner loop stops at the first cell past it, so a long row is swept once instead of once
            // per cell of the row facing it. It also stops at the end of the target row, otherwise a
            // cell at the end of a row would list cells from the start of the next one.
            const auto  reach  = static_cast<std::ptrdiff_t>(grid.reach());
            std::size_t cursor = 0;
            for (std::size_t cell_index = 0; cell_index < n_cells; ++cell_index) {
                const auto target_row = static_cast<std::ptrdiff_t>(grid.cell_row()[cell_index]) + row_key_delta;
                const auto centre     = static_cast<std::ptrdiff_t>(grid.cell_last()[cell_index]);
                while (cursor < n_cells && (static_cast<std::ptrdiff_t>(grid.cell_row()[cursor]) < target_row ||
                                            (static_cast<std::ptrdiff_t>(grid.cell_row()[cursor]) == target_row &&
                                             static_cast<std::ptrdiff_t>(grid.cell_last()[cursor]) < centre - reach))) {
                    ++cursor;
                }
                for (auto other_cell_index = cursor;
                     other_cell_index < n_cells &&
                     static_cast<std::ptrdiff_t>(grid.cell_row()[other_cell_index]) == target_row;
                     ++other_cell_index) {
                    const auto last_gap =
                        grid.last_axis_gap(grid.cell_last()[cell_index], grid.cell_last()[other_cell_index]);
                    if (last_gap < 0) {
                        break;
                    }
                    const auto gap = row_gap + last_gap;
                    if (!stencil.reachable(gap)) {
                        continue;
                    }
                    pairs.push_back({static_cast<CellType>(cell_index),
                                     static_cast<CellType>(other_cell_index),
                                     static_cast<std::uint32_t>(gap)});
                }
            }
        });
}

template <typename Grid>
void CellAdjacency<Grid>::sort_pairs(const GridType& grid, std::vector<CellPair>& pairs) {
    const auto n_cells = grid.size();
    const auto n_gaps  = static_cast<std::size_t>(grid.dim() * grid.reach() * grid.reach()) + 1;

    // Counting sort by cell and by gap: the lists come out closest first without a comparison sort.
    const auto gap_start = common::algorithms::counting_sort_by_key(
        n_cells * n_gaps,
        pairs,
        [n_gaps](const CellPair& pair) { return static_cast<std::size_t>(pair.cell_index) * n_gaps + pair.gap; },
        [](const CellPair& pair) { return pair.neighbour_cell_index; },
        neighbour_cells_);

    // The lists are indexed by cell, so the per-gap starts are collapsed to one start per cell.
    neighbour_start_.resize(n_cells + 1);
    for (std::size_t cell_index = 0; cell_index < n_cells; ++cell_index) {
        neighbour_start_[cell_index] = gap_start[cell_index * n_gaps];
    }
    neighbour_start_[n_cells] = gap_start[n_cells * n_gaps];
}

}  // namespace ffcl::datastruct::grid
