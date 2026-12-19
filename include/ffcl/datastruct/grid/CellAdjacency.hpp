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

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Parallel.hpp"

#include "ffcl/common/algorithms/Sorting.hpp"

#include "ffcl/datastruct/grid/CellStencil.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace ffcl::datastruct::grid {

// What the adjacency needs from a grid: the occupied cells, their keys and rows, and the padded extent.
template <typename T>
concept grid_cells = requires(const T& grid, std::size_t cell_index) {
    typename T::CellType;

    requires std::same_as<typename T::CellType, std::uint32_t>;

    {grid.size()}->std::convertible_to<std::size_t>;
    {grid.table_cells()}->std::convertible_to<std::size_t>;
    {grid.n_rows()}->std::convertible_to<std::size_t>;
    {grid.n_features()}->std::convertible_to<std::size_t>;
    {grid.reach()}->std::convertible_to<std::size_t>;
    {grid.cell_key()}->std::convertible_to<const std::vector<std::uint64_t>&>;
    {grid.cell_start()}->std::convertible_to<const std::vector<std::size_t>&>;
    {grid.cell_items()}->std::convertible_to<const std::vector<std::size_t>&>;
    {grid.sample_cell()}->std::convertible_to<const std::vector<std::size_t>&>;
    {grid.cell_size(cell_index)}->std::convertible_to<std::size_t>;
    {grid.squared_radius()}->std::convertible_to<double>;
    {grid.adjacency()};
    {grid.cell_row()}->std::convertible_to<const std::vector<std::uint32_t>&>;
    {grid.cell_last()}->std::convertible_to<const std::vector<std::uint32_t>&>;
    {grid.last_axis_gap(std::uint32_t{}, std::uint32_t{})}->std::convertible_to<int>;
    {T::kNoCell}->std::convertible_to<typename T::CellType>;
};

// How the neighbour lists are found. Chosen from the grid's size, or forced, which the tests need.
enum class AdjacencyStrategy { automatic, table, rows, cursors };

class CellAdjacency {
  public:
    using CellType = std::uint32_t;
    using Strategy = AdjacencyStrategy;

    struct Options {
        Options() = default;

        Options& strategy(AdjacencyStrategy strategy) {
            strategy_ = strategy;
            return *this;
        }

        AdjacencyStrategy strategy_ = AdjacencyStrategy::automatic;
    };

    static constexpr std::size_t kMaxTableCellCount = 1 << 16;
    static constexpr std::size_t kMaxTableRowCount  = 1 << 16;

    CellAdjacency() = default;

    auto set_options(const Options& options) -> CellAdjacency&;

    template <grid_cells Grid>
    void build(const Grid& grid, const CellStencil& stencil);

    template <grid_cells Grid>
    void build(const Grid& grid, const CellStencil& stencil, const Options& options);

    // The strategy `automatic` picks for this grid.
    template <grid_cells Grid>
    static auto choose(const Grid& grid) -> Strategy;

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

    template <grid_cells Grid>
    void build_table(const Grid& grid, const CellStencil& stencil);

    template <grid_cells Grid>
    void build_rows(const Grid& grid, const CellStencil& stencil);

    template <grid_cells Grid>
    void build_cursors(const Grid& grid, const CellStencil& stencil);

    template <grid_cells Grid>
    void sweep_rows(const Grid&            grid,
                    const CellStencil&     stencil,
                    std::size_t            begin,
                    std::size_t            end,
                    std::size_t            other_begin,
                    std::size_t            other_end,
                    int                    row_gap,
                    bool                   same_row,
                    std::vector<CellPair>& cell_pairs) const;

    // Run `body(index, cell_pairs)` over [0, count) on several threads, then counting-sort the collected
    // pairs into the neighbour lists. Every index fills its own list, so the order the pairs arrive in
    // does not matter.
    template <grid_cells Grid, typename Body>
    void collect_pairs(const Grid& grid, std::size_t count, std::size_t expected_pairs, const Body& body);

    template <grid_cells Grid>
    void sort_pairs(const Grid& grid, std::vector<CellPair>& cell_pairs);

    // Below this many samples the thread team costs more than the loop it splits.
    static constexpr std::size_t kMinParallelSamples = 1024;

    Strategy                   strategy_ = Strategy::automatic;
    std::vector<std::size_t>   neighbour_start_;
    std::vector<std::uint32_t> neighbour_cells_;
};

inline auto CellAdjacency::set_options(const Options& options) -> CellAdjacency& {
    strategy_ = options.strategy_;
    return *this;
}

template <grid_cells Grid>
void CellAdjacency::build(const Grid& grid, const CellStencil& stencil) {
    build(grid, stencil, Options{});
}

template <grid_cells Grid>
void CellAdjacency::build(const Grid& grid, const CellStencil& stencil, const Options& options) {
    strategy_ = options.strategy_ == Strategy::automatic ? choose(grid) : options.strategy_;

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

template <grid_cells Grid>
auto CellAdjacency::choose(const Grid& grid) -> Strategy {
    if (grid.table_cells() <= kMaxTableCellCount) {
        return Strategy::table;
    }
    if (grid.n_rows() <= kMaxTableRowCount) {
        return Strategy::rows;
    }
    return Strategy::cursors;
}

inline auto CellAdjacency::neighbour_start() const -> const std::vector<std::size_t>& {
    return neighbour_start_;
}

inline auto CellAdjacency::neighbour_cells() const -> const std::vector<std::uint32_t>& {
    return neighbour_cells_;
}

inline auto CellAdjacency::strategy() const -> Strategy {
    return strategy_;
}

template <grid_cells Grid>
void CellAdjacency::build_table(const Grid& grid, const CellStencil& stencil) {
    const auto n_cells = grid.size();

    auto table = std::vector<CellType>(grid.table_cells(), Grid::kNoCell);
    for (std::size_t cell_index = 0; cell_index < n_cells; ++cell_index) {
        table[grid.cell_key()[cell_index]] = static_cast<CellType>(cell_index);
    }

    neighbour_start_.assign(n_cells + 1, 0);
    neighbour_cells_.resize(n_cells * stencil.offset_keys().size());

    std::size_t write_index = 0;
    for (std::size_t cell_index = 0; cell_index < n_cells; ++cell_index) {
        neighbour_start_[cell_index] = write_index;
        const auto base              = static_cast<std::ptrdiff_t>(grid.cell_key()[cell_index]);
        for (const auto key_delta : stencil.offset_keys()) {
            // Whether a neighbouring cell is occupied is close to a coin toss on a sparse grid, so the
            // append is branch-free.
            const auto neighbour_cell_index = table[static_cast<std::size_t>(base + key_delta)];
            neighbour_cells_[write_index]   = neighbour_cell_index;
            write_index += neighbour_cell_index != Grid::kNoCell ? 1 : 0;
        }
    }
    neighbour_start_[n_cells] = write_index;
    neighbour_cells_.resize(write_index);
}

template <grid_cells Grid>
void CellAdjacency::sweep_rows(const Grid&            grid,
                               const CellStencil&     stencil,
                               const std::size_t      begin,
                               const std::size_t      end,
                               const std::size_t      other_begin,
                               const std::size_t      other_end,
                               const int              row_gap,
                               const bool             same_row,
                               std::vector<CellPair>& cell_pairs) const {
    // Both ranges are sorted along the last axis, so one forward pass pairs every cell of the first
    // range with the cells of the second one that are within reach.
    auto low_cell_index  = other_begin;
    auto high_cell_index = other_begin;

    for (auto cell_index = begin; cell_index < end; ++cell_index) {
        const auto centre = static_cast<std::ptrdiff_t>(grid.cell_last()[cell_index]);
        const auto limit  = static_cast<std::ptrdiff_t>(grid.reach());

        while (low_cell_index < other_end &&
               static_cast<std::ptrdiff_t>(grid.cell_last()[low_cell_index]) < centre - limit) {
            ++low_cell_index;
        }
        if (high_cell_index < low_cell_index) {
            high_cell_index = low_cell_index;
        }
        while (high_cell_index < other_end &&
               static_cast<std::ptrdiff_t>(grid.cell_last()[high_cell_index]) <= centre + limit) {
            ++high_cell_index;
        }

        for (auto other_cell_index = low_cell_index; other_cell_index < high_cell_index; ++other_cell_index) {
            if (same_row && other_cell_index <= cell_index) {
                continue;
            }
            // A cell beyond the reach on the last axis is not a neighbour whatever the other axes say,
            // so the -1 of `last_axis_gap` has to be checked before the gaps are added up.
            const auto last_axis_gap =
                grid.last_axis_gap(grid.cell_last()[cell_index], grid.cell_last()[other_cell_index]);
            if (last_axis_gap < 0) {
                continue;
            }
            const auto gap = row_gap + last_axis_gap;
            if (!stencil.reachable(gap)) {
                continue;
            }
            const auto neighbour_cell_index = static_cast<CellType>(other_cell_index);
            cell_pairs.push_back(
                {static_cast<CellType>(cell_index), neighbour_cell_index, static_cast<std::uint32_t>(gap)});
            if (same_row) {
                // a row is swept against itself, so the mirrored pair has to be added here
                cell_pairs.push_back(
                    {neighbour_cell_index, static_cast<CellType>(cell_index), static_cast<std::uint32_t>(gap)});
            }
        }
    }
}

template <grid_cells Grid, typename Body>
void CellAdjacency::collect_pairs(const Grid&       grid,
                                  const std::size_t count,
                                  const std::size_t expected_pairs,
                                  const Body&       body) {
    const auto n_threads = common::thread_count();

    auto thread_cell_pairs = std::vector<std::vector<CellPair>>(n_threads);
    for (auto& cell_pairs : thread_cell_pairs) {
        cell_pairs.reserve(expected_pairs / n_threads + 1);
    }

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 8) if (count >= n_threads && grid.size() >= kMinParallelSamples)
#endif
    // MSVC's OpenMP requires a signed loop variable (C3016).
    for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(count); ++index) {
        auto& cell_pairs = thread_cell_pairs[common::thread_index()];
        body(static_cast<std::size_t>(index), cell_pairs);
    }

    auto total_pairs = std::size_t{0};
    for (const auto& cell_pairs : thread_cell_pairs) {
        total_pairs += cell_pairs.size();
    }

    auto cell_pairs = std::vector<CellPair>{};
    cell_pairs.reserve(total_pairs);
    for (auto& local_cell_pairs : thread_cell_pairs) {
        cell_pairs.insert(cell_pairs.end(), local_cell_pairs.begin(), local_cell_pairs.end());
    }
    sort_pairs(grid, cell_pairs);
}

template <grid_cells Grid>
void CellAdjacency::build_rows(const Grid& grid, const CellStencil& stencil) {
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
                  [&](const std::size_t index, std::vector<CellPair>& cell_pairs) {
                      const auto row_index = static_cast<std::size_t>(occupied_rows[index]);
                      const auto begin     = static_cast<std::size_t>(row_start[row_index]);
                      const auto finish    = static_cast<std::size_t>(row_start[row_index + 1]);
                      // Each occupied row looks at its neighbouring rows once, instead of once per cell.
                      for (std::size_t offset_index = 0; offset_index < row_offset_keys.size(); ++offset_index) {
                          const auto target_row_index =
                              static_cast<std::ptrdiff_t>(row_index) + row_offset_keys[offset_index];
                          const auto other_begin = static_cast<std::size_t>(row_start[target_row_index]);
                          const auto other_end   = static_cast<std::size_t>(row_start[target_row_index + 1]);
                          if (other_begin == other_end) {
                              continue;
                          }
                          sweep_rows(grid,
                                     stencil,
                                     begin,
                                     finish,
                                     other_begin,
                                     other_end,
                                     row_offset_gaps[offset_index],
                                     target_row_index == static_cast<std::ptrdiff_t>(row_index),
                                     cell_pairs);
                      }
                  });
}

template <grid_cells Grid>
void CellAdjacency::build_cursors(const Grid& grid, const CellStencil& stencil) {
    const auto n_cells = grid.size();

    const auto& row_offset_keys = stencil.row_offset_keys();
    const auto& row_offset_gaps = stencil.row_offset_gaps();

    // One offset per task: the cursor of an offset only walks forward over the cells, so the offsets are
    // independent of each other.
    collect_pairs(
        grid,
        row_offset_keys.size(),
        n_cells * stencil.offset_keys().size(),
        [&](const std::size_t offset_index, std::vector<CellPair>& cell_pairs) {
            const auto row_key_delta = row_offset_keys[offset_index];
            const auto row_gap       = row_offset_gaps[offset_index];

            const auto reach = static_cast<std::ptrdiff_t>(grid.reach());
            const auto last  = [&grid](std::size_t cell_index) {
                return static_cast<std::ptrdiff_t>(grid.cell_last()[cell_index]);
            };
            const auto row = [&grid](std::size_t cell_index) {
                return static_cast<std::ptrdiff_t>(grid.cell_row()[cell_index]);
            };
            // The cells of a row are sorted along the last axis, so the cells of the target row within reach of
            // a cell are one run: it starts at the first cell not behind `centre - reach` and stops at the first
            // one past `centre + reach`. Walking further would cost the whole row per cell.
            if (row_key_delta == 0) {
                // the row against itself
                for (std::size_t cell_index = 0; cell_index < n_cells; ++cell_index) {
                    for (auto other_cell_index = cell_index + 1;
                         other_cell_index < n_cells && row(other_cell_index) == row(cell_index) &&
                         last(other_cell_index) <= last(cell_index) + reach;
                         ++other_cell_index) {
                        const auto last_axis_gap =
                            grid.last_axis_gap(grid.cell_last()[cell_index], grid.cell_last()[other_cell_index]);
                        if (last_axis_gap < 0) {
                            continue;
                        }
                        const auto gap = row_gap + last_axis_gap;
                        if (!stencil.reachable(gap)) {
                            continue;
                        }
                        cell_pairs.push_back({static_cast<CellType>(cell_index),
                                              static_cast<CellType>(other_cell_index),
                                              static_cast<std::uint32_t>(gap)});
                        cell_pairs.push_back({static_cast<CellType>(other_cell_index),
                                              static_cast<CellType>(cell_index),
                                              static_cast<std::uint32_t>(gap)});
                    }
                }
                return;
            }

            // One forward-only cursor per row offset: the cells are walked in key order, so the target row and,
            // within it, the start of the run within reach only ever move forward. The inner loop stops at the
            // end of the target row, otherwise a cell at the end of a row would list cells from the start of the
            // next one.
            std::size_t cursor = 0;
            for (std::size_t cell_index = 0; cell_index < n_cells; ++cell_index) {
                const auto target_row_index = row(cell_index) + row_key_delta;
                const auto centre           = last(cell_index);
                while (cursor < n_cells && (row(cursor) < target_row_index ||
                                            (row(cursor) == target_row_index && last(cursor) < centre - reach))) {
                    ++cursor;
                }
                for (auto other_cell_index = cursor;
                     other_cell_index < n_cells && row(other_cell_index) == target_row_index &&
                     last(other_cell_index) <= centre + reach;
                     ++other_cell_index) {
                    const auto last_axis_gap =
                        grid.last_axis_gap(grid.cell_last()[cell_index], grid.cell_last()[other_cell_index]);
                    if (last_axis_gap < 0) {
                        continue;
                    }
                    const auto gap = row_gap + last_axis_gap;
                    if (!stencil.reachable(gap)) {
                        continue;
                    }
                    cell_pairs.push_back({static_cast<CellType>(cell_index),
                                          static_cast<CellType>(other_cell_index),
                                          static_cast<std::uint32_t>(gap)});
                }
            }
        });
}

template <grid_cells Grid>
void CellAdjacency::sort_pairs(const Grid& grid, std::vector<CellPair>& cell_pairs) {
    const auto n_cells = grid.size();
    const auto n_gaps  = static_cast<std::size_t>(grid.n_features() * grid.reach() * grid.reach()) + 1;

    // Counting sort by cell and by gap: the lists come out closest first without a comparison sort.
    const auto gap_start = common::algorithms::counting_sort_by_key(
        n_cells * n_gaps,
        cell_pairs,
        [n_gaps](const CellPair& cell_pair) {
            return static_cast<std::size_t>(cell_pair.cell_index) * n_gaps + cell_pair.gap;
        },
        [](const CellPair& cell_pair) { return cell_pair.neighbour_cell_index; },
        neighbour_cells_);

    // The lists are indexed by cell, so the per-gap starts are collapsed to one start per cell.
    neighbour_start_.resize(n_cells + 1);
    for (std::size_t cell_index = 0; cell_index < n_cells; ++cell_index) {
        neighbour_start_[cell_index] = gap_start[cell_index * n_gaps];
    }
    neighbour_start_[n_cells] = gap_start[n_cells * n_gaps];
}

}  // namespace ffcl::datastruct::grid
