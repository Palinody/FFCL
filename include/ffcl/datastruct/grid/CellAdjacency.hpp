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

#include "ffcl/datastruct/grid/CellStencil.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace ffcl::datastruct::grid {

template <typename Grid>
class CellAdjacency {
  public:
    using CellType = typename Grid::CellType;

    enum class Strategy { automatic, table, rows, cursors };

    static constexpr std::size_t kMaxTableCellCount = 1 << 16;
    static constexpr std::size_t kMaxTableRowCount  = 1 << 16;

    // Below this many samples the thread team costs more than the loop it splits.
    static constexpr std::size_t kMinParallelSamples = 1024;

    void build(const Grid& grid, const CellStencil& stencil, Strategy strategy = Strategy::automatic) {
        switch (strategy == Strategy::automatic ? choose(grid) : strategy) {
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
        strategy_ = strategy == Strategy::automatic ? choose(grid) : strategy;
    }

    // The strategy `automatic` picks for this grid.
    static auto choose(const Grid& grid) -> Strategy {
        if (grid.table_cells() <= kMaxTableCellCount) {
            return Strategy::table;
        }
        if (grid.n_rows() <= kMaxTableRowCount) {
            return Strategy::rows;
        }
        return Strategy::cursors;
    }

    auto neighbour_start() const -> const std::vector<std::size_t>& {
        return neighbour_start_;
    }

    auto neighbour_cells() const -> const std::vector<std::uint32_t>& {
        return neighbour_cells_;
    }

    auto strategy() const -> Strategy {
        return strategy_;
    }

  private:
    // One directed pair of neighbouring cells, collected before the lists are counted into place.
    struct CellPair {
        CellType cell;
        CellType neighbour;
        // squared gap between the two cells, in units of squared cell widths: the sum over the axes of
        // max(0, |offset| - 1)^2
        std::uint32_t gap;
    };

    void build_table(const Grid& grid, const CellStencil& stencil);
    void build_rows(const Grid& grid, const CellStencil& stencil);
    void build_cursors(const Grid& grid, const CellStencil& stencil);

    void sweep_rows(const Grid&          grid,
                    const CellStencil&   stencil,
                    std::size_t          begin,
                    std::size_t          end,
                    std::size_t          other_begin,
                    std::size_t          other_end,
                    int                  row_gap,
                    bool                 same_row,
                    std::vector<CellPair>& pairs) const;

    // Run `body(index, pairs)` over [0, count) on several threads, then counting-sort the collected
    // pairs into the neighbour lists. Every index fills its own list, so the order the pairs arrive in
    // does not matter.
    template <typename Body>
    void collect_pairs(const Grid& grid, std::size_t count, std::size_t expected_pairs, const Body& body);

    void sort_pairs(const Grid& grid, std::vector<CellPair>& pairs);

    Strategy                   strategy_ = Strategy::automatic;
    std::vector<std::size_t>   neighbour_start_;
    std::vector<std::uint32_t> neighbour_cells_;
};

template <typename Grid>
void CellAdjacency<Grid>::build_table(const Grid& grid, const CellStencil& stencil) {
    const auto n_cells = grid.size();

    auto table = std::vector<CellType>(grid.table_cells(), Grid::kNoCell);
    for (std::size_t cell = 0; cell < n_cells; ++cell) {
        table[grid.cell_key()[cell]] = static_cast<CellType>(cell);
    }

    neighbour_start_.assign(n_cells + 1, 0);
    neighbour_cells_.resize(n_cells * stencil.offset_keys().size());

    std::size_t write = 0;
    for (std::size_t cell = 0; cell < n_cells; ++cell) {
        neighbour_start_[cell] = write;
        const auto base        = static_cast<std::ptrdiff_t>(grid.cell_key()[cell]);
        for (const auto delta : stencil.offset_keys()) {
            // Whether a neighbouring cell is occupied is close to a coin toss on a sparse grid, so the
            // append is branch-free.
            const auto neighbour    = table[static_cast<std::size_t>(base + delta)];
            neighbour_cells_[write] = neighbour;
            write += neighbour != Grid::kNoCell ? 1 : 0;
        }
    }
    neighbour_start_[n_cells] = write;
    neighbour_cells_.resize(write);
}

template <typename Grid>
void CellAdjacency<Grid>::sweep_rows(const Grid&            grid,
                                     const CellStencil&     stencil,
                                     const std::size_t      begin,
                                     const std::size_t      end,
                                     const std::size_t      other_begin,
                                     const std::size_t      other_end,
                                     const int              row_gap,
                                     const bool             same_row,
                                     std::vector<CellPair>& pairs) const {
    // Both ranges are sorted along the last axis, so one forward pass pairs every cell of the first
    // range with the cells of the second one that are within reach.
    auto low  = other_begin;
    auto high = other_begin;

    for (auto cell = begin; cell < end; ++cell) {
        const auto centre = static_cast<std::ptrdiff_t>(grid.cell_last()[cell]);
        const auto limit  = static_cast<std::ptrdiff_t>(grid.reach());

        while (low < other_end && static_cast<std::ptrdiff_t>(grid.cell_last()[low]) < centre - limit) {
            ++low;
        }
        if (high < low) {
            high = low;
        }
        while (high < other_end && static_cast<std::ptrdiff_t>(grid.cell_last()[high]) <= centre + limit) {
            ++high;
        }

        for (auto other = low; other < high; ++other) {
            if (same_row && other <= cell) {
                continue;
            }
            // A cell beyond the reach on the last axis is not a neighbour whatever the other axes say,
            // so the -1 of `last_axis_gap` has to be checked before the gaps are added up.
            const auto last_gap = grid.last_axis_gap(grid.cell_last()[cell], grid.cell_last()[other]);
            if (last_gap < 0) {
                continue;
            }
            const auto gap = row_gap + last_gap;
            if (!stencil.reachable(gap)) {
                continue;
            }
            const auto cell_index      = static_cast<CellType>(cell);
            const auto neighbour_index = static_cast<CellType>(other);
            pairs.push_back({cell_index, neighbour_index, static_cast<std::uint32_t>(gap)});
            if (same_row) {
                // a row is swept against itself, so the mirrored pair has to be added here
                pairs.push_back({neighbour_index, cell_index, static_cast<std::uint32_t>(gap)});
            }
        }
    }
}

template <typename Grid>
template <typename Body>
void CellAdjacency<Grid>::collect_pairs(const Grid&       grid,
                                        const std::size_t count,
                                        const std::size_t expected_pairs,
                                        const Body&       body) {
    const auto n_threads = common::thread_count();

    auto thread_pairs = std::vector<std::vector<CellPair>>(n_threads);
    for (auto& pairs : thread_pairs) {
        pairs.reserve(expected_pairs / n_threads + 1);
    }

#if defined(_OPENMP) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 8) if (count >= n_threads && grid.size() >= kMinParallelSamples)
#endif
    for (std::size_t index = 0; index < count; ++index) {
        auto& pairs = thread_pairs[common::thread_index()];
        body(index, pairs);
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
void CellAdjacency<Grid>::build_rows(const Grid& grid, const CellStencil& stencil) {
    const auto n_cells = grid.size();

    auto row_start = std::vector<std::uint32_t>(grid.n_rows() + 1, 0);
    for (std::size_t cell = 0; cell < n_cells; ++cell) {
        ++row_start[grid.cell_row()[cell] + 1];
    }
    for (std::size_t row = 0; row < grid.n_rows(); ++row) {
        row_start[row + 1] += row_start[row];
    }

    // Only the occupied rows have cells to sweep, and on a sparse grid they are a small fraction of the
    // rows of the padded grid.
    auto occupied_rows = std::vector<std::uint32_t>{};
    occupied_rows.reserve(n_cells);
    for (std::size_t row = 0; row < grid.n_rows(); ++row) {
        if (row_start[row + 1] != row_start[row]) {
            occupied_rows.push_back(static_cast<std::uint32_t>(row));
        }
    }

    const auto& row_offset_keys = stencil.row_offset_keys();
    const auto& row_offset_gaps = stencil.row_offset_gaps();

    collect_pairs(grid,
                  occupied_rows.size(),
                  n_cells * stencil.offset_keys().size(),
                  [&](const std::size_t index, std::vector<CellPair>& pairs) {
                      const auto row    = static_cast<std::size_t>(occupied_rows[index]);
                      const auto begin  = static_cast<std::size_t>(row_start[row]);
                      const auto finish = static_cast<std::size_t>(row_start[row + 1]);
                      // Each occupied row looks at its neighbouring rows once, instead of once per cell.
                      for (std::size_t offset_index = 0; offset_index < row_offset_keys.size(); ++offset_index) {
                          const auto target      = static_cast<std::ptrdiff_t>(row) + row_offset_keys[offset_index];
                          const auto other_begin = static_cast<std::size_t>(row_start[target]);
                          const auto other_end   = static_cast<std::size_t>(row_start[target + 1]);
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
                                     target == static_cast<std::ptrdiff_t>(row),
                                     pairs);
                      }
                  });
}

template <typename Grid>
void CellAdjacency<Grid>::build_cursors(const Grid& grid, const CellStencil& stencil) {
    const auto n_cells = grid.size();

    const auto& row_offset_keys = stencil.row_offset_keys();
    const auto& row_offset_gaps = stencil.row_offset_gaps();

    // One offset per task: the cursor of an offset only walks forward over the cells, so the offsets are
    // independent of each other.
    collect_pairs(grid,
                  row_offset_keys.size(),
                  n_cells * stencil.offset_keys().size(),
                  [&](const std::size_t offset_index, std::vector<CellPair>& pairs) {
                      const auto delta   = row_offset_keys[offset_index];
                      const auto row_gap = row_offset_gaps[offset_index];

                      if (delta == 0) {
                          // the row against itself
                          for (std::size_t cell = 0; cell < n_cells; ++cell) {
                              for (auto other = cell + 1;
                                   other < n_cells && grid.cell_row()[other] == grid.cell_row()[cell];
                                   ++other) {
                                  const auto last_gap =
                                      grid.last_axis_gap(grid.cell_last()[cell], grid.cell_last()[other]);
                                  if (last_gap < 0) {
                                      continue;
                                  }
                                  const auto gap = row_gap + last_gap;
                                  if (!stencil.reachable(gap)) {
                                      continue;
                                  }
                                  pairs.push_back({static_cast<CellType>(cell),
                                                   static_cast<CellType>(other),
                                                   static_cast<std::uint32_t>(gap)});
                                  pairs.push_back({static_cast<CellType>(other),
                                                   static_cast<CellType>(cell),
                                                   static_cast<std::uint32_t>(gap)});
                              }
                          }
                          return;
                      }

                      // One forward-only cursor per row offset: the target row only ever moves forward
                      // while the cells are walked in key order. The inner loop stops at the end of the
                      // target row, otherwise a cell at the end of a row would list cells from the start
                      // of the next one.
                      std::size_t cursor = 0;
                      for (std::size_t cell = 0; cell < n_cells; ++cell) {
                          const auto target = static_cast<std::ptrdiff_t>(grid.cell_row()[cell]) + delta;
                          while (cursor < n_cells && static_cast<std::ptrdiff_t>(grid.cell_row()[cursor]) < target) {
                              ++cursor;
                          }
                          for (auto other = cursor;
                               other < n_cells && static_cast<std::ptrdiff_t>(grid.cell_row()[other]) == target;
                               ++other) {
                              const auto last_gap =
                                  grid.last_axis_gap(grid.cell_last()[cell], grid.cell_last()[other]);
                              if (last_gap < 0) {
                                  continue;
                              }
                              const auto gap = row_gap + last_gap;
                              if (!stencil.reachable(gap)) {
                                  continue;
                              }
                              pairs.push_back({static_cast<CellType>(cell),
                                               static_cast<CellType>(other),
                                               static_cast<std::uint32_t>(gap)});
                          }
                      }
                  });
}

template <typename Grid>
void CellAdjacency<Grid>::sort_pairs(const Grid& grid, std::vector<CellPair>& pairs) {
    const auto n_cells = grid.size();
    const auto n_gaps  = static_cast<std::size_t>(grid.dim() * grid.reach() * grid.reach()) + 1;

    // Counting sort by cell and by gap: the lists come out closest first without a comparison sort.
    auto counts = std::vector<std::uint32_t>(n_cells * n_gaps, 0);
    for (const auto& pair : pairs) {
        ++counts[pair.cell * n_gaps + pair.gap];
    }

    neighbour_start_.assign(n_cells + 1, 0);
    std::size_t total = 0;
    for (std::size_t cell = 0; cell < n_cells; ++cell) {
        neighbour_start_[cell] = total;
        for (std::size_t gap = 0; gap < n_gaps; ++gap) {
            const auto count            = counts[cell * n_gaps + gap];
            counts[cell * n_gaps + gap] = static_cast<std::uint32_t>(total);
            total += count;
        }
    }
    neighbour_start_[n_cells] = total;

    neighbour_cells_.resize(total);
    for (const auto& pair : pairs) {
        neighbour_cells_[counts[pair.cell * n_gaps + pair.gap]++] = pair.neighbour;
    }
}

}  // namespace ffcl::datastruct::grid
