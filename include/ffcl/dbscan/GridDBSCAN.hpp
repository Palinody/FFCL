#pragma once

// The grid strategy of DBSCAN.
//
// The samples are bucketed into a sparse grid of cells whose diagonal is below the radius, so every pair of
// samples in one cell is a neighbour without any distance computation. Core samples are found cell by cell,
// connected with a union-find over core cells, and the labels are assigned afterwards: core samples take
// their component's label, the others take the label of the earliest component that reaches them, or stay
// noise.
//
// The grid is a datastructure the caller builds and passes, exactly as an indexer is: `GridDBSCAN` only
// labels it. `SparseGrid::build` returns false when the grid path does not apply, which is the caller's
// signal to use the tree.
//
// `Grid` models the `indexer` and `radius_index` capabilities of <ffcl/search/Indexer.hpp> and the
// `datastruct::grid::grid_cells` layout the phases below walk.

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Parallel.hpp"
#include "ffcl/common/Views.hpp"

#include "ffcl/common/math/heuristics/Distances.hpp"

#include "ffcl/datastruct/ConcurrentUnionFind.hpp"
#include "ffcl/datastruct/grid/CellAdjacency.hpp"
#include "ffcl/datastruct/grid/CellStencil.hpp"
#include "ffcl/datastruct/grid/SparseGrid.hpp"

#include "ffcl/dbscan/Options.hpp"

#include "ffcl/search/Indexer.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

namespace ffcl::dbscan {

// `Grid` is the grid indexer (a `SparseGrid`). It models `radius_index`; the phases below additionally need
// the cell layout `datastruct::grid::grid_cells` describes.
template <datastruct::grid::grid_index Grid>
class GridDBSCAN {
  public:
    using GridType  = Grid;
    using LabelType = std::size_t;
    using DataType  = typename Grid::DataType;
    using Options   = GridOptions;

    GridDBSCAN() = default;

    explicit GridDBSCAN(const Options& options);

    auto set_options(const Options& options) -> GridDBSCAN&;

    // Labels every sample of a built grid.
    auto predict(const Grid& grid) const -> std::vector<LabelType>;

  private:
    // The grid handles at most this many features; the tree handles the rest.
    static constexpr std::size_t kMaxGridFeatures = datastruct::grid::kMaxGridFeatures;

    // The phases below take the grid's feature count as a template argument, chosen once per `predict`,
    // so every distance in their loops is the fixed-size kernel instead of a choice per pair.
    template <std::size_t NFeatures>
    auto predict_n(const Grid& grid) const -> std::vector<LabelType>;

    // Squared Euclidean distance between two samples of the grid, in the grid's own feature count.
    template <std::size_t NFeatures>
    auto squared_distance(const Grid& grid, std::size_t left_sample_index, std::size_t right_sample_index) const
        -> DataType;

    // Phase 1: the samples whose neighbourhood holds more than `min_samples_` samples. Returns whether
    // the per-cell candidate bound was used, which the later phases need.
    template <std::size_t NFeatures>
    auto mark_core_samples(const Grid& grid, std::vector<char>& core, std::vector<char>& cell_is_dense) const -> bool;

    // Phase 2: the cells that hold at least one core sample.
    void mark_core_cells(const Grid& grid, const std::vector<char>& core, std::vector<char>& cell_has_core) const;

    // Phase 2: the cells whose own or neighbouring cells hold a core sample. A non-core sample outside
    // of that region is noise and does not have to look at its neighbourhood at all.
    void mark_cells_near_core(const Grid&              grid,
                              const std::vector<char>& cell_has_core,
                              bool                     use_bounds,
                              std::vector<char>&       cell_has_core_nearby) const;

    // Phase 2: the union-find over cells.
    template <std::size_t NFeatures>
    void connect_core_cells(const Grid&                                 grid,
                            const std::vector<char>&                    core,
                            const std::vector<char>&                    cell_has_core,
                            datastruct::ConcurrentUnionFind<LabelType>& union_find) const;

    // Phase 3: number the components by their smallest core sample index, which is exactly the order in
    // which the sequential frontier expansion discovers them.
    void number_components(const Grid&                                       grid,
                           const std::vector<char>&                          core,
                           const datastruct::ConcurrentUnionFind<LabelType>& union_find,
                           std::vector<LabelType>&                           component_label) const;

    // Phase 3: give every core sample its component's label and remember the smallest label of every
    // cell.
    void label_core_samples(const Grid&                                       grid,
                            const std::vector<char>&                          core,
                            const datastruct::ConcurrentUnionFind<LabelType>& union_find,
                            const std::vector<LabelType>&                     component_label,
                            std::vector<LabelType>&                           core_label,
                            std::vector<LabelType>&                           cell_min_label,
                            std::vector<LabelType>&                           predictions) const;

    // Phase 3: a non-core sample takes the smallest label among the core samples within the radius.
    template <std::size_t NFeatures>
    void label_border_samples(const Grid&                   grid,
                              const std::vector<char>&      core,
                              const std::vector<char>&      cell_has_core_nearby,
                              const std::vector<LabelType>& core_label,
                              const std::vector<LabelType>& cell_min_label,
                              std::vector<LabelType>&       predictions) const;

    Options options_;
};

template <datastruct::grid::grid_index Grid>
GridDBSCAN<Grid>::GridDBSCAN(const Options& options)
  : options_{options} {}

template <datastruct::grid::grid_index Grid>
auto GridDBSCAN<Grid>::set_options(const Options& options) -> GridDBSCAN& {
    options_ = options;
    return *this;
}

template <datastruct::grid::grid_index Grid>
auto GridDBSCAN<Grid>::predict(const Grid& grid) const -> std::vector<LabelType> {
    // One dispatch per prediction, none for a static feature extent. `build` only accepts one to
    // `kMaxGridFeatures` features, so the other branches of the dispatch are only reached by a grid that was
    // never built, which holds no sample: they take the one-feature path, as they always did.
    return dispatch_n_features<Grid::kNFeatures>(
        grid.n_features(),
        [this, &grid]<std::size_t NFeatures>() -> std::vector<LabelType> {
            if constexpr (NFeatures != dynamic_extent && NFeatures >= 1 && NFeatures <= kMaxGridFeatures) {
                return predict_n<NFeatures>(grid);
            } else {
                return predict_n<1>(grid);
            }
        });
}

template <datastruct::grid::grid_index Grid>
template <std::size_t NFeatures>
auto GridDBSCAN<Grid>::predict_n(const Grid& grid) const -> std::vector<LabelType> {
    const std::size_t n_samples = grid.n_samples();
    const std::size_t n_cells   = grid.size();

    auto core          = std::vector<char>(n_samples, 0);
    auto cell_is_dense = std::vector<char>(n_cells, 0);

    const bool use_bounds = mark_core_samples<NFeatures>(grid, core, cell_is_dense);

    auto cell_has_core = std::vector<char>(n_cells, 0);
    mark_core_cells(grid, core, cell_has_core);

    auto cell_has_core_nearby = std::vector<char>(n_cells, use_bounds ? 0 : 1);
    mark_cells_near_core(grid, cell_has_core, use_bounds, cell_has_core_nearby);

    auto union_find = datastruct::ConcurrentUnionFind<LabelType>(n_cells);
    connect_core_cells<NFeatures>(grid, core, cell_has_core, union_find);

    // noise is label 0
    auto predictions     = std::vector<LabelType>(n_samples, static_cast<LabelType>(0));
    auto component_label = std::vector<LabelType>(n_cells, static_cast<LabelType>(0));
    auto core_label      = std::vector<LabelType>(n_samples, static_cast<LabelType>(0));
    auto cell_min_label  = std::vector<LabelType>(n_cells, std::numeric_limits<LabelType>::max());

    number_components(grid, core, union_find, component_label);

    label_core_samples(grid, core, union_find, component_label, core_label, cell_min_label, predictions);
    label_border_samples<NFeatures>(grid, core, cell_has_core_nearby, core_label, cell_min_label, predictions);

    return predictions;
}

template <datastruct::grid::grid_index Grid>
template <std::size_t NFeatures>
auto GridDBSCAN<Grid>::squared_distance(const Grid&       grid,
                                        const std::size_t left_sample_index,
                                        const std::size_t right_sample_index) const -> DataType {
    // The library's distance for a fixed feature count: the same kernel `squared_auto_distance` reaches
    // for one to three features, so the grid and the tree agree on what a neighbour is for every feature
    // type. With the count fixed, the compiler no longer has to inline a choice per pair, which g++ 11
    // stopped doing when unrelated code in the same file changed (2-D DBSCAN up to 25% slower).
    return common::math::heuristics::squared_auto_distance(grid.template features_of<NFeatures>(left_sample_index),
                                                           grid.template features_of<NFeatures>(right_sample_index));
}

template <datastruct::grid::grid_index Grid>
template <std::size_t NFeatures>
auto GridDBSCAN<Grid>::mark_core_samples(const Grid&        grid,
                                         std::vector<char>& core,
                                         std::vector<char>& cell_is_dense) const -> bool {
    const std::size_t min_samples  = options_.min_samples_;
    const std::size_t min_parallel = options_.min_parallel_samples_;
    // Squared in double and compared in double, exactly like the tree path, so a sample exactly one radius away
    // is classified the same way on both paths.
    const double      squared_radius = grid.squared_radius();
    const std::size_t n_cells        = grid.size();
    const auto&       adjacency      = grid.adjacency();

    common::parallel_for_indices(n_cells, min_parallel, [&](const std::size_t cell_index) {
        cell_is_dense[cell_index] = grid.cell_size(cell_index) > min_samples ? char{1} : char{0};
    });

    const auto total_candidates =
        common::parallel_sum_indices(n_cells, min_parallel, 0.0, [&](const std::size_t cell_index) {
            auto n_candidates = static_cast<double>(grid.cell_size(cell_index));
            for (auto neighbour_it = adjacency.neighbour_start()[cell_index];
                 neighbour_it < adjacency.neighbour_start()[cell_index + 1];
                 ++neighbour_it) {
                n_candidates += static_cast<double>(grid.cell_size(adjacency.neighbour_cells()[neighbour_it]));
            }
            return n_candidates;
        });

    // When the neighbourhood of a cell holds no more samples than `min_samples` on average, most cells
    // cannot produce a core point at all and the count can stop as soon as the remaining candidates
    // cannot reach the threshold. On denser data that bookkeeping only costs time, so it is skipped.
    const bool use_bounds = total_candidates / static_cast<double>(n_cells) <= static_cast<double>(min_samples);

    // Every cell writes the flags of its own samples only, so the cells are independent.
    common::parallel_for_indices(n_cells, min_parallel, [&](const std::size_t cell_index) {
        const auto begin             = grid.cell_start()[cell_index];
        const auto end               = grid.cell_start()[cell_index + 1];
        const auto cell_sample_count = end - begin;

        if (cell_is_dense[cell_index]) {
            for (auto item_index = begin; item_index < end; ++item_index) {
                core[grid.cell_items()[item_index]] = 1;
            }
            return;
        }

        auto neighbourhood_size = cell_sample_count;
        if (use_bounds) {
            for (auto neighbour_it = adjacency.neighbour_start()[cell_index];
                 neighbour_it < adjacency.neighbour_start()[cell_index + 1];
                 ++neighbour_it) {
                neighbourhood_size += grid.cell_size(adjacency.neighbour_cells()[neighbour_it]);
            }
            // The whole neighbourhood cannot hold enough samples: every sample of the cell is noise.
            if (neighbourhood_size <= min_samples) {
                return;
            }
        }

        for (auto item_index = begin; item_index < end; ++item_index) {
            const auto sample_index    = grid.cell_items()[item_index];
            auto       neighbour_count = cell_sample_count;
            if (neighbour_count > min_samples) {
                core[sample_index] = 1;
                continue;
            }
            // candidates of the neighbouring cells that have not been looked at yet
            auto remaining = use_bounds ? neighbourhood_size - cell_sample_count : std::size_t{0};
            for (auto neighbour_it = adjacency.neighbour_start()[cell_index];
                 neighbour_it < adjacency.neighbour_start()[cell_index + 1];
                 ++neighbour_it) {
                const auto neighbour_cell_index = adjacency.neighbour_cells()[neighbour_it];
                for (auto other_item_index = grid.cell_start()[neighbour_cell_index];
                     other_item_index < grid.cell_start()[neighbour_cell_index + 1];
                     ++other_item_index) {
                    if (static_cast<double>(
                            squared_distance<NFeatures>(grid, sample_index, grid.cell_items()[other_item_index])) <
                        squared_radius) {
                        ++neighbour_count;
                        if (neighbour_count > min_samples) {
                            break;
                        }
                    }
                }
                if (neighbour_count > min_samples) {
                    break;
                }
                if (use_bounds) {
                    remaining -= grid.cell_size(neighbour_cell_index);
                    // even counting every remaining candidate cannot reach the threshold
                    if (neighbour_count + remaining <= min_samples) {
                        break;
                    }
                }
            }
            core[sample_index] = neighbour_count > min_samples ? char{1} : char{0};
        }
    });

    return use_bounds;
}

template <datastruct::grid::grid_index Grid>
void GridDBSCAN<Grid>::mark_core_cells(const Grid&              grid,
                                       const std::vector<char>& core,
                                       std::vector<char>&       cell_has_core) const {
    for (std::size_t sample_index = 0; sample_index < grid.n_samples(); ++sample_index) {
        if (core[sample_index]) {
            cell_has_core[grid.sample_cell()[sample_index]] = 1;
        }
    }
}

template <datastruct::grid::grid_index Grid>
void GridDBSCAN<Grid>::mark_cells_near_core(const Grid&              grid,
                                            const std::vector<char>& cell_has_core,
                                            const bool               use_bounds,
                                            std::vector<char>&       cell_has_core_nearby) const {
    if (!use_bounds) {
        return;
    }
    const auto& adjacency = grid.adjacency();

    for (std::size_t cell_index = 0; cell_index < grid.size(); ++cell_index) {
        if (!cell_has_core[cell_index]) {
            continue;
        }
        cell_has_core_nearby[cell_index] = 1;
        for (auto neighbour_it = adjacency.neighbour_start()[cell_index];
             neighbour_it < adjacency.neighbour_start()[cell_index + 1];
             ++neighbour_it) {
            cell_has_core_nearby[adjacency.neighbour_cells()[neighbour_it]] = 1;
        }
    }
}

template <datastruct::grid::grid_index Grid>
template <std::size_t NFeatures>
void GridDBSCAN<Grid>::connect_core_cells(const Grid&                                 grid,
                                          const std::vector<char>&                    core,
                                          const std::vector<char>&                    cell_has_core,
                                          datastruct::ConcurrentUnionFind<LabelType>& union_find) const {
    const double squared_radius = grid.squared_radius();
    const auto&  adjacency      = grid.adjacency();

    // All core samples of a cell are within the radius of each other, so they form a clique and the
    // union-find can run over cells instead of samples. The neighbour lists are symmetric, so only the
    // pairs with the larger cell index are visited and each pair of neighbouring cells is handled once.
    // As soon as one core pair of two cells is within the radius the cells are connected and the
    // remaining pairs cannot change that, so the scan stops. A cell only ever merges with a larger one,
    // which the lock-free union-find handles concurrently.
    common::parallel_for_indices(grid.size(), options_.min_parallel_samples_, [&](const std::size_t cell_index) {
        if (!cell_has_core[cell_index]) {
            return;
        }
        for (auto neighbour_it = adjacency.neighbour_start()[cell_index];
             neighbour_it < adjacency.neighbour_start()[cell_index + 1];
             ++neighbour_it) {
            const auto neighbour_cell_index = adjacency.neighbour_cells()[neighbour_it];
            if (neighbour_cell_index <= cell_index || !cell_has_core[neighbour_cell_index]) {
                continue;
            }
            if (union_find.find(static_cast<LabelType>(cell_index)) ==
                union_find.find(static_cast<LabelType>(neighbour_cell_index))) {
                continue;
            }
            bool connected = false;
            for (auto item_index = grid.cell_start()[cell_index];
                 item_index < grid.cell_start()[cell_index + 1] && !connected;
                 ++item_index) {
                const auto sample_index = grid.cell_items()[item_index];
                if (!core[sample_index]) {
                    continue;
                }
                for (auto neighbour_item_index = grid.cell_start()[neighbour_cell_index];
                     neighbour_item_index < grid.cell_start()[neighbour_cell_index + 1];
                     ++neighbour_item_index) {
                    const auto neighbour_sample_index = grid.cell_items()[neighbour_item_index];
                    if (!core[neighbour_sample_index]) {
                        continue;
                    }
                    if (static_cast<double>(squared_distance<NFeatures>(grid, sample_index, neighbour_sample_index)) <
                        squared_radius) {
                        union_find.merge(static_cast<LabelType>(cell_index),
                                         static_cast<LabelType>(neighbour_cell_index));
                        connected = true;
                        break;
                    }
                }
            }
        }
    });
}

template <datastruct::grid::grid_index Grid>
void GridDBSCAN<Grid>::number_components(const Grid&                                       grid,
                                         const std::vector<char>&                          core,
                                         const datastruct::ConcurrentUnionFind<LabelType>& union_find,
                                         std::vector<LabelType>&                           component_label) const {
    LabelType next_label = 0;

    for (std::size_t sample_index = 0; sample_index < grid.n_samples(); ++sample_index) {
        if (!core[sample_index]) {
            continue;
        }
        const auto root_index = union_find.find(static_cast<LabelType>(grid.sample_cell()[sample_index]));
        if (component_label[root_index] == static_cast<LabelType>(0)) {
            component_label[root_index] = ++next_label;
        }
    }
}

template <datastruct::grid::grid_index Grid>
void GridDBSCAN<Grid>::label_core_samples(const Grid&                                       grid,
                                          const std::vector<char>&                          core,
                                          const datastruct::ConcurrentUnionFind<LabelType>& union_find,
                                          const std::vector<LabelType>&                     component_label,
                                          std::vector<LabelType>&                           core_label,
                                          std::vector<LabelType>&                           cell_min_label,
                                          std::vector<LabelType>&                           predictions) const {
    common::parallel_for_indices(grid.n_samples(), options_.min_parallel_samples_, [&](const std::size_t sample_index) {
        if (!core[sample_index]) {
            return;
        }
        const auto cell_index     = grid.sample_cell()[sample_index];
        const auto label          = component_label[union_find.find(static_cast<LabelType>(cell_index))];
        core_label[sample_index]  = label;
        predictions[sample_index] = label;
    });
    // the smallest label of every cell, which a border sample of the cell can take without a query
    for (std::size_t sample_index = 0; sample_index < grid.n_samples(); ++sample_index) {
        if (!core[sample_index]) {
            continue;
        }
        const auto cell_index = grid.sample_cell()[sample_index];

        cell_min_label[cell_index] = std::min(cell_min_label[cell_index], core_label[sample_index]);
    }
}

template <datastruct::grid::grid_index Grid>
template <std::size_t NFeatures>
void GridDBSCAN<Grid>::label_border_samples(const Grid&                   grid,
                                            const std::vector<char>&      core,
                                            const std::vector<char>&      cell_has_core_nearby,
                                            const std::vector<LabelType>& core_label,
                                            const std::vector<LabelType>& cell_min_label,
                                            std::vector<LabelType>&       predictions) const {
    const double squared_radius = grid.squared_radius();
    const auto   no_label       = std::numeric_limits<LabelType>::max();
    const auto&  adjacency      = grid.adjacency();

    common::parallel_for_indices(grid.n_samples(), options_.min_parallel_samples_, [&](const std::size_t sample_index) {
        if (core[sample_index]) {
            return;
        }
        const auto cell_index = grid.sample_cell()[sample_index];
        if (!cell_has_core_nearby[cell_index]) {
            return;
        }
        // every sample of the own cell is within the radius, so its smallest label is a valid choice
        auto best_label = cell_min_label[cell_index];
        if (best_label > static_cast<LabelType>(1)) {
            for (auto neighbour_it = adjacency.neighbour_start()[cell_index];
                 neighbour_it < adjacency.neighbour_start()[cell_index + 1];
                 ++neighbour_it) {
                const auto neighbour_cell_index = adjacency.neighbour_cells()[neighbour_it];
                if (cell_min_label[neighbour_cell_index] >= best_label) {
                    continue;
                }
                for (auto neighbour_item_index = grid.cell_start()[neighbour_cell_index];
                     neighbour_item_index < grid.cell_start()[neighbour_cell_index + 1];
                     ++neighbour_item_index) {
                    const auto neighbour_sample_index = grid.cell_items()[neighbour_item_index];
                    if (!core[neighbour_sample_index]) {
                        continue;
                    }
                    if (static_cast<double>(squared_distance<NFeatures>(grid, sample_index, neighbour_sample_index)) <
                        squared_radius) {
                        best_label = std::min(best_label, core_label[neighbour_sample_index]);
                    }
                }
                if (best_label == static_cast<LabelType>(1)) {
                    break;
                }
            }
        }
        if (best_label != no_label) {
            predictions[sample_index] = best_label;
        }
    });
}

}  // namespace ffcl::dbscan
