#pragma once

// The grid path of DBSCAN.
//
// The samples are bucketed into a sparse grid of cells whose diagonal is below the radius, so every
// pair of samples in one cell is a neighbour without any distance computation. Core samples are found
// cell by cell, connected with a union-find over core cells, and the labels are assigned afterwards:
// core samples take their component's label, the others take the label of the earliest component that
// reaches them, or stay noise.
//
// `GridDBSCAN` is the narrow interface the caller uses: `predict` labels a built `GridIndexer`. The
// grid indexer is constructed and passed exactly as a tree indexer is; see `GridIndexer` for the
// `radius_index` capability it models.

#include "ffcl/common/Parallel.hpp"
#include "ffcl/common/Utils.hpp"

#include "ffcl/common/math/heuristics/Distances.hpp"

#include "ffcl/datastruct/ConcurrentUnionFind.hpp"
#include "ffcl/datastruct/grid/GridIndexer.hpp"

#include "ffcl/dbscan/Options.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ffcl::dbscan {

template <typename GridIndexer>
class GridDBSCAN {
  public:
    using GridIndexerType     = GridIndexer;
    using LabelType           = typename GridIndexer::IndexType;
    using DataType            = typename GridIndexer::DataType;
    using SamplesIteratorType = typename GridIndexer::SamplesIteratorType;
    using Options             = dbscan::Options<DataType>;

    static_assert(common::is_grid_index_v<GridIndexer>,
                  "GridIndexer must provide GridType, AdjacencyType, grid() and adjacency()");
    static_assert(common::is_radius_index_v<GridIndexer>,
                  "GridIndexer must provide n_samples(), n_features(), features_range_first()/last() and "
                  "range_search(query_first, query_last, radius, output)");
    static_assert(std::is_trivial_v<LabelType>, "LabelType must be trivial.");
    static_assert(std::is_trivial_v<DataType>, "DataType must be trivial.");

    using GridType      = typename GridIndexer::GridType;
    using AdjacencyType = typename GridIndexer::AdjacencyType;

    GridDBSCAN() = default;

    GridDBSCAN(const Options& options);

    GridDBSCAN(const GridDBSCAN&) = delete;

    GridDBSCAN<GridIndexer>& set_options(const Options& options);

    auto options() const -> const Options&;

    // Labels the samples of a built grid index. The index's radius governs: it sized the cells and the
    // adjacency, so a different radius in the options is rejected.
    auto predict(const GridIndexer& grid_indexer) const -> std::vector<LabelType>;

    // Builds the grid index from the samples and labels them.
    auto predict(SamplesIteratorType                  samples_range_first,
                 SamplesIteratorType                  samples_range_last,
                 std::size_t                          n_features,
                 const typename GridIndexer::Options& indexer_options = typename GridIndexer::Options()) const
        -> std::vector<LabelType>;

  private:
    // Throws `std::invalid_argument` when the radius is negative, or non-finite for a floating-point
    // feature type.
    void validate_options() const;

    // The dispatch over the grid's feature count.
    auto predict(const GridType& grid, const AdjacencyType& adjacency) const -> std::vector<LabelType>;

    // The three phases that measure distances, with the grid's feature count fixed at compile time.
    // Choosing it once per run keeps the distance function out of the inner loops; a run-time choice
    // there becomes a call per pair as soon as the compiler stops inlining it.
    template <std::size_t NFeatures>
    auto predict_n(const GridType& grid, const AdjacencyType& adjacency) const -> std::vector<LabelType>;

    // Squared Euclidean distance between two samples of the grid, in the grid's own feature count.
    template <std::size_t NFeatures>
    auto squared_distance(const GridType& grid, std::size_t left_sample_index, std::size_t right_sample_index) const
        -> DataType;

    // Phase 1: the samples whose neighbourhood holds more than `min_samples_` samples. Returns whether
    // the per-cell candidate bound was used, which the later phases need.
    template <std::size_t NFeatures>
    auto mark_core_samples(const GridType&      grid,
                           const AdjacencyType& adjacency,
                           std::vector<char>&   core,
                           std::vector<char>&   cell_is_dense) const -> bool;

    // Phase 2: the cells that hold at least one core sample.
    void mark_core_cells(const GridType& grid, const std::vector<char>& core, std::vector<char>& cell_has_core) const;

    // Phase 2: the cells whose own or neighbouring cells hold a core sample. A non-core sample outside
    // of that region is noise and does not have to look at its neighbourhood at all.
    void mark_cells_near_core(const GridType&          grid,
                              const AdjacencyType&     adjacency,
                              const std::vector<char>& cell_has_core,
                              bool                     use_bounds,
                              std::vector<char>&       cell_has_core_nearby) const;

    // Phase 2: the union-find over cells.
    template <std::size_t NFeatures>
    void connect_core_cells(const GridType&                             grid,
                            const AdjacencyType&                        adjacency,
                            const std::vector<char>&                    core,
                            const std::vector<char>&                    cell_has_core,
                            datastruct::ConcurrentUnionFind<LabelType>& union_find) const;

    // Phase 3: number the components by their smallest core sample index, which is exactly the order in
    // which the sequential frontier expansion discovers them.
    void number_components(const GridType&                                   grid,
                           const std::vector<char>&                          core,
                           const datastruct::ConcurrentUnionFind<LabelType>& union_find,
                           std::vector<LabelType>&                           component_label) const;

    // Phase 3: give every core sample its component's label and remember the smallest label of every
    // cell.
    void label_core_samples(const GridType&                                   grid,
                            const std::vector<char>&                          core,
                            const datastruct::ConcurrentUnionFind<LabelType>& union_find,
                            const std::vector<LabelType>&                     component_label,
                            std::vector<LabelType>&                           core_label,
                            std::vector<LabelType>&                           cell_min_label,
                            std::vector<LabelType>&                           predictions) const;

    // Phase 3: a non-core sample takes the smallest label among the core samples within the radius.
    template <std::size_t NFeatures>
    void label_border_samples(const GridType&               grid,
                              const AdjacencyType&          adjacency,
                              const std::vector<char>&      core,
                              const std::vector<char>&      cell_has_core_nearby,
                              const std::vector<LabelType>& core_label,
                              const std::vector<LabelType>& cell_min_label,
                              std::vector<LabelType>&       predictions) const;

    Options options_;
};

template <typename GridIndexer>
GridDBSCAN<GridIndexer>::GridDBSCAN(const Options& options)
  : options_{options} {}

template <typename GridIndexer>
GridDBSCAN<GridIndexer>& GridDBSCAN<GridIndexer>::set_options(const Options& options) {
    options_ = options;
    return *this;
}

template <typename GridIndexer>
auto GridDBSCAN<GridIndexer>::options() const -> const Options& {
    return options_;
}

template <typename GridIndexer>
void GridDBSCAN<GridIndexer>::validate_options() const {
    if constexpr (std::is_floating_point_v<DataType>) {
        if (!common::is_finite_value(options_.radius_)) {
            throw std::invalid_argument("FFCL: DBSCAN needs a finite radius >= 0.");
        }
    }
    if constexpr (std::is_signed_v<DataType>) {
        if (options_.radius_ < static_cast<DataType>(0)) {
            throw std::invalid_argument("FFCL: DBSCAN needs a finite radius >= 0.");
        }
    }
}

template <typename GridIndexer>
auto GridDBSCAN<GridIndexer>::predict(const GridIndexer& grid_indexer) const -> std::vector<LabelType> {
    validate_options();

    // The cells and the adjacency were sized from the index's radius; a different one would silently
    // miss neighbours, so a radius the caller set explicitly has to agree with it.
    if (options_.radius_is_set_ &&
        (options_.radius_ < grid_indexer.radius() || grid_indexer.radius() < options_.radius_)) {
        throw std::invalid_argument("FFCL: the DBSCAN radius must equal the radius the grid index was built with.");
    }
    return predict(grid_indexer.grid(), grid_indexer.adjacency());
}

template <typename GridIndexer>
auto GridDBSCAN<GridIndexer>::predict(const SamplesIteratorType            samples_range_first,
                                      const SamplesIteratorType            samples_range_last,
                                      const std::size_t                    n_features,
                                      const typename GridIndexer::Options& indexer_options) const
    -> std::vector<LabelType> {
    validate_options();

    if (common::validate_sample_shape(samples_range_first, samples_range_last, n_features) == 0) {
        return std::vector<LabelType>{};
    }
    auto grid_options = indexer_options;
    if (!grid_options.radius_is_set_ && options_.radius_is_set_) {
        grid_options.radius(options_.radius_);
    }
    grid_options.max_features(options_.max_features_);
    grid_options.min_parallel_samples(options_.min_parallel_samples_);

    const auto grid_indexer = GridIndexer(samples_range_first, samples_range_last, n_features, grid_options);

    return predict(grid_indexer);
}

template <typename GridIndexer>
auto GridDBSCAN<GridIndexer>::predict(const GridType& grid, const AdjacencyType& adjacency) const
    -> std::vector<LabelType> {
    // The feature count is fixed for the whole run, so the distance function is chosen once here.
    switch (grid.dim()) {
    case 1:
        return predict_n<1>(grid, adjacency);
    case 2:
        return predict_n<2>(grid, adjacency);
    case 3:
        return predict_n<3>(grid, adjacency);
    default:
        break;
    }
    return predict_n<0>(grid, adjacency);
}

template <typename GridIndexer>
template <std::size_t NFeatures>
auto GridDBSCAN<GridIndexer>::predict_n(const GridType& grid, const AdjacencyType& adjacency) const
    -> std::vector<LabelType> {
    const std::size_t n_samples = grid.n_samples();
    const std::size_t n_cells   = grid.size();

    auto core          = std::vector<char>(n_samples, 0);
    auto cell_is_dense = std::vector<char>(n_cells, 0);

    const bool use_bounds = mark_core_samples<NFeatures>(grid, adjacency, core, cell_is_dense);

    auto cell_has_core = std::vector<char>(n_cells, 0);
    mark_core_cells(grid, core, cell_has_core);

    auto cell_has_core_nearby = std::vector<char>(n_cells, use_bounds ? 0 : 1);
    mark_cells_near_core(grid, adjacency, cell_has_core, use_bounds, cell_has_core_nearby);

    auto union_find = datastruct::ConcurrentUnionFind<LabelType>(n_cells);
    connect_core_cells<NFeatures>(grid, adjacency, core, cell_has_core, union_find);

    // noise is label 0
    auto predictions     = std::vector<LabelType>(n_samples, static_cast<LabelType>(0));
    auto component_label = std::vector<LabelType>(n_cells, static_cast<LabelType>(0));
    auto core_label      = std::vector<LabelType>(n_samples, static_cast<LabelType>(0));
    auto cell_min_label  = std::vector<LabelType>(n_cells, std::numeric_limits<LabelType>::max());

    number_components(grid, core, union_find, component_label);

    label_core_samples(grid, core, union_find, component_label, core_label, cell_min_label, predictions);
    label_border_samples<NFeatures>(grid,
                                    adjacency,
                                    core,
                                    cell_has_core_nearby,
                                    core_label,
                                    cell_min_label,
                                    predictions);

    return predictions;
}

template <typename GridIndexer>
template <std::size_t NFeatures>
auto GridDBSCAN<GridIndexer>::squared_distance(const GridType&   grid,
                                               const std::size_t left_sample_index,
                                               const std::size_t right_sample_index) const -> DataType {
    // The library's distance. It is the same one the balls, KMeans and the tree DBSCAN use, so the grid
    // and the tree agree on what a neighbour is for every feature type.
    const auto left_features  = grid.features_of(left_sample_index);
    const auto right_features = grid.features_of(right_sample_index);

    if constexpr (NFeatures == 0) {
        return common::math::heuristics::squared_auto_distance(left_features,
                                                               left_features + grid.dim(),
                                                               right_features,
                                                               right_features + grid.dim());

    } else {
        return common::math::heuristics::squared_auto_distance_n<NFeatures, DataType>(left_features, right_features);
    }
}

template <typename GridIndexer>
template <std::size_t NFeatures>
auto GridDBSCAN<GridIndexer>::mark_core_samples(const GridType&      grid,
                                                const AdjacencyType& adjacency,
                                                std::vector<char>&   core,
                                                std::vector<char>&   cell_is_dense) const -> bool {
    const std::size_t min_samples = options_.min_samples_;
    const double      radius_sq   = grid.squared_radius();
    const std::size_t n_cells     = grid.size();

    common::parallel_for_indices(n_cells, options_.min_parallel_samples_, [&](const std::size_t cell_index) {
        cell_is_dense[cell_index] = grid.cell_size(cell_index) > min_samples ? char{1} : char{0};
    });

    const auto total_candidates =
        common::parallel_sum_indices(n_cells, options_.min_parallel_samples_, 0.0, [&](const std::size_t cell_index) {
            auto candidates = static_cast<double>(grid.cell_size(cell_index));
            for (auto neighbour_offset = adjacency.neighbour_start()[cell_index];
                 neighbour_offset < adjacency.neighbour_start()[cell_index + 1];
                 ++neighbour_offset) {
                candidates += static_cast<double>(grid.cell_size(adjacency.neighbour_cells()[neighbour_offset]));
            }
            return candidates;
        });

    // When the neighbourhood of a cell holds no more samples than `min_samples` on average, most cells
    // cannot produce a core point at all and the count can stop as soon as the remaining candidates
    // cannot reach the threshold. On denser data that bookkeeping only costs time, so it is skipped.
    const bool use_bounds = total_candidates / static_cast<double>(n_cells) <= static_cast<double>(min_samples);

    // Every cell writes the flags of its own samples only, so the cells are independent.
    common::parallel_for_indices(n_cells, options_.min_parallel_samples_, [&](const std::size_t cell_index) {
        const auto first_item = grid.cell_start()[cell_index];
        const auto last_item  = grid.cell_start()[cell_index + 1];
        const auto cell_size  = last_item - first_item;

        if (cell_is_dense[cell_index]) {
            for (auto item_index = first_item; item_index < last_item; ++item_index) {
                core[grid.cell_items()[item_index]] = 1;
            }
            return;
        }

        auto neighbourhood_size = cell_size;
        if (use_bounds) {
            for (auto neighbour_offset = adjacency.neighbour_start()[cell_index];
                 neighbour_offset < adjacency.neighbour_start()[cell_index + 1];
                 ++neighbour_offset) {
                neighbourhood_size += grid.cell_size(adjacency.neighbour_cells()[neighbour_offset]);
            }
            // The whole neighbourhood cannot hold enough samples: every sample of the cell is noise.
            if (neighbourhood_size <= min_samples) {
                return;
            }
        }

        for (auto item_index = first_item; item_index < last_item; ++item_index) {
            const auto sample_index    = grid.cell_items()[item_index];
            auto       neighbour_count = cell_size;
            if (neighbour_count > min_samples) {
                core[sample_index] = 1;
                continue;
            }
            // candidates of the neighbouring cells that have not been looked at yet
            auto remaining = use_bounds ? neighbourhood_size - cell_size : std::size_t{0};
            for (auto neighbour_offset = adjacency.neighbour_start()[cell_index];
                 neighbour_offset < adjacency.neighbour_start()[cell_index + 1];
                 ++neighbour_offset) {
                const auto neighbour_cell_index = adjacency.neighbour_cells()[neighbour_offset];
                for (auto other_item_index = grid.cell_start()[neighbour_cell_index];
                     other_item_index < grid.cell_start()[neighbour_cell_index + 1];
                     ++other_item_index) {
                    if (static_cast<double>(
                            squared_distance<NFeatures>(grid, sample_index, grid.cell_items()[other_item_index])) <
                        radius_sq) {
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

template <typename GridIndexer>
void GridDBSCAN<GridIndexer>::mark_core_cells(const GridType&          grid,
                                              const std::vector<char>& core,
                                              std::vector<char>&       cell_has_core) const {
    for (std::size_t sample_index = 0; sample_index < grid.n_samples(); ++sample_index) {
        if (core[sample_index]) {
            cell_has_core[grid.sample_cell()[sample_index]] = 1;
        }
    }
}

template <typename GridIndexer>
void GridDBSCAN<GridIndexer>::mark_cells_near_core(const GridType&          grid,
                                                   const AdjacencyType&     adjacency,
                                                   const std::vector<char>& cell_has_core,
                                                   const bool               use_bounds,
                                                   std::vector<char>&       cell_has_core_nearby) const {
    if (!use_bounds) {
        return;
    }
    for (std::size_t cell_index = 0; cell_index < grid.size(); ++cell_index) {
        if (!cell_has_core[cell_index]) {
            continue;
        }
        cell_has_core_nearby[cell_index] = 1;
        for (auto neighbour_offset = adjacency.neighbour_start()[cell_index];
             neighbour_offset < adjacency.neighbour_start()[cell_index + 1];
             ++neighbour_offset) {
            cell_has_core_nearby[adjacency.neighbour_cells()[neighbour_offset]] = 1;
        }
    }
}

template <typename GridIndexer>
template <std::size_t NFeatures>
void GridDBSCAN<GridIndexer>::connect_core_cells(const GridType&                             grid,
                                                 const AdjacencyType&                        adjacency,
                                                 const std::vector<char>&                    core,
                                                 const std::vector<char>&                    cell_has_core,
                                                 datastruct::ConcurrentUnionFind<LabelType>& union_find) const {
    const double radius_sq = grid.squared_radius();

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
        for (auto neighbour_offset = adjacency.neighbour_start()[cell_index];
             neighbour_offset < adjacency.neighbour_start()[cell_index + 1];
             ++neighbour_offset) {
            const auto neighbour_cell_index = adjacency.neighbour_cells()[neighbour_offset];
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
                        radius_sq) {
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

template <typename GridIndexer>
void GridDBSCAN<GridIndexer>::number_components(const GridType&                                   grid,
                                                const std::vector<char>&                          core,
                                                const datastruct::ConcurrentUnionFind<LabelType>& union_find,
                                                std::vector<LabelType>& component_label) const {
    LabelType next_label = 0;

    for (std::size_t sample_index = 0; sample_index < grid.n_samples(); ++sample_index) {
        if (!core[sample_index]) {
            continue;
        }
        const auto root = union_find.find(static_cast<LabelType>(grid.sample_cell()[sample_index]));
        if (component_label[root] == static_cast<LabelType>(0)) {
            component_label[root] = ++next_label;
        }
    }
}

template <typename GridIndexer>
void GridDBSCAN<GridIndexer>::label_core_samples(const GridType&                                   grid,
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

template <typename GridIndexer>
template <std::size_t NFeatures>
void GridDBSCAN<GridIndexer>::label_border_samples(const GridType&               grid,
                                                   const AdjacencyType&          adjacency,
                                                   const std::vector<char>&      core,
                                                   const std::vector<char>&      cell_has_core_nearby,
                                                   const std::vector<LabelType>& core_label,
                                                   const std::vector<LabelType>& cell_min_label,
                                                   std::vector<LabelType>&       predictions) const {
    const double radius_sq = grid.squared_radius();
    const auto   no_label  = std::numeric_limits<LabelType>::max();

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
            for (auto neighbour_offset = adjacency.neighbour_start()[cell_index];
                 neighbour_offset < adjacency.neighbour_start()[cell_index + 1];
                 ++neighbour_offset) {
                const auto neighbour_cell_index = adjacency.neighbour_cells()[neighbour_offset];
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
                        radius_sq) {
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
