#pragma once

// The grid path of DBSCAN.
//
// The samples are bucketed into a sparse grid of cells whose diagonal is below the radius, so every
// pair of samples in one cell is a neighbour without any distance computation. Core samples are found
// cell by cell, connected with a union-find over core cells, and the labels are assigned afterwards:
// core samples take their component's label, the others take the label of the earliest component that
// reaches them, or stay noise.
//
// `GridDBSCAN` is the narrow interface the caller uses: `build` buckets the samples and `predict`
// labels them. `build` returns false when the grid path does not apply, which is the caller's signal
// to use the tree instead.

#include "ffcl/common/Parallel.hpp"
#include "ffcl/common/Utils.hpp"

#include "ffcl/common/math/heuristics/Distances.hpp"

#include "ffcl/datastruct/ConcurrentUnionFind.hpp"
#include "ffcl/datastruct/grid/CellAdjacency.hpp"
#include "ffcl/datastruct/grid/CellStencil.hpp"
#include "ffcl/datastruct/grid/SparseGrid.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

namespace ffcl::dbscan {

// The grid path handles at most this many features; the tree handles the rest.
inline constexpr std::size_t kMaxGridFeatures = datastruct::grid::kMaxGridFeatures;

// Below this many samples the thread team costs more than the loop it splits.
inline constexpr std::size_t kMinParallelSamples = 1024;

template <typename LabelType, typename DataType, typename SamplesIterator>
class GridDBSCAN {
  public:
    using GridType      = datastruct::grid::SparseGrid<SamplesIterator, DataType>;
    using AdjacencyType = datastruct::grid::CellAdjacency<GridType>;

    static_assert(std::is_trivial_v<LabelType>, "LabelType must be trivial.");
    static_assert(std::is_trivial_v<DataType>, "DataType must be trivial.");
    static_assert(common::is_random_access_iterator_v<SamplesIterator>,
                  "SamplesIterator must be a random access iterator");

    GridDBSCAN(std::size_t min_samples, DataType radius);

    // Buckets the samples and builds the cell adjacency. Returns false when the grid path does not
    // apply: more than `kMaxGridFeatures` features, a zero radius, or a padded grid whose keys would
    // not fit in 64 bits.
    auto build(SamplesIterator samples_range_first, std::size_t n_samples, std::size_t n_features) -> bool;

    // Labels the samples of the built grid.
    auto predict() const -> std::vector<LabelType>;

  private:
    auto predict(const GridType& grid, const AdjacencyType& adjacency) const -> std::vector<LabelType>;

    // The three phases that measure distances, with the grid's feature count fixed at compile time.
    // Choosing it once per run keeps the distance function out of the inner loops; a run-time choice
    // there becomes a call per pair as soon as the compiler stops inlining it.
    template <std::size_t NFeatures>
    auto predict_n(const GridType& grid, const AdjacencyType& adjacency) const -> std::vector<LabelType>;

    // Squared Euclidean distance between two samples of the grid, in the grid's own feature count.
    template <std::size_t NFeatures>
    auto squared_distance(const GridType& grid, std::size_t left_index, std::size_t right_index) const -> DataType;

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
    void connect_core_cells(const GridType&                              grid,
                            const AdjacencyType&                         adjacency,
                            const std::vector<char>&                     core,
                            const std::vector<char>&                     cell_has_core,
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

    GridType      grid_;
    AdjacencyType adjacency_;
    std::size_t   min_samples_;
    DataType      radius_;
};

template <typename LabelType, typename DataType, typename SamplesIterator>
GridDBSCAN<LabelType, DataType, SamplesIterator>::GridDBSCAN(const std::size_t min_samples, const DataType radius)
  : min_samples_{min_samples}
  , radius_{radius} {}

template <typename LabelType, typename DataType, typename SamplesIterator>
auto GridDBSCAN<LabelType, DataType, SamplesIterator>::build(const SamplesIterator samples_range_first,
                                                             const std::size_t      n_samples,
                                                             const std::size_t      n_features) -> bool {
    if (n_features == 0 || n_features > kMaxGridFeatures || !(radius_ > static_cast<DataType>(0))) {
        return false;
    }
    // The grid keys are computed from the coordinates, so a NaN or an infinity would land in an
    // arbitrary cell (or in undefined behaviour on the key cast). Reject it here rather than bucket it.
    common::validate_finite_samples(samples_range_first,
                                    samples_range_first + static_cast<std::ptrdiff_t>(n_samples * n_features));

    if (!grid_.build(samples_range_first, n_samples, n_features, radius_)) {
        return false;
    }
    const auto stencil = datastruct::grid::CellStencil(
        grid_.dim(), grid_.reach(), grid_.gap_limit(), grid_.strides(), grid_.row_strides());
    adjacency_.build(grid_, stencil);

    return true;
}

template <typename LabelType, typename DataType, typename SamplesIterator>
auto GridDBSCAN<LabelType, DataType, SamplesIterator>::predict() const -> std::vector<LabelType> {
    return predict(grid_, adjacency_);
}

template <typename LabelType, typename DataType, typename SamplesIterator>
auto GridDBSCAN<LabelType, DataType, SamplesIterator>::predict(const GridType&      grid,
                                                               const AdjacencyType& adjacency) const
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

template <typename LabelType, typename DataType, typename SamplesIterator>
template <std::size_t NFeatures>
auto GridDBSCAN<LabelType, DataType, SamplesIterator>::predict_n(const GridType&      grid,
                                                                 const AdjacencyType& adjacency) const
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
    label_border_samples<NFeatures>(
        grid, adjacency, core, cell_has_core_nearby, core_label, cell_min_label, predictions);

    return predictions;
}

template <typename LabelType, typename DataType, typename SamplesIterator>
template <std::size_t NFeatures>
auto GridDBSCAN<LabelType, DataType, SamplesIterator>::squared_distance(const GridType&   grid,
                                                                        const std::size_t left_index,
                                                                        const std::size_t right_index) const
    -> DataType {
    // The library's distance. It is the same one the balls, KMeans and the tree DBSCAN use, so the grid
    // and the tree agree on what a neighbour is for every feature type.
    const auto left  = grid.features_of(left_index);
    const auto right = grid.features_of(right_index);

    if constexpr (NFeatures == 0) {
        return common::math::heuristics::squared_auto_distance(left, left + grid.dim(), right, right + grid.dim());

    } else {
        return common::math::heuristics::squared_auto_distance_n<NFeatures, DataType>(left, right);
    }
}

template <typename LabelType, typename DataType, typename SamplesIterator>
template <std::size_t NFeatures>
auto GridDBSCAN<LabelType, DataType, SamplesIterator>::mark_core_samples(const GridType&      grid,
                                                                         const AdjacencyType& adjacency,
                                                                         std::vector<char>&   core,
                                                                         std::vector<char>&   cell_is_dense) const
    -> bool {
    const std::size_t min_samples = min_samples_;
    const DataType    radius_sq   = radius_ * radius_;
    const std::size_t n_cells     = grid.size();

    common::parallel_for_indices(n_cells, kMinParallelSamples, [&](const std::size_t cell) {
        cell_is_dense[cell] = grid.cell_size(cell) > min_samples ? char{1} : char{0};
    });

    const auto total_candidates = common::parallel_sum_indices(
        n_cells, kMinParallelSamples, 0.0, [&](const std::size_t cell) {
            auto candidates = static_cast<double>(grid.cell_size(cell));
            for (auto neighbour = adjacency.neighbour_start()[cell];
                 neighbour < adjacency.neighbour_start()[cell + 1];
                 ++neighbour) {
                candidates += static_cast<double>(grid.cell_size(adjacency.neighbour_cells()[neighbour]));
            }
            return candidates;
        });

    // When the neighbourhood of a cell holds no more samples than `min_samples` on average, most cells
    // cannot produce a core point at all and the count can stop as soon as the remaining candidates
    // cannot reach the threshold. On denser data that bookkeeping only costs time, so it is skipped.
    const bool use_bounds = total_candidates / static_cast<double>(n_cells) <= static_cast<double>(min_samples);

    // Every cell writes the flags of its own samples only, so the cells are independent.
    common::parallel_for_indices(n_cells, kMinParallelSamples, [&](const std::size_t cell) {
        const auto begin     = grid.cell_start()[cell];
        const auto end       = grid.cell_start()[cell + 1];
        const auto cell_size = end - begin;

        if (cell_is_dense[cell]) {
            for (auto item = begin; item < end; ++item) {
                core[grid.cell_items()[item]] = 1;
            }
            return;
        }

        auto neighbourhood_size = cell_size;
        if (use_bounds) {
            for (auto neighbour = adjacency.neighbour_start()[cell];
                 neighbour < adjacency.neighbour_start()[cell + 1];
                 ++neighbour) {
                neighbourhood_size += grid.cell_size(adjacency.neighbour_cells()[neighbour]);
            }
            // The whole neighbourhood cannot hold enough samples: every sample of the cell is noise.
            if (neighbourhood_size <= min_samples) {
                return;
            }
        }

        for (auto item = begin; item < end; ++item) {
            const auto sample_index    = grid.cell_items()[item];
            auto       neighbour_count = cell_size;
            if (neighbour_count > min_samples) {
                core[sample_index] = 1;
                continue;
            }
            // candidates of the neighbouring cells that have not been looked at yet
            auto remaining = use_bounds ? neighbourhood_size - cell_size : std::size_t{0};
            for (auto neighbour = adjacency.neighbour_start()[cell];
                 neighbour < adjacency.neighbour_start()[cell + 1];
                 ++neighbour) {
                const auto neighbour_cell = adjacency.neighbour_cells()[neighbour];
                for (auto other = grid.cell_start()[neighbour_cell]; other < grid.cell_start()[neighbour_cell + 1];
                     ++other) {
                    if (squared_distance<NFeatures>(grid, sample_index, grid.cell_items()[other]) < radius_sq) {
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
                    remaining -= grid.cell_size(neighbour_cell);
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

template <typename LabelType, typename DataType, typename SamplesIterator>
void GridDBSCAN<LabelType, DataType, SamplesIterator>::mark_core_cells(const GridType&           grid,
                                                                       const std::vector<char>&  core,
                                                                       std::vector<char>&        cell_has_core) const {
    for (std::size_t sample_index = 0; sample_index < grid.n_samples(); ++sample_index) {
        if (core[sample_index]) {
            cell_has_core[grid.sample_cell()[sample_index]] = 1;
        }
    }
}

template <typename LabelType, typename DataType, typename SamplesIterator>
void GridDBSCAN<LabelType, DataType, SamplesIterator>::mark_cells_near_core(const GridType&          grid,
                                                                            const AdjacencyType&     adjacency,
                                                                            const std::vector<char>& cell_has_core,
                                                                            const bool               use_bounds,
                                                                            std::vector<char>& cell_has_core_nearby)
    const {
    if (!use_bounds) {
        return;
    }
    for (std::size_t cell = 0; cell < grid.size(); ++cell) {
        if (!cell_has_core[cell]) {
            continue;
        }
        cell_has_core_nearby[cell] = 1;
        for (auto neighbour = adjacency.neighbour_start()[cell]; neighbour < adjacency.neighbour_start()[cell + 1];
             ++neighbour) {
            cell_has_core_nearby[adjacency.neighbour_cells()[neighbour]] = 1;
        }
    }
}

template <typename LabelType, typename DataType, typename SamplesIterator>
template <std::size_t NFeatures>
void GridDBSCAN<LabelType, DataType, SamplesIterator>::connect_core_cells(
    const GridType&                              grid,
    const AdjacencyType&                         adjacency,
    const std::vector<char>&                     core,
    const std::vector<char>&                     cell_has_core,
    datastruct::ConcurrentUnionFind<LabelType>& union_find) const {
    const DataType radius_sq = radius_ * radius_;

    // All core samples of a cell are within the radius of each other, so they form a clique and the
    // union-find can run over cells instead of samples. The neighbour lists are symmetric, so only the
    // pairs with the larger cell index are visited and each pair of neighbouring cells is handled once.
    // As soon as one core pair of two cells is within the radius the cells are connected and the
    // remaining pairs cannot change that, so the scan stops. A cell only ever merges with a larger one,
    // which the lock-free union-find handles concurrently.
    common::parallel_for_indices(grid.size(), kMinParallelSamples, [&](const std::size_t cell) {
        if (!cell_has_core[cell]) {
            return;
        }
        for (auto neighbour = adjacency.neighbour_start()[cell]; neighbour < adjacency.neighbour_start()[cell + 1];
             ++neighbour) {
            const auto neighbour_cell = adjacency.neighbour_cells()[neighbour];
            if (neighbour_cell <= cell || !cell_has_core[neighbour_cell]) {
                continue;
            }
            if (union_find.find(static_cast<LabelType>(cell)) ==
                union_find.find(static_cast<LabelType>(neighbour_cell))) {
                continue;
            }
            bool connected = false;
            for (auto item = grid.cell_start()[cell]; item < grid.cell_start()[cell + 1] && !connected; ++item) {
                const auto sample_index = grid.cell_items()[item];
                if (!core[sample_index]) {
                    continue;
                }
                for (auto neighbour_item = grid.cell_start()[neighbour_cell];
                     neighbour_item < grid.cell_start()[neighbour_cell + 1];
                     ++neighbour_item) {
                    const auto neighbour_index = grid.cell_items()[neighbour_item];
                    if (!core[neighbour_index]) {
                        continue;
                    }
                    if (squared_distance<NFeatures>(grid, sample_index, neighbour_index) < radius_sq) {
                        union_find.merge(static_cast<LabelType>(cell), static_cast<LabelType>(neighbour_cell));
                        connected = true;
                        break;
                    }
                }
            }
        }
    });
}

template <typename LabelType, typename DataType, typename SamplesIterator>
void GridDBSCAN<LabelType, DataType, SamplesIterator>::number_components(
    const GridType&                                   grid,
    const std::vector<char>&                          core,
    const datastruct::ConcurrentUnionFind<LabelType>& union_find,
    std::vector<LabelType>&                           component_label) const {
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

template <typename LabelType, typename DataType, typename SamplesIterator>
void GridDBSCAN<LabelType, DataType, SamplesIterator>::label_core_samples(
    const GridType&                                   grid,
    const std::vector<char>&                          core,
    const datastruct::ConcurrentUnionFind<LabelType>& union_find,
    const std::vector<LabelType>&                     component_label,
    std::vector<LabelType>&                           core_label,
    std::vector<LabelType>&                           cell_min_label,
    std::vector<LabelType>&                           predictions) const {
    common::parallel_for_indices(grid.n_samples(), kMinParallelSamples, [&](const std::size_t sample_index) {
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

template <typename LabelType, typename DataType, typename SamplesIterator>
template <std::size_t NFeatures>
void GridDBSCAN<LabelType, DataType, SamplesIterator>::label_border_samples(
    const GridType&               grid,
    const AdjacencyType&          adjacency,
    const std::vector<char>&      core,
    const std::vector<char>&      cell_has_core_nearby,
    const std::vector<LabelType>& core_label,
    const std::vector<LabelType>& cell_min_label,
    std::vector<LabelType>&       predictions) const {
    const DataType radius_sq = radius_ * radius_;
    const auto     no_label  = std::numeric_limits<LabelType>::max();

    common::parallel_for_indices(grid.n_samples(), kMinParallelSamples, [&](const std::size_t sample_index) {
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
            for (auto neighbour = adjacency.neighbour_start()[cell_index];
                 neighbour < adjacency.neighbour_start()[cell_index + 1];
                 ++neighbour) {
                const auto neighbour_cell = adjacency.neighbour_cells()[neighbour];
                if (cell_min_label[neighbour_cell] >= best_label) {
                    continue;
                }
                for (auto neighbour_item = grid.cell_start()[neighbour_cell];
                     neighbour_item < grid.cell_start()[neighbour_cell + 1];
                     ++neighbour_item) {
                    const auto neighbour_index = grid.cell_items()[neighbour_item];
                    if (!core[neighbour_index]) {
                        continue;
                    }
                    if (squared_distance<NFeatures>(grid, sample_index, neighbour_index) < radius_sq) {
                        best_label = std::min(best_label, core_label[neighbour_index]);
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
