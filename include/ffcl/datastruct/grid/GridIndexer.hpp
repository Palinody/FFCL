#pragma once

// A sparse grid exposed as an indexer.
//
// The grid datastructure is built once by the client and passed to an algorithm exactly as a tree is:
// it names its index, data and iterator types, offers the sample count, the feature count and the
// feature ranges, and answers a radius query. It models the `radius_index` capability (`range_search`)
// and not the `knn_index` one, so an algorithm that needs k-nearest neighbours rejects it at compile
// time.
//
// The cells are sized from the radius in `Options`, which is therefore a property of the index: a query
// radius passed to `range_search` has to be the one the grid was built with.

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/math/Finite.hpp"

#include "ffcl/common/math/heuristics/Distances.hpp"

#include "ffcl/datastruct/grid/CellAdjacency.hpp"
#include "ffcl/datastruct/grid/CellStencil.hpp"
#include "ffcl/datastruct/grid/SparseGrid.hpp"

#include <cstddef>
#include <iterator>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ffcl::datastruct::grid {

template <typename SamplesIterator>
class GridIndexer {
  public:
    using SamplesIteratorType = SamplesIterator;
    using DataType            = typename std::iterator_traits<SamplesIterator>::value_type;

    static_assert(common::is_random_access_iterator_v<SamplesIteratorType>,
                  "SamplesIterator must be a random access iterator");
    static_assert(std::is_arithmetic_v<DataType>, "the feature type must be arithmetic");

    using IndexType = std::size_t;
    // The grid owns its sample indices, so the iterator type is the one of that array. It is named for
    // interface parity with a tree index; nothing in the grid path reads it.
    using IndicesIteratorType = typename std::vector<IndexType>::const_iterator;

    using GridType      = SparseGrid<SamplesIteratorType>;
    using AdjacencyType = CellAdjacency<GridType>;
    using StencilType   = CellStencil;

    struct Options {
        Options& radius(DataType radius) {
            radius_         = radius;
            squared_radius_ = static_cast<double>(radius) * static_cast<double>(radius);
            radius_is_set_  = true;
            return *this;
        }

        // The largest feature count the grid is built for.
        Options& max_features(std::size_t max_features) {
            max_features_ = max_features;
            return *this;
        }

        // Below this many samples the thread team costs more than the loop it splits.
        Options& min_parallel_samples(std::size_t min_parallel_samples) {
            min_parallel_samples_ = min_parallel_samples;
            return *this;
        }

        static constexpr DataType default_radius() {
            if constexpr (std::is_floating_point_v<DataType>) {
                return static_cast<DataType>(0.1);
            } else {
                return static_cast<DataType>(1);
            }
        }

        DataType    radius_               = default_radius();
        double      squared_radius_       = static_cast<double>(radius_) * static_cast<double>(radius_);
        bool        radius_is_set_        = false;
        std::size_t max_features_         = kMaxGridFeatures;
        std::size_t min_parallel_samples_ = kMinParallelSamples;
    };

    GridIndexer() = default;

    // Buckets the samples and builds the cell adjacency. Throws `std::invalid_argument` when the grid
    // does not apply: integral features (their Manhattan metric does not fit the Euclidean cells, see
    // `SparseGrid::build`), no sample, no features, more than `options.max_features_`, a non-positive radius, a
    // padded grid whose keys would not fit in 64 bits, or one with more than 2^32 - 1 rows or cells along
    // its last axis.
    GridIndexer(SamplesIterator samples_range_first,
                SamplesIterator samples_range_last,
                std::size_t     n_features,
                const Options&  options = Options());

    // The cheap part of the constructor's check, for a caller that wants to pick a structure before
    // building it. A grid can still fail to build on the data (a key that does not fit in 64 bits).
    static auto can_build(std::size_t n_features, DataType radius, const Options& options = Options()) -> bool;

    auto options() const -> const Options&;

    auto n_samples() const -> std::size_t;

    auto n_features() const -> std::size_t;

    auto features_range_first(std::size_t sample_index) const -> SamplesIteratorType;

    auto features_range_last(std::size_t sample_index) const -> SamplesIteratorType;

    auto radius() const -> DataType;

    auto squared_radius() const -> double;

    auto grid() const -> const GridType&;

    auto adjacency() const -> const AdjacencyType&;

    auto stencil() const -> const StencilType&;

    // The radius capability DBSCAN is written against. The query must be a sample of the grid: the
    // cell neighbourhood is found from the sample's cell, which only exists for a bucketed sample. The
    // radius must be the one the grid was built with: the cells and their neighbourhood are sized from it,
    // so another radius would silently return samples beyond it or miss some within it. It throws
    // std::invalid_argument otherwise, and for a query whose feature count is not the grid's.
    template <typename Output>
    auto range_search(SamplesIteratorType query_first,
                      SamplesIteratorType query_last,
                      DataType            radius,
                      Output&&            output) const -> bool;

  private:
    auto squared_distance(std::size_t left_sample_index, std::size_t right_sample_index) const -> DataType;

    Options       options_;
    GridType      grid_;
    StencilType   stencil_;
    AdjacencyType adjacency_;
};

template <typename SamplesIterator>
GridIndexer<SamplesIterator>::GridIndexer(const SamplesIterator samples_range_first,
                                          const SamplesIterator samples_range_last,
                                          const std::size_t     n_features,
                                          const Options&        options)
  : options_{options} {
    common::validate_sample_shape(samples_range_first, samples_range_last, n_features);
#if FFCL_VALIDATE_INPUT == 1
    // The grid keys are computed from the coordinates, so a NaN or an infinity would land in an
    // arbitrary cell (or in undefined behaviour on the key cast). Reject it here rather than bucket it.
    common::validate_finite_samples(samples_range_first, samples_range_last);
#endif
    auto grid_options = typename GridType::Options().radius(options_.radius_).max_features(options_.max_features_);

    if (!grid_.build(samples_range_first, samples_range_last, n_features, grid_options)) {
        throw std::invalid_argument(
            "FFCL: the grid index needs floating-point features, at least one sample, at least one feature, at "
            "most `max_features` features, a positive radius, a cell neighbourhood of at most 2^24 offsets, a padded "
            "grid whose keys fit in 64 bits, and fewer than 2^32 rows and cells along the last axis.");
    }
    stencil_ = StencilType(StencilType::Options()
                               .dim(grid_.dim())
                               .reach(grid_.reach())
                               .gap_limit(grid_.gap_limit())
                               .strides(grid_.strides())
                               .row_strides(grid_.row_strides()));
    adjacency_.build(grid_,
                     stencil_,
                     typename AdjacencyType::Options().min_parallel_samples(options_.min_parallel_samples_));
}

template <typename SamplesIterator>
auto GridIndexer<SamplesIterator>::can_build(const std::size_t n_features,
                                             const DataType    radius,
                                             const Options&    options) -> bool {
    // An infinite radius passes `radius > 0` but makes the cell width infinite, so the reach below is a
    // NaN that a cast to std::size_t turns into undefined behaviour. A non-finite radius is refused here
    // and the caller falls back to the tree, which rejects it with std::invalid_argument.
    return std::is_floating_point_v<DataType> && n_features != 0 && n_features <= options.max_features_ &&
           radius > static_cast<DataType>(0) && common::is_finite_value(radius);
}

template <typename SamplesIterator>
auto GridIndexer<SamplesIterator>::options() const -> const Options& {
    return options_;
}

template <typename SamplesIterator>
auto GridIndexer<SamplesIterator>::n_samples() const -> std::size_t {
    return grid_.n_samples();
}

template <typename SamplesIterator>
auto GridIndexer<SamplesIterator>::n_features() const -> std::size_t {
    return grid_.dim();
}

template <typename SamplesIterator>
auto GridIndexer<SamplesIterator>::features_range_first(const std::size_t sample_index) const -> SamplesIteratorType {
    return grid_.features_of(sample_index);
}

template <typename SamplesIterator>
auto GridIndexer<SamplesIterator>::features_range_last(const std::size_t sample_index) const -> SamplesIteratorType {
    return grid_.features_of(sample_index) + static_cast<std::ptrdiff_t>(grid_.dim());
}

template <typename SamplesIterator>
auto GridIndexer<SamplesIterator>::radius() const -> DataType {
    return grid_.radius();
}

template <typename SamplesIterator>
auto GridIndexer<SamplesIterator>::squared_radius() const -> double {
    return grid_.squared_radius();
}

template <typename SamplesIterator>
auto GridIndexer<SamplesIterator>::grid() const -> const GridType& {
    return grid_;
}

template <typename SamplesIterator>
auto GridIndexer<SamplesIterator>::adjacency() const -> const AdjacencyType& {
    return adjacency_;
}

template <typename SamplesIterator>
auto GridIndexer<SamplesIterator>::stencil() const -> const StencilType& {
    return stencil_;
}

template <typename SamplesIterator>
auto GridIndexer<SamplesIterator>::squared_distance(const std::size_t left_sample_index,
                                                    const std::size_t right_sample_index) const -> DataType {
    const auto left_features  = grid_.features_of(left_sample_index);
    const auto right_features = grid_.features_of(right_sample_index);

    return common::math::heuristics::squared_auto_distance(left_features,
                                                           left_features + grid_.dim(),
                                                           right_features,
                                                           right_features + grid_.dim());
}

template <typename SamplesIterator>
template <typename Output>
auto GridIndexer<SamplesIterator>::range_search(const SamplesIteratorType query_first,
                                                const SamplesIteratorType query_last,
                                                const DataType            radius,
                                                Output&&                  output) const -> bool {
    static_assert(std::is_invocable_r_v<bool, Output&, IndexType>,
                  "Output must be callable as output(sample_index) and return whether to stop");
    if (static_cast<std::size_t>(std::distance(query_first, query_last)) != grid_.dim()) {
        throw std::invalid_argument("FFCL: the query must have as many features as the grid index.");
    }
    // A NaN radius is tested on its bits: under -ffast-math the comparisons alone would let it through.
    if (!common::is_finite_value(radius) || !(radius >= grid_.radius() && radius <= grid_.radius())) {
        throw std::invalid_argument("FFCL: a grid index answers only the radius it was built with.");
    }
    const auto  query_index    = static_cast<std::size_t>(query_first - grid_.samples_range_first()) / grid_.dim();
    const auto  cell_index     = grid_.sample_cell()[query_index];
    const auto  squared_radius = static_cast<double>(radius) * static_cast<double>(radius);
    const auto& cell_items     = grid_.cell_items();
    const auto& cell_start     = grid_.cell_start();

    // Every sample of the query's own cell is within the radius: the cell diagonal is below it.
    for (auto item_index = cell_start[cell_index]; item_index < cell_start[cell_index + 1]; ++item_index) {
        if (output(static_cast<IndexType>(cell_items[item_index]))) {
            return true;
        }
    }
    const auto& neighbour_start = adjacency_.neighbour_start();
    const auto& neighbour_cells = adjacency_.neighbour_cells();

    for (auto neighbour = neighbour_start[cell_index]; neighbour < neighbour_start[cell_index + 1]; ++neighbour) {
        const auto neighbour_cell_index = neighbour_cells[neighbour];

        for (auto item_index = cell_start[neighbour_cell_index]; item_index < cell_start[neighbour_cell_index + 1];
             ++item_index) {
            const auto neighbour_sample_index = cell_items[item_index];

            if (static_cast<double>(squared_distance(query_index, neighbour_sample_index)) < squared_radius &&
                output(static_cast<IndexType>(neighbour_sample_index))) {
                return true;
            }
        }
    }
    return false;
}

}  // namespace ffcl::datastruct::grid
