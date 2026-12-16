#pragma once

// DBSCAN: the dispatcher over the two strategies.
//
//     DBSCAN<TreeIndexer>   the tree strategy, over the indexer it is given
//     DBSCAN<GridIndexer>   the grid strategy, over the grid it is given
//     DBSCAN<>              picks one at run time from the dataset
//
// The strategy is a template argument, so switching costs nothing at run time and the rest of the call site
// does not change: both indexers model `radius_index`, and `predict` is `predict` either way. The specialised
// classes (`TreeDBSCAN`, `GridDBSCAN`) stay usable directly for a caller that already holds a structure.
//
// `DBSCAN<>` builds a grid when the feature count is within `max_features` (the grid's limit) and the radius
// is positive, and a tree otherwise. A grid that cannot be built (a cell neighbourhood of more than 2^24
// offsets, more cells than its 64-bit keys address, or more than 2^32 rows or last-axis cells) falls back to
// the tree. The sample count and the thread count do not take part in the choice. The radius is converted to
// the feature type and kept within its range, so a positive radius never rounds to zero.

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Parallel.hpp"
#include "ffcl/common/Views.hpp"

#include "ffcl/common/math/Finite.hpp"

#include "ffcl/datastruct/grid/CellAdjacency.hpp"
#include "ffcl/datastruct/grid/SparseGrid.hpp"
#include "ffcl/datastruct/tree/kdtree/KDTree.hpp"

#include "ffcl/dbscan/GridDBSCAN.hpp"
#include "ffcl/dbscan/Options.hpp"
#include "ffcl/dbscan/TreeDBSCAN.hpp"

#include "ffcl/search/Indexer.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace ffcl {

// What the dispatcher accepts: a structure that models `radius_index`, or `void` for "pick one at run time".
template <typename T>
concept dbscan_index = std::is_void_v<T> || radius_index<T>;

// DBSCAN over a structure the caller names. The structure decides the strategy: a grid runs the cell phases,
// anything else runs the tree phases over its radius search.
template <dbscan_index Indexer = void>
class DBSCAN {
  public:
    using IndexerType     = Indexer;
    using LabelType       = typename Indexer::IndexType;
    using DataType        = typename Indexer::DataType;
    using SamplesViewType = typename Indexer::SamplesViewType;

    // A grid carries its radius as a build parameter, so its options have none; every other structure takes
    // the radius here.
    using Options =
        std::conditional_t<datastruct::grid::grid_index<Indexer>, dbscan::GridOptions, dbscan::TreeOptions<DataType>>;

    DBSCAN() = default;

    explicit DBSCAN(const Options& options);

    DBSCAN(const DBSCAN&) = delete;

    auto set_options(const Options& options) -> DBSCAN&;

    // Labels every sample of a structure that is already built.
    auto predict(Indexer&& indexer) const -> std::vector<LabelType>;

    // Labels every sample of a samples view, building the structure here. The samples must outlive the call.
    auto predict(const SamplesViewType&           samples,
                 const typename Indexer::Options& indexer_options = typename Indexer::Options()) const
        -> std::vector<LabelType>;

  private:
    // Rejects a NaN, infinite or negative radius. A zero radius is valid: only coincident samples are
    // neighbours.
    void validate_radius() const;

    // Rejects a non-finite sample coordinate once, before either strategy reads one.
    static void validate_samples(const SamplesViewType& samples);

    Options options_;
};

// The dispatcher: no structure named, so one is built from the dataset.
template <>
class DBSCAN<void> {
  public:
    using LabelType = std::size_t;
    // The tree's options are a superset of the grid's, and either strategy may run.
    using Options = dbscan::Options<double>;

    DBSCAN() = default;

    explicit DBSCAN(const Options& options);

    DBSCAN(const DBSCAN&) = delete;

    auto set_options(const Options& options) -> DBSCAN&;

    // Labels every sample of a samples view. Up to `max_features` features and for a positive radius the
    // clustering runs on a sparse grid; above that, and when the grid cannot be built, on a tree.
    template <samples_view Samples>
    auto predict(const Samples& samples) const -> std::vector<LabelType>;

    // The same, with the options of the tree built for the fallback path.
    template <samples_view Samples>
    auto predict(const Samples&                                                               samples,
                 const typename datastruct::KDTree<std::span<std::size_t>, Samples>::Options& tree_options) const
        -> std::vector<LabelType>;

  private:
    void validate_radius() const;

    Options options_;
};

// ---------------------------------------------------------------------------------------------------------------
// DBSCAN over a named structure
// ---------------------------------------------------------------------------------------------------------------

template <dbscan_index Indexer>
DBSCAN<Indexer>::DBSCAN(const Options& options)
  : options_{options} {}

template <dbscan_index Indexer>
auto DBSCAN<Indexer>::set_options(const Options& options) -> DBSCAN& {
    options_ = options;
    return *this;
}

template <dbscan_index Indexer>
void DBSCAN<Indexer>::validate_radius() const {
    if constexpr (!datastruct::grid::grid_index<Indexer>) {
        if (!common::is_finite_value(options_.radius_) || options_.radius_ < static_cast<DataType>(0)) {
            throw std::invalid_argument(
                "FFCL: DBSCAN needs a finite, non-negative radius. Filter non-finite samples instead of widening "
                "the radius around them.");
        }
    }
}

template <dbscan_index Indexer>
void DBSCAN<Indexer>::validate_samples(const SamplesViewType& samples) {
#if FFCL_VALIDATE_INPUT == 1
    common::validate_finite_samples(samples);
#else
    (void)samples;
#endif
}

template <dbscan_index Indexer>
auto DBSCAN<Indexer>::predict(Indexer&& indexer) const -> std::vector<LabelType> {
    validate_radius();

    if constexpr (datastruct::grid::grid_index<Indexer>) {
        return dbscan::GridDBSCAN<Indexer>(options_).predict(indexer);
    } else {
        return dbscan::TreeDBSCAN<Indexer>(options_).predict(indexer);
    }
}

template <dbscan_index Indexer>
auto DBSCAN<Indexer>::predict(const SamplesViewType& samples, const typename Indexer::Options& indexer_options) const
    -> std::vector<LabelType> {
    validate_radius();

    const std::size_t n_samples = ffcl::n_samples(samples);

    if (n_samples == 0) {
        return std::vector<LabelType>{};
    }
    validate_samples(samples);

    if constexpr (datastruct::grid::grid_index<Indexer>) {
        auto grid = Indexer{};
        if (!grid.build(samples, indexer_options)) {
            throw std::invalid_argument(
                "FFCL: the grid cannot be built for these samples. Check the radius, the feature count against "
                "the grid's limit, and the extent against the 64-bit key limit.");
        }
        return dbscan::GridDBSCAN<Indexer>(options_).predict(grid);
    } else {
        auto indices = std::vector<LabelType>(n_samples);
        std::iota(indices.begin(), indices.end(), static_cast<LabelType>(0));

        using IndicesType = typename Indexer::IndicesType;

        auto indexer = Indexer(IndicesType(indices), samples, indexer_options);

        return dbscan::TreeDBSCAN<Indexer>(options_).predict(indexer);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// DBSCAN with the structure chosen at run time
// ---------------------------------------------------------------------------------------------------------------

inline DBSCAN<void>::DBSCAN(const Options& options)
  : options_{options} {}

inline auto DBSCAN<void>::set_options(const Options& options) -> DBSCAN& {
    options_ = options;
    return *this;
}

inline void DBSCAN<void>::validate_radius() const {
    if (!common::is_finite_value(options_.radius_) || options_.radius_ < 0.0) {
        throw std::invalid_argument(
            "FFCL: DBSCAN needs a finite, non-negative radius. Filter non-finite samples instead of widening the "
            "radius around them.");
    }
}

template <samples_view Samples>
auto DBSCAN<void>::predict(const Samples& samples) const -> std::vector<LabelType> {
    return predict(samples, typename datastruct::KDTree<std::span<std::size_t>, Samples>::Options());
}

template <samples_view Samples>
auto DBSCAN<void>::predict(const Samples&                                                               samples,
                           const typename datastruct::KDTree<std::span<std::size_t>, Samples>::Options& tree_options)
    const -> std::vector<LabelType> {
    validate_radius();

    const std::size_t n_samples  = ffcl::n_samples(samples);
    const std::size_t n_features = ffcl::n_features(samples);

    if (n_samples == 0) {
        return std::vector<LabelType>{};
    }
    // Both paths below assume finite coordinates: the grid derives cell keys from them and the tree splits on
    // them. With validation on, reject non-finite samples once here so neither path has to; with it off, finite
    // coordinates are the caller's precondition.
#if FFCL_VALIDATE_INPUT == 1
    common::validate_finite_samples(samples);
#endif

    using DataType     = feature_type_t<Samples>;
    using TreeType     = datastruct::KDTree<std::span<std::size_t>, Samples>;
    using TreeOptionsT = dbscan::TreeOptions<DataType>;

    // The radius the structures are built for, in the samples' own feature type. A radius above that type's
    // range would not convert (and would make the grid's cells infinite), and a positive one below its smallest
    // value would round to zero and stop duplicates from being neighbours, so both are kept within the range.
    const auto radius =
        options_.radius_ >= static_cast<double>(std::numeric_limits<DataType>::max())
            ? std::numeric_limits<DataType>::max()
            : std::max(static_cast<DataType>(options_.radius_),
                       options_.radius_ > 0.0 ? std::numeric_limits<DataType>::denorm_min() : static_cast<DataType>(0));

    // The grid is only built when it can apply: a positive radius and no more features than it handles. A
    // static feature extent above the limit discards the grid path at compile time, so the grid is not even
    // instantiated for it.
    if constexpr (static_n_features_v<Samples> == dynamic_extent ||
                  static_n_features_v<Samples> <= datastruct::grid::kMaxGridFeatures) {
        using GridType    = datastruct::grid::SparseGrid<Samples>;
        using GridOptions = typename GridType::Options;

        if (n_features > 0 && n_features <= options_.max_features_ && radius > static_cast<DataType>(0)) {
            auto grid = GridType{};
            if (grid.build(samples, GridOptions().radius(radius).max_features(options_.max_features_))) {
                return dbscan::GridDBSCAN<GridType>(dbscan::GridOptions()
                                                        .min_samples(options_.min_samples_)
                                                        .min_parallel_samples(options_.min_parallel_samples_))
                    .predict(grid);
            }
        }
    }

    auto indices = std::vector<LabelType>(n_samples);
    std::iota(indices.begin(), indices.end(), static_cast<LabelType>(0));

    auto tree = TreeType(std::span<std::size_t>(indices), samples, tree_options);

    return dbscan::TreeDBSCAN<TreeType>(TreeOptionsT()
                                            .min_samples(options_.min_samples_)
                                            .radius(radius)
                                            .min_parallel_samples(options_.min_parallel_samples_)
                                            .max_features(options_.max_features_))
        .predict(tree);
}

}  // namespace ffcl
