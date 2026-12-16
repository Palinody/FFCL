#pragma once

// DBSCAN, dispatching to the strategy the indexer calls for.
//
// `DBSCAN<Indexer>` picks its strategy from the indexer type: `TreeDBSCAN` for an indexer-generic structure,
// the specialised `GridDBSCAN` for a grid. Both satisfy the `radius_index` capability, so the call site is
// the same. Given a tree over the whole dataset, it still clusters on a grid built from the same samples
// when the grid applies (floating-point features, at most `max_features_`, a positive radius). `DBSCAN<>`
// has no indexer type: it reads the feature type, the feature count and the radius, picks the grid or the
// tree at run time and builds the index itself. The thread count then picks the algorithm inside
// `TreeDBSCAN`.
//
// The specialised strategies stay usable directly by a client that already holds the structure.

#include "ffcl/common/Parallel.hpp"
#include "ffcl/common/Utils.hpp"

#include "ffcl/common/math/Finite.hpp"

#include "ffcl/datastruct/grid/GridIndexer.hpp"
#include "ffcl/datastruct/tree/kdtree/KDTree.hpp"

#include "ffcl/dbscan/GridDBSCAN.hpp"
#include "ffcl/dbscan/Options.hpp"
#include "ffcl/dbscan/TreeDBSCAN.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ffcl {

template <typename Indexer = void>
class DBSCAN;

template <typename Indexer>
class DBSCAN {
  public:
    using IndexerType         = Indexer;
    using LabelType           = typename Indexer::IndexType;
    using DataType            = typename Indexer::DataType;
    using SamplesIteratorType = typename Indexer::SamplesIteratorType;
    using Options             = dbscan::Options<DataType>;

    static_assert(common::is_radius_index_v<Indexer>,
                  "Indexer must provide n_samples(), n_features(), features_range_first()/last() and "
                  "range_search(query_first, query_last, radius, output)");
    static_assert(std::is_trivial_v<LabelType>, "LabelType must be trivial.");
    static_assert(std::is_trivial_v<DataType>, "DataType must be trivial.");

    // The grid has its own cell-level phases; every other radius index runs the generic frontier and
    // three-phase algorithms.
    using Strategy =
        std::conditional_t<common::is_grid_index_v<Indexer>, dbscan::GridDBSCAN<Indexer>, dbscan::TreeDBSCAN<Indexer>>;

    DBSCAN() = default;

    DBSCAN(const Options& options);

    DBSCAN(const DBSCAN&) = delete;

    DBSCAN<Indexer>& set_options(const Options& options);

    /**
     * @brief Predicts the cluster label of every sample the indexer covers.
     *
     * The labels are indexed by sample index over the whole dataset; the samples the indexer does not
     * cover stay noise. The result has one label per indexed sample, in ascending sample index.
     *
     * A tree indexer over the whole dataset takes the grid path when the grid applies (floating-point
     * features, at most `Options::max_features_` of them, a positive radius); a grid indexer always
     * takes the grid path.
     *
     * @param indexer the indexer that was used to index the dataset
     * @return auto std::vector<LabelType> with one label per indexed sample
     * @throws std::invalid_argument if the radius is negative or non-finite, or if it differs from the
     * radius a grid indexer was built with
     */
    auto predict(const Indexer& indexer) const -> std::vector<LabelType>;

    /**
     * @brief Predicts the cluster label of every sample of a flat sample array.
     *
     * The indexer is built here, and only when it is needed: the grid path works on the samples
     * directly. The tree is built for more than `Options::max_features_` features, for integral
     * features, for a radius of zero, and for a grid too large to index (keys beyond 64 bits, rows or
     * last-axis cells beyond 32 bits).
     *
     * @param samples_range_first first element of the flat, row-major sample array
     * @param samples_range_last one past the last element of the sample array
     * @param n_features number of features per sample
     * @param indexer_options options of the indexer built for the tree path
     * @return auto std::vector<LabelType> with one label per sample
     * @throws std::invalid_argument if the radius is negative or non-finite
     */
    auto predict(SamplesIteratorType              samples_range_first,
                 SamplesIteratorType              samples_range_last,
                 std::size_t                      n_features,
                 const typename Indexer::Options& indexer_options = typename Indexer::Options()) const
        -> std::vector<LabelType>;

  private:
    // The grid fallback of the tree path. Empty when the grid does not apply or cannot be built.
    auto predict_with_grid(const Indexer& indexer) const -> std::optional<std::vector<LabelType>>;

    auto predict_with_grid_from_samples(SamplesIteratorType samples_range_first,
                                        SamplesIteratorType samples_range_last,
                                        std::size_t         n_features) const -> std::optional<std::vector<LabelType>>;

    Strategy strategy_;
};

template <typename Indexer>
DBSCAN<Indexer>::DBSCAN(const Options& options)
  : strategy_{options} {}

template <typename Indexer>
DBSCAN<Indexer>& DBSCAN<Indexer>::set_options(const Options& options) {
    strategy_.set_options(options);
    return *this;
}

template <typename Indexer>
auto DBSCAN<Indexer>::predict(const Indexer& indexer) const -> std::vector<LabelType> {
    if constexpr (common::is_grid_index_v<Indexer>) {
        return strategy_.predict(indexer);

    } else {
        const std::size_t n_samples = indexer.n_samples();

        if (n_samples == 0) {
            return std::vector<LabelType>{};
        }
        // The samples the index covers, in the order its leaves visit them: all of them, a subset, or none. An
        // index that does not report a tree order covers the whole dataset and is walked in index order.
        const auto indexed_samples = [&] {
            if constexpr (common::has_samples_in_tree_order_v<Indexer>) {
                return indexer.samples_in_tree_order();
            } else {
                return common::IteratorRange<typename std::vector<std::size_t>::const_iterator>{};
            }
        }();
        const std::size_t n_indexed = common::has_samples_in_tree_order_v<Indexer> ? indexed_samples.size() : n_samples;

        if (n_indexed == 0) {
            return std::vector<LabelType>{};
        }
        if (n_indexed == n_samples) {
            // The whole dataset is indexed, so the grid can cluster it from the indexer's own samples.
            if (auto grid_predictions = predict_with_grid(indexer)) {
                return std::move(*grid_predictions);
            }
            return strategy_.predict(indexer);
        }
        // A subset: the grid would cluster the whole sample array, so the tree path runs over the
        // indexed samples only, visiting them in ascending index order.
        auto subset = std::vector<std::size_t>(indexed_samples.begin(), indexed_samples.end());
        std::sort(subset.begin(), subset.end());
        return strategy_.predict(indexer, subset);
    }
}

template <typename Indexer>
auto DBSCAN<Indexer>::predict(const SamplesIteratorType        samples_range_first,
                              const SamplesIteratorType        samples_range_last,
                              const std::size_t                n_features,
                              const typename Indexer::Options& indexer_options) const -> std::vector<LabelType> {
    const std::size_t n_samples = common::validate_sample_shape(samples_range_first, samples_range_last, n_features);

    if (n_samples == 0) {
        return std::vector<LabelType>{};
    }
    // Both strategies validate the samples themselves: the grid derives cell keys from the coordinates
    // and the tree splits on them.
    if constexpr (common::is_grid_index_v<Indexer>) {
        return strategy_.predict(samples_range_first, samples_range_last, n_features, indexer_options);

    } else {
        if (auto grid_predictions =
                predict_with_grid_from_samples(samples_range_first, samples_range_last, n_features)) {
            return std::move(*grid_predictions);
        }
        return strategy_.predict(samples_range_first, samples_range_last, n_features, indexer_options);
    }
}

// The grid fallback of the tree path, over the samples an indexer already holds.
template <typename Indexer>
auto DBSCAN<Indexer>::predict_with_grid(const Indexer& indexer) const -> std::optional<std::vector<LabelType>> {
    const std::size_t n_samples  = indexer.n_samples();
    const std::size_t n_features = indexer.n_features();

    return predict_with_grid_from_samples(indexer.features_range_first(0),
                                          indexer.features_range_last(n_samples - 1),
                                          n_features);
}

template <typename Indexer>
auto DBSCAN<Indexer>::predict_with_grid_from_samples(const SamplesIteratorType samples_range_first,
                                                     const SamplesIteratorType samples_range_last,
                                                     const std::size_t         n_features) const
    -> std::optional<std::vector<LabelType>> {
    if constexpr (std::is_floating_point_v<DataType>) {
        using GridIndexerType = datastruct::grid::GridIndexer<SamplesIteratorType>;
        using GridOptionsType = typename GridIndexerType::Options;

        const auto grid_options = GridOptionsType()
                                      .radius(strategy_.options().radius_)
                                      .max_features(strategy_.options().max_features_)
                                      .min_parallel_samples(strategy_.options().min_parallel_samples_);

        if (!GridIndexerType::can_build(n_features, grid_options.radius_, grid_options)) {
            return std::nullopt;
        }
        try {
            const auto grid_indexer =
                GridIndexerType(samples_range_first, samples_range_last, n_features, grid_options);

            return dbscan::GridDBSCAN<GridIndexerType>(strategy_.options()).predict(grid_indexer);

        } catch (const std::invalid_argument&) {
            // a padded grid too large to index: the tree handles it
            return std::nullopt;
        }
    } else {
        common::ignore_parameters(samples_range_first, samples_range_last, n_features);
        return std::nullopt;
    }
}

// `DBSCAN<>`: the structure is picked at run time from the dataset.
template <>
class DBSCAN<void> {
  public:
    using LabelType = std::size_t;

    template <typename DataType>
    using Options = dbscan::Options<DataType>;

    DBSCAN() = default;

    template <typename DataType>
    DBSCAN(const Options<DataType>& options);

    template <typename DataType>
    DBSCAN& set_options(const Options<DataType>& options);

    /**
     * @brief Predicts the cluster label of every sample of a flat sample array.
     *
     * The structure is picked from the dataset: the grid for floating-point features, at most
     * `max_features_` of them and a positive radius, the tree otherwise. The thread count decides
     * between the frontier expansion and the three parallel phases inside the tree strategy.
     *
     * @param samples_range_first first element of the flat, row-major sample array
     * @param samples_range_last one past the last element of the sample array
     * @param n_features number of features per sample
     * @return auto std::vector<std::size_t> with one label per sample
     * @throws std::invalid_argument if the radius is negative or non-finite
     */
    template <typename SamplesIterator>
    auto predict(SamplesIterator samples_range_first, SamplesIterator samples_range_last, std::size_t n_features) const
        -> std::vector<LabelType>;

  private:
    template <typename DataType>
    auto options_for() const -> Options<DataType>;

    // `radius` in the samples' feature type, with the same neighbours: kept within the type's range, rounded up
    // for an integral type. Throws std::invalid_argument for a negative or non-finite radius.
    template <typename DataType>
    static auto radius_in(double radius) -> DataType;

    std::size_t min_samples_          = 5;
    bool        radius_is_set_        = false;
    double      radius_               = 0.0;
    std::size_t max_features_         = datastruct::grid::kMaxGridFeatures;
    std::size_t min_parallel_samples_ = datastruct::grid::kMinParallelSamples;
};

template <typename DataType>
DBSCAN<void>::DBSCAN(const Options<DataType>& options) {
    set_options(options);
}

template <typename DataType>
DBSCAN<void>& DBSCAN<void>::set_options(const Options<DataType>& options) {
    min_samples_          = options.min_samples_;
    radius_is_set_        = options.radius_is_set_;
    radius_               = static_cast<double>(options.radius_);
    max_features_         = options.max_features_;
    min_parallel_samples_ = options.min_parallel_samples_;
    return *this;
}

template <typename DataType>
auto DBSCAN<void>::options_for() const -> Options<DataType> {
    auto options = Options<DataType>()
                       .min_samples(min_samples_)
                       .max_features(max_features_)
                       .min_parallel_samples(min_parallel_samples_);

    if (radius_is_set_) {
        options.radius(radius_in<DataType>(radius_));
    }
    return options;
}

template <typename DataType>
auto DBSCAN<void>::radius_in(const double radius) -> DataType {
    // A non-finite radius has no value in the feature type (converting it to an integral type is undefined), so it
    // is rejected here, with the strategies' message.
    if (!common::is_finite_value(radius) || radius < 0.0) {
        throw std::invalid_argument("FFCL: DBSCAN needs a finite radius >= 0.");
    }
    constexpr auto kLargest = std::numeric_limits<DataType>::max();

    if constexpr (std::is_floating_point_v<DataType>) {
        // A radius above the type's range does not convert (undefined behaviour; in practice infinity, which the
        // strategies then reject), and a positive one below its smallest value rounds to zero, which stops
        // duplicate samples from being neighbours. Both keep their meaning at the end of the range.
        if (radius >= static_cast<double>(kLargest)) {
            return kLargest;
        }
        return std::max(static_cast<DataType>(radius),
                        radius > 0.0 ? std::numeric_limits<DataType>::denorm_min() : static_cast<DataType>(0));
    } else {
        // An integral distance is an integer, and an integer is below `radius` exactly when it is below the radius
        // rounded up, so the rounded-up radius has the same neighbours (a radius of 0.5 keeps the duplicates).
        const auto rounded_up = std::ceil(radius);
        return rounded_up >= static_cast<double>(kLargest) ? kLargest : static_cast<DataType>(rounded_up);
    }
}

template <typename SamplesIterator>
auto DBSCAN<void>::predict(const SamplesIterator samples_range_first,
                           const SamplesIterator samples_range_last,
                           const std::size_t     n_features) const -> std::vector<LabelType> {
    static_assert(common::is_random_access_iterator_v<SamplesIterator>,
                  "SamplesIterator must be a random access iterator");

    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    static_assert(std::is_arithmetic_v<DataType>, "the feature type must be arithmetic");
    using GridIndexerType = datastruct::grid::GridIndexer<SamplesIterator>;
    using TreeIndexerType = datastruct::KDTree<std::vector<LabelType>::iterator, SamplesIterator>;

    const auto options   = options_for<DataType>();
    const auto n_samples = common::validate_sample_shape(samples_range_first, samples_range_last, n_features);

    if (n_samples == 0) {
        return std::vector<LabelType>{};
    }
    const auto grid_options = typename GridIndexerType::Options()
                                  .radius(options.radius_)
                                  .max_features(options.max_features_)
                                  .min_parallel_samples(options.min_parallel_samples_);
    const auto grid_applies = [&] {
        if constexpr (std::is_floating_point_v<DataType>) {
            return GridIndexerType::can_build(n_features, options.radius_, grid_options);
        } else {
            return false;
        }
    }();
    if (grid_applies) {
        try {
            const auto grid_indexer =
                GridIndexerType(samples_range_first, samples_range_last, n_features, grid_options);

            return dbscan::GridDBSCAN<GridIndexerType>(options).predict(grid_indexer);

        } catch (const std::invalid_argument&) {
            // a padded grid too large to index: the tree handles it
        }
    }
    auto indices = std::vector<LabelType>(n_samples);
    std::iota(indices.begin(), indices.end(), static_cast<LabelType>(0));

    const auto indexer =
        TreeIndexerType(indices.begin(), indices.end(), samples_range_first, samples_range_last, n_features);

    return dbscan::TreeDBSCAN<TreeIndexerType>(options).predict(indexer);
}

}  // namespace ffcl
