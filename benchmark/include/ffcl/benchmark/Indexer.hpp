#pragma once

// Dataset views and index construction shared by the algorithm benchmarks, so that every FFCL measurement is
// built the same way and the leaf size and the view's extents are decided in exactly one place.
//
// The extents of the samples view are a build option, `FFCL_BENCH_EXTENTS` (CMake `-DFFCL_BENCH_EXTENTS=...`):
//  - `dynamic` (0):         `SamplesView<float>`, both counts at run time, like the iterator version;
//  - `static_features` (1): `SamplesView<float, dynamic_extent, N>`, the feature count a compile-time constant;
//  - `static` (2):          `SamplesView<float, 10000, N>`, both counts compile-time constants.
// With a static feature count the run-time count of a dataset selects one of the instantiations for 2, 3 and 4
// features; a dataset that does not fit the configured extents (another feature count, or another sample count
// in the fully static build) is skipped and writes no row.

#include "ffcl/benchmark/Dataset.hpp"

#include "ffcl/common/Views.hpp"
#include "ffcl/datastruct/tree/kdtree/KDTree.hpp"

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <mdspan>
#include <numeric>
#include <span>
#include <string>
#include <vector>

#ifndef FFCL_BENCH_EXTENTS
#define FFCL_BENCH_EXTENTS 0
#endif

namespace ffcl::benchmark {

inline constexpr int kBenchExtents = FFCL_BENCH_EXTENTS;

// The sample count of the fully static build.
inline constexpr std::size_t kStaticNSamples = 10000;

inline constexpr const char* extents_name() {
    return kBenchExtents == 0 ? "dynamic" : kBenchExtents == 1 ? "static_features" : "static";
}

// The index span over a dataset viewed as `Samples`: static when the sample count is.
template <samples_view Samples>
using IndicesSpanFor = std::span<std::size_t, static_n_samples_v<Samples>>;

template <samples_view Samples>
using IndexerFor = datastruct::KDTree<IndicesSpanFor<Samples>, Samples>;

// Calls `function.template operator()<Samples>()` with the view type of the configured extents for a dataset of
// `n_samples` x `n_features`. Returns false, without calling it, when the dataset does not fit.
template <typename Function>
bool with_configured_view_type(std::size_t n_samples, std::size_t n_features, Function&& function) {
    if constexpr (kBenchExtents == 0) {
        function.template operator()<SamplesView<float>>();
        return true;

    } else {
        if (kBenchExtents == 2 && n_samples != kStaticNSamples) {
            return false;
        }
        const auto call = [&]<std::size_t NFeatures>() {
            if constexpr (kBenchExtents == 1) {
                function.template operator()<SamplesView<float, dynamic_extent, NFeatures>>();
            } else {
                function.template operator()<SamplesView<float, kStaticNSamples, NFeatures>>();
            }
        };
        switch (n_features) {
        case 2:
            call.template operator()<2>();
            return true;
        case 3:
            call.template operator()<3>();
            return true;
        case 4:
            call.template operator()<4>();
            return true;
        default:
            return false;
        }
    }
}

// The view of type `Samples` over `data` (`n_features` columns).
template <samples_view Samples>
auto make_view(std::vector<float>& data, std::size_t n_features) -> Samples {
    if constexpr (static_n_samples_v<Samples> != dynamic_extent) {
        return Samples(data.data());
    } else if constexpr (static_n_features_v<Samples> != dynamic_extent) {
        return Samples(data.data(), data.size() / static_n_features_v<Samples>);
    } else {
        return Samples(data.data(), data.size() / n_features, n_features);
    }
}

// A read-only view with the extents of `Samples` over `data` (`n_features` columns), for the algorithms that do not
// copy the samples first.
template <samples_view Samples>
auto make_const_view(const std::vector<float>& data, std::size_t n_features) {
    using View = ffcl::mdspan<const float, typename Samples::extents_type, ffcl::layout_right>;

    if constexpr (static_n_samples_v<Samples> != dynamic_extent) {
        return View(data.data());
    } else if constexpr (static_n_features_v<Samples> != dynamic_extent) {
        return View(data.data(), data.size() / static_n_features_v<Samples>);
    } else {
        return View(data.data(), data.size() / n_features, n_features);
    }
}

// The index options every FFCL measurement uses: the midpoint split on the axis of maximum spread, with a depth
// limit well above log2(n).
//
// The midpoint rule costs one extent pass and one partition pass per node instead of a selection, so it builds
// 25 to 27% faster than the median rule at leaf 40. It also searches faster: kNN 9 to 11% at 2-D and 3-D, the
// dual-tree MST 9 to 13% at 2-D and 3-D, HDBSCAN 9 to 12%. It fills the leaves unevenly, so the tree is deeper
// than a median tree and the depth must not be capped at log2(n); the axis has to be the one the midpoint cuts,
// which is the axis of maximum spread rather than the highest variance.
//
// FFCL_SPLIT_RULE=median selects the other configuration (highest-variance axis, median split, depth
// log2(n) * 4). It is 2 to 3% faster for DBSCAN at 3-D and 4-D and 7% faster for the dual-tree MST at 4-D.
//
// The options are those of a tree over `Indices`, by default the index span of `IndexerFor<Samples>`. A tree's
// policies are typed on its index span, so a caller that builds its own tree (DBSCAN<>, over
// `std::span<std::size_t>` whatever the view's extents) asks for the options of that tree.
template <samples_view Samples, typename Indices = IndicesSpanFor<Samples>>
auto make_indexer_options(std::size_t n_samples, std::size_t bucket_size) ->
    typename datastruct::KDTree<Indices, Samples>::Options {
    using IndexerType = datastruct::KDTree<Indices, Samples>;
    using OptionsType = typename IndexerType::Options;
    using IndicesType = typename IndexerType::IndicesSpanType;

    const char* split_rule = std::getenv("FFCL_SPLIT_RULE");

    if (split_rule && std::string(split_rule) == "median") {
        return OptionsType()
            .bucket_size(bucket_size)
            .max_depth(static_cast<std::size_t>(std::log2(std::max<std::size_t>(2, n_samples))) * 4)
            .axis_selection_policy(datastruct::kdtree::policy::HighestVarianceBuild<IndicesType, Samples>{})
            .splitting_rule_policy(datastruct::kdtree::policy::QuickselectMedianRange<IndicesType, Samples>{});
    }
    return OptionsType()
        .bucket_size(bucket_size)
        .max_depth(64)
        .axis_selection_policy(datastruct::kdtree::policy::MaximumSpreadBuild<IndicesType, Samples>{})
        .splitting_rule_policy(datastruct::kdtree::policy::MidpointRange<IndicesType, Samples>{});
}

template <samples_view Samples>
auto make_indexer(std::vector<std::size_t>& indices,
                  std::vector<float>&       samples,
                  std::size_t               n_features,
                  std::size_t               bucket_size) -> IndexerFor<Samples> {
    return IndexerFor<Samples>(IndicesSpanFor<Samples>(indices.data(), indices.size()),
                               make_view<Samples>(samples, n_features),
                               make_indexer_options<Samples>(indices.size(), bucket_size));
}

inline auto make_indices(std::size_t n_samples) -> std::vector<std::size_t> {
    auto indices = std::vector<std::size_t>(n_samples);

    std::iota(indices.begin(), indices.end(), static_cast<std::size_t>(0));

    return indices;
}

}  // namespace ffcl::benchmark
