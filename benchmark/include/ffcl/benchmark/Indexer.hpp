#pragma once

// Index construction shared by the algorithm benchmarks, so that every FFCL measurement is built the
// same way and the leaf size is decided in exactly one place.
//
// This is the C++17 branch: the index is iterator based (no `std::mdspan`, no extent configurations),
// so the view type is fixed and there is nothing to dispatch on at run time.

#include "ffcl/benchmark/Dataset.hpp"

#include "ffcl/datastruct/tree/kdtree/KDTree.hpp"

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

namespace ffcl::benchmark {

using IndexerType = datastruct::KDTree<std::vector<std::size_t>::iterator, std::vector<float>::iterator>;

// The index options every FFCL measurement uses: the midpoint split on the axis of maximum spread, with a
// depth limit well above log2(n).
//
// The midpoint rule costs one extent pass and one partition pass per node instead of a selection, so it
// builds 25 to 27% faster than the median rule at leaf 40. It also searches faster: kNN 9 to 11% at 2-D
// and 3-D, the dual-tree MST 9 to 13% at 2-D and 3-D, HDBSCAN 9 to 12%. It fills the leaves unevenly, so
// the tree is deeper than a median tree and the depth must not be capped at log2(n); the axis has to be
// the one the midpoint cuts, which is the axis of maximum spread rather than the highest variance.
//
// FFCL_SPLIT_RULE=median selects the other configuration (highest-variance axis, median split, depth
// log2(n) * 4). It is 2 to 3% faster for DBSCAN at 3-D and 4-D and 7% faster for the dual-tree MST at 4-D.
inline auto make_indexer_options(std::size_t n_samples, std::size_t bucket_size) -> IndexerType::Options {
    using OptionsType     = typename IndexerType::Options;
    using IndicesIterator = std::vector<std::size_t>::iterator;
    using SamplesIterator = std::vector<float>::iterator;

    const char* split_rule = std::getenv("FFCL_SPLIT_RULE");

    if (split_rule && std::string(split_rule) == "median") {
        return OptionsType()
            .bucket_size(bucket_size)
            .max_depth(static_cast<std::size_t>(std::log2(std::max<std::size_t>(2, n_samples))) * 4)
            .axis_selection_policy(datastruct::kdtree::policy::HighestVarianceBuild<IndicesIterator, SamplesIterator>{})
            .splitting_rule_policy(
                datastruct::kdtree::policy::QuickselectMedianRange<IndicesIterator, SamplesIterator>{});
    }
    return OptionsType()
        .bucket_size(bucket_size)
        .max_depth(64)
        .axis_selection_policy(datastruct::kdtree::policy::MaximumSpreadBuild<IndicesIterator, SamplesIterator>{})
        .splitting_rule_policy(datastruct::kdtree::policy::MidpointRange<IndicesIterator, SamplesIterator>{});
}

inline auto make_indexer(std::vector<std::size_t>& indices,
                         std::vector<float>&       samples,
                         std::size_t               n_features,
                         std::size_t               bucket_size) -> IndexerType {
    return IndexerType(indices.begin(),
                       indices.end(),
                       samples.begin(),
                       samples.end(),
                       n_features,
                       make_indexer_options(indices.size(), bucket_size));
}

inline auto make_indices(std::size_t n_samples) -> std::vector<std::size_t> {
    auto indices = std::vector<std::size_t>(n_samples);

    std::iota(indices.begin(), indices.end(), static_cast<std::size_t>(0));

    return indices;
}

}  // namespace ffcl::benchmark
