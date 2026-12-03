#pragma once

#include "ffcl/common/Views.hpp"
#include "ffcl/datastruct/tree/kdtree/KDTreeAlgorithms.hpp"

#include <cstddef>

namespace ffcl::datastruct::kdtree::policy {

// Splits a KD-tree node's indices along an axis (see `algorithms::Split` for the convention).
template <mutable_indices_span Indices, samples_view Samples>
class SplittingRulePolicy {
  public:
    using SplitType = algorithms::Split<typename Indices::element_type>;

    SplittingRulePolicy() = default;

    virtual ~SplittingRulePolicy() = default;

    virtual auto operator()(const Indices& indices, const Samples& samples, std::size_t feature_index) const
        -> SplitType = 0;
};

// The median of the axis.
template <mutable_indices_span Indices, samples_view Samples>
class QuickselectMedianRange : public SplittingRulePolicy<Indices, Samples> {
  public:
    using SplitType = typename SplittingRulePolicy<Indices, Samples>::SplitType;

    auto operator()(const Indices& indices, const Samples& samples, std::size_t feature_index) const
        -> SplitType override {
        return algorithms::quickselect_median(indices, samples, feature_index);
    }
};

// The middle of the node's extent along the axis.
template <mutable_indices_span Indices, samples_view Samples>
class MidpointRange : public SplittingRulePolicy<Indices, Samples> {
  public:
    using SplitType = typename SplittingRulePolicy<Indices, Samples>::SplitType;

    auto operator()(const Indices& indices, const Samples& samples, std::size_t feature_index) const
        -> SplitType override {
        return algorithms::midpoint_range(indices, samples, feature_index);
    }
};

}  // namespace ffcl::datastruct::kdtree::policy
