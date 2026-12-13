#pragma once

#include "ffcl/common/Views.hpp"
#include "ffcl/datastruct/bounds/Box.hpp"
#include "ffcl/datastruct/tree/kdtree/KDTreeAlgorithms.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace ffcl::datastruct::kdtree::policy {

// Chooses the axis a KD-tree node is cut along. `Indices` is the tree's index span type, `Samples` its samples
// view type; `Box` is the node's box while the tree is built.
template <mutable_indices_span Indices,
          samples_view         Samples,
          typename Box = bounds::Box<feature_type_t<Samples>, static_n_features_v<Samples>>>
class AxisSelectionPolicy {
  public:
    using IndicesType = Indices;
    using SamplesType = Samples;
    using BoxType     = Box;

    AxisSelectionPolicy() = default;

    virtual ~AxisSelectionPolicy() = default;

    virtual std::size_t operator()(const Indices& indices,
                                   const Samples& samples,
                                   std::size_t    depth,
                                   const Box&     box) const = 0;
};

// The features an axis policy may choose from. Empty means every feature.
template <typename Derived>
class FeatureMaskPolicy {
  public:
    constexpr auto feature_mask(std::vector<std::size_t> feature_mask) -> Derived& {
        feature_mask_ = std::move(feature_mask);
        return static_cast<Derived&>(*this);
    }

    auto feature_mask() const -> std::span<const std::size_t> {
        return feature_mask_;
    }

  protected:
    std::vector<std::size_t> feature_mask_;
};

// The axis is the depth modulo the number of candidate features.
template <mutable_indices_span Indices,
          samples_view         Samples,
          typename Box = bounds::Box<feature_type_t<Samples>, static_n_features_v<Samples>>>
class CycleThroughAxesBuild : public AxisSelectionPolicy<Indices, Samples, Box>,
                              public FeatureMaskPolicy<CycleThroughAxesBuild<Indices, Samples, Box>> {
  public:
    std::size_t operator()(const Indices&, const Samples& samples, std::size_t depth, const Box&) const override {
        const auto mask = this->feature_mask();
        return mask.empty() ? depth % n_features(samples) : mask[depth % mask.size()];
    }
};

// The axis of largest variance, estimated on a random fraction `sampling_rate` of the node.
template <mutable_indices_span Indices,
          samples_view         Samples,
          typename Box = bounds::Box<feature_type_t<Samples>, static_n_features_v<Samples>>>
class HighestVarianceBuild : public AxisSelectionPolicy<Indices, Samples, Box>,
                             public FeatureMaskPolicy<HighestVarianceBuild<Indices, Samples, Box>> {
  public:
    constexpr HighestVarianceBuild& sampling_rate(double sampling_rate) {
        sampling_rate_ = sampling_rate;
        return *this;
    }

    std::size_t operator()(const Indices& indices, const Samples& samples, std::size_t, const Box&) const override {
        return algorithms::select_largest_variance_axis(indices, samples, sampling_rate_, this->feature_mask());
    }

  private:
    double sampling_rate_ = 0.1;
};

// The axis along which the node's box is the longest.
template <mutable_indices_span Indices,
          samples_view         Samples,
          typename Box = bounds::Box<feature_type_t<Samples>, static_n_features_v<Samples>>>
class MaximumSpreadBuild : public AxisSelectionPolicy<Indices, Samples, Box>,
                           public FeatureMaskPolicy<MaximumSpreadBuild<Indices, Samples, Box>> {
  public:
    std::size_t operator()(const Indices&, const Samples&, std::size_t, const Box& box) const override {
        return algorithms::select_longest_axis(box, this->feature_mask());
    }
};

}  // namespace ffcl::datastruct::kdtree::policy
