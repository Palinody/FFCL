// What the interface constraints accept and reject. Everything here is checked by the compiler; the test
// body only exists so the file is a test executable.

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <list>
#include <span>
#include <vector>
#include "ffcl/common/Mdspan.hpp"

namespace {

// feature values: arithmetic, not bool
static_assert(ffcl::feature_value<float> && ffcl::feature_value<double> && ffcl::feature_value<int>);
static_assert(ffcl::feature_value<unsigned> && ffcl::feature_value<const float>);
static_assert(!ffcl::feature_value<bool> && !ffcl::feature_value<float*> && !ffcl::feature_value<std::array<float, 2>>);

// the tree accepts floating point and signed integral features, not unsigned ones
static_assert(ffcl::tree_feature_value<float> && ffcl::tree_feature_value<std::int32_t>);
static_assert(!ffcl::tree_feature_value<std::uint32_t> && !ffcl::tree_feature_value<std::size_t>);

// the clustering algorithms accept floating point only
static_assert(ffcl::floating_feature_value<float> && ffcl::floating_feature_value<long double>);
static_assert(!ffcl::floating_feature_value<int> && !ffcl::floating_feature_value<std::size_t>);

// indices are unsigned integral, and some interfaces need exactly std::size_t
static_assert(ffcl::sample_index<std::size_t> && ffcl::sample_index<std::uint32_t>);
static_assert(!ffcl::sample_index<int> && !ffcl::sample_index<bool> && !ffcl::sample_index<float>);
static_assert(ffcl::size_index<std::size_t> && !ffcl::size_index<std::uint32_t>);

// labels are integral, not bool
static_assert(ffcl::cluster_label<int> && ffcl::cluster_label<std::size_t> && !ffcl::cluster_label<bool>);

// samples views: rank-2, row-major, plain memory, a feature value, a non-zero static feature count
using DynamicView = ffcl::SamplesView<const float>;
using FeatureView = ffcl::SamplesView<const float, ffcl::dynamic_extent, 3>;
using StaticView  = ffcl::SamplesView<double, 100, 2>;
static_assert(ffcl::samples_view<DynamicView> && ffcl::samples_view<FeatureView> && ffcl::samples_view<StaticView>);
static_assert(ffcl::floating_samples_view<FeatureView> && ffcl::tree_samples_view<ffcl::SamplesView<int>>);
static_assert(!ffcl::floating_samples_view<ffcl::SamplesView<int>> &&
              !ffcl::tree_samples_view<ffcl::SamplesView<unsigned>>);
static_assert(!ffcl::samples_view<ffcl::mdspan<float, ffcl::dextents<std::size_t, 2>, ffcl::layout_left>>);  // columns
static_assert(!ffcl::samples_view<ffcl::mdspan<float, ffcl::dextents<std::size_t, 3>>>);                     // rank 3
static_assert(!ffcl::samples_view<ffcl::mdspan<bool, ffcl::dextents<std::size_t, 2>>>);                      // bool
static_assert(
    !ffcl::samples_view<ffcl::mdspan<float, ffcl::extents<std::size_t, std::dynamic_extent, 0>>>);  // 0 features
static_assert(!ffcl::samples_view<std::span<const float>>);
static_assert(ffcl::static_n_features_v<FeatureView> == 3 && ffcl::static_n_samples_v<StaticView> == 100);
static_assert(ffcl::static_n_features_v<DynamicView> == ffcl::dynamic_extent);
static_assert(std::same_as<ffcl::row_span_t<FeatureView>, std::span<const float, 3>>);

// index spans: unsigned integral elements; mutable when the callee reorders them
static_assert(ffcl::indices_span<std::span<std::size_t>> && ffcl::indices_span<std::span<const std::uint32_t, 8>>);
static_assert(!ffcl::indices_span<std::span<int>> && !ffcl::indices_span<std::vector<std::size_t>>);
static_assert(ffcl::mutable_indices_span<std::span<std::size_t>> &&
              !ffcl::mutable_indices_span<std::span<const std::size_t>>);
static_assert(ffcl::size_indices_span<std::span<std::size_t>> && !ffcl::size_indices_span<std::span<std::uint32_t>>);

}  // namespace

TEST(ConstraintsTest, CheckedAtCompileTime) {
    SUCCEED();
}
