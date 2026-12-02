#include <gtest/gtest.h>

#include "ffcl/common/Views.hpp"

#include <cstddef>
#include <cstdint>
#include <mdspan>
#include <span>
#include <vector>

namespace {

constexpr std::size_t kNFeatures = 3;

auto make_data() -> std::vector<float> {
    return {0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 5.0F};
}

}  // namespace

// A run-time view reads the same buffer as the fully static one, and a row of the static-feature view is a
// span of exactly that many values.
TEST(ViewsTest, TheThreeExtentConfigurationsDescribeTheSameBuffer) {
    auto       data          = make_data();
    const auto run_time_view = ffcl::make_samples_view(data, kNFeatures);
    const auto static_view   = ffcl::make_samples_view<kNFeatures>(data);
    const auto full_view     = ffcl::make_samples_view<2, kNFeatures>(data);

    EXPECT_EQ(ffcl::n_samples(run_time_view), 2u);
    EXPECT_EQ(ffcl::n_features(run_time_view), 3u);
    EXPECT_EQ(ffcl::n_samples(static_view), 2u);
    EXPECT_EQ(ffcl::n_features(static_view), 3u);
    EXPECT_EQ(ffcl::n_samples(full_view), 2u);
    EXPECT_EQ(ffcl::n_features(full_view), 3u);
    EXPECT_EQ(ffcl::static_n_features_v<decltype(run_time_view)>, ffcl::dynamic_extent);
    EXPECT_EQ(ffcl::static_n_features_v<decltype(static_view)>, kNFeatures);
    EXPECT_EQ(ffcl::static_n_samples_v<decltype(full_view)>, 2u);
}

TEST(ViewsTest, ElementReadsTheRowMajorAddress) {
    auto       data = make_data();
    const auto view = ffcl::make_samples_view<kNFeatures>(data);

    EXPECT_EQ(ffcl::element(view, 0, 0), 0.0F);
    EXPECT_EQ(ffcl::element(view, 0, 2), 2.0F);
    EXPECT_EQ(ffcl::element(view, 1, 0), 3.0F);
    EXPECT_EQ(ffcl::element(view, 1, 2), 5.0F);
}

TEST(ViewsTest, ARowIsASpanWithTheViewsStaticExtent) {
    auto       data = make_data();
    const auto view = ffcl::make_samples_view<kNFeatures>(data);

    const auto second_row = ffcl::row(view, 1);

    static_assert(std::is_same_v<std::remove_cvref_t<decltype(second_row)>, ffcl::FeaturesSpan<const float, kNFeatures>>);
    ASSERT_EQ(second_row.size(), kNFeatures);
    EXPECT_EQ(second_row[0], 3.0F);
    EXPECT_EQ(second_row[2], 5.0F);
}

TEST(ViewsTest, ARowOfARunTimeViewHasADynamicExtent) {
    auto       data = make_data();
    const auto view = ffcl::make_samples_view(data, kNFeatures);

    const auto first_row = ffcl::row(view, 0);

    EXPECT_EQ(first_row.size(), kNFeatures);
    EXPECT_EQ(first_row[1], 1.0F);
}

TEST(ViewsTest, WithStaticNFeaturesKeepsTheDataAndTheSampleCount) {
    auto       data = make_data();
    const auto view = ffcl::make_samples_view(data, kNFeatures);

    const auto static_view = ffcl::with_static_n_features<kNFeatures>(view);

    EXPECT_EQ(static_view.data_handle(), view.data_handle());
    EXPECT_EQ(ffcl::n_samples(static_view), 2u);
    EXPECT_EQ(ffcl::element(static_view, 1, 1), 4.0F);
}

// The dispatcher picks the unrolled kernel for the counts it knows, and the generic loop otherwise.
TEST(ViewsTest, DispatchUsesTheStaticCountWhenThereIsOne) {
    const auto called_with = [](std::size_t n_features) {
        return ffcl::dispatch_n_features<ffcl::dynamic_extent>(n_features, []<std::size_t N>() { return N; });
    };
    EXPECT_EQ(called_with(1), 1u);
    EXPECT_EQ(called_with(2), 2u);
    EXPECT_EQ(called_with(3), 3u);
    EXPECT_EQ(called_with(4), 4u);
    EXPECT_EQ(called_with(7), ffcl::dynamic_extent);

    const auto called_with_static = ffcl::dispatch_n_features<kNFeatures>(kNFeatures, []<std::size_t N>() { return N; });
    EXPECT_EQ(called_with_static, kNFeatures);
}

TEST(ViewsTest, FeaturesArrayIsAnArrayForAStaticCountAndAVectorOtherwise) {
    static_assert(std::is_same_v<ffcl::features_array_t<float, 3>, std::array<float, 3>>);
    static_assert(std::is_same_v<ffcl::features_array_t<float, ffcl::dynamic_extent>, std::vector<float>>);

    const auto static_values = ffcl::make_features_array<float, 3>(99);
    EXPECT_EQ(static_values.size(), 3u);

    const auto dynamic_values = ffcl::make_features_array<float, ffcl::dynamic_extent>(99);
    EXPECT_EQ(dynamic_values.size(), 99u);
}

TEST(ViewsTest, MakeIndicesSpanCoversTheWholeBuffer) {
    auto       indices = std::vector<std::size_t>{0, 1, 2};
    const auto span    = ffcl::make_indices_span(indices);

    static_assert(ffcl::indices_span<decltype(span)>);
    EXPECT_EQ(span.size(), 3u);
    EXPECT_EQ(span[2], 2u);
}

// The concepts reject what the library cannot read: a column-major view, a rank-3 view, a view of bools.
TEST(ViewsTest, TheSamplesViewConceptRejectsUnsupportedShapes) {
    static_assert(ffcl::samples_view<ffcl::SamplesView<float>>);
    static_assert(ffcl::samples_view<ffcl::SamplesView<const float, 10, 3>>);
    static_assert(ffcl::tree_samples_view<ffcl::SamplesView<float>>);
    static_assert(!ffcl::tree_samples_view<ffcl::SamplesView<unsigned>>);
    static_assert(ffcl::floating_samples_view<ffcl::SamplesView<double>>);
    static_assert(!ffcl::floating_samples_view<ffcl::SamplesView<int>>);

    using ColumnMajor = std::mdspan<float, std::extents<std::size_t, 2, 3>, std::layout_left>;
    static_assert(!ffcl::samples_view<ColumnMajor>);

    using RankThree = std::mdspan<float, std::extents<std::size_t, 2, 3, 4>>;
    static_assert(!ffcl::samples_view<RankThree>);

    using BoolView = std::mdspan<bool, std::extents<std::size_t, ffcl::dynamic_extent, ffcl::dynamic_extent>>;
    static_assert(!ffcl::samples_view<BoolView>);

    static_assert(ffcl::indices_span<ffcl::IndicesSpan<std::size_t>>);
    static_assert(ffcl::mutable_indices_span<ffcl::IndicesSpan<std::size_t>>);
    static_assert(!ffcl::mutable_indices_span<ffcl::IndicesSpan<const std::size_t>>);
    static_assert(ffcl::size_indices_span<ffcl::IndicesSpan<std::size_t>>);
    static_assert(!ffcl::size_indices_span<ffcl::IndicesSpan<std::uint32_t>>);
    static_assert(ffcl::features_span<ffcl::FeaturesSpan<const float>>);
}
