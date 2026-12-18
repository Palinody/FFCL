// The three extent configurations of a samples view, and that they give the same answers.
//
// A dataset can be viewed with both counts known at run time (the iterator interface's equivalent), with the
// feature count fixed at compile time (the common case: an application knows its dimension), or with both
// counts fixed. The library must work in all three and produce the same results, and a row of a view with a
// static feature count must be a span of exactly that many values so the distance kernels unroll on it.

#include "ffcl/common/Views.hpp"
#include "ffcl/datastruct/tree/kdtree/KDTree.hpp"
#include "ffcl/search/SingleTreeTraverser.hpp"
#include "ffcl/search/buffer/Unsorted.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

// 5 samples, 3 features.
const std::vector<float> kData = {
    0.0f,
    0.0f,
    0.0f,  //
    1.0f,
    0.0f,
    0.0f,  //
    0.0f,
    1.0f,
    0.0f,  //
    0.0f,
    0.0f,
    1.0f,  //
    2.0f,
    2.0f,
    2.0f,  //
};

constexpr std::size_t kNSamples     = 5;
constexpr std::size_t kTestFeatures = 3;

using DynamicView = ffcl::SamplesView<const float>;
using FeatureView = ffcl::SamplesView<const float, ffcl::dynamic_extent, kTestFeatures>;
using StaticView  = ffcl::SamplesView<const float, kNSamples, kTestFeatures>;

// The three configurations are all samples views, and their static extents say what they fix.
static_assert(ffcl::samples_view<DynamicView> && ffcl::samples_view<FeatureView> && ffcl::samples_view<StaticView>);
static_assert(ffcl::static_n_features_v<DynamicView> == ffcl::dynamic_extent);
static_assert(ffcl::static_n_features_v<FeatureView> == kTestFeatures);
static_assert(ffcl::static_n_samples_v<StaticView> == kNSamples);

// A row of a view with a static feature count is a span of exactly that many values.
static_assert(std::same_as<ffcl::row_span_t<FeatureView>, std::span<const float, kTestFeatures>>);
static_assert(std::same_as<ffcl::row_span_t<StaticView>, std::span<const float, kTestFeatures>>);
static_assert(std::same_as<ffcl::row_span_t<DynamicView>, std::span<const float>>);

// The static feature count reaches the distance kernel: the span's extent picks the unrolled kernel.
static_assert(ffcl::common::math::heuristics::features_range<ffcl::row_span_t<FeatureView>>);
static_assert(ffcl::row_span_t<FeatureView>::extent == kTestFeatures);

// A column-major or rank-3 view is rejected at the interface, not at run time.
static_assert(!ffcl::samples_view<ffcl::mdspan<const float, ffcl::dextents<std::size_t, 2>, ffcl::layout_left>>);
static_assert(!ffcl::samples_view<ffcl::mdspan<const float, ffcl::dextents<std::size_t, 3>>>);

// A tree over a column-major or rank-3 view does not compile.
template <typename Samples>
concept tree_over = requires(Samples samples) {
    ffcl::datastruct::KDTree(std::span<std::size_t>{}, samples);
};
static_assert(tree_over<DynamicView> && tree_over<FeatureView> && tree_over<StaticView>);
static_assert(!tree_over<ffcl::mdspan<const float, ffcl::dextents<std::size_t, 2>, ffcl::layout_left>>);
static_assert(!tree_over<ffcl::mdspan<const float, ffcl::dextents<std::size_t, 3>>>);

// Builds the tree over `samples` and returns the indices and distances of the k nearest neighbours of every
// sample, in tree order, flattened.
template <typename Samples>
auto knn_flat(const Samples& samples, std::size_t k) {
    auto indices = std::vector<std::size_t>(ffcl::n_samples(samples));
    for (std::size_t index = 0; index < indices.size(); ++index) {
        indices[index] = index;
    }
    auto tree     = ffcl::datastruct::KDTree(std::span<std::size_t>(indices), samples);
    auto searcher = ffcl::search::SingleTreeTraverser(tree);

    auto flat = std::vector<float>{};
    flat.reserve(ffcl::n_samples(samples) * k * 2);

    for (std::size_t query_index = 0; query_index < ffcl::n_samples(samples); ++query_index) {
        auto buffer = searcher(ffcl::search::buffer::Unsorted(searcher.features(query_index), k));

        for (const auto& distance : buffer.distances()) {
            flat.emplace_back(distance);
        }
        for (const auto& index : buffer.indices()) {
            flat.emplace_back(static_cast<float>(index));
        }
    }
    return flat;
}

}  // namespace

TEST(ViewsTest, RowCarriesTheStaticFeatureCount) {
    const auto dynamic = ffcl::make_samples_view(kData, kTestFeatures);
    const auto feature = ffcl::make_samples_view<kTestFeatures>(kData);
    const auto fixed   = ffcl::make_samples_view<kNSamples, kTestFeatures>(kData);

    for (std::size_t sample_index = 0; sample_index < kNSamples; ++sample_index) {
        const auto dynamic_row = ffcl::row(dynamic, sample_index);
        const auto feature_row = ffcl::row(feature, sample_index);
        const auto fixed_row   = ffcl::row(fixed, sample_index);

        ASSERT_EQ(dynamic_row.size(), kTestFeatures);
        ASSERT_EQ(feature_row.size(), kTestFeatures);
        ASSERT_EQ(fixed_row.size(), kTestFeatures);

        for (std::size_t feature_index = 0; feature_index < kTestFeatures; ++feature_index) {
            EXPECT_EQ(dynamic_row[feature_index], feature_row[feature_index]);
            EXPECT_EQ(dynamic_row[feature_index], fixed_row[feature_index]);
            EXPECT_EQ(ffcl::element(dynamic, sample_index, feature_index), feature_row[feature_index]);
        }
    }
}

TEST(ViewsTest, TreeBuildAndKnnAgreeAcrossExtents) {
    const auto dynamic = ffcl::make_samples_view(kData, kTestFeatures);
    const auto feature = ffcl::make_samples_view<kTestFeatures>(kData);
    const auto fixed   = ffcl::make_samples_view<kNSamples, kTestFeatures>(kData);

    const auto dynamic_result = knn_flat(dynamic, 2);
    const auto feature_result = knn_flat(feature, 2);
    const auto fixed_result   = knn_flat(fixed, 2);

    ASSERT_EQ(dynamic_result.size(), feature_result.size());
    ASSERT_EQ(dynamic_result.size(), fixed_result.size());

    for (std::size_t position = 0; position < dynamic_result.size(); ++position) {
        EXPECT_EQ(dynamic_result[position], feature_result[position]);
        EXPECT_EQ(dynamic_result[position], fixed_result[position]);
    }
}

TEST(ViewsTest, TreeLayoutAgreesAcrossExtents) {
    const auto dynamic = ffcl::make_samples_view(kData, kTestFeatures);
    const auto feature = ffcl::make_samples_view<kTestFeatures>(kData);
    const auto fixed   = ffcl::make_samples_view<kNSamples, kTestFeatures>(kData);

    auto dynamic_indices = std::vector<std::size_t>(kNSamples);
    auto feature_indices = std::vector<std::size_t>(kNSamples);
    auto fixed_indices   = std::vector<std::size_t>(kNSamples);
    for (std::size_t index = 0; index < kNSamples; ++index) {
        dynamic_indices[index] = index;
        feature_indices[index] = index;
        fixed_indices[index]   = index;
    }

    const auto dynamic_tree = ffcl::datastruct::KDTree(std::span<std::size_t>(dynamic_indices), dynamic);
    const auto feature_tree = ffcl::datastruct::KDTree(std::span<std::size_t>(feature_indices), feature);
    const auto fixed_tree   = ffcl::datastruct::KDTree(std::span<std::size_t>(fixed_indices), fixed);

    EXPECT_EQ(dynamic_tree.n_nodes(), feature_tree.n_nodes());
    EXPECT_EQ(dynamic_tree.n_nodes(), fixed_tree.n_nodes());

    for (std::size_t feature_index = 0; feature_index < kTestFeatures; ++feature_index) {
        EXPECT_EQ(dynamic_tree.bound()[feature_index].lower_bound(), feature_tree.bound()[feature_index].lower_bound());
        EXPECT_EQ(dynamic_tree.bound()[feature_index].lower_bound(), fixed_tree.bound()[feature_index].lower_bound());
        EXPECT_EQ(dynamic_tree.bound()[feature_index].upper_bound(), feature_tree.bound()[feature_index].upper_bound());
        EXPECT_EQ(dynamic_tree.bound()[feature_index].upper_bound(), fixed_tree.bound()[feature_index].upper_bound());
    }
}

TEST(ViewsTest, DispatchChoosesTheSameKernel) {
    // A static feature count does nothing at run time: the helper calls the function with that count.
    auto static_count = std::size_t{0};
    ffcl::dispatch_n_features<kTestFeatures>(kTestFeatures, [&]<std::size_t NFeatures>() { static_count = NFeatures; });
    EXPECT_EQ(static_count, kTestFeatures);

    // A run-time count is dispatched through the comparison chain, and a count the chain covers is chosen.
    for (std::size_t n_features = 1; n_features <= 16; ++n_features) {
        auto dispatched = std::size_t{0};
        ffcl::dispatch_n_features<ffcl::dynamic_extent>(n_features,
                                                        [&]<std::size_t NFeatures>() { dispatched = NFeatures; });
        EXPECT_EQ(dispatched, n_features);
    }
    // Above the chain the run-time kernel is the fallback.
    for (const auto n_features : {std::size_t{0}, std::size_t{17}, std::size_t{64}}) {
        auto generic = std::size_t{0};
        ffcl::dispatch_n_features<ffcl::dynamic_extent>(n_features,
                                                        [&]<std::size_t NFeatures>() { generic = NFeatures; });
        EXPECT_EQ(generic, ffcl::dynamic_extent);
    }
}

// `make_samples_view` turns a flat buffer into rows. Zero features divided the value count by zero, a feature
// count that does not divide the buffer silently dropped the trailing values, and the form with both counts
// fixed viewed `NSamples * NFeatures` values whatever the buffer held, reading past a shorter one. Each is a
// shape error the caller must hear about, whatever FFCL_VALIDATE_INPUT is.
TEST(ViewsTest, MakeSamplesViewRejectsABufferThatIsNotWholeRows) {
    auto values = std::vector<float>(6, 0.5f);

    EXPECT_THROW(ffcl::make_samples_view(values, 0), std::invalid_argument);
    EXPECT_THROW(ffcl::make_samples_view(values, 4), std::invalid_argument);
    EXPECT_THROW(ffcl::make_samples_view<4>(values), std::invalid_argument);
    EXPECT_THROW((ffcl::make_samples_view<2, 4>(values)), std::invalid_argument);
    EXPECT_THROW((ffcl::make_samples_view<1, 3>(values)), std::invalid_argument);

    // whole rows, including no row at all, are views
    EXPECT_EQ(ffcl::make_samples_view(values, 3).extent(0), 2u);
    EXPECT_EQ(ffcl::make_samples_view<2>(values).extent(0), 3u);
    EXPECT_EQ((ffcl::make_samples_view<3, 2>(values).extent(0)), 3u);
    EXPECT_EQ(ffcl::make_samples_view(std::span<float>(), 3).extent(0), 0u);
    EXPECT_EQ(ffcl::make_samples_view<3>(std::span<float>()).extent(0), 0u);
}
