#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "Range2DBaseFixture.hpp"

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/math/statistics/Statistics.hpp"

#include <cstddef>
#include <type_traits>
#include <vector>

template <typename SampleType>
class MathStatisticsTestFixture : public Range2DBaseFixture<SampleType> {
  public:
    void SetUp() override {
        if constexpr (std::is_integral_v<SampleType> && std::is_signed_v<SampleType>) {
            lower_bound_ = -10;
            upper_bound_ = 10;

        } else if constexpr (std::is_integral_v<SampleType> && std::is_unsigned_v<SampleType>) {
            lower_bound_ = 0;
            upper_bound_ = 10;

        } else if constexpr (std::is_floating_point_v<SampleType>) {
            lower_bound_ = -1;
            upper_bound_ = 1;
        }

        n_samples_  = 32;
        n_features_ = 23;
        n_tests_    = 10;
    }

  protected:
    SampleType  lower_bound_;
    SampleType  upper_bound_;
    std::size_t n_samples_;
    std::size_t n_features_;
    std::size_t n_tests_;
};

using DataTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(MathStatisticsTestFixture, DataTypes, );

TYPED_TEST(MathStatisticsTestFixture, ComputeMeanPerFeature) {
    using SampleType = TypeParam;

    const std::vector<SampleType> data          = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    const std::vector<SampleType> expected_mean = {4, 5, 6};
    static constexpr std::size_t  n_features    = 3;

    const auto result = ffcl::common::math::statistics::compute_mean_per_feature(data.begin(), data.end(), n_features);

    ASSERT_EQ(result.size(), n_features);

    ASSERT_TRUE(this->ranges_equality(result.begin(), result.end(), expected_mean.begin(), expected_mean.end()));
}

TYPED_TEST(MathStatisticsTestFixture, ComputeVariancePerFeature) {
    using SampleType = TypeParam;

    const std::vector<SampleType> data              = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    const std::vector<SampleType> expected_variance = {9, 9, 9};
    static constexpr std::size_t  n_features        = 3;

    const auto result =
        ffcl::common::math::statistics::compute_variance_per_feature(data.begin(), data.end(), n_features);

    ASSERT_EQ(result.size(), n_features);

    ASSERT_TRUE(
        this->ranges_equality(result.begin(), result.end(), expected_variance.begin(), expected_variance.end()));
}

TYPED_TEST(MathStatisticsTestFixture, ComputeVariance) {
    using SampleType = TypeParam;

    const std::vector<SampleType> data              = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    const SampleType              expected_variance = 7.5;

    const auto result1 = ffcl::common::math::statistics::compute_variance_per_feature(data.begin(), data.end(), 1)[0];
    const auto result2 = ffcl::common::math::statistics::compute_variance(data.begin(), data.end());

    EXPECT_DOUBLE_EQ(result1, static_cast<SampleType>(expected_variance));
    EXPECT_DOUBLE_EQ(result2, static_cast<SampleType>(expected_variance));
}

TYPED_TEST(MathStatisticsTestFixture, ArgmaxVariancePerFeature) {
    for (std::size_t test_index = 0; test_index < this->n_tests_; ++test_index) {
        const auto data = this->generate_random_uniform_vector(this->n_samples_,
                                                               this->n_features_,
                                                               this->lower_bound_,
                                                               this->upper_bound_);

        const auto var_per_feat =
            ffcl::common::math::statistics::compute_variance_per_feature(data.begin(), data.end(), this->n_features_);
        const auto argmax1 = ffcl::common::math::statistics::argmax(var_per_feat.begin(), var_per_feat.end());

        const auto argmax2 =
            ffcl::common::math::statistics::argmax_variance_per_feature(data.begin(), data.end(), this->n_features_);

        EXPECT_EQ(argmax1, argmax2);
    }
}

// The masked, index-range variance routines used to read the first indexed sample on every
// iteration instead of each sample in turn, so they returned a wrong variance whenever a feature mask
// was used. The first sample here sits exactly on the mean of the first masked feature and above it on
// the second one, so reading it three times makes the second feature look like the wider one.
TYPED_TEST(MathStatisticsTestFixture, MaskedVarianceReadsEveryIndexedSample) {
    using SampleType = TypeParam;

    // feature 0: 5, -10, 20 (mean 5, variance 225)
    // feature 1: 9,   5,  5 (mean 19/3, variance 16/3)
    const auto data    = std::vector<SampleType>{5, 9, -10, 5, 20, 5};
    auto       indices = std::vector<std::size_t>{0, 1, 2};
    auto       mask    = std::vector<std::size_t>{0, 1};

    const auto variance = ffcl::common::math::statistics::compute_variance_per_feature(indices.begin(),
                                                                                       indices.end(),
                                                                                       data.begin(),
                                                                                       data.end(),
                                                                                       /*n_features=*/2,
                                                                                       mask);

    ASSERT_EQ(variance.size(), mask.size());
    EXPECT_NEAR(variance[0], 225.0, 1e-3) << "feature 0 spreads over the whole range";
    EXPECT_NEAR(variance[1], 16.0 / 3.0, 1e-3) << "feature 1 barely moves";

    const auto argmax = ffcl::common::math::statistics::argmax_variance_per_feature(indices.begin(),
                                                                                    indices.end(),
                                                                                    data.begin(),
                                                                                    data.end(),
                                                                                    /*n_features=*/2,
                                                                                    mask);

    EXPECT_EQ(argmax, 0u) << "the widest masked feature is the first one";
}

// The three forms of every statistic - over the whole array, over a range of indices and over a range of
// indices with a feature mask - are one implementation now, so they have to agree exactly.
TYPED_TEST(MathStatisticsTestFixture, TheThreeSelectionFormsAgree) {
    using SampleType = TypeParam;

    const auto data    = std::vector<SampleType>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const auto indices = std::vector<std::size_t>{0, 1, 2, 3, 4, 5};

    // the first six samples of the array, i.e. the same selection the index range covers
    const auto subset     = std::vector<SampleType>(data.begin(), data.begin() + 12);
    const auto full_mask  = std::vector<std::size_t>{0, 1};
    const auto n_features = std::size_t{2};

    const auto mean_all =
        ffcl::common::math::statistics::compute_mean_per_feature(subset.begin(), subset.end(), n_features);
    const auto mean_indices = ffcl::common::math::statistics::compute_mean_per_feature(indices.begin(),
                                                                                       indices.end(),
                                                                                       data.begin(),
                                                                                       data.end(),
                                                                                       n_features);
    const auto mean_masked  = ffcl::common::math::statistics::compute_mean_per_feature(indices.begin(),
                                                                                       indices.end(),
                                                                                       data.begin(),
                                                                                       data.end(),
                                                                                       n_features,
                                                                                       full_mask);

    EXPECT_EQ(mean_all, mean_indices);
    EXPECT_EQ(mean_all, mean_masked);

    const auto variance_all =
        ffcl::common::math::statistics::compute_variance_per_feature(subset.begin(), subset.end(), n_features);
    const auto variance_indices = ffcl::common::math::statistics::compute_variance_per_feature(indices.begin(),
                                                                                               indices.end(),
                                                                                               data.begin(),
                                                                                               data.end(),
                                                                                               n_features);
    const auto variance_masked  = ffcl::common::math::statistics::compute_variance_per_feature(indices.begin(),
                                                                                               indices.end(),
                                                                                               data.begin(),
                                                                                               data.end(),
                                                                                               n_features,
                                                                                               full_mask);

    EXPECT_EQ(variance_all, variance_indices);
    EXPECT_EQ(variance_all, variance_masked);

    EXPECT_EQ(ffcl::common::math::statistics::argmax_variance_per_feature(subset.begin(), subset.end(), n_features),
              ffcl::common::math::statistics::argmax_variance_per_feature(indices.begin(),
                                                                          indices.end(),
                                                                          data.begin(),
                                                                          data.end(),
                                                                          n_features));
    EXPECT_EQ(ffcl::common::math::statistics::argmax_variance_per_feature(subset.begin(), subset.end(), n_features),
              ffcl::common::math::statistics::argmax_variance_per_feature(indices.begin(),
                                                                          indices.end(),
                                                                          data.begin(),
                                                                          data.end(),
                                                                          n_features,
                                                                          full_mask));
}

// Under a mask the largest-variance choice returns the feature the mask selects, not the position in the
// mask.
TYPED_TEST(MathStatisticsTestFixture, MaskedArgmaxReturnsTheFeatureNotTheMaskPosition) {
    using SampleType = TypeParam;

    // feature 0 is constant, feature 1 spreads, feature 2 spreads more
    const auto data    = std::vector<SampleType>{1, 0, 0, 1, 10, 100, 1, 20, 200};
    auto       indices = std::vector<std::size_t>{0, 1, 2};
    // the mask lists feature 2 first and feature 1 second, so the widest is at mask position 0
    auto mask = std::vector<std::size_t>{2, 1};

    EXPECT_EQ(ffcl::common::math::statistics::argmax_variance_per_feature(indices.begin(),
                                                                          indices.end(),
                                                                          data.begin(),
                                                                          data.end(),
                                                                          /*n_features=*/3,
                                                                          mask),
              2u);
}

// The label histogram is the cluster-size count both KMeans and the silhouette method use.
TEST(MathStatisticsTest, LabelHistogram) {
    const auto labels = std::vector<std::size_t>{2, 2, 1, 0, 0, 1, 0, 2, 0, 5};

    // one bin past the largest label
    EXPECT_EQ(ffcl::common::math::statistics::label_histogram(labels.begin(), labels.end()),
              (std::vector<std::size_t>{4, 2, 3, 0, 0, 1}));

    // a fixed bin count keeps the empty bins at the end
    EXPECT_EQ(ffcl::common::math::statistics::label_histogram(labels.begin(), labels.end(), 8),
              (std::vector<std::size_t>{4, 2, 3, 0, 0, 1, 0, 0}));

    // an empty range has no bins
    EXPECT_TRUE(ffcl::common::math::statistics::label_histogram(labels.begin(), labels.begin()).empty());
}

// normalize_min_max read the minimum and maximum of an empty range through `last`: a null dereference
// for an empty vector (UBSan: "load of null pointer", then SEGV). An empty range normalizes to an empty
// vector.
TEST(MathStatisticsTest, NormalizeMinMaxOfAnEmptyRangeIsEmpty) {
    auto values = std::vector<double>{};
    EXPECT_TRUE(ffcl::common::math::statistics::normalize_min_max(values.begin(), values.end()).empty());

    values = {2.0, 4.0, 3.0};
    EXPECT_EQ(ffcl::common::math::statistics::normalize_min_max(values.begin(), values.end()),
              (std::vector<double>{1.0, 0.0, 0.5}));
}

// argmin/argmax used to return the position as the element type, so a sequence of floats returned a
// float. The position is an index and must stay one whatever the element type is.
TEST(MathStatisticsTest, ArgminArgmaxReturnAnIndex) {
    const auto values = std::vector<float>{3.0f, 1.0f, 4.0f, 1.5f};

    static_assert(
        std::is_same_v<decltype(ffcl::common::math::statistics::argmin(values.begin(), values.end())), std::size_t>);
    static_assert(
        std::is_same_v<decltype(ffcl::common::math::statistics::argmax(values.begin(), values.end())), std::size_t>);

    EXPECT_EQ(ffcl::common::math::statistics::argmin(values.begin(), values.end()), 1u);
    EXPECT_EQ(ffcl::common::math::statistics::argmax(values.begin(), values.end()), 2u);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}