#include <gtest/gtest.h>

#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/heuristics/SilhouetteMethod.hpp"

#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using dType = float;

// Two clusters that are far apart, each with a tight spread: every sample should score close to 1.
const std::vector<dType> kWellSeparated = {
    // clang-format off
    0.0f, 0.0f,  0.1f, 0.0f,  0.0f, 0.1f,
    10.0f, 10.0f, 10.1f, 10.0f, 10.0f, 10.1f,
    // clang-format on
};

const std::vector<std::size_t> kWellSeparatedLabels = {0, 0, 0, 1, 1, 1};

TEST(SilhouetteMethodTest, WellSeparatedClustersScoreNearOne) {
    const auto scores =
        ffcl::common::math::heuristics::silhouette(ffcl::make_samples_view(kWellSeparated, 2), kWellSeparatedLabels);

    ASSERT_EQ(scores.size(), kWellSeparatedLabels.size());

    const auto mean = ffcl::common::math::heuristics::get_average_silhouette(scores);

    EXPECT_GT(mean, 0.9f);
    EXPECT_LE(mean, 1.0f);
}

// A singleton cluster has no cohesion to compare against; its silhouette is defined as zero, not one.
TEST(SilhouetteMethodTest, SingletonClusterScoresZero) {
    const auto labels = std::vector<std::size_t>{0, 1, 1};

    const auto scores = ffcl::common::math::heuristics::silhouette(
        ffcl::make_samples_view(std::vector<dType>{0.0f, 0.0f, 10.0f, 10.0f, 10.1f, 10.0f}, 2),
        labels);

    ASSERT_EQ(scores.size(), 3u);
    EXPECT_EQ(scores[0], 0.0f);
}

// One cluster has no separation to measure: every score and the mean are zero.
TEST(SilhouetteMethodTest, SingleClusterScoresZero) {
    const auto labels = std::vector<std::size_t>{0, 0, 0, 0, 0, 0};

    const auto scores = ffcl::common::math::heuristics::silhouette(ffcl::make_samples_view(kWellSeparated, 2), labels);

    ASSERT_EQ(scores.size(), labels.size());
    for (const auto score : scores) {
        EXPECT_EQ(score, 0.0f);
    }
    EXPECT_EQ(ffcl::common::math::heuristics::get_average_silhouette(scores), 0.0f);
}

// The mean of an empty score range is zero, not 0 / 0.
TEST(SilhouetteMethodTest, EmptyAverageIsZero) {
    EXPECT_EQ(ffcl::common::math::heuristics::get_average_silhouette(std::vector<dType>{}), 0.0f);
}

// Interleaving the clusters (alternate labels) must lower the score below the well separated case.
TEST(SilhouetteMethodTest, InterleavedLabelsScoreLower) {
    const auto interleaved_labels = std::vector<std::size_t>{0, 1, 0, 1, 0, 1};

    const auto well_separated_scores =
        ffcl::common::math::heuristics::silhouette(ffcl::make_samples_view(kWellSeparated, 2), kWellSeparatedLabels);

    const auto interleaved_scores =
        ffcl::common::math::heuristics::silhouette(ffcl::make_samples_view(kWellSeparated, 2), interleaved_labels);

    const auto well_separated_mean = ffcl::common::math::heuristics::get_average_silhouette(well_separated_scores);
    const auto interleaved_mean    = ffcl::common::math::heuristics::get_average_silhouette(interleaved_scores);

    EXPECT_LT(interleaved_mean, well_separated_mean);
}

// The scores do not depend on the extents of the samples view, and the labels can be any integral range.
TEST(SilhouetteMethodTest, SameScoresForEveryExtentAndLabelRange) {
    const auto dynamic_scores =
        ffcl::common::math::heuristics::silhouette(ffcl::make_samples_view(kWellSeparated, 2), kWellSeparatedLabels);
    const auto static_scores =
        ffcl::common::math::heuristics::silhouette(ffcl::make_samples_view<6, 2>(kWellSeparated),
                                                   std::span<const std::size_t>(kWellSeparatedLabels));

    EXPECT_EQ(dynamic_scores, static_scores);
}

// Four points on a line, two clusters, computed by hand:
//   x = 0 (A): a = 1, b = (4 + 5) / 2 = 4.5, s = 1 - 1 / 4.5 = 7 / 9
//   x = 1 (A): a = 1, b = (3 + 4) / 2 = 3.5, s = 1 - 1 / 3.5 = 5 / 7
//   x = 4 (B): a = 1, b = (4 + 3) / 2 = 3.5, s = 5 / 7
//   x = 5 (B): a = 1, b = (5 + 4) / 2 = 4.5, s = 7 / 9
TEST(SilhouetteMethodTest, MatchesAHandComputedExample) {
    const auto data   = std::vector<double>{0.0, 1.0, 4.0, 5.0};
    const auto labels = std::vector<std::size_t>{0, 0, 1, 1};

    const auto scores = ffcl::common::math::heuristics::silhouette(ffcl::make_samples_view(data, 1), labels);
    ASSERT_EQ(scores.size(), 4u);
    EXPECT_NEAR(scores[0], 7.0 / 9.0, 1e-12);
    EXPECT_NEAR(scores[1], 5.0 / 7.0, 1e-12);
    EXPECT_NEAR(scores[2], 5.0 / 7.0, 1e-12);
    EXPECT_NEAR(scores[3], 7.0 / 9.0, 1e-12);
    EXPECT_NEAR(ffcl::common::math::heuristics::get_average_silhouette(scores), (7.0 / 9.0 + 5.0 / 7.0) / 2.0, 1e-12);

    // a negative score: x = 1 put in the far cluster
    const auto bad = ffcl::common::math::heuristics::silhouette(ffcl::make_samples_view(data, 1),
                                                                std::vector<std::size_t>{0, 1, 1, 1});
    // x = 1 (B): a = (3 + 4) / 2 = 3.5, b = 1, s = 1 / 3.5 - 1
    EXPECT_NEAR(bad[1], 1.0 / 3.5 - 1.0, 1e-12);
}

// A NaN or infinite coordinate is refused like everywhere else.
TEST(SilhouetteMethodTest, NonFiniteSamplesAreRejected) {
#if FFCL_VALIDATE_INPUT == 1
    for (const auto bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        const auto data = std::vector<double>{0.0, bad, 10.0};
        EXPECT_THROW(ffcl::common::math::heuristics::silhouette(ffcl::make_samples_view(data, 1),
                                                                std::vector<std::size_t>{0, 0, 1}),
                     std::invalid_argument);
    }
#else
    GTEST_SKIP() << "FFCL_VALIDATE_INPUT is off";
#endif
}

}  // namespace
