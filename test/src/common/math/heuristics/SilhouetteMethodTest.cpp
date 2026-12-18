#include <gtest/gtest.h>

#include "ffcl/common/math/heuristics/SilhouetteMethod.hpp"

#include "base_fixtures/OracleFixtures.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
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
    const auto scores = ffcl::common::math::heuristics::silhouette(kWellSeparated.begin(),
                                                                   kWellSeparated.end(),
                                                                   2,
                                                                   kWellSeparatedLabels.begin(),
                                                                   kWellSeparatedLabels.end());

    ASSERT_EQ(scores.size(), kWellSeparatedLabels.size());

    const auto mean = ffcl::common::math::heuristics::get_average_silhouette(scores.begin(), scores.end());

    EXPECT_GT(mean, 0.9f);
    EXPECT_LE(mean, 1.0f);
}

// A single cluster has no sibling to compare against and the implementation divides by zero, so the
// mean silhouette is NaN. It cannot be asserted here because the library is built with -Ofast, which
// implies -ffinite-math-only and makes std::isnan() a constant false. Recorded in
// benchmark/README.md instead.

// Interleaving the clusters (alternate labels) must lower the score below the well separated case.
TEST(SilhouetteMethodTest, InterleavedLabelsScoreLower) {
    const auto interleaved_labels = std::vector<std::size_t>{0, 1, 0, 1, 0, 1};

    const auto well_separated_scores = ffcl::common::math::heuristics::silhouette(kWellSeparated.begin(),
                                                                                  kWellSeparated.end(),
                                                                                  2,
                                                                                  kWellSeparatedLabels.begin(),
                                                                                  kWellSeparatedLabels.end());

    const auto interleaved_scores = ffcl::common::math::heuristics::silhouette(kWellSeparated.begin(),
                                                                               kWellSeparated.end(),
                                                                               2,
                                                                               interleaved_labels.begin(),
                                                                               interleaved_labels.end());

    const auto well_separated_mean =
        ffcl::common::math::heuristics::get_average_silhouette(well_separated_scores.begin(),
                                                               well_separated_scores.end());
    const auto interleaved_mean =
        ffcl::common::math::heuristics::get_average_silhouette(interleaved_scores.begin(), interleaved_scores.end());

    EXPECT_LT(interleaved_mean, well_separated_mean);
}

// ------------------------------------------------------------------------------------------------
//  exact values against Rousseeuw's definition
// ------------------------------------------------------------------------------------------------

namespace heuristics = ffcl::common::math::heuristics;

// Rousseeuw (1987), in double: a(i) is the mean distance to the other members of i's cluster, b(i) the
// smallest mean distance to another cluster, s(i) = (b - a) / max(a, b), and s(i) = 0 for a sample
// alone in its cluster.
struct SilhouetteOracle {
    std::vector<double> cohesion;
    std::vector<double> separation;
    std::vector<double> scores;
};

template <typename T>
auto silhouette_oracle(const std::vector<T>& data, std::size_t n_features, const std::vector<std::size_t>& labels)
    -> SilhouetteOracle {
    const auto n_samples  = labels.size();
    const auto n_clusters = *std::max_element(labels.begin(), labels.end()) + 1;

    auto result = SilhouetteOracle{std::vector<double>(n_samples),
                                   std::vector<double>(n_samples),
                                   std::vector<double>(n_samples)};

    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        auto sums  = std::vector<double>(n_clusters, 0.0);
        auto sizes = std::vector<std::size_t>(n_clusters, 0);
        for (std::size_t other_index = 0; other_index < n_samples; ++other_index) {
            ++sizes[labels[other_index]];
            if (other_index != sample_index) {
                sums[labels[other_index]] += ffcl::oracle::distance(data, n_features, sample_index, other_index);
            }
        }
        const auto own = labels[sample_index];
        auto       b   = std::numeric_limits<double>::infinity();
        for (std::size_t cluster = 0; cluster < n_clusters; ++cluster) {
            if (cluster != own && sizes[cluster] > 0) {
                b = std::min(b, sums[cluster] / static_cast<double>(sizes[cluster]));
            }
        }
        const auto a = sizes[own] > 1 ? sums[own] / static_cast<double>(sizes[own] - 1) : 0.0;

        result.cohesion[sample_index]   = a;
        result.separation[sample_index] = b;
        result.scores[sample_index]     = sizes[own] > 1 ? (b - a) / std::max(a, b) : 0.0;
    }
    return result;
}

template <typename T>
auto run_silhouette(const std::vector<T>& data, std::size_t n_features, const std::vector<std::size_t>& labels) {
    return heuristics::silhouette(data.begin(), data.end(), n_features, labels.begin(), labels.end());
}

template <typename T>
constexpr double kSilhouetteTolerance = std::is_same_v<T, float> ? 1e-4 : 1e-12;

// Points 0, 2 | 5, 9 on a line:
//   s(0) = 1 - 2/7 = 5/7, s(2) = 1 - 2/5 = 0.6, s(5) = 0 (a = b = 4), s(9) = 1 - 4/8 = 0.5
template <typename T>
void expect_hand_computed_example() {
    const auto data   = std::vector<T>{0, 2, 5, 9};
    const auto labels = std::vector<std::size_t>{0, 0, 1, 1};

    const auto scores = run_silhouette(data, 1, labels);
    ASSERT_EQ(scores.size(), 4u);

    const auto tolerance = kSilhouetteTolerance<T>;
    EXPECT_NEAR(scores[0], 5.0 / 7.0, tolerance);
    EXPECT_NEAR(scores[1], 0.6, tolerance);
    EXPECT_NEAR(scores[2], 0.0, tolerance);
    EXPECT_NEAR(scores[3], 0.5, tolerance);

    EXPECT_NEAR(heuristics::get_average_silhouette(scores.begin(), scores.end()),
                (5.0 / 7.0 + 0.6 + 0.0 + 0.5) / 4.0,
                tolerance);
}

TEST(SilhouetteMethodTest, MatchesAHandComputedExampleForFloatAndDouble) {
    expect_hand_computed_example<float>();
    expect_hand_computed_example<double>();
}

// Random lattice data with random labels (every cluster holds at least two samples), so the scores
// cover the whole of [-1, 1]; cohesion, separation and the scores are checked sample by sample.
template <typename T>
void expect_matches_the_oracle() {
    for (const std::size_t n_features : {1u, 3u, 6u}) {
        for (const std::size_t n_clusters : {2u, 3u, 5u}) {
            SCOPED_TRACE("n_features " + std::to_string(n_features) + ", n_clusters " + std::to_string(n_clusters));

            constexpr std::size_t n_samples = 40;
            const auto data = ffcl::oracle::lattice_samples<T>(n_samples,
                                                               n_features,
                                                               static_cast<std::uint32_t>(7 * n_features + n_clusters));

            auto labels = std::vector<std::size_t>(n_samples);
            for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
                labels[sample_index] = sample_index % n_clusters;
            }
            auto generator = std::mt19937(static_cast<std::mt19937::result_type>(n_features * 31 + n_clusters));
            std::shuffle(labels.begin(), labels.end(), generator);

            const auto expected = silhouette_oracle(data, n_features, labels);

            const auto cohesion =
                heuristics::cohesion(data.begin(), data.end(), n_features, labels.begin(), labels.end());
            const auto separation =
                heuristics::separation(data.begin(), data.end(), n_features, labels.begin(), labels.end());
            const auto scores = run_silhouette(data, n_features, labels);

            ASSERT_EQ(cohesion.size(), n_samples);
            ASSERT_EQ(separation.size(), n_samples);
            ASSERT_EQ(scores.size(), n_samples);

            const auto tolerance = kSilhouetteTolerance<T>;
            auto       mean      = 0.0;
            for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
                EXPECT_NEAR(cohesion[sample_index],
                            expected.cohesion[sample_index],
                            tolerance * (1.0 + expected.cohesion[sample_index]))
                    << "sample " << sample_index;
                EXPECT_NEAR(separation[sample_index],
                            expected.separation[sample_index],
                            tolerance * (1.0 + expected.separation[sample_index]))
                    << "sample " << sample_index;
                EXPECT_NEAR(scores[sample_index], expected.scores[sample_index], tolerance)
                    << "sample " << sample_index;
                EXPECT_GE(scores[sample_index], T{-1});
                EXPECT_LE(scores[sample_index], T{1});
                mean += expected.scores[sample_index];
            }
            EXPECT_NEAR(heuristics::get_average_silhouette(scores.begin(), scores.end()),
                        mean / static_cast<double>(n_samples),
                        tolerance);
        }
    }
}

TEST(SilhouetteMethodTest, MatchesRousseeuwsDefinitionForFloatFeatures) {
    expect_matches_the_oracle<float>();
}

TEST(SilhouetteMethodTest, MatchesRousseeuwsDefinitionForDoubleFeatures) {
    expect_matches_the_oracle<double>();
}

// A label that no sample carries is an empty cluster: it must neither be anyone's nearest cluster nor
// change any score, so {0, 2, 5} labels the same as {0, 1, 2}.
TEST(SilhouetteMethodTest, UnusedLabelsDoNotChangeTheScores) {
    const auto data = ffcl::oracle::lattice_samples<double>(30, 2, 11);

    auto contiguous = std::vector<std::size_t>(30);
    auto sparse     = std::vector<std::size_t>(30);
    for (std::size_t sample_index = 0; sample_index < 30; ++sample_index) {
        contiguous[sample_index] = sample_index % 3;
        sparse[sample_index]     = std::vector<std::size_t>{0, 2, 5}[sample_index % 3];
    }

    const auto contiguous_scores = run_silhouette(data, 2, contiguous);
    const auto sparse_scores     = run_silhouette(data, 2, sparse);

    ASSERT_EQ(contiguous_scores.size(), sparse_scores.size());
    for (std::size_t sample_index = 0; sample_index < contiguous_scores.size(); ++sample_index) {
        EXPECT_NEAR(contiguous_scores[sample_index], sparse_scores[sample_index], 1e-12) << "sample " << sample_index;
    }
}

TEST(SilhouetteMethodTest, ClusterSizesCountEveryLabelUpToTheLargest) {
    const auto labels = std::vector<std::size_t>{2, 2, 1, 0, 0, 1, 0, 2, 0, 5};
    const auto sizes  = heuristics::get_cluster_sizes(labels.begin(), labels.end());

    EXPECT_EQ(sizes, (std::vector<std::size_t>{4, 2, 3, 0, 0, 1}));
}

// Rousseeuw defines s(i) = 0 for a sample alone in its cluster (and the header documents
// "s[i] = 0 if |C{I}| = 1"). Scoring it 1 rewards any k that splits off outliers into singletons.
TEST(SilhouetteMethodTest, ASampleAloneInItsClusterScoresZero) {
    const auto data   = std::vector<double>{0, 1, 2, 10, 20, 21};
    const auto labels = std::vector<std::size_t>{0, 0, 0, 1, 2, 2};

    const auto scores   = run_silhouette(data, 1, labels);
    const auto expected = silhouette_oracle(data, 1, labels);

    ASSERT_EQ(scores.size(), 6u);
    EXPECT_NEAR(scores[3], 0.0, 1e-12) << "the singleton {10} scores " << scores[3];
    for (std::size_t sample_index = 0; sample_index < scores.size(); ++sample_index) {
        EXPECT_NEAR(scores[sample_index], expected.scores[sample_index], 1e-12) << "sample " << sample_index;
    }
}

// With a single non-empty cluster no sample has a neighbouring cluster: every score is 0 (scikit-learn
// rejects the input; scoring it 1 would make k = 1 look perfect).
TEST(SilhouetteMethodTest, ASingleNonEmptyClusterScoresZeroEverywhere) {
    const auto data = std::vector<double>{0, 1, 2, 10};

    for (const auto& labels : {std::vector<std::size_t>{0, 0, 0, 0}, std::vector<std::size_t>{3, 3, 3, 3}}) {
        EXPECT_EQ(run_silhouette(data, 1, labels), std::vector<double>(4, 0.0));
    }
    EXPECT_EQ(run_silhouette(std::vector<double>{5}, 1, std::vector<std::size_t>{0}), std::vector<double>(1, 0.0));
}

// Non-finite samples are rejected like at every other entry point.
TEST(SilhouetteMethodTest, NonFiniteSamplesAreRejected) {
#if !defined(FFCL_VALIDATE_INPUT) || !FFCL_VALIDATE_INPUT
    GTEST_SKIP() << "FFCL_VALIDATE_INPUT is off: non-finite input is a caller precondition";
#endif
    const auto labels = std::vector<std::size_t>{0, 0, 1, 1};

    for (const auto bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        const auto data = std::vector<double>{0, 1, bad, 10};
        EXPECT_THROW(run_silhouette(data, 1, labels), std::invalid_argument);
    }
}

// Every sample's label is read, so the label range must have one label per sample: two labels for four
// samples were read past their end (ASan: heap-buffer-overflow). A negative label, such as the -1 noise
// label of scikit-learn's DBSCAN, counted into a cluster size far past the end. Both are rejected by the
// three entry points, whatever FFCL_VALIDATE_INPUT says.
TEST(SilhouetteMethodTest, LabelsMustBeOnePerSampleAndNotNegative) {
    const auto data = std::vector<double>{0, 0, 1, 1, 5, 5, 6, 6};

    const auto expect_rejected = [&data](const auto& labels, const char* context) {
        EXPECT_THROW(heuristics::silhouette(data.begin(), data.end(), 2, labels.begin(), labels.end()),
                     std::invalid_argument)
            << context;
        EXPECT_THROW(heuristics::cohesion(data.begin(), data.end(), 2, labels.begin(), labels.end()),
                     std::invalid_argument)
            << context;
        EXPECT_THROW(heuristics::separation(data.begin(), data.end(), 2, labels.begin(), labels.end()),
                     std::invalid_argument)
            << context;
    };
    expect_rejected(std::vector<std::size_t>{0, 1}, "two labels for four samples");
    expect_rejected(std::vector<std::size_t>{0, 0, 1, 1, 1}, "five labels for four samples");
    expect_rejected(std::vector<int>{-1, 0, 1, 1}, "a negative label");

    const auto labels = std::vector<int>{0, 0, 1, 1};
    EXPECT_EQ(heuristics::silhouette(data.begin(), data.end(), 2, labels.begin(), labels.end()).size(), 4u);
}

// The cluster sizes are counts and must not be held in the label type: with std::uint8_t labels a cluster
// of 256 samples had size 0, and the mean score of 256 samples near 0 and 4 near 100 came out as 0
// instead of 0.999.
TEST(SilhouetteMethodTest, ClusterSizesDoNotOverflowTheLabelType) {
    auto       data   = std::vector<double>{};
    auto       narrow = std::vector<std::uint8_t>{};
    auto       wide   = std::vector<std::size_t>{};
    const auto append = [&](double value, std::uint8_t label) {
        data.push_back(value);
        narrow.push_back(label);
        wide.push_back(label);
    };
    for (int index = 0; index < 256; ++index) {
        append(0.001 * index, 0);
    }
    for (int index = 0; index < 4; ++index) {
        append(100.0 + 0.001 * index, 1);
    }
    const auto sizes = heuristics::get_cluster_sizes(narrow.begin(), narrow.end());
    ASSERT_EQ(sizes.size(), 2u);
    EXPECT_EQ(static_cast<std::size_t>(sizes[0]), 256u);
    EXPECT_EQ(static_cast<std::size_t>(sizes[1]), 4u);

    const auto scores   = heuristics::silhouette(data.begin(), data.end(), 1, narrow.begin(), narrow.end());
    const auto expected = silhouette_oracle(data, 1, wide);
    EXPECT_NEAR(heuristics::get_average_silhouette(scores.begin(), scores.end()),
                std::accumulate(expected.scores.begin(), expected.scores.end(), 0.0) / 260.0,
                1e-12);
}

// Integral features still give fractional scores: the scores are means and ratios, and held in the
// feature type the means were truncated and every score here came out as 1 (expected 0.78 to 0.90).
TEST(SilhouetteMethodTest, IntegralFeaturesGiveFractionalScores) {
    const auto data   = std::vector<int>{0, 1, 2, 10, 11, 13};
    const auto labels = std::vector<std::size_t>{0, 0, 0, 1, 1, 1};

    const auto scores = run_silhouette(data, 1, labels);
    EXPECT_TRUE((std::is_same_v<std::decay_t<decltype(scores)>, std::vector<double>>))
        << "integral features score in double";

    const auto expected   = silhouette_oracle(data, 1, labels);
    const auto cohesion   = heuristics::cohesion(data.begin(), data.end(), 1, labels.begin(), labels.end());
    const auto separation = heuristics::separation(data.begin(), data.end(), 1, labels.begin(), labels.end());
    for (std::size_t sample_index = 0; sample_index < scores.size(); ++sample_index) {
        EXPECT_NEAR(scores[sample_index], expected.scores[sample_index], 1e-12) << "sample " << sample_index;
        EXPECT_NEAR(cohesion[sample_index], expected.cohesion[sample_index], 1e-12) << "sample " << sample_index;
        EXPECT_NEAR(separation[sample_index], expected.separation[sample_index], 1e-12) << "sample " << sample_index;
    }
}

// The mean of no score is 0, not a division by zero.
TEST(SilhouetteMethodTest, AverageOfAnEmptyRangeIsZero) {
    const auto scores = std::vector<float>{};
    EXPECT_EQ(heuristics::get_average_silhouette(scores.begin(), scores.end()), 0.0f);
}

// A label indexes the per-cluster buffers, which are sized from the largest label. A label above the sample count
// is rejected rather than read: SIZE_MAX wrapped the bin count of the cluster sizes to zero, and the counting then
// wrote past the end of the empty histogram; a huge label would size buffers far beyond the data. Labels numbered
// from 1 (0 unused) reach n_samples and stay valid.
TEST(SilhouetteMethodTest, LabelsAboveTheSampleCountAreRejected) {
    const auto data = std::vector<double>{0, 1, 4, 5};

    for (const auto& labels : {std::vector<std::size_t>{0, 0, 1, 5},
                               std::vector<std::size_t>{0, 0, 1, std::numeric_limits<std::size_t>::max()}}) {
        EXPECT_THROW(heuristics::silhouette(data.begin(), data.end(), 1, labels.begin(), labels.end()),
                     std::invalid_argument);
        EXPECT_THROW(heuristics::cohesion(data.begin(), data.end(), 1, labels.begin(), labels.end()),
                     std::invalid_argument);
        EXPECT_THROW(heuristics::separation(data.begin(), data.end(), 1, labels.begin(), labels.end()),
                     std::invalid_argument);
    }
    const auto largest = std::vector<std::uint64_t>{0, 0, 1, std::numeric_limits<std::uint64_t>::max()};
    EXPECT_THROW(heuristics::get_cluster_sizes(largest.begin(), largest.end()), std::invalid_argument);

    const auto from_zero = std::vector<int>{0, 0, 1, 1};
    const auto from_one  = std::vector<int>{1, 1, 4, 4};
    EXPECT_EQ(heuristics::silhouette(data.begin(), data.end(), 1, from_zero.begin(), from_zero.end()),
              heuristics::silhouette(data.begin(), data.end(), 1, from_one.begin(), from_one.end()));
}

}  // namespace
