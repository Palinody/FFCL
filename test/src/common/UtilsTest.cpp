#include <gtest/gtest.h>

#include "ffcl/common/Utils.hpp"

#include <cstddef>
#include <iterator>
#include <vector>

TEST(UtilsTest, IgnoreParametersAcceptsAnything) {
    // the helper only has to compile and do nothing
    ffcl::common::ignore_parameters(1, "test", 3.14);
}

TEST(UtilsTest, GetNSamplesDividesTheElementCountByTheFeatureCount) {
    const auto data       = std::vector<int>{1, 2, 3, 4, 5, 6};
    const auto n_features = std::size_t{2};

    EXPECT_EQ(ffcl::common::get_n_samples(data.begin(), data.end(), n_features), 3u);
}

TEST(UtilsTest, GetNSamplesOfASingleSample) {
    const auto data = std::vector<int>{1};

    EXPECT_EQ(ffcl::common::get_n_samples(data.begin(), data.end(), std::size_t{1}), 1u);
}

// The count is only meaningful when the buffer holds whole samples, so a mismatch has to trip the
// assertion rather than silently truncate.
#ifndef NDEBUG
TEST(UtilsTest, GetNSamplesDiesOnARaggedBuffer) {
    const auto data = std::vector<int>{1, 2, 3, 4, 5, 6};

    ASSERT_DEATH(ffcl::common::get_n_samples(data.begin(), data.end(), std::size_t{5}), ".*");
}
#endif

TEST(UtilsTest, PermutationFromIndicesReordersTheInput) {
    const auto input   = std::vector<int>{1, 2, 3, 4};
    const auto indices = std::vector<std::size_t>{3, 2, 0, 1};

    EXPECT_EQ(ffcl::common::permutation_from_indices(indices, input), (std::vector<int>{4, 3, 1, 2}));
}

TEST(UtilsTest, PermutationFromIndicesRejectsALengthMismatch) {
    const auto input   = std::vector<int>{1, 2, 3, 4};
    const auto indices = std::vector<std::size_t>{0, 1};

    EXPECT_THROW(ffcl::common::permutation_from_indices(indices, input), std::invalid_argument);
}

TEST(UtilsTest, RemapRangesFromIndicesReordersWholeRows) {
    const auto matrix   = std::vector<int>{1, 2, 3, 4, 5, 6};
    const auto indices  = std::vector<std::size_t>{2, 1, 0};
    const auto expected = std::vector<int>{5, 6, 3, 4, 1, 2};

    EXPECT_EQ(ffcl::common::remap_ranges_from_indices(indices, matrix, std::size_t{2}), expected);
}

TEST(UtilsTest, RemapRangesFromIndicesRejectsALengthMismatch) {
    const auto matrix  = std::vector<int>{1, 2, 3, 4, 5, 6};
    const auto indices = std::vector<std::size_t>{0, 1};

    EXPECT_THROW(ffcl::common::remap_ranges_from_indices(indices, matrix, std::size_t{2}), std::invalid_argument);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
