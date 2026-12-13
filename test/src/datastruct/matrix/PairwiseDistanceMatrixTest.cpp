#include <gtest/gtest.h>

#include "ffcl/common/Views.hpp"
#include "ffcl/datastruct/matrix/PairwiseDistanceMatrix.hpp"
#include "ffcl/datastruct/matrix/PairwiseDistanceMatrixDynamic.hpp"

#include <vector>

namespace {

using dType = float;

// 3 samples, 2 features, in a right angle at sample 0.
const std::vector<dType> kData = {
    0.0f,
    0.0f,  // sample 0
    3.0f,
    0.0f,  // sample 1  -> d(0,1) = 3
    0.0f,
    4.0f,  // sample 2  -> d(0,2) = 4, d(1,2) = 5
};

TEST(PairwiseDistanceMatrixTest, EntriesMatchTheEuclideanDistance) {
    const auto matrix = ffcl::datastruct::PairwiseDistanceMatrix(ffcl::make_samples_view(kData, 2));

    EXPECT_NEAR(matrix(0, 1), 3.0f, 1e-5f);
    EXPECT_NEAR(matrix(0, 2), 4.0f, 1e-5f);
    EXPECT_NEAR(matrix(1, 2), 5.0f, 1e-5f);
}

TEST(PairwiseDistanceMatrixTest, MatrixIsSymmetric) {
    const auto matrix = ffcl::datastruct::PairwiseDistanceMatrix(ffcl::make_samples_view(kData, 2));

    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            EXPECT_NEAR(matrix(row, column), matrix(column, row), 1e-6f);
        }
    }
}

TEST(PairwiseDistanceMatrixTest, DistanceToSelfIsZero) {
    const auto matrix = ffcl::datastruct::PairwiseDistanceMatrix(ffcl::make_samples_view(kData, 2));

    for (std::size_t index = 0; index < 3; ++index) {
        EXPECT_NEAR(matrix(index, index), 0.0f, 1e-6f);
    }
}

// The same entries whatever extents the samples view has, and the lazy matrix computes them identically.
TEST(PairwiseDistanceMatrixTest, SameEntriesForEveryExtentAndForTheLazyMatrix) {
    const auto dynamic_matrix = ffcl::datastruct::PairwiseDistanceMatrix(ffcl::make_samples_view(kData, 2));
    const auto static_matrix  = ffcl::datastruct::PairwiseDistanceMatrix(ffcl::make_samples_view<3, 2>(kData));
    const auto lazy_matrix    = ffcl::datastruct::PairwiseDistanceMatrixDynamic(ffcl::make_samples_view<2>(kData));

    ASSERT_EQ(static_matrix.n_rows(), 3u);
    ASSERT_EQ(lazy_matrix.n_rows(), 3u);

    for (std::size_t row = 0; row < 3; ++row) {
        for (std::size_t column = 0; column < 3; ++column) {
            EXPECT_EQ(dynamic_matrix(row, column), static_matrix(row, column));
            EXPECT_EQ(dynamic_matrix(row, column), lazy_matrix(row, column));
            EXPECT_EQ(ffcl::element(dynamic_matrix.view(), row, column), dynamic_matrix(row, column));
            EXPECT_EQ(dynamic_matrix.row_data(row)[column], dynamic_matrix(row, column));
        }
    }
}

}  // namespace
