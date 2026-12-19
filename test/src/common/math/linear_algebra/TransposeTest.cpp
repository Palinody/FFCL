#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "Range2DBaseFixture.hpp"

#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/linear_algebra/Transpose.hpp"

#include <vector>

template <typename SampleType>
class TransposeTestFixture : public Range2DBaseFixture<SampleType> {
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

        n_samples_  = 20;
        n_features_ = 7;
        n_tests_    = 10;
    }

  protected:
    SampleType  lower_bound_;
    SampleType  upper_bound_;
    std::size_t n_samples_;
    std::size_t n_features_;
    std::size_t n_tests_;
};

using DataTypes = ::testing::Types<int, std::size_t, float, double>;
TYPED_TEST_SUITE(TransposeTestFixture, DataTypes);

TYPED_TEST(TransposeTestFixture, TransposeSerialTest) {
    for (std::size_t test_index = 0; test_index < this->n_tests_; ++test_index) {
        const auto data = this->generate_random_uniform_vector(this->n_samples_,
                                                               this->n_features_,
                                                               this->lower_bound_,
                                                               this->upper_bound_);

        const auto [transposed_data, n_samples_transposed, n_features_transposed] =
            ffcl::common::math::linear_algebra::transpose(ffcl::make_samples_view(data, this->n_features_));

        ASSERT_EQ(data.size(), transposed_data.size());

        // retrieve the original data
        const auto [orig_data, n_samples_orig, n_features_orig] = ffcl::common::math::linear_algebra::transpose(
            ffcl::make_samples_view(transposed_data, n_features_transposed));

        ASSERT_EQ(n_samples_orig, this->n_samples_);
        ASSERT_EQ(n_features_orig, this->n_features_);

        ASSERT_EQ(data, orig_data);

#if defined(VERBOSE) && VERBOSE == true
        this->print_data(data, this->n_features_);
        printf("\n");
        this->print_data(transposed_data, n_features_transposed);
        printf("\n");
        this->print_data(orig_data, n_features_orig);
        printf("\n");
#endif
    }
}

TYPED_TEST(TransposeTestFixture, TransposeOpenMPTest) {
    for (std::size_t test_index = 0; test_index < this->n_tests_; ++test_index) {
        const auto data = this->generate_random_uniform_vector(this->n_samples_,
                                                               this->n_features_,
                                                               this->lower_bound_,
                                                               this->upper_bound_);

        const auto [transposed_data, n_samples_transposed, n_features_transposed] =
            ffcl::common::math::linear_algebra::transpose_parallel_openmp(
                ffcl::make_samples_view(data, this->n_features_));

        ASSERT_EQ(data.size(), transposed_data.size());

        // retrieve the original data
        const auto [orig_data, n_samples_orig, n_features_orig] =
            ffcl::common::math::linear_algebra::transpose_parallel_openmp(
                ffcl::make_samples_view(transposed_data, n_features_transposed));

        ASSERT_EQ(n_samples_orig, this->n_samples_);
        ASSERT_EQ(n_features_orig, this->n_features_);

        ASSERT_EQ(data, orig_data);

#if defined(VERBOSE) && VERBOSE == true
        this->print_data(data, this->n_features_);
        printf("\n");
        this->print_data(transposed_data, n_features_transposed);
        printf("\n");
        this->print_data(orig_data, n_features_orig);
        printf("\n");
#endif
    }
}

// The transposed view reads the same buffer column-major: no copy, the same values as the copied transpose.
TYPED_TEST(TransposeTestFixture, TransposedViewMatchesTheCopy) {
    const auto data    = this->generate_random_uniform_vector(this->n_samples_,
                                                              this->n_features_,
                                                              this->lower_bound_,
                                                              this->upper_bound_);
    const auto samples = ffcl::make_samples_view(data, this->n_features_);

    const auto view                                 = ffcl::common::math::linear_algebra::transposed_view(samples);
    const auto [transposed_data, n_rows, n_columns] = ffcl::common::math::linear_algebra::transpose(samples);

    ASSERT_EQ(view.extent(0), n_rows);
    ASSERT_EQ(view.extent(1), n_columns);
    ASSERT_EQ(view.data_handle(), data.data());
    for (std::size_t row = 0; row < n_rows; ++row) {
        for (std::size_t column = 0; column < n_columns; ++column) {
            ASSERT_EQ(view.data_handle()[row + column * view.extent(0)], transposed_data[row * n_columns + column]);
        }
    }
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}