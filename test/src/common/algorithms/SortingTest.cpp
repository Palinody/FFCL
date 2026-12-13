#include "ffcl/common/algorithms/Sorting.hpp"
#include "ffcl/common/Utils.hpp"

#include "Range2DBaseFixture.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <vector>

#include <iostream>
#include <random>

template <typename DataType>
class SortingTestFixture : public Range2DBaseFixture<DataType> {
  public:
    void SetUp() override {
        if constexpr (std::is_integral_v<DataType> && std::is_signed_v<DataType>) {
            lower_bound_ = -1;
            upper_bound_ = 1;

        } else if constexpr (std::is_integral_v<DataType> && std::is_unsigned_v<DataType>) {
            lower_bound_ = 0;
            upper_bound_ = 1;

        } else if constexpr (std::is_floating_point_v<DataType>) {
            lower_bound_ = -1;
            upper_bound_ = 1;
        }
        min_n_samples_  = 1;
        max_n_samples_  = 10;
        n_features_     = 1;
        n_random_tests_ = 5;
    }

  protected:
    DataType    lower_bound_;
    DataType    upper_bound_;
    std::size_t min_n_samples_;
    std::size_t max_n_samples_;
    std::size_t n_features_;
    std::size_t n_random_tests_;
};

using DataTypes = ::testing::Types<int, std::size_t, float, double>;
TYPED_TEST_SUITE(SortingTestFixture, DataTypes, );

TYPED_TEST(SortingTestFixture, MedianIndexOfThreeRangesTest) {
    // index has to be either 0, median or last index

    // the number of times to perform the tests
    for (std::size_t test_index = 0; test_index < this->n_random_tests_; ++test_index) {
        // tests on data from 1 to this->max_n_samples_ samples
        for (std::size_t samples = this->min_n_samples_; samples <= this->max_n_samples_; ++samples) {
            // tests on data from 1 to this->n_features_ features
            for (std::size_t features = 1; features <= this->n_features_; ++features) {
                const auto data =
                    this->generate_random_uniform_vector(samples, features, this->lower_bound_, this->upper_bound_);

                const auto data_indices = this->generate_indices(samples);

                // test on all the possible feature data_indices
                for (std::size_t feature_index = 0; feature_index < features; ++feature_index) {
                    const auto index = ffcl::common::algorithms::median_index_of_three(data_indices.begin(),
                                                                                       data_indices.end(),
                                                                                       data.begin(),
                                                                                       data.end(),
                                                                                       features,
                                                                                       feature_index);

                    ASSERT_TRUE(index == 0 || index == (samples - 1) / 2 || index == samples - 1);
                }
            }
        }
    }
}

TYPED_TEST(SortingTestFixture, PartitionAroundNTHRangeTest) {
    // range values should be equal to one of the ranges at row 0, median or last row

    // the number of times to perform the tests
    for (std::size_t test_index = 0; test_index < this->n_random_tests_; ++test_index) {
        // tests on data from 1 to this->max_n_samples_ samples
        for (std::size_t samples = this->min_n_samples_; samples <= this->max_n_samples_; ++samples) {
            // tests on data from 1 to this->n_features_ features
            for (std::size_t features = 1; features <= this->n_features_; ++features) {
                auto data =
                    this->generate_random_uniform_vector(samples, features, this->lower_bound_, this->upper_bound_);

                auto data_indices = this->generate_indices(samples);

                // test on all the possible feature indices
                for (std::size_t feature_index = 0; feature_index < features; ++feature_index) {
                    // check on all the possible pivot indices
                    for (std::size_t pivot_index = 0; pivot_index < samples; ++pivot_index) {
                        const auto new_pivot_index = ffcl::common::algorithms::partition_fat_pivot(data_indices.begin(),
                                                                                                   data_indices.end(),
                                                                                                   data.begin(),
                                                                                                   data.end(),
                                                                                                   features,
                                                                                                   pivot_index,
                                                                                                   feature_index);

                        // the values before the pivot according to the feature_index dimension should be less
                        // the values after the pivot according to the feature_index dimension should be greater or
                        // equal
                        const auto res = this->is_pivot_faulty(data_indices.begin(),
                                                               data_indices.end(),
                                                               data.begin(),
                                                               data.end(),
                                                               features,
                                                               new_pivot_index,
                                                               feature_index);

                        // print only if this->is_pivot_faulty returned values (meaning that its not valid)
                        if (res.has_value()) {
                            printf("n_samples: %ld, n_features: %ld\n", samples, features);
                            printf("pivot_index: %ld, feature_index: %ld\n", pivot_index, feature_index);

                            const auto pivot_value = data[new_pivot_index * features + feature_index];

                            const auto [not_pivot_index, not_pivot_value] = res.value();
                            if (not_pivot_index < new_pivot_index) {
                                std::cout << "Error, expected: not_pivot[" << not_pivot_index << "] < "
                                          << "pivot[" << new_pivot_index << "] but got: " << not_pivot_value << " < "
                                          << pivot_value << ", which is wrong.\n";

                            } else {
                                std::cout << "Error, expected: not_pivot[" << not_pivot_index << "] >= "
                                          << "pivot[" << new_pivot_index << "] but got: " << not_pivot_value
                                          << " >= " << pivot_value << ", which is wrong.\n";
                            }
                            printf("\n");
                            this->print_data(data, features);
                        }
                        // the pivot is valid if it didn't return std::nullopt
                        ASSERT_TRUE(!res.has_value());
                    }
                }
            }
        }
    }
}

TYPED_TEST(SortingTestFixture, QuickselectRangeTest) {
    // the number of times to perform the tests
    for (std::size_t test_index = 0; test_index < this->n_random_tests_; ++test_index) {
        // tests on data from 1 to this->max_n_samples_ samples
        for (std::size_t samples = this->min_n_samples_; samples <= this->max_n_samples_; ++samples) {
            // tests on data from 1 to this->n_features_ features
            for (std::size_t features = 1; features <= this->n_features_; ++features) {
                // tests on all the nth smallest elements at the target feature_index
                for (std::size_t kth_smallest_index = 0; kth_smallest_index < samples; ++kth_smallest_index) {
                    // test on all the possible feature indices
                    for (std::size_t feature_index = 0; feature_index < features; ++feature_index) {
                        auto ascending_elements_array = this->generate_ascending_elements_array(samples * features);

                        auto data_indices = this->generate_indices(samples);

                        auto shuffled_ascending_elements_array = this->shuffle_by_row(ascending_elements_array.begin(),
                                                                                      ascending_elements_array.end(),
                                                                                      features);

                        const auto [kth_smallest_index_begin, kth_smallest_index_end] =
                            ffcl::common::algorithms::quickselect_fat_pivot(data_indices.begin(),
                                                                            data_indices.end(),
                                                                            shuffled_ascending_elements_array.begin(),
                                                                            shuffled_ascending_elements_array.end(),
                                                                            features,
                                                                            kth_smallest_index,
                                                                            feature_index);

                        // the range returned from quickselect should be the same as in the sorted dataset at index
                        // kth_smallest_index
                        ASSERT_TRUE(this->ranges_equality(
                            shuffled_ascending_elements_array.begin() + *kth_smallest_index_begin * features,
                            shuffled_ascending_elements_array.begin() + *kth_smallest_index_begin * features + features,
                            ascending_elements_array.begin() + kth_smallest_index * features,
                            ascending_elements_array.begin() + kth_smallest_index * features + features));

                        // also check that the indices at kth_smallest_index are mapping to the correct range in the
                        // original dataset
                        ASSERT_TRUE(this->ranges_equality(
                            shuffled_ascending_elements_array.begin() + data_indices[kth_smallest_index] * features,
                            shuffled_ascending_elements_array.begin() + data_indices[kth_smallest_index] * features +
                                features,
                            ascending_elements_array.begin() + kth_smallest_index * features,
                            ascending_elements_array.begin() + kth_smallest_index * features + features));
                    }
                }
            }
        }
    }
}

TYPED_TEST(SortingTestFixture, QuicksortRangeTest) {
    // the number of times to perform the tests
    for (std::size_t test_index = 0; test_index < this->n_random_tests_; ++test_index) {
        // tests on data from 1 to this->max_n_samples_ samples
        for (std::size_t samples = this->min_n_samples_; samples <= this->max_n_samples_; ++samples) {
            // tests on data from 1 to this->n_features_ features
            for (std::size_t features = 1; features <= this->n_features_; ++features) {
                // tests on all the nth smallest elements at the target feature_index
                for (std::size_t pivot_index = 0; pivot_index < samples; ++pivot_index) {
                    // test on all the possible feature indices
                    for (std::size_t feature_index = 0; feature_index < features; ++feature_index) {
                        auto ascending_elements_array = this->generate_ascending_elements_array(samples * features);

                        auto data_indices = this->generate_indices(samples);

                        auto shuffled_ascending_elements_array = this->shuffle_by_row(ascending_elements_array.begin(),
                                                                                      ascending_elements_array.end(),
                                                                                      features);

                        // new_pivot_index indicates where the original pivot has moved after quicksort
                        const auto new_pivot_index =
                            ffcl::common::algorithms::quicksort(data_indices.begin(),
                                                                data_indices.end(),
                                                                shuffled_ascending_elements_array.begin(),
                                                                shuffled_ascending_elements_array.end(),
                                                                features,
                                                                pivot_index,
                                                                feature_index);

                        // sort the shuffled_ascending_elements_array with the index vector remapped inplace by
                        // quicksort
                        shuffled_ascending_elements_array =
                            ffcl::common::remap_ranges_from_indices(data_indices,
                                                                    shuffled_ascending_elements_array,
                                                                    features);

                        // the data sorted by quickselect should now be the same as the original dataset
                        // shuffled_ascending_elements_array has been sorted inplace by quicksort
                        ASSERT_TRUE(this->ranges_equality(shuffled_ascending_elements_array.begin(),
                                                          shuffled_ascending_elements_array.end(),
                                                          ascending_elements_array.begin(),
                                                          ascending_elements_array.end()));

                        // the data at new_pivot_index in the shuffled dataset sorted by quickselect should be equal to
                        // the original dataset
                        ASSERT_TRUE(this->ranges_equality(
                            shuffled_ascending_elements_array.begin() + new_pivot_index * features,
                            shuffled_ascending_elements_array.begin() + new_pivot_index * features + features,
                            ascending_elements_array.begin() + new_pivot_index * features,
                            ascending_elements_array.begin() + new_pivot_index * features + features));
                    }
                }
            }
        }
    }
}

// The counting sort has to place every element under its key, keep equal keys in element order and report
// the start offset of every key.
TEST(SortingTest, CountingSortByKeyIsStableAndReportsTheKeyStarts) {
    // values 0..9 with keys 0, 2, 1, 2, 0, 1, 2, 0, 1, 2
    const auto keys   = std::vector<std::size_t>{0, 2, 1, 2, 0, 1, 2, 0, 1, 2};
    auto       values = std::vector<std::size_t>(keys.size());
    std::iota(values.begin(), values.end(), std::size_t{0});

    auto output = std::vector<std::size_t>{};

    const auto key_start = ffcl::common::algorithms::counting_sort_by_key(
        /*n_keys=*/3,
        values,
        [&keys](std::size_t value) { return keys[value]; },
        [](std::size_t value) { return value; },
        output);

    ASSERT_EQ(key_start.size(), 4u);
    EXPECT_EQ(key_start[0], 0u);
    EXPECT_EQ(key_start[1], 3u);   // three elements with key 0
    EXPECT_EQ(key_start[2], 6u);   // three with key 1
    EXPECT_EQ(key_start[3], 10u);  // four with key 2

    ASSERT_EQ(output.size(), keys.size());

    // the keys of the output are non-decreasing
    for (std::size_t position = 1; position < output.size(); ++position) {
        EXPECT_LE(keys[output[position - 1]], keys[output[position]]);
    }
    // and within a key the element order is kept
    for (std::size_t key = 0; key < 3; ++key) {
        for (auto position = key_start[key] + 1; position < key_start[key + 1]; ++position) {
            EXPECT_LT(output[position - 1], output[position]) << "key " << key;
        }
    }
}

// A key with no elements still gets a start offset, and the offsets stay non-decreasing.
TEST(SortingTest, CountingSortHandlesEmptyKeys) {
    const auto elements = std::vector<std::size_t>{0, 4, 4, 1};

    auto output = std::vector<std::size_t>{};

    const auto key_start = ffcl::common::algorithms::counting_sort_by_key(
        /*n_keys=*/6,
        elements,
        [](std::size_t element) { return element; },
        [](std::size_t element) { return element; },
        output);

    ASSERT_EQ(key_start.size(), 7u);
    EXPECT_TRUE(std::is_sorted(key_start.begin(), key_start.end()));
    EXPECT_EQ(key_start[3], key_start[2]) << "key 2 is empty";
    EXPECT_EQ(key_start[4], key_start[3]) << "key 3 is empty";
    EXPECT_EQ(key_start[6], key_start[5]) << "key 5 is empty";
    EXPECT_EQ(output, (std::vector<std::size_t>{0, 1, 4, 4}));
}

// The radix sort has to be stable, otherwise the samples of a grid cell would not stay in index order.
TEST(SortingTest, RadixSortIsStable) {
    const auto keys   = std::vector<std::uint64_t>{5, 1, 5, 1, 5, 0};
    auto       order  = std::vector<std::size_t>{0, 1, 2, 3, 4, 5};
    auto       buffer = std::vector<std::size_t>{};

    ffcl::common::algorithms::stable_radix_sort_by_key(keys, order, buffer);

    EXPECT_EQ(order, (std::vector<std::size_t>{5, 1, 3, 0, 2, 4}));
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
