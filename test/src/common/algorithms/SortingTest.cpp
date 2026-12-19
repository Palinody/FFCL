#include "ffcl/common/algorithms/Sorting.hpp"
#include "ffcl/common/Views.hpp"

#include "Range2DBaseFixture.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <vector>

#include <iostream>
#include <random>

template <typename SampleType>
class SortingTestFixture : public Range2DBaseFixture<SampleType> {
  public:
    void SetUp() override {
        if constexpr (std::is_integral_v<SampleType> && std::is_signed_v<SampleType>) {
            lower_bound_ = -1;
            upper_bound_ = 1;

        } else if constexpr (std::is_integral_v<SampleType> && std::is_unsigned_v<SampleType>) {
            lower_bound_ = 0;
            upper_bound_ = 1;

        } else if constexpr (std::is_floating_point_v<SampleType>) {
            lower_bound_ = -1;
            upper_bound_ = 1;
        }
        min_n_samples_  = 1;
        max_n_samples_  = 10;
        n_features_     = 1;
        n_random_tests_ = 5;
    }

  protected:
    SampleType  lower_bound_;
    SampleType  upper_bound_;
    std::size_t min_n_samples_;
    std::size_t max_n_samples_;
    std::size_t n_features_;
    std::size_t n_random_tests_;
};

using DataTypes = ::testing::Types<int, std::size_t, float, double>;
TYPED_TEST_SUITE(SortingTestFixture, DataTypes);

namespace {

// The rows of `data` (row-major, `n_features` columns) in the order `indices` lists them.
template <typename SampleType>
auto rows_in_order(const std::vector<SampleType>&  data,
                   const std::vector<std::size_t>& indices,
                   std::size_t                     n_features) {
    auto ordered = std::vector<SampleType>();
    ordered.reserve(data.size());
    for (const auto index : indices) {
        ordered.insert(ordered.end(), data.begin() + index * n_features, data.begin() + (index + 1) * n_features);
    }
    return ordered;
}

template <typename SampleType>
auto row_of(const std::vector<SampleType>& data, std::size_t row, std::size_t n_features) {
    return std::vector<SampleType>(data.begin() + row * n_features, data.begin() + (row + 1) * n_features);
}

}  // namespace

TYPED_TEST(SortingTestFixture, MedianIndexOfThreeRangesTest) {
    // the index is the first, the middle or the last one
    for (std::size_t test_index = 0; test_index < this->n_random_tests_; ++test_index) {
        for (std::size_t samples = this->min_n_samples_; samples <= this->max_n_samples_; ++samples) {
            for (std::size_t features = 1; features <= this->n_features_; ++features) {
                const auto data =
                    this->generate_random_uniform_vector(samples, features, this->lower_bound_, this->upper_bound_);
                const auto data_indices = this->generate_indices(samples);
                const auto view         = ffcl::make_samples_view(data, features);

                for (std::size_t feature_index = 0; feature_index < features; ++feature_index) {
                    const auto index =
                        ffcl::common::algorithms::median_index_of_three(std::span<const std::size_t>(data_indices),
                                                                        view,
                                                                        feature_index);

                    ASSERT_TRUE(index == 0 || index == (samples - 1) / 2 || index == samples - 1);
                }
            }
        }
    }
}

TYPED_TEST(SortingTestFixture, PartitionAroundNTHRangeTest) {
    // after the partition, the keys before the pivot are smaller and the keys after it are not
    for (std::size_t test_index = 0; test_index < this->n_random_tests_; ++test_index) {
        for (std::size_t samples = this->min_n_samples_; samples <= this->max_n_samples_; ++samples) {
            for (std::size_t features = 1; features <= this->n_features_; ++features) {
                const auto data =
                    this->generate_random_uniform_vector(samples, features, this->lower_bound_, this->upper_bound_);
                auto       data_indices = this->generate_indices(samples);
                const auto view         = ffcl::make_samples_view(data, features);

                for (std::size_t feature_index = 0; feature_index < features; ++feature_index) {
                    for (std::size_t pivot_index = 0; pivot_index < samples; ++pivot_index) {
                        const auto new_pivot_index =
                            ffcl::common::algorithms::partition_fat_pivot(std::span(data_indices),
                                                                          view,
                                                                          pivot_index,
                                                                          feature_index);

                        const auto res = this->is_pivot_faulty(std::span<const std::size_t>(data_indices),
                                                               view,
                                                               new_pivot_index,
                                                               feature_index);

                        if (res.has_value()) {
                            std::cout << "n_samples " << samples << ", pivot_index " << pivot_index
                                      << ", faulty sample " << res->first << " with value " << res->second << "\n";
                            this->print_data(data, features);
                        }
                        ASSERT_TRUE(!res.has_value());
                    }
                }
            }
        }
    }
}

TYPED_TEST(SortingTestFixture, QuickselectRangeTest) {
    for (std::size_t test_index = 0; test_index < this->n_random_tests_; ++test_index) {
        for (std::size_t samples = this->min_n_samples_; samples <= this->max_n_samples_; ++samples) {
            for (std::size_t features = 1; features <= this->n_features_; ++features) {
                for (std::size_t kth_smallest_index = 0; kth_smallest_index < samples; ++kth_smallest_index) {
                    for (std::size_t feature_index = 0; feature_index < features; ++feature_index) {
                        const auto ascending = this->generate_ascending_elements_array(samples * features);
                        const auto shuffled  = this->shuffle_by_row(ascending, features);

                        auto data_indices = this->generate_indices(samples);

                        const auto pivot =
                            ffcl::common::algorithms::quickselect_fat_pivot(std::span(data_indices),
                                                                            ffcl::make_samples_view(shuffled, features),
                                                                            kth_smallest_index,
                                                                            feature_index);

                        // the pivot is the sample that sits at `kth_smallest_index` once sorted
                        ASSERT_EQ(pivot.size(), 1u);
                        ASSERT_EQ(row_of(shuffled, pivot[0], features),
                                  row_of(ascending, kth_smallest_index, features));
                        // and the index array points to it at that position
                        ASSERT_EQ(row_of(shuffled, data_indices[kth_smallest_index], features),
                                  row_of(ascending, kth_smallest_index, features));
                    }
                }
            }
        }
    }
}

TYPED_TEST(SortingTestFixture, QuicksortRangeTest) {
    for (std::size_t test_index = 0; test_index < this->n_random_tests_; ++test_index) {
        for (std::size_t samples = this->min_n_samples_; samples <= this->max_n_samples_; ++samples) {
            for (std::size_t features = 1; features <= this->n_features_; ++features) {
                for (std::size_t pivot_index = 0; pivot_index < samples; ++pivot_index) {
                    for (std::size_t feature_index = 0; feature_index < features; ++feature_index) {
                        const auto ascending = this->generate_ascending_elements_array(samples * features);
                        const auto shuffled  = this->shuffle_by_row(ascending, features);

                        auto data_indices = this->generate_indices(samples);

                        // where the initial pivot ends up once sorted
                        const auto new_pivot_index =
                            ffcl::common::algorithms::quicksort(std::span(data_indices),
                                                                ffcl::make_samples_view(shuffled, features),
                                                                pivot_index,
                                                                feature_index);

                        // the rows in the order of the sorted index array are the ascending dataset
                        const auto sorted = rows_in_order(shuffled, data_indices, features);

                        ASSERT_EQ(sorted, ascending);
                        ASSERT_EQ(row_of(sorted, new_pivot_index, features),
                                  row_of(ascending, new_pivot_index, features));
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
