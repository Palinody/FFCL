#include "ffcl/common/algorithms/Sorting.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace {

// The two sorts the grid buckets its samples with. Both are stable, which is what keeps the samples of
// a cell in index order.

using Items = std::vector<std::pair<std::uint64_t, std::size_t>>;

// The value records the input position, so a stable sort keeps equal keys in increasing value order.
auto random_items(std::size_t n_items, std::uint64_t key_space, unsigned seed) -> Items {
    auto generator = std::mt19937_64{seed};
    auto keys      = std::uniform_int_distribution<std::uint64_t>(0, key_space - 1);
    auto items     = Items(n_items);

    for (std::size_t index = 0; index < n_items; ++index) {
        items[index] = {keys(generator), index};
    }
    return items;
}

auto stable_order_of(const Items& items) -> std::vector<std::size_t> {
    auto expected = items;
    std::stable_sort(expected.begin(), expected.end(), [](const auto& left, const auto& right) {
        return left.first < right.first;
    });

    auto values = std::vector<std::size_t>(expected.size());
    std::transform(expected.begin(), expected.end(), values.begin(), [](const auto& item) { return item.second; });
    return values;
}

// --- counting sort -------------------------------------------------------------------------------

TEST(RadixSortTest, CountingSortIsStableAndReportsEveryKeyStart) {
    const auto items    = random_items(5000, 50, 1);
    const auto expected = stable_order_of(items);
    auto       sorted   = std::vector<std::size_t>{};

    const auto key_start = ffcl::common::algorithms::counting_sort_by_key(
        std::size_t{50},
        items,
        [](const auto& item) { return item.first; },
        [](const auto& item) { return item.second; },
        sorted);

    EXPECT_EQ(sorted, expected);
    ASSERT_EQ(key_start.size(), std::size_t{51});
    EXPECT_EQ(key_start.front(), std::size_t{0});
    EXPECT_EQ(key_start.back(), items.size());
    // every key's start is the previous key's end, so the ranges tile the output
    for (std::size_t key = 0; key < 50; ++key) {
        EXPECT_LE(key_start[key], key_start[key + 1]);
    }
}

TEST(RadixSortTest, CountingSortHandlesEmptyInputAndEmptyKeys) {
    auto       sorted = std::vector<std::size_t>{};
    const auto items  = Items{};

    const auto key_start = ffcl::common::algorithms::counting_sort_by_key(
        std::size_t{4},
        items,
        [](const auto& item) { return item.first; },
        [](const auto& item) { return item.second; },
        sorted);

    EXPECT_TRUE(sorted.empty());
    EXPECT_EQ(key_start, (std::vector<std::size_t>{0, 0, 0, 0, 0}));
}

// --- radix sort ----------------------------------------------------------------------------------

void expect_stable_radix_sort(const Items& items) {
    auto keys   = std::vector<std::uint64_t>(items.size());
    auto order  = std::vector<std::size_t>(items.size());
    auto buffer = std::vector<std::size_t>{};

    for (std::size_t index = 0; index < items.size(); ++index) {
        keys[index]  = items[index].first;
        order[index] = items[index].second;
    }
    ffcl::common::algorithms::stable_radix_sort_by_key(keys, order, buffer);

    EXPECT_EQ(order, stable_order_of(items));
}

TEST(RadixSortTest, RadixSortIsStableForEveryKeyWidth) {
    // one pass, several passes, and the full width of the key
    for (const auto key_space : {std::uint64_t{1} << 8, std::uint64_t{1} << 16, std::uint64_t{1} << 33}) {
        expect_stable_radix_sort(random_items(3000, key_space, 3));
    }
}

TEST(RadixSortTest, RadixSortHandlesEmptyAndSingleItemInput) {
    expect_stable_radix_sort({});
    expect_stable_radix_sort({{7, 0}});
}

TEST(RadixSortTest, RadixSortHandlesEqualKeys) {
    auto items = Items(1000, {42, 0});
    for (std::size_t index = 0; index < items.size(); ++index) {
        items[index].second = index;
    }
    expect_stable_radix_sort(items);
}

}  // namespace
