// The parallel helpers: every index is visited exactly once, the sum does not depend on the schedule,
// and the thread accessors stay in range in both the sequential and the threaded build.

#include "ffcl/common/Parallel.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <numeric>
#include <vector>

namespace {

constexpr std::size_t kCount = 1000;

}  // namespace

TEST(ParallelTest, ThreadCountIsAtLeastOne) {
    EXPECT_GE(ffcl::common::thread_count(), std::size_t{1});
}

TEST(ParallelTest, ThreadIndexIsInRange) {
    EXPECT_LT(ffcl::common::thread_index(), ffcl::common::thread_count());
}

TEST(ParallelTest, ForIndicesVisitsEveryIndexExactlyOnce) {
    auto visits = std::vector<int>(kCount, 0);

    ffcl::common::parallel_for_indices(kCount, 1, [&visits](const std::size_t index) { ++visits[index]; });

    for (const auto count : visits) {
        EXPECT_EQ(count, 1);
    }
}

TEST(ParallelTest, ForIndicesHandlesAnEmptyRange) {
    auto calls = std::size_t{0};

    ffcl::common::parallel_for_indices(0, 1, [&calls](const std::size_t) { ++calls; });

    EXPECT_EQ(calls, 0u);
}

TEST(ParallelTest, ForIndicesRunsSequentiallyBelowTheThreshold) {
    auto largest_thread = std::size_t{0};

    // `min_parallel` above the count keeps the loop on the calling thread
    ffcl::common::parallel_for_indices(kCount, kCount + 1, [&largest_thread](const std::size_t) {
        largest_thread = std::max(largest_thread, ffcl::common::thread_index());
    });

    EXPECT_EQ(largest_thread, 0u);
}

TEST(ParallelTest, SumIndicesMatchesTheArithmeticSeries) {
    const auto sum =
        ffcl::common::parallel_sum_indices(kCount, 1, std::size_t{0}, [](const std::size_t index) { return index; });

    EXPECT_EQ(sum, kCount * (kCount - 1) / 2);
}

TEST(ParallelTest, SumIndicesKeepsTheInitialValue) {
    const auto sum = ffcl::common::parallel_sum_indices(0, 1, std::size_t{42}, [](const std::size_t) { return 1; });

    EXPECT_EQ(sum, 42u);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
