// The restart driver KMeans and KMedoids share: it runs every candidate, stops a candidate that stopped
// changing, and reports the lowest-loss one.

#include "ffcl/common/algorithms/RestartDriver.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <utility>
#include <vector>

namespace {

// Each candidate starts at its own index and climbs to `kTarget`, one per step.
constexpr int kTarget = 5;

struct Candidate {
    int value = 0;
};

auto make_candidate(const std::size_t index) -> std::unique_ptr<Candidate> {
    return std::make_unique<Candidate>(Candidate{static_cast<int>(index)});
}

auto step(Candidate& candidate) -> int {
    if (candidate.value < kTarget) {
        ++candidate.value;
    }
    return candidate.value;
}

auto loss_of(const Candidate& candidate) -> int {
    return std::abs(candidate.value - kTarget);
}

auto state_of(const Candidate& candidate) -> int {
    return candidate.value;
}

auto same(const int& left, const int& right) -> bool {
    return left == right;
}

auto options(const std::size_t max_iter, const bool early_stopping, const std::size_t patience)
    -> ffcl::common::algorithms::RestartOptions {
    return ffcl::common::algorithms::RestartOptions{.max_iter       = max_iter,
                                                    .early_stopping = early_stopping,
                                                    .patience       = patience};
}

}  // namespace

TEST(RestartDriverTest, ReturnsTheLowestLossCandidate) {
    // three steps each: 0 -> 3 (loss 2), 1 -> 4 (loss 1), 2 -> 5, 3 -> 5, 4 -> 5 (loss 0)
    const auto [best_index, states] = ffcl::common::algorithms::run_restarts<Candidate, int>(5,
                                                                                             options(3, true, 0),
                                                                                             make_candidate,
                                                                                             state_of,
                                                                                             step,
                                                                                             loss_of,
                                                                                             same);

    EXPECT_EQ(best_index, 2u);
    EXPECT_EQ(states, (std::vector<int>{3, 4, 5, 5, 5}));
}

TEST(RestartDriverTest, RunsASingleCandidateDirectly) {
    const auto [best_index, states] = ffcl::common::algorithms::run_restarts<Candidate, int>(1,
                                                                                             options(10, true, 0),
                                                                                             make_candidate,
                                                                                             state_of,
                                                                                             step,
                                                                                             loss_of,
                                                                                             same);

    EXPECT_EQ(best_index, 0u);
    ASSERT_EQ(states.size(), 1u);
    EXPECT_EQ(states[0], kTarget);
}

TEST(RestartDriverTest, EarlyStoppingBreaksOnAnUnchangedState) {
    // a candidate already at the target never changes, so it stops after the first unchanged iteration
    auto steps_taken = std::atomic<std::size_t>{0};

    const auto counting_step = [&steps_taken](Candidate& candidate) {
        steps_taken.fetch_add(1, std::memory_order_relaxed);
        return step(candidate);
    };

    const auto [best_index, states] = ffcl::common::algorithms::run_restarts<Candidate, int>(
        1,
        options(100, true, 0),
        [](const std::size_t) { return std::make_unique<Candidate>(Candidate{kTarget}); },
        state_of,
        counting_step,
        loss_of,
        same);

    EXPECT_EQ(best_index, 0u);
    EXPECT_EQ(states[0], kTarget);
    // the first step changes nothing, so the second iteration sees the same state and stops
    EXPECT_EQ(steps_taken.load(), 2u);
}

TEST(RestartDriverTest, WithoutEarlyStoppingEveryIterationRuns) {
    auto steps_taken = std::atomic<std::size_t>{0};

    const auto counting_step = [&steps_taken](Candidate& candidate) {
        steps_taken.fetch_add(1, std::memory_order_relaxed);
        return step(candidate);
    };

    const auto [best_index, states] = ffcl::common::algorithms::run_restarts<Candidate, int>(2,
                                                                                             options(4, false, 0),
                                                                                             make_candidate,
                                                                                             state_of,
                                                                                             counting_step,
                                                                                             loss_of,
                                                                                             same);

    EXPECT_EQ(steps_taken.load(), 8u);
    EXPECT_EQ(best_index, 1u);
    EXPECT_EQ(states, (std::vector<int>{4, 5}));
}

// No iteration runs: every candidate keeps the state it started from, and the best initial state wins.
TEST(RestartDriverTest, ZeroIterationsReturnsTheInitialStates) {
    const auto [best_index, states] = ffcl::common::algorithms::run_restarts<Candidate, int>(3,
                                                                                             options(0, true, 0),
                                                                                             make_candidate,
                                                                                             state_of,
                                                                                             step,
                                                                                             loss_of,
                                                                                             same);

    EXPECT_EQ(best_index, 2u);
    EXPECT_EQ(states, (std::vector<int>{0, 1, 2}));
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
