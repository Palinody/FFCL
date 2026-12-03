// The wall-clock timer: it counts up, `reset` restarts the count, and `sleep` waits at least the
// requested time.

#include "ffcl/common/Timer.hpp"

#include <gtest/gtest.h>

#include <chrono>

TEST(TimerTest, ElapsedIsNotNegative) {
    const ffcl::common::Timer<ffcl::common::Milliseconds> timer;

    EXPECT_GE(timer.elapsed(), 0);
}

TEST(TimerTest, ElapsedGrowsAfterSleep) {
    const ffcl::common::Timer<ffcl::common::Milliseconds> timer;

    timer.sleep<ffcl::common::Milliseconds>(20);

    // `sleep_for` waits at least the requested duration
    EXPECT_GE(timer.elapsed(), 20);
}

TEST(TimerTest, ResetRestartsTheCount) {
    ffcl::common::Timer<ffcl::common::Milliseconds> timer;

    timer.sleep<ffcl::common::Milliseconds>(100);
    ASSERT_GE(timer.elapsed(), 100);

    timer.reset();

    EXPECT_LT(timer.elapsed(), 100);
}

TEST(TimerTest, EveryDurationUnitCounts) {
    const ffcl::common::Timer<ffcl::common::Seconds>      seconds;
    const ffcl::common::Timer<ffcl::common::Microseconds> microseconds;
    const ffcl::common::Timer<ffcl::common::Nanoseconds>  nanoseconds;

    EXPECT_GE(seconds.elapsed(), 0);
    EXPECT_GE(microseconds.elapsed(), 0);
    EXPECT_GE(nanoseconds.elapsed(), 0);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
