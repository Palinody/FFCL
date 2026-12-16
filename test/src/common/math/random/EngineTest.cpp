// The engine every draw goes through: a seed reproduces its sequence, in the same thread and in any other, and both
// halves of a 64-bit seed matter.

#include <gtest/gtest.h>

#include "ffcl/common/math/random/Engine.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <thread>
#include <vector>

namespace {

using namespace ffcl::common::math::random;

auto first_draws(EngineType engine, std::size_t length) -> std::vector<EngineType::result_type> {
    auto values = std::vector<EngineType::result_type>(length);

    for (auto& value : values) {
        value = engine();
    }
    return values;
}

TEST(EngineTest, ASeedReproducesTheSequence) {
    const auto first = first_draws(make_engine(std::uint64_t{1234}), 32);

    EXPECT_EQ(first_draws(make_engine(std::uint64_t{1234}), 32), first);

    auto in_another_thread = std::vector<EngineType::result_type>{};
    auto thread = std::thread([&in_another_thread] { in_another_thread = first_draws(make_engine(1234U), 32); });
    thread.join();

    EXPECT_EQ(in_another_thread, first);
}

TEST(EngineTest, AnOptionalSeedSeedsLikeThePlainOne) {
    EXPECT_EQ(first_draws(make_engine(std::optional<std::uint64_t>{99}), 16),
              first_draws(make_engine(std::uint64_t{99}), 16));
}

// Seeds that differ only in their upper 32 bits give different sequences: the whole seed reaches the state.
TEST(EngineTest, BothHalvesOfTheSeedMatter) {
    const auto low_seed  = std::uint64_t{7};
    const auto high_seed = std::uint64_t{7} | (std::uint64_t{1} << 40U);

    EXPECT_NE(first_draws(make_engine(low_seed), 16), first_draws(make_engine(high_seed), 16));
    EXPECT_NE(first_draws(make_engine(std::uint64_t{7}), 16), first_draws(make_engine(std::uint64_t{8}), 16));
}

TEST(EngineTest, EveryThreadHasItsOwnEngine) {
    const EngineType* main_engine_ptr  = &thread_local_engine();
    const EngineType* other_engine_ptr = nullptr;

    auto thread = std::thread([&other_engine_ptr] { other_engine_ptr = &thread_local_engine(); });
    thread.join();

    EXPECT_EQ(&thread_local_engine(), main_engine_ptr);
    EXPECT_NE(other_engine_ptr, main_engine_ptr);
}

}  // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
