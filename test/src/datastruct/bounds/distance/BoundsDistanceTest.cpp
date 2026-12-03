#include "ffcl/common/Views.hpp"
#include "ffcl/datastruct/bounds/Ball.hpp"

#include <gtest/gtest.h>

#include <array>
#include <limits>
#include <span>
#include <vector>

namespace {

namespace bounds = ffcl::datastruct::bounds;

// A ball accepts a candidate strictly inside its radius, by squared distance.
TEST(BoundsDistanceTest, BallAcceptsInsideItsRadius) {
    const auto centre = std::array<float, 2>{0.0F, 0.0F};
    const auto ball   = bounds::Ball(std::span<const float, 2>(centre), 5.0F);

    static_assert(decltype(ball)::kIsDistanceBounded && decltype(ball)::kNFeatures == 2);

    const auto near = std::array<float, 2>{3.0F, 3.9F};
    const auto edge = std::array<float, 2>{3.0F, 4.0F};
    EXPECT_TRUE(ball.is_within_squared_bounds(ball.squared_distance_to_centroid(near)));
    EXPECT_FALSE(ball.is_within_squared_bounds(ball.squared_distance_to_centroid(edge)));
    EXPECT_FLOAT_EQ(ball.distance_to_centroid(edge), 5.0F);
    EXPECT_FLOAT_EQ(ball.centroid_to_furthest_bound_distance(), 5.0F);
    EXPECT_FLOAT_EQ(ball.diameter(), 10.0F);
}

// The unbounded ball accepts everything and reports an unreachable radius, which is the largest value for
// integral features: `numeric_limits<int>::infinity()` is 0.
TEST(BoundsDistanceTest, UnboundedBallAcceptsEverything) {
    const auto data    = std::vector<double>{-10.0, 0.0, 10.0, 0.0};
    const auto samples = ffcl::make_samples_view(data, 2);
    const auto ball    = bounds::UnboundedBall(ffcl::row(samples, 0));

    static_assert(!decltype(ball)::kIsDistanceBounded && decltype(ball)::kNFeatures == ffcl::dynamic_extent);

    EXPECT_TRUE(ball.is_within_squared_bounds(ball.squared_distance_to_centroid(ffcl::row(samples, 1))));
    EXPECT_DOUBLE_EQ(ball.distance_to_centroid(ffcl::row(samples, 1)), 20.0);
    EXPECT_EQ(ball.centroid_to_furthest_bound_distance(), std::numeric_limits<double>::infinity());

    const auto ints        = std::vector<int>{0, 0};
    const auto integer_box = bounds::UnboundedBall(std::span<const int>(ints));
    EXPECT_EQ(integer_box.centroid_to_furthest_bound_distance(), std::numeric_limits<int>::max());
}

// The ball keeps the static extent of its query: a row of a view with a compile-time feature count.
TEST(BoundsDistanceTest, BallKeepsTheStaticExtentOfTheQuery) {
    const auto data    = std::vector<float>{0.0F, 0.0F, 0.0F, 1.0F, 2.0F, 2.0F};
    const auto samples = ffcl::make_samples_view<3>(data);
    const auto ball    = bounds::Ball(ffcl::row(samples, 0), 3.5F);

    static_assert(std::same_as<typename decltype(ball)::CentroidType, std::span<const float, 3>>);
    EXPECT_FLOAT_EQ(ball.distance_to_centroid(ffcl::row(samples, 1)), 3.0F);
    EXPECT_TRUE(ball.is_in_bounds(ffcl::row(samples, 1)));
}

}  // namespace

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
