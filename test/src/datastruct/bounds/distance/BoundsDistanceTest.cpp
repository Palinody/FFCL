#include <gtest/gtest.h>

#include "ffcl/datastruct/bounds/AABB.hpp"
#include "ffcl/datastruct/bounds/AABBWithCentroid.hpp"
#include "ffcl/datastruct/bounds/Ball.hpp"
#include "ffcl/datastruct/bounds/UnboundedBall.hpp"
#include "ffcl/datastruct/bounds/segment/LowerBoundAndUpperBound.hpp"

#include "ffcl/datastruct/bounds/distances/MinDistance.hpp"

#include <array>
#include <cmath>
#include <vector>
#include <limits>

TEST(AABBWithCentroidTest, MinDistanceTest) {
    using ValueType = double;

    using SegmentType = ffcl::datastruct::bounds::segment::LowerBoundAndUpperBound<ValueType>;

    const auto segment1 = SegmentType(0, 1);
    const auto segment2 = SegmentType(0, 1);

    const auto segment3 = SegmentType(0, 10);
    const auto segment4 = SegmentType(2, 2);

    const auto segments_vector_1 = std::vector<SegmentType>{segment1, segment2};
    const auto segments_vector_2 = std::vector<SegmentType>{segment3, segment4};

    const auto aabb1 = ffcl::datastruct::bounds::AABB<SegmentType>{segments_vector_1};
    const auto aabb2 = ffcl::datastruct::bounds::AABB<SegmentType>{segments_vector_2};

    const ValueType min_dist = ffcl::datastruct::bounds::min_distance(aabb1, aabb2);

    // std::cout << min_dist << "\n";

    EXPECT_NEAR(min_dist, 1, std::numeric_limits<ValueType>::epsilon());
}

TEST(AABBWithCentroidTest, MinDistanceBallTest) {
    using ValueType = double;

    const auto ball_1 = ffcl::datastruct::bounds::Ball<ValueType>{{-10, 0}, 1};
    const auto ball_2 = ffcl::datastruct::bounds::Ball<ValueType>{{10, 0}, 5};

    const ValueType min_dist = ffcl::datastruct::bounds::min_distance(ball_1, ball_2);

    // std::cout << min_dist << "\n";

    EXPECT_NEAR(min_dist, 14, std::numeric_limits<ValueType>::epsilon());
}

TEST(AABBWithCentroidTest, MinDistanceUnboundedBallTest) {
    using ValueType = double;

    const auto unbounded_ball_1 = ffcl::datastruct::bounds::UnboundedBall<ValueType>{{-10, 0}};
    const auto unbounded_ball_2 = ffcl::datastruct::bounds::UnboundedBall<ValueType>{{10, 0}};

    const ValueType min_dist = ffcl::datastruct::bounds::min_distance(unbounded_ball_1, unbounded_ball_2);

    // std::cout << min_dist << "\n";

    EXPECT_NEAR(min_dist, 0, std::numeric_limits<ValueType>::epsilon());
}

// A box smaller than one unit still has a positive distance from its centroid to its furthest bound. The
// accumulator used to be an integer, so every candidate was truncated to zero.
TEST(AABBWithCentroidTest, CentroidToFurthestBoundDistanceIsNotTruncated) {
    using SegmentType = ffcl::datastruct::bounds::segment::LowerBoundAndUpperBound<float>;
    using BoundType   = ffcl::datastruct::bounds::AABBWithCentroid<SegmentType>;

    const auto bound = BoundType{std::vector<SegmentType>{SegmentType{0.0F, 0.4F}, SegmentType{0.0F, 0.25F}}};

    // the centroid of each segment is its middle, so the furthest bound is 0.2 and 0.125 away
    EXPECT_FLOAT_EQ(bound.centroid_to_furthest_bound_distance(), 0.2F);
}

// The box-to-box and point-to-box gaps are the same arithmetic for every box type.
TEST(AABBWithCentroidTest, BoxDistancesAgreeBetweenBoxTypes) {
    using SegmentType = ffcl::datastruct::bounds::segment::LowerBoundAndUpperBound<float>;
    using BoundType   = ffcl::datastruct::bounds::AABBWithCentroid<SegmentType>;
    using AABBType    = ffcl::datastruct::bounds::AABB<SegmentType>;

    const auto segments_first  = std::vector<SegmentType>{SegmentType{0.0F, 1.0F}, SegmentType{0.0F, 1.0F}};
    const auto segments_second = std::vector<SegmentType>{SegmentType{3.0F, 4.0F}, SegmentType{0.5F, 1.5F}};

    const auto first_with_centroid  = BoundType{segments_first};
    const auto second_with_centroid = BoundType{segments_second};
    const auto first_aabb           = AABBType{segments_first};
    const auto second_aabb          = AABBType{segments_second};

    // the gap is 2 on the first feature and 0 on the second
    EXPECT_FLOAT_EQ(ffcl::datastruct::bounds::squared_min_distance(first_with_centroid, second_with_centroid), 4.0F);
    EXPECT_FLOAT_EQ(ffcl::datastruct::bounds::min_distance(first_aabb, second_aabb), 2.0F);

    // the diagonal of the first box is sqrt(2)
    EXPECT_FLOAT_EQ(first_with_centroid.diameter(), std::sqrt(2.0F));
    EXPECT_FLOAT_EQ(first_aabb.diameter(), std::sqrt(2.0F));

    // a point inside the box is at distance zero, a point outside at the gap
    const auto inside  = std::array<float, 2>{0.5F, 0.5F};
    const auto outside = std::array<float, 2>{3.0F, 0.5F};

    EXPECT_FLOAT_EQ(ffcl::datastruct::bounds::squared_min_distance(inside.begin(), inside.end(), first_with_centroid),
                    0.0F);
    EXPECT_FLOAT_EQ(ffcl::datastruct::bounds::squared_min_distance(outside.begin(), outside.end(), first_with_centroid),
                    4.0F);
    EXPECT_FLOAT_EQ(ffcl::datastruct::bounds::min_distance(outside.begin(), outside.end(), first_aabb), 2.0F);
}

// The ball-to-ball distance is the centroid distance minus both radii. It used to pass the second
// centroid's start as the first centroid's end.
TEST(BoundsDistanceTest, BallToBallDistanceUsesBothCentroids) {
    using BallType = ffcl::datastruct::bounds::Ball<float>;

    const auto first  = BallType{std::vector<float>{0.0F, 0.0F}, 1.0F};
    const auto second = BallType{std::vector<float>{10.0F, 0.0F}, 2.0F};

    // centroids are 10 apart, the radii sum to 3
    EXPECT_FLOAT_EQ(ffcl::datastruct::bounds::min_distance(first, second), 7.0F);

    // overlapping balls are at distance zero
    const auto third = BallType{std::vector<float>{1.0F, 0.0F}, 5.0F};
    EXPECT_FLOAT_EQ(ffcl::datastruct::bounds::min_distance(first, third), 0.0F);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}