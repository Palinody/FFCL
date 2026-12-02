#include <gtest/gtest.h>

#include "ffcl/datastruct/range_image/SensorGeometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace {

using ffcl::datastruct::kPi;
using ffcl::datastruct::SensorGeometry;

constexpr double kDegree = kPi / 180.0;

auto angle_between(const std::array<double, 3>& left, const std::array<double, 3>& right) -> double {
    const auto dot = left[0] * right[0] + left[1] * right[1] + left[2] * right[2];
    return std::acos(std::clamp(dot, -1.0, 1.0));
}

TEST(SensorGeometryTest, GridSizeFollowsTheFieldsOfView) {
    const auto geometry = SensorGeometry{30.0 * kDegree, 360.0 * kDegree, 0.2 * kDegree};

    // the rows include both edges of the vertical field of view
    EXPECT_EQ(geometry.n_rows(), 151u);
    EXPECT_EQ(geometry.n_columns(), 1800u);
    EXPECT_EQ(geometry.n_pixels(), 151u * 1800u);
    EXPECT_TRUE(geometry.wraps_columns());
    EXPECT_NEAR(geometry.row_step(), 0.2 * kDegree, 1e-12);
    EXPECT_NEAR(geometry.column_step(), 0.2 * kDegree, 1e-12);
}

TEST(SensorGeometryTest, PartialTurnDoesNotWrap) {
    const auto geometry = SensorGeometry{20.0 * kDegree, 120.0 * kDegree, 0.5 * kDegree};

    EXPECT_EQ(geometry.n_rows(), 41u);
    EXPECT_EQ(geometry.n_columns(), 240u);
    EXPECT_FALSE(geometry.wraps_columns());
}

TEST(SensorGeometryTest, RaysFollowTheElevationAndAzimuth) {
    const auto geometry = SensorGeometry{20.0 * kDegree, 90.0 * kDegree, 1.0 * kDegree};

    // row 0 is the top edge, column 0 the start of the azimuth range
    const auto top = geometry.ray(0, 0);
    EXPECT_NEAR(top[2], std::sin(10.0 * kDegree), 1e-12);
    EXPECT_NEAR(top[0], std::cos(10.0 * kDegree), 1e-12);

    // the bottom row is the lower edge
    const auto bottom = geometry.ray(20, 0);
    EXPECT_NEAR(bottom[2], std::sin(-10.0 * kDegree), 1e-12);

    // neighbouring columns are one step apart, the last one included
    const auto first = geometry.ray(10, 0);
    const auto last  = geometry.ray(10, 89);
    EXPECT_NEAR(angle_between(first, last), 89.0 * kDegree, 1e-9);
}

TEST(SensorGeometryTest, FullTurnWrapsTheColumns) {
    const auto geometry = SensorGeometry::full_turn(30.0 * kDegree, 1.0 * kDegree);

    EXPECT_TRUE(geometry.wraps_columns());
    EXPECT_EQ(geometry.n_columns(), 360u);
    // the last column is one step before the first one again (on the equator, where the azimuth step is the
    // angle between the rays)
    EXPECT_NEAR(angle_between(geometry.ray(15, 359), geometry.ray(15, 0)), 1.0 * kDegree, 1e-9);
}

TEST(SensorGeometryTest, CustomElevationTop) {
    const auto geometry = SensorGeometry{20.0 * kDegree, 90.0 * kDegree, 1.0 * kDegree, 5.0 * kDegree};

    EXPECT_NEAR(geometry.elevation_of(0), 5.0 * kDegree, 1e-12);
    EXPECT_NEAR(geometry.elevation_of(20), -15.0 * kDegree, 1e-12);
}

TEST(SensorGeometryTest, RejectsBadGeometry) {
    EXPECT_THROW((SensorGeometry{0.0, kPi, 0.1 * kDegree}), std::invalid_argument);
    EXPECT_THROW((SensorGeometry{20.0 * kDegree, 0.0, 0.1 * kDegree}), std::invalid_argument);
    EXPECT_THROW((SensorGeometry{20.0 * kDegree, kPi, 0.0}), std::invalid_argument);
    EXPECT_THROW((SensorGeometry{20.0 * kDegree, kPi, -1.0 * kDegree}), std::invalid_argument);
    EXPECT_THROW((SensorGeometry{200.0 * kDegree, kPi, 1.0 * kDegree}), std::invalid_argument);
    EXPECT_THROW((SensorGeometry{20.0 * kDegree, 400.0 * kDegree, 1.0 * kDegree}), std::invalid_argument);
    // a horizontal field of view narrower than one column has no pixels
    EXPECT_THROW((SensorGeometry{20.0 * kDegree, 0.1 * kDegree, 1.0 * kDegree}), std::invalid_argument);
}

TEST(SensorGeometryTest, RejectsRowsOutsideTheSphere) {
    EXPECT_THROW((SensorGeometry{20.0 * kDegree, kPi, 1.0 * kDegree, 100.0 * kDegree}), std::invalid_argument);
    EXPECT_THROW((SensorGeometry{20.0 * kDegree, kPi, 1.0 * kDegree, -85.0 * kDegree}), std::invalid_argument);
}

}  // namespace
