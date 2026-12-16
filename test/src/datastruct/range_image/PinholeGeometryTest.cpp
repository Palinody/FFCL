#include <gtest/gtest.h>

#include "ffcl/datastruct/range_image/PinholeGeometry.hpp"
#include "ffcl/datastruct/range_image/RangeGeometry.hpp"
#include "ffcl/datastruct/range_image/SensorGeometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace {

using ffcl::datastruct::PinholeGeometry;
using ffcl::datastruct::SensorGeometry;

static_assert(ffcl::datastruct::is_range_geometry_v<PinholeGeometry> &&
              ffcl::datastruct::is_range_geometry_v<SensorGeometry>);
static_assert(!PinholeGeometry::kColumnInvariant && SensorGeometry::kColumnInvariant);

auto angle_between(const std::array<double, 3>& left, const std::array<double, 3>& right) -> double {
    const auto dot = left[0] * right[0] + left[1] * right[1] + left[2] * right[2];
    return std::acos(std::clamp(dot, -1.0, 1.0));
}

TEST(PinholeGeometryTest, RaysAndRadialFactors) {
    const auto geometry = PinholeGeometry{{1000.0, 1000.0, 2.0, 1.0}, 3, 5};
    EXPECT_EQ(geometry.n_pixels(), 15u);
    EXPECT_FALSE(geometry.wraps_columns());
    EXPECT_TRUE(geometry.measures_axial_depth());

    // the principal point looks along the optical axis: depth and range agree
    const auto centre = geometry.ray(1, 2);
    EXPECT_DOUBLE_EQ(centre[2], 1.0);
    EXPECT_DOUBLE_EQ(geometry.radial_factor(1, 2), 1.0);

    // two columns to the right: range = depth * sqrt(1 + (2 / fx)^2)
    EXPECT_NEAR(geometry.radial_factor(1, 4), std::sqrt(1.0 + 4e-6), 1e-12);

    // neighbouring rays at the principal point are atan(1 / fx) apart, and every ray is a unit vector
    EXPECT_NEAR(angle_between(centre, geometry.ray(1, 3)), std::atan(1.0 / 1000.0), 1e-9);
    const auto corner = geometry.ray(0, 0);
    EXPECT_NEAR(corner[0] * corner[0] + corner[1] * corner[1] + corner[2] * corner[2], 1.0, 1e-12);
    EXPECT_LT(corner[0], 0.0);
    EXPECT_LT(corner[1], 0.0);
}

TEST(PinholeGeometryTest, ARangeImageHasNoFactor) {
    const auto geometry = PinholeGeometry{{10.0, 10.0, 0.0, 0.0}, 4, 4, PinholeGeometry::Measure::range};
    EXPECT_FALSE(geometry.measures_axial_depth());
    EXPECT_DOUBLE_EQ(geometry.radial_factor(3, 3), 1.0);
}

TEST(PinholeGeometryTest, TheAngleBetweenNeighboursShrinksAwayFromTheAxis) {
    // what makes the link table per pixel: on a spherical grid the angle depends on the rows only
    const auto geometry = PinholeGeometry{{100.0, 100.0, 50.0, 50.0}, 101, 101};
    const auto centre   = angle_between(geometry.ray(50, 50), geometry.ray(50, 51));
    const auto edge     = angle_between(geometry.ray(50, 99), geometry.ray(50, 100));
    EXPECT_GT(centre, edge * 1.2);
}

TEST(PinholeGeometryTest, RejectsBadIntrinsicsAndAnEmptyImage) {
    const double nan      = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();
    EXPECT_THROW((PinholeGeometry{{0.0, 1.0, 0.0, 0.0}, 2, 2}), std::invalid_argument);
    EXPECT_THROW((PinholeGeometry{{1.0, -1.0, 0.0, 0.0}, 2, 2}), std::invalid_argument);
    EXPECT_THROW((PinholeGeometry{{nan, 1.0, 0.0, 0.0}, 2, 2}), std::invalid_argument);
    EXPECT_THROW((PinholeGeometry{{1.0, infinity, 0.0, 0.0}, 2, 2}), std::invalid_argument);
    EXPECT_THROW((PinholeGeometry{{1.0, 1.0, nan, 0.0}, 2, 2}), std::invalid_argument);
    EXPECT_THROW((PinholeGeometry{{1.0, 1.0, 0.0, infinity}, 2, 2}), std::invalid_argument);
    EXPECT_THROW((PinholeGeometry{{1.0, 1.0, 0.0, 0.0}, 0, 2}), std::invalid_argument);
    EXPECT_THROW((PinholeGeometry{{1.0, 1.0, 0.0, 0.0}, 2, 0}), std::invalid_argument);
    EXPECT_NO_THROW((PinholeGeometry{{1.0, 1.0, -5.0, 100.0}, 2, 2}));
}

// The pixel count of the image must fit a std::size_t: 2^33 x 2^33 would wrap to 0.
TEST(PinholeGeometryTest, RejectsAPixelCountThatDoesNotFit) {
    const auto extent = std::size_t{1} << 33;
    EXPECT_THROW((PinholeGeometry{{1.0, 1.0, 0.0, 0.0}, extent, extent}), std::invalid_argument);
    EXPECT_NO_THROW((PinholeGeometry{{1.0, 1.0, 0.0, 0.0}, extent, 2}));
}

}  // namespace
