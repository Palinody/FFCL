#include <gtest/gtest.h>

#include "ffcl/datastruct/range_image/SensorGeometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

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

// A VLP-16-like set of elevations, sorted from top to bottom with uneven gaps.
auto uneven_elevations() -> std::vector<double> {
    return {15.0 * kDegree,
            13.0 * kDegree,
            10.0 * kDegree,
            7.0 * kDegree,
            4.0 * kDegree,
            1.0 * kDegree,
            -2.0 * kDegree,
            -5.0 * kDegree,
            -8.0 * kDegree,
            -11.0 * kDegree,
            -13.0 * kDegree,
            -15.0 * kDegree,
            -17.0 * kDegree,
            -19.0 * kDegree,
            -21.0 * kDegree,
            -23.0 * kDegree};
}

TEST(SensorGeometryTest, TheUniformConstructorBuildsTheTable) {
    const auto geometry = SensorGeometry{20.0 * kDegree, 90.0 * kDegree, 1.0 * kDegree};

    ASSERT_EQ(geometry.elevations().size(), geometry.n_rows());
    EXPECT_DOUBLE_EQ(geometry.elevations().front(), 10.0 * kDegree);
    EXPECT_DOUBLE_EQ(geometry.elevations().back(), -10.0 * kDegree);
}

TEST(SensorGeometryTest, RingTableIsKeptInRowOrder) {
    const auto elevations = uneven_elevations();
    const auto geometry   = SensorGeometry{elevations, 360.0 * kDegree, 2.0 * kDegree};

    ASSERT_EQ(geometry.n_rows(), 16u);
    EXPECT_EQ(geometry.n_columns(), 180u);
    EXPECT_TRUE(geometry.wraps_columns());

    // both ends of the table
    EXPECT_DOUBLE_EQ(geometry.elevation_of(0), 15.0 * kDegree);
    EXPECT_DOUBLE_EQ(geometry.elevation_of(15), -23.0 * kDegree);

    // the span and the mean step follow from the table
    EXPECT_DOUBLE_EQ(geometry.elevation_top(), 15.0 * kDegree);
    EXPECT_DOUBLE_EQ(geometry.elevation_bottom(), -23.0 * kDegree);
    EXPECT_NEAR(geometry.vertical_fov(), 38.0 * kDegree, 1e-12);
    EXPECT_NEAR(geometry.row_step(), 38.0 * kDegree / 15.0, 1e-12);

    // the ray of a row uses that row's elevation
    EXPECT_NEAR(geometry.ray(0, 0)[2], std::sin(15.0 * kDegree), 1e-12);
    EXPECT_NEAR(geometry.ray(15, 0)[2], std::sin(-23.0 * kDegree), 1e-12);

    // a row outside the table has no elevation
    EXPECT_THROW(geometry.elevation_of(16), std::out_of_range);
    EXPECT_THROW(geometry.elevation_of(-1), std::out_of_range);
}

TEST(SensorGeometryTest, AnAscendingRingTableIsAccepted) {
    const auto elevations =
        std::vector<double>{-15.0 * kDegree, -5.0 * kDegree, 0.0 * kDegree, 5.0 * kDegree, 15.0 * kDegree};
    const auto geometry = SensorGeometry{elevations, 90.0 * kDegree, 1.0 * kDegree};

    EXPECT_EQ(geometry.n_rows(), 5u);
    EXPECT_DOUBLE_EQ(geometry.elevation_of(0), -15.0 * kDegree);
    EXPECT_DOUBLE_EQ(geometry.elevation_of(4), 15.0 * kDegree);
    EXPECT_DOUBLE_EQ(geometry.elevation_top(), 15.0 * kDegree);
    EXPECT_DOUBLE_EQ(geometry.elevation_bottom(), -15.0 * kDegree);
}

TEST(SensorGeometryTest, RingTableFullTurnWraps) {
    const auto geometry = SensorGeometry::full_turn(uneven_elevations(), 2.0 * kDegree);

    EXPECT_EQ(geometry.n_rows(), 16u);
    EXPECT_EQ(geometry.n_columns(), 180u);
    EXPECT_TRUE(geometry.wraps_columns());
    // the seam step is the same as any other column step at that row
    EXPECT_NEAR(angle_between(geometry.ray(5, 179), geometry.ray(5, 0)),
                angle_between(geometry.ray(5, 0), geometry.ray(5, 1)),
                1e-12);
}

TEST(SensorGeometryTest, RejectsAnUnsortedRingTable) {
    // a reversal
    EXPECT_THROW((SensorGeometry{std::vector<double>{0.0, 5.0 * kDegree, 2.0 * kDegree}, kPi, 1.0 * kDegree}),
                 std::invalid_argument);
    // a duplicate
    EXPECT_THROW((SensorGeometry{std::vector<double>{0.0, 0.0, 5.0 * kDegree}, kPi, 1.0 * kDegree}),
                 std::invalid_argument);
}

TEST(SensorGeometryTest, RejectsARingTableOutOfRange) {
    EXPECT_THROW((SensorGeometry{std::vector<double>{0.0, 100.0 * kDegree}, kPi, 1.0 * kDegree}),
                 std::invalid_argument);
    EXPECT_THROW((SensorGeometry{std::vector<double>{-100.0 * kDegree, 0.0}, kPi, 1.0 * kDegree}),
                 std::invalid_argument);
}

TEST(SensorGeometryTest, RejectsATooShortRingTable) {
    EXPECT_THROW((SensorGeometry{std::vector<double>{0.0}, kPi, 1.0 * kDegree}), std::invalid_argument);
    EXPECT_THROW((SensorGeometry{std::vector<double>{}, kPi, 1.0 * kDegree}), std::invalid_argument);
}

TEST(SensorGeometryTest, RejectsARowCountThatDiffersFromTheTable) {
    const auto elevations = std::vector<double>{0.0, 5.0 * kDegree, 10.0 * kDegree};

    EXPECT_NO_THROW((SensorGeometry{elevations, std::size_t{3}, kPi, 1.0 * kDegree}));
    EXPECT_THROW((SensorGeometry{elevations, std::size_t{4}, kPi, 1.0 * kDegree}), std::invalid_argument);
    EXPECT_THROW((SensorGeometry{elevations, std::size_t{2}, kPi, 1.0 * kDegree}), std::invalid_argument);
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

// A resolution so fine that the column or row count does not fit a std::size_t, or is not exact in double
// precision, is rejected as an argument; so is a grid whose pixel count does not fit a std::size_t.
TEST(SensorGeometryTest, RejectsAGridTooLargeToCount) {
    const auto four_rings = std::vector<double>{0.0, -1.0 * kDegree, -2.0 * kDegree, -3.0 * kDegree};
    EXPECT_THROW((SensorGeometry{four_rings, 2.0 * kPi, 1e-300}), std::invalid_argument);
    EXPECT_THROW(SensorGeometry::full_turn(0.5, 1e-300), std::invalid_argument);
    EXPECT_THROW((SensorGeometry{20.0 * kDegree, kPi, 1e-300}), std::invalid_argument);

    // 2^52 columns are exact, but 4096 rings of them hold 2^64 pixels
    auto rings = std::vector<double>(4096);
    for (std::size_t ring = 0; ring < rings.size(); ++ring) {
        rings[ring] = -0.25 * kPi + 0.5 * kPi * static_cast<double>(ring) / static_cast<double>(rings.size());
    }
    EXPECT_THROW((SensorGeometry{rings, 2.0 * kPi, 2.0 * kPi / 4503599627370496.0}), std::invalid_argument);
    EXPECT_NO_THROW((SensorGeometry{four_rings, 2.0 * kPi, 2.0 * kPi / 4503599627370496.0}));
}

TEST(SensorGeometryTest, RejectsRowsOutsideTheSphere) {
    EXPECT_THROW((SensorGeometry{20.0 * kDegree, kPi, 1.0 * kDegree, 100.0 * kDegree}), std::invalid_argument);
    EXPECT_THROW((SensorGeometry{20.0 * kDegree, kPi, 1.0 * kDegree, -85.0 * kDegree}), std::invalid_argument);
}

}  // namespace
