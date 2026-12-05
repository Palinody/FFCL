#pragma once

// What a range-image algorithm needs from the geometry of a sensor, checked at compile time.
//
// A geometry describes the pixel grid of a range image: its size, the unit ray of every pixel, whether the
// columns wrap around (a full-turn sensor), and what a pixel's value measures. Two geometries satisfy it:
//
//  - `SensorGeometry` (SensorGeometry.hpp): a spherical grid, one elevation per row and one azimuth step per
//    column, the layout of a spinning laser scanner. Its values are ranges along the rays.
//  - `PinholeGeometry` (PinholeGeometry.hpp): a rectified camera with intrinsics fx, fy, cx, cy, the layout
//    of a stereo or time-of-flight depth image. Its values are usually the depth along the optical axis.
//
// `kColumnInvariant` states whether the angle between the rays of two pixels depends only on their rows and
// on their column offset, as on a spherical grid, and not on the column itself, as on a pinhole camera. An
// algorithm can then keep one table entry per row instead of one per pixel.
//
// `radial_factor(row, column)` turns a pixel's value into its range along the ray: it is 1 for a geometry
// whose values already are ranges, and `measures_axial_depth()` is false then.

#include <array>
#include <concepts>
#include <cstddef>

namespace ffcl::datastruct {

template <typename Geometry>
concept range_geometry = requires(const Geometry& geometry, std::ptrdiff_t row, std::ptrdiff_t column) {
    {Geometry::kColumnInvariant}->std::convertible_to<bool>;
    {geometry.n_rows()}->std::same_as<std::size_t>;
    {geometry.n_columns()}->std::same_as<std::size_t>;
    {geometry.n_pixels()}->std::same_as<std::size_t>;
    {geometry.wraps_columns()}->std::same_as<bool>;
    // in double precision: neighbouring rays are a fraction of a milliradian apart, and float would lose their
    // angle
    {geometry.ray(row, column)}->std::same_as<std::array<double, 3>>;
    {geometry.measures_axial_depth()}->std::same_as<bool>;
    {geometry.radial_factor(row, column)}->std::same_as<double>;
};

}  // namespace ffcl::datastruct
