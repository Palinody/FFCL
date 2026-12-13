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
//
// C++23 states this as a concept. C++17 has none, so it is a `void_t` detection trait plus a `_v` variable
// template, and the class that needs a geometry `static_assert`s it. The detected expressions and their exact
// types are the ones the concept requires.

#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace ffcl::datastruct {

template <typename Geometry, typename = void>
struct is_range_geometry : std::false_type {};

template <typename Geometry>
struct is_range_geometry<
    Geometry,
    std::void_t<decltype(Geometry::kColumnInvariant),
                decltype(std::declval<const Geometry&>().n_rows()),
                decltype(std::declval<const Geometry&>().n_columns()),
                decltype(std::declval<const Geometry&>().n_pixels()),
                decltype(std::declval<const Geometry&>().wraps_columns()),
                decltype(std::declval<const Geometry&>().ray(std::declval<std::ptrdiff_t>(),
                                                             std::declval<std::ptrdiff_t>())),
                decltype(std::declval<const Geometry&>().measures_axial_depth()),
                decltype(std::declval<const Geometry&>().radial_factor(std::declval<std::ptrdiff_t>(),
                                                                       std::declval<std::ptrdiff_t>()))>>
  : std::integral_constant<
        bool,
        std::is_convertible_v<decltype(Geometry::kColumnInvariant), bool> &&
            std::is_same_v<decltype(std::declval<const Geometry&>().n_rows()), std::size_t> &&
            std::is_same_v<decltype(std::declval<const Geometry&>().n_columns()), std::size_t> &&
            std::is_same_v<decltype(std::declval<const Geometry&>().n_pixels()), std::size_t> &&
            std::is_same_v<decltype(std::declval<const Geometry&>().wraps_columns()), bool> &&
            // in double precision: neighbouring rays are a fraction of a milliradian apart, and float would lose
            // their angle
            std::is_same_v<decltype(std::declval<const Geometry&>().ray(std::declval<std::ptrdiff_t>(),
                                                                        std::declval<std::ptrdiff_t>())),
                           std::array<double, 3>> &&
            std::is_same_v<decltype(std::declval<const Geometry&>().measures_axial_depth()), bool> &&
            std::is_same_v<decltype(std::declval<const Geometry&>().radial_factor(std::declval<std::ptrdiff_t>(),
                                                                                  std::declval<std::ptrdiff_t>())),
                           double>> {};

template <typename Geometry>
inline constexpr bool is_range_geometry_v = is_range_geometry<Geometry>::value;

}  // namespace ffcl::datastruct
