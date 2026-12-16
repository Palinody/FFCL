#pragma once

// The geometry of a rectified pinhole camera: the pixel at row v and column u looks along the ray
// ((u - cx) / fx, (v - cy) / fy, 1), normalised, with the optical axis as z.
//
// Depth images from stereo and time-of-flight cameras usually store the depth along the optical axis (z), not
// the distance along the pixel's ray. The two differ by the factor sqrt(x^2 + y^2 + 1) of each pixel, which
// `radial_factor` returns; a camera that already reports ranges along the rays is built with
// `Measure::range`, and its factor is 1.
//
// Unlike a spherical grid, the angle between two neighbouring rays changes from pixel to pixel (it shrinks
// away from the principal point), so `kColumnInvariant` is false. The columns never wrap.
//
// The intrinsics are checked on their bits (`is_finite_number`): under -ffast-math (which -Ofast implies) a
// comparison alone lets a NaN focal length through.

#include "ffcl/datastruct/range_image/RangeImage.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace ffcl::datastruct {

class PinholeGeometry {
  public:
    static constexpr bool kColumnInvariant = false;

    // In pixels. The principal point may lie anywhere, inside the image or not.
    struct Intrinsics {
        double fx;
        double fy;
        double cx;
        double cy;
    };

    // What the value of a pixel measures.
    enum class Measure {
        axial_depth,  // the depth along the optical axis (z), as most depth cameras report it
        range         // the distance along the pixel's ray
    };

    PinholeGeometry(const Intrinsics& intrinsics,
                    std::size_t       n_rows,
                    std::size_t       n_columns,
                    Measure           measure = Measure::axial_depth)
      : intrinsics_{intrinsics}
      , n_rows_{n_rows}
      , n_columns_{n_columns}
      , measure_{measure} {
        if (n_rows_ == 0 || n_columns_ == 0) {
            throw std::invalid_argument("PinholeGeometry: the image must have at least one row and one column.");
        }
        // `n_pixels()` is the product
        if (n_rows_ > std::numeric_limits<std::size_t>::max() / n_columns_) {
            throw std::invalid_argument("PinholeGeometry: the pixel count does not fit std::size_t.");
        }
        if (!is_finite_number(intrinsics_.fx) || !is_finite_number(intrinsics_.fy) || !(intrinsics_.fx > 0.0) ||
            !(intrinsics_.fy > 0.0)) {
            throw std::invalid_argument("PinholeGeometry: the focal lengths must be finite and positive.");
        }
        if (!is_finite_number(intrinsics_.cx) || !is_finite_number(intrinsics_.cy)) {
            throw std::invalid_argument("PinholeGeometry: the principal point must be finite.");
        }
    }

    auto intrinsics() const -> const Intrinsics& {
        return intrinsics_;
    }

    auto measure() const -> Measure {
        return measure_;
    }

    auto n_rows() const -> std::size_t {
        return n_rows_;
    }

    auto n_columns() const -> std::size_t {
        return n_columns_;
    }

    auto n_pixels() const -> std::size_t {
        return n_rows_ * n_columns_;
    }

    auto wraps_columns() const -> bool {
        return false;
    }

    auto measures_axial_depth() const -> bool {
        return measure_ == Measure::axial_depth;
    }

    // The unit ray of a pixel. The arguments are signed, like `SensorGeometry::ray`; a pixel outside the
    // image has a ray too, on the same image plane.
    auto ray(std::ptrdiff_t row, std::ptrdiff_t column) const -> std::array<double, 3> {
        const double x    = image_plane_x(column);
        const double y    = image_plane_y(row);
        const double norm = std::sqrt(x * x + y * y + 1.0);
        return {x / norm, y / norm, 1.0 / norm};
    }

    // range along the ray = value * radial_factor: sqrt(x^2 + y^2 + 1) for axial depth, 1 for ranges
    auto radial_factor(std::ptrdiff_t row, std::ptrdiff_t column) const -> double {
        if (measure_ == Measure::range) {
            return 1.0;
        }
        const double x = image_plane_x(column);
        const double y = image_plane_y(row);
        return std::sqrt(x * x + y * y + 1.0);
    }

  private:
    auto image_plane_x(std::ptrdiff_t column) const -> double {
        return (static_cast<double>(column) - intrinsics_.cx) / intrinsics_.fx;
    }

    auto image_plane_y(std::ptrdiff_t row) const -> double {
        return (static_cast<double>(row) - intrinsics_.cy) / intrinsics_.fy;
    }

    Intrinsics  intrinsics_;
    std::size_t n_rows_;
    std::size_t n_columns_;
    Measure     measure_;
};

}  // namespace ffcl::datastruct
