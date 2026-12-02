#pragma once

// The sensor geometry a range image is laid out on: a vertical and a horizontal field of view, and one
// angular resolution for both axes.
//
// Row `r` looks at the elevation `elevation_top - r * row_step` (positive up) and column `c` at the azimuth
// `azimuth_start + c * column_step`. The rows span the vertical field of view from `elevation_top` down to
// `elevation_top - vertical_fov`, both edges included, so there is one row more than the number of steps.
// The columns span the horizontal field of view without repeating the first one; a full turn wraps, so the
// last column neighbours the first and an object across the seam stays in one piece. The steps are the
// requested resolution, adjusted so the edges are exact when it does not divide the field of view.
//
// The rays are computed in double precision. Neighbouring rays of a high-resolution sensor are a fraction
// of a milliradian apart, and single precision would lose their angle.

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace ffcl::datastruct {

inline constexpr double kPi = 3.14159265358979323846;

class SensorGeometry {
  public:
    // `angular_resolution` is the angle between two neighbouring rows and between two neighbouring
    // columns, in radians. The grid is centred on the horizon.
    SensorGeometry(double vertical_fov, double horizontal_fov, double angular_resolution)
      : SensorGeometry{vertical_fov, horizontal_fov, angular_resolution, 0.5 * vertical_fov} {}

    // The same, with the first row at `elevation_top` instead of half the vertical field of view.
    SensorGeometry(double vertical_fov, double horizontal_fov, double angular_resolution, double elevation_top);

    // A full turn around the sensor, the usual layout of a spinning laser scanner.
    static auto full_turn(double vertical_fov, double angular_resolution) -> SensorGeometry;

    auto vertical_fov() const -> double {
        return vertical_fov_;
    }

    auto horizontal_fov() const -> double {
        return horizontal_fov_;
    }

    auto angular_resolution() const -> double {
        return angular_resolution_;
    }

    // The steps actually used: the fields of view spread evenly over the rows and columns, so the last
    // row and column sit exactly on the edges even when the requested resolution does not divide them.
    auto row_step() const -> double {
        return row_step_;
    }

    auto column_step() const -> double {
        return column_step_;
    }

    auto elevation_top() const -> double {
        return elevation_top_;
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

    // Whether the last column neighbours the first one.
    auto wraps_columns() const -> bool {
        return wraps_columns_;
    }

    auto elevation_of(std::ptrdiff_t row) const -> double {
        return elevation_top_ - static_cast<double>(row) * row_step_;
    }

    auto azimuth_of(std::ptrdiff_t column) const -> double {
        return azimuth_start_ + static_cast<double>(column) * column_step_;
    }

    // The unit ray of a pixel. The arguments are signed so a caller can ask for the ray of an offset
    // outside the grid, which is how the link table is built.
    auto ray(std::ptrdiff_t row, std::ptrdiff_t column) const -> std::array<double, 3>;

  private:
    double      vertical_fov_;
    double      horizontal_fov_;
    double      angular_resolution_;
    double      elevation_top_;
    double      azimuth_start_;
    double      row_step_;
    double      column_step_;
    std::size_t n_rows_;
    std::size_t n_columns_;
    bool        wraps_columns_;
};

inline SensorGeometry::SensorGeometry(double vertical_fov,
                                      double horizontal_fov,
                                      double angular_resolution,
                                      double elevation_top)
  : vertical_fov_{vertical_fov}
  , horizontal_fov_{horizontal_fov}
  , angular_resolution_{angular_resolution}
  , elevation_top_{elevation_top}
  , azimuth_start_{0.0} {
    if (!(angular_resolution_ > 0.0) || !(vertical_fov_ > 0.0) || !(horizontal_fov_ > 0.0)) {
        throw std::invalid_argument("SensorGeometry: the fields of view and the resolution must be positive.");
    }
    if (vertical_fov_ > kPi || horizontal_fov_ > 2.0 * kPi + 1e-9) {
        throw std::invalid_argument(
            "SensorGeometry: the vertical field of view is at most pi and the horizontal one at most two pi.");
    }
    if (elevation_top_ > 0.5 * kPi + 1e-12 || elevation_top_ - vertical_fov_ < -0.5 * kPi - 1e-12) {
        throw std::invalid_argument("SensorGeometry: the rows must stay between -pi / 2 and pi / 2.");
    }

    // one row more than the number of steps, so both edges of the vertical field of view have a row
    n_rows_    = static_cast<std::size_t>(std::llround(vertical_fov_ / angular_resolution_)) + 1;
    n_columns_ = static_cast<std::size_t>(std::llround(horizontal_fov_ / angular_resolution_));
    if (n_columns_ == 0) {
        throw std::invalid_argument("SensorGeometry: the horizontal field of view is narrower than one column.");
    }
    row_step_      = n_rows_ > 1 ? vertical_fov_ / static_cast<double>(n_rows_ - 1) : 0.0;
    column_step_   = horizontal_fov_ / static_cast<double>(n_columns_);
    wraps_columns_ = std::abs(horizontal_fov_ - 2.0 * kPi) < 1e-9;
}

inline auto SensorGeometry::full_turn(double vertical_fov, double angular_resolution) -> SensorGeometry {
    return SensorGeometry{vertical_fov, 2.0 * kPi, angular_resolution};
}

inline auto SensorGeometry::ray(std::ptrdiff_t row, std::ptrdiff_t column) const -> std::array<double, 3> {
    const double elevation  = elevation_of(row);
    const double azimuth    = azimuth_of(column);
    const double horizontal = std::cos(elevation);
    return {horizontal * std::cos(azimuth), horizontal * std::sin(azimuth), std::sin(elevation)};
}

}  // namespace ffcl::datastruct
