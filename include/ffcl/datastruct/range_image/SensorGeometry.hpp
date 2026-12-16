#pragma once

// The sensor geometry a range image is laid out on: one elevation per row and one angular resolution for the
// columns.
//
// Row `r` looks at `elevations()[r]` (positive up) and column `c` at the azimuth `azimuth_start + c *
// column_step`. The rows are given in row order and must be monotonic, either from top to bottom or from
// bottom to top; a full-turn sensor wraps its columns, so the last column neighbours the first and an object
// across the seam stays in one piece. A spinning laser scanner spaces its rings unevenly, so the elevations
// are a table rather than a single step. The uniform constructor builds that table from a vertical field of
// view and an angular resolution.
//
// The horizontal steps are the requested resolution, adjusted so the last column sits exactly on the edge
// when the resolution does not divide the field of view. The vertical step is the mean of the table's steps;
// `elevation_of(row)` is the exact elevation of a row.
//
// The rays are computed in double precision. Neighbouring rays of a high-resolution sensor are a fraction
// of a milliradian apart, and single precision would lose their angle.
//
// The angles are checked on their bits (`is_finite_number`): under -ffast-math (which -Ofast implies) a
// comparison alone lets a NaN field of view, resolution or elevation through. A resolution so fine that the
// row or column count cannot be represented, or the pixel count overflows `std::size_t`, is rejected too.

#include "ffcl/datastruct/range_image/RangeImage.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ffcl::datastruct {

inline constexpr double kPi = 3.14159265358979323846;

class SensorGeometry {
  public:
    // The angle between two rays depends on their rows and their column offset only: the azimuth step is
    // the same everywhere (see `range_geometry` in RangeGeometry.hpp).
    static constexpr bool kColumnInvariant = true;

    // A uniform grid centred on the horizon: `angular_resolution` between two neighbouring rows and between
    // two neighbouring columns, and one row more than the number of vertical steps so both edges have a row.
    SensorGeometry(double vertical_fov, double horizontal_fov, double angular_resolution)
      : SensorGeometry{vertical_fov, horizontal_fov, angular_resolution, 0.5 * vertical_fov} {}

    // The same, with the first row at `elevation_top` instead of half the vertical field of view.
    SensorGeometry(double vertical_fov, double horizontal_fov, double angular_resolution, double elevation_top);

    // A ring table in row order: one elevation per row, either increasing or decreasing. `angular_resolution`
    // is the horizontal step only; the vertical steps are the table's.
    SensorGeometry(std::vector<double> elevations, double horizontal_fov, double angular_resolution);

    // The same, with the row count stated separately. It must agree with the table.
    SensorGeometry(std::vector<double> elevations,
                   std::size_t         n_rows,
                   double              horizontal_fov,
                   double              angular_resolution);

    // A full turn around the sensor, the usual layout of a spinning laser scanner.
    static auto full_turn(double vertical_fov, double angular_resolution) -> SensorGeometry;
    static auto full_turn(std::vector<double> elevations, double angular_resolution) -> SensorGeometry;

    // The elevations in row order.
    auto elevations() const -> const std::vector<double>& {
        return elevations_;
    }

    // The horizontal angular resolution. The vertical steps are the table's; `row_step()` is their mean.
    auto angular_resolution() const -> double {
        return angular_resolution_;
    }

    auto horizontal_fov() const -> double {
        return horizontal_fov_;
    }

    // The span of the table, from its highest to its lowest elevation.
    auto vertical_fov() const -> double {
        return vertical_fov_;
    }

    // The mean vertical step.
    auto row_step() const -> double {
        return row_step_;
    }

    auto column_step() const -> double {
        return column_step_;
    }

    auto elevation_top() const -> double {
        return elevation_top_;
    }

    auto elevation_bottom() const -> double {
        return elevation_bottom_;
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

    // A laser scanner measures the range along each ray, never an axial depth.
    auto measures_axial_depth() const -> bool {
        return false;
    }

    auto radial_factor(std::ptrdiff_t, std::ptrdiff_t) const -> double {
        return 1.0;
    }

    auto elevation_of(std::ptrdiff_t row) const -> double;

    auto azimuth_of(std::ptrdiff_t column) const -> double {
        return azimuth_start_ + static_cast<double>(column) * column_step_;
    }

    // The unit ray of a pixel. The arguments are signed so a caller can ask for the ray of a column offset
    // outside the grid, which is how the link table is built.
    auto ray(std::ptrdiff_t row, std::ptrdiff_t column) const -> std::array<double, 3>;

  private:
    // `allow_single_row` lets the uniform constructor describe a one-ring (two-dimensional) scan; a table
    // supplied by the caller must have at least two rings.
    SensorGeometry(std::vector<double> elevations,
                   double              horizontal_fov,
                   double              angular_resolution,
                   bool                allow_single_row);

    static auto uniform_elevations(double vertical_fov, double angular_resolution, double elevation_top)
        -> std::vector<double>;

    // `span / step` rounded to the nearest count, for a finite positive span and step. A step tiny next to the
    // span gives a quotient that `std::llround` cannot represent, which is rejected with `message`.
    static auto step_count(double span, double step, const char* message) -> std::size_t;

    void initialize(bool allow_single_row);

    std::vector<double> elevations_;
    double              vertical_fov_;
    double              horizontal_fov_;
    double              angular_resolution_;
    double              elevation_top_;
    double              elevation_bottom_;
    double              azimuth_start_;
    double              row_step_;
    double              column_step_;
    std::size_t         n_rows_;
    std::size_t         n_columns_;
    bool                wraps_columns_;
};

inline SensorGeometry::SensorGeometry(double vertical_fov,
                                      double horizontal_fov,
                                      double angular_resolution,
                                      double elevation_top)
  : SensorGeometry{uniform_elevations(vertical_fov, angular_resolution, elevation_top),
                   horizontal_fov,
                   angular_resolution,
                   /*allow_single_row=*/true} {}

inline SensorGeometry::SensorGeometry(std::vector<double> elevations, double horizontal_fov, double angular_resolution)
  : SensorGeometry{std::move(elevations), horizontal_fov, angular_resolution, /*allow_single_row=*/false} {}

inline SensorGeometry::SensorGeometry(std::vector<double> elevations,
                                      std::size_t         n_rows,
                                      double              horizontal_fov,
                                      double              angular_resolution)
  : SensorGeometry{std::move(elevations), horizontal_fov, angular_resolution, /*allow_single_row=*/false} {
    if (n_rows_ != n_rows) {
        throw std::invalid_argument("SensorGeometry: the row count differs from the elevation table's size.");
    }
}

inline SensorGeometry::SensorGeometry(std::vector<double> elevations,
                                      double              horizontal_fov,
                                      double              angular_resolution,
                                      bool                allow_single_row)
  : elevations_{std::move(elevations)}
  , horizontal_fov_{horizontal_fov}
  , angular_resolution_{angular_resolution}
  , azimuth_start_{0.0} {
    initialize(allow_single_row);
}

inline auto SensorGeometry::full_turn(double vertical_fov, double angular_resolution) -> SensorGeometry {
    return SensorGeometry{vertical_fov, 2.0 * kPi, angular_resolution};
}

inline auto SensorGeometry::full_turn(std::vector<double> elevations, double angular_resolution) -> SensorGeometry {
    return SensorGeometry{std::move(elevations), 2.0 * kPi, angular_resolution};
}

inline auto SensorGeometry::uniform_elevations(double vertical_fov, double angular_resolution, double elevation_top)
    -> std::vector<double> {
    if (!is_finite_number(angular_resolution) || !is_finite_number(vertical_fov) || !(angular_resolution > 0.0) ||
        !(vertical_fov > 0.0)) {
        throw std::invalid_argument("SensorGeometry: the vertical field of view and the resolution must be positive.");
    }
    if (vertical_fov > kPi) {
        throw std::invalid_argument("SensorGeometry: the vertical field of view is at most pi.");
    }

    const auto n_rows = step_count(vertical_fov,
                                   angular_resolution,
                                   "SensorGeometry: the resolution is too fine for the vertical field of view.") +
                        1;
    const auto step   = n_rows > 1 ? vertical_fov / static_cast<double>(n_rows - 1) : 0.0;

    auto elevations = std::vector<double>(n_rows);
    for (std::size_t row = 0; row < n_rows; ++row) {
        elevations[row] = elevation_top - static_cast<double>(row) * step;
    }
    return elevations;
}

inline auto SensorGeometry::step_count(double span, double step, const char* message) -> std::size_t {
    // `std::llround` is defined below 2^63 only
    const double quotient = span / step;
    if (!is_finite_number(quotient) || !(quotient < 0x1p63)) {
        throw std::invalid_argument(message);
    }
    return static_cast<std::size_t>(std::llround(quotient));
}

inline void SensorGeometry::initialize(bool allow_single_row) {
    if (elevations_.empty()) {
        throw std::invalid_argument("SensorGeometry: the elevation table must not be empty.");
    }
    if (!allow_single_row && elevations_.size() < 2) {
        throw std::invalid_argument("SensorGeometry: the elevation table must have at least two rows.");
    }
    if (!is_finite_number(angular_resolution_) || !is_finite_number(horizontal_fov_) || !(angular_resolution_ > 0.0) ||
        !(horizontal_fov_ > 0.0) || horizontal_fov_ > 2.0 * kPi + 1e-9) {
        throw std::invalid_argument(
            "SensorGeometry: the horizontal field of view and the resolution must be positive, and the field of "
            "view at most two pi.");
    }

    n_rows_    = elevations_.size();
    n_columns_ = step_count(horizontal_fov_,
                            angular_resolution_,
                            "SensorGeometry: the resolution is too fine for the horizontal field of view.");
    if (n_columns_ == 0) {
        throw std::invalid_argument("SensorGeometry: the horizontal field of view is narrower than one column.");
    }
    // `n_pixels()` is the product
    if (n_columns_ > std::numeric_limits<std::size_t>::max() / n_rows_) {
        throw std::invalid_argument("SensorGeometry: the pixel count does not fit std::size_t.");
    }
    column_step_   = horizontal_fov_ / static_cast<double>(n_columns_);
    wraps_columns_ = std::abs(horizontal_fov_ - 2.0 * kPi) < 1e-9;

    // every elevation inside the sphere
    for (const auto elevation : elevations_) {
        if (!is_finite_number(elevation) || !(elevation >= -0.5 * kPi - 1e-12) || !(elevation <= 0.5 * kPi + 1e-12)) {
            throw std::invalid_argument("SensorGeometry: every elevation must be between -pi / 2 and pi / 2.");
        }
    }

    // monotonic, without duplicates: the table is in row order, so a reversal would make the row order
    // meaningless
    if (n_rows_ > 1) {
        const bool ascending = elevations_[1] > elevations_[0];
        if (!ascending && !(elevations_[1] < elevations_[0])) {
            throw std::invalid_argument("SensorGeometry: the elevation table must be strictly monotonic.");
        }
        for (std::size_t row = 1; row < n_rows_; ++row) {
            const bool ordered =
                ascending ? elevations_[row] > elevations_[row - 1] : elevations_[row] < elevations_[row - 1];
            if (!ordered) {
                throw std::invalid_argument("SensorGeometry: the elevation table must be strictly monotonic.");
            }
        }
    }

    elevation_top_    = *std::max_element(elevations_.begin(), elevations_.end());
    elevation_bottom_ = *std::min_element(elevations_.begin(), elevations_.end());
    vertical_fov_     = elevation_top_ - elevation_bottom_;
    row_step_         = n_rows_ > 1 ? vertical_fov_ / static_cast<double>(n_rows_ - 1) : 0.0;
}

inline auto SensorGeometry::elevation_of(std::ptrdiff_t row) const -> double {
    if (row < 0 || row >= static_cast<std::ptrdiff_t>(n_rows_)) {
        throw std::out_of_range("SensorGeometry: the row is outside the table.");
    }
    return elevations_[static_cast<std::size_t>(row)];
}

inline auto SensorGeometry::ray(std::ptrdiff_t row, std::ptrdiff_t column) const -> std::array<double, 3> {
    const double elevation  = elevation_of(row);
    const double azimuth    = azimuth_of(column);
    const double horizontal = std::cos(elevation);
    return {horizontal * std::cos(azimuth), horizontal * std::sin(azimuth), std::sin(elevation)};
}

}  // namespace ffcl::datastruct
