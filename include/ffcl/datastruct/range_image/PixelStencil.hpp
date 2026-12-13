#pragma once

// The pixels a range-image algorithm compares a pixel with.
//
// A stencil is 4-connected (right and down) or 8-connected (plus the two down diagonals), with a `reach`:
// every pixel at a distance of 1 to `reach` in those directions is a neighbour. A reach above 1 adds pairs
// of rays further apart. The angle between them grows with the distance while the depth noise does not, so
// an angle-based test on a high-resolution image gets links that noise alone does not break. The
// distance-1 pairs are always part of the stencil: a stencil of distance-`s` pairs only would split the
// image into s * s interleaved sub-grids that never connect.
//
// The stencil is symmetric by construction and is stored as its forward half: the offsets that follow a
// pixel in row-major order. Every neighbouring pair is then exactly one (pixel, forward offset) pair, which
// is how per-pair tables are indexed. The backward neighbours of a pixel are the pixels whose forward offset
// reaches it.

#include <array>
#include <cstddef>
#include <stdexcept>

namespace ffcl::datastruct {

struct PixelOffset {
    std::ptrdiff_t row;
    std::ptrdiff_t column;

    auto operator-() const -> PixelOffset {
        return {-row, -column};
    }
};

class PixelStencil {
  public:
    static constexpr std::size_t kMaxReach          = 8;
    static constexpr std::size_t kMaxForwardOffsets = 4 * kMaxReach;

    static auto four_connected(std::size_t reach = 1) -> PixelStencil {
        return PixelStencil{false, reach};
    }

    static auto eight_connected(std::size_t reach = 1) -> PixelStencil {
        return PixelStencil{true, reach};
    }

    auto n_directions() const -> std::size_t {
        return diagonals_ ? 4 : 2;
    }

    auto n_forward_offsets() const -> std::size_t {
        return n_directions() * reach_;
    }

    // Forward offsets by increasing distance: right and down (then down-right and down-left with the
    // diagonals) at distance 1, the same at distance 2, and so on.
    auto forward_offset(std::size_t index) const -> PixelOffset {
        constexpr std::array<std::array<std::ptrdiff_t, 2>, 4> kUnit = {{{0, 1}, {1, 0}, {1, 1}, {1, -1}}};

        const auto direction = index % n_directions();
        const auto distance  = static_cast<std::ptrdiff_t>(index / n_directions() + 1);
        return {kUnit[direction][0] * distance, kUnit[direction][1] * distance};
    }

    // The offset that reaches `pixel` from its backward neighbour.
    auto backward_offset(std::size_t index) const -> PixelOffset {
        return -forward_offset(index);
    }

    auto reach() const -> std::size_t {
        return reach_;
    }

    auto has_diagonals() const -> bool {
        return diagonals_;
    }

  private:
    PixelStencil(bool diagonals, std::size_t reach)
      : diagonals_{diagonals}
      , reach_{reach} {
        if (reach == 0 || reach > kMaxReach) {
            throw std::invalid_argument("PixelStencil: the reach must be between 1 and kMaxReach.");
        }
    }

    bool        diagonals_;
    std::size_t reach_;
};

}  // namespace ffcl::datastruct
