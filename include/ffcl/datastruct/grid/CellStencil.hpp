#pragma once

// The cell offsets a radius can reach.
//
// A grid cell is identified by its key, its position in the padded grid laid out row-major. Two cells
// are neighbours when their squared gap, measured in cell widths and counted only over the cells
// strictly between them, stays below the squared radius. The stencil holds those offsets once, sorted
// closest first, so a phase that walks a neighbourhood visits the nearby cells before the far ones and
// can stop early.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace ffcl::datastruct::grid {

class CellStencil {
  public:
    struct Options {
        Options& dim(std::size_t dim) {
            dim_ = dim;
            return *this;
        }

        Options& reach(std::size_t reach) {
            reach_ = reach;
            return *this;
        }

        Options& gap_limit(double gap_limit) {
            gap_limit_ = gap_limit;
            return *this;
        }

        Options& strides(const std::vector<std::size_t>& strides) {
            stride_ = strides;
            return *this;
        }

        Options& row_strides(const std::vector<std::size_t>& row_strides) {
            row_stride_ = row_strides;
            return *this;
        }

        std::size_t              dim_       = 0;
        std::size_t              reach_     = 0;
        double                   gap_limit_ = 0.0;
        std::vector<std::size_t> stride_;
        std::vector<std::size_t> row_stride_;
    };

    CellStencil() = default;

    explicit CellStencil(const Options& options);

    // key delta of every neighbouring cell, closest first, without the cell itself
    auto offset_keys() const -> const std::vector<std::ptrdiff_t>&;

    // the same for the rows of the grid, i.e. the offsets of the first dim - 1 axes
    auto row_offset_keys() const -> const std::vector<std::ptrdiff_t>&;

    auto row_offset_gaps() const -> const std::vector<int>&;

    auto reach() const -> std::size_t;

    auto reachable(int gap) const -> bool;

  private:
    // Fill `offsets` with every combination of [-reach, reach] on `n_axes` axes, as (gap, key delta),
    // dropping the ones the radius cannot reach. `keep_self` keeps the all-zero offset, which the cell
    // stencil leaves out because every phase handles the cell itself, but a row stencil needs: there it
    // means "this row against itself".
    static void enumerate(std::size_t                                  n_axes,
                          std::size_t                                  reach,
                          double                                       gap_limit,
                          const std::vector<std::size_t>&              axis_stride,
                          bool                                         keep_self,
                          std::vector<std::pair<int, std::ptrdiff_t>>& offsets);

    void build_offsets(std::size_t dim, std::size_t reach, const std::vector<std::size_t>& stride);

    void build_row_offsets(std::size_t dim, std::size_t reach, const std::vector<std::size_t>& row_stride);

    std::size_t                 reach_     = 0;
    double                      gap_limit_ = 0.0;
    std::vector<std::ptrdiff_t> offset_key_;
    std::vector<std::ptrdiff_t> row_offset_key_;
    std::vector<int>            row_offset_gap_;
};

inline CellStencil::CellStencil(const Options& options)
  : reach_{options.reach_}
  , gap_limit_{options.gap_limit_} {
    build_offsets(options.dim_, options.reach_, options.stride_);
    build_row_offsets(options.dim_, options.reach_, options.row_stride_);
}

inline auto CellStencil::offset_keys() const -> const std::vector<std::ptrdiff_t>& {
    return offset_key_;
}

inline auto CellStencil::row_offset_keys() const -> const std::vector<std::ptrdiff_t>& {
    return row_offset_key_;
}

inline auto CellStencil::row_offset_gaps() const -> const std::vector<int>& {
    return row_offset_gap_;
}

inline auto CellStencil::reach() const -> std::size_t {
    return reach_;
}

inline auto CellStencil::reachable(const int gap) const -> bool {
    return static_cast<double>(gap) < gap_limit_;
}

inline void CellStencil::enumerate(const std::size_t                            n_axes,
                                   const std::size_t                            reach,
                                   const double                                 gap_limit,
                                   const std::vector<std::size_t>&              axis_stride,
                                   const bool                                   keep_self,
                                   std::vector<std::pair<int, std::ptrdiff_t>>& offsets) {
    const auto span = 2 * reach + 1;

    std::size_t combinations = 1;
    for (std::size_t axis = 0; axis < n_axes; ++axis) {
        combinations *= span;
    }
    offsets.reserve(combinations);

    for (std::size_t combination = 0; combination < combinations; ++combination) {
        auto           remainder = combination;
        std::ptrdiff_t key_delta = 0;
        int            gap       = 0;
        bool           is_zero   = true;

        for (std::size_t axis = 0; axis < n_axes; ++axis) {
            const auto digit = static_cast<int>(remainder % span);
            remainder /= span;
            const auto value = digit - static_cast<int>(reach);
            if (value != 0) {
                is_zero = false;
            }
            key_delta += static_cast<std::ptrdiff_t>(value) * static_cast<std::ptrdiff_t>(axis_stride[axis]);
            const auto outside = value > 1 ? value - 1 : (value < -1 ? -value - 1 : 0);
            gap += outside * outside;
        }
        if ((is_zero && !keep_self) || static_cast<double>(gap) >= gap_limit) {
            continue;
        }
        offsets.emplace_back(gap, key_delta);
    }
    std::stable_sort(offsets.begin(), offsets.end(), [](const auto& left, const auto& right) {
        return left.first < right.first;
    });
}

inline void CellStencil::build_offsets(const std::size_t               dim,
                                       const std::size_t               reach,
                                       const std::vector<std::size_t>& stride) {
    auto offsets = std::vector<std::pair<int, std::ptrdiff_t>>{};
    enumerate(dim, reach, gap_limit_, stride, /*keep_self=*/false, offsets);

    offset_key_.reserve(offsets.size());
    for (const auto& offset : offsets) {
        offset_key_.push_back(offset.second);
    }
}

inline void CellStencil::build_row_offsets(const std::size_t               dim,
                                           const std::size_t               reach,
                                           const std::vector<std::size_t>& row_stride) {
    // A row is the cells that differ only in their last coordinate, so its offsets are the ones of
    // the first dim - 1 axes. A one-dimensional grid has a single row, whose only offset is itself.
    auto offsets = std::vector<std::pair<int, std::ptrdiff_t>>{};
    if (dim == 1) {
        // a grid of one row, whose only row offset is the row itself
        offsets.emplace_back(0, 0);
    } else {
        enumerate(dim - 1, reach, gap_limit_, row_stride, /*keep_self=*/true, offsets);
    }

    row_offset_key_.reserve(offsets.size());
    row_offset_gap_.reserve(offsets.size());
    for (const auto& offset : offsets) {
        row_offset_gap_.push_back(offset.first);
        row_offset_key_.push_back(offset.second);
    }
}

}  // namespace ffcl::datastruct::grid
