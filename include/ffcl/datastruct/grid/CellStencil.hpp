#pragma once

// The cell offsets a radius can reach.
//
// A grid cell is identified by its key, its position in the padded grid laid out row-major. Two cells are
// neighbours when their squared gap, measured in cell widths and counted only over the cells strictly between
// them, stays below the squared radius. The stencil holds those offsets once, sorted closest first, so a phase
// that walks a neighbourhood visits the nearby cells before the far ones and can stop early.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace ffcl::datastruct::grid {

class CellStencil {
  public:
    // A gap and the key delta it corresponds to.
    using Offset = std::pair<int, std::ptrdiff_t>;

    struct Options {
        Options() = default;

        Options& n_features(std::size_t n_features) {
            n_features_ = n_features;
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

        Options& stride(const std::vector<std::size_t>& stride) {
            stride_ = stride;
            return *this;
        }

        Options& row_stride(const std::vector<std::size_t>& row_stride) {
            row_stride_ = row_stride;
            return *this;
        }

        // the grid's feature count
        std::size_t n_features_ = 0;
        // how many cells the radius reaches on each axis
        std::size_t reach_ = 0;
        // the largest squared gap, in squared cell widths, that can still hold a sample within the radius
        double gap_limit_ = 0.0;
        // the stride of each axis in the padded grid
        std::vector<std::size_t> stride_;
        // the same for the row space, i.e. without the last axis
        std::vector<std::size_t> row_stride_;
    };

    CellStencil() = default;

    explicit CellStencil(const Options& options);

    auto set_options(const Options& options) -> CellStencil&;

    // key delta of every neighbouring cell, closest first, without the cell itself
    auto offset_keys() const -> const std::vector<std::ptrdiff_t>&;

    // the same for the rows of the grid, i.e. the offsets of the first n_features - 1 axes
    auto row_offset_keys() const -> const std::vector<std::ptrdiff_t>&;

    auto row_offset_gaps() const -> const std::vector<int>&;

    auto reach() const -> std::size_t;

    auto reachable(int gap) const -> bool;

  private:
    // Fill `offsets` with every combination of [-reach, reach] on `n_axes` axes, as (gap, key delta), dropping
    // the ones the radius cannot reach. `keep_self` keeps the all-zero offset, which the cell stencil leaves out
    // because every phase handles the cell itself, but a row stencil needs: there it means "this row against
    // itself".
    static void enumerate_offsets(std::size_t                     n_axes,
                                  std::size_t                     reach,
                                  double                          gap_limit,
                                  const std::vector<std::size_t>& axis_stride,
                                  bool                            keep_self,
                                  std::vector<Offset>&            offsets);

    void build_offsets(std::size_t n_features, std::size_t reach, const std::vector<std::size_t>& stride);

    void build_row_offsets(std::size_t n_features, std::size_t reach, const std::vector<std::size_t>& row_stride);

    std::size_t                 reach_     = 0;
    double                      gap_limit_ = 0.0;
    std::vector<std::ptrdiff_t> offset_key_;
    std::vector<std::ptrdiff_t> row_offset_key_;
    std::vector<int>            row_offset_gap_;
};

inline CellStencil::CellStencil(const Options& options) {
    set_options(options);
}

inline auto CellStencil::set_options(const Options& options) -> CellStencil& {
    reach_     = options.reach_;
    gap_limit_ = options.gap_limit_;
    // a rebuild replaces the previous offsets instead of appending to them
    offset_key_.clear();
    row_offset_key_.clear();
    row_offset_gap_.clear();
    build_offsets(options.n_features_, options.reach_, options.stride_);
    build_row_offsets(options.n_features_, options.reach_, options.row_stride_);
    return *this;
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

inline void CellStencil::enumerate_offsets(const std::size_t               n_axes,
                                           const std::size_t               reach,
                                           const double                    gap_limit,
                                           const std::vector<std::size_t>& axis_stride,
                                           const bool                      keep_self,
                                           std::vector<Offset>&            offsets) {
    const auto span = 2 * reach + 1;

    std::size_t n_combinations = 1;
    for (std::size_t axis_index = 0; axis_index < n_axes; ++axis_index) {
        n_combinations *= span;
    }
    offsets.reserve(n_combinations);

    for (std::size_t combination_index = 0; combination_index < n_combinations; ++combination_index) {
        auto           remainder = combination_index;
        std::ptrdiff_t key_delta = 0;
        int            gap       = 0;
        bool           is_zero   = true;

        for (std::size_t axis_index = 0; axis_index < n_axes; ++axis_index) {
            const auto digit = static_cast<int>(remainder % span);
            remainder /= span;
            const auto offset = digit - static_cast<int>(reach);
            if (offset != 0) {
                is_zero = false;
            }
            key_delta += static_cast<std::ptrdiff_t>(offset) * static_cast<std::ptrdiff_t>(axis_stride[axis_index]);
            // the cell adjacent to the query cell costs nothing: only the cells strictly between the two count
            const auto outside = offset > 1 ? offset - 1 : (offset < -1 ? -offset - 1 : 0);
            gap += outside * outside;
        }
        if ((is_zero && !keep_self) || static_cast<double>(gap) >= gap_limit) {
            continue;
        }
        offsets.emplace_back(gap, key_delta);
    }
    std::stable_sort(offsets.begin(), offsets.end(), [](const Offset& left, const Offset& right) {
        return left.first < right.first;
    });
}

inline void CellStencil::build_offsets(const std::size_t               n_features,
                                       const std::size_t               reach,
                                       const std::vector<std::size_t>& stride) {
    auto offsets = std::vector<Offset>{};
    enumerate_offsets(n_features, reach, gap_limit_, stride, /*keep_self=*/false, offsets);

    offset_key_.reserve(offsets.size());
    for (const auto& offset : offsets) {
        offset_key_.push_back(offset.second);
    }
}

inline void CellStencil::build_row_offsets(const std::size_t               n_features,
                                           const std::size_t               reach,
                                           const std::vector<std::size_t>& row_stride) {
    // A row is the cells that differ only in their last coordinate, so its offsets are the ones of the first
    // n_features - 1 axes. A one-dimensional grid has a single row, whose only offset is itself.
    auto offsets = std::vector<Offset>{};
    if (n_features == 1) {
        offsets.emplace_back(0, 0);
    } else {
        enumerate_offsets(n_features - 1, reach, gap_limit_, row_stride, /*keep_self=*/true, offsets);
    }

    row_offset_key_.reserve(offsets.size());
    row_offset_gap_.reserve(offsets.size());
    for (const auto& offset : offsets) {
        row_offset_gap_.push_back(offset.first);
        row_offset_key_.push_back(offset.second);
    }
}

}  // namespace ffcl::datastruct::grid
