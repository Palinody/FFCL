#pragma once

// Resolves a stencil offset to a neighbour index over one pixel grid.
//
// The rows never wrap; the columns wrap on a full-turn sensor, so the pixel left of column 0 is the last
// column. A neighbour that leaves the grid is `kNoNeighbour`. The neighbourhood holds the grid size and the
// stencil, both cheap values, and computes every lookup without a table: a pixel's neighbours follow from
// its position.

#include "ffcl/datastruct/range_image/PixelStencil.hpp"

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace ffcl::datastruct {

template <typename Index = std::size_t>
class PixelNeighbourhood {
  public:
    static_assert(std::is_integral_v<Index> && std::is_unsigned_v<Index> && !std::is_same_v<Index, bool>,
                  "PixelNeighbourhood: the index type must be an unsigned integer other than bool.");

    static constexpr Index kNoNeighbour = std::numeric_limits<Index>::max();

    PixelNeighbourhood(Index n_rows, Index n_columns, bool wraps_columns, PixelStencil stencil)
      : n_rows_{n_rows}
      , n_columns_{n_columns}
      , wraps_columns_{wraps_columns}
      , stencil_{stencil} {
        if (n_rows_ == 0 || n_columns_ == 0) {
            throw std::invalid_argument("PixelNeighbourhood: the grid must have at least one row and one column.");
        }
        if (n_rows_ > std::numeric_limits<Index>::max() / n_columns_) {
            throw std::invalid_argument("PixelNeighbourhood: the pixel count does not fit in the index type.");
        }
        // On wrapped columns, the forward offsets d and n_columns - d reach the same pair from either side, so a
        // pair would be two (pixel, forward offset) pairs unless twice the reach stays below the column count.
        // Columns that do not wrap are like the rows, and a reach beyond them only produces missing neighbours (a
        // single column keeps its vertical neighbours).
        if (wraps_columns_ && 2 * stencil_.reach() >= static_cast<std::size_t>(n_columns_)) {
            throw std::invalid_argument(
                "PixelNeighbourhood: on wrapped columns, twice the stencil reach must be smaller than the column "
                "count.");
        }
    }

    auto n_rows() const -> Index {
        return n_rows_;
    }

    auto n_columns() const -> Index {
        return n_columns_;
    }

    auto n_pixels() const -> Index {
        return static_cast<Index>(n_rows_ * n_columns_);
    }

    auto wraps_columns() const -> bool {
        return wraps_columns_;
    }

    auto stencil() const -> const PixelStencil& {
        return stencil_;
    }

    auto n_forward_offsets() const -> std::size_t {
        return stencil_.n_forward_offsets();
    }

    auto pixel(Index row, Index column) const -> Index {
        return static_cast<Index>(row * n_columns_ + column);
    }

    auto row_of(Index pixel) const -> Index {
        return static_cast<Index>(pixel / n_columns_);
    }

    auto column_of(Index pixel) const -> Index {
        return static_cast<Index>(pixel % n_columns_);
    }

    auto forward_neighbour(Index pixel, std::size_t offset_index) const -> Index {
        return forward_neighbour(row_of(pixel), column_of(pixel), offset_index);
    }

    auto forward_neighbour(Index row, Index column, std::size_t offset_index) const -> Index {
        return neighbour(row, column, stencil_.forward_offset(offset_index));
    }

    // The pixel whose forward offset `offset_index` reaches this one.
    auto backward_neighbour(Index pixel, std::size_t offset_index) const -> Index {
        return backward_neighbour(row_of(pixel), column_of(pixel), offset_index);
    }

    auto backward_neighbour(Index row, Index column, std::size_t offset_index) const -> Index {
        return neighbour(row, column, stencil_.backward_offset(offset_index));
    }

  private:
    auto neighbour(Index row, Index column, const PixelOffset& offset) const -> Index {
        const auto n_rows    = static_cast<std::ptrdiff_t>(n_rows_);
        const auto n_columns = static_cast<std::ptrdiff_t>(n_columns_);
        const auto other_row = static_cast<std::ptrdiff_t>(row) + offset.row;
        auto       other_col = static_cast<std::ptrdiff_t>(column) + offset.column;

        if (other_row < 0 || other_row >= n_rows) {
            return kNoNeighbour;
        }
        if (other_col < 0 || other_col >= n_columns) {
            if (!wraps_columns_) {
                return kNoNeighbour;
            }
            other_col = (other_col + n_columns) % n_columns;
        }
        return static_cast<Index>(other_row * n_columns + other_col);
    }

    Index        n_rows_;
    Index        n_columns_;
    bool         wraps_columns_;
    PixelStencil stencil_;
};

}  // namespace ffcl::datastruct
