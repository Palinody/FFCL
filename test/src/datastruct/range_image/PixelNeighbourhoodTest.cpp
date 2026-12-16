#include <gtest/gtest.h>

#include "ffcl/datastruct/range_image/PixelNeighbourhood.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <utility>

namespace {

using ffcl::datastruct::PixelNeighbourhood;
using ffcl::datastruct::PixelStencil;

using Neighbourhood = PixelNeighbourhood<std::size_t>;

TEST(PixelNeighbourhoodTest, ForwardNeighboursFollowTheStencil) {
    const auto neighbourhood = Neighbourhood{3, 4, false, PixelStencil::four_connected()};

    // right and down from (1, 2)
    EXPECT_EQ(neighbourhood.forward_neighbour(1, 2, 0), 1u * 4u + 3u);
    EXPECT_EQ(neighbourhood.forward_neighbour(1, 2, 1), 2u * 4u + 2u);
    // the same from a flat pixel index
    EXPECT_EQ(neighbourhood.forward_neighbour(6, 0), 7u);
    EXPECT_EQ(neighbourhood.forward_neighbour(6, 1), 10u);
}

TEST(PixelNeighbourhoodTest, EdgesAreMissingWithoutWrap) {
    const auto neighbourhood = Neighbourhood{3, 4, false, PixelStencil::four_connected()};

    // the rightmost column has no right neighbour
    EXPECT_EQ(neighbourhood.forward_neighbour(1, 3, 0), Neighbourhood::kNoNeighbour);
    // the bottom row has no lower neighbour
    EXPECT_EQ(neighbourhood.forward_neighbour(2, 1, 1), Neighbourhood::kNoNeighbour);
    // the last pixel has neither
    EXPECT_EQ(neighbourhood.forward_neighbour(11, 0), Neighbourhood::kNoNeighbour);
    EXPECT_EQ(neighbourhood.forward_neighbour(11, 1), Neighbourhood::kNoNeighbour);
}

TEST(PixelNeighbourhoodTest, ColumnsWrapOnAFullTurn) {
    const auto neighbourhood = Neighbourhood{3, 4, true, PixelStencil::four_connected()};

    // the right neighbour of the last column is the first one
    EXPECT_EQ(neighbourhood.forward_neighbour(1, 3, 0), 1u * 4u + 0u);
    // and the left neighbour of the first column is the last one
    EXPECT_EQ(neighbourhood.backward_neighbour(1, 0, 0), 1u * 4u + 3u);
}

TEST(PixelNeighbourhoodTest, BackwardLookupInvertsTheForwardOne) {
    const auto neighbourhood = Neighbourhood{5, 6, true, PixelStencil::eight_connected(2)};

    for (std::size_t pixel = 0; pixel < neighbourhood.n_pixels(); ++pixel) {
        for (std::size_t index = 0; index < neighbourhood.n_forward_offsets(); ++index) {
            const auto other = neighbourhood.forward_neighbour(pixel, index);
            if (other != Neighbourhood::kNoNeighbour) {
                EXPECT_EQ(neighbourhood.backward_neighbour(other, index), pixel);
            }
        }
    }
}

TEST(PixelNeighbourhoodTest, RowAndColumnRoundTrip) {
    const auto neighbourhood = Neighbourhood{4, 7, false, PixelStencil::four_connected()};

    for (std::size_t pixel = 0; pixel < neighbourhood.n_pixels(); ++pixel) {
        EXPECT_EQ(neighbourhood.pixel(neighbourhood.row_of(pixel), neighbourhood.column_of(pixel)), pixel);
    }
}

TEST(PixelNeighbourhoodTest, RejectsAReachThatReachesAroundTheColumns) {
    // a reach of 3 on 3 wrapped columns would reach the same column again
    EXPECT_THROW((Neighbourhood{4, 3, true, PixelStencil::four_connected(3)}), std::invalid_argument);
    // on 4 wrapped columns, the forward offsets 3 and 1 (and 2 and 2) reach the same pair from either side
    EXPECT_THROW((Neighbourhood{4, 4, true, PixelStencil::four_connected(3)}), std::invalid_argument);
    EXPECT_THROW((Neighbourhood{4, 4, true, PixelStencil::four_connected(2)}), std::invalid_argument);
    EXPECT_THROW((Neighbourhood{4, 2, true, PixelStencil::four_connected(1)}), std::invalid_argument);
    EXPECT_NO_THROW((Neighbourhood{4, 5, true, PixelStencil::four_connected(2)}));
}

// Every neighbouring pair is exactly one (pixel, forward offset) pair, as PixelStencil.hpp states, on every grid
// the neighbourhood accepts; it rejects a grid only where the forward offsets would reach a pair from both sides.
TEST(PixelNeighbourhoodTest, EveryPairIsOneForwardOffset) {
    for (const bool wraps : {false, true}) {
        for (std::size_t n_columns = 1; n_columns <= 12; ++n_columns) {
            for (std::size_t reach = 1; reach <= PixelStencil::kMaxReach; ++reach) {
                for (const bool diagonals : {false, true}) {
                    const auto stencil =
                        diagonals ? PixelStencil::eight_connected(reach) : PixelStencil::four_connected(reach);
                    auto pairs = std::set<std::pair<std::size_t, std::size_t>>();
                    try {
                        const auto neighbourhood = Neighbourhood{3, n_columns, wraps, stencil};
                        for (std::size_t pixel = 0; pixel < neighbourhood.n_pixels(); ++pixel) {
                            for (std::size_t index = 0; index < neighbourhood.n_forward_offsets(); ++index) {
                                const auto other = neighbourhood.forward_neighbour(pixel, index);
                                if (other == Neighbourhood::kNoNeighbour) {
                                    continue;
                                }
                                EXPECT_NE(other, pixel);
                                EXPECT_TRUE(pairs.insert({std::min(pixel, other), std::max(pixel, other)}).second)
                                    << "pair {" << pixel << ", " << other << "} twice, " << n_columns
                                    << " columns, reach " << reach << (wraps ? ", wrapped" : "")
                                    << (diagonals ? ", 8-connected" : ", 4-connected");
                            }
                        }
                    } catch (const std::invalid_argument&) {
                        EXPECT_TRUE(wraps && 2 * reach >= n_columns)
                            << "rejected " << n_columns << " columns, reach " << reach << (wraps ? ", wrapped" : "");
                    }
                }
            }
        }
    }
}

TEST(PixelNeighbourhoodTest, AReachBeyondColumnsThatDoNotWrapOnlyMissesNeighbours) {
    // without wrapping, the columns are like the rows: a reach of at least the column count leaves the offsets
    // that go past the edge without a neighbour and finds the others, so a single column keeps its vertical
    // neighbours
    for (const std::size_t n_columns : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
        for (const auto& stencil : {PixelStencil::four_connected(3), PixelStencil::eight_connected(3)}) {
            const auto neighbourhood = Neighbourhood{5, n_columns, false, stencil};

            for (std::size_t pixel = 0; pixel < neighbourhood.n_pixels(); ++pixel) {
                for (std::size_t index = 0; index < neighbourhood.n_forward_offsets(); ++index) {
                    const auto offset = stencil.forward_offset(index);
                    const auto row    = static_cast<std::ptrdiff_t>(pixel / n_columns) + offset.row;
                    const auto column = static_cast<std::ptrdiff_t>(pixel % n_columns) + offset.column;
                    const bool inside =
                        row >= 0 && row < 5 && column >= 0 && column < static_cast<std::ptrdiff_t>(n_columns);
                    const auto expected =
                        inside ? static_cast<std::size_t>(row) * n_columns + static_cast<std::size_t>(column)
                               : Neighbourhood::kNoNeighbour;

                    EXPECT_EQ(neighbourhood.forward_neighbour(pixel, index), expected)
                        << n_columns << " columns, pixel " << pixel << ", offset " << index;
                    if (inside) {
                        EXPECT_EQ(neighbourhood.backward_neighbour(expected, index), pixel);
                    }
                }
            }
        }
    }
}

TEST(PixelNeighbourhoodTest, ASingleRowStillHasHorizontalNeighbours) {
    const auto neighbourhood = Neighbourhood{1, 5, false, PixelStencil::four_connected()};

    EXPECT_EQ(neighbourhood.forward_neighbour(0, 0, 0), 1u);
    // the vertical offset leaves the only row
    EXPECT_EQ(neighbourhood.forward_neighbour(0, 0, 1), Neighbourhood::kNoNeighbour);
}

TEST(PixelNeighbourhoodTest, RejectsEmptyGridsAndOverflow) {
    EXPECT_THROW((Neighbourhood{0, 4, false, PixelStencil::four_connected()}), std::invalid_argument);
    EXPECT_THROW((Neighbourhood{4, 0, false, PixelStencil::four_connected()}), std::invalid_argument);

    using SmallIndex = PixelNeighbourhood<std::uint8_t>;
    EXPECT_THROW((SmallIndex{20, 20, false, PixelStencil::four_connected()}), std::invalid_argument);
}

}  // namespace
