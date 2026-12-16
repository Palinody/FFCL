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
    // on 4 wrapped columns, the forward offsets 2 and 4 - 2 reach the same pair
    EXPECT_THROW((Neighbourhood{4, 4, true, PixelStencil::four_connected(2)}), std::invalid_argument);
    EXPECT_THROW((Neighbourhood{4, 3, true, PixelStencil::four_connected(2)}), std::invalid_argument);
    EXPECT_THROW((Neighbourhood{4, 2, true, PixelStencil::four_connected(1)}), std::invalid_argument);
    EXPECT_NO_THROW((Neighbourhood{4, 5, true, PixelStencil::four_connected(2)}));
}

TEST(PixelNeighbourhoodTest, AReachBeyondUnwrappedColumnsOnlyMissesNeighbours) {
    const auto neighbourhood = Neighbourhood{4, 3, false, PixelStencil::four_connected(3)};

    // right at distance 3 leaves the 3 columns, down at distance 3 stays in the 4 rows
    EXPECT_EQ(neighbourhood.forward_neighbour(0, 0, 4), Neighbourhood::kNoNeighbour);
    EXPECT_EQ(neighbourhood.forward_neighbour(0, 0, 5), 3u * 3u + 0u);
}

TEST(PixelNeighbourhoodTest, ASingleColumnStillHasVerticalNeighbours) {
    const auto neighbourhood = Neighbourhood{5, 1, false, PixelStencil::four_connected()};

    // the horizontal offset leaves the only column
    EXPECT_EQ(neighbourhood.forward_neighbour(0, 0, 0), Neighbourhood::kNoNeighbour);
    EXPECT_EQ(neighbourhood.forward_neighbour(0, 0, 1), 1u);
}

// Every neighbouring pair is exactly one (pixel, forward offset) pair, on every grid the neighbourhood accepts.
TEST(PixelNeighbourhoodTest, EveryPairIsOneForwardOffset) {
    for (const bool wraps : {false, true}) {
        for (std::size_t n_columns = 1; n_columns <= 12; ++n_columns) {
            for (std::size_t reach = 1; reach <= PixelStencil::kMaxReach; ++reach) {
                for (const bool diagonals : {false, true}) {
                    const auto stencil =
                        diagonals ? PixelStencil::eight_connected(reach) : PixelStencil::four_connected(reach);
                    if (wraps && 2 * reach >= n_columns) {
                        EXPECT_THROW((Neighbourhood{3, n_columns, wraps, stencil}), std::invalid_argument);
                        continue;
                    }
                    const auto neighbourhood = Neighbourhood{3, n_columns, wraps, stencil};
                    auto       pairs         = std::set<std::pair<std::size_t, std::size_t>>();
                    for (std::size_t pixel = 0; pixel < neighbourhood.n_pixels(); ++pixel) {
                        for (std::size_t index = 0; index < neighbourhood.n_forward_offsets(); ++index) {
                            const auto other = neighbourhood.forward_neighbour(pixel, index);
                            if (other == Neighbourhood::kNoNeighbour) {
                                continue;
                            }
                            EXPECT_NE(other, pixel);
                            EXPECT_TRUE(pairs.insert({std::min(pixel, other), std::max(pixel, other)}).second)
                                << "pair {" << pixel << ", " << other << "} twice, " << n_columns << " columns, reach "
                                << reach << (wraps ? ", wrapped" : "");
                        }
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
