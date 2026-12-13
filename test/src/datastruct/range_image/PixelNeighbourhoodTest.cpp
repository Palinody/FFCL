#include <gtest/gtest.h>

#include "ffcl/datastruct/range_image/PixelNeighbourhood.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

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
    // a reach of 3 on 3 columns would reach the same column again
    EXPECT_THROW((Neighbourhood{4, 3, false, PixelStencil::four_connected(3)}), std::invalid_argument);
    EXPECT_THROW((Neighbourhood{4, 3, true, PixelStencil::four_connected(3)}), std::invalid_argument);
    EXPECT_NO_THROW((Neighbourhood{4, 4, false, PixelStencil::four_connected(3)}));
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
