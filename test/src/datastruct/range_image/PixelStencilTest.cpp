#include <gtest/gtest.h>

#include "ffcl/datastruct/range_image/PixelStencil.hpp"

#include <cstddef>
#include <stdexcept>

namespace {

using ffcl::datastruct::PixelStencil;

TEST(PixelStencilTest, FourConnectedForwardHalf) {
    const auto stencil = PixelStencil::four_connected();

    ASSERT_EQ(stencil.n_forward_offsets(), 2u);
    EXPECT_FALSE(stencil.has_diagonals());
    EXPECT_EQ(stencil.reach(), 1u);

    // right, then down
    EXPECT_EQ(stencil.forward_offset(0).row, 0);
    EXPECT_EQ(stencil.forward_offset(0).column, 1);
    EXPECT_EQ(stencil.forward_offset(1).row, 1);
    EXPECT_EQ(stencil.forward_offset(1).column, 0);
}

TEST(PixelStencilTest, ReachKeepsTheDistanceOnePairs) {
    const auto stencil = PixelStencil::four_connected(3);

    ASSERT_EQ(stencil.n_forward_offsets(), 6u);
    EXPECT_EQ(stencil.forward_offset(0).column, 1);
    EXPECT_EQ(stencil.forward_offset(1).row, 1);
    EXPECT_EQ(stencil.forward_offset(2).column, 2);
    EXPECT_EQ(stencil.forward_offset(3).row, 2);
    EXPECT_EQ(stencil.forward_offset(4).column, 3);
    EXPECT_EQ(stencil.forward_offset(5).row, 3);
}

TEST(PixelStencilTest, EightConnectedAddsBothDiagonals) {
    const auto stencil = PixelStencil::eight_connected(2);

    ASSERT_EQ(stencil.n_forward_offsets(), 8u);
    EXPECT_TRUE(stencil.has_diagonals());

    // distance 1: right, down, down-right, down-left
    EXPECT_EQ(stencil.forward_offset(0).row, 0);
    EXPECT_EQ(stencil.forward_offset(0).column, 1);
    EXPECT_EQ(stencil.forward_offset(2).row, 1);
    EXPECT_EQ(stencil.forward_offset(2).column, 1);
    EXPECT_EQ(stencil.forward_offset(3).row, 1);
    EXPECT_EQ(stencil.forward_offset(3).column, -1);

    // distance 2 keeps the same order
    EXPECT_EQ(stencil.forward_offset(7).row, 2);
    EXPECT_EQ(stencil.forward_offset(7).column, -2);
}

TEST(PixelStencilTest, BackwardOffsetIsTheNegation) {
    const auto stencil = PixelStencil::eight_connected(2);

    for (std::size_t index = 0; index < stencil.n_forward_offsets(); ++index) {
        const auto forward  = stencil.forward_offset(index);
        const auto backward = stencil.backward_offset(index);
        EXPECT_EQ(forward.row, -backward.row);
        EXPECT_EQ(forward.column, -backward.column);
    }
}

TEST(PixelStencilTest, RejectsAReachOutOfRange) {
    EXPECT_THROW(PixelStencil::four_connected(0), std::invalid_argument);
    EXPECT_THROW(PixelStencil::eight_connected(PixelStencil::kMaxReach + 1), std::invalid_argument);
}

}  // namespace
