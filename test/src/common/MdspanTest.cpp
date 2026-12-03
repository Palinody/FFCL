// The `std::mdspan` subset the library is written against.
//
// On GCC 16 this exercises the standard library's implementation, on GCC 11.4 the fallback in
// `common/Mdspan.hpp`; both have to answer the same way, because everything above the header uses
// `std::mdspan` without knowing which one it got.

#include "ffcl/common/Mdspan.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <vector>

namespace {

TEST(MdspanTest, StaticExtents) {
    using Extents = std::extents<std::size_t, 2, 3>;

    static_assert(Extents::rank() == 2);
    static_assert(Extents::rank_dynamic() == 0);
    static_assert(Extents::static_extent(0) == 2);
    static_assert(Extents::static_extent(1) == 3);

    const Extents extents;
    EXPECT_EQ(extents.extent(0), 2u);
    EXPECT_EQ(extents.extent(1), 3u);
}

TEST(MdspanTest, DynamicExtents) {
    using Extents = std::dextents<std::size_t, 2>;

    static_assert(Extents::rank() == 2);
    static_assert(Extents::rank_dynamic() == 2);
    static_assert(Extents::static_extent(0) == std::dynamic_extent);

    const Extents extents{2, 3};
    EXPECT_EQ(extents.extent(0), 2u);
    EXPECT_EQ(extents.extent(1), 3u);
}

TEST(MdspanTest, MixedExtents) {
    using Extents = std::extents<std::size_t, std::dynamic_extent, 3>;

    static_assert(Extents::rank_dynamic() == 1);
    static_assert(Extents::static_extent(0) == std::dynamic_extent);
    static_assert(Extents::static_extent(1) == 3);

    const Extents extents{2};
    EXPECT_EQ(extents.extent(0), 2u);
    EXPECT_EQ(extents.extent(1), 3u);
}

TEST(MdspanTest, RowMajorIndexing) {
    std::array<int, 6> data{0, 1, 2, 3, 4, 5};

    std::mdspan<int, std::extents<std::size_t, 2, 3>> view(data.data());

    EXPECT_EQ(view.data_handle(), data.data());
    EXPECT_EQ(view.extent(0), 2u);
    EXPECT_EQ(view.extent(1), 3u);
    EXPECT_EQ((view[0, 0]), 0);
    EXPECT_EQ((view[0, 2]), 2);
    EXPECT_EQ((view[1, 0]), 3);
    EXPECT_EQ((view[1, 2]), 5);
}

TEST(MdspanTest, RunTimeExtents) {
    std::vector<int> data{0, 1, 2, 3, 4, 5};

    std::mdspan<int, std::dextents<std::size_t, 2>> view(data.data(), 2, 3);

    EXPECT_EQ(view.extent(0), 2u);
    EXPECT_EQ(view.extent(1), 3u);
    EXPECT_EQ((view[1, 1]), 4);
}

TEST(MdspanTest, ColumnMajorIndexing) {
    std::array<int, 6> data{0, 1, 2, 3, 4, 5};

    // column-major: [`sample`, `feature`] is `sample + feature * n_samples`
    std::mdspan<int, std::extents<std::size_t, 2, 3>, std::layout_left> view(data.data());

    EXPECT_EQ((view[0, 0]), 0);
    EXPECT_EQ((view[1, 0]), 1);
    EXPECT_EQ((view[0, 1]), 2);
    EXPECT_EQ((view[1, 2]), 5);
}

TEST(MdspanTest, DefaultAccessor) {
    int value = 7;

    std::default_accessor<int> accessor;

    EXPECT_EQ(&accessor.access(&value, 0), &value);
    EXPECT_EQ(accessor.access(&value, 0), 7);
}

}  // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
