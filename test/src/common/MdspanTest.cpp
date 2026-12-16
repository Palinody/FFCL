// The `ffcl::mdspan` subset of `common/Mdspan.hpp`.
//
// This branch is C++17, so the fallback in `common/Mdspan.hpp`, which lives in `namespace ffcl`, is always what
// is exercised. C++17 has no
// variadic `operator[]`, so the multi-index accessor is `operator()`; a rank-1 view keeps `operator[]`.

#include "ffcl/common/Mdspan.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <limits>
#include <vector>

namespace {

TEST(MdspanTest, DynamicExtentMarker) {
    // the largest index, as `std::dynamic_extent` is; a C++20 translation unit gets the standard one
    static_assert(ffcl::dynamic_extent == std::numeric_limits<std::size_t>::max());
}

TEST(MdspanTest, StaticExtents) {
    using Extents = ffcl::extents<std::size_t, 2, 3>;

    static_assert(Extents::rank() == 2);
    static_assert(Extents::rank_dynamic() == 0);
    static_assert(Extents::static_extent(0) == 2);
    static_assert(Extents::static_extent(1) == 3);

    const Extents extents;
    EXPECT_EQ(extents.extent(0), 2u);
    EXPECT_EQ(extents.extent(1), 3u);
}

TEST(MdspanTest, DynamicExtents) {
    using Extents = ffcl::dextents<std::size_t, 2>;

    static_assert(Extents::rank() == 2);
    static_assert(Extents::rank_dynamic() == 2);
    static_assert(Extents::static_extent(0) == ffcl::dynamic_extent);

    const Extents extents{2, 3};
    EXPECT_EQ(extents.extent(0), 2u);
    EXPECT_EQ(extents.extent(1), 3u);
}

TEST(MdspanTest, MixedExtents) {
    using Extents = ffcl::extents<std::size_t, ffcl::dynamic_extent, 3>;

    static_assert(Extents::rank_dynamic() == 1);
    static_assert(Extents::static_extent(0) == ffcl::dynamic_extent);
    static_assert(Extents::static_extent(1) == 3);

    const Extents extents{2};
    EXPECT_EQ(extents.extent(0), 2u);
    EXPECT_EQ(extents.extent(1), 3u);
}

TEST(MdspanTest, RowMajorIndexing) {
    std::array<int, 6> data{0, 1, 2, 3, 4, 5};

    ffcl::mdspan<int, ffcl::extents<std::size_t, 2, 3>> view(data.data());

    EXPECT_EQ(view.data_handle(), data.data());
    EXPECT_EQ(view.extent(0), 2u);
    EXPECT_EQ(view.extent(1), 3u);
    EXPECT_EQ(view(0, 0), 0);
    EXPECT_EQ(view(0, 2), 2);
    EXPECT_EQ(view(1, 0), 3);
    EXPECT_EQ(view(1, 2), 5);
}

TEST(MdspanTest, RunTimeExtents) {
    std::vector<int> data{0, 1, 2, 3, 4, 5};

    ffcl::mdspan<int, ffcl::dextents<std::size_t, 2>> view(data.data(), 2, 3);

    EXPECT_EQ(view.extent(0), 2u);
    EXPECT_EQ(view.extent(1), 3u);
    EXPECT_EQ(view(1, 1), 4);
}

TEST(MdspanTest, ColumnMajorIndexing) {
    std::array<int, 6> data{0, 1, 2, 3, 4, 5};

    // column-major: [`sample`, `feature`] is `sample + feature * n_samples`
    ffcl::mdspan<int, ffcl::extents<std::size_t, 2, 3>, ffcl::layout_left> view(data.data());

    EXPECT_EQ(view(0, 0), 0);
    EXPECT_EQ(view(1, 0), 1);
    EXPECT_EQ(view(0, 1), 2);
    EXPECT_EQ(view(1, 2), 5);
}

// C++17 has no variadic `operator[]`, so a rank-1 view keeps the standard single subscript and a higher rank
// uses `operator()`.
TEST(MdspanTest, RankOneSubscript) {
    std::array<int, 4> data{0, 1, 2, 3};

    ffcl::mdspan<int, ffcl::dextents<std::size_t, 1>> view(data.data(), 4);

    EXPECT_EQ(view[0], 0);
    EXPECT_EQ(view[3], 3);
    EXPECT_EQ(view(2), 2);
    EXPECT_EQ(view.size(), 4u);
}

TEST(MdspanTest, DefaultAccessor) {
    int value = 7;

    ffcl::default_accessor<int> accessor;

    EXPECT_EQ(&accessor.access(&value, 0), &value);
    EXPECT_EQ(accessor.access(&value, 0), 7);
}

}  // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
