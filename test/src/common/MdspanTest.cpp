// The `ffcl::mdspan` subset the library is written against.
//
// On GCC 16 this exercises the standard library's implementation, which `ffcl::mdspan` names, on GCC 11.4 the
// fallback in `common/Mdspan.hpp`, which lives in `namespace ffcl`; both have to answer the same way, because
// everything above the header uses `ffcl::mdspan` without knowing which one it got. GCC 11 has no
// multidimensional subscript (P2128), so there the `view[i, j]` checks are skipped; the library reads views
// through their data handle and never uses that syntax.

#include "ffcl/common/Mdspan.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <type_traits>
#include <vector>

namespace {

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
    static_assert(Extents::static_extent(0) == std::dynamic_extent);

    const Extents extents{2, 3};
    EXPECT_EQ(extents.extent(0), 2u);
    EXPECT_EQ(extents.extent(1), 3u);
}

TEST(MdspanTest, MixedExtents) {
    using Extents = ffcl::extents<std::size_t, std::dynamic_extent, 3>;

    static_assert(Extents::rank_dynamic() == 1);
    static_assert(Extents::static_extent(0) == std::dynamic_extent);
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
#if defined(__cpp_multidimensional_subscript)
    EXPECT_EQ((view[0, 0]), 0);
    EXPECT_EQ((view[0, 2]), 2);
    EXPECT_EQ((view[1, 0]), 3);
    EXPECT_EQ((view[1, 2]), 5);
#else
    GTEST_SKIP() << "this compiler has no multidimensional subscript (P2128); the library itself never indexes a "
                    "view with view[i, j]";
#endif
}

TEST(MdspanTest, RunTimeExtents) {
    std::vector<int> data{0, 1, 2, 3, 4, 5};

    ffcl::mdspan<int, ffcl::dextents<std::size_t, 2>> view(data.data(), 2, 3);

    EXPECT_EQ(view.extent(0), 2u);
    EXPECT_EQ(view.extent(1), 3u);
#if defined(__cpp_multidimensional_subscript)
    EXPECT_EQ((view[1, 1]), 4);
#else
    GTEST_SKIP() << "this compiler has no multidimensional subscript (P2128); the library itself never indexes a "
                    "view with view[i, j]";
#endif
}

TEST(MdspanTest, ColumnMajorIndexing) {
    std::array<int, 6> data{0, 1, 2, 3, 4, 5};

    // column-major: [`sample`, `feature`] is `sample + feature * n_samples`
    ffcl::mdspan<int, ffcl::extents<std::size_t, 2, 3>, ffcl::layout_left> view(data.data());

    EXPECT_EQ(view.data_handle(), data.data());
#if defined(__cpp_multidimensional_subscript)
    EXPECT_EQ((view[0, 0]), 0);
    EXPECT_EQ((view[1, 0]), 1);
    EXPECT_EQ((view[0, 1]), 2);
    EXPECT_EQ((view[1, 2]), 5);
#else
    GTEST_SKIP() << "this compiler has no multidimensional subscript (P2128); the library itself never indexes a "
                    "view with view[i, j]";
#endif
}

TEST(MdspanTest, DefaultAccessor) {
    int value = 7;

    ffcl::default_accessor<int> accessor;

    EXPECT_EQ(&accessor.access(&value, 0), &value);
    EXPECT_EQ(accessor.access(&value, 0), 7);
}

TEST(MdspanTest, NamesTheStandardTypesWhenTheyExist) {
#if defined(FFCL_HAS_STD_MDSPAN)
    // the `ffcl::` names are using-declarations of the standard ones: one template, two spellings
    static_assert(std::is_same_v<ffcl::mdspan<int, ffcl::dextents<std::size_t, 2>, ffcl::layout_left>,
                                 std::mdspan<int, std::dextents<std::size_t, 2>, std::layout_left>>);
    static_assert(std::is_same_v<ffcl::extents<std::size_t, 2, 3>, std::extents<std::size_t, 2, 3>>);
    static_assert(std::is_same_v<ffcl::default_accessor<int>, std::default_accessor<int>>);
    static_assert(std::is_same_v<ffcl::layout_right, std::layout_right>);
#else
    GTEST_SKIP() << "this standard library has no <mdspan>: the fallback in namespace ffcl is in use";
#endif
}

}  // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
