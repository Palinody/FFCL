#include <gtest/gtest.h>

#include "ffcl/datastruct/range_image/RangeImage.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

using ffcl::datastruct::RangeImageView;
using ffcl::datastruct::RangeMaskView;

// Values: floating point or unsigned (quantized); signed integers and bool have no "no measurement" value.
static_assert(ffcl::datastruct::is_range_value_v<float>);
static_assert(ffcl::datastruct::is_range_value_v<double>);
static_assert(ffcl::datastruct::is_range_value_v<std::uint16_t>);
static_assert(!ffcl::datastruct::is_range_value_v<std::int16_t>);
static_assert(!ffcl::datastruct::is_range_value_v<int>);
static_assert(!ffcl::datastruct::is_range_value_v<bool>);

// Masks: unsigned class ids only.
static_assert(ffcl::datastruct::is_mask_value_v<std::uint8_t>);
static_assert(!ffcl::datastruct::is_mask_value_v<std::int8_t>);
static_assert(!ffcl::datastruct::is_mask_value_v<bool>);

// A range image is its own type, not a dataset or a bare buffer.
static_assert(ffcl::datastruct::is_range_image_view_v<RangeImageView<float>>);
static_assert(ffcl::datastruct::is_range_image_view_v<RangeImageView<std::uint16_t, std::uint32_t>>);
static_assert(!ffcl::datastruct::is_range_image_view_v<std::vector<float>>);
static_assert(ffcl::datastruct::is_range_mask_view_v<RangeMaskView<std::uint8_t>>);
static_assert(!ffcl::datastruct::is_range_mask_view_v<std::vector<std::uint8_t>>);

// The view keeps the address of the first value and indexes from it, so the buffer must be one array: a deque's
// iterators are random access but its blocks are not contiguous.
static_assert(std::is_constructible_v<RangeImageView<float>,
                                      std::vector<float>::const_iterator,
                                      std::vector<float>::const_iterator,
                                      std::size_t>);
static_assert(!std::is_constructible_v<RangeImageView<float>,
                                       std::deque<float>::const_iterator,
                                       std::deque<float>::const_iterator,
                                       std::size_t>);
static_assert(!std::is_constructible_v<RangeMaskView<std::uint8_t>,
                                       std::deque<std::uint8_t>::const_iterator,
                                       std::deque<std::uint8_t>::const_iterator,
                                       std::size_t>);

// A plain integer column count does not make the helpers' index type `int`.
static_assert(
    std::is_same_v<decltype(ffcl::datastruct::make_range_image_view(std::declval<std::vector<float>::const_iterator>(),
                                                                    std::declval<std::vector<float>::const_iterator>(),
                                                                    2048)),
                   RangeImageView<float, std::size_t>>);

TEST(RangeImageTest, FloatingValidity) {
    const float nan  = std::numeric_limits<float>::quiet_NaN();
    const float inf  = std::numeric_limits<float>::infinity();
    const auto  data = std::vector<float>{1.5f, 0.0f, -2.0f, nan, inf, 3.0f};
    const auto  view = ffcl::datastruct::make_range_image_view(data.begin(), data.end(), std::size_t{3});

    EXPECT_EQ(view.n_rows(), 2u);
    EXPECT_EQ(view.n_columns(), 3u);
    EXPECT_EQ(view.n_pixels(), 6u);
    EXPECT_TRUE(view.is_valid(0));
    EXPECT_FALSE(view.is_valid(1));
    EXPECT_FALSE(view.is_valid(2));
    EXPECT_FALSE(view.is_valid(3));
    EXPECT_FALSE(view.is_valid(4));
    EXPECT_TRUE(view.is_valid(5));
    EXPECT_DOUBLE_EQ(view.metres(5), 3.0);
}

TEST(RangeImageTest, QuantizedValuesUseTheScale) {
    const auto data = std::vector<std::uint16_t>{0, 1500, 65535, 2};
    const auto view = ffcl::datastruct::make_range_image_view(data.begin(), data.end(), std::size_t{2}, 0.001);

    EXPECT_FALSE(view.is_valid(0));
    EXPECT_TRUE(view.is_valid(1));
    EXPECT_DOUBLE_EQ(view.metres(1), 1.5);
    EXPECT_DOUBLE_EQ(view.metres(2), 65.535);
    // the buffer is not copied
    EXPECT_EQ(view.data(), data.data());
}

TEST(RangeImageTest, RejectsAnInvalidScale) {
    const auto data = std::vector<std::uint16_t>(4, 1);
    EXPECT_THROW((RangeImageView<std::uint16_t>{data.begin(), data.end(), std::size_t{2}, 0.0}), std::invalid_argument);
    EXPECT_THROW((RangeImageView<std::uint16_t>{data.begin(), data.end(), std::size_t{2}, -1.0}),
                 std::invalid_argument);
    // rejected on the bits, so -Ofast cannot let them through
    EXPECT_THROW((RangeImageView<std::uint16_t>{data.begin(),
                                                data.end(),
                                                std::size_t{2},
                                                std::numeric_limits<double>::quiet_NaN()}),
                 std::invalid_argument);
    EXPECT_THROW((RangeImageView<std::uint16_t>{data.begin(),
                                                data.end(),
                                                std::size_t{2},
                                                std::numeric_limits<double>::infinity()}),
                 std::invalid_argument);
}

TEST(RangeImageTest, FiniteAndNanTestsWorkOnTheBits) {
    EXPECT_TRUE(ffcl::datastruct::is_finite_number(1.5));
    EXPECT_TRUE(ffcl::datastruct::is_finite_number(-std::numeric_limits<double>::max()));
    EXPECT_FALSE(ffcl::datastruct::is_finite_number(std::numeric_limits<double>::infinity()));
    EXPECT_FALSE(ffcl::datastruct::is_finite_number(-std::numeric_limits<double>::infinity()));
    EXPECT_FALSE(ffcl::datastruct::is_finite_number(std::numeric_limits<double>::quiet_NaN()));

    EXPECT_TRUE(ffcl::datastruct::is_nan_number(std::numeric_limits<double>::quiet_NaN()));
    EXPECT_TRUE(ffcl::datastruct::is_nan_number(-std::numeric_limits<double>::quiet_NaN()));
    EXPECT_FALSE(ffcl::datastruct::is_nan_number(std::numeric_limits<double>::infinity()));
    EXPECT_FALSE(ffcl::datastruct::is_nan_number(0.0));
}

TEST(RangeImageTest, RowsFollowFromTheBuffer) {
    const auto data = std::vector<float>(12, 1.0f);
    const auto view = RangeImageView<float>{data.begin(), data.end(), std::size_t{4}};

    EXPECT_EQ(view.n_rows(), 3u);
    EXPECT_EQ(view.n_columns(), 4u);
    EXPECT_EQ(view.n_pixels(), 12u);
    EXPECT_EQ(view.data(), data.data());
    EXPECT_FLOAT_EQ(view.value(1, 2), 1.0f);
}

TEST(RangeImageTest, RejectsABufferThatIsNotAWholeNumberOfRows) {
    const auto data = std::vector<float>(10, 1.0f);
    EXPECT_THROW((RangeImageView<float>{data.begin(), data.end(), std::size_t{4}}), std::invalid_argument);
    EXPECT_THROW((RangeImageView<float>{data.begin(), data.end(), std::size_t{0}}), std::invalid_argument);
}

TEST(RangeImageTest, RejectsEmptyExtents) {
    const auto data = std::vector<float>(4, 1.0f);
    // an empty buffer is rejected before anything is read from it
    const auto empty = std::vector<float>{};
    EXPECT_THROW((RangeImageView<float>{empty.begin(), empty.end(), std::size_t{2}}), std::invalid_argument);
    EXPECT_THROW((RangeImageView<float>{data.begin(), std::size_t{0}, std::size_t{2}}), std::invalid_argument);
    EXPECT_THROW((RangeImageView<float>{data.begin(), std::size_t{2}, std::size_t{0}}), std::invalid_argument);
    // the same through the extents constructor and a mask view: the first iterator of an empty buffer is not
    // dereferenceable, and a checked iterator (-D_GLIBCXX_DEBUG) asserts when it is dereferenced
    EXPECT_THROW((RangeImageView<float>{empty.begin(), std::size_t{0}, std::size_t{2}}), std::invalid_argument);
    const auto no_classes = std::vector<std::uint8_t>{};
    EXPECT_THROW((ffcl::datastruct::make_range_mask_view(no_classes.begin(), no_classes.end(), std::size_t{2})),
                 std::invalid_argument);
}

// A 16-bit index cannot describe 300 x 300 pixels.
TEST(RangeImageTest, RejectsAPixelCountThatDoesNotFitTheIndex) {
    const auto data = std::vector<float>(300 * 300, 1.0f);
    EXPECT_THROW((RangeImageView<float, std::uint16_t>{data.begin(), std::size_t{300}, std::size_t{300}}),
                 std::invalid_argument);
}

// The row count of a buffer is checked before it is narrowed to the index type: 257 rows of 2 columns would
// otherwise wrap to a one-row view of an 8-bit index, and 256 rows to an empty one.
TEST(RangeImageTest, RejectsARowCountThatDoesNotFitTheIndex) {
    const auto rows_257 = std::vector<float>(257 * 2, 1.0f);
    EXPECT_THROW((RangeImageView<float, std::uint8_t>{rows_257.begin(), rows_257.end(), std::uint8_t{2}}),
                 std::invalid_argument);
    const auto classes = std::vector<std::uint8_t>(257 * 2, 1);
    EXPECT_THROW((RangeMaskView<std::uint8_t, std::uint8_t>{classes.begin(), classes.end(), std::uint8_t{2}}),
                 std::invalid_argument);

    const auto rows_127 = std::vector<float>(127 * 2, 1.0f);
    const auto view     = RangeImageView<float, std::uint8_t>{rows_127.begin(), rows_127.end(), std::uint8_t{2}};
    EXPECT_EQ(view.n_rows(), 127u);
    EXPECT_EQ(view.n_pixels(), 254u);
}

TEST(RangeImageTest, MaskViewKeepsTheClassIds) {
    const auto mask = std::vector<std::uint8_t>{0, 1, 2, 0, 3, 1};
    const auto view = ffcl::datastruct::make_range_mask_view(mask.begin(), mask.end(), std::size_t{3});

    EXPECT_EQ(view.n_rows(), 2u);
    EXPECT_EQ(view.n_columns(), 3u);
    EXPECT_FALSE(view.is_masked(0));
    EXPECT_TRUE(view.is_masked(1));
    EXPECT_EQ(view.class_of(2), 2);
    EXPECT_EQ(view.class_of(4), 3);
}

TEST(RangeImageTest, IteratorsAndValuesCoverTheBuffer) {
    const auto data = std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const auto view = RangeImageView<float>{data.begin(), data.end(), std::size_t{3}};

    EXPECT_EQ(std::distance(view.begin(), view.end()), 6);
    EXPECT_FLOAT_EQ(view.raw(4), 5.0f);
    EXPECT_FLOAT_EQ(view.value(1, 1), 5.0f);
    EXPECT_DOUBLE_EQ(view.metres(4), 5.0);
}

TEST(RangeImageTest, IsValidValueMatchesTheView) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();

    EXPECT_TRUE(RangeImageView<float>::is_valid_value(1.0f));
    EXPECT_FALSE(RangeImageView<float>::is_valid_value(0.0f));
    EXPECT_FALSE(RangeImageView<float>::is_valid_value(-1.0f));
    EXPECT_FALSE(RangeImageView<float>::is_valid_value(nan));
    EXPECT_FALSE(RangeImageView<float>::is_valid_value(inf));
    EXPECT_FALSE(RangeImageView<float>::is_valid_value(-inf));

    EXPECT_TRUE(RangeImageView<std::uint16_t>::is_valid_value(1));
    EXPECT_FALSE(RangeImageView<std::uint16_t>::is_valid_value(0));
}

}  // namespace
