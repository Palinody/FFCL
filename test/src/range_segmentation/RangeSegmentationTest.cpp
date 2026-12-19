#include <gtest/gtest.h>

#include "ffcl/datastruct/range_image/PinholeGeometry.hpp"
#include "ffcl/datastruct/range_image/PixelStencil.hpp"
#include "ffcl/datastruct/range_image/RangeImage.hpp"
#include "ffcl/datastruct/range_image/SensorGeometry.hpp"
#include "ffcl/range_segmentation/RangeSegmentation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

// Allocation failure on demand: this binary's operator new throws std::bad_alloc for a request above
// `allocation_limit`, which is the largest size_t (never) except inside the one test that lowers it. The array
// forms forward to these, and every form allocates with malloc and frees with free, so no allocation crosses
// into the sanitizer's own operator new.
//
// ThreadSanitizer defines the replaceable operators itself in its static runtime, so a second definition does not
// link: under it the replacement is left out and the one test that needs it is skipped. Some g++ builds see `free`
// on what they take for the result of the library's operator new (-Wmismatched-new-delete) once a new or delete
// is inlined into its caller; here both sides are this file's, so they are kept out of line.
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define FFCL_TEST_THREAD_SANITIZER 1
#endif
#endif
#if defined(__SANITIZE_THREAD__)
#define FFCL_TEST_THREAD_SANITIZER 1
#endif

#if !defined(FFCL_TEST_THREAD_SANITIZER)

namespace {

std::size_t allocation_limit = std::numeric_limits<std::size_t>::max();

}  // namespace

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
void* operator new(std::size_t size) {
    if (size <= allocation_limit) {
        if (void* memory_ptr = std::malloc(size == 0 ? 1 : size)) {
            return memory_ptr;
        }
    }
    throw std::bad_alloc();
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    return size <= allocation_limit ? std::malloc(size == 0 ? 1 : size) : nullptr;
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
void* operator new[](std::size_t size) {
    return operator new(size);
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
void* operator new[](std::size_t size, const std::nothrow_t& tag) noexcept {
    return operator new(size, tag);
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
void operator delete(void* memory_ptr) noexcept {
    std::free(memory_ptr);
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
void operator delete(void* memory_ptr, std::size_t) noexcept {
    std::free(memory_ptr);
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
void operator delete(void* memory_ptr, const std::nothrow_t&) noexcept {
    std::free(memory_ptr);
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
void operator delete[](void* memory_ptr) noexcept {
    std::free(memory_ptr);
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
void operator delete[](void* memory_ptr, std::size_t) noexcept {
    std::free(memory_ptr);
}

#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline]]
#endif
void operator delete[](void* memory_ptr, const std::nothrow_t&) noexcept {
    std::free(memory_ptr);
}

#endif  // !FFCL_TEST_THREAD_SANITIZER

namespace {

using ffcl::PinholeRangeSegmentation;
using ffcl::RangeSegmentation;
using ffcl::datastruct::kPi;
using ffcl::datastruct::PinholeGeometry;
using ffcl::datastruct::PixelStencil;
using ffcl::datastruct::RangeImageView;
using ffcl::datastruct::RangeMaskView;
using ffcl::datastruct::SensorGeometry;

constexpr double kDegree = kPi / 180.0;

auto count_clusters(const std::vector<std::uint32_t>& labels) -> std::uint32_t {
    return labels.empty() ? 0u : *std::max_element(labels.begin(), labels.end());
}

// ---------------------------------------------------------------------------------------------------------------
// An independent reference: every neighbouring pair of the stencil, beta computed with atan2 in double precision
// exactly as written in the papers, a union-find over the linked pairs, the size filter, and the labels numbered
// by the first pixel of each kept component.
// ---------------------------------------------------------------------------------------------------------------

struct ReferenceInput {
    std::vector<double>       ranges;
    std::vector<char>         used;
    std::vector<std::uint8_t> classes;  // empty: no class constraint
    std::size_t               n_rows;
    std::size_t               n_columns;
    bool                      wraps;
};

template <typename Geometry>
auto reference_labels(const ReferenceInput& input,
                      const Geometry&       geometry,
                      double                theta,
                      const PixelStencil&   stencil,
                      std::size_t           min_size,
                      std::size_t           max_size) -> std::vector<std::uint32_t> {
    const auto n      = input.n_rows * input.n_columns;
    auto       parent = std::vector<std::size_t>(n);
    std::iota(parent.begin(), parent.end(), std::size_t{0});
    const auto find = [&](std::size_t x) {
        while (parent[x] != x) {
            x = parent[x] = parent[parent[x]];
        }
        return x;
    };

    for (std::size_t row = 0; row < input.n_rows; ++row) {
        for (std::size_t column = 0; column < input.n_columns; ++column) {
            const auto pixel = row * input.n_columns + column;
            if (!input.used[pixel]) {
                continue;
            }
            for (std::size_t index = 0; index < stencil.n_forward_offsets(); ++index) {
                const auto offset    = stencil.forward_offset(index);
                const auto other_row = static_cast<std::ptrdiff_t>(row) + offset.row;
                auto       other_col = static_cast<std::ptrdiff_t>(column) + offset.column;
                if (other_row < 0 || other_row >= static_cast<std::ptrdiff_t>(input.n_rows)) {
                    continue;
                }
                if (other_col < 0 || other_col >= static_cast<std::ptrdiff_t>(input.n_columns)) {
                    if (!input.wraps) {
                        continue;
                    }
                    other_col = (other_col + static_cast<std::ptrdiff_t>(input.n_columns)) %
                                static_cast<std::ptrdiff_t>(input.n_columns);
                }
                const auto other =
                    static_cast<std::size_t>(other_row) * input.n_columns + static_cast<std::size_t>(other_col);
                if (!input.used[other]) {
                    continue;
                }
                if (!input.classes.empty() && input.classes[pixel] != input.classes[other]) {
                    continue;
                }
                const auto left  = geometry.ray(static_cast<std::ptrdiff_t>(row), static_cast<std::ptrdiff_t>(column));
                const auto right = geometry.ray(other_row, other_col);
                const auto dot   = std::clamp(left[0] * right[0] + left[1] * right[1] + left[2] * right[2], -1.0, 1.0);
                const auto cross_x = left[1] * right[2] - left[2] * right[1];
                const auto cross_y = left[2] * right[0] - left[0] * right[2];
                const auto cross_z = left[0] * right[1] - left[1] * right[0];
                const auto alpha =
                    std::atan2(std::sqrt(cross_x * cross_x + cross_y * cross_y + cross_z * cross_z), dot);
                const auto d1   = std::max(input.ranges[pixel], input.ranges[other]);
                const auto d2   = std::min(input.ranges[pixel], input.ranges[other]);
                const auto beta = std::atan2(d2 * std::sin(alpha), d1 - d2 * std::cos(alpha));
                if (beta > theta) {
                    parent[find(pixel)] = find(other);
                }
            }
        }
    }

    auto size = std::vector<std::size_t>(n, 0);
    for (std::size_t pixel = 0; pixel < n; ++pixel) {
        if (input.used[pixel]) {
            ++size[find(pixel)];
        }
    }
    auto labels   = std::vector<std::uint32_t>(n, 0);
    auto of_root  = std::vector<std::uint32_t>(n, 0);
    auto n_labels = std::uint32_t{0};
    for (std::size_t pixel = 0; pixel < n; ++pixel) {
        if (!input.used[pixel]) {
            continue;
        }
        const auto root = find(pixel);
        if (size[root] < min_size || size[root] > max_size) {
            continue;
        }
        if (of_root[root] == 0) {
            of_root[root] = ++n_labels;
        }
        labels[pixel] = of_root[root];
    }
    return labels;
}

// A scene of rectangles at random ranges over a far background, with gradients, noise and holes.
auto random_ranges(std::size_t n_rows, std::size_t n_columns, std::mt19937& rng) -> std::vector<float> {
    auto uniform = std::uniform_real_distribution<double>(0.0, 1.0);
    auto ranges  = std::vector<float>(n_rows * n_columns, 12.0f);
    for (int box = 0; box < 6; ++box) {
        const auto r0    = static_cast<std::size_t>(uniform(rng) * n_rows);
        const auto c0    = static_cast<std::size_t>(uniform(rng) * n_columns);
        const auto r1    = std::min(n_rows, r0 + 2 + static_cast<std::size_t>(uniform(rng) * n_rows / 2));
        const auto c1    = std::min(n_columns, c0 + 2 + static_cast<std::size_t>(uniform(rng) * n_columns / 2));
        const auto z0    = 1.0 + 8.0 * uniform(rng);
        const auto slope = (uniform(rng) - 0.5) * 0.05;
        for (auto row = r0; row < r1; ++row) {
            for (auto column = c0; column < c1; ++column) {
                ranges[row * n_columns + column] = static_cast<float>(z0 + slope * double(column - c0));
            }
        }
    }
    for (auto& value : ranges) {
        value += static_cast<float>((uniform(rng) - 0.5) * 0.004);
        if (uniform(rng) < 0.03) {
            value = std::numeric_limits<float>::quiet_NaN();
        }
        if (uniform(rng) < 0.01) {
            value = 0.0f;
        }
    }
    return ranges;
}

// A VLP-16-like set of elevations, sorted from top to bottom with uneven gaps.
auto uneven_elevations() -> std::vector<double> {
    return {15.0 * kDegree,
            13.0 * kDegree,
            10.0 * kDegree,
            7.0 * kDegree,
            4.0 * kDegree,
            1.0 * kDegree,
            -2.0 * kDegree,
            -5.0 * kDegree,
            -8.0 * kDegree,
            -11.0 * kDegree,
            -13.0 * kDegree,
            -15.0 * kDegree,
            -17.0 * kDegree,
            -19.0 * kDegree,
            -21.0 * kDegree,
            -23.0 * kDegree};
}

// A plane through the sensor's vertical axis, tilted by `incidence` around it, so azimuthal neighbours see the
// surface at that angle.
auto tilted_plane(const SensorGeometry& geometry, double incidence, double offset) -> std::vector<float> {
    auto         ranges    = std::vector<float>(geometry.n_pixels());
    const double normal[3] = {std::sin(incidence), std::cos(incidence), 0.0};
    for (std::size_t row = 0; row < geometry.n_rows(); ++row) {
        for (std::size_t column = 0; column < geometry.n_columns(); ++column) {
            const auto   ray = geometry.ray(static_cast<std::ptrdiff_t>(row), static_cast<std::ptrdiff_t>(column));
            const double dot = ray[0] * normal[0] + ray[1] * normal[1] + ray[2] * normal[2];
            ranges[row * geometry.n_columns() + column] = static_cast<float>(offset / dot);
        }
    }
    return ranges;
}

// ---------------------------------------------------------------------------------------------------------------
// Behaviour
// ---------------------------------------------------------------------------------------------------------------

TEST(RangeSegmentationTest, TwoSurfacesAtDifferentRangesAreTwoClusters) {
    const auto geometry = SensorGeometry{10.0 * kDegree, 20.0 * kDegree, 1.0 * kDegree};
    auto       ranges   = std::vector<float>(geometry.n_pixels());
    for (std::size_t row = 0; row < geometry.n_rows(); ++row) {
        for (std::size_t column = 0; column < geometry.n_columns(); ++column) {
            ranges[row * geometry.n_columns() + column] = column < geometry.n_columns() / 2 ? 2.0f : 4.0f;
        }
    }

    const auto view = ffcl::datastruct::make_range_image_view(ranges.begin(), ranges.end(), geometry.n_columns());
    const auto segmentation = RangeSegmentation<float>{geometry};
    const auto labels       = segmentation.predict(view);

    EXPECT_EQ(count_clusters(labels), 2u);
    EXPECT_EQ(labels.front(), 1u);
    EXPECT_EQ(labels.back(), 2u);
}

TEST(RangeSegmentationTest, ASlantedSurfaceHoldsUntilItGrazes) {
    // beta is the angle between the ray and the surface: a plane seen at 30 degrees holds together, one seen at
    // 2 degrees falls apart at theta = 10 degrees, one column per cluster.
    const auto geometry     = SensorGeometry{10.0 * kDegree, 6.0 * kDegree, 1.0 * kDegree};
    const auto segmentation = RangeSegmentation<float>{geometry};

    const auto facing  = tilted_plane(geometry, 30.0 * kDegree, 3.0);
    const auto grazing = tilted_plane(geometry, 2.0 * kDegree, 3.0);

    EXPECT_EQ(count_clusters(segmentation.predict(
                  ffcl::datastruct::make_range_image_view(facing.begin(), facing.end(), geometry.n_columns()))),
              1u);
    EXPECT_EQ(count_clusters(segmentation.predict(
                  ffcl::datastruct::make_range_image_view(grazing.begin(), grazing.end(), geometry.n_columns()))),
              geometry.n_columns());
}

// The per-component scratch (the component sizes and the label of each component) is a member now, cleared and
// reused between frames instead of allocated per call. Reusing one object over frames with fewer, then more,
// components has to give exactly the labels a fresh object gives for each of them.
TEST(RangeSegmentationTest, ReusedObjectMatchesAFreshOneAcrossComponentCounts) {
    const auto geometry = SensorGeometry{10.0 * kDegree, 20.0 * kDegree, 1.0 * kDegree};

    auto frames = std::vector<std::vector<float>>{};
    // one cluster
    frames.emplace_back(geometry.n_pixels(), 3.0f);
    // one cluster per column: the most components this geometry can produce
    {
        auto columns = std::vector<float>(geometry.n_pixels());
        for (std::size_t row = 0; row < geometry.n_rows(); ++row) {
            for (std::size_t column = 0; column < geometry.n_columns(); ++column) {
                columns[row * geometry.n_columns() + column] = column % 2 == 0 ? 2.0f : 6.0f;
            }
        }
        frames.push_back(std::move(columns));
    }
    // one cluster again, so the scratch has to shrink as well as grow
    frames.emplace_back(geometry.n_pixels(), 5.0f);
    // and a frame with no measurement at all, which has no component
    frames.emplace_back(geometry.n_pixels(), 0.0f);

    auto reused = RangeSegmentation<float>{geometry};
    for (std::size_t frame_index = 0; frame_index < frames.size(); ++frame_index) {
        const auto view     = ffcl::datastruct::make_range_image_view(frames[frame_index].begin(),
                                                                      frames[frame_index].end(),
                                                                      geometry.n_columns());
        const auto expected = RangeSegmentation<float>{geometry}.predict(view);
        EXPECT_EQ(reused.predict(view), expected) << "frame " << frame_index;

        // the caller-buffer overload shares the same passes
        auto labels = std::vector<std::uint32_t>(geometry.n_pixels(), 99u);
        reused.predict(view, std::span<std::uint32_t>(labels));
        EXPECT_EQ(labels, expected) << "frame " << frame_index;
    }
}

TEST(RangeSegmentationTest, QuantizedMillimetresGiveTheSameLabelsAsMetres) {
    std::mt19937 rng{7};
    const auto   geometry    = SensorGeometry{20.0 * kDegree, 30.0 * kDegree, 1.0 * kDegree};
    auto         metres      = random_ranges(geometry.n_rows(), geometry.n_columns(), rng);
    auto         millimetres = std::vector<std::uint16_t>(metres.size());
    for (std::size_t index = 0; index < metres.size(); ++index) {
        const bool valid   = RangeImageView<float>::is_valid_value(metres[index]);
        millimetres[index] = valid ? static_cast<std::uint16_t>(std::lround(metres[index] * 1000.0f)) : 0;
        // the same quantized values in metres, so both runs see identical ranges
        metres[index] = millimetres[index] == 0 ? 0.0f : static_cast<float>(millimetres[index]) * 0.001f;
    }

    const auto from_metres = RangeSegmentation<float>{geometry}.predict(
        ffcl::datastruct::make_range_image_view(metres.begin(), metres.end(), geometry.n_columns()));
    const auto from_millimetres = RangeSegmentation<std::uint16_t>{geometry}.predict(
        ffcl::datastruct::make_range_image_view(millimetres.begin(), millimetres.end(), geometry.n_columns(), 0.001));
    EXPECT_EQ(from_metres, from_millimetres);
}

TEST(RangeSegmentationTest, MaskSelectsPixelsAndSeparatesClasses) {
    const auto geometry = SensorGeometry{8.0 * kDegree, 12.0 * kDegree, 1.0 * kDegree};
    const auto ranges   = std::vector<float>(geometry.n_pixels(), 3.0f);
    auto       mask     = std::vector<std::uint8_t>(geometry.n_pixels(), 0);
    for (std::size_t row = 2; row < 6; ++row) {
        for (std::size_t column = 2; column < 10; ++column) {
            mask[row * geometry.n_columns() + column] = column < 6 ? 1 : 2;
        }
    }

    const auto image  = ffcl::datastruct::make_range_image_view(ranges.begin(), ranges.end(), geometry.n_columns());
    const auto masked = ffcl::datastruct::make_range_mask_view(mask.begin(), mask.end(), geometry.n_columns());
    auto       segmentation = RangeSegmentation<float>{geometry};

    EXPECT_EQ(count_clusters(segmentation.predict(image)), 1u);

    const auto by_class = segmentation.predict(image, masked);
    EXPECT_EQ(count_clusters(by_class), 2u);
    for (std::size_t pixel = 0; pixel < mask.size(); ++pixel) {
        EXPECT_EQ(by_class[pixel] == 0, mask[pixel] == 0);
    }

    segmentation.set_options(RangeSegmentation<float>::Options{}.same_class_only(false));
    EXPECT_EQ(count_clusters(segmentation.predict(image, masked)), 1u);
}

TEST(RangeSegmentationTest, SizeLimitsLeaveClustersUnlabelled) {
    const auto geometry = SensorGeometry{6.0 * kDegree, 10.0 * kDegree, 1.0 * kDegree};
    auto       ranges   = std::vector<float>(geometry.n_pixels(), 5.0f);
    const auto isolated = std::size_t{2} * geometry.n_columns() + 3;
    ranges[isolated]    = 1.0f;

    const auto image = ffcl::datastruct::make_range_image_view(ranges.begin(), ranges.end(), geometry.n_columns());

    auto segmentation = RangeSegmentation<float>{geometry, RangeSegmentation<float>::Options{}.min_cluster_size(2)};
    const auto labels = segmentation.predict(image);
    EXPECT_EQ(labels[isolated], 0u);
    EXPECT_EQ(count_clusters(labels), 1u);

    segmentation.set_options(RangeSegmentation<float>::Options{}.max_cluster_size(10));
    const auto small_only = segmentation.predict(image);
    EXPECT_EQ(count_clusters(small_only), 1u);
    EXPECT_EQ(small_only[isolated], 1u);
}

TEST(RangeSegmentationTest, RangeLimitsFilterPixels) {
    const auto geometry = SensorGeometry{4.0 * kDegree, 6.0 * kDegree, 1.0 * kDegree};
    auto       ranges   = std::vector<float>(geometry.n_pixels(), 5.0f);
    ranges.front()      = 1.0f;

    const auto image = ffcl::datastruct::make_range_image_view(ranges.begin(), ranges.end(), geometry.n_columns());
    auto       segmentation = RangeSegmentation<float>{geometry};

    // the near pixel is its own cluster until the limit removes it
    EXPECT_EQ(count_clusters(segmentation.predict(image)), 2u);
    segmentation.set_options(RangeSegmentation<float>::Options{}.range_limits(2.0, 10.0));
    const auto filtered = segmentation.predict(image);
    EXPECT_EQ(filtered.front(), 0u);
    EXPECT_EQ(count_clusters(filtered), 1u);

    // everything outside the limits is unlabelled
    segmentation.set_options(RangeSegmentation<float>::Options{}.range_limits(6.0, 10.0));
    EXPECT_EQ(count_clusters(segmentation.predict(image)), 0u);
}

TEST(RangeSegmentationTest, QuantizedRangeLimitsKeepAValueOnTheLimit) {
    // a quantized value on a limit is kept at either end, although the limit divided by the scale is not a
    // whole number in double precision (4.001 / 0.001 is 4001.0000000000005, 5.1 / 0.001 is 5099.9999999999991)
    // and neither is the value multiplied by it (5100 * 0.001 is 5.1000000000000005, above 5.1)
    const auto geometry     = PinholeGeometry{{100.0, 100.0, 1.0, 0.0}, 1, 3, PinholeGeometry::Measure::range};
    auto       segmentation = PinholeRangeSegmentation<std::uint16_t>{geometry};
    using Options           = PinholeRangeSegmentation<std::uint16_t>::Options;

    const auto at_minimum = std::vector<std::uint16_t>{4001, 4001, 4001};
    segmentation.set_options(Options{}.range_limits(4.001, 5.0));
    EXPECT_EQ(
        segmentation.predict(ffcl::datastruct::make_range_image_view(at_minimum.begin(), at_minimum.end(), 3, 0.001)),
        (std::vector<std::uint32_t>{1, 1, 1}));
    const auto at_maximum = std::vector<std::uint16_t>{5100, 5100, 5100};
    segmentation.set_options(Options{}.range_limits(0.3, 5.1));
    EXPECT_EQ(
        segmentation.predict(ffcl::datastruct::make_range_image_view(at_maximum.begin(), at_maximum.end(), 3, 0.001)),
        (std::vector<std::uint32_t>{1, 1, 1}));

    // every millimetre value, with the limit written as a decimal number of metres: as a minimum, the value on
    // the limit and the one above are kept, the one below is not; as a maximum, the value on the limit and the
    // one below are kept, the one above is not
    auto values = std::vector<std::uint16_t>(3);
    for (std::uint32_t millimetres = 2; millimetres < 65535; ++millimetres) {
        char decimal[16];
        std::snprintf(decimal, sizeof(decimal), "%u.%03u", millimetres / 1000, millimetres % 1000);
        const double limit = std::strtod(decimal, nullptr);
        values             = {static_cast<std::uint16_t>(millimetres - 1),
                              static_cast<std::uint16_t>(millimetres),
                              static_cast<std::uint16_t>(millimetres + 1)};
        const auto view    = ffcl::datastruct::make_range_image_view(values.begin(), values.end(), 3, 0.001);

        segmentation.set_options(Options{}.range_limits(limit, 100.0));
        const auto above = segmentation.predict(view);
        ASSERT_TRUE(above[0] == 0 && above[1] != 0 && above[2] != 0) << decimal << " m";

        segmentation.set_options(Options{}.range_limits(0.0, limit));
        const auto below = segmentation.predict(view);
        ASSERT_TRUE(below[0] != 0 && below[1] != 0 && below[2] == 0) << decimal << " m";
    }
}

TEST(RangeSegmentationTest, UnevenRingsSegmentASyntheticScan) {
    // 16 unevenly spaced rings: two surfaces at different ranges are still two clusters
    const auto geometry = SensorGeometry{uneven_elevations(), 360.0 * kDegree, 2.0 * kDegree};
    auto       ranges   = std::vector<float>(geometry.n_pixels());
    for (std::size_t row = 0; row < geometry.n_rows(); ++row) {
        for (std::size_t column = 0; column < geometry.n_columns(); ++column) {
            ranges[row * geometry.n_columns() + column] = column < geometry.n_columns() / 2 ? 2.0f : 4.0f;
        }
    }

    const auto view   = ffcl::datastruct::make_range_image_view(ranges.begin(), ranges.end(), geometry.n_columns());
    const auto labels = RangeSegmentation<float>{geometry}.predict(view);

    EXPECT_EQ(count_clusters(labels), 2u);
    EXPECT_EQ(labels.front(), 1u);
    EXPECT_EQ(labels.back(), 2u);
}

TEST(RangeSegmentationTest, UnevenRingsMatchTheReference) {
    std::mt19937 rng{23};
    const auto   geometry  = SensorGeometry{uneven_elevations(), 360.0 * kDegree, 2.0 * kDegree};
    const auto   n_rows    = geometry.n_rows();
    const auto   n_columns = geometry.n_columns();

    for (int trial = 0; trial < 10; ++trial) {
        const auto   ranges = random_ranges(n_rows, n_columns, rng);
        const double theta  = (4.0 + 2.0 * trial) * kDegree;
        const auto stencil  = trial % 2 ? PixelStencil::eight_connected(1 + trial % 2) : PixelStencil::four_connected();

        auto segmentation =
            RangeSegmentation<float>{geometry,
                                     RangeSegmentation<float>::Options{}.angle_threshold(theta).stencil(stencil)};
        const auto image = ffcl::datastruct::make_range_image_view(ranges.begin(), ranges.end(), n_columns);

        auto input = ReferenceInput{std::vector<double>(ranges.size()),
                                    std::vector<char>(ranges.size()),
                                    {},
                                    n_rows,
                                    n_columns,
                                    true};
        for (std::size_t pixel = 0; pixel < ranges.size(); ++pixel) {
            input.used[pixel]   = image.is_valid(static_cast<std::uint32_t>(pixel));
            input.ranges[pixel] = static_cast<double>(ranges[pixel]);
        }
        EXPECT_EQ(segmentation.predict(image),
                  reference_labels(input, geometry, theta, stencil, 1, std::numeric_limits<std::size_t>::max()))
            << "trial " << trial;
    }
}

TEST(RangeSegmentationTest, ASingleRingIsSegmented) {
    // a two-dimensional scan: one row, so only the horizontal pairs of the stencil exist
    const auto geometry = SensorGeometry{0.1 * kDegree, 10.0 * kDegree, 1.0 * kDegree};
    ASSERT_EQ(geometry.n_rows(), 1u);

    auto ranges = std::vector<float>(geometry.n_pixels(), 2.0f);
    for (std::size_t column = geometry.n_columns() / 2; column < geometry.n_columns(); ++column) {
        ranges[column] = 4.0f;
    }

    const auto view   = ffcl::datastruct::make_range_image_view(ranges.begin(), ranges.end(), geometry.n_columns());
    const auto labels = RangeSegmentation<float>{geometry}.predict(view);

    EXPECT_EQ(count_clusters(labels), 2u);
    EXPECT_EQ(labels.front(), 1u);
    EXPECT_EQ(labels.back(), 2u);
}

TEST(RangeSegmentationTest, ASingleColumnIsSegmented) {
    // an N x 1 image: one column, so only the vertical pairs of the stencil exist
    const auto geometry = PinholeGeometry{{100.0, 100.0, 0.0, 2.5}, 6, 1, PinholeGeometry::Measure::range};
    const auto ranges   = std::vector<float>{2.0f, 2.0f, 2.0f, 4.0f, 4.0f, 4.0f};

    const auto image = ffcl::datastruct::make_range_image_view(ranges.begin(), ranges.end(), std::size_t{1});
    EXPECT_EQ(PinholeRangeSegmentation<float>{geometry}.predict(image), (std::vector<std::uint32_t>{1, 1, 1, 2, 2, 2}));
    // a reach beyond the only column changes nothing
    EXPECT_EQ(PinholeRangeSegmentation<float>(
                  geometry,
                  PinholeRangeSegmentation<float>::Options{}.stencil(PixelStencil::eight_connected(2)))
                  .predict(image),
              (std::vector<std::uint32_t>{1, 1, 1, 2, 2, 2}));
}

TEST(RangeSegmentationTest, SphericalScanJoinsAcrossTheSeam) {
    // an object spanning the last and the first columns of a full turn is one cluster
    const auto geometry = SensorGeometry::full_turn(4.0 * kDegree, 4.0 * kDegree);
    auto       ranges   = std::vector<float>(geometry.n_pixels(), 20.0f);
    for (std::size_t row = 0; row < geometry.n_rows(); ++row) {
        for (const std::size_t column : {88ul, 89ul, 0ul, 1ul}) {
            ranges[row * geometry.n_columns() + column] = 5.0f;
        }
    }

    const auto view   = ffcl::datastruct::make_range_image_view(ranges.begin(), ranges.end(), geometry.n_columns());
    const auto labels = RangeSegmentation<float>{geometry}.predict(view);

    EXPECT_EQ(count_clusters(labels), 2u);
    EXPECT_EQ(labels[0], labels[89]);
    EXPECT_NE(labels[0], labels[45]);
}

TEST(RangeSegmentationTest, CallerBufferGivesTheSameLabels) {
    std::mt19937 rng{13};
    const auto   geometry = SensorGeometry{20.0 * kDegree, 40.0 * kDegree, 1.0 * kDegree};
    const auto   ranges   = random_ranges(geometry.n_rows(), geometry.n_columns(), rng);
    auto         mask     = std::vector<std::uint8_t>(ranges.size());
    for (auto& value : mask) {
        value = static_cast<std::uint8_t>(rng() % 3);
    }
    const auto image  = ffcl::datastruct::make_range_image_view(ranges.begin(), ranges.end(), geometry.n_columns());
    const auto masked = ffcl::datastruct::make_range_mask_view(mask.begin(), mask.end(), geometry.n_columns());
    const auto segmentation = RangeSegmentation<float>{geometry};

    // a dirty buffer is overwritten entirely
    auto       buffer     = std::vector<std::uint32_t>(ranges.size(), 77u);
    const auto n_clusters = segmentation.predict(image, masked, std::span<std::uint32_t>(buffer));
    EXPECT_EQ(buffer, segmentation.predict(image, masked));
    EXPECT_EQ(n_clusters, count_clusters(buffer));
}

TEST(RangeSegmentationTest, SmallerIndexAndLabelTypesAgree) {
    std::mt19937 rng{17};
    const auto   geometry = SensorGeometry{8.0 * kDegree, 12.0 * kDegree, 1.0 * kDegree};
    const auto   ranges   = random_ranges(geometry.n_rows(), geometry.n_columns(), rng);

    const auto wide = RangeSegmentation<float, std::size_t, std::uint32_t>{geometry}.predict(
        ffcl::datastruct::make_range_image_view(ranges.begin(), ranges.end(), geometry.n_columns()));
    const auto narrow = RangeSegmentation<float, std::uint16_t, std::uint16_t>{geometry}.predict(
        ffcl::datastruct::make_range_image_view<std::uint16_t>(ranges.begin(),
                                                               ranges.end(),
                                                               static_cast<std::uint16_t>(geometry.n_columns())));

    ASSERT_EQ(wide.size(), narrow.size());
    for (std::size_t pixel = 0; pixel < wide.size(); ++pixel) {
        EXPECT_EQ(wide[pixel], narrow[pixel]);
    }
}

TEST(RangeSegmentationTest, AnEmptyMaskLeavesEverythingUnlabelled) {
    const auto geometry = SensorGeometry{4.0 * kDegree, 6.0 * kDegree, 1.0 * kDegree};
    const auto ranges   = std::vector<float>(geometry.n_pixels(), 3.0f);
    const auto mask     = std::vector<std::uint8_t>(geometry.n_pixels(), 0);

    const auto labels = RangeSegmentation<float>{geometry}.predict(
        ffcl::datastruct::make_range_image_view(ranges.begin(), ranges.end(), geometry.n_columns()),
        ffcl::datastruct::make_range_mask_view(mask.begin(), mask.end(), geometry.n_columns()));
    EXPECT_EQ(count_clusters(labels), 0u);
}

TEST(RangeSegmentationTest, AnAngleThresholdSetOnTheFieldActsAsTheSetter) {
    // two rays about 0.01 rad apart at 1 m and 1.02 m: beta is about 26 degrees, so they link at a threshold of
    // 1 degree; with the sine of the default 10 degrees left in the options, the ratio sin(alpha + theta) /
    // sin(theta) falls below 1 and nothing links
    const auto geometry = PinholeGeometry{{100.0, 100.0, 0.5, 0.0}, 1, 2, PinholeGeometry::Measure::range};
    const auto ranges   = std::vector<float>{1.0f, 1.02f};
    const auto image    = ffcl::datastruct::make_range_image_view(ranges.begin(), ranges.end(), std::size_t{2});
    using Segmentation  = PinholeRangeSegmentation<float>;

    const auto through_setter = Segmentation{geometry, Segmentation::Options{}.angle_threshold(1.0 * kDegree)};
    ASSERT_EQ(through_setter.predict(image), (std::vector<std::uint32_t>{1, 1}));

    auto on_the_field             = Segmentation::Options{};
    on_the_field.angle_threshold_ = 1.0 * kDegree;
    const auto constructed        = Segmentation{geometry, on_the_field};
    EXPECT_EQ(constructed.predict(image), through_setter.predict(image));
    EXPECT_DOUBLE_EQ(constructed.options().sin_angle_threshold_, std::sin(1.0 * kDegree));

    auto reconfigured = Segmentation{geometry};
    reconfigured.set_options(on_the_field);
    EXPECT_EQ(reconfigured.predict(image), through_setter.predict(image));
    EXPECT_DOUBLE_EQ(reconfigured.options().sin_angle_threshold_, std::sin(1.0 * kDegree));
}

TEST(RangeSegmentationTest, RejectsAGridThatDoesNotFitTheIndexType) {
    // 20 x 20 pixels do not fit a 8-bit index
    const auto geometry = SensorGeometry{19.0 * kDegree, 19.0 * kDegree, 1.0 * kDegree};
    EXPECT_THROW((RangeSegmentation<float, std::uint8_t>{geometry}), std::invalid_argument);
}

TEST(RangeSegmentationTest, RejectsMismatchedSizesAndBadOptions) {
    const auto ranges       = std::vector<float>(12, 1.0f);
    auto       segmentation = RangeSegmentation<float>{SensorGeometry{3.0 * kDegree, 4.0 * kDegree, 1.0 * kDegree}};

    EXPECT_THROW(
        segmentation.predict(ffcl::datastruct::make_range_image_view(ranges.begin(), ranges.end(), std::size_t{3})),
        std::invalid_argument);

    const auto mask = std::vector<std::uint8_t>(12, 1);
    EXPECT_THROW(
        segmentation.predict(ffcl::datastruct::make_range_image_view(ranges.begin(), ranges.end(), std::size_t{4}),
                             ffcl::datastruct::make_range_mask_view(mask.begin(), mask.end(), std::size_t{3})),
        std::invalid_argument);

    using Options = RangeSegmentation<float>::Options;
    EXPECT_THROW(segmentation.set_options(Options{}.angle_threshold(0.0)), std::invalid_argument);
    EXPECT_THROW(segmentation.set_options(Options{}.angle_threshold(0.5 * kPi)), std::invalid_argument);
    EXPECT_THROW(segmentation.set_options(Options{}.min_cluster_size(5).max_cluster_size(2)), std::invalid_argument);
    EXPECT_THROW(segmentation.set_options(Options{}.range_limits(-1.0, 2.0)), std::invalid_argument);
    EXPECT_THROW(segmentation.set_options(Options{}.range_limits(3.0, 2.0)), std::invalid_argument);
    // NaN options are rejected on the bits, so -Ofast cannot let them through
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(segmentation.set_options(Options{}.angle_threshold(nan)), std::invalid_argument);
    EXPECT_THROW(segmentation.set_options(Options{}.range_limits(nan, 2.0)), std::invalid_argument);
    EXPECT_THROW(segmentation.set_options(Options{}.range_limits(0.0, nan)), std::invalid_argument);
    // a reach of 3 reaches around 3 wrapped columns
    auto wrapped = RangeSegmentation<float>{SensorGeometry::full_turn(2.0 * kDegree, 120.0 * kDegree)};
    EXPECT_THROW(wrapped.set_options(Options{}.stencil(PixelStencil::four_connected(3))), std::invalid_argument);
    // a reach of 2 on a full turn of 4 columns reaches the opposite column from both sides
    auto full_turn = RangeSegmentation<float>{SensorGeometry::full_turn(2.0 * kDegree, 90.0 * kDegree)};
    EXPECT_THROW(full_turn.set_options(Options{}.stencil(PixelStencil::four_connected(2))), std::invalid_argument);

    // a label buffer of the wrong size: a short one would be overrun
    const auto full         = std::vector<float>(16, 1.0f);
    const auto image        = ffcl::datastruct::make_range_image_view(full.begin(), full.end(), std::size_t{4});
    auto       short_buffer = std::vector<std::uint32_t>(15);
    auto       long_buffer  = std::vector<std::uint32_t>(17);
    EXPECT_THROW(segmentation.predict(image, std::span<std::uint32_t>(short_buffer)), std::invalid_argument);
    EXPECT_THROW(segmentation.predict(image, std::span<std::uint32_t>(long_buffer)), std::invalid_argument);
    // the options are unchanged after a rejected set_options, so the segmentation still works
    EXPECT_NO_THROW(segmentation.predict(image));
}

// ---------------------------------------------------------------------------------------------------------------
// Against the reference
// ---------------------------------------------------------------------------------------------------------------

TEST(RangeSegmentationTest, MatchesTheReference) {
    std::mt19937 rng{11};
    const auto   geometry  = SensorGeometry{16.0 * kDegree, 60.0 * kDegree, 1.0 * kDegree};
    const auto   n_rows    = geometry.n_rows();
    const auto   n_columns = geometry.n_columns();

    for (int trial = 0; trial < 20; ++trial) {
        const auto ranges  = random_ranges(n_rows, n_columns, rng);
        auto       classes = std::vector<std::uint8_t>(ranges.size());
        for (auto& value : classes) {
            value = static_cast<std::uint8_t>(rng() % 3);
        }

        const double theta = (3.0 + 4.0 * (trial % 5)) * kDegree;
        const auto   stencil =
            trial % 2 ? PixelStencil::eight_connected(1 + trial % 3) : PixelStencil::four_connected(1 + trial % 2);
        const auto min_size = std::size_t(1 + trial % 4);
        const auto max_size = trial % 3 ? std::numeric_limits<std::size_t>::max() : std::size_t{200};

        auto       segmentation = RangeSegmentation<float>{geometry,
                                                           RangeSegmentation<float>::Options{}
                                                               .angle_threshold(theta)
                                                               .stencil(stencil)
                                                               .min_cluster_size(min_size)
                                                               .max_cluster_size(max_size)};
        const auto image        = ffcl::datastruct::make_range_image_view(ranges.begin(), ranges.end(), n_columns);

        auto input = ReferenceInput{std::vector<double>(ranges.size()),
                                    std::vector<char>(ranges.size()),
                                    {},
                                    n_rows,
                                    n_columns,
                                    geometry.wraps_columns()};
        for (std::size_t pixel = 0; pixel < ranges.size(); ++pixel) {
            input.used[pixel]   = image.is_valid(static_cast<std::uint32_t>(pixel));
            input.ranges[pixel] = static_cast<double>(ranges[pixel]);
        }
        EXPECT_EQ(segmentation.predict(image), reference_labels(input, geometry, theta, stencil, min_size, max_size))
            << "trial " << trial;

        // with a mask, classes kept apart
        for (std::size_t pixel = 0; pixel < ranges.size(); ++pixel) {
            if (classes[pixel] == 0) {
                input.used[pixel] = 0;
            }
        }
        input.classes = classes;
        EXPECT_EQ(
            segmentation.predict(image,
                                 ffcl::datastruct::make_range_mask_view(classes.begin(), classes.end(), n_columns)),
            reference_labels(input, geometry, theta, stencil, min_size, max_size))
            << "trial " << trial << " (mask)";
    }
}

TEST(RangeSegmentationTest, MatchesTheReferenceOnAFullTurn) {
    std::mt19937 rng{5};
    const auto   geometry  = SensorGeometry::full_turn(30.0 * kDegree, 2.0 * kDegree);
    const auto   n_rows    = geometry.n_rows();
    const auto   n_columns = geometry.n_columns();

    for (int trial = 0; trial < 10; ++trial) {
        const auto   ranges  = random_ranges(n_rows, n_columns, rng);
        const double theta   = (5.0 + 2.0 * trial) * kDegree;
        const auto   stencil = trial % 2 ? PixelStencil::eight_connected() : PixelStencil::four_connected();

        auto segmentation =
            RangeSegmentation<float>{geometry,
                                     RangeSegmentation<float>::Options{}.angle_threshold(theta).stencil(stencil)};
        const auto image = ffcl::datastruct::make_range_image_view(ranges.begin(), ranges.end(), n_columns);

        auto input = ReferenceInput{std::vector<double>(ranges.size()),
                                    std::vector<char>(ranges.size()),
                                    {},
                                    n_rows,
                                    n_columns,
                                    true};
        for (std::size_t pixel = 0; pixel < ranges.size(); ++pixel) {
            input.used[pixel]   = image.is_valid(static_cast<std::uint32_t>(pixel));
            input.ranges[pixel] = static_cast<double>(ranges[pixel]);
        }
        EXPECT_EQ(segmentation.predict(image),
                  reference_labels(input, geometry, theta, stencil, 1, std::numeric_limits<std::size_t>::max()))
            << "trial " << trial;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Pinhole cameras
// ---------------------------------------------------------------------------------------------------------------

// The reference input of a pinhole image: the ranges along the rays, from the depths and the exact factors.
auto pinhole_input(const std::vector<float>& values, const PinholeGeometry& geometry) -> ReferenceInput {
    const auto image = ffcl::datastruct::make_range_image_view(values.begin(), values.end(), geometry.n_columns());
    auto       input = ReferenceInput{std::vector<double>(values.size()),
                                      std::vector<char>(values.size()),
                                      {},
                                      geometry.n_rows(),
                                      geometry.n_columns(),
                                      false};
    for (std::size_t pixel = 0; pixel < values.size(); ++pixel) {
        const auto row      = static_cast<std::ptrdiff_t>(pixel / geometry.n_columns());
        const auto column   = static_cast<std::ptrdiff_t>(pixel % geometry.n_columns());
        input.used[pixel]   = image.is_valid(pixel);
        input.ranges[pixel] = static_cast<double>(values[pixel]) * geometry.radial_factor(row, column);
    }
    return input;
}

// A plane seen by a pinhole camera: the depth of every pixel on the plane {p : p . normal = offset}.
auto pinhole_plane(const PinholeGeometry& geometry, const std::array<double, 3>& normal, double offset)
    -> std::vector<float> {
    auto depths = std::vector<float>(geometry.n_pixels());
    for (std::size_t row = 0; row < geometry.n_rows(); ++row) {
        for (std::size_t column = 0; column < geometry.n_columns(); ++column) {
            const auto   ray   = geometry.ray(static_cast<std::ptrdiff_t>(row), static_cast<std::ptrdiff_t>(column));
            const double range = offset / (ray[0] * normal[0] + ray[1] * normal[1] + ray[2] * normal[2]);
            depths[row * geometry.n_columns() + column] = static_cast<float>(range * ray[2]);
        }
    }
    return depths;
}

TEST(RangeSegmentationTest, PinholeTwoWallsAreTwoClusters) {
    const auto geometry = PinholeGeometry{{500.0, 500.0, 20.0, 10.0}, 20, 40};
    auto       depths   = std::vector<float>(geometry.n_pixels());
    for (std::size_t pixel = 0; pixel < depths.size(); ++pixel) {
        depths[pixel] = pixel % geometry.n_columns() < geometry.n_columns() / 2 ? 2.0f : 4.0f;
    }
    const auto segmentation = PinholeRangeSegmentation<float>{geometry};
    const auto labels       = segmentation.predict(
        ffcl::datastruct::make_range_image_view(depths.begin(), depths.end(), geometry.n_columns()));

    EXPECT_EQ(count_clusters(labels), 2u);
    EXPECT_EQ(labels.front(), 1u);
    EXPECT_EQ(labels.back(), 2u);
}

TEST(RangeSegmentationTest, PinholeSlantedPlaneHoldsUntilItGrazes) {
    // a plane parallel to the image's y axis and seen at `incidence` from the optical axis: horizontal
    // neighbours see it at about that angle (a long focal length keeps the rays close to the axis)
    const auto geometry     = PinholeGeometry{{2000.0, 2000.0, 15.0, 5.0}, 10, 30};
    const auto segmentation = PinholeRangeSegmentation<float>{geometry};
    const auto plane        = [&](double incidence) {
        return pinhole_plane(geometry, {std::cos(incidence), 0.0, std::sin(incidence)}, 3.0 * std::sin(incidence));
    };
    const auto facing  = plane(30.0 * kDegree);
    const auto grazing = plane(2.0 * kDegree);

    EXPECT_EQ(count_clusters(segmentation.predict(
                  ffcl::datastruct::make_range_image_view(facing.begin(), facing.end(), geometry.n_columns()))),
              1u);
    EXPECT_EQ(count_clusters(segmentation.predict(
                  ffcl::datastruct::make_range_image_view(grazing.begin(), grazing.end(), geometry.n_columns()))),
              geometry.n_columns());
}

TEST(RangeSegmentationTest, PinholeAxialDepthIsTurnedIntoRange) {
    // A wall facing a wide-angle camera, at the same depth everywhere. Far off the axis the rays graze it
    // (11 degrees at the edges, 5 focal lengths off the axis), so with theta = 15 degrees the edges fall
    // apart. Read as ranges, the same values are a sphere around the camera, which never grazes.
    const auto intrinsics = PinholeGeometry::Intrinsics{4.0, 4.0, 20.0, 1.0};
    const auto depth      = PinholeGeometry{intrinsics, 3, 41};
    const auto range      = PinholeGeometry{intrinsics, 3, 41, PinholeGeometry::Measure::range};
    const auto values     = std::vector<float>(depth.n_pixels(), 2.0f);
    const auto image      = ffcl::datastruct::make_range_image_view(values.begin(), values.end(), depth.n_columns());
    const auto options    = PinholeRangeSegmentation<float>::Options{}.angle_threshold(15.0 * kDegree);

    const auto from_depth = PinholeRangeSegmentation<float>{depth, options}.predict(image);
    EXPECT_GT(count_clusters(from_depth), 1u);
    EXPECT_EQ(from_depth[20], from_depth[19]);  // the centre holds
    EXPECT_NE(from_depth[0], from_depth[1]);    // the edge does not
    EXPECT_EQ(from_depth,
              reference_labels(pinhole_input(values, depth),
                               depth,
                               15.0 * kDegree,
                               PixelStencil::four_connected(),
                               1,
                               std::numeric_limits<std::size_t>::max()));

    EXPECT_EQ(count_clusters(PinholeRangeSegmentation<float>{range, options}.predict(image)), 1u);
}

TEST(RangeSegmentationTest, PinholeRangeLimitsApplyToTheDepth) {
    // 2 m deep, but 2.5 m along the ray at the edge of this camera: the limits compare the depth
    const auto geometry = PinholeGeometry{{4.0, 4.0, 1.0, 0.0}, 1, 3};
    const auto values   = std::vector<float>(3, 2.0f);
    const auto image    = ffcl::datastruct::make_range_image_view(values.begin(), values.end(), geometry.n_columns());
    auto       segmentation = PinholeRangeSegmentation<float>{geometry};

    segmentation.set_options(PinholeRangeSegmentation<float>::Options{}.range_limits(1.9, 2.1));
    EXPECT_EQ(segmentation.predict(image), (std::vector<std::uint32_t>{1, 1, 1}));
    segmentation.set_options(PinholeRangeSegmentation<float>::Options{}.range_limits(2.2, 3.0));
    EXPECT_EQ(segmentation.predict(image), (std::vector<std::uint32_t>{0, 0, 0}));
}

TEST(RangeSegmentationTest, PinholeQuantizedMillimetresGiveTheSameLabelsAsMetres) {
    std::mt19937 rng{17};
    const auto   geometry    = PinholeGeometry{{300.0, 320.0, 22.0, 14.0}, 30, 50};
    auto         metres      = random_ranges(geometry.n_rows(), geometry.n_columns(), rng);
    auto         millimetres = std::vector<std::uint16_t>(metres.size());
    for (std::size_t pixel = 0; pixel < metres.size(); ++pixel) {
        const bool valid   = RangeImageView<float>::is_valid_value(metres[pixel]);
        millimetres[pixel] = valid ? static_cast<std::uint16_t>(std::lround(metres[pixel] * 1000.0f)) : 0;
        metres[pixel]      = static_cast<float>(millimetres[pixel]) * 0.001f;
    }
    const auto from_metres = PinholeRangeSegmentation<float>{geometry}.predict(
        ffcl::datastruct::make_range_image_view(metres.begin(), metres.end(), geometry.n_columns()));
    const auto from_millimetres = PinholeRangeSegmentation<std::uint16_t>{geometry}.predict(
        ffcl::datastruct::make_range_image_view(millimetres.begin(), millimetres.end(), geometry.n_columns(), 0.001));
    EXPECT_EQ(from_metres, from_millimetres);
}

TEST(RangeSegmentationTest, PinholeKeepsItsFactorsAcrossSetOptions) {
    std::mt19937 rng{19};
    const auto   geometry = PinholeGeometry{{40.0, 40.0, 25.0, 15.0}, 30, 50};
    const auto   depths   = random_ranges(geometry.n_rows(), geometry.n_columns(), rng);
    const auto   image    = ffcl::datastruct::make_range_image_view(depths.begin(), depths.end(), geometry.n_columns());
    const auto   options  = PinholeRangeSegmentation<float>::Options{}
                                .angle_threshold(6.0 * kDegree)
                                .stencil(PixelStencil::eight_connected());

    auto reused = PinholeRangeSegmentation<float>{geometry};
    reused.set_options(options);
    EXPECT_EQ(reused.predict(image), (PinholeRangeSegmentation<float>{geometry, options}.predict(image)));
}

// A set_options that throws leaves the segmentation as it was (strong exception guarantee): its new stencil is
// never paired with the old link table, which the merge pass would read past.
TEST(RangeSegmentationTest, AFailedSetOptionsKeepsTheOldOptions) {
#if defined(FFCL_TEST_THREAD_SANITIZER)
    GTEST_SKIP() << "ThreadSanitizer owns operator new: no allocation failure can be injected";
#else
    const auto   geometry     = PinholeGeometry{{100.0, 100.0, 50.0, 50.0}, 100, 100};
    auto         segmentation = PinholeRangeSegmentation<float>{geometry};
    std::mt19937 rng{7};
    const auto   depths = random_ranges(geometry.n_rows(), geometry.n_columns(), rng);
    const auto   image  = ffcl::datastruct::make_range_image_view(depths.begin(), depths.end(), geometry.n_columns());
    const auto   before = segmentation.predict(image);

    // the 32-offset table of 10000 pixels takes 1.28 MB, the current 2-offset one 80 kB
    allocation_limit = 500000;
    EXPECT_THROW(
        segmentation.set_options(PinholeRangeSegmentation<float>::Options{}.stencil(PixelStencil::eight_connected(8))),
        std::bad_alloc);
    allocation_limit = std::numeric_limits<std::size_t>::max();

    ASSERT_EQ(segmentation.options().stencil_.n_forward_offsets(), 2u);
    EXPECT_EQ(segmentation.predict(image), before);
#endif
}

TEST(RangeSegmentationTest, PinholeRejectsAnImageOfAnotherSize) {
    const auto geometry     = PinholeGeometry{{100.0, 100.0, 1.0, 1.0}, 3, 4};
    const auto values       = std::vector<float>(12, 1.0f);
    const auto segmentation = PinholeRangeSegmentation<float>{geometry};
    EXPECT_THROW(segmentation.predict(ffcl::datastruct::make_range_image_view(values.begin(), values.end(), 3)),
                 std::invalid_argument);
}

TEST(RangeSegmentationTest, PinholeMatchesTheReference) {
    std::mt19937 rng{23};
    // a short focal length and an off-centre principal point, so the angles between rays change across the
    // image and an error in the per-pixel table shows
    const auto intrinsics = PinholeGeometry::Intrinsics{35.0, 30.0, 12.5, 30.0};

    for (int trial = 0; trial < 20; ++trial) {
        const auto measure  = trial % 2 ? PinholeGeometry::Measure::range : PinholeGeometry::Measure::axial_depth;
        const auto geometry = PinholeGeometry{intrinsics, 24, 48, measure};
        const auto values   = random_ranges(geometry.n_rows(), geometry.n_columns(), rng);
        auto       classes  = std::vector<std::uint8_t>(values.size());
        for (auto& value : classes) {
            value = static_cast<std::uint8_t>(rng() % 3);
        }

        const double theta = (3.0 + 4.0 * (trial % 5)) * kDegree;
        const auto   stencil =
            trial % 3 ? PixelStencil::eight_connected(1 + trial % 2) : PixelStencil::four_connected(1 + trial % 3);
        const auto min_size = std::size_t(1 + trial % 4);
        const auto max_size = trial % 3 ? std::numeric_limits<std::size_t>::max() : std::size_t{200};

        const auto segmentation = PinholeRangeSegmentation<float>{geometry,
                                                                  PinholeRangeSegmentation<float>::Options{}
                                                                      .angle_threshold(theta)
                                                                      .stencil(stencil)
                                                                      .min_cluster_size(min_size)
                                                                      .max_cluster_size(max_size)};
        const auto image = ffcl::datastruct::make_range_image_view(values.begin(), values.end(), geometry.n_columns());

        auto input = pinhole_input(values, geometry);
        EXPECT_EQ(segmentation.predict(image), reference_labels(input, geometry, theta, stencil, min_size, max_size))
            << "trial " << trial;

        for (std::size_t pixel = 0; pixel < values.size(); ++pixel) {
            if (classes[pixel] == 0) {
                input.used[pixel] = 0;
            }
        }
        input.classes = classes;
        EXPECT_EQ(segmentation.predict(
                      image,
                      ffcl::datastruct::make_range_mask_view(classes.begin(), classes.end(), geometry.n_columns())),
                  reference_labels(input, geometry, theta, stencil, min_size, max_size))
            << "trial " << trial << " (mask)";
    }
}

TEST(RangeSegmentationTest, NarrowImagesMatchTheReference) {
    // one to three columns that do not wrap, with a reach up to four: the pairs past the last column are
    // missing, as they are past the last row, and the others link as usual
    std::mt19937 rng{29};

    for (int trial = 0; trial < 24; ++trial) {
        const auto   n_columns = static_cast<std::size_t>(1 + trial % 3);
        const double theta     = (4.0 + 3.0 * (trial % 5)) * kDegree;
        const auto   reach     = static_cast<std::size_t>(1 + trial % 4);
        const auto   stencil   = trial % 2 ? PixelStencil::eight_connected(reach) : PixelStencil::four_connected(reach);

        const auto sensor = SensorGeometry{30.0 * kDegree, static_cast<double>(n_columns) * kDegree, 1.0 * kDegree};
        ASSERT_EQ(sensor.n_columns(), n_columns);
        ASSERT_FALSE(sensor.wraps_columns());
        const auto sensor_ranges = random_ranges(sensor.n_rows(), n_columns, rng);
        const auto sensor_image =
            ffcl::datastruct::make_range_image_view(sensor_ranges.begin(), sensor_ranges.end(), n_columns);
        auto sensor_input = ReferenceInput{std::vector<double>(sensor_ranges.size()),
                                           std::vector<char>(sensor_ranges.size()),
                                           {},
                                           sensor.n_rows(),
                                           n_columns,
                                           false};
        for (std::size_t pixel = 0; pixel < sensor_ranges.size(); ++pixel) {
            sensor_input.used[pixel]   = sensor_image.is_valid(pixel);
            sensor_input.ranges[pixel] = static_cast<double>(sensor_ranges[pixel]);
        }
        const auto sensor_segmentation =
            RangeSegmentation<float>{sensor,
                                     RangeSegmentation<float>::Options{}.angle_threshold(theta).stencil(stencil)};
        EXPECT_EQ(sensor_segmentation.predict(sensor_image),
                  reference_labels(sensor_input, sensor, theta, stencil, 1, std::numeric_limits<std::size_t>::max()))
            << "trial " << trial << " (spherical)";

        const auto measure       = trial % 2 ? PinholeGeometry::Measure::range : PinholeGeometry::Measure::axial_depth;
        const auto camera        = PinholeGeometry{{35.0, 30.0, 0.5, 12.0}, 24, n_columns, measure};
        const auto camera_values = random_ranges(camera.n_rows(), n_columns, rng);
        const auto camera_segmentation = PinholeRangeSegmentation<float>{
            camera,
            PinholeRangeSegmentation<float>::Options{}.angle_threshold(theta).stencil(stencil)};
        EXPECT_EQ(camera_segmentation.predict(
                      ffcl::datastruct::make_range_image_view(camera_values.begin(), camera_values.end(), n_columns)),
                  reference_labels(pinhole_input(camera_values, camera),
                                   camera,
                                   theta,
                                   stencil,
                                   1,
                                   std::numeric_limits<std::size_t>::max()))
            << "trial " << trial << " (pinhole)";
    }
}

}  // namespace
