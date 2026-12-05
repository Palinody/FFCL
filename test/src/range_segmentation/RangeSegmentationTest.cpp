#include <gtest/gtest.h>

#include "ffcl/datastruct/range_image/PixelStencil.hpp"
#include "ffcl/datastruct/range_image/RangeImage.hpp"
#include "ffcl/datastruct/range_image/SensorGeometry.hpp"
#include "ffcl/range_segmentation/RangeSegmentation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using ffcl::RangeSegmentation;
using ffcl::datastruct::kPi;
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

auto reference_labels(const ReferenceInput& input,
                      const SensorGeometry& geometry,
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
        ffcl::datastruct::make_range_image_view<std::uint16_t>(ranges.begin(), ranges.end(), geometry.n_columns()));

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
    // a reach of 4 does not fit a 4-row grid
    EXPECT_THROW(segmentation.set_options(Options{}.stencil(PixelStencil::four_connected(4))), std::invalid_argument);

    // a label buffer of the wrong size: a short one would be overrun
    const auto full  = std::vector<float>(16, 1.0f);
    const auto image = ffcl::datastruct::make_range_image_view(full.begin(), full.end(), std::size_t{4});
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

}  // namespace
