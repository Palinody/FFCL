#pragma once

// Range-image segmentation of Bogoslavskyi and Stachniss ("Fast range image-based segmentation of sparse 3D
// laser scans for online operation", IROS 2016; "Efficient online segmentation for sparse 3D laser scans",
// PFG 2017).
//
// The pixels of a range image are already ordered: the neighbours of a pixel are the pixels next to it, so
// no search structure is needed. Two neighbouring pixels A and B, whose rays are an angle alpha apart,
// belong to the same object when the angle beta between the farther ray and the segment joining the two
// points exceeds a threshold theta:
//
//     beta = atan2(d2 sin(alpha), d1 - d2 cos(alpha)),   d1 = max(|A|, |B|),  d2 = min(|A|, |B|)
//
// A large beta means the surface faces the sensor (one object); a small beta means the range jumps between
// the two rays (one object in front of another). Unlike a distance threshold, beta depends on the ratio of
// the two ranges and on alpha only, so the same theta works near and far, where the points are further
// apart. The clusters are the connected components of the "beta > theta" graph.
//
// Implementation notes:
//
//  - beta > theta is equivalent to  d2 sin(alpha + theta) > d1 sin(theta)  (for beta in (0, pi) and theta in
//    (0, pi / 2)), so the test needs no trigonometry per pair: the ratio sin(alpha + theta) / sin(theta) of
//    every (row, forward stencil offset) pair is computed once per geometry and options, in double
//    precision. A pair that leaves the image gets 0, which never links.
//  - On a spherical grid alpha depends on the two rows of the pair and on the column offset, not on the
//    column itself, so the ratio table has one entry per row and offset instead of one per pixel. That holds
//    for uneven ring elevations too: the table entry for (row, offset) uses the elevations of `row` and
//    `row + offset.row`. It is the only per-sensor memory the algorithm keeps.
//  - The test is homogeneous in the ranges, so quantized values are compared in their own unit: the scale of
//    a 16-bit millimetre image cancels and the buffer is read as it is. The range limits are given in metres
//    and converted once.
//  - Pixels without a measurement, outside the optional range limits, or with class 0 in the optional mask
//    are never labelled. With `same_class_only` (the default), two pixels of different classes never link,
//    so a trunk touching a pole at the same range stays two clusters.
//  - The components are found with a raster union-find, not a flood fill. A breadth-first fill visits the
//    pixels of a component in a scattered order and reads five per-pixel arrays; the union-find merges every
//    linked forward pair in one row-major pass and finds the same components, numbered the same way (by
//    their first pixel, the order of a flood fill seeded in row-major order), in linear time.
//  - Ground removal is not part of this algorithm: without it, objects standing on the ground connect
//    through it. Filtering with a semantic mask, or removing the ground first, is the caller's choice.
//
// The labels are one per pixel, row major, 0 for unlabelled pixels and 1, 2, ... for the clusters, in the
// order their first pixel appears.

#include "ffcl/datastruct/range_image/PixelNeighbourhood.hpp"
#include "ffcl/datastruct/range_image/PixelStencil.hpp"
#include "ffcl/datastruct/range_image/RangeImage.hpp"
#include "ffcl/datastruct/range_image/SensorGeometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace ffcl {

template <typename Value, typename Index = std::size_t, typename Label = std::uint32_t>
class RangeSegmentation {
  public:
    static_assert(datastruct::is_range_value_v<Value>,
                  "RangeSegmentation: the value type must be float, double or an unsigned integer other than bool.");
    static_assert(std::is_integral_v<Index> && std::is_unsigned_v<Index> && !std::is_same_v<Index, bool>,
                  "RangeSegmentation: the index type must be an unsigned integer other than bool.");
    static_assert(std::is_integral_v<Label> && std::is_unsigned_v<Label> && !std::is_same_v<Label, bool>,
                  "RangeSegmentation: the label type must be an unsigned integer other than bool.");

    using ValueType = Value;
    using IndexType = Index;
    using LabelType = Label;

    using ImageType = datastruct::RangeImageView<ValueType, IndexType>;

    struct Options {
        Options() = default;

        // theta, in radians, in (0, pi / 2). The papers use 10 degrees for 64-ring laser scanners.
        Options& angle_threshold(double angle_threshold) {
            angle_threshold_ = angle_threshold;
            return *this;
        }

        Options& stencil(const datastruct::PixelStencil& stencil) {
            stencil_ = stencil;
            return *this;
        }

        // clusters with fewer pixels, or more, are left unlabelled (0)
        Options& min_cluster_size(std::size_t min_cluster_size) {
            min_cluster_size_ = min_cluster_size;
            return *this;
        }

        Options& max_cluster_size(std::size_t max_cluster_size) {
            max_cluster_size_ = max_cluster_size;
            return *this;
        }

        // the measurements kept, in metres
        Options& range_limits(double min_range, double max_range) {
            min_range_ = min_range;
            max_range_ = max_range;
            return *this;
        }

        // with a mask, whether two pixels of different classes may link
        Options& same_class_only(bool same_class_only) {
            same_class_only_ = same_class_only;
            return *this;
        }

        double                   angle_threshold_  = 10.0 * datastruct::kPi / 180.0;
        datastruct::PixelStencil stencil_          = datastruct::PixelStencil::four_connected();
        std::size_t              min_cluster_size_ = 1;
        std::size_t              max_cluster_size_ = std::numeric_limits<std::size_t>::max();
        double                   min_range_        = 0.0;
        double                   max_range_        = std::numeric_limits<double>::max();
        bool                     same_class_only_  = true;
    };

    // Computes the per-row link table of `geometry` and `options` (once per sensor and options).
    explicit RangeSegmentation(datastruct::SensorGeometry geometry, const Options& options = Options())
      : geometry_{std::move(geometry)}
      , options_{options}
      , neighbourhood_{index_of(geometry_.n_rows()),
                       index_of(geometry_.n_columns()),
                       geometry_.wraps_columns(),
                       options_.stencil_} {
        build_links();
    }

    auto set_options(const Options& options) -> RangeSegmentation& {
        check_options(options);
        auto neighbourhood = datastruct::PixelNeighbourhood<Index>{index_of(geometry_.n_rows()),
                                                                   index_of(geometry_.n_columns()),
                                                                   geometry_.wraps_columns(),
                                                                   options.stencil_};
        options_           = options;
        neighbourhood_     = std::move(neighbourhood);
        build_links();
        return *this;
    }

    auto geometry() const -> const datastruct::SensorGeometry& {
        return geometry_;
    }

    auto options() const -> const Options& {
        return options_;
    }

    // The clusters of every valid pixel, one label per pixel.
    auto predict(const ImageType& image) const -> std::vector<Label> {
        auto labels = std::vector<Label>(static_cast<std::size_t>(image.n_pixels()));
        predict(image, std::span<Label>(labels));
        return labels;
    }

    // The clusters of the valid pixels whose class in `mask` is not 0.
    template <typename Mask>
    auto predict(const ImageType& image, const datastruct::RangeMaskView<Mask, Index>& mask) const
        -> std::vector<Label> {
        auto labels = std::vector<Label>(static_cast<std::size_t>(image.n_pixels()));
        predict(image, mask, std::span<Label>(labels));
        return labels;
    }

    // The same, written into the caller's buffer of exactly `n_pixels` labels (overwritten entirely). A buffer
    // reused from frame to frame avoids allocating, and touching, a full-image vector per call. Returns the
    // number of clusters. The buffer is a span, not a pointer, so its size is checked: a short buffer would
    // otherwise be overrun.
    auto predict(const ImageType& image, std::span<Label> labels) const -> Label {
        check_image(image);
        check_labels(labels);
        return connected_components(
            image,
            labels.data(),
            [](Index) { return true; },
            [](Index, Index) { return true; });
    }

    template <typename Mask>
    auto predict(const ImageType&                              image,
                 const datastruct::RangeMaskView<Mask, Index>& mask,
                 std::span<Label>                              labels) const -> Label {
        static_assert(datastruct::is_mask_value_v<Mask>,
                      "RangeSegmentation: the mask's class id must be an unsigned integer other than bool.");
        check_image(image);
        check_labels(labels);
        if (mask.n_rows() != image.n_rows() || mask.n_columns() != image.n_columns()) {
            throw std::invalid_argument("RangeSegmentation: the mask's size differs from the range image's.");
        }
        if (options_.same_class_only_) {
            return connected_components(
                image,
                labels.data(),
                [&mask](Index pixel) { return mask.is_masked(pixel); },
                [&mask](Index pixel, Index other) { return mask.class_of(pixel) == mask.class_of(other); });
        }
        return connected_components(
            image,
            labels.data(),
            [&mask](Index pixel) { return mask.is_masked(pixel); },
            [](Index, Index) { return true; });
    }

  private:
    // The geometry is independent of the index type; a grid that does not fit it is rejected here.
    static auto index_of(std::size_t value) -> Index {
        if (value > static_cast<std::size_t>(std::numeric_limits<Index>::max())) {
            throw std::invalid_argument("RangeSegmentation: the grid does not fit in the index type.");
        }
        return static_cast<Index>(value);
    }

    void check_labels(std::span<const Label> labels) const {
        if (labels.size() != static_cast<std::size_t>(geometry_.n_pixels())) {
            throw std::invalid_argument("RangeSegmentation: the label buffer must hold exactly one label per pixel.");
        }
    }

    void check_image(const ImageType& image) const {
        if (image.n_rows() != static_cast<Index>(geometry_.n_rows()) ||
            image.n_columns() != static_cast<Index>(geometry_.n_columns())) {
            throw std::invalid_argument("RangeSegmentation: the range image's size differs from the geometry's.");
        }
    }

    // NaN is rejected on the bits first (`datastruct::is_finite_number`): under -Ofast the comparisons alone let a
    // NaN threshold or range limit through, which silently left every pixel unlabelled or alone.
    static void check_options(const Options& options) {
        if (!datastruct::is_finite_number(options.angle_threshold_) || !(options.angle_threshold_ > 0.0) ||
            !(options.angle_threshold_ < 0.5 * datastruct::kPi)) {
            throw std::invalid_argument("RangeSegmentation: the angle threshold must be in (0, pi / 2) radians.");
        }
        if (options.min_cluster_size_ > options.max_cluster_size_) {
            throw std::invalid_argument("RangeSegmentation: the minimum cluster size exceeds the maximum.");
        }
        if (!datastruct::is_finite_number(options.min_range_) || datastruct::is_nan_number(options.max_range_) ||
            !(options.min_range_ >= 0.0) || !(options.max_range_ >= options.min_range_)) {
            throw std::invalid_argument("RangeSegmentation: the range limits must be non-negative and ordered.");
        }
    }

    // The angle between two unit rays. atan2 of the cross and dot products keeps the precision of the tiny
    // angles between neighbouring rays.
    static auto angle_between_rays(const std::array<double, 3>& left, const std::array<double, 3>& right) -> double {
        const double dot     = left[0] * right[0] + left[1] * right[1] + left[2] * right[2];
        const double cross_x = left[1] * right[2] - left[2] * right[1];
        const double cross_y = left[2] * right[0] - left[0] * right[2];
        const double cross_z = left[0] * right[1] - left[1] * right[0];
        return std::atan2(std::sqrt(cross_x * cross_x + cross_y * cross_y + cross_z * cross_z), dot);
    }

    // links_[row * n_offsets + offset] = sin(alpha + theta) / sin(theta) for the pair (pixel, pixel + offset);
    // 0 when the offset leaves the rows, which never links.
    void build_links() {
        check_options(options_);

        const auto n_rows    = static_cast<std::size_t>(geometry_.n_rows());
        const auto n_pixels  = static_cast<std::size_t>(geometry_.n_pixels());
        const auto n_offsets = options_.stencil_.n_forward_offsets();

        if (n_pixels > PixelForest::kMaxPixels) {
            throw std::invalid_argument("RangeSegmentation: the image has too many pixels for 31-bit pixel indices.");
        }

        const double theta     = options_.angle_threshold_;
        const double sin_theta = std::sin(theta);

        links_.assign(n_rows * n_offsets, 0.0);
        for (std::size_t row = 0; row < n_rows; ++row) {
            for (std::size_t index = 0; index < n_offsets; ++index) {
                const auto offset    = options_.stencil_.forward_offset(index);
                const auto other_row = static_cast<std::ptrdiff_t>(row) + offset.row;
                if (other_row < 0 || other_row >= static_cast<std::ptrdiff_t>(n_rows)) {
                    continue;
                }
                const auto base_ray             = geometry_.ray(static_cast<std::ptrdiff_t>(row), 0);
                const auto other_ray            = geometry_.ray(other_row, offset.column);
                const auto alpha                = angle_between_rays(base_ray, other_ray);
                links_[row * n_offsets + index] = std::sin(alpha + theta) / sin_theta;
            }
        }
    }

    // The two pixels belong to the same surface: beta > theta  <=>  min * sin(alpha + theta) / sin(theta) > max.
    static auto links(double range, double other_range, double ratio) -> bool {
        return std::min(range, other_range) * ratio > std::max(range, other_range);
    }

    // The range of a pixel along its ray, in the buffer's own unit (the link test is homogeneous in the
    // ranges, so the unit cancels).
    static auto range_along_ray(const ImageType& image, Index pixel) -> double {
        return static_cast<double>(image.raw(pixel));
    }

    // The disjoint sets of the usable pixels, over one 32-bit word per pixel. It is a pointer and is passed
    // by value: a pass that holds it by reference makes the compiler reload the pointer after every write.
    //
    //   0                   the pixel is not used (no measurement, masked out, out of the range limits)
    //   parent index + 1    while the sets are being merged; a root is its own parent
    //   kResolved | id      once resolved: the pixel belongs to component `id`
    //
    // A set's root is always its smallest pixel index, so in row-major order a root comes before every other
    // pixel of its set. That is what lets one forward pass number the components in the order of their first
    // pixels.
    class PixelForest {
      public:
        static constexpr std::uint32_t kResolved  = std::uint32_t{1} << 31;
        static constexpr std::size_t   kMaxPixels = kResolved - 1;

        explicit PixelForest(std::uint32_t* words)
          : words_{words} {}

        void make_set(Index pixel, bool usable) {
            words_[pixel] = usable ? static_cast<std::uint32_t>(pixel) + 1u : 0u;
        }

        auto is_used(Index pixel) const -> bool {
            return words_[pixel] != 0u;
        }

        // with path halving
        auto find(std::uint32_t node) -> std::uint32_t {
            while (words_[node] - 1u != node) {
                const std::uint32_t parent = words_[node] - 1u;
                words_[node]               = words_[parent];
                node                       = parent;
            }
            return node;
        }

        // the root of the merged set is the smaller one
        void merge(Index pixel, Index other) {
            const auto root       = find(static_cast<std::uint32_t>(pixel));
            const auto other_root = find(static_cast<std::uint32_t>(other));
            if (root < other_root) {
                words_[other_root] = root + 1u;
            } else if (other_root < root) {
                words_[root] = other_root + 1u;
            }
        }

        // Resolves a used pixel, visited in row-major order, to its component. `sizes` holds one count per
        // component numbered so far; a pixel whose path ends at itself unresolved is the root of a new
        // component.
        void resolve(Index pixel, std::vector<std::uint32_t>& sizes) {
            auto node = static_cast<std::uint32_t>(pixel);
            while (!(words_[node] & kResolved) && words_[node] - 1u != node) {
                node = words_[node] - 1u;
            }
            std::uint32_t component;
            if (words_[node] & kResolved) {
                component = words_[node] & ~kResolved;
                ++sizes[component];
            } else {
                component = static_cast<std::uint32_t>(sizes.size());
                sizes.push_back(1u);
            }
            // a resolved pixel also short-cuts every later path that passes through it
            words_[pixel] = component | kResolved;
        }

        // the component of a resolved, used pixel
        auto component(Index pixel) const -> std::uint32_t {
            return words_[pixel] & ~kResolved;
        }

      private:
        std::uint32_t* words_;
    };

    // The connected components of the link graph, in raster passes over the image. The forest lives in the
    // caller's label buffer when the labels are 32-bit unsigned, so no full-image scratch memory is
    // allocated per call; other label types get a scratch buffer.
    template <typename UsableClass, typename SameClass>
    auto connected_components(const ImageType&   image,
                              Label*             labels,
                              const UsableClass& usable_class,
                              const SameClass&   same_class) const -> Label {
        auto           scratch = std::vector<std::uint32_t>();
        std::uint32_t* words   = nullptr;
        if constexpr (std::is_same_v<Label, std::uint32_t>) {
            words = reinterpret_cast<std::uint32_t*>(labels);
        } else {
            scratch.resize(static_cast<std::size_t>(image.n_pixels()));
            words = scratch.data();
        }
        auto forest = PixelForest{words};

        make_sets(image, usable_class, forest);
        merge_linked_pairs(image, same_class, forest);
        const auto sizes = resolve_components(image.n_pixels(), forest);
        return write_labels(sizes, forest, labels);
    }

    // Pass 0: every usable pixel becomes its own set. The mask is tested first: one byte per pixel, and
    // filtered by class it rejects most pixels.
    template <typename UsableClass>
    void make_sets(const ImageType& image, const UsableClass& usable_class, PixelForest forest) const {
        // the range limits in the buffer's own unit, so the per-pixel test needs no multiplication
        const double min_raw = options_.min_range_ / image.scale();
        const double max_raw = options_.max_range_ / image.scale();

        for (Index pixel = 0; pixel < image.n_pixels(); ++pixel) {
            bool usable = usable_class(pixel) && image.is_valid(pixel);
            if (usable) {
                const auto raw = static_cast<double>(image.raw(pixel));
                usable         = raw >= min_raw && raw <= max_raw;
            }
            forest.make_set(pixel, usable);
        }
    }

    // Pass 1: every forward pair of the stencil whose two pixels are used, of the same class, and linked by
    // the angle test is merged.
    template <typename SameClass>
    void merge_linked_pairs(const ImageType& image, const SameClass& same_class, PixelForest forest) const {
        const auto n_columns = static_cast<std::size_t>(image.n_columns());
        const auto n_rows    = static_cast<std::size_t>(image.n_rows());
        const auto n_offsets = options_.stencil_.n_forward_offsets();

        for (std::size_t row = 0; row < n_rows; ++row) {
            const double* ratios = links_.data() + row * n_offsets;
            for (std::size_t column = 0; column < n_columns; ++column) {
                const auto pixel = static_cast<Index>(row * n_columns + column);
                if (!forest.is_used(pixel)) {
                    continue;
                }
                const double range = range_along_ray(image, pixel);

                for (std::size_t index = 0; index < n_offsets; ++index) {
                    const auto other = neighbourhood_.forward_neighbour(pixel, index);
                    if (other != datastruct::PixelNeighbourhood<Index>::kNoNeighbour && forest.is_used(other) &&
                        same_class(pixel, other) && links(range, range_along_ray(image, other), ratios[index])) {
                        forest.merge(pixel, other);
                    }
                }
            }
        }
    }

    // Pass 2: every used pixel, in row-major order, is resolved to a component; returns the component sizes.
    static auto resolve_components(Index n_pixels, PixelForest forest) -> std::vector<std::uint32_t> {
        auto sizes = std::vector<std::uint32_t>();
        for (Index pixel = 0; pixel < n_pixels; ++pixel) {
            if (forest.is_used(pixel)) {
                forest.resolve(pixel, sizes);
            }
        }
        return sizes;
    }

    // Pass 3: the labels, numbered over the components within the size limits (0 for the others and for
    // unused pixels). Overwrites the forest when it lives in the label buffer, which is safe pixel by pixel:
    // each word is read once, just before its label replaces it. Returns the number of clusters.
    auto write_labels(const std::vector<std::uint32_t>& sizes, PixelForest forest, Label* labels) const -> Label {
        auto  cluster_of = std::vector<Label>(sizes.size(), Label{0});
        Label n_clusters = 0;
        for (std::size_t component = 0; component < sizes.size(); ++component) {
            if (sizes[component] >= options_.min_cluster_size_ && sizes[component] <= options_.max_cluster_size_) {
                if (n_clusters == std::numeric_limits<Label>::max()) {
                    throw std::overflow_error("RangeSegmentation: more clusters than the label type can count.");
                }
                cluster_of[component] = ++n_clusters;
            }
        }
        const auto n_pixels = static_cast<std::size_t>(geometry_.n_pixels());
        for (std::size_t pixel = 0; pixel < n_pixels; ++pixel) {
            labels[pixel] = forest.is_used(static_cast<Index>(pixel))
                                ? cluster_of[forest.component(static_cast<Index>(pixel))]
                                : Label{0};
        }
        return n_clusters;
    }

    datastruct::SensorGeometry            geometry_;
    Options                               options_;
    datastruct::PixelNeighbourhood<Index> neighbourhood_;
    // interleaved per row, so the forward pairs of a pixel share a cache line
    std::vector<double> links_;
};

}  // namespace ffcl
