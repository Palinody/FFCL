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
//    every forward stencil pair is computed once per geometry and options, in double precision. A pair that
//    leaves the image gets 0, which never links.
//  - The geometry is a template parameter (`datastruct::range_geometry`): `SensorGeometry`, a spherical grid,
//    by default, or `PinholeGeometry`, a depth camera (`PinholeRangeSegmentation`).
//  - On a spherical grid alpha depends on the two rows of the pair and on the column offset, not on the
//    column itself, so the ratio table has one entry per row and offset instead of one per pixel. That holds
//    for uneven ring elevations too: the table entry for (row, offset) uses the elevations of `row` and
//    `row + offset.row`. It is the only per-sensor memory the algorithm keeps for a spherical grid.
//  - On a pinhole camera alpha changes from pixel to pixel, so the table has one entry per pixel and offset.
//    It is read once per pixel in the merge pass, so it is stored in float, which halves that traffic: the
//    rounding (a relative 6e-8) is far below the ratio's distance from 1 (alpha / tan(theta), above 1e-4 for
//    any real camera).
//  - A depth camera usually stores the depth along the optical axis, not the range along the ray. The link
//    test needs ranges, so the depth is multiplied by the pixel's factor (`radial_factor`), kept in a float
//    table beside the links. The range limits apply to the image's own values: depth, for such a camera.
//  - The test is homogeneous in the ranges, so quantized values are compared in their own unit: the scale of
//    a 16-bit millimetre image cancels and the buffer is read as it is. The range limits are given in metres,
//    both included. A floating point value is compared with them in metres, as `metres()` computes it. A
//    quantized value is a whole number of units and is compared in its unit, with each limit divided by the
//    scale and, when the quotient is within a few ulps of a whole number, rounded to it: the quotient and
//    `metres()` are both rounded (5.1 / 0.001 is 5099.9999999999991, 5100 * 0.001 is 5.1000000000000005), and
//    either alone would drop a value that lies exactly on a limit.
//  - Pixels without a measurement, outside the optional range limits, or with class 0 in the optional mask
//    are never labelled. With `same_class_only` (the default), two pixels of different classes never link,
//    so a trunk touching a pole at the same range stays two clusters.
//  - The components are found with a raster union-find, not a flood fill. A breadth-first fill visits the
//    pixels of a component in a scattered order and reads five per-pixel arrays; the union-find merges every
//    linked forward pair in one row-major pass and finds the same components, numbered the same way (by
//    their first pixel, the order of a flood fill seeded in row-major order), in linear time.
//  - Ground removal is not part of this algorithm: without it, objects standing on the ground connect
//    through it. Filtering with a semantic mask, or removing the ground first, is the caller's choice.
//  - The two per-component vectors of the labelling passes (one size and one label per component) are members
//    that are cleared, not freed, between frames. A `RangeSegmentation` is therefore not safe to use from
//    several threads at once.
//
// The labels are one per pixel, row major, 0 for unlabelled pixels and 1, 2, ... for the clusters, in the
// order their first pixel appears.

#include "ffcl/common/Constraints.hpp"

#include "ffcl/datastruct/range_image/PinholeGeometry.hpp"
#include "ffcl/datastruct/range_image/PixelNeighbourhood.hpp"
#include "ffcl/datastruct/range_image/PixelStencil.hpp"
#include "ffcl/datastruct/range_image/RangeGeometry.hpp"
#include "ffcl/datastruct/range_image/RangeImage.hpp"
#include "ffcl/datastruct/range_image/SensorGeometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace ffcl {

// `Value` is the pixel value: a range in metres, or a quantized unsigned integer with the image's scale.
// `Index` is the pixel index and `Label` the cluster label; `0` is "no measurement" and "unlabelled". The
// geometry is what the rays are computed from, and it decides whether the ratio table is per row or per
// pixel.
template <datastruct::range_value    Value,
          sample_index               Index    = std::size_t,
          cluster_label              Label    = std::uint32_t,
          datastruct::range_geometry Geometry = datastruct::SensorGeometry>
class RangeSegmentation {
  public:
    static_assert(std::is_unsigned_v<Label>,
                  "RangeSegmentation: the label type must be an unsigned integer other than bool.");

    using ValueType    = Value;
    using IndexType    = Index;
    using LabelType    = Label;
    using GeometryType = Geometry;

    using ImageType = datastruct::RangeImageView<ValueType, IndexType>;

    struct Options {
        Options() = default;

        // theta, in radians, in (0, pi / 2). The papers use 10 degrees for 64-ring laser scanners.
        Options& angle_threshold(double angle_threshold) {
            angle_threshold_     = angle_threshold;
            sin_angle_threshold_ = std::sin(angle_threshold);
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

        // the measurements kept, in metres, both limits included (a quantized value on a limit is kept, see the
        // notes at the top): the image's own values, so the depth along the optical axis for a depth camera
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
        // `sin(angle_threshold_)`, the denominator of the link table's ratio sin(alpha + theta) / sin(theta);
        // derived from `angle_threshold_` by `angle_threshold()` and again when the options are applied, never
        // set by hand
        double sin_angle_threshold_ = std::sin(10.0 * datastruct::kPi / 180.0);
    };

    // Computes the link table of `geometry` and `options` (once per sensor and options).
    explicit RangeSegmentation(Geometry geometry, const Options& options = Options());

    auto set_options(const Options& options) -> RangeSegmentation&;

    auto geometry() const -> const Geometry& {
        return geometry_;
    }

    auto options() const -> const Options& {
        return options_;
    }

    // The clusters of every valid pixel, one label per pixel.
    auto predict(const ImageType& image) const -> std::vector<Label>;

    // The clusters of the valid pixels whose class in `mask` is not 0.
    template <datastruct::mask_value Mask>
    auto predict(const ImageType& image, const datastruct::RangeMaskView<Mask, Index>& mask) const
        -> std::vector<Label>;

    // The same, written into the caller's buffer of exactly `n_pixels` labels (overwritten entirely). A buffer
    // reused from frame to frame avoids allocating, and touching, a full-image vector per call. Returns the
    // number of clusters. The buffer is a span, not a pointer, so its size is checked: a short buffer would
    // otherwise be overrun.
    auto predict(const ImageType& image, std::span<Label> labels) const -> Label;

    template <datastruct::mask_value Mask>
    auto predict(const ImageType&                              image,
                 const datastruct::RangeMaskView<Mask, Index>& mask,
                 std::span<Label>                              labels) const -> Label;

  private:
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

        explicit PixelForest(std::uint32_t* words_ptr);

        void make_set(Index pixel_index, bool usable);

        auto is_used(Index pixel_index) const -> bool;

        // with path halving
        auto find(std::uint32_t node_index) -> std::uint32_t;

        // the root of the merged set is the smaller one
        void merge(Index pixel_index, Index other_index);

        // Resolves a used pixel, visited in row-major order, to its component. `component_sizes` holds one
        // count per component numbered so far; a pixel whose path ends at itself unresolved is the root of a
        // new component.
        void resolve(Index pixel_index, std::vector<std::uint32_t>& component_sizes);

        // the component of a resolved, used pixel
        auto component(Index pixel_index) const -> std::uint32_t;

      private:
        std::uint32_t* words_ptr_;
    };

    // One link table entry per row on a column-invariant geometry, in double (the table is small); one per pixel
    // otherwise, in float (the table is read once per pixel, see the notes at the top).
    static constexpr bool kPerRowLinks = Geometry::kColumnInvariant;
    using LinkType                     = std::conditional_t<kPerRowLinks, double, float>;

    // The geometry is independent of the index type; a grid that does not fit it is rejected here.
    static auto index_of(std::size_t extent) -> Index;

    void check_labels(std::span<const Label> labels) const;

    void check_image(const ImageType& image) const;

    static void check_options(const Options& options);

    // The options as they are applied: checked, with `sin_angle_threshold_` derived from `angle_threshold_` again,
    // since the field is public and a caller may have set the threshold directly.
    static auto applied_options(Options options) -> Options;

    // The angle between two unit rays. atan2 of the cross and dot products keeps the precision of the tiny
    // angles between neighbouring rays.
    static auto angle_between_rays(const std::array<double, 3>& left_ray, const std::array<double, 3>& right_ray)
        -> double;

    // The link table: sin(alpha + theta) / sin(theta) for every forward pair, 0 when the offset leaves the
    // image, which never links. One entry per row and offset on a column-invariant geometry (the pairs of
    // column 0 stand for the whole row), one per pixel and offset otherwise:
    //
    //   links_[row * n_offsets + offset]      column-invariant
    //   links_[pixel * n_offsets + offset]    otherwise
    //
    // The table is returned, not stored, so `set_options` changes nothing until the new table exists.
    auto build_links(const Options& options) const -> std::vector<LinkType>;

    // The per-pixel factors that turn an axial depth into a range along the ray; empty when the image already
    // holds ranges. They depend on the geometry only, not on the options.
    void build_radial_factors();

    // A range limit in metres, in the units of a quantized buffer: the quotient by the scale, or the whole
    // number of units it lies on up to its rounding, so a limit on a unit keeps the value on it.
    static auto quantized_range_limit(double range, double scale) -> double;

    // The two pixels belong to the same surface: beta > theta  <=>  min * sin(alpha + theta) / sin(theta) > max.
    static auto links(double range, double other_range, double ratio) -> bool;

    // The range of a pixel along its ray, in the buffer's own unit (the link test is homogeneous in the
    // ranges, so the unit cancels). An axial depth is multiplied by the pixel's factor first.
    template <bool AxialDepth>
    auto range_along_ray(const ImageType& image, Index pixel_index) const -> double;

    // The connected components of the link graph, in raster passes over the image. The forest lives in the
    // caller's label buffer when the labels are 32-bit unsigned, so no full-image scratch memory is
    // allocated per call; other label types get a scratch buffer.
    template <std::predicate<Index> UsableClass, std::predicate<Index, Index> SameClass>
    auto connected_components(const ImageType&   image,
                              Label*             labels_ptr,
                              const UsableClass& usable_class,
                              const SameClass&   same_class) const -> Label;

    // Pass 0: every usable pixel becomes its own set. The mask is tested first: one byte per pixel, and
    // filtered by class it rejects most pixels.
    template <std::predicate<Index> UsableClass>
    void make_sets(const ImageType& image, const UsableClass& usable_class, PixelForest forest) const;

    // Pass 1: every forward pair of the stencil whose two pixels are used, of the same class, and linked by
    // the angle test is merged.
    template <bool AxialDepth, std::predicate<Index, Index> SameClass>
    void merge_linked_pairs(const ImageType& image, const SameClass& same_class, PixelForest forest) const;

    // Pass 2: every used pixel, in row-major order, is resolved to a component; fills `component_sizes_`.
    void resolve_components(Index n_pixels, PixelForest forest) const;

    // Pass 3: the labels, numbered over the components within the size limits (0 for the others and for
    // unused pixels). Overwrites the forest when it lives in the label buffer, which is safe pixel by pixel:
    // each word is read once, just before its label replaces it. Returns the number of clusters.
    auto write_labels(PixelForest forest, Label* labels_ptr) const -> Label;

    Geometry geometry_;
    Options  options_;
    // validates the grid against the stencil (on wrapped columns, twice the reach below the column count, which
    // the merge pass relies on)
    datastruct::PixelNeighbourhood<Index> neighbourhood_;
    // interleaved per row (or per pixel), so the forward pairs of a pixel share a cache line
    std::vector<LinkType> links_;
    // depth to range along the ray, one per pixel; empty when the image holds ranges
    std::vector<float> radial_factors_;

    // Per-component scratch of the labelling passes, one entry per connected component: its size, and the label
    // it ends up with. Both are `mutable` because `predict` is const, and both only ever grow, so a frame with
    // no more components than an earlier one allocates nothing. The cost is that one `RangeSegmentation` must
    // not be used from several threads at once; give each thread its own object.
    mutable std::vector<std::uint32_t> component_sizes_;
    mutable std::vector<Label>         label_of_component_;
};

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
RangeSegmentation<Value, Index, Label, Geometry>::RangeSegmentation(Geometry geometry, const Options& options)
  : geometry_{std::move(geometry)}
  , options_{applied_options(options)}
  , neighbourhood_{index_of(geometry_.n_rows()),
                   index_of(geometry_.n_columns()),
                   geometry_.wraps_columns(),
                   options_.stencil_}
  , links_{build_links(options_)} {
    build_radial_factors();
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
auto RangeSegmentation<Value, Index, Label, Geometry>::set_options(const Options& options) -> RangeSegmentation& {
    static_assert(std::is_nothrow_copy_assignable_v<Options> &&
                      std::is_nothrow_move_assignable_v<datastruct::PixelNeighbourhood<Index>>,
                  "RangeSegmentation: set_options commits the options and the neighbourhood without throwing.");

    // Everything that can throw runs before the first member changes (strong exception guarantee): the merge pass
    // reads the table with the stencil's offset count, so a new stencil over the old table would read past it.
    const auto applied       = applied_options(options);
    auto       neighbourhood = datastruct::PixelNeighbourhood<Index>{index_of(geometry_.n_rows()),
                                                                     index_of(geometry_.n_columns()),
                                                                     geometry_.wraps_columns(),
                                                                     applied.stencil_};
    auto       link_table    = build_links(applied);
    options_                 = applied;
    neighbourhood_           = std::move(neighbourhood);
    links_                   = std::move(link_table);
    return *this;
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
auto RangeSegmentation<Value, Index, Label, Geometry>::predict(const ImageType& image) const -> std::vector<Label> {
    auto labels = std::vector<Label>(static_cast<std::size_t>(image.n_pixels()));
    predict(image, std::span<Label>(labels));
    return labels;
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
template <datastruct::mask_value Mask>
auto RangeSegmentation<Value, Index, Label, Geometry>::predict(const ImageType&                              image,
                                                               const datastruct::RangeMaskView<Mask, Index>& mask) const
    -> std::vector<Label> {
    auto labels = std::vector<Label>(static_cast<std::size_t>(image.n_pixels()));
    predict(image, mask, std::span<Label>(labels));
    return labels;
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
auto RangeSegmentation<Value, Index, Label, Geometry>::predict(const ImageType& image, std::span<Label> labels) const
    -> Label {
    check_image(image);
    check_labels(labels);
    return connected_components(image, labels.data(), [](Index) { return true; }, [](Index, Index) { return true; });
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
template <datastruct::mask_value Mask>
auto RangeSegmentation<Value, Index, Label, Geometry>::predict(const ImageType&                              image,
                                                               const datastruct::RangeMaskView<Mask, Index>& mask,
                                                               std::span<Label> labels) const -> Label {
    check_image(image);
    check_labels(labels);
    if (mask.n_rows() != image.n_rows() || mask.n_columns() != image.n_columns()) {
        throw std::invalid_argument("RangeSegmentation: the mask's size differs from the range image's.");
    }
    if (options_.same_class_only_) {
        return connected_components(
            image,
            labels.data(),
            [&mask](Index pixel_index) { return mask.is_masked(pixel_index); },
            [&mask](Index pixel_index, Index other_index) {
                return mask.class_of(pixel_index) == mask.class_of(other_index);
            });
    }
    return connected_components(
        image,
        labels.data(),
        [&mask](Index pixel_index) { return mask.is_masked(pixel_index); },
        [](Index, Index) { return true; });
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
auto RangeSegmentation<Value, Index, Label, Geometry>::index_of(std::size_t extent) -> Index {
    if (extent > static_cast<std::size_t>(std::numeric_limits<Index>::max())) {
        throw std::invalid_argument("RangeSegmentation: the grid does not fit in the index type.");
    }
    return static_cast<Index>(extent);
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
void RangeSegmentation<Value, Index, Label, Geometry>::check_labels(std::span<const Label> labels) const {
    if (labels.size() != static_cast<std::size_t>(geometry_.n_pixels())) {
        throw std::invalid_argument("RangeSegmentation: the label buffer must hold exactly one label per pixel.");
    }
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
void RangeSegmentation<Value, Index, Label, Geometry>::check_image(const ImageType& image) const {
    if (image.n_rows() != static_cast<Index>(geometry_.n_rows()) ||
        image.n_columns() != static_cast<Index>(geometry_.n_columns())) {
        throw std::invalid_argument("RangeSegmentation: the range image's size differs from the geometry's.");
    }
}

// NaN is rejected on the bits first (`datastruct::is_finite_number`): under -ffast-math the comparisons alone
// let a NaN threshold or range limit through, which silently left every pixel unlabelled or alone.
template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
void RangeSegmentation<Value, Index, Label, Geometry>::check_options(const Options& options) {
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

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
auto RangeSegmentation<Value, Index, Label, Geometry>::applied_options(Options options) -> Options {
    check_options(options);
    options.sin_angle_threshold_ = std::sin(options.angle_threshold_);
    return options;
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
auto RangeSegmentation<Value, Index, Label, Geometry>::angle_between_rays(const std::array<double, 3>& left_ray,
                                                                          const std::array<double, 3>& right_ray)
    -> double {
    const double dot     = left_ray[0] * right_ray[0] + left_ray[1] * right_ray[1] + left_ray[2] * right_ray[2];
    const double cross_x = left_ray[1] * right_ray[2] - left_ray[2] * right_ray[1];
    const double cross_y = left_ray[2] * right_ray[0] - left_ray[0] * right_ray[2];
    const double cross_z = left_ray[0] * right_ray[1] - left_ray[1] * right_ray[0];
    return std::atan2(std::sqrt(cross_x * cross_x + cross_y * cross_y + cross_z * cross_z), dot);
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
auto RangeSegmentation<Value, Index, Label, Geometry>::build_links(const Options& options) const
    -> std::vector<LinkType> {
    const auto n_rows    = static_cast<std::size_t>(geometry_.n_rows());
    const auto n_columns = static_cast<std::size_t>(geometry_.n_columns());
    const auto n_pixels  = static_cast<std::size_t>(geometry_.n_pixels());
    const auto n_offsets = options.stencil_.n_forward_offsets();

    if (n_pixels > PixelForest::kMaxPixels) {
        throw std::invalid_argument("RangeSegmentation: the image has too many pixels for 31-bit pixel indices.");
    }

    const double theta     = options.angle_threshold_;
    const double sin_theta = options.sin_angle_threshold_;

    auto link_table = std::vector<LinkType>();

    const auto ratio = [&](std::ptrdiff_t row, std::ptrdiff_t column, const datastruct::PixelOffset& offset) {
        const auto alpha =
            angle_between_rays(geometry_.ray(row, column), geometry_.ray(row + offset.row, column + offset.column));
        return static_cast<LinkType>(std::sin(alpha + theta) / sin_theta);
    };

    if constexpr (kPerRowLinks) {
        link_table.assign(n_rows * n_offsets, LinkType{0});
        for (std::size_t row = 0; row < n_rows; ++row) {
            for (std::size_t offset_index = 0; offset_index < n_offsets; ++offset_index) {
                const auto offset    = options.stencil_.forward_offset(offset_index);
                const auto other_row = static_cast<std::ptrdiff_t>(row) + offset.row;
                if (other_row < 0 || other_row >= static_cast<std::ptrdiff_t>(n_rows)) {
                    continue;
                }
                link_table[row * n_offsets + offset_index] = ratio(static_cast<std::ptrdiff_t>(row), 0, offset);
            }
        }
    } else {
        link_table.assign(n_pixels * n_offsets, LinkType{0});
        for (std::size_t row = 0; row < n_rows; ++row) {
            for (std::size_t column = 0; column < n_columns; ++column) {
                for (std::size_t offset_index = 0; offset_index < n_offsets; ++offset_index) {
                    const auto offset       = options.stencil_.forward_offset(offset_index);
                    const auto other_row    = static_cast<std::ptrdiff_t>(row) + offset.row;
                    const auto other_column = static_cast<std::ptrdiff_t>(column) + offset.column;
                    if (other_row < 0 || other_row >= static_cast<std::ptrdiff_t>(n_rows)) {
                        continue;
                    }
                    // a wrapping geometry gives a column past the edge the ray of the wrapped column
                    if (!geometry_.wraps_columns() &&
                        (other_column < 0 || other_column >= static_cast<std::ptrdiff_t>(n_columns))) {
                        continue;
                    }
                    link_table[(row * n_columns + column) * n_offsets + offset_index] =
                        ratio(static_cast<std::ptrdiff_t>(row), static_cast<std::ptrdiff_t>(column), offset);
                }
            }
        }
    }
    return link_table;
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
void RangeSegmentation<Value, Index, Label, Geometry>::build_radial_factors() {
    radial_factors_.clear();
    if (!geometry_.measures_axial_depth()) {
        return;
    }
    const auto n_rows    = static_cast<std::size_t>(geometry_.n_rows());
    const auto n_columns = static_cast<std::size_t>(geometry_.n_columns());
    radial_factors_.resize(n_rows * n_columns);
    for (std::size_t row = 0; row < n_rows; ++row) {
        for (std::size_t column = 0; column < n_columns; ++column) {
            radial_factors_[row * n_columns + column] = static_cast<float>(
                geometry_.radial_factor(static_cast<std::ptrdiff_t>(row), static_cast<std::ptrdiff_t>(column)));
        }
    }
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
auto RangeSegmentation<Value, Index, Label, Geometry>::quantized_range_limit(double range, double scale) -> double {
    const double units = range / scale;
    // the default maximum over a scale below 1 is an infinite quotient, kept as it is
    if (!datastruct::is_finite_number(units)) {
        return units;
    }
    const double whole_units = std::round(units);
    return std::abs(units - whole_units) <= 8.0 * std::numeric_limits<double>::epsilon() * whole_units ? whole_units
                                                                                                       : units;
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
auto RangeSegmentation<Value, Index, Label, Geometry>::links(double range, double other_range, double ratio) -> bool {
    return std::min(range, other_range) * ratio > std::max(range, other_range);
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
template <bool AxialDepth>
auto RangeSegmentation<Value, Index, Label, Geometry>::range_along_ray(const ImageType& image, Index pixel_index) const
    -> double {
    if constexpr (AxialDepth) {
        return static_cast<double>(image.raw(pixel_index)) * static_cast<double>(radial_factors_[pixel_index]);
    } else {
        return static_cast<double>(image.raw(pixel_index));
    }
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
template <std::predicate<Index> UsableClass, std::predicate<Index, Index> SameClass>
auto RangeSegmentation<Value, Index, Label, Geometry>::connected_components(const ImageType&   image,
                                                                            Label*             labels_ptr,
                                                                            const UsableClass& usable_class,
                                                                            const SameClass&   same_class) const
    -> Label {
    auto           scratch   = std::vector<std::uint32_t>();
    std::uint32_t* words_ptr = nullptr;
    if constexpr (std::is_same_v<Label, std::uint32_t>) {
        words_ptr = reinterpret_cast<std::uint32_t*>(labels_ptr);
    } else {
        scratch.resize(static_cast<std::size_t>(image.n_pixels()));
        words_ptr = scratch.data();
    }
    auto forest = PixelForest{words_ptr};

    make_sets(image, usable_class, forest);
    if (radial_factors_.empty()) {
        merge_linked_pairs</*AxialDepth=*/false>(image, same_class, forest);
    } else {
        merge_linked_pairs</*AxialDepth=*/true>(image, same_class, forest);
    }
    resolve_components(image.n_pixels(), forest);
    return write_labels(forest, labels_ptr);
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
template <std::predicate<Index> UsableClass>
void RangeSegmentation<Value, Index, Label, Geometry>::make_sets(const ImageType&   image,
                                                                 const UsableClass& usable_class,
                                                                 PixelForest        forest) const {
    // a quantized value is compared in its own unit, a floating point one in metres (see the notes at the top)
    constexpr bool kQuantized = datastruct::is_quantized_range_value_v<Value>;
    const double   min_limit =
        kQuantized ? quantized_range_limit(options_.min_range_, image.scale()) : options_.min_range_;
    const double max_limit =
        kQuantized ? quantized_range_limit(options_.max_range_, image.scale()) : options_.max_range_;

    for (Index pixel_index = 0; pixel_index < image.n_pixels(); ++pixel_index) {
        bool usable = usable_class(pixel_index) && image.is_valid(pixel_index);
        if (usable) {
            const double range = kQuantized ? static_cast<double>(image.raw(pixel_index)) : image.metres(pixel_index);
            usable             = range >= min_limit && range <= max_limit;
        }
        forest.make_set(pixel_index, usable);
    }
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
template <bool AxialDepth, std::predicate<Index, Index> SameClass>
void RangeSegmentation<Value, Index, Label, Geometry>::merge_linked_pairs(const ImageType& image,
                                                                          const SameClass& same_class,
                                                                          PixelForest      forest) const {
    const auto n_columns    = static_cast<std::ptrdiff_t>(image.n_columns());
    const auto n_rows       = static_cast<std::ptrdiff_t>(image.n_rows());
    const auto n_offsets    = options_.stencil_.n_forward_offsets();
    const bool wraps        = geometry_.wraps_columns();
    auto       row_steps    = std::array<std::ptrdiff_t, datastruct::PixelStencil::kMaxForwardOffsets>{};
    auto       column_steps = std::array<std::ptrdiff_t, datastruct::PixelStencil::kMaxForwardOffsets>{};
    for (std::size_t offset_index = 0; offset_index < n_offsets; ++offset_index) {
        const auto offset          = options_.stencil_.forward_offset(offset_index);
        row_steps[offset_index]    = offset.row;
        column_steps[offset_index] = offset.column;
    }

    // The neighbour is found from the row and column the loop already holds, with the offsets unpacked once:
    // going through `PixelNeighbourhood::forward_neighbour(pixel, index)` recomputed the row and column of the
    // pixel (a division and a modulo) and the offset (another one) for every pair. Forward offsets never point
    // to an earlier row, and on wrapped columns the reach is below half the column count, so one addition or
    // subtraction wraps a column; without wrapping, a column outside the image has no neighbour, whatever the
    // reach. The ratios of a pixel are those of its row on a column-invariant geometry, its own otherwise.
    for (std::ptrdiff_t row = 0; row < n_rows; ++row) {
        const LinkType* row_ratios_ptr = links_.data() + static_cast<std::size_t>(row) * n_offsets;
        for (std::ptrdiff_t column = 0; column < n_columns; ++column) {
            const auto pixel_index = static_cast<Index>(row * n_columns + column);
            if (!forest.is_used(pixel_index)) {
                continue;
            }
            const LinkType* ratios_ptr =
                kPerRowLinks ? row_ratios_ptr : links_.data() + static_cast<std::size_t>(pixel_index) * n_offsets;
            const double range = range_along_ray<AxialDepth>(image, pixel_index);

            for (std::size_t offset_index = 0; offset_index < n_offsets; ++offset_index) {
                const auto other_row    = row + row_steps[offset_index];
                auto       other_column = column + column_steps[offset_index];
                if (other_row >= n_rows) {
                    continue;
                }
                if (other_column < 0 || other_column >= n_columns) {
                    if (!wraps) {
                        continue;
                    }
                    other_column += other_column < 0 ? n_columns : -n_columns;
                }
                const auto other_index = static_cast<Index>(other_row * n_columns + other_column);
                if (forest.is_used(other_index) && same_class(pixel_index, other_index) &&
                    links(range,
                          range_along_ray<AxialDepth>(image, other_index),
                          static_cast<double>(ratios_ptr[offset_index]))) {
                    forest.merge(pixel_index, other_index);
                }
            }
        }
    }
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
void RangeSegmentation<Value, Index, Label, Geometry>::resolve_components(Index n_pixels, PixelForest forest) const {
    // `clear` keeps the capacity: the vector is only reallocated when a frame has more components than any frame
    // before it.
    component_sizes_.clear();
    for (Index pixel_index = 0; pixel_index < n_pixels; ++pixel_index) {
        if (forest.is_used(pixel_index)) {
            forest.resolve(pixel_index, component_sizes_);
        }
    }
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
auto RangeSegmentation<Value, Index, Label, Geometry>::write_labels(PixelForest forest, Label* labels_ptr) const
    -> Label {
    // `assign` overwrites every entry and, like `clear`, only reallocates past the current capacity.
    label_of_component_.assign(component_sizes_.size(), Label{0});
    Label n_clusters = 0;
    for (std::size_t component_index = 0; component_index < component_sizes_.size(); ++component_index) {
        if (component_sizes_[component_index] >= options_.min_cluster_size_ &&
            component_sizes_[component_index] <= options_.max_cluster_size_) {
            if (n_clusters == std::numeric_limits<Label>::max()) {
                throw std::overflow_error("RangeSegmentation: more clusters than the label type can count.");
            }
            label_of_component_[component_index] = ++n_clusters;
        }
    }
    const auto n_pixels = static_cast<std::size_t>(geometry_.n_pixels());
    for (std::size_t pixel_index = 0; pixel_index < n_pixels; ++pixel_index) {
        labels_ptr[pixel_index] = forest.is_used(static_cast<Index>(pixel_index))
                                      ? label_of_component_[forest.component(static_cast<Index>(pixel_index))]
                                      : Label{0};
    }
    return n_clusters;
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
RangeSegmentation<Value, Index, Label, Geometry>::PixelForest::PixelForest(std::uint32_t* words_ptr)
  : words_ptr_{words_ptr} {}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
void RangeSegmentation<Value, Index, Label, Geometry>::PixelForest::make_set(Index pixel_index, bool usable) {
    words_ptr_[pixel_index] = usable ? static_cast<std::uint32_t>(pixel_index) + 1u : 0u;
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
auto RangeSegmentation<Value, Index, Label, Geometry>::PixelForest::is_used(Index pixel_index) const -> bool {
    return words_ptr_[pixel_index] != 0u;
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
auto RangeSegmentation<Value, Index, Label, Geometry>::PixelForest::find(std::uint32_t node_index) -> std::uint32_t {
    while (words_ptr_[node_index] - 1u != node_index) {
        const std::uint32_t parent_index = words_ptr_[node_index] - 1u;
        words_ptr_[node_index]           = words_ptr_[parent_index];
        node_index                       = parent_index;
    }
    return node_index;
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
void RangeSegmentation<Value, Index, Label, Geometry>::PixelForest::merge(Index pixel_index, Index other_index) {
    const auto root_index       = find(static_cast<std::uint32_t>(pixel_index));
    const auto other_root_index = find(static_cast<std::uint32_t>(other_index));
    if (root_index < other_root_index) {
        words_ptr_[other_root_index] = root_index + 1u;
    } else if (other_root_index < root_index) {
        words_ptr_[root_index] = other_root_index + 1u;
    }
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
void RangeSegmentation<Value, Index, Label, Geometry>::PixelForest::resolve(
    Index                       pixel_index,
    std::vector<std::uint32_t>& component_sizes) {
    auto node_index = static_cast<std::uint32_t>(pixel_index);
    while (!(words_ptr_[node_index] & kResolved) && words_ptr_[node_index] - 1u != node_index) {
        node_index = words_ptr_[node_index] - 1u;
    }
    std::uint32_t component_index;
    if (words_ptr_[node_index] & kResolved) {
        component_index = words_ptr_[node_index] & ~kResolved;
        ++component_sizes[component_index];
    } else {
        component_index = static_cast<std::uint32_t>(component_sizes.size());
        component_sizes.push_back(1u);
    }
    // a resolved pixel also short-cuts every later path that passes through it
    words_ptr_[pixel_index] = component_index | kResolved;
}

template <datastruct::range_value Value, sample_index Index, cluster_label Label, datastruct::range_geometry Geometry>
auto RangeSegmentation<Value, Index, Label, Geometry>::PixelForest::component(Index pixel_index) const
    -> std::uint32_t {
    return words_ptr_[pixel_index] & ~kResolved;
}

// The segmentation of a depth camera's image.
template <datastruct::range_value Value, sample_index Index = std::size_t, cluster_label Label = std::uint32_t>
using PinholeRangeSegmentation = RangeSegmentation<Value, Index, Label, datastruct::PinholeGeometry>;

}  // namespace ffcl
