#pragma once

// A sparse grid over a samples view: the grid indexer.
//
// The samples are bucketed into cells whose diagonal is below the radius, so every pair of samples in
// one cell is a neighbour without a distance computation. Only the occupied cells are stored: a cell is
// identified by its key, its position in the full grid, and the occupied keys are kept sorted. The
// samples of a cell are contiguous in `cell_items` and stay in index order.
//
// Every axis is padded with `reach` empty cells, so a neighbour is a plain key addition and never needs
// a bounds check. The memory follows the number of samples, not the size of the bounding box, so the
// only limit left is that a key has to fit in 64 bits.
//
// The grid models the `indexer` and `radius_index` capabilities of <ffcl/search/Indexer.hpp>: the sample
// range, `n_features`, `features` and a radius search. It has no k-nearest search, so it models no
// `knn_index`. `build` returns false when the grid does not apply — more than `max_features` features, a
// zero or infinite radius, a cell neighbourhood of more than `kMaxStencilOffsets` offsets, a padded grid whose keys
// would not fit in 64 bits, or one whose rows or last axis would not fit in 32 — which is the caller's signal to use a
// tree instead.

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"

#include "ffcl/common/algorithms/Sorting.hpp"
#include "ffcl/common/math/Finite.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"

#include "ffcl/datastruct/grid/CellAdjacency.hpp"
#include "ffcl/datastruct/grid/CellStencil.hpp"

#include "ffcl/search/Indexer.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ffcl::datastruct::grid {

// Above this many features the (2k+1)^d cell neighbourhood grows faster than the tree traversal it
// replaces. At four features the cell side is 0.45 of the radius and the neighbourhood has
// 7^4 = 2401 offsets: the 4-D benchmark datasets take 14 to 20 ms on the grid against 5.5 to 10 ms
// on the tree.
inline constexpr std::size_t kMaxGridFeatures = 3;

// A grid indexer: the radius capability plus the cell layout the grid phases walk.
template <typename T>
concept grid_index = ffcl::radius_index<T> && grid_cells<T>;

// `Samples` is the samples view type. Its feature extent, when static, is carried into `features_of`, so the
// distances the grid's users compute on two samples are the unrolled kernel of that count.
template <samples_view Samples>
class SparseGrid {
  public:
    using SamplesViewType = Samples;
    using DataType        = feature_type_t<Samples>;
    using IndexType       = std::size_t;

    // Cell indices are 32 bits wide, so this is the "no such cell" marker of the neighbour lookups.
    using CellType = std::uint32_t;

    static constexpr CellType kNoCell = std::numeric_limits<CellType>::max();

    // the view's static feature count, or `dynamic_extent`
    static constexpr std::size_t kNFeatures = static_n_features_v<Samples>;

    static_assert(floating_samples_view<Samples>,
                  "SparseGrid: the samples must be floating point (the cell size is the Euclidean radius over the "
                  "square root of the feature count).");
    static_assert(kNFeatures == dynamic_extent || kNFeatures <= kMaxGridFeatures,
                  "SparseGrid: a grid handles at most kMaxGridFeatures (3) features.");

    using StencilType   = CellStencil;
    using AdjacencyType = CellAdjacency;

    // Above this many cells of the padded grid the samples are bucketed with a radix sort instead of a
    // counting pass over every cell.
    static constexpr std::size_t kMaxTableCellCount = 1 << 16;

    // Above this many cell offsets the stencil is not built and `build` returns false. At the default cell size
    // that is 8 features and more (a reach of 4 cells, 9^8 offsets); 7 features have 7^7.
    static constexpr std::size_t kMaxStencilOffsets = 1 << 24;

    struct Options {
        Options() = default;

        Options& radius(const DataType& radius) {
            radius_         = radius;
            squared_radius_ = static_cast<double>(radius) * static_cast<double>(radius);
            return *this;
        }

        Options& max_features(std::size_t max_features) {
            max_features_ = max_features;
            return *this;
        }

        Options& max_table_cell_count(std::size_t max_table_cell_count) {
            max_table_cell_count_ = max_table_cell_count;
            return *this;
        }

        // the neighbourhood radius the cells are sized for
        DataType radius_ = static_cast<DataType>(1);
        // derived from `radius_`, never set by hand
        double squared_radius_ = 1.0;
        // the largest feature count the grid buckets
        std::size_t max_features_ = kMaxGridFeatures;
        // above this many padded cells the samples are bucketed by a radix sort
        std::size_t max_table_cell_count_ = kMaxTableCellCount;
    };

    SparseGrid() = default;

    explicit SparseGrid(const Options& options);

    auto set_options(const Options& options) -> SparseGrid&;

    // Bucket the samples and build the cell adjacency. Returns false when the grid cannot be built: no
    // features, more than `max_features`, a non-positive radius, or a padded grid whose keys would not fit
    // in 64 bits. The grid keeps a view of the samples, which must outlive it.
    auto build(const Samples& samples) -> bool;

    // The same with the options of this build.
    auto build(const Samples& samples, const Options& options) -> bool;

    // The features of `sample_index`, with the view's static feature extent.
    auto features(std::size_t sample_index) const -> row_span_t<Samples>;

    // The features of `sample_index`, with the feature count fixed to `NFeatures` (the view's own static count
    // by default; `dynamic_extent` for the run-time count). A caller that has dispatched on the run-time count
    // passes the count it chose.
    template <std::size_t NFeatures = kNFeatures>
    auto features_of(std::size_t sample_index) const -> std::span<const DataType, NFeatures>;

    // The `radius_index` capability: calls `visitor(neighbour_index)` for every sample strictly within
    // `squared_radius` of `sample_index`, the query sample included, and stops as soon as the visitor returns
    // true. Returns whether it stopped. The cells and their adjacency reach the grid's own radius and no further,
    // so `squared_radius` may be at most `squared_radius()`: a wider one (or a NaN) throws std::invalid_argument
    // instead of missing the samples beyond that reach.
    template <typename Visitor>
    auto radius_search(std::size_t sample_index, double squared_radius, Visitor&& visitor) const -> bool;

    auto key_of(std::size_t sample_index) const -> std::uint64_t;

    auto samples() const -> const SamplesViewType&;

    auto radius() const -> DataType;

    auto squared_radius() const -> double;

    auto n_samples() const -> std::size_t;

    auto n_features() const -> std::size_t;

    auto reach() const -> std::size_t;

    auto cells(std::size_t axis_index) const -> std::size_t;

    auto stride(std::size_t axis_index) const -> std::size_t;

    auto row_stride(std::size_t axis_index) const -> std::size_t;

    auto strides() const -> const std::vector<std::size_t>&;

    auto row_strides() const -> const std::vector<std::size_t>&;

    auto last_cells() const -> std::size_t;

    auto n_rows() const -> std::size_t;

    auto table_cells() const -> std::size_t;

    auto gap_limit() const -> double;

    // number of occupied cells
    auto size() const -> std::size_t;

    auto cell_size(std::size_t cell_index) const -> std::size_t;

    auto cell_key() const -> const std::vector<std::uint64_t>&;

    auto cell_row() const -> const std::vector<std::uint32_t>&;

    auto cell_last() const -> const std::vector<std::uint32_t>&;

    auto cell_start() const -> const std::vector<std::size_t>&;

    auto cell_items() const -> const std::vector<std::size_t>&;

    auto sample_cell() const -> const std::vector<std::size_t>&;

    // The occupied neighbours of every occupied cell, closest first.
    auto adjacency() const -> const AdjacencyType&;

    // Squared gap between two cells of one row, in cell widths, or -1 when they are further apart than
    // the reach on that axis.
    auto last_axis_gap(std::uint32_t left_cell_last, std::uint32_t right_cell_last) const -> int;

  private:
    // Squared Euclidean distance between two samples, in the grid's own feature count.
    auto squared_distance(std::size_t left_sample_index, std::size_t right_sample_index) const -> double;

    void bucket_samples();

    void bucket_samples_by_table();

    void bucket_samples_by_sort();

    Options options_;

    // The view itself is kept so that `samples()` can hand it back, which the indexer interface needs. A view
    // with only static extents has no default constructor, hence the `optional`.
    std::optional<Samples> samples_;
    // the samples' first value, cached because the hot loops read it per distance
    const DataType* data_ptr_   = nullptr;
    std::size_t     n_samples_  = 0;
    std::size_t     n_features_ = 0;
    std::size_t     reach_      = 0;
    double          cell_width_ = 0.0;
    // largest gap, in the same units as the neighbour pairs, that can still hold a sample within the
    // radius
    double                   gap_limit_ = 0.0;
    std::vector<DataType>    min_bound_;
    std::vector<std::size_t> cells_;       // cells along each axis, without the margin
    std::vector<std::size_t> stride_;      // stride of each axis in the padded grid
    std::vector<std::size_t> row_stride_;  // the same for the row space, i.e. without the last axis
    std::size_t              last_cells_ = 1;
    std::size_t              n_rows_     = 1;

    // occupied cells
    std::vector<std::uint64_t> cell_key_;     // padded key, strictly increasing
    std::vector<std::uint32_t> cell_row_;     // padded row of the cell
    std::vector<std::uint32_t> cell_last_;    // padded coordinate on the last axis
    std::vector<std::size_t>   cell_start_;   // size() + 1 offsets into cell_items_
    std::vector<std::size_t>   cell_items_;   // sample indices, grouped by cell
    std::vector<std::size_t>   sample_cell_;  // cell of every sample

    StencilType stencil_;
    // The adjacency is a pure function of the grid, so the grid owns it and rebuilds it with the grid.
    AdjacencyType adjacency_;
};

template <samples_view Samples>
SparseGrid<Samples>::SparseGrid(const Options& options) {
    set_options(options);
}

template <samples_view Samples>
auto SparseGrid<Samples>::set_options(const Options& options) -> SparseGrid& {
    options_ = options;
    return *this;
}

template <samples_view Samples>
auto SparseGrid<Samples>::build(const Samples& samples) -> bool {
    const auto n_features_value = ffcl::n_features(samples);

    // a static feature extent was checked at compile time
    if constexpr (kNFeatures == dynamic_extent) {
        if (n_features_value == 0 || n_features_value > options_.max_features_) {
            return false;
        }
    }
    // an infinite radius has no cell size: the cell width and the reach would be inf / inf
    if (!(options_.radius_ > static_cast<DataType>(0)) || !common::is_finite_value(options_.radius_)) {
        return false;
    }
    samples_    = samples;
    data_ptr_   = samples.data_handle();
    n_samples_  = ffcl::n_samples(samples);
    n_features_ = n_features_value;

    const auto radius_d  = static_cast<double>(options_.radius_);
    const auto radius_sq = radius_d * radius_d;

    // `radius()` derives this, but the field is public and a caller may have set it directly
    options_.squared_radius_ = radius_sq;

    // The cell diagonal is sqrt(n_features) * cell_width. At 0.9 of the radius it stays strictly below the
    // radius, so every pair of samples in one cell is a neighbour without a distance computation, and a
    // sample within the radius is at most `reach` cells away on each axis.
    cell_width_ = radius_d / std::sqrt(static_cast<double>(n_features_)) * 0.9;
    gap_limit_  = radius_sq / (cell_width_ * cell_width_);

    min_bound_.assign(n_features_, std::numeric_limits<DataType>::max());
    auto max_bound = std::vector<DataType>(n_features_, std::numeric_limits<DataType>::lowest());

    for (std::size_t sample_index = 0; sample_index < n_samples_; ++sample_index) {
        const auto sample_features = features(sample_index);
        for (std::size_t axis_index = 0; axis_index < n_features_; ++axis_index) {
            min_bound_[axis_index] = std::min(min_bound_[axis_index], sample_features[axis_index]);
            max_bound[axis_index]  = std::max(max_bound[axis_index], sample_features[axis_index]);
        }
    }

    // An axis of 2^62 cells or more already cannot be keyed in 64 bits, and a non-finite extent would make the
    // cast below undefined. Both fall back to the tree path, and so does an axis whose every coordinate is NaN
    // (FFCL_VALIDATE_INPUT off): its bounds keep their sentinels, and the extent is negative.
    constexpr auto kMaxCellsPerAxis = 4611686018427387904.0;  // 2^62

    cells_.assign(n_features_, 1);
    for (std::size_t axis_index = 0; axis_index < n_features_; ++axis_index) {
        // without samples the bounds keep their sentinels, whose difference is negative or infinite
        const auto extent =
            n_samples_ == 0 ? 0.0
                            : static_cast<double>(max_bound[axis_index]) - static_cast<double>(min_bound_[axis_index]);
        const auto quotient = std::floor(extent / cell_width_);
        if (!(quotient >= 0.0 && quotient < kMaxCellsPerAxis)) {
            return false;
        }
        const auto n_cells = static_cast<std::size_t>(quotient) + 1;
        cells_[axis_index] = n_cells < 1 ? 1 : n_cells;
    }

    reach_ = static_cast<std::size_t>(std::ceil(radius_d / cell_width_ - 1e-9));
    if (reach_ < 1) {
        reach_ = 1;
    }
    // The stencil enumerates every offset of [-reach, reach] on every axis. A `max_features` raised far above
    // `kMaxGridFeatures` makes that count overflow or outgrow the tree it replaces, so the grid is refused there.
    auto n_offsets = std::size_t{1};
    for (std::size_t axis_index = 0; axis_index < n_features_; ++axis_index) {
        n_offsets *= 2 * reach_ + 1;
        if (n_offsets > kMaxStencilOffsets) {
            return false;
        }
    }

    // The margin: `reach` empty cells on both sides of every axis.
    std::size_t total_cells = 1;
    for (std::size_t axis_index = 0; axis_index < n_features_; ++axis_index) {
        const auto margin = cells_[axis_index] + 2 * reach_;
        if (total_cells > std::numeric_limits<std::uint64_t>::max() / margin) {
            return false;
        }
        total_cells *= margin;
    }

    stride_.assign(n_features_, 1);
    for (std::size_t axis_index = n_features_; axis_index-- > 1;) {
        stride_[axis_index - 1] = stride_[axis_index] * (cells_[axis_index] + 2 * reach_);
    }
    last_cells_ = cells_[n_features_ - 1] + 2 * reach_;
    n_rows_     = total_cells / last_cells_;

    // A cell's row and its coordinate on the last axis are stored in 32 bits, and the row sweeps of the
    // adjacency rely on the last-axis coordinates of a row being sorted, so neither may wrap.
    if (n_rows_ > kNoCell || last_cells_ > kNoCell) {
        return false;
    }

    // A row is the cells that differ only in their last coordinate, so its strides are the cell
    // strides without the last axis and a row index is a plain sum of the first n_features - 1 coordinates.
    row_stride_.assign(n_features_ > 1 ? n_features_ - 1 : 0, 1);
    for (std::size_t axis_index = row_stride_.size(); axis_index-- > 1;) {
        row_stride_[axis_index - 1] = row_stride_[axis_index] * (cells_[axis_index] + 2 * reach_);
    }

    bucket_samples();

    stencil_.set_options(StencilType::Options()
                             .n_features(n_features_)
                             .reach(reach_)
                             .gap_limit(gap_limit_)
                             .stride(stride_)
                             .row_stride(row_stride_));

    adjacency_.build(*this, stencil_);

    return true;
}

template <samples_view Samples>
auto SparseGrid<Samples>::build(const Samples& samples, const Options& options) -> bool {
    set_options(options);
    return build(samples);
}

template <samples_view Samples>
auto SparseGrid<Samples>::features(const std::size_t sample_index) const -> row_span_t<Samples> {
    return ffcl::row(*samples_, sample_index);
}

template <samples_view Samples>
template <std::size_t NFeatures>
auto SparseGrid<Samples>::features_of(const std::size_t sample_index) const -> std::span<const DataType, NFeatures> {
    const std::size_t n_features_value = NFeatures != dynamic_extent ? NFeatures : n_features_;
    return std::span<const DataType, NFeatures>(data_ptr_ + sample_index * n_features_value, n_features_value);
}

template <samples_view Samples>
template <typename Visitor>
auto SparseGrid<Samples>::radius_search(const std::size_t sample_index,
                                        const double      squared_radius,
                                        Visitor&&         visitor) const -> bool {
    // A NaN radius is tested on its bits: under -ffast-math the comparison alone would let it through.
    if (!common::is_finite_value(squared_radius) || !(squared_radius <= options_.squared_radius_)) {
        throw std::invalid_argument(
            "FFCL: a grid answers radius searches up to the radius it was built with, not a wider one.");
    }
    auto visitor_ref = std::forward<Visitor>(visitor);

    // the own cell first: its samples are the closest ones the grid can offer
    const auto cell_index = sample_cell_[sample_index];

    for (auto item_index = cell_start_[cell_index]; item_index < cell_start_[cell_index + 1]; ++item_index) {
        const auto neighbour_index = cell_items_[item_index];

        if (squared_distance(sample_index, neighbour_index) < squared_radius && visitor_ref(neighbour_index)) {
            return true;
        }
    }
    for (auto neighbour_it = adjacency_.neighbour_start()[cell_index];
         neighbour_it < adjacency_.neighbour_start()[cell_index + 1];
         ++neighbour_it) {
        const auto neighbour_cell_index = adjacency_.neighbour_cells()[neighbour_it];

        for (auto item_index = cell_start_[neighbour_cell_index]; item_index < cell_start_[neighbour_cell_index + 1];
             ++item_index) {
            const auto neighbour_index = cell_items_[item_index];

            if (squared_distance(sample_index, neighbour_index) < squared_radius && visitor_ref(neighbour_index)) {
                return true;
            }
        }
    }
    return false;
}

template <samples_view Samples>
auto SparseGrid<Samples>::squared_distance(const std::size_t left_sample_index,
                                           const std::size_t right_sample_index) const -> double {
    return static_cast<double>(
        common::math::heuristics::squared_auto_distance(features(left_sample_index), features(right_sample_index)));
}

template <samples_view Samples>
auto SparseGrid<Samples>::key_of(const std::size_t sample_index) const -> std::uint64_t {
    const auto sample_features = features(sample_index);

    auto key = std::uint64_t{0};
    for (std::size_t axis_index = 0; axis_index < n_features_; ++axis_index) {
        const auto quotient =
            (static_cast<double>(sample_features[axis_index]) - static_cast<double>(min_bound_[axis_index])) /
            cell_width_;
        // written so that a NaN coordinate (FFCL_VALIDATE_INPUT off) takes cell 0 instead of being converted
        auto coordinate_index = quotient > 0.0 ? static_cast<std::size_t>(quotient) : std::size_t{0};
        if (coordinate_index >= cells_[axis_index]) {
            coordinate_index = cells_[axis_index] - 1;
        }
        key += static_cast<std::uint64_t>(coordinate_index + reach_) * stride_[axis_index];
    }
    return key;
}

template <samples_view Samples>
auto SparseGrid<Samples>::last_axis_gap(const std::uint32_t left_cell_last, const std::uint32_t right_cell_last) const
    -> int {
    const auto difference = static_cast<std::ptrdiff_t>(left_cell_last) - static_cast<std::ptrdiff_t>(right_cell_last);
    const auto distance   = difference < 0 ? -difference : difference;
    if (distance > static_cast<std::ptrdiff_t>(reach_)) {
        return -1;
    }
    const auto outside = distance > 1 ? distance - 1 : 0;
    return static_cast<int>(outside * outside);
}

template <samples_view Samples>
auto SparseGrid<Samples>::samples() const -> const SamplesViewType& {
    return *samples_;
}

template <samples_view Samples>
auto SparseGrid<Samples>::radius() const -> DataType {
    return options_.radius_;
}

template <samples_view Samples>
auto SparseGrid<Samples>::squared_radius() const -> double {
    return options_.squared_radius_;
}

template <samples_view Samples>
auto SparseGrid<Samples>::n_samples() const -> std::size_t {
    return n_samples_;
}

template <samples_view Samples>
auto SparseGrid<Samples>::n_features() const -> std::size_t {
    return n_features_;
}

template <samples_view Samples>
auto SparseGrid<Samples>::reach() const -> std::size_t {
    return reach_;
}

template <samples_view Samples>
auto SparseGrid<Samples>::cells(const std::size_t axis_index) const -> std::size_t {
    return cells_[axis_index];
}

template <samples_view Samples>
auto SparseGrid<Samples>::stride(const std::size_t axis_index) const -> std::size_t {
    return stride_[axis_index];
}

template <samples_view Samples>
auto SparseGrid<Samples>::row_stride(const std::size_t axis_index) const -> std::size_t {
    return row_stride_[axis_index];
}

template <samples_view Samples>
auto SparseGrid<Samples>::strides() const -> const std::vector<std::size_t>& {
    return stride_;
}

template <samples_view Samples>
auto SparseGrid<Samples>::row_strides() const -> const std::vector<std::size_t>& {
    return row_stride_;
}

template <samples_view Samples>
auto SparseGrid<Samples>::last_cells() const -> std::size_t {
    return last_cells_;
}

template <samples_view Samples>
auto SparseGrid<Samples>::n_rows() const -> std::size_t {
    return n_rows_;
}

template <samples_view Samples>
auto SparseGrid<Samples>::table_cells() const -> std::size_t {
    return n_rows_ * last_cells_;
}

template <samples_view Samples>
auto SparseGrid<Samples>::gap_limit() const -> double {
    return gap_limit_;
}

template <samples_view Samples>
auto SparseGrid<Samples>::size() const -> std::size_t {
    return cell_key_.size();
}

template <samples_view Samples>
auto SparseGrid<Samples>::cell_size(const std::size_t cell_index) const -> std::size_t {
    return cell_start_[cell_index + 1] - cell_start_[cell_index];
}

template <samples_view Samples>
auto SparseGrid<Samples>::cell_key() const -> const std::vector<std::uint64_t>& {
    return cell_key_;
}

template <samples_view Samples>
auto SparseGrid<Samples>::cell_row() const -> const std::vector<std::uint32_t>& {
    return cell_row_;
}

template <samples_view Samples>
auto SparseGrid<Samples>::cell_last() const -> const std::vector<std::uint32_t>& {
    return cell_last_;
}

template <samples_view Samples>
auto SparseGrid<Samples>::cell_start() const -> const std::vector<std::size_t>& {
    return cell_start_;
}

template <samples_view Samples>
auto SparseGrid<Samples>::cell_items() const -> const std::vector<std::size_t>& {
    return cell_items_;
}

template <samples_view Samples>
auto SparseGrid<Samples>::sample_cell() const -> const std::vector<std::size_t>& {
    return sample_cell_;
}

template <samples_view Samples>
auto SparseGrid<Samples>::adjacency() const -> const AdjacencyType& {
    return adjacency_;
}

template <samples_view Samples>
void SparseGrid<Samples>::bucket_samples() {
    // a rebuild replaces the previous bucketing instead of appending to it
    cell_key_.clear();
    cell_row_.clear();
    cell_last_.clear();
    cell_start_.clear();
    sample_cell_.resize(n_samples_);
    cell_items_.resize(n_samples_);

    if (table_cells() <= options_.max_table_cell_count_) {
        bucket_samples_by_table();
    } else {
        bucket_samples_by_sort();
    }
}

template <samples_view Samples>
void SparseGrid<Samples>::bucket_samples_by_table() {
    // Small grid: one counting pass over every cell of the padded space. The samples of a cell end up
    // contiguous and in index order, and the occupied cells come out sorted by key.
    auto sample_order = std::vector<std::size_t>(n_samples_);
    std::iota(sample_order.begin(), sample_order.end(), std::size_t{0});
    for (std::size_t sample_index = 0; sample_index < n_samples_; ++sample_index) {
        sample_cell_[sample_index] = static_cast<std::size_t>(key_of(sample_index));
    }

    const auto cell_start = common::algorithms::counting_sort_by_key(
        table_cells(),
        sample_order,
        [&](const std::size_t sample_index) { return sample_cell_[sample_index]; },
        [](const std::size_t sample_index) { return sample_index; },
        cell_items_);

    cell_key_.reserve(n_samples_);
    cell_start_.reserve(n_samples_ + 1);
    cell_row_.reserve(n_samples_);
    cell_last_.reserve(n_samples_);

    for (std::size_t cell_index = 0; cell_index < table_cells(); ++cell_index) {
        if (cell_start[cell_index + 1] == cell_start[cell_index]) {
            continue;
        }
        cell_key_.push_back(cell_index);
        cell_start_.push_back(cell_start[cell_index]);
        cell_row_.push_back(static_cast<std::uint32_t>(cell_index / last_cells_));
        cell_last_.push_back(static_cast<std::uint32_t>(cell_index % last_cells_));
        // the table index was the cell index; the compact one is what the phases use
        for (auto item_index = cell_start[cell_index]; item_index < cell_start[cell_index + 1]; ++item_index) {
            sample_cell_[cell_items_[item_index]] = cell_key_.size() - 1;
        }
    }
    cell_start_.push_back(n_samples_);
}

template <samples_view Samples>
void SparseGrid<Samples>::bucket_samples_by_sort() {
    // Large grid: a stable radix sort of the samples by key, so the samples of a cell keep their index
    // order.
    auto keys = std::vector<std::uint64_t>(n_samples_);
    for (std::size_t sample_index = 0; sample_index < n_samples_; ++sample_index) {
        keys[sample_index] = key_of(sample_index);
    }

    auto sample_order = std::vector<std::size_t>(n_samples_);
    auto order_buffer = std::vector<std::size_t>(n_samples_);
    std::iota(sample_order.begin(), sample_order.end(), std::size_t{0});

    common::algorithms::stable_radix_sort_by_key(keys, sample_order, order_buffer);

    cell_key_.reserve(n_samples_);
    cell_start_.reserve(n_samples_ + 1);
    cell_row_.reserve(n_samples_);
    cell_last_.reserve(n_samples_);

    cell_start_.push_back(0);
    for (std::size_t position_index = 0; position_index < n_samples_; ++position_index) {
        const auto sample_index = sample_order[position_index];
        const auto key          = keys[sample_index];
        if (position_index == 0 || key != keys[sample_order[position_index - 1]]) {
            if (position_index != 0) {
                cell_start_.push_back(position_index);
            }
            cell_key_.push_back(key);
            cell_row_.push_back(static_cast<std::uint32_t>(key / last_cells_));
            cell_last_.push_back(static_cast<std::uint32_t>(key % last_cells_));
        }
        sample_cell_[sample_index] = cell_key_.size() - 1;
    }
    cell_start_.push_back(n_samples_);

    for (std::size_t position_index = 0; position_index < n_samples_; ++position_index) {
        cell_items_[position_index] = sample_order[position_index];
    }
}

}  // namespace ffcl::datastruct::grid
