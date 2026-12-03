#pragma once

// A sparse grid over a samples view.
//
// The samples are bucketed into cells whose diagonal is below the radius, so every pair of samples in
// one cell is a neighbour without a distance computation. Only the occupied cells are stored: a cell is
// identified by its key, its position in the full grid, and the occupied keys are kept sorted. The
// samples of a cell are contiguous in `cell_items` and stay in index order.
//
// Every axis is padded with `reach` empty cells, so a neighbour is a plain key addition and never needs
// a bounds check. The memory follows the number of samples, not the size of the bounding box, so the
// only limit left is that a key has to fit in 64 bits.

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"

#include "ffcl/common/algorithms/Sorting.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

namespace ffcl::datastruct::grid {

// Above this many features the (2k+1)^d cell neighbourhood grows faster than the tree traversal it
// replaces. At four features the cell side is 0.45 of the radius and the neighbourhood has
// 7^4 = 2401 offsets: the 4-D benchmark datasets take 14 to 20 ms on the grid against 5.5 to 10 ms
// on the tree.
inline constexpr std::size_t kMaxGridFeatures = 3;

// `Samples` is the samples view type. Its feature extent, when static, is carried into `features_of`, so the
// distances the grid's users compute on two samples are the unrolled kernel of that count.
template <samples_view Samples>
class SparseGrid {
  public:
    using SamplesViewType = Samples;
    using DataType        = feature_type_t<Samples>;

    static_assert(floating_samples_view<Samples>,
                  "SparseGrid: the samples must be floating point (the cell size is the Euclidean radius over the "
                  "square root of the feature count).");

    // the view's static feature count, or `dynamic_extent`
    static constexpr std::size_t kNFeatures = static_n_features_v<Samples>;

    static_assert(kNFeatures == dynamic_extent || kNFeatures <= grid::kMaxGridFeatures,
                  "SparseGrid: a grid handles at most kMaxGridFeatures (3) features.");

    // Cell indices are 32 bits wide, so this is the "no such cell" marker of the neighbour lookups.
    using CellType = std::uint32_t;
    static constexpr CellType kNoCell = std::numeric_limits<CellType>::max();

    static constexpr std::size_t kMaxGridFeatures = grid::kMaxGridFeatures;

    // Above this many cells of the padded grid the samples are bucketed with a radix sort instead of a
    // counting pass over every cell.
    static constexpr std::size_t kMaxTableCellCount = 1 << 16;

    // Bucket the samples. Returns false when the grid cannot be built: no features, more than
    // `kMaxGridFeatures`, or a padded grid whose keys would not fit in 64 bits. The grid keeps a view of the
    // samples, which must outlive it.
    auto build(const Samples& samples, DataType radius) -> bool;

    // The features of `sample`, with the feature count fixed to `NFeatures` (the view's own static count by
    // default; `dynamic_extent` for the run-time count). A caller that has dispatched on the run-time count
    // passes the count it chose.
    template <std::size_t NFeatures = kNFeatures>
    auto features_of(std::size_t sample) const -> std::span<const DataType, NFeatures> {
        const std::size_t n_features = NFeatures != dynamic_extent ? NFeatures : dim_;
        return std::span<const DataType, NFeatures>(data_ + sample * n_features, n_features);
    }

    auto key_of(std::size_t sample) const -> std::uint64_t;

    auto dim() const -> std::size_t {
        return dim_;
    }

    auto reach() const -> std::size_t {
        return reach_;
    }

    auto n_samples() const -> std::size_t {
        return n_samples_;
    }

    auto cells(std::size_t axis) const -> std::size_t {
        return cells_[axis];
    }

    auto stride(std::size_t axis) const -> std::size_t {
        return stride_[axis];
    }

    auto row_stride(std::size_t axis) const -> std::size_t {
        return row_stride_[axis];
    }

    auto strides() const -> const std::vector<std::size_t>& {
        return stride_;
    }

    auto row_strides() const -> const std::vector<std::size_t>& {
        return row_stride_;
    }

    auto last_cells() const -> std::size_t {
        return last_cells_;
    }

    auto n_rows() const -> std::size_t {
        return n_rows_;
    }

    auto table_cells() const -> std::size_t {
        return n_rows_ * last_cells_;
    }

    auto gap_limit() const -> double {
        return gap_limit_;
    }

    // number of occupied cells
    auto size() const -> std::size_t {
        return cell_key_.size();
    }

    auto cell_size(std::size_t cell) const -> std::size_t {
        return cell_start_[cell + 1] - cell_start_[cell];
    }

    auto cell_key() const -> const std::vector<std::uint64_t>& {
        return cell_key_;
    }

    auto cell_row() const -> const std::vector<std::uint32_t>& {
        return cell_row_;
    }

    auto cell_last() const -> const std::vector<std::uint32_t>& {
        return cell_last_;
    }

    auto cell_start() const -> const std::vector<std::size_t>& {
        return cell_start_;
    }

    auto cell_items() const -> const std::vector<std::size_t>& {
        return cell_items_;
    }

    auto sample_cell() const -> const std::vector<std::size_t>& {
        return sample_cell_;
    }

    // Squared gap between two cells of one row, in cell widths, or -1 when they are further apart than
    // the reach on that axis.
    auto last_axis_gap(std::uint32_t left, std::uint32_t right) const -> int;

  private:
    void bucket_samples();
    void bucket_samples_by_table();
    void bucket_samples_by_sort();

    // The samples' first value. The view itself is not kept: a view with only static extents has no default
    // constructor, and the grid is built after it is constructed.
    const DataType* data_      = nullptr;
    std::size_t     n_samples_ = 0;
    std::size_t     dim_       = 0;
    std::size_t     reach_     = 0;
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
    std::vector<std::uint64_t> cell_key_;    // padded key, strictly increasing
    std::vector<std::uint32_t> cell_row_;    // padded row of the cell
    std::vector<std::uint32_t> cell_last_;   // padded coordinate on the last axis
    std::vector<std::size_t>   cell_start_;  // size() + 1 offsets into cell_items_
    std::vector<std::size_t>   cell_items_;  // sample indices, grouped by cell
    std::vector<std::size_t>   sample_cell_;  // cell of every sample
};

template <samples_view Samples>
auto SparseGrid<Samples>::build(const Samples& samples, const DataType radius) -> bool {
    const auto n_features = ffcl::n_features(samples);

    // a static feature extent was checked at compile time
    if constexpr (kNFeatures == dynamic_extent) {
        if (n_features == 0 || n_features > kMaxGridFeatures) {
            return false;
        }
    }
    data_      = samples.data_handle();
    n_samples_ = ffcl::n_samples(samples);
    dim_       = n_features;

    const auto radius_d  = static_cast<double>(radius);
    const auto radius_sq = radius_d * radius_d;

    // The cell diagonal is sqrt(dim) * cell_width. At 0.9 of the radius it stays strictly below the
    // radius, so every pair of samples in one cell is a neighbour without a distance computation, and
    // a sample within the radius is at most `reach` cells away on each axis.
    cell_width_ = radius_d / std::sqrt(static_cast<double>(dim_)) * 0.9;
    gap_limit_  = radius_sq / (cell_width_ * cell_width_);

    min_bound_.assign(dim_, std::numeric_limits<DataType>::max());
    auto max_bound = std::vector<DataType>(dim_, std::numeric_limits<DataType>::lowest());

    for (std::size_t sample = 0; sample < n_samples_; ++sample) {
        const auto features = features_of(sample);
        for (std::size_t axis = 0; axis < dim_; ++axis) {
            min_bound_[axis] = std::min(min_bound_[axis], features[axis]);
            max_bound[axis]  = std::max(max_bound[axis], features[axis]);
        }
    }

    cells_.assign(dim_, 1);
    for (std::size_t axis = 0; axis < dim_; ++axis) {
        const auto extent = static_cast<double>(max_bound[axis]) - static_cast<double>(min_bound_[axis]);
        const auto count  = static_cast<std::size_t>(std::floor(extent / cell_width_)) + 1;
        cells_[axis]      = count < 1 ? 1 : count;
    }

    reach_ = static_cast<std::size_t>(std::ceil(radius_d / cell_width_ - 1e-9));
    if (reach_ < 1) {
        reach_ = 1;
    }

    // The margin: `reach` empty cells on both sides of every axis.
    std::size_t total = 1;
    for (std::size_t axis = 0; axis < dim_; ++axis) {
        const auto margin = cells_[axis] + 2 * reach_;
        if (total > std::numeric_limits<std::uint64_t>::max() / margin) {
            return false;
        }
        total *= margin;
    }

    stride_.assign(dim_, 1);
    for (std::size_t axis = dim_; axis-- > 1;) {
        stride_[axis - 1] = stride_[axis] * (cells_[axis] + 2 * reach_);
    }
    last_cells_ = cells_[dim_ - 1] + 2 * reach_;
    n_rows_     = total / last_cells_;

    if (n_rows_ > kNoCell) {
        return false;
    }

    // A row is the cells that differ only in their last coordinate, so its strides are the cell
    // strides without the last axis and a row index is a plain sum of the first dim - 1 coordinates.
    row_stride_.assign(dim_ > 1 ? dim_ - 1 : 0, 1);
    for (std::size_t axis = row_stride_.size(); axis-- > 1;) {
        row_stride_[axis - 1] = row_stride_[axis] * (cells_[axis] + 2 * reach_);
    }

    bucket_samples();

    return true;
}

template <samples_view Samples>
auto SparseGrid<Samples>::key_of(const std::size_t sample) const -> std::uint64_t {
    const auto features = features_of(sample);

    auto key = std::uint64_t{0};
    for (std::size_t axis = 0; axis < dim_; ++axis) {
        const auto quotient = (static_cast<double>(features[axis]) - static_cast<double>(min_bound_[axis])) / cell_width_;
        auto       coordinate = quotient <= 0.0 ? std::size_t{0} : static_cast<std::size_t>(quotient);
        if (coordinate >= cells_[axis]) {
            coordinate = cells_[axis] - 1;
        }
        key += static_cast<std::uint64_t>(coordinate + reach_) * stride_[axis];
    }
    return key;
}

template <samples_view Samples>
auto SparseGrid<Samples>::last_axis_gap(const std::uint32_t left,
                                                          const std::uint32_t right) const -> int {
    const auto difference = static_cast<std::ptrdiff_t>(left) - static_cast<std::ptrdiff_t>(right);
    const auto distance   = difference < 0 ? -difference : difference;
    if (distance > static_cast<std::ptrdiff_t>(reach_)) {
        return -1;
    }
    const auto outside = distance > 1 ? distance - 1 : 0;
    return static_cast<int>(outside * outside);
}

template <samples_view Samples>
void SparseGrid<Samples>::bucket_samples() {
    sample_cell_.resize(n_samples_);
    cell_items_.resize(n_samples_);

    if (table_cells() <= kMaxTableCellCount) {
        bucket_samples_by_table();
    } else {
        bucket_samples_by_sort();
    }
}

template <samples_view Samples>
void SparseGrid<Samples>::bucket_samples_by_table() {
    // Small grid: one counting pass over every cell of the padded space. The samples of a cell end up
    // contiguous and in index order, and the occupied cells come out sorted by key.
    auto order = std::vector<std::size_t>(n_samples_);
    std::iota(order.begin(), order.end(), std::size_t{0});
    for (std::size_t sample = 0; sample < n_samples_; ++sample) {
        sample_cell_[sample] = static_cast<std::size_t>(key_of(sample));
    }

    const auto cell_start = common::algorithms::counting_sort_by_key(
        table_cells(),
        order,
        [&](const std::size_t sample) { return sample_cell_[sample]; },
        [](const std::size_t sample) { return sample; },
        cell_items_);

    cell_key_.reserve(n_samples_);
    cell_start_.reserve(n_samples_ + 1);
    cell_row_.reserve(n_samples_);
    cell_last_.reserve(n_samples_);

    for (std::size_t cell = 0; cell < table_cells(); ++cell) {
        if (cell_start[cell + 1] == cell_start[cell]) {
            continue;
        }
        cell_key_.push_back(cell);
        cell_start_.push_back(cell_start[cell]);
        cell_row_.push_back(static_cast<std::uint32_t>(cell / last_cells_));
        cell_last_.push_back(static_cast<std::uint32_t>(cell % last_cells_));
        // the table index was the cell index; the compact one is what the phases use
        for (auto item = cell_start[cell]; item < cell_start[cell + 1]; ++item) {
            sample_cell_[cell_items_[item]] = cell_key_.size() - 1;
        }
    }
    cell_start_.push_back(n_samples_);
}

template <samples_view Samples>
void SparseGrid<Samples>::bucket_samples_by_sort() {
    // Large grid: a stable radix sort of the samples by key, so the samples of a cell keep their index
    // order.
    auto keys = std::vector<std::uint64_t>(n_samples_);
    for (std::size_t sample = 0; sample < n_samples_; ++sample) {
        keys[sample] = key_of(sample);
    }

    auto order  = std::vector<std::size_t>(n_samples_);
    auto buffer = std::vector<std::size_t>(n_samples_);
    std::iota(order.begin(), order.end(), std::size_t{0});

    common::algorithms::stable_radix_sort_by_key(keys, order, buffer);

    cell_key_.reserve(n_samples_);
    cell_start_.reserve(n_samples_ + 1);
    cell_row_.reserve(n_samples_);
    cell_last_.reserve(n_samples_);

    cell_start_.push_back(0);
    for (std::size_t position = 0; position < n_samples_; ++position) {
        const auto sample = order[position];
        const auto key    = keys[sample];
        if (position == 0 || key != keys[order[position - 1]]) {
            if (position != 0) {
                cell_start_.push_back(position);
            }
            cell_key_.push_back(key);
            cell_row_.push_back(static_cast<std::uint32_t>(key / last_cells_));
            cell_last_.push_back(static_cast<std::uint32_t>(key % last_cells_));
        }
        sample_cell_[sample] = cell_key_.size() - 1;
    }
    cell_start_.push_back(n_samples_);

    for (std::size_t position = 0; position < n_samples_; ++position) {
        cell_items_[position] = order[position];
    }
}

}  // namespace ffcl::datastruct::grid
