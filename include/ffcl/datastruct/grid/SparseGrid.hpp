#pragma once

// A sparse grid over a flat sample array.
//
// The samples are bucketed into cells whose diagonal is below the radius, so every pair of samples in
// one cell is a neighbour without a distance computation. Only the occupied cells are stored: a cell is
// identified by its key, its position in the full grid, and the occupied keys are kept sorted. The
// samples of a cell are contiguous in `cell_items` and stay in index order.
//
// Every axis is padded with `reach` empty cells, so a neighbour is a plain key addition and never needs
// a bounds check. The memory follows the number of samples, not the size of the bounding box, so the
// only limit left is that a key has to fit in 64 bits.

#include "ffcl/common/Utils.hpp"

#include "ffcl/common/algorithms/Sorting.hpp"

#include "ffcl/datastruct/grid/Constants.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>

namespace ffcl::datastruct::grid {

template <typename SamplesIterator>
class SparseGrid {
  public:
    using SamplesIteratorType = SamplesIterator;
    using DataType            = typename std::iterator_traits<SamplesIterator>::value_type;

    static_assert(common::is_random_access_iterator_v<SamplesIteratorType>,
                  "SamplesIterator must be a random access iterator");
    static_assert(std::is_arithmetic_v<DataType>, "the feature type must be arithmetic");

    // Cell indices are 32 bits wide, so this is the "no such cell" marker of the neighbour lookups.
    using CellType                    = std::uint32_t;
    static constexpr CellType kNoCell = std::numeric_limits<CellType>::max();

    // Above this many cells of the padded grid the samples are bucketed with a radix sort instead of a
    // counting pass over every cell.
    static constexpr std::size_t kMaxTableCellCount = 1 << 16;

    // The stencil enumerates every cell offset of [-reach, reach] on every axis. Above this many offsets (eight
    // features and more at the default cell size) the grid is not built and `build` returns false.
    static constexpr std::size_t kMaxStencilOffsets = std::size_t{1} << 24;

    struct Options {
        // The radius the cells are sized for. `squared_radius_` is derived once here so that the
        // neighbour test never squares it again.
        Options& radius(DataType radius) {
            radius_         = radius;
            squared_radius_ = static_cast<double>(radius) * static_cast<double>(radius);
            return *this;
        }

        // The largest feature count the grid is built for. A grid whose cell neighbourhood grows faster
        // than the tree traversal it replaces is not worth building.
        Options& max_features(std::size_t max_features) {
            max_features_ = max_features;
            return *this;
        }

        static constexpr DataType default_radius() {
            if constexpr (std::is_floating_point_v<DataType>) {
                return static_cast<DataType>(0.1);
            } else {
                return static_cast<DataType>(1);
            }
        }

        DataType    radius_         = default_radius();
        double      squared_radius_ = static_cast<double>(radius_) * static_cast<double>(radius_);
        std::size_t max_features_   = kMaxGridFeatures;
    };

    // Bucket the samples. Returns false when the grid cannot be built: integral features, no features, more
    // than `options.max_features_`, a non-positive radius, a cell neighbourhood of more than
    // `kMaxStencilOffsets` offsets, a padded grid whose keys would not fit in 64 bits, or one whose rows or
    // last-axis coordinates would not fit in the 32 bits they are stored in.
    //
    // Integral features are ranked by the Manhattan distance, but the cells are sized for the Euclidean one
    // (their diagonal is below the radius, so every pair of samples in one cell is a neighbour pair): a
    // Manhattan diagonal is up to sqrt(n_features) times longer, so the grid would report samples beyond the
    // radius as neighbours.
    auto build(SamplesIterator samples_range_first,
               SamplesIterator samples_range_last,
               std::size_t     n_features,
               const Options&  options = Options()) -> bool;

    auto samples_range_first() const -> SamplesIterator {
        return samples_range_first_;
    }

    auto n_samples() const -> std::size_t {
        return n_samples_;
    }

    auto dim() const -> std::size_t {
        return dim_;
    }

    auto radius() const -> DataType {
        return radius_;
    }

    auto squared_radius() const -> double {
        return squared_radius_;
    }

    auto features_of(std::size_t sample_index) const -> SamplesIterator {
        return samples_range_first_ + static_cast<std::ptrdiff_t>(sample_index * dim_);
    }

    auto key_of(std::size_t sample_index) const -> std::uint64_t;

    auto reach() const -> std::size_t {
        return reach_;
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

    auto cell_size(std::size_t cell_index) const -> std::size_t {
        return cell_start_[cell_index + 1] - cell_start_[cell_index];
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
    auto last_axis_gap(std::uint32_t left_cell, std::uint32_t right_cell) const -> int;

  private:
    void bucket_samples();
    void bucket_samples_by_table();
    void bucket_samples_by_sort();

    SamplesIterator samples_range_first_{};
    std::size_t     n_samples_      = 0;
    std::size_t     dim_            = 0;
    std::size_t     reach_          = 0;
    DataType        radius_         = DataType{};
    double          squared_radius_ = 0.0;
    double          cell_width_     = 0.0;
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
};

template <typename SamplesIterator>
auto SparseGrid<SamplesIterator>::build(const SamplesIterator samples_range_first,
                                        const SamplesIterator samples_range_last,
                                        const std::size_t     n_features,
                                        const Options&        options) -> bool {
    // A non-finite radius is not a grid: the cell width below would be infinite and the reach derived from
    // it a NaN, which the cast to std::size_t cannot represent.
    if (!std::is_floating_point_v<DataType> || n_features == 0 || n_features > options.max_features_ ||
        !(options.radius_ > static_cast<DataType>(0)) || !common::is_finite_value(options.radius_) ||
        static_cast<std::size_t>(std::distance(samples_range_first, samples_range_last)) % n_features != 0) {
        return false;
    }

    samples_range_first_ = samples_range_first;
    n_samples_      = static_cast<std::size_t>(std::distance(samples_range_first, samples_range_last)) / n_features;
    dim_            = n_features;
    radius_         = options.radius_;
    squared_radius_ = options.squared_radius_;

    if (n_samples_ == 0) {
        return false;
    }

    const auto radius_d = static_cast<double>(radius_);

    // The cell diagonal is sqrt(dim) * cell_width. At 0.9 of the radius it stays strictly below the
    // radius, so every pair of samples in one cell is a neighbour without a distance computation, and
    // a sample within the radius is at most `reach` cells away on each axis.
    cell_width_ = radius_d / std::sqrt(static_cast<double>(dim_)) * 0.9;
    gap_limit_  = squared_radius_ / (cell_width_ * cell_width_);

    min_bound_.assign(dim_, std::numeric_limits<DataType>::max());
    auto max_bound = std::vector<DataType>(dim_, std::numeric_limits<DataType>::lowest());

    for (std::size_t sample_index = 0; sample_index < n_samples_; ++sample_index) {
        const auto features = features_of(sample_index);
        for (std::size_t axis = 0; axis < dim_; ++axis) {
            min_bound_[axis] = std::min(min_bound_[axis], features[axis]);
            max_bound[axis]  = std::max(max_bound[axis], features[axis]);
        }
    }

    cells_.assign(dim_, 1);
    for (std::size_t axis = 0; axis < dim_; ++axis) {
        const auto extent  = static_cast<double>(max_bound[axis]) - static_cast<double>(min_bound_[axis]);
        const auto n_cells = std::floor(extent / cell_width_);
        // More cells than a key can hold (and than the cast below can represent): leave it to the tree. An
        // axis whose coordinates are all NaN keeps its inverted initial bounds, a negative count: refused too.
        if (!(n_cells >= 0.0 && n_cells < static_cast<double>(std::uint64_t{1} << 62))) {
            return false;
        }
        const auto count = static_cast<std::size_t>(n_cells) + 1;
        cells_[axis]     = count < 1 ? 1 : count;
    }

    reach_ = static_cast<std::size_t>(std::ceil(radius_d / cell_width_ - 1e-9));
    if (reach_ < 1) {
        reach_ = 1;
    }
    // A `max_features` raised above `kMaxGridFeatures` makes the (2 reach + 1)^d offsets the stencil enumerates
    // outgrow the tree the grid replaces, then the memory, then std::size_t: the grid is refused there.
    auto n_offsets = std::size_t{1};
    for (std::size_t axis = 0; axis < dim_; ++axis) {
        n_offsets *= 2 * reach_ + 1;
        if (n_offsets > kMaxStencilOffsets) {
            return false;
        }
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

    // `cell_row_` and `cell_last_` hold a row and a last-axis coordinate in 32 bits. A longer last axis
    // would wrap its coordinates, and the adjacency, which sweeps a row in last-axis order, would then
    // miss the neighbours on either side of the wrap.
    if (n_rows_ > kNoCell || last_cells_ > kNoCell) {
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

template <typename SamplesIterator>
auto SparseGrid<SamplesIterator>::key_of(const std::size_t sample_index) const -> std::uint64_t {
    const auto features = features_of(sample_index);

    auto key = std::uint64_t{0};
    for (std::size_t axis = 0; axis < dim_; ++axis) {
        const auto quotient =
            (static_cast<double>(features[axis]) - static_cast<double>(min_bound_[axis])) / cell_width_;
        // written so that a NaN coordinate (possible with FFCL_VALIDATE_INPUT off) takes cell 0 instead of
        // being converted, which is undefined behaviour
        auto coordinate = quotient > 0.0 ? static_cast<std::size_t>(quotient) : std::size_t{0};
        if (coordinate >= cells_[axis]) {
            coordinate = cells_[axis] - 1;
        }
        key += static_cast<std::uint64_t>(coordinate + reach_) * stride_[axis];
    }
    return key;
}

template <typename SamplesIterator>
auto SparseGrid<SamplesIterator>::last_axis_gap(const std::uint32_t left_cell, const std::uint32_t right_cell) const
    -> int {
    const auto difference = static_cast<std::ptrdiff_t>(left_cell) - static_cast<std::ptrdiff_t>(right_cell);
    const auto distance   = difference < 0 ? -difference : difference;
    if (distance > static_cast<std::ptrdiff_t>(reach_)) {
        return -1;
    }
    const auto outside = distance > 1 ? distance - 1 : 0;
    return static_cast<int>(outside * outside);
}

template <typename SamplesIterator>
void SparseGrid<SamplesIterator>::bucket_samples() {
    sample_cell_.resize(n_samples_);
    cell_items_.resize(n_samples_);

    if (table_cells() <= kMaxTableCellCount) {
        bucket_samples_by_table();
    } else {
        bucket_samples_by_sort();
    }
}

template <typename SamplesIterator>
void SparseGrid<SamplesIterator>::bucket_samples_by_table() {
    // Small grid: one counting pass over every cell of the padded space. The samples of a cell end up
    // contiguous and in index order, and the occupied cells come out sorted by key.
    auto order = std::vector<std::size_t>(n_samples_);
    std::iota(order.begin(), order.end(), std::size_t{0});
    for (std::size_t sample_index = 0; sample_index < n_samples_; ++sample_index) {
        sample_cell_[sample_index] = static_cast<std::size_t>(key_of(sample_index));
    }

    const auto cell_start = common::algorithms::counting_sort_by_key(
        table_cells(),
        order,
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

template <typename SamplesIterator>
void SparseGrid<SamplesIterator>::bucket_samples_by_sort() {
    // Large grid: a stable radix sort of the samples by key, so the samples of a cell keep their index
    // order.
    auto keys = std::vector<std::uint64_t>(n_samples_);
    for (std::size_t sample_index = 0; sample_index < n_samples_; ++sample_index) {
        keys[sample_index] = key_of(sample_index);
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
        const auto sample_index = order[position];
        const auto key          = keys[sample_index];
        if (position == 0 || key != keys[order[position - 1]]) {
            if (position != 0) {
                cell_start_.push_back(position);
            }
            cell_key_.push_back(key);
            cell_row_.push_back(static_cast<std::uint32_t>(key / last_cells_));
            cell_last_.push_back(static_cast<std::uint32_t>(key % last_cells_));
        }
        sample_cell_[sample_index] = cell_key_.size() - 1;
    }
    cell_start_.push_back(n_samples_);

    for (std::size_t position = 0; position < n_samples_; ++position) {
        cell_items_[position] = order[position];
    }
}

}  // namespace ffcl::datastruct::grid
