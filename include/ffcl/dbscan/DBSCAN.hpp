#pragma once

#include "ffcl/common/Utils.hpp"

#include "ffcl/search/buffer/Unsorted.hpp"

#include "ffcl/datastruct/bounds/Ball.hpp"

#include "ffcl/search/Search.hpp"

#include "ffcl/datastruct/ConcurrentUnionFind.hpp"

#include "ffcl/datastruct/vector/FeaturesVector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_OPENMP) && THREADS_ENABLED == true
#include <omp.h>
#endif

namespace ffcl {

template <typename Indexer>
class DBSCAN {
  public:
    using LabelType = typename Indexer::IndexType;
    using DataType  = typename Indexer::DataType;

    using SamplesIteratorType = typename Indexer::SamplesIteratorType;

    static_assert(std::is_trivial_v<LabelType>, "LabelType must be trivial.");
    static_assert(std::is_trivial_v<DataType>, "DataType must be trivial.");
    static_assert(common::is_random_access_iterator_v<SamplesIteratorType>,
                  "SamplesIteratorType must be a random access iterator");

    struct Options {
        Options() = default;

        Options(const Options&) = default;

        Options& min_samples(std::size_t min_samples) {
            min_samples_ = min_samples;
            return *this;
        }

        Options& radius(const DataType& radius) {
            radius_ = radius;
            return *this;
        }

        Options& operator=(const Options& options) {
            min_samples_ = options.min_samples_;
            radius_      = options.radius_;
            return *this;
        }

        std::size_t min_samples_ = 5;
        DataType    radius_      = 0.1;
    };

  public:
    DBSCAN() = default;

    DBSCAN(const Options& options);

    DBSCAN(const DBSCAN&) = delete;

    DBSCAN<Indexer>& set_options(const Options& options);

    /**
     * @brief Predicts the cluster label of a range of indices in a global dataset.
     *
     * The client can use a subset of indices in the dataset that needs to be explored, or the entire range of the
     * indices vector. The indices point to samples in the global dataset. The range of indices specifies the portion of
     * the dataset to cluster, which can range from the empty set to [index.begin(), index.end()] or any variation in
     * between.
     *
     * @param indexer the indexer that was used to index the dataset and rearranged the index
     * @return auto std::vector<LabelType> that has the same length as the input index range:
     * std::distance(global_index_first, global_index_last)
     */
    auto predict(Indexer&& indexer) const;

    /**
     * @brief Predicts the cluster label of every sample of a flat sample array.
     *
     * The same clustering as `predict(Indexer&&)`, but the indexer is built here and only when it is
     * needed: the grid path works on the samples directly, so a caller that has no other use for the
     * tree does not pay for building it. The tree is built for more than `kMaxGridFeatures` features,
     * for a radius of zero, and for a grid whose keys would not fit in 64 bits.
     *
     * @param samples_range_first first element of the flat, row-major sample array
     * @param samples_range_last one past the last element of the sample array
     * @param n_features number of features per sample
     * @param indexer_options options of the indexer built for the tree path
     * @return auto std::vector<LabelType> with one label per sample
     */
    auto predict(SamplesIteratorType               samples_range_first,
                 SamplesIteratorType               samples_range_last,
                 std::size_t                       n_features,
                 const typename Indexer::Options&  indexer_options = typename Indexer::Options()) const
        -> std::vector<LabelType>;

  private:
    // Whether the grid can be used at all for this number of features and this radius.
    auto grid_is_worth_it(std::size_t n_features) const -> bool;
    template <typename NeighborsIndices, typename VisitedIndices, typename Predictions>
    void predict_inner(NeighborsIndices&                neighbors_indices,
                       VisitedIndices&                  visited_indices,
                       Predictions&                     predictions,
                       const LabelType&                 cluster_label,
                       const LabelType&                 entry_point_index,
                       const search::Searcher<Indexer>& searcher) const;

    // The tree path: the three parallel phases when several threads are available, the frontier
    // expansion otherwise. Used for more than `kMaxGridFeatures` features and for a grid whose keys
    // would not fit in 64 bits.
    auto predict_tree(const search::Searcher<Indexer>& searcher) const -> std::vector<LabelType>;

    // The original frontier expansion, kept as the general fallback for dimensions where a grid is not
    // worth it, for a grid whose keys would not fit in 64 bits, and for a single thread.
    auto predict_frontier(const search::Searcher<Indexer>& searcher) const -> std::vector<LabelType>;

    // The same clustering as `predict_frontier`, in three independent phases over the tree: mark the core
    // samples, connect the core samples with a lock-free union-find, then assign the labels. The phases do
    // a little more distance work than the frontier, so they only pay off with several threads.
    auto predict_tree_phases(const search::Searcher<Indexer>& searcher) const -> std::vector<LabelType>;

    // The sparse grid, its cells and their neighbour lists. Only the occupied cells are stored, so the
    // memory follows the number of samples instead of the size of the bounding box.
    struct Grid;

    // Grid accelerated DBSCAN. The samples are bucketed into cells whose diagonal is below the radius,
    // so every pair of samples in one cell is a neighbour without any distance computation. Core points
    // are found cell by cell, connected with a union-find over core-core pairs, and the labels are
    // assigned afterwards: core samples take their component's label, the others take the label of the
    // earliest component that reaches them, or stay noise.
    auto predict_grid(const Grid& grid) const -> std::vector<LabelType>;

    enum class SampleStatus : LabelType { noise = 0 };

    // Above this many features the (2k+1)^d cell neighbourhood of the grid grows faster than the tree
    // traversal it replaces, so the frontier expansion is used instead. At four features the cell side
    // is 0.45 of the radius and the neighbourhood has 7^4 = 2401 offsets: the 4-D benchmark datasets
    // take 14 to 20 ms on the grid against 5.5 to 10 ms on the tree.
    static constexpr std::size_t kMaxGridFeatures = 3;

    // How the occupied neighbours of a cell are found. A table over every cell of the margin space is
    // a single read per neighbour and is used while it is small enough; above that a table over the
    // rows of the grid, with a two-pointer sweep along the last axis; and above that one forward-only
    // cursor per row offset over the sorted cells. Both limits are in entries, not bytes.
    static constexpr std::size_t kMaxTableCellCount = 1 << 16;
    static constexpr std::size_t kMaxTableRowCount  = 1 << 16;

    using CellType = std::uint32_t;
    // Cell indices are 32 bits wide, so this is the "no such cell" marker of the neighbour lookups.
    static constexpr CellType kNoCell = std::numeric_limits<CellType>::max();

    // Below this many samples the thread team costs more than the loop it splits.
    static constexpr std::size_t kMinParallelSamples = 1024;

    Options options_;
};

// =================================================================================================
//  Sparse grid
// =================================================================================================
//
// The samples are bucketed into cells whose diagonal is below the radius, so every pair of samples in
// one cell is a neighbour without a distance computation. Only the occupied cells are stored: a cell is
// identified by its key, its position in the full grid, and the occupied keys are kept sorted. The
// samples of a cell are contiguous in `cell_items` and stay in index order. Every axis is padded with
// `reach` empty cells, so a neighbour is a plain key addition and never needs a bounds check. Each
// occupied cell then gets the list of its occupied neighbours, closest first, and the three phases walk
// those short lists instead of every possible offset.
//
// The neighbour lists are built in one of three ways, depending on how sparse the grid is: a table over
// every cell of the margin space, a table over the rows of the grid, or a cursor walk over the sorted
// keys. All three produce the same lists.

template <typename Indexer>
struct DBSCAN<Indexer>::Grid {
    // One directed pair of neighbouring cells, collected before the lists are counted into place.
    struct CellPair {
        CellType cell;
        CellType neighbour;
        // squared gap between the two cells, in units of squared cell widths: the sum over the axes
        // of max(0, |offset| - 1)^2
        std::uint32_t gap;
    };

    // The flat sample array the grid indexes into, and how many samples it holds.
    SamplesIteratorType samples_first{};
    std::size_t         n_samples = 0;
    std::size_t         dim       = 0;
    std::size_t reach      = 0;
    double      cell_width = 0.0;
    // largest gap, in the same units as CellPair::gap, that can still hold a sample within the radius
    double                   gap_limit = 0.0;
    std::vector<DataType>    min_bound;
    std::vector<std::size_t> cells;       // cells along each axis, without the margin
    std::vector<std::size_t> stride;      // stride of each axis in the margin space
    std::vector<std::size_t> row_stride;  // the same for the row space, i.e. without the last axis
    std::size_t              last_cells = 1;
    std::size_t              n_rows     = 1;

    // key delta of every cell of the neighbourhood, closest first
    std::vector<std::ptrdiff_t> offset_key;
    // the same for the rows of the grid, i.e. the offsets of the first dim - 1 axes
    std::vector<std::ptrdiff_t> row_offset_key;
    std::vector<int>            row_offset_gap;

    // occupied cells
    std::vector<std::uint64_t> cell_key;     // margin key, strictly increasing
    std::vector<std::uint32_t> cell_row;     // margin row of the cell
    std::vector<std::uint32_t> cell_last;    // margin coordinate on the last axis
    std::vector<std::size_t>   cell_start;   // size() + 1 offsets into cell_items
    std::vector<std::size_t>   cell_items;   // sample indices, grouped by cell
    std::vector<std::size_t>   sample_cell;  // cell of every sample

    // occupied neighbours of every cell, closest first
    std::vector<std::size_t>   neighbour_start;  // size() + 1 offsets into neighbour_cells
    std::vector<std::uint32_t> neighbour_cells;

    auto size() const -> std::size_t {
        return cell_key.size();
    }

    auto cell_size(std::size_t cell) const -> std::size_t {
        return cell_start[cell + 1] - cell_start[cell];
    }

    auto table_cells() const -> std::size_t {
        return n_rows * last_cells;
    }

    auto reachable(int gap) const -> bool {
        return static_cast<double>(gap) < gap_limit;
    }

    // Squared gap between two cells of one row, in cell widths, or -1 when they are further apart
    // than the reach on that axis.
    auto last_axis_gap(std::uint32_t left, std::uint32_t right) const -> int;

    auto features_of(std::size_t sample) const -> SamplesIteratorType {
        return samples_first + static_cast<std::ptrdiff_t>(sample * dim);
    }

    auto build(SamplesIteratorType samples_range_first,
               std::size_t        n_samples,
               std::size_t        n_features,
               DataType           radius) -> bool;

    auto key_of(std::size_t sample) const -> std::uint64_t;

    void bucket_samples();

    void build_neighbours();

    void build_neighbours_table();

    void build_neighbours_rows();

    void build_neighbours_cursors();

    void sweep_rows(std::size_t            begin,
                    std::size_t            end,
                    std::size_t            other_begin,
                    std::size_t            other_end,
                    int                    row_gap,
                    bool                   same_row,
                    std::vector<CellPair>& pairs) const;

    // Run `body(index, pairs)` over [0, count) on several threads, then counting-sort the collected
    // pairs into the neighbour lists. Every index fills its own list, so the order the pairs arrive in
    // does not matter.
    template <typename Body>
    void collect_pairs(std::size_t count, std::size_t expected_pairs, const Body& body);

    void sort_pairs(std::vector<CellPair>& pairs);
};

template <typename Indexer>
auto DBSCAN<Indexer>::Grid::last_axis_gap(const std::uint32_t left, const std::uint32_t right) const -> int {
    const auto difference = static_cast<std::ptrdiff_t>(left) - static_cast<std::ptrdiff_t>(right);
    const auto distance   = difference < 0 ? -difference : difference;
    if (distance > static_cast<std::ptrdiff_t>(reach)) {
        return -1;
    }
    const auto outside = distance > 1 ? distance - 1 : 0;
    return static_cast<int>(outside * outside);
}

template <typename Indexer>
auto DBSCAN<Indexer>::Grid::build(const SamplesIteratorType samples_range_first,
                                  const std::size_t         sample_count,
                                  const std::size_t         n_features,
                                  const DataType            radius) -> bool {
    if (n_features == 0 || n_features > kMaxGridFeatures) {
        return false;
    }

    samples_first = samples_range_first;
    n_samples     = sample_count;
    dim           = n_features;

    const auto radius_d  = static_cast<double>(radius);
    const auto radius_sq = radius_d * radius_d;

    // The cell diagonal is sqrt(dim) * cell_width. At 0.9 of the radius it stays strictly below the
    // radius, so every pair of samples in one cell is a neighbour without a distance computation, and
    // a sample within the radius is at most `reach` cells away on each axis.
    cell_width = radius_d / std::sqrt(static_cast<double>(dim)) * 0.9;
    gap_limit  = radius_sq / (cell_width * cell_width);

    min_bound.assign(dim, std::numeric_limits<DataType>::max());
    auto max_bound = std::vector<DataType>(dim, std::numeric_limits<DataType>::lowest());

    for (std::size_t sample = 0; sample < n_samples; ++sample) {
        const auto features = features_of(sample);
        for (std::size_t axis = 0; axis < dim; ++axis) {
            min_bound[axis] = std::min(min_bound[axis], features[axis]);
            max_bound[axis] = std::max(max_bound[axis], features[axis]);
        }
    }

    cells.assign(dim, 1);
    for (std::size_t axis = 0; axis < dim; ++axis) {
        const auto extent = static_cast<double>(max_bound[axis]) - static_cast<double>(min_bound[axis]);
        const auto count  = static_cast<std::size_t>(std::floor(extent / cell_width)) + 1;
        cells[axis]       = count < 1 ? 1 : count;
    }

    reach = static_cast<std::size_t>(std::ceil(radius_d / cell_width - 1e-9));
    if (reach < 1) {
        reach = 1;
    }

    // The margin: `reach` empty cells on both sides of every axis. A key has to fit in 64 bits, which
    // is the only limit left on the size of the grid.
    std::size_t total = 1;
    for (std::size_t axis = 0; axis < dim; ++axis) {
        const auto margin = cells[axis] + 2 * reach;
        if (total > std::numeric_limits<std::uint64_t>::max() / margin) {
            return false;
        }
        total *= margin;
    }

    stride.assign(dim, 1);
    for (std::size_t axis = dim; axis-- > 1;) {
        stride[axis - 1] = stride[axis] * (cells[axis] + 2 * reach);
    }
    last_cells = cells[dim - 1] + 2 * reach;
    n_rows     = total / last_cells;

    if (n_rows > kNoCell) {
        return false;
    }

    // A row is the cells that differ only in their last coordinate, so its strides are the cell
    // strides without the last axis and a row index is a plain sum of the first dim - 1 coordinates.
    row_stride.assign(dim > 1 ? dim - 1 : 0, 1);
    for (std::size_t axis = row_stride.size(); axis-- > 1;) {
        row_stride[axis - 1] = row_stride[axis] * (cells[axis] + 2 * reach);
    }

    const auto span = 2 * reach + 1;

    auto        offsets      = std::vector<std::pair<int, std::ptrdiff_t>>{};
    std::size_t combinations = 1;
    for (std::size_t axis = 0; axis < dim; ++axis) {
        combinations *= span;
    }
    offsets.reserve(combinations);

    for (std::size_t combination = 0; combination < combinations; ++combination) {
        auto           remainder = combination;
        std::ptrdiff_t key_delta = 0;
        int            gap       = 0;
        bool           is_zero   = true;
        for (std::size_t axis = 0; axis < dim; ++axis) {
            const auto digit = static_cast<int>(remainder % span);
            remainder /= span;
            const auto value = digit - static_cast<int>(reach);
            if (value != 0) {
                is_zero = false;
            }
            key_delta += static_cast<std::ptrdiff_t>(value) * static_cast<std::ptrdiff_t>(stride[axis]);
            const auto outside = value > 1 ? value - 1 : (value < -1 ? -value - 1 : 0);
            gap += outside * outside;
        }
        // the own cell is handled explicitly by every phase
        if (is_zero || !reachable(gap)) {
            continue;
        }
        offsets.emplace_back(gap, key_delta);
    }
    // Visit the closest cells first: a sample usually reaches the density threshold in the nearby
    // cells, so the scan stops earlier.
    std::stable_sort(offsets.begin(), offsets.end(), [](const auto& left, const auto& right) {
        return left.first < right.first;
    });

    offset_key.reserve(offsets.size());
    for (const auto& offset : offsets) {
        offset_key.push_back(offset.second);
    }

    auto row_offsets = std::vector<std::pair<int, std::ptrdiff_t>>{};
    if (dim == 1) {
        // a grid of one row, whose only row offset is the row itself
        row_offsets.emplace_back(0, 0);
    } else {
        std::size_t row_combinations = 1;
        for (std::size_t axis = 0; axis + 1 < dim; ++axis) {
            row_combinations *= span;
        }
        for (std::size_t combination = 0; combination < row_combinations; ++combination) {
            auto           remainder = combination;
            std::ptrdiff_t key_delta = 0;
            int            gap       = 0;
            for (std::size_t axis = 0; axis + 1 < dim; ++axis) {
                const auto digit = static_cast<int>(remainder % span);
                remainder /= span;
                const auto value = digit - static_cast<int>(reach);
                key_delta += static_cast<std::ptrdiff_t>(value) * static_cast<std::ptrdiff_t>(row_stride[axis]);
                const auto outside = value > 1 ? value - 1 : (value < -1 ? -value - 1 : 0);
                gap += outside * outside;
            }
            if (!reachable(gap)) {
                continue;
            }
            row_offsets.emplace_back(gap, key_delta);
        }
        std::stable_sort(row_offsets.begin(), row_offsets.end(), [](const auto& left, const auto& right) {
            return left.first < right.first;
        });
    }

    row_offset_key.reserve(row_offsets.size());
    row_offset_gap.reserve(row_offsets.size());
    for (const auto& offset : row_offsets) {
        row_offset_gap.push_back(offset.first);
        row_offset_key.push_back(offset.second);
    }

    bucket_samples();
    build_neighbours();

    return true;
}

template <typename Indexer>
auto DBSCAN<Indexer>::Grid::key_of(const std::size_t sample) const -> std::uint64_t {
    const auto features = features_of(sample);

    auto key = std::uint64_t{0};
    for (std::size_t axis = 0; axis < dim; ++axis) {
        const auto quotient = (static_cast<double>(features[axis]) - static_cast<double>(min_bound[axis])) / cell_width;
        auto       coordinate = quotient <= 0.0 ? std::size_t{0} : static_cast<std::size_t>(quotient);
        if (coordinate >= cells[axis]) {
            coordinate = cells[axis] - 1;
        }
        key += static_cast<std::uint64_t>(coordinate + reach) * stride[axis];
    }
    return key;
}

template <typename Indexer>
void DBSCAN<Indexer>::Grid::bucket_samples() {
    sample_cell.resize(n_samples);
    cell_items.resize(n_samples);

    if (table_cells() <= kMaxTableCellCount) {
        // Small grid: one counting pass over every cell of the margin space. The samples of a cell end
        // up contiguous and in index order, and the occupied cells come out sorted by key.
        auto counts = std::vector<std::size_t>(table_cells() + 1, 0);
        for (std::size_t sample = 0; sample < n_samples; ++sample) {
            sample_cell[sample] = static_cast<std::size_t>(key_of(sample));
            ++counts[sample_cell[sample] + 1];
        }
        for (std::size_t cell = 0; cell < table_cells(); ++cell) {
            counts[cell + 1] += counts[cell];
        }

        auto cursor = std::vector<std::size_t>(counts.begin(), counts.end() - 1);
        for (std::size_t sample = 0; sample < n_samples; ++sample) {
            cell_items[cursor[sample_cell[sample]]++] = sample;
        }

        cell_key.reserve(n_samples);
        cell_start.reserve(n_samples + 1);
        cell_row.reserve(n_samples);
        cell_last.reserve(n_samples);

        for (std::size_t cell = 0; cell < table_cells(); ++cell) {
            if (counts[cell + 1] == counts[cell]) {
                continue;
            }
            cell_key.push_back(cell);
            cell_start.push_back(counts[cell]);
            cell_row.push_back(static_cast<std::uint32_t>(cell / last_cells));
            cell_last.push_back(static_cast<std::uint32_t>(cell % last_cells));
            // the table index was the cell index; the compact one is what the phases use
            for (auto item = counts[cell]; item < counts[cell + 1]; ++item) {
                sample_cell[cell_items[item]] = cell_key.size() - 1;
            }
        }
        cell_start.push_back(n_samples);
        return;
    }

    // Large grid: a radix sort of the samples by key. It is stable, so the samples of a cell keep
    // their index order.
    auto          keys    = std::vector<std::uint64_t>(n_samples);
    std::uint64_t max_key = 0;
    for (std::size_t sample = 0; sample < n_samples; ++sample) {
        keys[sample] = key_of(sample);
        max_key      = std::max(max_key, keys[sample]);
    }

    auto order  = std::vector<std::size_t>(n_samples);
    auto buffer = std::vector<std::size_t>(n_samples);
    std::iota(order.begin(), order.end(), std::size_t{0});

    for (std::size_t shift = 0; shift < 64; shift += 8) {
        if (shift != 0 && (max_key >> shift) == 0) {
            break;
        }
        auto count = std::array<std::size_t, 256>{};
        for (const auto index : order) {
            ++count[(keys[index] >> shift) & 0xffu];
        }
        std::size_t sum = 0;
        for (auto& value : count) {
            const auto current = value;
            value              = sum;
            sum += current;
        }
        for (const auto index : order) {
            buffer[count[(keys[index] >> shift) & 0xffu]++] = index;
        }
        order.swap(buffer);
    }

    cell_key.reserve(n_samples);
    cell_start.reserve(n_samples + 1);
    cell_row.reserve(n_samples);
    cell_last.reserve(n_samples);

    cell_start.push_back(0);
    for (std::size_t position = 0; position < n_samples; ++position) {
        const auto sample = order[position];
        const auto key    = keys[sample];
        if (position == 0 || key != keys[order[position - 1]]) {
            if (position != 0) {
                cell_start.push_back(position);
            }
            cell_key.push_back(key);
            cell_row.push_back(static_cast<std::uint32_t>(key / last_cells));
            cell_last.push_back(static_cast<std::uint32_t>(key % last_cells));
        }
        sample_cell[sample] = cell_key.size() - 1;
    }
    cell_start.push_back(n_samples);

    for (std::size_t position = 0; position < n_samples; ++position) {
        cell_items[position] = order[position];
    }
}

template <typename Indexer>
void DBSCAN<Indexer>::Grid::build_neighbours() {
    if (table_cells() <= kMaxTableCellCount) {
        build_neighbours_table();
    } else if (n_rows <= kMaxTableRowCount) {
        build_neighbours_rows();
    } else {
        build_neighbours_cursors();
    }
}

template <typename Indexer>
void DBSCAN<Indexer>::Grid::build_neighbours_table() {
    const auto n_cells = size();

    auto table = std::vector<CellType>(table_cells(), kNoCell);
    for (std::size_t cell = 0; cell < n_cells; ++cell) {
        table[cell_key[cell]] = static_cast<CellType>(cell);
    }

    neighbour_start.assign(n_cells + 1, 0);
    neighbour_cells.resize(n_cells * offset_key.size());

    std::size_t write = 0;
    for (std::size_t cell = 0; cell < n_cells; ++cell) {
        neighbour_start[cell] = write;
        const auto base       = static_cast<std::ptrdiff_t>(cell_key[cell]);
        for (const auto delta : offset_key) {
            // Whether a neighbouring cell is occupied is close to a coin toss on a sparse grid, so the
            // append is branch-free.
            const auto neighbour   = table[static_cast<std::size_t>(base + delta)];
            neighbour_cells[write] = neighbour;
            write += neighbour != kNoCell ? 1 : 0;
        }
    }
    neighbour_start[n_cells] = write;
    neighbour_cells.resize(write);
}

template <typename Indexer>
void DBSCAN<Indexer>::Grid::sweep_rows(const std::size_t      begin,
                                       const std::size_t      end,
                                       const std::size_t      other_begin,
                                       const std::size_t      other_end,
                                       const int              row_gap,
                                       const bool             same_row,
                                       std::vector<CellPair>& pairs) const {
    // Both ranges are sorted along the last axis, so one forward pass pairs every cell of the first
    // range with the cells of the second one that are within reach.
    auto low  = other_begin;
    auto high = other_begin;

    for (auto cell = begin; cell < end; ++cell) {
        const auto centre = static_cast<std::ptrdiff_t>(cell_last[cell]);
        const auto limit  = static_cast<std::ptrdiff_t>(reach);

        while (low < other_end && static_cast<std::ptrdiff_t>(cell_last[low]) < centre - limit) {
            ++low;
        }
        if (high < low) {
            high = low;
        }
        while (high < other_end && static_cast<std::ptrdiff_t>(cell_last[high]) <= centre + limit) {
            ++high;
        }

        for (auto other = low; other < high; ++other) {
            if (same_row && other <= cell) {
                continue;
            }
            const auto gap = row_gap + last_axis_gap(cell_last[cell], cell_last[other]);
            if (gap < 0 || !reachable(gap)) {
                continue;
            }
            const auto cell_index      = static_cast<CellType>(cell);
            const auto neighbour_index = static_cast<CellType>(other);
            pairs.push_back({cell_index, neighbour_index, static_cast<std::uint32_t>(gap)});
            if (same_row) {
                // a row is swept against itself, so the mirrored pair has to be added here
                pairs.push_back({neighbour_index, cell_index, static_cast<std::uint32_t>(gap)});
            }
        }
    }
}

template <typename Indexer>
template <typename Body>
void DBSCAN<Indexer>::Grid::collect_pairs(const std::size_t count, const std::size_t expected_pairs, const Body& body) {
#if defined(_OPENMP) && THREADS_ENABLED == true
    const auto n_threads = static_cast<std::size_t>(std::max(1, omp_get_max_threads()));
#else
    const auto n_threads = std::size_t{1};
#endif

    auto thread_pairs = std::vector<std::vector<CellPair>>(n_threads);
    for (auto& pairs : thread_pairs) {
        pairs.reserve(expected_pairs / n_threads + 1);
    }

#if defined(_OPENMP) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 8) if (count >= n_threads && size() >= kMinParallelSamples)
#endif
    for (std::size_t index = 0; index < count; ++index) {
#if defined(_OPENMP) && THREADS_ENABLED == true
        auto& pairs = thread_pairs[static_cast<std::size_t>(omp_get_thread_num())];
#else
        auto& pairs = thread_pairs[0];
#endif
        body(index, pairs);
    }

    auto total = std::size_t{0};
    for (const auto& pairs : thread_pairs) {
        total += pairs.size();
    }

    auto pairs = std::vector<CellPair>{};
    pairs.reserve(total);
    for (auto& local : thread_pairs) {
        pairs.insert(pairs.end(), local.begin(), local.end());
    }
    sort_pairs(pairs);
}

template <typename Indexer>
void DBSCAN<Indexer>::Grid::build_neighbours_rows() {
    const auto n_cells = size();

    auto row_start = std::vector<std::uint32_t>(n_rows + 1, 0);
    for (std::size_t cell = 0; cell < n_cells; ++cell) {
        ++row_start[cell_row[cell] + 1];
    }
    for (std::size_t row = 0; row < n_rows; ++row) {
        row_start[row + 1] += row_start[row];
    }

    // Only the occupied rows have cells to sweep, and on a sparse grid they are a small fraction of
    // the rows of the margin space.
    auto occupied_rows = std::vector<std::uint32_t>{};
    occupied_rows.reserve(n_cells);
    for (std::size_t row = 0; row < n_rows; ++row) {
        if (row_start[row + 1] != row_start[row]) {
            occupied_rows.push_back(static_cast<std::uint32_t>(row));
        }
    }

    collect_pairs(occupied_rows.size(),
                  n_cells * offset_key.size(),
                  [&](const std::size_t index, std::vector<CellPair>& pairs) {
                      const auto row    = static_cast<std::size_t>(occupied_rows[index]);
                      const auto begin  = static_cast<std::size_t>(row_start[row]);
                      const auto finish = static_cast<std::size_t>(row_start[row + 1]);
                      // Each occupied row looks at its neighbouring rows once, instead of once per cell.
                      for (std::size_t offset_index = 0; offset_index < row_offset_key.size(); ++offset_index) {
                          const auto target      = static_cast<std::ptrdiff_t>(row) + row_offset_key[offset_index];
                          const auto other_begin = static_cast<std::size_t>(row_start[target]);
                          const auto other_end   = static_cast<std::size_t>(row_start[target + 1]);
                          if (other_begin == other_end) {
                              continue;
                          }
                          sweep_rows(begin,
                                     finish,
                                     other_begin,
                                     other_end,
                                     row_offset_gap[offset_index],
                                     target == static_cast<std::ptrdiff_t>(row),
                                     pairs);
                      }
                  });
}

template <typename Indexer>
void DBSCAN<Indexer>::Grid::build_neighbours_cursors() {
    const auto n_cells = size();

    // One offset per task: the cursor of an offset only walks forward over the cells, so the offsets
    // are independent of each other.
    collect_pairs(
        row_offset_key.size(),
        n_cells * offset_key.size(),
        [&](const std::size_t offset_index, std::vector<CellPair>& pairs) {
            const auto delta   = row_offset_key[offset_index];
            const auto row_gap = row_offset_gap[offset_index];

            if (delta == 0) {
                // the row against itself
                for (std::size_t cell = 0; cell < n_cells; ++cell) {
                    for (auto other = cell + 1; other < n_cells && cell_row[other] == cell_row[cell]; ++other) {
                        const auto gap = row_gap + last_axis_gap(cell_last[cell], cell_last[other]);
                        if (gap < 0 || !reachable(gap)) {
                            continue;
                        }
                        pairs.push_back({static_cast<CellType>(cell),
                                         static_cast<CellType>(other),
                                         static_cast<std::uint32_t>(gap)});
                        pairs.push_back({static_cast<CellType>(other),
                                         static_cast<CellType>(cell),
                                         static_cast<std::uint32_t>(gap)});
                    }
                }
                return;
            }

            // One forward-only cursor per row offset: the target row only ever moves forward while the
            // cells are walked in key order.
            std::size_t cursor = 0;
            for (std::size_t cell = 0; cell < n_cells; ++cell) {
                const auto target = static_cast<std::ptrdiff_t>(cell_row[cell]) + delta;
                while (cursor < n_cells && static_cast<std::ptrdiff_t>(cell_row[cursor]) < target) {
                    ++cursor;
                }
                for (auto other = cursor; other < n_cells && static_cast<std::ptrdiff_t>(cell_row[other]) == target;
                     ++other) {
                    const auto gap = row_gap + last_axis_gap(cell_last[cell], cell_last[other]);
                    if (gap < 0 || !reachable(gap)) {
                        continue;
                    }
                    pairs.push_back(
                        {static_cast<CellType>(cell), static_cast<CellType>(other), static_cast<std::uint32_t>(gap)});
                }
            }
        });
}

template <typename Indexer>
void DBSCAN<Indexer>::Grid::sort_pairs(std::vector<CellPair>& pairs) {
    const auto n_cells = size();
    const auto n_gaps  = static_cast<std::size_t>(dim * reach * reach) + 1;

    // Counting sort by cell and by gap: the lists come out closest first without a comparison sort.
    auto counts = std::vector<std::uint32_t>(n_cells * n_gaps, 0);
    for (const auto& pair : pairs) {
        ++counts[pair.cell * n_gaps + pair.gap];
    }

    neighbour_start.assign(n_cells + 1, 0);
    std::size_t total = 0;
    for (std::size_t cell = 0; cell < n_cells; ++cell) {
        neighbour_start[cell] = total;
        for (std::size_t gap = 0; gap < n_gaps; ++gap) {
            const auto count            = counts[cell * n_gaps + gap];
            counts[cell * n_gaps + gap] = static_cast<std::uint32_t>(total);
            total += count;
        }
    }
    neighbour_start[n_cells] = total;

    neighbour_cells.resize(total);
    for (const auto& pair : pairs) {
        neighbour_cells[counts[pair.cell * n_gaps + pair.gap]++] = pair.neighbour;
    }
}

// =================================================================================================
//  DBSCAN
// =================================================================================================

template <typename Indexer>
DBSCAN<Indexer>::DBSCAN(const Options& options)
  : options_{options} {}

template <typename Indexer>
DBSCAN<Indexer>& DBSCAN<Indexer>::set_options(const Options& options) {
    options_ = options;
    return *this;
}

template <typename Indexer>
auto DBSCAN<Indexer>::predict(Indexer&& indexer) const {
    const auto searcher = search::Searcher(std::forward<Indexer>(indexer));

    const std::size_t n_samples  = searcher.n_samples();
    const std::size_t n_features = searcher.n_features();

    if (n_samples == 0) {
        return std::vector<LabelType>{};
    }

    if (grid_is_worth_it(n_features)) {
        auto grid = Grid{};
        // The indexer already holds the flat sample array, so the grid only needs its first element.
        if (grid.build(searcher.features_range_first(0), n_samples, n_features, options_.radius_)) {
            return predict_grid(grid);
        }
    }
    return predict_tree(searcher);
}

template <typename Indexer>
auto DBSCAN<Indexer>::predict(const SamplesIteratorType          samples_range_first,
                              const SamplesIteratorType          samples_range_last,
                              const std::size_t                  n_features,
                              const typename Indexer::Options&   indexer_options) const -> std::vector<LabelType> {
    const std::size_t n_samples = common::get_n_samples(samples_range_first, samples_range_last, n_features);

    if (n_samples == 0) {
        return std::vector<LabelType>{};
    }

    if (grid_is_worth_it(n_features)) {
        auto grid = Grid{};
        if (grid.build(samples_range_first, n_samples, n_features, options_.radius_)) {
            return predict_grid(grid);
        }
    }

    // The tree is only built here: the grid path above never touches it.
    auto indices = std::vector<LabelType>(n_samples);
    std::iota(indices.begin(), indices.end(), static_cast<LabelType>(0));

    auto indexer = Indexer(indices.begin(), indices.end(), samples_range_first, samples_range_last, n_features, indexer_options);

    return predict_tree(search::Searcher(std::move(indexer)));
}

template <typename Indexer>
auto DBSCAN<Indexer>::grid_is_worth_it(const std::size_t n_features) const -> bool {
    return n_features > 0 && n_features <= kMaxGridFeatures && options_.radius_ > static_cast<DataType>(0);
}

template <typename Indexer>
auto DBSCAN<Indexer>::predict_tree(const search::Searcher<Indexer>& searcher) const -> std::vector<LabelType> {
#if defined(_OPENMP) && THREADS_ENABLED == true
    if (omp_get_max_threads() > 1) {
        return predict_tree_phases(searcher);
    }
#endif
    return predict_frontier(searcher);
}

template <typename Indexer>
auto DBSCAN<Indexer>::predict_frontier(const search::Searcher<Indexer>& searcher) const -> std::vector<LabelType> {
    // the total number of samples that will be searched by index
    const std::size_t n_samples = searcher.n_samples();

    // vector keeping track of the cluster label for each index specified by the global index range
    auto predictions = std::vector<LabelType>(n_samples);

    // initialize the initial cluster counter that's in [0, n_samples)
    auto cluster_label = static_cast<LabelType>(SampleStatus::noise);

    // boolean buffer that keep tracks of the samples that have been already visited
    auto visited_indices = std::make_unique<bool[]>(n_samples);

    // entry_point_candidate_index is the first sample index that is a candidate to initiate a cluster
    for (std::size_t entry_point_candidate_index = 0; entry_point_candidate_index < n_samples;
         ++entry_point_candidate_index) {
        // process the current sample only if it's not visited
        if (!visited_indices[entry_point_candidate_index]) {
            // mark the current sample index as visited
            visited_indices[entry_point_candidate_index] = true;
            // we construct a ball (in hyperspace) object that will be used to query nearby samples
            auto ball_view = datastruct::bounds::BallView(searcher.features_range_first(entry_point_candidate_index),
                                                          searcher.features_range_last(entry_point_candidate_index),
                                                          options_.radius_);
            // the ball view object is passed to a buffer that's used by the searcher to query and accumulate the
            // nearby objects
            auto nn_buffer_query = searcher(search::buffer::Unsorted(std::move(ball_view)));
            // if the nearby samples caught in the ball are dense enough
            if (nn_buffer_query.size() > options_.min_samples_) {
                // we get a new cluster
                ++cluster_label;
                // and assign the cluster label to the initial sample that formed a new cluster
                predictions[entry_point_candidate_index] = cluster_label;
                // we retrieve the nearby samples indices
                auto neighbors_indices = std::move(nn_buffer_query).indices();
                // Every sample joins the frontier at most once. The visited flag is set when a sample is
                // queued rather than when it is dequeued, so a sample reachable from many of its
                // neighbours is not queued again by each of them: the frontier stays the size of the
                // cluster instead of the number of its edges.
                for (const auto& neighbor_index : neighbors_indices) {
                    visited_indices[neighbor_index] = true;
                }
                // neighbors_indices will be populated with all the nearby samples that satisfy the density criterion
                predict_inner(neighbors_indices,
                              visited_indices,
                              predictions,
                              cluster_label,
                              static_cast<LabelType>(entry_point_candidate_index),
                              searcher);
            } else {
                predictions[entry_point_candidate_index] = static_cast<LabelType>(SampleStatus::noise);
            }
        }
    }
    return predictions;
}

template <typename Indexer>
auto DBSCAN<Indexer>::predict_tree_phases(const search::Searcher<Indexer>& searcher) const -> std::vector<LabelType> {
    const std::size_t n_samples   = searcher.n_samples();
    const std::size_t min_samples = options_.min_samples_;
    const DataType    radius      = options_.radius_;

    // A radius query that keeps at most `max_capacity` candidates; a capacity of zero is the buffer's
    // "unbounded" sentinel. Phase 1 caps at `min_samples + 1`, so once the buffer holds that many the
    // sample is known to be core and the rest of its neighbourhood is not collected.
    const auto make_neighbourhood_query = [&](std::size_t sample_index, std::size_t max_capacity) {
        return search::buffer::Unsorted(datastruct::bounds::BallView(searcher.features_range_first(sample_index),
                                                                     searcher.features_range_last(sample_index),
                                                                     radius),
                                        max_capacity);
    };

    // --- phase 1: core samples ---------------------------------------------------------------------
    // Every sample counts its own neighbourhood and writes only its own flag.
    auto core = std::vector<char>(n_samples, 0);

#if defined(_OPENMP) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 64) if (n_samples >= kMinParallelSamples)
#endif
    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        const auto neighbour_count = searcher(make_neighbourhood_query(sample_index, min_samples + 1)).size();

        core[sample_index] = neighbour_count > min_samples ? char{1} : char{0};
    }

    // --- phase 2: connectivity of the core samples --------------------------------------------------
    // Each core sample merges itself with the core samples of its neighbourhood. Only the neighbours with
    // a larger index are merged, so every core pair is handled once. The union-find is lock free.
    auto union_find = datastruct::ConcurrentUnionFind<LabelType>(n_samples);

#if defined(_OPENMP) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 64) if (n_samples >= kMinParallelSamples)
#endif
    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        if (!core[sample_index]) {
            continue;
        }
        const auto neighbours_indices = searcher(make_neighbourhood_query(sample_index, 0)).indices();

        for (const auto& neighbour_index : neighbours_indices) {
            if (neighbour_index > sample_index && core[neighbour_index]) {
                union_find.merge(static_cast<LabelType>(sample_index), static_cast<LabelType>(neighbour_index));
            }
        }
    }

    // --- phase 3: labels ---------------------------------------------------------------------------
    // A component's representative is its smallest core sample index, so numbering the representatives in
    // index order is exactly the order in which the sequential frontier expansion discovers the clusters.
    auto      predictions = std::vector<LabelType>(n_samples, static_cast<LabelType>(SampleStatus::noise));
    auto      root_label  = std::vector<LabelType>(n_samples, static_cast<LabelType>(0));
    LabelType next_label  = 0;

    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        if (!core[sample_index]) {
            continue;
        }
        const auto root = union_find.find(static_cast<LabelType>(sample_index));

        if (root_label[root] == static_cast<LabelType>(0)) {
            root_label[root] = ++next_label;
        }
    }
    // core samples take their component's label
#if defined(_OPENMP) && THREADS_ENABLED == true
#pragma omp parallel for schedule(static) if (n_samples >= kMinParallelSamples)
#endif
    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        if (core[sample_index]) {
            predictions[sample_index] = root_label[union_find.find(static_cast<LabelType>(sample_index))];
        }
    }
    // A non-core sample belongs to the first cluster that reaches it. The frontier expands one cluster to
    // completion before starting the next, so that is the smallest label among its core neighbours; a
    // non-core sample without a core neighbour stays noise.
#if defined(_OPENMP) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 64) if (n_samples >= kMinParallelSamples)
#endif
    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        if (core[sample_index]) {
            continue;
        }
        const auto neighbours_indices = searcher(make_neighbourhood_query(sample_index, 0)).indices();

        auto best_label = static_cast<LabelType>(SampleStatus::noise);

        for (const auto& neighbour_index : neighbours_indices) {
            if (!core[neighbour_index]) {
                continue;
            }
            const auto neighbour_label = predictions[neighbour_index];

            if (best_label == static_cast<LabelType>(SampleStatus::noise) || neighbour_label < best_label) {
                best_label = neighbour_label;
            }
        }
        predictions[sample_index] = best_label;
    }
    return predictions;
}

template <typename Indexer>
auto DBSCAN<Indexer>::predict_grid(const Grid& grid) const -> std::vector<LabelType> {
    const std::size_t n_samples   = grid.n_samples;
    const std::size_t n_features  = grid.dim;
    const DataType    radius      = options_.radius_;
    const DataType    radius_sq   = radius * radius;
    const std::size_t min_samples = options_.min_samples_;

    auto squared_distance = [&](std::size_t left_index, std::size_t right_index) -> DataType {
        const auto left  = grid.features_of(left_index);
        const auto right = grid.features_of(right_index);
        if (n_features == 2) {
            const auto dx = left[0] - right[0];
            const auto dy = left[1] - right[1];
            return dx * dx + dy * dy;
        }
        if (n_features == 3) {
            const auto dx = left[0] - right[0];
            const auto dy = left[1] - right[1];
            const auto dz = left[2] - right[2];
            return dx * dx + dy * dy + dz * dz;
        }
        auto sum = DataType{0};
        for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
            const auto difference = left[feature_index] - right[feature_index];
            sum += difference * difference;
        }
        return sum;
    };

    const std::size_t n_cells = grid.size();

    // --- phase 1: core points ----------------------------------------------------------------------
    auto core          = std::vector<char>(n_samples, 0);
    auto cell_is_dense = std::vector<char>(n_cells, 0);

    double total_candidates = 0.0;
#if defined(_OPENMP) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : total_candidates) if (n_samples >= kMinParallelSamples)
#endif
    for (std::size_t cell = 0; cell < n_cells; ++cell) {
        const auto cell_size = grid.cell_size(cell);
        cell_is_dense[cell]  = cell_size > min_samples ? char{1} : char{0};

        auto candidates = cell_size;
        for (auto neighbour = grid.neighbour_start[cell]; neighbour < grid.neighbour_start[cell + 1]; ++neighbour) {
            candidates += grid.cell_size(grid.neighbour_cells[neighbour]);
        }
        total_candidates += static_cast<double>(candidates);
    }

    // When the neighbourhood of a cell holds no more samples than `min_samples` on average, most cells
    // cannot produce a core point at all and the count can stop as soon as the remaining candidates
    // cannot reach the threshold. On denser data that bookkeeping only costs time, so it is skipped.
    const bool use_bounds = total_candidates / static_cast<double>(n_cells) <= static_cast<double>(min_samples);

    // Every cell writes the flags of its own samples only, so the cells are independent.
#if defined(_OPENMP) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 8) if (n_samples >= kMinParallelSamples)
#endif
    for (std::size_t cell = 0; cell < n_cells; ++cell) {
        const auto begin     = grid.cell_start[cell];
        const auto end       = grid.cell_start[cell + 1];
        const auto cell_size = end - begin;

        if (cell_is_dense[cell]) {
            for (auto item = begin; item < end; ++item) {
                core[grid.cell_items[item]] = 1;
            }
            continue;
        }

        auto neighbourhood_size = cell_size;
        if (use_bounds) {
            for (auto neighbour = grid.neighbour_start[cell]; neighbour < grid.neighbour_start[cell + 1]; ++neighbour) {
                neighbourhood_size += grid.cell_size(grid.neighbour_cells[neighbour]);
            }
            // The whole neighbourhood cannot hold enough samples: every sample of the cell is noise.
            if (neighbourhood_size <= min_samples) {
                continue;
            }
        }

        for (auto item = begin; item < end; ++item) {
            const auto sample_index    = grid.cell_items[item];
            auto       neighbour_count = cell_size;
            if (neighbour_count > min_samples) {
                core[sample_index] = 1;
                continue;
            }
            // candidates of the neighbouring cells that have not been looked at yet
            auto remaining = use_bounds ? neighbourhood_size - cell_size : std::size_t{0};
            for (auto neighbour = grid.neighbour_start[cell]; neighbour < grid.neighbour_start[cell + 1]; ++neighbour) {
                const auto neighbour_cell = grid.neighbour_cells[neighbour];
                for (auto other = grid.cell_start[neighbour_cell]; other < grid.cell_start[neighbour_cell + 1];
                     ++other) {
                    if (squared_distance(sample_index, grid.cell_items[other]) < radius_sq) {
                        ++neighbour_count;
                        if (neighbour_count > min_samples) {
                            break;
                        }
                    }
                }
                if (neighbour_count > min_samples) {
                    break;
                }
                if (use_bounds) {
                    remaining -= grid.cell_size(neighbour_cell);
                    // even counting every remaining candidate cannot reach the threshold
                    if (neighbour_count + remaining <= min_samples) {
                        break;
                    }
                }
            }
            core[sample_index] = neighbour_count > min_samples ? char{1} : char{0};
        }
    }

    // --- phase 2: connectivity of the core points --------------------------------------------------
    // All core samples of a cell are within the radius of each other, so they form a clique and the
    // union-find can run over cells instead of samples.
    auto cell_has_core = std::vector<char>(n_cells, 0);
    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        if (core[sample_index]) {
            cell_has_core[grid.sample_cell[sample_index]] = 1;
        }
    }

    // Cells whose own or neighbouring cells hold a core sample. A non-core sample outside of that
    // region is noise and does not have to look at its neighbourhood at all.
    auto cell_has_core_nearby = std::vector<char>(n_cells, use_bounds ? 0 : 1);
    if (use_bounds) {
        for (std::size_t cell = 0; cell < n_cells; ++cell) {
            if (!cell_has_core[cell]) {
                continue;
            }
            cell_has_core_nearby[cell] = 1;
            for (auto neighbour = grid.neighbour_start[cell]; neighbour < grid.neighbour_start[cell + 1]; ++neighbour) {
                cell_has_core_nearby[grid.neighbour_cells[neighbour]] = 1;
            }
        }
    }

    auto union_find = datastruct::ConcurrentUnionFind<LabelType>(n_cells);

    // The neighbour lists are symmetric, so only the pairs with the larger cell index are visited and
    // each pair of neighbouring cells is handled once. As soon as one core pair of two cells is within
    // the radius the cells are connected and the remaining pairs cannot change that, so the scan stops.
    // A cell only ever merges with a larger one, which the lock-free union-find handles concurrently.
#if defined(_OPENMP) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 8) if (n_samples >= kMinParallelSamples)
#endif
    for (std::size_t cell = 0; cell < n_cells; ++cell) {
        if (!cell_has_core[cell]) {
            continue;
        }
        for (auto neighbour = grid.neighbour_start[cell]; neighbour < grid.neighbour_start[cell + 1]; ++neighbour) {
            const auto neighbour_cell = grid.neighbour_cells[neighbour];
            if (neighbour_cell <= cell || !cell_has_core[neighbour_cell]) {
                continue;
            }
            if (union_find.find(static_cast<LabelType>(cell)) ==
                union_find.find(static_cast<LabelType>(neighbour_cell))) {
                continue;
            }
            bool connected = false;
            for (auto item = grid.cell_start[cell]; item < grid.cell_start[cell + 1] && !connected; ++item) {
                const auto sample_index = grid.cell_items[item];
                if (!core[sample_index]) {
                    continue;
                }
                for (auto neighbour_item = grid.cell_start[neighbour_cell];
                     neighbour_item < grid.cell_start[neighbour_cell + 1];
                     ++neighbour_item) {
                    const auto neighbour_index = grid.cell_items[neighbour_item];
                    if (!core[neighbour_index]) {
                        continue;
                    }
                    if (squared_distance(sample_index, neighbour_index) < radius_sq) {
                        union_find.merge(static_cast<LabelType>(cell), static_cast<LabelType>(neighbour_cell));
                        connected = true;
                        break;
                    }
                }
            }
        }
    }

    // --- phase 3: labels ---------------------------------------------------------------------------
    // Components are numbered by their smallest core sample index, which is exactly the order in which
    // the sequential frontier expansion discovers them.
    auto      predictions     = std::vector<LabelType>(n_samples, static_cast<LabelType>(SampleStatus::noise));
    auto      component_label = std::vector<LabelType>(n_cells, static_cast<LabelType>(0));
    LabelType next_label      = 0;

    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        if (!core[sample_index]) {
            continue;
        }
        const auto root = union_find.find(static_cast<LabelType>(grid.sample_cell[sample_index]));
        if (component_label[root] == static_cast<LabelType>(0)) {
            component_label[root] = ++next_label;
        }
    }

    auto core_label     = std::vector<LabelType>(n_samples, static_cast<LabelType>(0));
    auto cell_min_label = std::vector<LabelType>(n_cells, std::numeric_limits<LabelType>::max());

#if defined(_OPENMP) && THREADS_ENABLED == true
#pragma omp parallel for schedule(static) if (n_samples >= kMinParallelSamples)
#endif
    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        if (!core[sample_index]) {
            continue;
        }
        const auto cell_index     = grid.sample_cell[sample_index];
        const auto label          = component_label[union_find.find(static_cast<LabelType>(cell_index))];
        core_label[sample_index]  = label;
        predictions[sample_index] = label;
    }
    // the smallest label of every cell, which a border sample of the cell can take without a query
    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        if (!core[sample_index]) {
            continue;
        }
        const auto cell_index = grid.sample_cell[sample_index];

        cell_min_label[cell_index] = std::min(cell_min_label[cell_index], core_label[sample_index]);
    }

    const auto no_label = std::numeric_limits<LabelType>::max();

#if defined(_OPENMP) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 8) if (n_samples >= kMinParallelSamples)
#endif
    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        if (core[sample_index]) {
            continue;
        }
        const auto cell_index = grid.sample_cell[sample_index];
        if (!cell_has_core_nearby[cell_index]) {
            continue;
        }
        // every sample of the own cell is within the radius, so its smallest label is a valid choice
        auto best_label = cell_min_label[cell_index];
        if (best_label > static_cast<LabelType>(1)) {
            for (auto neighbour = grid.neighbour_start[cell_index]; neighbour < grid.neighbour_start[cell_index + 1];
                 ++neighbour) {
                const auto neighbour_cell = grid.neighbour_cells[neighbour];
                if (cell_min_label[neighbour_cell] >= best_label) {
                    continue;
                }
                for (auto neighbour_item = grid.cell_start[neighbour_cell];
                     neighbour_item < grid.cell_start[neighbour_cell + 1];
                     ++neighbour_item) {
                    const auto neighbour_index = grid.cell_items[neighbour_item];
                    if (!core[neighbour_index]) {
                        continue;
                    }
                    if (squared_distance(sample_index, neighbour_index) < radius_sq) {
                        best_label = std::min(best_label, core_label[neighbour_index]);
                    }
                }
                if (best_label == static_cast<LabelType>(1)) {
                    break;
                }
            }
        }
        if (best_label != no_label) {
            predictions[sample_index] = best_label;
        }
    }

    return predictions;
}

template <typename Indexer>
template <typename NeighborsIndices, typename VisitedIndices, typename Predictions>
void DBSCAN<Indexer>::predict_inner(NeighborsIndices&                neighbors_indices,
                                    VisitedIndices&                  visited_indices,
                                    Predictions&                     predictions,
                                    const LabelType&                 cluster_label,
                                    const LabelType&                 entry_point_index,
                                    const search::Searcher<Indexer>& searcher) const {
    // iterate over the samples that are assigned to the current cluster, appending the ones that are
    // discovered along the way
    for (std::size_t cluster_sample_index = 0; cluster_sample_index < neighbors_indices.size();
         ++cluster_sample_index) {
        const auto neighbor_index = neighbors_indices[cluster_sample_index];

        // every sample in the frontier is queued but not queried yet, except the entry point, which
        // was queried to open this cluster
        if (neighbor_index != entry_point_index) {
            auto ball_view = datastruct::bounds::BallView(searcher.features_range_first(neighbor_index),
                                                          searcher.features_range_last(neighbor_index),
                                                          options_.radius_);

            auto inner_neighbors_buffer = searcher(search::buffer::Unsorted(std::move(ball_view)));

            if (inner_neighbors_buffer.size() > options_.min_samples_) {
                auto inner_neighbors_indices = std::move(inner_neighbors_buffer).indices();

                // queue each newly discovered neighbor exactly once
                for (const auto& inner_neighbor_index : inner_neighbors_indices) {
                    if (!visited_indices[inner_neighbor_index]) {
                        visited_indices[inner_neighbor_index] = true;
                        neighbors_indices.push_back(inner_neighbor_index);

                    } else if (predictions[inner_neighbor_index] == static_cast<LabelType>(SampleStatus::noise)) {
                        // A border point: already visited, found not to be core, and labelled noise before
                        // any cluster reached it. It belongs to this cluster, but it is not core, so it
                        // does not expand the frontier. "Noise" is provisional until every core point has
                        // been expanded.
                        predictions[inner_neighbor_index] = cluster_label;
                    }
                }
            }
        }
        // assign neighbor_index to a cluster if its not already the case
        if (predictions[neighbor_index] == static_cast<LabelType>(SampleStatus::noise)) {
            predictions[neighbor_index] = cluster_label;
        }
    }
}

}  // namespace ffcl
