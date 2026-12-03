#pragma once

#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/Comparison.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

// The selectors below are a *fat-pivot* quickselect: a Hoare two-pointer partition with a median-of-three
// pivot, where the keys equal to the pivot are gathered into one contiguous run beside it and the pivot
// position is followed through the swaps (Bentley & McIlroy, "Engineering a Sort Function", 1993).
//
// The three-way partition gathers the keys equal to the pivot into one run, which keeps them out of the
// recursion. `std::nth_element` is two-way, so on duplicate-heavy data it leaves the equal keys spread over
// both children and the recursion walks through them again. That is the reason the fat pivot is kept
// reachable; it is not the reason it is selected, because introselect is faster in time on the data the
// library actually sees (see the measurement below).
//
// Which one is faster depends on the toolchain, so both stay reachable and `kdtree::algorithms::
// kMedianSelector` is the single place that picks. Measured on this machine with g++ 16 (-Ofast,
// -march=native, 10 000 indices, 2 features, 2 000 repetitions of one median selection, shuffled input
// between repetitions): one fat-pivot selection takes 115 to 119 us, one `std::nth_element` 82 to 85 us, so
// introselect is 1.37 to 1.41 times faster here. Under g++ 11.4 the same benchmark gives 94 to 95 us
// against 81 to 82 us, and on the full tree build the two are within 1.5% of each other (see
// `kMedianSelector`).

namespace ffcl::common::algorithms {

// Counting sort of `elements` by a key in [0, n_keys). `output` receives the values in key order and is
// resized to the number of elements; the returned vector holds the start offset of every key, so its
// size is `n_keys + 1` and `start[key + 1] - start[key]` is how many elements that key has.
//
// The scatter is in element order, so equal keys keep the order they came in. The buffers are passed in
// and reused, which is what the callers in the hot paths need.
template <typename Element, typename Value, typename KeyProjection, typename ValueProjection>
auto counting_sort_by_key(std::size_t                 n_keys,
                          const std::vector<Element>& elements,
                          const KeyProjection&        key_of,
                          const ValueProjection&      value_of,
                          std::vector<Value>&         output) -> std::vector<std::size_t> {
    auto key_start = std::vector<std::size_t>(n_keys + 1, 0);

    for (const auto& element : elements) {
        ++key_start[static_cast<std::size_t>(key_of(element)) + 1];
    }
    for (std::size_t key = 0; key < n_keys; ++key) {
        key_start[key + 1] += key_start[key];
    }

    output.resize(elements.size());

    auto cursor = std::vector<std::size_t>(key_start.begin(), key_start.end() - 1);
    for (const auto& element : elements) {
        output[cursor[static_cast<std::size_t>(key_of(element))]++] = value_of(element);
    }
    return key_start;
}

// Stable radix sort of `order` by `keys`, eight bits at a time, least significant first. `buffer` is
// scratch of the same size as `order` and is left holding the last pass's input, so the caller must
// not rely on its contents.
template <typename Key, typename Index>
void stable_radix_sort_by_key(const std::vector<Key>& keys, std::vector<Index>& order, std::vector<Index>& buffer) {
    static_assert(std::is_unsigned_v<Key>, "The sort key must be an unsigned integer.");

    Key max_key = 0;
    for (const auto& key : keys) {
        max_key = std::max(max_key, key);
    }
    buffer.resize(order.size());

    constexpr std::size_t kBitsPerPass = 8;
    constexpr std::size_t kBuckets      = std::size_t{1} << kBitsPerPass;

    for (std::size_t shift = 0; shift < std::numeric_limits<Key>::digits; shift += kBitsPerPass) {
        if (shift != 0 && (max_key >> shift) == 0) {
            break;
        }
        auto count = std::array<std::size_t, kBuckets>{};
        for (const auto index : order) {
            ++count[(keys[index] >> shift) & (kBuckets - 1)];
        }
        std::size_t sum = 0;
        for (auto& value : count) {
            const auto current = value;
            value              = sum;
            sum += current;
        }
        for (const auto index : order) {
            buffer[count[(keys[index] >> shift) & (kBuckets - 1)]++] = index;
        }
        order.swap(buffer);
    }
}

// The three candidates are the first, middle and last positions of `indices`. Returns the position of
// their median (0 when there are fewer than three).
template <indices_span Indices, samples_view Samples>
std::size_t median_index_of_three(const Indices& indices, const Samples& samples, std::size_t feature_index) {
    const std::size_t indices_range_size = indices.size();

    // the median of fewer than three is the first one (left rounding)
    if (indices_range_size < 3) {
        return 0;
    }
    const auto value_at = [&](std::size_t position) { return element(samples, static_cast<std::size_t>(indices[position]), feature_index); };

    std::size_t left_index  = 0;
    std::size_t right_index = indices_range_size - 1;
    // the median index uses left rounding for ranges of sizes that are even
    std::size_t median_index = right_index / 2;

    if (value_at(median_index) < value_at(left_index)) {
        std::swap(median_index, left_index);
    }
    if (value_at(right_index) < value_at(left_index)) {
        std::swap(right_index, left_index);
    }
    if (value_at(median_index) < value_at(right_index)) {
        std::swap(median_index, right_index);
    }
    return right_index;
}

// Hoare partition of `indices` around the key at `pivot_index`, gathering the keys equal to the pivot beside
// it. Returns the pivot's final position.
template <mutable_indices_span Indices, samples_view Samples>
std::size_t partition_fat_pivot(const Indices& indices,
                                const Samples& samples,
                                std::size_t    pivot_index,
                                std::size_t    feature_index) {
    const std::size_t n_samples = indices.size();

    assert(n_samples);

    // no op if the input contains only one feature vector
    if (n_samples == 1) {
        return pivot_index;
    }
    const auto value_at = [&](std::ptrdiff_t position) {
        return element(samples, static_cast<std::size_t>(indices[static_cast<std::size_t>(position)]), feature_index);
    };
    const auto swap_positions = [&](std::ptrdiff_t lhs, std::ptrdiff_t rhs) {
        std::swap(indices[static_cast<std::size_t>(lhs)], indices[static_cast<std::size_t>(rhs)]);
    };
    // The left and right positions start out of bounds, so the increments and decrements below never leave the
    // range.
    std::ptrdiff_t left_index  = -1;
    std::ptrdiff_t right_index = static_cast<std::ptrdiff_t>(n_samples);

    const auto pivot_value = value_at(static_cast<std::ptrdiff_t>(pivot_index));

    while (true) {
        do {
            ++left_index;
        } while (value_at(left_index) < pivot_value);

        do {
            --right_index;
        } while (pivot_value < value_at(right_index));

        // the partitioning is done if the left and right indices cross
        if (left_index >= right_index) {
            break;
        }
        // here left_value >= pivot_value >= right_value
        if (inequality(pivot_value, value_at(right_index))) {
            // pivot_value > right_value: swap the left and right values
            swap_positions(left_index, right_index);
            // the pivot moved if it was on the left: follow it, and step the right index back so it does not
            // cross the pivot
            if (pivot_index == static_cast<std::size_t>(left_index)) {
                pivot_index = static_cast<std::size_t>(right_index);
                ++right_index;
            }
        } else {
            // pivot_value == right_value: put the left value next to the pivot, unless it already is the pivot
            if (equality(value_at(left_index), pivot_value)) {
                if (static_cast<std::size_t>(left_index) != pivot_index) {
                    swap_positions(left_index, static_cast<std::ptrdiff_t>(pivot_index));
                    pivot_index = static_cast<std::size_t>(left_index);
                }
            } else {
                swap_positions(left_index, static_cast<std::ptrdiff_t>(pivot_index));
                pivot_index = static_cast<std::size_t>(left_index);
            }
            // step the left index back so it does not cross the pivot
            --left_index;
        }
    }
    return pivot_index;
}

// Partially orders `indices` so that the key at position `kth_smallest` is the one that belongs there in
// sorted order. Returns the one-element sub-span of that pivot.
template <mutable_indices_span Indices, samples_view Samples>
auto quickselect_fat_pivot(const Indices& indices,
                           const Samples& samples,
                           std::size_t    kth_smallest,
                           std::size_t    feature_index) -> std::span<typename Indices::element_type> {
    std::size_t left_index  = 0;
    std::size_t right_index = indices.size() - 1;

    while (true) {
        if (left_index == right_index) {
            return indices.subspan(left_index, 1);
        }
        const auto window = indices.subspan(left_index, right_index + 1 - left_index);

        std::size_t pivot_index = median_index_of_three(window, samples, feature_index);
        // the pivot index is relative to `left_index`
        pivot_index = left_index + partition_fat_pivot(window, samples, pivot_index, feature_index);

        if (kth_smallest == pivot_index) {
            return indices.subspan(pivot_index, 1);

        } else if (kth_smallest < pivot_index) {
            right_index = pivot_index - 1;

        } else {
            left_index = pivot_index + 1;
        }
    }
}

// Sorts `indices` by the key of feature `feature_index`. Returns the position the initial pivot ended at.
template <mutable_indices_span Indices, samples_view Samples>
std::size_t quicksort(const Indices& indices,
                      const Samples& samples,
                      std::size_t    initial_pivot_index,
                      std::size_t    feature_index) {
    const std::size_t n_samples = indices.size();

    // the pivot index is already correct if the number of samples is 0 or 1
    if (n_samples < 2) {
        return initial_pivot_index;
    }
    const std::size_t new_pivot_index = partition_fat_pivot(indices, samples, initial_pivot_index, feature_index);

    const auto left_subrange  = indices.first(new_pivot_index);
    const auto right_subrange = indices.subspan(new_pivot_index + 1);

    const std::size_t pivot_index_of_left_subrange  = median_index_of_three(left_subrange, samples, feature_index);
    const std::size_t pivot_index_of_right_subrange = median_index_of_three(right_subrange, samples, feature_index);

    quicksort(left_subrange, samples, pivot_index_of_left_subrange, feature_index);
    quicksort(right_subrange, samples, pivot_index_of_right_subrange, feature_index);

    return new_pivot_index;
}

}  // namespace ffcl::common::algorithms
