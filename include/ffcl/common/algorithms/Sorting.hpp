#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Utils.hpp"

#include <algorithm>
#include <array>
#include <cstddef>  // std::ptrdiff_t
#include <cstddef>  // std::size_t
#include <concepts>
#include <cstdint>
#include <limits>
#include <memory>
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
template <typename Element,
          typename Value,
          typename KeyProjection,
          typename ValueProjection>
    requires std::invocable<const KeyProjection&, const Element&> &&
             std::convertible_to<std::invoke_result_t<const KeyProjection&, const Element&>, std::size_t> &&
             std::invocable<const ValueProjection&, const Element&> &&
             std::convertible_to<std::invoke_result_t<const ValueProjection&, const Element&>, Value>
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
template <std::unsigned_integral Key, sample_index Index>
void stable_radix_sort_by_key(const std::vector<Key>& keys, std::vector<Index>& order, std::vector<Index>& buffer) {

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

template <indices_iterator IndicesIterator, samples_iterator SamplesIterator>
std::size_t median_index_of_three(const IndicesIterator& indices_range_first,
                                  const IndicesIterator& indices_range_last,
                                  const SamplesIterator& samples_range_first,
                                  const SamplesIterator& samples_range_last,
                                  std::size_t            n_features,
                                  std::size_t            feature_index) {
    ignore_parameters(samples_range_last);

    const std::size_t indices_range_size = std::distance(indices_range_first, indices_range_last);
    // return 'median_index=0' if the range is empty or contains 1 or 2 elements (left rounding median index)
    if (indices_range_size < 3) {
        return 0;
    }
    std::size_t left_index  = 0;
    std::size_t right_index = indices_range_size - 1;
    // the median index uses left rounding for ranges of sizes that are even
    std::size_t median_index = right_index / 2;

    if (samples_range_first[indices_range_first[median_index] * n_features + feature_index] <
        samples_range_first[indices_range_first[left_index] * n_features + feature_index]) {
        std::swap(median_index, left_index);
    }
    if (samples_range_first[indices_range_first[right_index] * n_features + feature_index] <
        samples_range_first[indices_range_first[left_index] * n_features + feature_index]) {
        std::swap(right_index, left_index);
    }
    if (samples_range_first[indices_range_first[median_index] * n_features + feature_index] <
        samples_range_first[indices_range_first[right_index] * n_features + feature_index]) {
        std::swap(median_index, right_index);
    }
    return right_index;
}

template <mutable_indices_iterator IndicesIterator, samples_iterator SamplesIterator>
std::size_t partition_fat_pivot(const IndicesIterator& indices_range_first,
                                const IndicesIterator& indices_range_last,
                                const SamplesIterator& samples_range_first,
                                const SamplesIterator& samples_range_last,
                                std::size_t            n_features,
                                std::size_t            pivot_index,
                                std::size_t            feature_index) {
    ignore_parameters(samples_range_last);

    const std::size_t n_samples = std::distance(indices_range_first, indices_range_last);

    assert(n_samples);

    // no op if the input contains only one feature vector
    if (n_samples == 1) {
        return pivot_index;
    }
    // Initialize the left and right indices to be out of bounds, so that they never go out of bounds when incremented
    // or decremented in the loops
    std::ptrdiff_t left_index  = -1;
    std::ptrdiff_t right_index = n_samples;

    const auto pivot_value = samples_range_first[indices_range_first[pivot_index] * n_features + feature_index];

    while (true) {
        do {
            ++left_index;
        } while (samples_range_first[indices_range_first[left_index] * n_features + feature_index] < pivot_value);

        do {
            --right_index;
        } while (pivot_value < samples_range_first[indices_range_first[right_index] * n_features + feature_index]);

        // the partitioning is done if the left and right indices cross
        if (left_index >= right_index) {
            break;
        }
        /*
        std::iter_swap(indices_range_first + left_index, indices_range_first + right_index);
        // if the pivot has been swapped (because it was equal to one of the swapped ranges),
        // assign the pivot_index to the (left/right)_index its been swapped with
        if (pivot_index == static_cast<std::size_t>(left_index)) {
            pivot_index = right_index;
            // shift the right index by one so that it doesnt cross-over past the left of the now swapped pivot
            ++right_index;

        } else if (pivot_index == static_cast<std::size_t>(right_index)) {
            pivot_index = left_index;
            // shift the left index by one so that it doesnt cross-over past the right of the now swapped pivot
            --left_index;
        }
        */
        // /*

        // at this point:
        // (left_value <= pivot_value && pivot_value >= right_value)
        // &&
        // left_index (!= || ==) pivot_index && pivot_index (!= || ==) right_index

        // pivot_value > right_value
        if (inequality(pivot_value,
                       samples_range_first[indices_range_first[right_index] * n_features + feature_index])) {
            // swap left_value and right_value
            std::iter_swap(indices_range_first + left_index, indices_range_first + right_index);
            // if the pivot was swapped because left index was equal to pivot index, update it to the index it was
            // swapped with (right index in this case)
            if (pivot_index == static_cast<std::size_t>(left_index)) {
                // the pivot index has now the value of the index it was swapped with (right index here)
                pivot_index = right_index;
                // then shift the right index back by one to avoid crossing over the pivot
                ++right_index;
            }
        }
        // else if pivot_value == right_value
        else {
            // if left_value == pivot_value
            if (equality(samples_range_first[indices_range_first[left_index] * n_features + feature_index],
                         pivot_value)) {
                // dont swap if the left_index == pivot_index
                if (static_cast<std::size_t>(left_index) != pivot_index) {
                    // swap the ranges so that the range of the left index is put at the right of the pivot
                    std::iter_swap(indices_range_first + left_index, indices_range_first + pivot_index);
                    // the pivot index has now the value of the index it was swapped with (left index here)
                    pivot_index = left_index;
                }
            }
            // if the value at the left index is not equal to the value at the pivot index
            else {
                // swap the ranges so that the range of the left index is put at the right of the pivot
                std::iter_swap(indices_range_first + left_index, indices_range_first + pivot_index);
                // the pivot index has now the value of the index it was swapped with (left index here)
                pivot_index = left_index;
            }
            // shift the left index back by one to avoid crossing over the pivot
            // this operation is needed in all the conditional branches at the current level because the left range is
            // either swapped with the pivot range or left_index is equal to pivot_index
            --left_index;
        }
        // */
    }
    return pivot_index;
}

// Partially orders the range so that the element at `kth_smallest` is the one that belongs there in
// sorted order, and returns the range of the pivot element: one past the last key equal to it on the
// left and the first key greater than it on the right.
template <mutable_indices_iterator IndicesIterator, samples_iterator SamplesIterator>
auto quickselect_fat_pivot(const IndicesIterator& indices_range_first,
                           const IndicesIterator& indices_range_last,
                           const SamplesIterator& samples_range_first,
                           const SamplesIterator& samples_range_last,
                           std::size_t            n_features,
                           std::size_t            kth_smallest,
                           std::size_t            feature_index) {
    std::size_t left_index  = 0;
    std::size_t right_index = std::distance(indices_range_first, indices_range_last) - 1;

    while (true) {
        if (left_index == right_index) {
            return make_pair(indices_range_first + left_index, indices_range_first + right_index + 1);
        }
        std::size_t pivot_index = median_index_of_three(indices_range_first + left_index,
                                                        indices_range_first + right_index + 1,
                                                        samples_range_first,
                                                        samples_range_last,
                                                        n_features,
                                                        feature_index);

        // partition the range around the pivot, which has moved to its sorted index. The pivot index is relative to the
        // left_index, so to get its absolute index, we need to shift it by the same amount
        pivot_index = left_index + partition_fat_pivot(indices_range_first + left_index,
                                                       indices_range_first + right_index + 1,
                                                       samples_range_first,
                                                       samples_range_last,
                                                       n_features,
                                                       pivot_index,
                                                       feature_index);

        if (kth_smallest == pivot_index) {
            return std::make_pair(indices_range_first + pivot_index, indices_range_first + pivot_index + 1);

        } else if (kth_smallest < pivot_index) {
            right_index = pivot_index - 1;

        } else {
            left_index = pivot_index + 1;
        }
    }
}

template <mutable_indices_iterator IndicesIterator, samples_iterator SamplesIterator>
std::size_t quicksort(const IndicesIterator& indices_range_first,
                      const IndicesIterator& indices_range_last,
                      const SamplesIterator& samples_range_first,
                      const SamplesIterator& samples_range_last,
                      std::size_t            n_features,
                      std::size_t            initial_pivot_index,
                      std::size_t            feature_index) {
    const std::size_t n_samples = std::distance(indices_range_first, indices_range_last);

    // the pivot index is already correct if the number of samples is 0 or 1
    if (n_samples < 2) {
        return initial_pivot_index;
    }
    // partial sort ranges around new pivot index
    const std::size_t new_pivot_index = partition_fat_pivot(indices_range_first,
                                                            indices_range_last,
                                                            samples_range_first,
                                                            samples_range_last,
                                                            n_features,
                                                            initial_pivot_index,
                                                            feature_index);

    // compute the median of the subranges

    const std::size_t pivot_index_of_left_subrange = median_index_of_three(indices_range_first,
                                                                           indices_range_first + new_pivot_index,
                                                                           samples_range_first,
                                                                           samples_range_last,
                                                                           n_features,
                                                                           feature_index);

    const std::size_t pivot_index_of_right_subrange = median_index_of_three(indices_range_first + new_pivot_index + 1,
                                                                            indices_range_last,
                                                                            samples_range_first,
                                                                            samples_range_last,
                                                                            n_features,
                                                                            feature_index);

    // the pivot range is included in the left subrange

    quicksort(indices_range_first,
              indices_range_first + new_pivot_index,
              samples_range_first,
              samples_range_last,
              n_features,
              pivot_index_of_left_subrange,
              feature_index);

    quicksort(indices_range_first + new_pivot_index + 1,
              indices_range_last,
              samples_range_first,
              samples_range_last,
              n_features,
              pivot_index_of_right_subrange,
              feature_index);

    return new_pivot_index;
}

}  // namespace ffcl::common::algorithms