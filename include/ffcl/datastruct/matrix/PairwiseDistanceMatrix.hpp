#pragma once

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/math/Finite.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"

#include <algorithm>
#include <cstddef>  // std::size_t
#include <memory>
#include <stdexcept>
#include <vector>

#include <iomanip>  // std::setw, std::fixed
#include <iostream>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#include <omp.h>
#endif

namespace ffcl::datastruct {

// A full, symmetric n x n distance matrix.
//
// It is square rather than triangular because the k-medoids swap loop reads one candidate's distances to
// every sample. In a triangular matrix that is a row for the samples before the candidate and a column
// for the ones after it, and a column read touches a new page almost every entry. Square, the whole row is
// contiguous. Memory is the same as the two triangles the callers used to keep: one square matrix instead
// of one copy of each half.
//
// The entries are filled block by block, so the transposed write stays inside a cache-resident tile.
template <typename SamplesIterator>
class PairwiseDistanceMatrix {
  public:
    static_assert(common::is_iterator<SamplesIterator>::value, "SamplesIterator is not an iterator");

    using ValueType = typename std::iterator_traits<SamplesIterator>::value_type;

    static_assert(std::is_trivial_v<ValueType>, "ValueType must be trivial.");

    using DatasetDescriptorType = std::tuple<SamplesIterator, SamplesIterator, std::size_t>;

    // Side of the square tile the matrix is filled in.
    static constexpr std::size_t kBlockSize = 64;

    PairwiseDistanceMatrix(const SamplesIterator& samples_range_first,
                           const SamplesIterator& samples_range_last,
                           std::size_t            n_features);

    PairwiseDistanceMatrix(const DatasetDescriptorType& dataset_descriptor);

    auto operator()(std::size_t row_index, std::size_t column_index) const;

    // First entry of a row. The row is contiguous, so a caller that walks one candidate against every
    // sample reads a straight line of memory.
    auto row(std::size_t row_index) const -> const ValueType*;

    std::size_t n_rows() const {
        return n_samples_;
    }

    std::size_t n_columns() const {
        return this->n_rows();
    }

  private:
    auto compute_pairwise_distances(const SamplesIterator& samples_range_first,
                                    const SamplesIterator& samples_range_last,
                                    std::size_t            n_features);

    auto compute_pairwise_distances(const DatasetDescriptorType& dataset_descriptor);

    std::size_t n_samples_;

    std::vector<ValueType> data_;
};

template <typename SamplesIterator>
PairwiseDistanceMatrix<SamplesIterator>::PairwiseDistanceMatrix(const SamplesIterator& samples_range_first,
                                                                const SamplesIterator& samples_range_last,
                                                                std::size_t            n_features)
  : n_samples_{common::validate_sample_shape(samples_range_first, samples_range_last, n_features)}
  , data_{compute_pairwise_distances(samples_range_first, samples_range_last, n_features)} {}

template <typename SamplesIterator>
PairwiseDistanceMatrix<SamplesIterator>::PairwiseDistanceMatrix(const DatasetDescriptorType& dataset_descriptor)
  : n_samples_{common::validate_sample_shape(std::get<0>(dataset_descriptor),
                                             std::get<1>(dataset_descriptor),
                                             std::get<2>(dataset_descriptor))}
  , data_{compute_pairwise_distances(dataset_descriptor)} {}

template <typename SamplesIterator>
auto PairwiseDistanceMatrix<SamplesIterator>::operator()(std::size_t row_index, std::size_t column_index) const {
    return data_[row_index * n_samples_ + column_index];
}

template <typename SamplesIterator>
auto PairwiseDistanceMatrix<SamplesIterator>::row(std::size_t row_index) const -> const ValueType* {
    return data_.data() + row_index * n_samples_;
}

template <typename SamplesIterator>
auto PairwiseDistanceMatrix<SamplesIterator>::compute_pairwise_distances(const SamplesIterator& samples_range_first,
                                                                         const SamplesIterator& samples_range_last,
                                                                         std::size_t            n_features) {
#if FFCL_VALIDATE_INPUT == 1
    // a NaN or infinite coordinate would poison a whole row and column of the matrix
    common::validate_finite_samples(samples_range_first, samples_range_last);
#endif

    const std::size_t n_samples = common::get_n_samples(samples_range_first, samples_range_last, n_features);

    // The diagonal stays zero, which is what the value initialisation writes.
    auto distance_matrix = std::vector<ValueType>(n_samples * n_samples, ValueType{});

    const std::size_t n_blocks = (n_samples + kBlockSize - 1) / kBlockSize;

    // Every entry is computed once and written to both halves. A block writes the tiles below and on the
    // diagonal only, so no two threads ever write the same entry.
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (std::ptrdiff_t row_block = 0; row_block < static_cast<std::ptrdiff_t>(n_blocks); ++row_block) {
        const std::size_t row_begin = static_cast<std::size_t>(row_block) * kBlockSize;
        const std::size_t row_end   = std::min(n_samples, row_begin + kBlockSize);

        for (std::size_t column_block = 0; column_block <= static_cast<std::size_t>(row_block); ++column_block) {
            const std::size_t column_begin = column_block * kBlockSize;
            const std::size_t column_end   = std::min(n_samples, column_begin + kBlockSize);

            for (std::size_t row_index = row_begin; row_index < row_end; ++row_index) {
                for (std::size_t column_index = column_begin; column_index < column_end && column_index < row_index;
                     ++column_index) {
                    const auto distance = common::math::heuristics::auto_distance(
                        samples_range_first + row_index * n_features,
                        samples_range_first + row_index * n_features + n_features,
                        samples_range_first + column_index * n_features,
                        samples_range_first + column_index * n_features + n_features);

                    distance_matrix[row_index * n_samples + column_index] = distance;
                    distance_matrix[column_index * n_samples + row_index] = distance;
                }
            }
        }
    }
    return distance_matrix;
}

template <typename SamplesIterator>
auto PairwiseDistanceMatrix<SamplesIterator>::compute_pairwise_distances(
    const DatasetDescriptorType& dataset_descriptor) {
    return compute_pairwise_distances(std::get<0>(dataset_descriptor),
                                      std::get<1>(dataset_descriptor),
                                      std::get<2>(dataset_descriptor));
}

template <typename Matrix>
void print_matrix(const Matrix& matrix) {
    static constexpr std::size_t integral_cout_width = 3;
    static constexpr std::size_t decimal_cout_width  = 3;

    for (std::size_t row_index = 0; row_index < matrix.n_rows(); ++row_index) {
        for (std::size_t column_index = 0; column_index < matrix.n_columns(); ++column_index) {
            // Set the output format
            std::cout << std::setw(integral_cout_width + decimal_cout_width + 1) << std::fixed
                      << std::setprecision(decimal_cout_width) << matrix(row_index, column_index) << " ";
        }
        std::cout << "\n";
    }
}

}  // namespace ffcl::datastruct
