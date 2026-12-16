#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/Finite.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"

#include <algorithm>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <vector>
#include "ffcl/common/Mdspan.hpp"

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#include <omp.h>
#endif

namespace ffcl::datastruct {

// The distance between every pair of samples of a samples view, computed once and stored as a square row-major
// matrix. `Samples` is the view type it was built from: the k-medoids algorithms are templated on it, so a
// matrix and the samples it describes always agree on the feature type.
template <samples_view Samples>
class PairwiseDistanceMatrix {
  public:
    using SamplesViewType = Samples;
    using ValueType       = feature_type_t<Samples>;
    using MatrixViewType  = ffcl::mdspan<const ValueType, ffcl::dextents<std::size_t, 2>>;

    explicit PairwiseDistanceMatrix(const Samples& samples);

    auto operator()(std::size_t row_index, std::size_t column_index) const -> ValueType {
        return data_[row_index * n_samples_ + column_index];
    }

    std::size_t n_rows() const {
        return n_samples_;
    }

    std::size_t n_columns() const {
        return n_samples_;
    }

    // One sample's distances to every sample, contiguous.
    const ValueType* row_data(std::size_t row_index) const {
        return data_.data() + row_index * n_samples_;
    }

    // The whole matrix as a read-only `ffcl::mdspan`.
    auto view() const -> MatrixViewType {
        return MatrixViewType(data_.data(), n_samples_, n_samples_);
    }

  private:
    static auto compute_pairwise_distances(const Samples& samples) -> std::vector<ValueType>;

    std::size_t            n_samples_;
    std::vector<ValueType> data_;
};

template <samples_view Samples>
PairwiseDistanceMatrix(const Samples&) -> PairwiseDistanceMatrix<Samples>;

template <samples_view Samples>
PairwiseDistanceMatrix<Samples>::PairwiseDistanceMatrix(const Samples& samples)
  : n_samples_{ffcl::n_samples(samples)}
  , data_{compute_pairwise_distances(samples)} {}

template <samples_view Samples>
auto PairwiseDistanceMatrix<Samples>::compute_pairwise_distances(const Samples& samples) -> std::vector<ValueType> {
    // A NaN or infinite coordinate would poison a whole row and column of the matrix.
    common::validate_finite_samples(samples);

    const std::size_t n_samples = ffcl::n_samples(samples);

    // The full square matrix, row major: the k-medoids swap loops read one candidate's distances to every
    // sample, and with a lower triangle only half of that row was contiguous; the other half was a column read
    // with a stride of the row index, so a new page every read past a thousand samples.
    //
    // Each distance is still computed once, as the lower-triangle entry (row > column) with the same
    // expression, and written to both halves. The matrix is filled tile by tile so that the mirrored writes,
    // which go down a column, stay within a few cache lines.
    auto distance_matrix = std::vector<ValueType>(n_samples * n_samples);

    constexpr std::size_t kTileSize = 64;

    const std::size_t n_tiles = (n_samples + kTileSize - 1) / kTileSize;

    // Every tile row writes its own rows and the matching columns of the upper triangle, which no other tile
    // row writes, so the tile rows are independent.
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (std::size_t row_tile = 0; row_tile < n_tiles; ++row_tile) {
        const std::size_t row_first = row_tile * kTileSize;
        const std::size_t row_last  = std::min(row_first + kTileSize, n_samples);

        for (std::size_t column_first = 0; column_first < row_last; column_first += kTileSize) {
            for (std::size_t row_index = std::max<std::size_t>(row_first, 1); row_index < row_last; ++row_index) {
                const std::size_t column_last = std::min(column_first + kTileSize, row_index);

                for (std::size_t column_index = column_first; column_index < column_last; ++column_index) {
                    const auto distance =
                        common::math::heuristics::auto_distance(row(samples, row_index), row(samples, column_index));

                    distance_matrix[row_index * n_samples + column_index] = distance;
                    distance_matrix[column_index * n_samples + row_index] = distance;
                }
            }
        }
    }
    return distance_matrix;
}

template <typename Matrix>
void print_matrix(const Matrix& matrix) {
    static constexpr std::size_t integral_cout_width = 3;
    static constexpr std::size_t decimal_cout_width  = 3;

    for (std::size_t row_index = 0; row_index < matrix.n_rows(); ++row_index) {
        for (std::size_t column_index = 0; column_index < matrix.n_columns(); ++column_index) {
            std::cout << std::setw(integral_cout_width + decimal_cout_width + 1) << std::fixed
                      << std::setprecision(decimal_cout_width) << matrix(row_index, column_index) << " ";
        }
        std::cout << "\n";
    }
}

}  // namespace ffcl::datastruct
