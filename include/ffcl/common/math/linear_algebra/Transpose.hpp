#pragma once

#include "ffcl/common/Views.hpp"

#include <algorithm>
#include <cstddef>
#include <tuple>
#include <vector>
#include "ffcl/common/Mdspan.hpp"

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#include <omp.h>
#endif

namespace ffcl::common::math::linear_algebra {

// The transpose of a samples view without copying anything: the same buffer seen column-major
// (`ffcl::layout_left`), with the two extents (and their static values) swapped. Element (feature, sample) of the
// result is element (sample, feature) of the input.
template <samples_view Samples>
constexpr auto transposed_view(const Samples& samples) {
    using Extents = ffcl::extents<std::size_t, static_n_features_v<Samples>, static_n_samples_v<Samples>>;
    using View    = ffcl::mdspan<typename Samples::element_type, Extents, ffcl::layout_left>;

    return View(samples.data_handle(), Extents(n_features(samples), n_samples(samples)));
}

// The transpose copied into a new row-major buffer: (values, number of rows, number of columns).
template <samples_view Samples>
auto transpose_sequential(const Samples& samples) {
    const auto n_rows    = n_samples(samples);
    const auto n_columns = n_features(samples);

    auto transposed = std::vector<feature_type_t<Samples>>(n_rows * n_columns);

    for (std::size_t sample_index = 0; sample_index < n_rows; ++sample_index) {
        for (std::size_t feature_index = 0; feature_index < n_columns; ++feature_index) {
            transposed[feature_index * n_rows + sample_index] = element(samples, sample_index, feature_index);
        }
    }
    return std::make_tuple(std::move(transposed), n_columns, n_rows);
}

// The same, by 64 x 64 blocks spread over the threads.
template <samples_view Samples>
auto transpose_parallel_openmp(const Samples& samples) {
    const auto n_rows    = n_samples(samples);
    const auto n_columns = n_features(samples);

    auto transposed = std::vector<feature_type_t<Samples>>(n_rows * n_columns);

    static constexpr std::size_t kBlockSize = 64;

    // The block grid is flattened into one index so the loop can be parallelised without `collapse`,
    // which MSVC's LLVM OpenMP miscompiles here (C1001) and its OpenMP 2.0 does not have at all.
    const std::size_t n_row_blocks    = (n_rows + kBlockSize - 1) / kBlockSize;
    const std::size_t n_column_blocks = (n_columns + kBlockSize - 1) / kBlockSize;
    const std::size_t n_blocks        = n_row_blocks * n_column_blocks;

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 4)
#endif
    // MSVC's OpenMP requires a signed loop variable (C3016).
    for (std::ptrdiff_t block_index = 0; block_index < static_cast<std::ptrdiff_t>(n_blocks); ++block_index) {
        const auto block         = static_cast<std::size_t>(block_index);
        const auto sample_index  = (block / n_column_blocks) * kBlockSize;
        const auto feature_index = (block % n_column_blocks) * kBlockSize;
        const auto sample_end    = std::min(sample_index + kBlockSize, n_rows);
        const auto feature_end   = std::min(feature_index + kBlockSize, n_columns);

        for (std::size_t i = sample_index; i < sample_end; ++i) {
            for (std::size_t j = feature_index; j < feature_end; ++j) {
                transposed[j * n_rows + i] = element(samples, i, j);
            }
        }
    }
    return std::make_tuple(std::move(transposed), n_columns, n_rows);
}

template <samples_view Samples>
auto transpose(const Samples& samples) {
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
    return transpose_parallel_openmp(samples);
#else
    return transpose_sequential(samples);
#endif
}

}  // namespace ffcl::common::math::linear_algebra
