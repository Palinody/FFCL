#pragma once

#include "ffcl/common/Views.hpp"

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

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for collapse(2)
#endif
    for (std::size_t sample_index = 0; sample_index < n_rows; sample_index += kBlockSize) {
        for (std::size_t feature_index = 0; feature_index < n_columns; feature_index += kBlockSize) {
            for (std::size_t i = sample_index; i < sample_index + kBlockSize && i < n_rows; ++i) {
                for (std::size_t j = feature_index; j < feature_index + kBlockSize && j < n_columns; ++j) {
                    transposed[j * n_rows + i] = element(samples, i, j);
                }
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
