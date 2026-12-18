#pragma once

#include "ffcl/common/Utils.hpp"

#include <algorithm>
#include <memory>
#include <tuple>
#include <vector>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#include <omp.h>
#elif !defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#include <thread>
#endif

namespace ffcl::common::math::linear_algebra {

template <typename SamplesIterator>
auto transpose_sequential(const SamplesIterator& samples_range_first,
                          const SamplesIterator& samples_range_last,
                          std::size_t            n_features) {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    const std::size_t n_samples = get_n_samples(samples_range_first, samples_range_last, n_features);

    std::vector<DataType> transposed(n_samples * n_features);

    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
            transposed[feature_index * n_samples + sample_index] =
                samples_range_first[sample_index * n_features + feature_index];
        }
    }
    // transposed data, number of samples (transposed), number of features (transposed)
    return std::make_tuple(transposed, n_features, n_samples);
}

template <typename SamplesIterator>
auto transpose_parallel_openmp(const SamplesIterator& samples_range_first,
                               const SamplesIterator& samples_range_last,
                               std::size_t            n_features) {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    const std::size_t n_samples = get_n_samples(samples_range_first, samples_range_last, n_features);

    std::vector<DataType> transposed(n_samples * n_features);
    std::size_t           output_n_samples  = n_features;
    std::size_t           output_n_features = n_samples;

    static constexpr std::size_t block_size = 64;

    // The block grid is flattened into one index so the loop can be parallelised without `collapse`,
    // which MSVC's LLVM OpenMP miscompiles here (C1001) and its OpenMP 2.0 does not have at all.
    const std::size_t n_sample_blocks  = (n_samples + block_size - 1) / block_size;
    const std::size_t n_feature_blocks = (n_features + block_size - 1) / block_size;
    const std::size_t n_blocks         = n_sample_blocks * n_feature_blocks;

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 4)
#endif
    // MSVC's OpenMP requires a signed loop variable (C3016).
    for (std::ptrdiff_t block_index = 0; block_index < static_cast<std::ptrdiff_t>(n_blocks); ++block_index) {
        const auto block         = static_cast<std::size_t>(block_index);
        const auto sample_index  = (block / n_feature_blocks) * block_size;
        const auto feature_index = (block % n_feature_blocks) * block_size;
        const auto sample_end    = std::min(sample_index + block_size, n_samples);
        const auto feature_end   = std::min(feature_index + block_size, n_features);

        for (std::size_t i = sample_index; i < sample_end; ++i) {
            for (std::size_t j = feature_index; j < feature_end; ++j) {
                transposed[j * n_samples + i] = samples_range_first[i * n_features + j];
            }
        }
    }
    // transposed data, number of samples (transposed), number of features (transposed)
    return std::make_tuple(transposed, output_n_samples, output_n_features);
}

template <typename SamplesIterator>
auto transpose(const SamplesIterator& samples_range_first,
               const SamplesIterator& samples_range_last,
               std::size_t            n_features) {
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
    return transpose_parallel_openmp(samples_range_first, samples_range_last, n_features);
#else
    return transpose_sequential(samples_range_first, samples_range_last, n_features);
#endif
}

}  // namespace ffcl::common::math::linear_algebra