#pragma once

// The small parallel helpers the algorithms share.
//
// OpenMP is only linked when `THREADS_ENABLED` is on, so every helper here degrades to the sequential
// form in the default build instead of guarding each call site.

#include <algorithm>
#include <cstddef>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#include <omp.h>
#endif

namespace ffcl::common {

// The number of threads the next parallel region can use. One in the default build.
inline auto thread_count() -> std::size_t {
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
    return static_cast<std::size_t>(std::max(1, omp_get_max_threads()));
#else
    return std::size_t{1};
#endif
}

// The thread the caller runs on, which is the index into its per-thread buffers.
inline auto thread_index() -> std::size_t {
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
    return static_cast<std::size_t>(omp_get_thread_num());
#else
    return std::size_t{0};
#endif
}

// `body(index)` for every index of [0, count), on several threads when the build has them and the
// range is long enough to pay for the team. `body` may write anything that belongs to its own index.
template <typename Body>
void parallel_for_indices(std::size_t count, [[maybe_unused]] std::size_t min_parallel, Body body) {
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 8) if (count >= min_parallel)
#endif
    // MSVC's OpenMP requires a signed loop variable (C3016); the cast back is safe because index is
    // non-negative and below count.
    for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(count); ++index) {
        body(static_cast<std::size_t>(index));
    }
}

// `body(index)` for every index of [0, count), summed. The partial sums are combined in thread order,
// so the result does not depend on how the work was scheduled.
template <typename Value, typename Body>
auto parallel_sum_indices(std::size_t count, [[maybe_unused]] std::size_t min_parallel, Value init, Body body)
    -> Value {
    auto total = init;
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 8) reduction(+ : total) if (count >= min_parallel)
#endif
    for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(count); ++index) {
        total += body(static_cast<std::size_t>(index));
    }
    return total;
}

}  // namespace ffcl::common
