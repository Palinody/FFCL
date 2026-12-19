#pragma once

// Speculative eager swap loop shared by FasterPAM and both FasterMSC branches.
//
// The eager swap search is sequential by construction: an accepted swap changes the buffers every later
// candidate is evaluated against, so the candidates cannot simply be split between threads. The loop is
// therefore run in batches:
//
//   1. collect the next `batch_size` candidates that pass `skip` against the current buffers,
//   2. evaluate all of them in parallel (evaluation only reads the buffers),
//   3. walk the batch in index order and apply the first accepted result,
//   4. restart right after that candidate, or after the whole batch when none was accepted.
//
// Every candidate before the accepted one saw exactly the state the sequential loop would have shown
// it and was rejected, so the sequence of applied swaps is the same as the sequential one.

#include "ffcl/common/Parallel.hpp"

#include <algorithm>

#include <cstddef>
#include <vector>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#include <omp.h>
#endif

namespace ffcl::kmedoids {

// Candidates evaluated per thread and per batch. A batch is only useful when improving swaps are rare,
// which is the case once the medoids have settled, so the batch is kept modest.
inline constexpr std::size_t kCandidatesPerThread = 16;

inline auto eager_swap_batch_size(std::size_t n_samples) -> std::size_t {
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
    const auto n_threads = common::thread_count();

    if (n_threads == 1) {
        // one thread: a batch would only evaluate candidates the sequential loop never reaches
        return 1;
    }
    return std::min(n_samples, std::max<std::size_t>(1, kCandidatesPerThread * n_threads));
#else
    (void)n_samples;
    return 1;
#endif
}

// `skip(candidate)` decides whether a candidate is evaluated at all, `evaluate(candidate)` computes the
// swap result against the current buffers, `accept(result)` decides whether it is applied and
// `apply(candidate, result)` performs the swap and refreshes the buffers.
//
// `limit` is the position the previous pass applied its last swap at. Every candidate after it was
// already evaluated against the state that pass ended in and rejected, and evaluation is deterministic,
// so this pass can stop there. A swap applied here cancels the limit, because everything after it has to
// be looked at again. The position of this pass's last applied swap is returned, for the next pass.
//
// A pass that applies nothing returns 0: every candidate it looked at was rejected against buffers that did
// not change, so a further pass would reject them all again and has nothing to evaluate. Returning
// `n_samples` there would make every extra pass (patience above zero, or early stopping off) a full one.
template <typename ResultType, typename Skip, typename Evaluate, typename Accept, typename Apply>
auto eager_swap_loop(std::size_t     n_samples,
                     std::size_t     batch_size,
                     const Skip&     skip,
                     const Evaluate& evaluate,
                     const Accept&   accept,
                     const Apply&    apply,
                     std::size_t     limit) -> std::size_t {
    auto candidates = std::vector<std::size_t>{};
    auto results    = std::vector<ResultType>{};

    candidates.reserve(batch_size);
    results.resize(batch_size);

    std::size_t next_index   = 0;
    std::size_t last_applied = 0;
    // A batch is wasted work when an early candidate is accepted, which is the common case while the
    // medoids are still moving. The batch therefore starts at one - the sequential loop - and doubles
    // after every fully rejected batch, up to `batch_size`. The result does not depend on the batch
    // size, only the amount of work done in parallel.
    std::size_t current_batch_size = 1;

    while (next_index < limit) {
        candidates.clear();

        // the skip test is evaluated against the buffers as they are now, which is what the sequential
        // loop would see for these candidates
        while (next_index < limit && candidates.size() < current_batch_size) {
            if (!skip(next_index)) {
                candidates.emplace_back(next_index);
            }
            ++next_index;
        }
        if (candidates.empty()) {
            continue;
        }
        const auto batch_count = candidates.size();

        if (batch_count > results.size()) {
            results.resize(batch_count);
        }
        if (batch_count == 1) {
            // a one-candidate batch is the sequential loop; entering a parallel region for it would cost
            // more than the evaluation
            results[0] = evaluate(candidates[0]);

        } else {
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(static)
#endif
            // MSVC's OpenMP requires a signed loop variable (C3016).
            for (std::ptrdiff_t batch_index = 0; batch_index < static_cast<std::ptrdiff_t>(batch_count);
                 ++batch_index) {
                results[static_cast<std::size_t>(batch_index)] =
                    evaluate(candidates[static_cast<std::size_t>(batch_index)]);
            }
        }

        auto accepted_index = batch_count;

        for (std::size_t batch_index = 0; batch_index < batch_count; ++batch_index) {
            if (accept(results[batch_index])) {
                accepted_index = batch_index;
                break;
            }
        }
        if (accepted_index == batch_count) {
            current_batch_size = std::min(batch_size, 2 * current_batch_size);
            continue;
        }
        apply(candidates[accepted_index], results[accepted_index]);

        // everything after the applied candidate has to be re-evaluated against the new buffers
        last_applied       = candidates[accepted_index];
        next_index         = last_applied + 1;
        limit              = n_samples;
        current_batch_size = 1;
    }
    return last_applied;
}

}  // namespace ffcl::kmedoids
