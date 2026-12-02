#pragma once

// The restart driver KMeans and both KMedoids entry points share.
//
// Each algorithm runs several initial candidates, steps every one until it stops changing (with
// patience), and keeps the candidate with the lowest loss. The only differences between the callers are
// how a candidate is built, what one step returns, and what "unchanged" means: KMeans compares the
// centroids within its tolerance, KMedoids compares the medoids exactly. All three are passed in.

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Utils.hpp"

#include "ffcl/common/math/statistics/Statistics.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>

namespace ffcl::common::algorithms {

struct RestartOptions {
    std::size_t max_iter       = 100;
    bool        early_stopping = true;
    std::size_t patience       = 0;
};

// Runs `n_candidates` restarts and returns the index of the lowest loss together with the final state of
// every candidate.
//
//   make_candidate(index)  builds the algorithm object of one restart
//   step(candidate)        advances it one iteration and returns its new state
//   loss_of(candidate)     its loss
//   same(left, right)      whether two states count as unchanged
//
// A single restart is run directly rather than through a parallel loop: the loop would build a thread
// team for one iteration, and the restart would then run inside it, so every parallel region of the
// algorithm would become a nested team rebuilt at each iteration.
template <typename Candidate,
          typename State,
          typename Factory,
          typename StepFn,
          typename LossFn,
          typename SameFn>
    requires std::invocable<const Factory&, std::size_t> &&
             std::convertible_to<std::invoke_result_t<const Factory&, std::size_t>, std::unique_ptr<Candidate>> &&
             std::invocable<const StepFn&, Candidate&> &&
             std::convertible_to<std::invoke_result_t<const StepFn&, Candidate&>, State> &&
             std::invocable<const LossFn&, Candidate&> &&
             std::invocable<const SameFn&, const State&, const State&> &&
             std::convertible_to<std::invoke_result_t<const SameFn&, const State&, const State&>, bool>
auto run_restarts(const std::size_t     n_candidates,
                  const RestartOptions& options,
                  const Factory&        make_candidate,
                  const StepFn&         step,
                  const LossFn&         loss_of,
                  const SameFn&         same) -> std::pair<std::size_t, std::vector<State>> {
    using LossType = decltype(loss_of(std::declval<Candidate&>()));

    auto candidates = std::vector<std::unique_ptr<Candidate>>(n_candidates);
    for (std::size_t index = 0; index < n_candidates; ++index) {
        candidates[index] = make_candidate(index);
    }

    auto states   = std::vector<State>(n_candidates);
    auto previous = std::vector<State>(n_candidates);
    auto losses   = std::vector<LossType>(n_candidates);

    const auto run_candidate = [&](const std::size_t index) {
        auto&       candidate          = *candidates[index];
        std::size_t patience_iteration = 0;

        for (std::size_t iteration = 0; iteration < options.max_iter; ++iteration) {
#if defined(VERBOSE) && VERBOSE == true
            // loss before the step, so the initial loss is part of the trace too
            std::cout << loss_of(candidate) << " ";
#endif
            states[index] = step(candidate);

            if (options.early_stopping && same(states[index], previous[index])) {
                if (patience_iteration == options.patience) {
                    break;
                }
                ++patience_iteration;

            } else {
                // reset the patience iteration to zero if the state has changed
                patience_iteration = 0;
            }
            previous[index] = states[index];
        }
#if defined(VERBOSE) && VERBOSE == true
        std::cout << loss_of(candidate) << "\n";
#endif
        losses[index] = loss_of(candidate);
    };

    if (n_candidates == 1) {
        run_candidate(0);

    } else {
        // several independent initialisations: parallelise over the restarts only, so a single level of
        // parallelism stays active
#if defined(_OPENMP) && THREADS_ENABLED == true
#pragma omp parallel for
#endif
        for (std::size_t index = 0; index < n_candidates; ++index) {
            run_candidate(index);
        }
    }

    const auto best_index = common::math::statistics::argmin(losses.begin(), losses.end());

    return {best_index, std::move(states)};
}

}  // namespace ffcl::common::algorithms
