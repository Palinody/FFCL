#pragma once

// Shared harness for the FFCL benchmark.
//
// Every measurement is one JSON line, so a run can be merged and ranked by the scripts in
// benchmark/scripts/.
//
// Timing policy, applied to every single measurement: run the workload `kTries` times and report both
// the mean and the median. Three tries keeps a full run short while still being able to spot a first
// iteration that pays for lazy initialisation or a cold cache.

#include "ffcl/benchmark/Cell.hpp"
#include "ffcl/benchmark/Dataset.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iterator>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#include <omp.h>
#endif

namespace ffcl::benchmark {

inline constexpr std::size_t kTries = 3;

// FFCL_TRIES overrides the number of tries per measurement. A row that costs seconds per run (k-medoids
// at 10 000 samples) is measured fewer times so that a full matrix stays affordable.
inline auto tries_from_environment() -> std::size_t {
    if (const auto* value = std::getenv("FFCL_TRIES")) {
        return std::max<std::size_t>(1, std::stoul(value));
    }
    return kTries;
}

// The thread count a row really runs on, recorded in the measurement so that a merged matrix can tell a
// one-thread row from a six-thread one.
inline auto current_threads() -> std::size_t {
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
    return static_cast<std::size_t>(omp_get_max_threads());
#else
    return 1;
#endif
}

// FFCL_FIXED_INIT=1 replaces a random starting point with a fixed one, so that a row can be compared
// between two builds. KMeans and KMedoids seed their generator from the hardware and otherwise move by
// 15 to 30% between identical runs.
inline auto fixed_init_from_environment() -> bool {
    const auto* value = std::getenv("FFCL_FIXED_INIT");
    return value && std::string(value) == "1";
}

// The starting positions a fixed-init row uses: `count` distinct sample indices spread over the dataset.
inline auto fixed_init_indices(std::size_t count, std::size_t n_samples) -> std::vector<std::size_t> {
    auto indices = std::vector<std::size_t>(count);
    for (std::size_t index = 0; index < count; ++index) {
        indices[index] = (index * 1237 + 11) % n_samples;
    }
    return indices;
}

// Those positions as coordinates: the feature rows of the fixed indices, flattened row-major. This is
// the shape KMeans' centroids initializer returns, and KMedoids takes the indices directly.
template <typename SamplesIterator>
inline auto fixed_init_rows(const SamplesIterator& samples_range_first,
                            const SamplesIterator& samples_range_last,
                            std::size_t            n_features,
                            std::size_t            count)
    -> std::vector<typename std::iterator_traits<SamplesIterator>::value_type> {
    using Data = typename std::iterator_traits<SamplesIterator>::value_type;

    const auto n_samples =
        static_cast<std::size_t>(std::distance(samples_range_first, samples_range_last)) / n_features;

    auto rows = std::vector<Data>{};
    rows.reserve(count * n_features);
    for (const auto index : fixed_init_indices(count, n_samples)) {
        rows.insert(rows.end(),
                    samples_range_first + static_cast<std::ptrdiff_t>(index * n_features),
                    samples_range_first + static_cast<std::ptrdiff_t>((index + 1) * n_features));
    }
    return rows;
}

struct Measurement {
    std::string library;
    std::string algorithm;
    std::string stage;
    std::string dataset;
    std::size_t n       = 0;
    std::size_t leaf    = 0;
    std::size_t threads = 1;
    std::size_t tries   = tries_from_environment();
    double      mean    = 0.0;
    double      median  = 0.0;
    // Anything the reader needs to judge comparability: metric, parameters, notes.
    std::string note;
};

// The measurement template of one dataset of one cell. The stage is the algorithm's own stage name,
// which is what the table scripts group on.
inline auto measurement_for(const Cell& cell, const Dataset& dataset, std::string stage, std::string note)
    -> Measurement {
    auto measurement      = Measurement{};
    measurement.library   = cell.library;
    measurement.algorithm = cell.algorithm;
    measurement.stage     = std::move(stage);
    measurement.dataset   = dataset.name;
    measurement.n         = dataset.n_samples;
    measurement.leaf      = cell.leaf;
    measurement.threads   = cell.threads;
    measurement.note      = std::move(note);
    return measurement;
}

// Runs `workload` kTries times and returns the mean and the median wall-clock duration in seconds.
inline auto time_workload(const std::function<void()>& workload, std::size_t tries = kTries)
    -> std::pair<double, double> {
    auto samples = std::vector<double>{};
    samples.reserve(tries);

    for (std::size_t try_index = 0; try_index < tries; ++try_index) {
        const auto start = std::chrono::steady_clock::now();
        workload();
        const auto stop = std::chrono::steady_clock::now();

        samples.emplace_back(std::chrono::duration<double>(stop - start).count());
    }
    std::sort(samples.begin(), samples.end());

    const auto mean   = std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(samples.size());
    const auto median = samples.size() % 2 == 1 ? samples[samples.size() / 2]
                                                : 0.5 * (samples[samples.size() / 2 - 1] + samples[samples.size() / 2]);

    return {mean, median};
}

inline auto json_escape(const std::string& value) -> std::string {
    auto escaped = std::string{};
    for (const auto character : value) {
        switch (character) {
        case '"':
            escaped += "\\\"";
            break;
        case '\\':
            escaped += "\\\\";
            break;
        default:
            escaped += character;
        }
    }
    return escaped;
}

inline void emit_json_line(std::ostream& stream, const Measurement& measurement) {
    stream << std::fixed << std::setprecision(6) << "{\"library\": \"" << json_escape(measurement.library)
           << "\", \"algorithm\": \"" << json_escape(measurement.algorithm) << "\", \"stage\": \""
           << json_escape(measurement.stage) << "\", \"dataset\": \"" << json_escape(measurement.dataset)
           << "\", \"n\": " << measurement.n << ", \"leaf\": " << measurement.leaf
           << ", \"threads\": " << measurement.threads << ", \"tries\": " << measurement.tries
           << ", \"mean\": " << measurement.mean << ", \"median\": " << measurement.median << ", \"note\": \""
           << json_escape(measurement.note) << "\"}\n";
}

// Times `workload` and writes the resulting measurement to `stream`.
inline void measure_and_emit(std::ostream&                stream,
                             const Measurement&           template_measurement,
                             const std::function<void()>& workload) {
    auto measurement = template_measurement;

    const auto [mean, median] = time_workload(workload, measurement.tries);

    measurement.mean   = mean;
    measurement.median = median;

    emit_json_line(stream, measurement);
}

}  // namespace ffcl::benchmark
