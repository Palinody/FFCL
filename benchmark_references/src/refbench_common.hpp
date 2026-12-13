// Shared harness for the reference-library benchmarks: dataset loading, the timing policy, the cell
// key and the JSON emission. Each library gets its own executable: pdbscan and wangyiqiu hdbscan vendor
// different copies of the parlay scheduler (linking both segfaults), and linking mlpack/armadillo
// next to nanoflann measurably slows the nanoflann hot loop.
//
// Two ways to run an adapter:
//
//   refbench_<lib> --cell <library>__<algorithm>__k<k>__d<dim>__n<n>__t<threads>__leaf<leaf>
//   refbench_<lib> --datasets DIR --library LIB --workload W [--threads N] [--k N]
//
// The first computes exactly one cell and writes benchmark_references/bin/results/cells/<key>.json,
// overwriting only that file. The second prints the same JSON lines to stdout, for ad-hoc runs.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace refbench {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kTries          = 3;
constexpr std::size_t kNQueries       = 1000;
constexpr std::size_t kKnn            = 2;  // kNN rows always use k = 2
constexpr std::size_t kK              = 2;  // default mutual-reachability k of the MST/HDBSCAN rows
constexpr double      kRadius         = 0.5;
constexpr std::size_t kMinSamples     = 5;
constexpr std::size_t kMinClusterSize = 20;
constexpr std::size_t kLeaf           = 40;

struct Dataset {
    std::string         name;
    std::size_t         n_features = 0;
    std::size_t         n_samples  = 0;
    std::vector<double> data;  // row major
};

inline auto load_dataset(const std::string& dir, const std::string& name) -> Dataset {
    auto dataset = Dataset{};
    dataset.name = name;

    auto stream = std::ifstream(dir + "/" + name + ".txt");
    if (!stream.is_open()) {
        throw std::runtime_error("cannot open " + dir + "/" + name + ".txt");
    }
    auto line = std::string{};
    while (std::getline(stream, line)) {
        if (line.empty())
            continue;
        auto values = std::vector<double>{};
        auto item   = std::stringstream{line};
        auto value  = 0.0;
        while (item >> value)
            values.push_back(value);
        if (values.empty())
            continue;
        dataset.n_features = values.size();
        dataset.data.insert(dataset.data.end(), values.begin(), values.end());
    }
    dataset.n_samples = dataset.data.size() / dataset.n_features;
    return dataset;
}

inline auto all_dataset_names() -> const std::vector<std::string>& {
    static const auto names = std::vector<std::string>{"noisy_circles",
                                                       "noisy_moons",
                                                       "varied",
                                                       "aniso",
                                                       "blobs",
                                                       "no_structure",
                                                       "unbalanced_blobs"};
    return names;
}

// The stream every measurement goes to: stdout normally, the cell file in cell mode.
inline FILE*& output_stream() {
    static auto stream = stdout;
    return stream;
}

inline void emit(const char*        library,
                 const char*        algorithm,
                 const char*        stage,
                 const std::string& dataset,
                 std::size_t        n,
                 std::size_t        leaf,
                 std::size_t        threads,
                 std::size_t        tries,
                 double             mean,
                 double             median,
                 const std::string& note) {
    std::fprintf(
        output_stream(),
        "{\"library\": \"%s\", \"algorithm\": \"%s\", \"stage\": \"%s\", \"dataset\": \"%s\", \"n\": %zu, "
        "\"leaf\": %zu, \"threads\": %zu, \"tries\": %zu, \"mean\": %.9f, \"median\": %.9f, \"note\": \"%s\"}\n",
        library,
        algorithm,
        stage,
        dataset.c_str(),
        n,
        leaf,
        threads,
        tries,
        mean,
        median,
        note.c_str());
}

// Runs `workload` kTries times and emits mean and median, like the project's own harness.
inline void measure(const char*                  library,
                    const char*                  algorithm,
                    const char*                  stage,
                    const Dataset&               dataset,
                    std::size_t                  leaf,
                    std::size_t                  threads,
                    const std::function<void()>& workload,
                    const std::string&           note = {}) {
    auto times = std::vector<double>{};
    for (std::size_t try_index = 0; try_index < kTries; ++try_index) {
        const auto start = Clock::now();
        workload();
        times.push_back(std::chrono::duration<double>(Clock::now() - start).count());
    }
    std::sort(times.begin(), times.end());
    const auto mean = std::accumulate(times.begin(), times.end(), 0.0) / static_cast<double>(times.size());
    emit(library,
         algorithm,
         stage,
         dataset.name,
         dataset.n_samples,
         leaf,
         threads,
         kTries,
         mean,
         times[times.size() / 2],
         note);
}

struct Options {
    std::string datasets_dir;
    std::string library;
    std::string workload;
    std::size_t threads = 1;
    std::size_t leaf    = kLeaf;
    // Mutual-reachability k of the MST and HDBSCAN rows (FFCL's k_nearest_neighbors). The kNN rows
    // keep kKnn: the scaling matrix varies k for the clustering workloads only.
    std::size_t k = kK;
    // Set by --cell: the full key and where its file goes.
    std::string cell_key;
    std::string cell_path;
};

inline auto parse_size_field(const std::string& field, const char* prefix) -> std::size_t {
    const auto prefix_length = std::strlen(prefix);
    if (field.size() <= prefix_length || field.compare(0, prefix_length, prefix) != 0) {
        throw std::runtime_error("cell key: field '" + field + "' must start with '" + prefix + "'");
    }
    return static_cast<std::size_t>(std::stoul(field.substr(prefix_length)));
}

// Parses a cell key into the options the adapters already use.
inline void apply_cell_key(Options& options, const std::string& key) {
    auto fields = std::vector<std::string>{};
    auto start  = std::size_t{0};
    while (true) {
        const auto end = key.find("__", start);
        fields.emplace_back(key.substr(start, end == std::string::npos ? std::string::npos : end - start));
        if (end == std::string::npos)
            break;
        start = end + 2;
    }
    if (fields.size() != 7) {
        throw std::runtime_error("cell key needs 7 fields: " + key);
    }
    options.cell_key = key;
    options.library  = fields[0];
    options.workload = fields[1];
    options.k        = parse_size_field(fields[2], "k");
    const auto dim   = parse_size_field(fields[3], "d");
    const auto n     = parse_size_field(fields[4], "n");
    options.threads  = parse_size_field(fields[5], "t");
    options.leaf     = parse_size_field(fields[6], "leaf");
    if (options.datasets_dir.empty()) {
        options.datasets_dir = "benchmark/bin/datasets_n" + std::to_string(n) + "_" + std::to_string(dim) + "d/inputs";
    }
    if (options.cell_path.empty()) {
        options.cell_path = "benchmark_references/bin/results/cells/" + key + ".json";
    }
}

inline auto parse_options(int argc, char** argv) -> Options {
    auto options = Options{};
    for (int index = 1; index < argc; ++index) {
        const auto argument = std::string{argv[index]};
        if (argument == "--datasets" && index + 1 < argc)
            options.datasets_dir = argv[++index];
        else if (argument == "--library" && index + 1 < argc)
            options.library = argv[++index];
        else if (argument == "--workload" && index + 1 < argc)
            options.workload = argv[++index];
        else if (argument == "--threads" && index + 1 < argc)
            options.threads = std::stoul(argv[++index]);
        else if (argument == "--k" && index + 1 < argc)
            options.k = std::stoul(argv[++index]);
        else if (argument == "--cell" && index + 1 < argc)
            apply_cell_key(options, argv[++index]);
        else if (argument == "--cells-dir" && index + 1 < argc) {
            const auto directory = std::string{argv[++index]};
            options.cell_path    = directory + "/" + options.cell_key + ".json";
        }
    }
    return options;
}

// Opens the cell file and points the measurement stream at it. Returns false when it cannot be
// written, which is a hard error for a runner.
inline auto open_cell_output(const Options& options) -> bool {
    if (options.cell_key.empty()) {
        return true;
    }
    auto path = options.cell_path;
    if (path.empty()) {
        path = "benchmark_references/bin/results/cells/" + options.cell_key + ".json";
    }
    const auto slash = path.find_last_of('/');
    if (slash != std::string::npos) {
        std::error_code error_code;
        std::filesystem::create_directories(path.substr(0, slash), error_code);
    }
    auto* file = std::fopen(path.c_str(), "w");
    if (file == nullptr) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        return false;
    }
    output_stream() = file;
    return true;
}

inline void close_cell_output(const Options& options) {
    if (!options.cell_key.empty() && output_stream() != stdout) {
        std::fclose(output_stream());
        output_stream() = stdout;
    }
}

// Runs `body` for every dataset in the fixed order and returns 0, or 1 when the library was not
// compiled in. `body` receives the loaded dataset.
template <class Body>
auto for_each_dataset(const Options& options, Body&& body) -> int {
    for (const auto& name : all_dataset_names()) {
        const auto dataset = load_dataset(options.datasets_dir, name);
        body(dataset);
    }
    return 0;
}

inline void announce(const Options& options) {
    if (!options.cell_key.empty()) {
        return;
    }
    std::printf("{\"info\": \"library=%s workload=%s threads=%zu k=%zu\"}\n",
                options.library.c_str(),
                options.workload.c_str(),
                options.threads,
                options.k);
}

}  // namespace refbench
