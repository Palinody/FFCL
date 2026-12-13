#pragma once

// One benchmark cell: a single (library, algorithm, k, dimension, sample count, threads, leaf) tuple.
//
// A cell is the unit the tables are built from and the unit the CLI computes. Its key is
//
//   <library>__<algorithm>__k<k>__d<dim>__n<samples>__t<threads>__leaf<leaf>
//
// for example `ffcl__hdbscan__k2__d2__n10000__t1__leaf33`. k is 0 for the rows that do not depend on
// the mutual-reachability k, and leaf is 0 for the algorithms that do not build a tree. The cell file
// holds one JSON measurement per dataset, so re-running a key overwrites exactly that file and the
// table scripts can rebuild any table from the cell files alone.

#include "ffcl/benchmark/Dataset.hpp"

#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ffcl::benchmark {

namespace fs = std::filesystem;

// The algorithms a cell can name. `mst` is the dual-tree Boruvka traversal, `mst_single` the
// single-tree one; both are cumulative (index build + core distances + Boruvka).
inline constexpr std::string_view kAlgorithms[] = {"build",
                                                   "knn",
                                                   "radius",
                                                   "dbscan",
                                                   "mst",
                                                   "mst_single",
                                                   "dendrogram",
                                                   "condensed",
                                                   "hdbscan",
                                                   "kmeans",
                                                   "kmedoids"};

// The algorithms whose cost depends on the mutual-reachability k.
inline auto is_k_dependent(std::string_view algorithm) -> bool {
    return algorithm == "mst" || algorithm == "mst_single" || algorithm == "dendrogram" || algorithm == "condensed" ||
           algorithm == "hdbscan";
}

// The algorithms that build and use a KD-tree, so that the leaf size belongs in the key.
inline auto uses_tree(std::string_view algorithm) -> bool {
    return algorithm != "kmeans" && algorithm != "kmedoids";
}

struct Cell {
    std::string library;
    std::string algorithm;
    std::size_t k       = 0;
    std::size_t dim     = 0;
    std::size_t n       = 0;
    std::size_t threads = 1;
    std::size_t leaf    = 0;

    auto key() const -> std::string {
        return library + "__" + algorithm + "__k" + std::to_string(k) + "__d" + std::to_string(dim) + "__n" +
               std::to_string(n) + "__t" + std::to_string(threads) + "__leaf" + std::to_string(leaf);
    }
};

inline auto parse_size_field(std::string_view field, std::string_view prefix) -> std::size_t {
    if (field.size() <= prefix.size() || field.substr(0, prefix.size()) != prefix) {
        throw std::runtime_error("cell key: field '" + std::string{field} + "' must start with '" +
                                 std::string{prefix} + "'");
    }
    return static_cast<std::size_t>(std::stoul(std::string{field.substr(prefix.size())}));
}

// Parses `library__algorithm__k<k>__d<dim>__n<n>__t<threads>__leaf<leaf>`.
inline auto parse_cell_key(std::string_view key) -> Cell {
    auto fields = std::vector<std::string>{};
    auto start  = std::size_t{0};
    while (start <= key.size()) {
        const auto end = key.find("__", start);
        fields.emplace_back(key.substr(start, end == std::string_view::npos ? std::string_view::npos : end - start));
        if (end == std::string_view::npos) {
            break;
        }
        start = end + 2;
    }
    if (fields.size() != 7) {
        throw std::runtime_error("cell key needs 7 fields, got " + std::to_string(fields.size()) + ": " +
                                 std::string{key});
    }
    auto cell      = Cell{};
    cell.library   = fields[0];
    cell.algorithm = fields[1];
    cell.k         = parse_size_field(fields[2], "k");
    cell.dim       = parse_size_field(fields[3], "d");
    cell.n         = parse_size_field(fields[4], "n");
    cell.threads   = parse_size_field(fields[5], "t");
    cell.leaf      = parse_size_field(fields[6], "leaf");
    return cell;
}

// The dataset directory of a cell: benchmark/bin/datasets_n<n>_<d>d/inputs, overridable with
// FFCL_DATASETS_DIR for a one-off run.
inline auto datasets_root_for(std::size_t n_samples, std::size_t n_features) -> fs::path {
    if (const auto* value = std::getenv("FFCL_DATASETS_DIR")) {
        return fs::path{value};
    }
    return repository_root() / "benchmark" / "bin" /
           ("datasets_n" + std::to_string(n_samples) + "_" + std::to_string(n_features) + "d") / "inputs";
}

// Where a cell file lives: benchmark/bin/results/cells/<key>.json.
inline auto cells_root() -> fs::path {
    return results_root() / "cells";
}

inline auto cell_path(const Cell& cell) -> fs::path {
    return cells_root() / (cell.key() + ".json");
}

// Calls `function(dataset)` for every dataset of the cell, in the order the tables use. The dataset
// must match the cell's shape; a mismatch is an error rather than a silently skipped row.
template <typename Function>
void for_each_cell_dataset(const Cell& cell, Function&& function) {
    const auto root = datasets_root_for(cell.n, cell.dim);
    for (const auto& name : all_dataset_names()) {
        const auto dataset = load_dataset_from(root, name);
        if (dataset.n_features != cell.dim || dataset.n_samples != cell.n) {
            throw std::runtime_error("dataset '" + name + "' is " + std::to_string(dataset.n_samples) + "x" +
                                     std::to_string(dataset.n_features) + ", the cell wants " + std::to_string(cell.n) +
                                     "x" + std::to_string(cell.dim));
        }
        function(dataset);
    }
}

}  // namespace ffcl::benchmark
