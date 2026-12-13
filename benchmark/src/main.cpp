// FFCL benchmark entry point.
//
//   ffcl_benchmark cell <key>
//
// computes exactly one cell and writes benchmark/bin/results/cells/<key>.json, overwriting only that
// file. The key is
//
//   ffcl__<algorithm>__k<k>__d<dim>__n<samples>__t<threads>__leaf<leaf>
//
// for example `ffcl__hdbscan__k2__d2__n10000__t1__leaf33`. The table scripts read the cell files and
// render benchmark/README.md and, together with the reference cells, benchmark_references/README.md.
#include "ffcl/benchmark/Cell.hpp"
#include "ffcl/benchmark/Dataset.hpp"
#include "ffcl/benchmark/Harness.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#include <omp.h>
#endif

namespace ffcl::benchmark {

void run_build_cell(const Cell& cell, std::ostream& results);
void run_knn_cell(const Cell& cell, std::ostream& results);
void run_radius_cell(const Cell& cell, std::ostream& results);
void run_dbscan_cell(const Cell& cell, std::ostream& results);
void run_mst_cell(const Cell& cell, std::ostream& results);
void run_mst_single_cell(const Cell& cell, std::ostream& results);
void run_dendrogram_cell(const Cell& cell, std::ostream& results);
void run_condensed_cell(const Cell& cell, std::ostream& results);
void run_hdbscan_cell(const Cell& cell, std::ostream& results);
void run_kmeans_cell(const Cell& cell, std::ostream& results);
void run_kmedoids_cell(const Cell& cell, std::ostream& results);

void run_cell(const Cell& cell, std::ostream& results) {
    if (cell.algorithm == "build") {
        run_build_cell(cell, results);
    } else if (cell.algorithm == "knn") {
        run_knn_cell(cell, results);
    } else if (cell.algorithm == "radius") {
        run_radius_cell(cell, results);
    } else if (cell.algorithm == "dbscan") {
        run_dbscan_cell(cell, results);
    } else if (cell.algorithm == "mst") {
        run_mst_cell(cell, results);
    } else if (cell.algorithm == "mst_single") {
        run_mst_single_cell(cell, results);
    } else if (cell.algorithm == "dendrogram") {
        run_dendrogram_cell(cell, results);
    } else if (cell.algorithm == "condensed") {
        run_condensed_cell(cell, results);
    } else if (cell.algorithm == "hdbscan") {
        run_hdbscan_cell(cell, results);
    } else if (cell.algorithm == "kmeans") {
        run_kmeans_cell(cell, results);
    } else if (cell.algorithm == "kmedoids") {
        run_kmedoids_cell(cell, results);
    } else {
        throw std::runtime_error("unknown algorithm '" + cell.algorithm + "'");
    }
}

}  // namespace ffcl::benchmark

int main(int argument_count, char** argument_values) {
    ffcl::benchmark::set_repository_root_from_executable(argument_values[0]);

    if (argument_count != 3 || std::string{argument_values[1]} != "cell") {
        std::cerr << "usage: " << argument_values[0]
                  << " cell <library>__<algorithm>__k<k>__d<dim>__n<n>__t<threads>__leaf<leaf>\n"
                  << "  e.g. " << argument_values[0] << " cell ffcl__hdbscan__k2__d2__n10000__t1__leaf33\n";
        return 2;
    }

    try {
        const auto cell = ffcl::benchmark::parse_cell_key(argument_values[2]);

        if (cell.library != "ffcl") {
            throw std::runtime_error("this binary only computes ffcl cells, got library '" + cell.library + "'");
        }
        if (ffcl::benchmark::uses_tree(cell.algorithm) && cell.leaf == 0) {
            throw std::runtime_error("algorithm '" + cell.algorithm + "' needs a non-zero leaf size");
        }

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
        omp_set_num_threads(static_cast<int>(cell.threads));
#endif

        const auto path = ffcl::benchmark::cell_path(cell);

        std::error_code error_code;
        std::filesystem::create_directories(path.parent_path(), error_code);

        auto results = std::ofstream(path, std::ios::out | std::ios::trunc);
        if (!results.is_open()) {
            std::cerr << "cannot write " << path << "\n";
            return 1;
        }

        std::cout << cell.key() << "...\n" << std::flush;
        ffcl::benchmark::run_cell(cell, results);
        std::cout << "wrote " << path << "\n";
    } catch (const std::exception& exception) {
        std::cerr << "error: " << exception.what() << "\n";
        return 1;
    }

    return 0;
}
