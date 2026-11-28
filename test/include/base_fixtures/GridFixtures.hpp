#pragma once

// Shared helpers for the sparse grid tests: a deterministic sample generator, the integer coordinates
// of an occupied cell, and the brute-force adjacency every neighbour strategy has to reproduce.

#include "ffcl/datastruct/grid/CellAdjacency.hpp"
#include "ffcl/datastruct/grid/CellStencil.hpp"
#include "ffcl/datastruct/grid/SparseGrid.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>

namespace ffcl::fixtures::grid {

using GridType    = datastruct::grid::SparseGrid<std::vector<float>::iterator, float>;
using StencilType = datastruct::grid::CellStencil;
using AdjacencyType = datastruct::grid::CellAdjacency<GridType>;

// Uniform random samples in a box of `extent` per axis. The engine, seed and range are fixed, so the
// same call always produces the same data.
inline auto uniform_samples(std::size_t n_samples, std::size_t n_features, float extent) -> std::vector<float> {
    auto        data  = std::vector<float>(n_samples * n_features);
    std::size_t state = 987654321;

    auto next_random = [&state]() {
        state = state * 1103515245 + 12345;
        return static_cast<float>((state / 65536) % 1000) / 1000.0F;
    };

    for (auto& value : data) {
        value = extent * next_random();
    }
    return data;
}

// The integer coordinate of an occupied cell on every axis, in the padded grid, i.e. in
// [0, cells(axis) + 2 * reach).
inline auto cell_coordinates(const GridType& grid, std::size_t cell) -> std::vector<std::ptrdiff_t> {
    const auto key = grid.cell_key()[cell];

    auto coordinates = std::vector<std::ptrdiff_t>(grid.dim());
    for (std::size_t axis = 0; axis < grid.dim(); ++axis) {
        const auto axis_cells = grid.cells(axis) + 2 * grid.reach();
        coordinates[axis]     = static_cast<std::ptrdiff_t>((key / grid.stride(axis)) % axis_cells);
    }
    return coordinates;
}

// Squared gap between two cells in units of squared cell widths, counted only over the cells strictly
// between them on every axis.
inline auto cell_gap(const GridType& grid, std::size_t left, std::size_t right) -> int {
    const auto left_coordinates  = cell_coordinates(grid, left);
    const auto right_coordinates = cell_coordinates(grid, right);

    int gap = 0;
    for (std::size_t axis = 0; axis < grid.dim(); ++axis) {
        const auto difference = left_coordinates[axis] - right_coordinates[axis];
        const auto distance   = difference < 0 ? -difference : difference;
        const auto outside    = distance > 1 ? distance - 1 : 0;
        gap += static_cast<int>(outside * outside);
    }
    return gap;
}

// The neighbours of every occupied cell by the definition the stencil encodes: every other occupied
// cell whose gap is below the limit, closest first, ties by cell index.
inline auto brute_force_adjacency(const GridType& grid) -> std::vector<std::vector<std::uint32_t>> {
    const auto n_cells = grid.size();

    auto adjacency = std::vector<std::vector<std::uint32_t>>(n_cells);

    for (std::size_t cell = 0; cell < n_cells; ++cell) {
        auto neighbours = std::vector<std::pair<int, std::uint32_t>>{};
        for (std::size_t other = 0; other < n_cells; ++other) {
            if (other == cell) {
                continue;
            }
            const auto gap = cell_gap(grid, cell, other);
            if (static_cast<double>(gap) < grid.gap_limit()) {
                neighbours.emplace_back(gap, static_cast<std::uint32_t>(other));
            }
        }
        std::sort(neighbours.begin(), neighbours.end());
        for (const auto& neighbour : neighbours) {
            adjacency[cell].push_back(neighbour.second);
        }
    }
    return adjacency;
}

// The neighbour list of one cell, as (gap, neighbour) pairs, so two lists can be compared without
// depending on the order ties are stored in.
inline auto adjacency_with_gaps(const GridType& grid, const std::vector<std::uint32_t>& cells, std::size_t cell)
    -> std::vector<std::pair<int, std::uint32_t>> {
    auto pairs = std::vector<std::pair<int, std::uint32_t>>{};
    pairs.reserve(cells.size());
    for (const auto neighbour : cells) {
        pairs.emplace_back(cell_gap(grid, cell, neighbour), neighbour);
    }
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

inline auto neighbours_of(const AdjacencyType& adjacency, std::size_t cell) -> std::vector<std::uint32_t> {
    return std::vector<std::uint32_t>(adjacency.neighbour_cells().begin() + adjacency.neighbour_start()[cell],
                                      adjacency.neighbour_cells().begin() + adjacency.neighbour_start()[cell + 1]);
}

}  // namespace ffcl::fixtures::grid
