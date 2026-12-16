#include <gtest/gtest.h>

#include "ffcl/datastruct/grid/CellAdjacency.hpp"
#include "ffcl/datastruct/grid/CellStencil.hpp"
#include "ffcl/datastruct/grid/SparseGrid.hpp"

#include "base_fixtures/GridFixtures.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#include <omp.h>
#endif

namespace {

namespace Fixture = ffcl::fixtures::grid;

using GridType      = Fixture::GridType;
using StencilType   = Fixture::StencilType;
using AdjacencyType = Fixture::AdjacencyType;

auto make_stencil(const GridType& grid) -> StencilType {
    return StencilType(StencilType::Options()
                           .n_features(grid.n_features())
                           .reach(grid.reach())
                           .gap_limit(grid.gap_limit())
                           .stride(grid.strides())
                           .row_stride(grid.row_strides()));
}

// Every strategy has to reproduce the brute-force adjacency, in one, two and three dimensions.
TEST(CellAdjacencyTest, EveryStrategyMatchesTheBruteForceAdjacency) {
    for (const auto n_features : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
        auto       data      = Fixture::uniform_samples(/*n_samples=*/400, n_features, 0.0F, /*extent=*/20.0F);
        const auto n_samples = data.size() / n_features;

        auto grid = GridType{};
        ASSERT_TRUE(
            grid.build(ffcl::SamplesView<float>(data.data(), n_samples, n_features), GridType::Options().radius(0.8F)));

        const auto stencil  = make_stencil(grid);
        const auto expected = Fixture::brute_force_adjacency(grid);

        for (const auto strategy :
             {AdjacencyType::Strategy::table, AdjacencyType::Strategy::rows, AdjacencyType::Strategy::cursors}) {
            auto adjacency = AdjacencyType{};
            adjacency.build(grid, stencil, AdjacencyType::Options().strategy(strategy));

            ASSERT_EQ(adjacency.neighbour_start().size(), grid.size() + 1);
            for (std::size_t cell = 0; cell < grid.size(); ++cell) {
                const auto actual = Fixture::adjacency_with_gaps(grid, Fixture::neighbours_of(adjacency, cell), cell);

                auto expected_pairs = std::vector<std::pair<int, std::uint32_t>>{};
                for (const auto neighbour : expected[cell]) {
                    expected_pairs.emplace_back(Fixture::cell_gap(grid, cell, neighbour), neighbour);
                }
                std::sort(expected_pairs.begin(), expected_pairs.end());

                EXPECT_EQ(actual, expected_pairs)
                    << "n_features " << n_features << " strategy " << static_cast<int>(strategy) << " cell " << cell;
            }
        }
    }
}

// The automatic choice has to land on the strategy the grid size calls for.
TEST(CellAdjacencyTest, AutomaticChoiceFollowsTheGridSize) {
    // a small 2-D grid: the table over every cell
    auto small_data = Fixture::uniform_samples(/*n_samples=*/300, /*n_features=*/2, 0.0F, /*extent=*/20.0F);
    auto small_grid = GridType{};
    ASSERT_TRUE(
        small_grid.build(ffcl::SamplesView<float>(small_data.data(), 300, 2), GridType::Options().radius(0.8F)));
    ASSERT_LE(small_grid.table_cells(), AdjacencyType::kMaxTableCellCount);
    EXPECT_EQ(AdjacencyType::choose(small_grid), AdjacencyType::Strategy::table);

    auto small_adjacency = AdjacencyType{};
    small_adjacency.build(small_grid, make_stencil(small_grid));
    EXPECT_EQ(small_adjacency.strategy(), AdjacencyType::Strategy::table);

    // a large 3-D grid: too many cells for the table, few enough rows for the row table
    auto large_data = Fixture::uniform_samples(/*n_samples=*/2000, /*n_features=*/3, 0.0F, /*extent=*/60.0F);
    auto large_grid = GridType{};
    ASSERT_TRUE(
        large_grid.build(ffcl::SamplesView<float>(large_data.data(), 2000, 3), GridType::Options().radius(0.5F)));
    ASSERT_GT(large_grid.table_cells(), AdjacencyType::kMaxTableCellCount);
    ASSERT_LE(large_grid.n_rows(), AdjacencyType::kMaxTableRowCount);
    EXPECT_EQ(AdjacencyType::choose(large_grid), AdjacencyType::Strategy::rows);
}

// A cell at the end of a row must not list cells from a row that is out of reach on the last axis.
// The cursor walk used to add the row gap to the last-axis gap, so a far cell on a far row could come
// back to a gap of zero and be kept.
TEST(CellAdjacencyTest, CursorWalkStopsAtTheEndOfARow) {
    // Two clusters of cells far apart on the last axis but on neighbouring rows: with radius 0.5 the
    // reach is two cells, so a cell of the first cluster must never list a cell of the second.
    const auto n_features = std::size_t{3};
    auto       data       = std::vector<float>{};

    for (std::size_t i = 0; i < 40; ++i) {
        data.insert(data.end(), {0.0F, 0.0F, 0.0F});
    }
    for (std::size_t i = 0; i < 40; ++i) {
        data.insert(data.end(), {0.0F, 0.0F, 100.0F});
    }

    auto grid = GridType{};
    ASSERT_TRUE(grid.build(ffcl::SamplesView<float>(data.data(), 80, n_features), GridType::Options().radius(0.5F)));

    const auto stencil  = make_stencil(grid);
    const auto expected = Fixture::brute_force_adjacency(grid);

    auto adjacency = AdjacencyType{};
    adjacency.build(grid, stencil, AdjacencyType::Options().strategy(AdjacencyType::Strategy::cursors));

    for (std::size_t cell = 0; cell < grid.size(); ++cell) {
        EXPECT_EQ(Fixture::neighbours_of(adjacency, cell), expected[cell]) << "cell " << cell;
    }
}

// Long rows facing each other, with gaps: the cursor walk skips the cells of a target row that are behind the
// reach on the last axis and stops at the first one past it, so each row is swept once rather than once per cell
// of the row facing it. Its lists must still be exactly the brute-force ones, in two and three dimensions.
TEST(CellAdjacencyTest, CursorWalkOverLongRowsMatchesTheBruteForceAdjacency) {
    for (const auto n_features : {std::size_t{2}, std::size_t{3}}) {
        auto data = std::vector<float>{};
        // rows 0.35 apart on the first axis (and two layers on the second one in 3-D), each a run of cells along
        // the last axis with every seventh one missing
        for (const auto row_position : {0.0F, 0.35F, 0.7F, 1.4F}) {
            for (const auto layer_position : {0.0F, 0.6F}) {
                if (n_features == 2 && layer_position > 0.0F) {
                    continue;
                }
                for (std::size_t step = 0; step < 100; ++step) {
                    if (step % 7 == 3) {
                        continue;
                    }
                    data.push_back(row_position);
                    if (n_features == 3) {
                        data.push_back(layer_position);
                    }
                    data.push_back(0.25F * static_cast<float>(step));
                }
            }
        }
        auto grid = GridType{};
        ASSERT_TRUE(grid.build(ffcl::SamplesView<float>(data.data(), data.size() / n_features, n_features),
                               GridType::Options().radius(0.5F)));

        const auto expected = Fixture::brute_force_adjacency(grid);

        auto adjacency = AdjacencyType{};
        adjacency.build(grid, make_stencil(grid), AdjacencyType::Options().strategy(AdjacencyType::Strategy::cursors));

        for (std::size_t cell = 0; cell < grid.size(); ++cell) {
            auto expected_pairs = std::vector<std::pair<int, std::uint32_t>>{};
            for (const auto neighbour : expected[cell]) {
                expected_pairs.emplace_back(Fixture::cell_gap(grid, cell, neighbour), neighbour);
            }
            std::ranges::sort(expected_pairs);

            EXPECT_EQ(Fixture::adjacency_with_gaps(grid, Fixture::neighbours_of(adjacency, cell), cell), expected_pairs)
                << "n_features " << n_features << " cell " << cell;
        }
    }
}

// The parallel build in chunks must produce the same lists as the sequential one.
TEST(CellAdjacencyTest, ParallelBuildMatchesTheSequentialOne) {
    const auto n_features = std::size_t{3};
    auto       data       = Fixture::uniform_samples(/*n_samples=*/4000, n_features, 0.0F, /*extent=*/60.0F);
    const auto n_samples  = data.size() / n_features;

    auto grid = GridType{};
    ASSERT_TRUE(
        grid.build(ffcl::SamplesView<float>(data.data(), n_samples, n_features), GridType::Options().radius(1.0F)));

    const auto stencil  = make_stencil(grid);
    const auto expected = Fixture::brute_force_adjacency(grid);

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
    const auto previous_threads = omp_get_max_threads();
    omp_set_num_threads(1);
#endif
    auto sequential = AdjacencyType{};
    sequential.build(grid, stencil, AdjacencyType::Options().strategy(AdjacencyType::Strategy::rows));

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
    omp_set_num_threads(4);
#endif
    auto parallel = AdjacencyType{};
    parallel.build(grid, stencil, AdjacencyType::Options().strategy(AdjacencyType::Strategy::rows));
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
    omp_set_num_threads(previous_threads);
#endif

    ASSERT_EQ(sequential.neighbour_cells(), parallel.neighbour_cells());
    ASSERT_EQ(sequential.neighbour_start(), parallel.neighbour_start());

    for (std::size_t cell = 0; cell < grid.size(); ++cell) {
        auto expected_pairs = std::vector<std::pair<int, std::uint32_t>>{};
        for (const auto neighbour : expected[cell]) {
            expected_pairs.emplace_back(Fixture::cell_gap(grid, cell, neighbour), neighbour);
        }
        std::sort(expected_pairs.begin(), expected_pairs.end());

        EXPECT_EQ(Fixture::adjacency_with_gaps(grid, Fixture::neighbours_of(parallel, cell), cell), expected_pairs)
            << "cell " << cell;
    }
}

// The neighbour lists are symmetric: if `other` is a neighbour of `cell`, `cell` is a neighbour of
// `other`.
TEST(CellAdjacencyTest, NeighbourListsAreSymmetric) {
    auto       data      = Fixture::uniform_samples(/*n_samples=*/500, /*n_features=*/2, 0.0F, /*extent=*/20.0F);
    const auto n_samples = data.size() / 2;

    auto grid = GridType{};
    ASSERT_TRUE(grid.build(ffcl::SamplesView<float>(data.data(), n_samples, 2), GridType::Options().radius(0.8F)));

    auto adjacency = AdjacencyType{};
    adjacency.build(grid, make_stencil(grid));

    for (std::size_t cell = 0; cell < grid.size(); ++cell) {
        const auto neighbours = Fixture::neighbours_of(adjacency, cell);
        for (const auto neighbour : neighbours) {
            const auto reverse = Fixture::neighbours_of(adjacency, neighbour);
            EXPECT_NE(std::find(reverse.begin(), reverse.end(), static_cast<std::uint32_t>(cell)), reverse.end())
                << "cell " << cell << " lists " << neighbour << " but not the other way round";
        }
    }
}

}  // namespace
