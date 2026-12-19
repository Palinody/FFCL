// DBSCAN against an independent brute force, through both entry points and both paths.
//
// Up to three features `DBSCAN::predict(samples)` runs on the sparse grid; above three, or for a radius of zero,
// or for a grid whose keys do not fit 64 bits, it builds a KD-tree. `predict(indexer)` takes the same decision
// over the indexer's samples. With several threads the tree path runs three parallel phases instead of the
// sequential frontier (above `kMinParallelSamples`, 1024 samples). Every one of those must give exactly the
// labels of the definition: a sample is core when more than `min_samples` samples, itself included, are
// strictly within the radius; clusters are numbered by their smallest core sample; a border sample joins the
// cluster with the smallest label among its core neighbours; 0 is noise.
//
// The data are on a 1/64 lattice and the radii half-way between two lattice distances, so the comparison is
// exact (see Oracles.hpp). The expectations hold single- and multi-threaded.

#include <gtest/gtest.h>

#include "ffcl/common/Views.hpp"
#include "ffcl/datastruct/grid/SparseGrid.hpp"
#include "ffcl/datastruct/tree/kdtree/KDTree.hpp"
#include "ffcl/dbscan/DBSCAN.hpp"

#include "base_fixtures/Oracles.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

namespace oracles = ffcl::oracles;

template <typename Samples>
using TreeOf = ffcl::datastruct::KDTree<std::span<std::size_t>, Samples>;

template <typename Samples>
using GridOf = ffcl::datastruct::grid::SparseGrid<Samples>;

template <typename Samples>
using DBSCANOf = ffcl::DBSCAN<TreeOf<Samples>>;

template <typename Samples>
using GridDBSCANOf = ffcl::DBSCAN<GridOf<Samples>>;

auto label_of(double radius, std::size_t min_samples, std::size_t n_features) -> std::string {
    return std::to_string(n_features) + " features, radius " + std::to_string(radius) + ", min_samples " +
           std::to_string(min_samples);
}

// Every strategy and both entry points on one samples view, each compared with the oracle: the dispatcher,
// which picks the grid up to its feature limit and the tree above it, the tree strategy on its own, and the
// grid strategy on its own wherever a grid can be built.
template <typename Samples, typename T>
void expect_dbscan_matches(const std::vector<T>& data,
                           const Samples&        samples,
                           double                radius_value,
                           std::size_t           min_samples,
                           const std::string&    label) {
    const auto n_features = ffcl::n_features(samples);
    const auto radius     = static_cast<T>(radius_value);
    const auto expected   = oracles::dbscan(data, n_features, static_cast<double>(radius), min_samples);

    // the dispatcher
    const auto dispatcher =
        ffcl::DBSCAN<>(ffcl::DBSCAN<>::Options().radius(static_cast<double>(radius)).min_samples(min_samples));
    EXPECT_EQ(dispatcher.predict(samples), expected) << "DBSCAN<>, " << label;

    // the tree strategy, through both entry points
    using TreeOptions      = typename DBSCANOf<Samples>::Options;
    const auto tree_dbscan = DBSCANOf<Samples>(TreeOptions().radius(radius).min_samples(min_samples));

    EXPECT_EQ(tree_dbscan.predict(samples), expected) << "tree, predict(samples), " << label;
    EXPECT_EQ(tree_dbscan.predict(samples, typename TreeOf<Samples>::Options().bucket_size(1)), expected)
        << "tree, predict(samples, bucket 1), " << label;

    auto indices = std::vector<std::size_t>(ffcl::n_samples(samples));
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    auto tree =
        TreeOf<Samples>(std::span<std::size_t>(indices), samples, typename TreeOf<Samples>::Options().bucket_size(5));
    EXPECT_EQ(tree_dbscan.predict(std::move(tree)), expected) << "tree, predict(indexer), " << label;

    // the grid strategy, wherever the grid applies
    if constexpr (ffcl::static_n_features_v<Samples> == ffcl::dynamic_extent ||
                  ffcl::static_n_features_v<Samples> <= ffcl::datastruct::grid::kMaxGridFeatures) {
        using Grid        = GridOf<Samples>;
        using GridOptions = typename Grid::Options;

        auto grid = Grid();
        if (grid.build(samples, GridOptions().radius(radius))) {
            const auto grid_dbscan =
                GridDBSCANOf<Samples>(typename GridDBSCANOf<Samples>::Options().min_samples(min_samples));

            EXPECT_EQ(grid_dbscan.predict(samples, GridOptions().radius(radius)), expected)
                << "grid, predict(samples), " << label;
            EXPECT_EQ(grid_dbscan.predict(std::move(grid)), expected) << "grid, predict(indexer), " << label;
        }
    }
}

template <typename T>
void expect_matches_for_every_option(std::size_t n_features, std::uint64_t seed) {
    constexpr std::size_t kSamples = 260;

    // fewer levels in fewer dimensions, so that the density (and so the clusters) is comparable
    const std::uint64_t levels = n_features == 1 ? 512 : n_features == 2 ? 96 : 24;

    const auto data    = oracles::lattice_samples<T>(kSamples, n_features, seed, levels);
    const auto samples = ffcl::make_samples_view(data, n_features);

    for (const std::size_t m : {std::size_t{1}, std::size_t{20}, std::size_t{90}, std::size_t{400}}) {
        for (const std::size_t min_samples : {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{8}}) {
            const auto radius = oracles::off_lattice_radius(m * n_features);
            expect_dbscan_matches(data, samples, radius, min_samples, label_of(radius, min_samples, n_features));
        }
    }
}

// 1 to 3 features: the grid. 4 and more: the tree. 17: past the unrolled kernels.
TEST(GridDBSCANTest, FloatMatchesTheBruteForceOnEveryPath) {
    for (const std::size_t n_features : {1, 2, 3, 4, 5, 7, 17}) {
        expect_matches_for_every_option<float>(n_features, 10 + n_features);
    }
}

TEST(GridDBSCANTest, DoubleMatchesTheBruteForceOnEveryPath) {
    for (const std::size_t n_features : {1, 2, 3, 4, 5, 7, 17}) {
        expect_matches_for_every_option<double>(n_features, 20 + n_features);
    }
}

// A compile-time feature count: up to three it is the grid kernel of that count, above three the grid is not
// even instantiated. A compile-time sample count on top of it changes nothing either.
template <typename T, std::size_t NFeatures>
void expect_static_extents_match() {
    constexpr std::size_t kSamples = 200;

    const auto data = oracles::lattice_samples<T>(kSamples, NFeatures, 30 + NFeatures, NFeatures <= 2 ? 64 : 20);

    const auto static_features = ffcl::make_samples_view<NFeatures>(data);
    const auto fully_static    = ffcl::make_samples_view<kSamples, NFeatures>(data);

    for (const std::size_t m : {std::size_t{4}, std::size_t{60}}) {
        for (const std::size_t min_samples : {std::size_t{0}, std::size_t{2}, std::size_t{5}}) {
            const auto radius = oracles::off_lattice_radius(m * NFeatures);
            const auto label  = label_of(radius, min_samples, NFeatures);
            expect_dbscan_matches(data, static_features, radius, min_samples, "static features, " + label);
            expect_dbscan_matches(data, fully_static, radius, min_samples, "fully static, " + label);
        }
    }
}

TEST(GridDBSCANTest, StaticExtentsMatchTheBruteForce) {
    expect_static_extents_match<float, 1>();
    expect_static_extents_match<float, 2>();
    expect_static_extents_match<float, 3>();
    expect_static_extents_match<float, 4>();
    expect_static_extents_match<float, 6>();
    expect_static_extents_match<double, 2>();
    expect_static_extents_match<double, 5>();
}

// Above 1024 samples the multi-threaded build splits the tree path into parallel phases and the grid path into
// parallel passes. The labels must be the definition's whatever the thread count.
TEST(GridDBSCANTest, LargeInputsMatchTheBruteForceOnEveryPath) {
    constexpr std::size_t kSamples = 1500;

    for (const std::size_t n_features : {2, 3, 5}) {
        const auto data =
            oracles::lattice_samples<float>(kSamples, n_features, 40 + n_features, n_features == 2 ? 128 : 24);
        const auto samples = ffcl::make_samples_view(data, n_features);

        for (const std::size_t min_samples : {std::size_t{2}, std::size_t{6}}) {
            const auto radius = oracles::off_lattice_radius(n_features == 2 ? 8 : 12 * n_features);
            expect_dbscan_matches(data, samples, radius, min_samples, label_of(radius, min_samples, n_features));
        }
    }
}

// A radius of zero: no sample is strictly within zero of anything, itself included, so everything is noise,
// even with min_samples 0. (The grid cannot be built for it: the samples-first path falls back to the tree.)
TEST(GridDBSCANTest, ZeroRadiusLabelsEverythingAsNoise) {
    for (const std::size_t n_features : {2, 5}) {
        const auto data    = oracles::lattice_samples<float>(50, n_features, 7, 4);
        const auto samples = ffcl::make_samples_view(data, n_features);

        expect_dbscan_matches(data, samples, 0.0, 0, label_of(0.0, 0, n_features));

        const auto dbscan = ffcl::DBSCAN<>(ffcl::DBSCAN<>::Options().radius(0.0).min_samples(0));
        const auto labels = dbscan.predict(samples);
        EXPECT_EQ(std::ranges::count(labels, std::size_t{0}), 50);
    }
}

// min_samples counts the other samples: with 0 every sample is core, so the clusters are exactly the connected
// components of the "closer than the radius" graph, and an isolated sample is a cluster of its own.
TEST(GridDBSCANTest, MinSamplesZeroMakesEverySampleACluster) {
    auto data = std::vector<float>{0.0f, 0.0f, 0.5f, 0.0f, 5.0f, 5.0f, 20.0f, 20.0f};

    const auto samples = ffcl::make_samples_view(data, 2);

    const auto dbscan = ffcl::DBSCAN<>(ffcl::DBSCAN<>::Options().radius(1.0).min_samples(0));

    EXPECT_EQ(dbscan.predict(samples), (std::vector<std::size_t>{1, 1, 2, 3}));
}

// The two options really are what decides the result, and through both ways of setting them.
TEST(GridDBSCANTest, RadiusAndMinSamplesChangeTheResult) {
    // a line of 6 samples 1 apart, and a pair 1 apart, 10 further
    auto data = std::vector<float>{0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 15, 0, 16, 0};

    const auto samples = ffcl::make_samples_view(data, 2);
    using Options      = typename ffcl::DBSCAN<>::Options;

    const auto predict_with = [&](float radius, std::size_t min_samples) {
        auto dbscan = ffcl::DBSCAN<>();
        dbscan.set_options(Options().radius(static_cast<double>(radius)).min_samples(min_samples));
        return dbscan.predict(samples);
    };
    // radius 1.5: every sample has its 1-neighbours (2 inside the line, 1 at its ends and in the pair)
    EXPECT_EQ(predict_with(1.5f, 1), (std::vector<std::size_t>{1, 1, 1, 1, 1, 1, 2, 2}));
    // min_samples 2: the ends of the line and the pair are no longer core; the ends stay border samples
    EXPECT_EQ(predict_with(1.5f, 2), (std::vector<std::size_t>{1, 1, 1, 1, 1, 1, 0, 0}));
    // radius 1 (strict): nothing is within reach of anything but itself
    EXPECT_EQ(predict_with(1.0f, 1), (std::vector<std::size_t>(8, 0)));
    // radius 11: the line and the pair merge
    EXPECT_EQ(predict_with(11.0f, 1), (std::vector<std::size_t>(8, 1)));

    // the constructor and set_options take the same options
    const auto options = Options().radius(1.5f).min_samples(2);
    auto       copy    = Options();
    copy               = options;
    EXPECT_EQ(ffcl::DBSCAN<>(copy).predict(samples), predict_with(1.5f, 2));

    // the default options are radius 0.1, min_samples 5
    EXPECT_EQ(ffcl::DBSCAN<>().predict(samples), (std::vector<std::size_t>(8, 0)));
}

// The grid refuses a grid whose cell keys would not fit 64 bits (a tiny radius over a huge extent) and the
// samples-first path then falls back to the tree. The labels must not change.
TEST(GridDBSCANTest, AGridTooLargeForItsKeysFallsBackToTheTree) {
    auto generator = oracles::SplitMix64(5);
    auto data      = std::vector<double>{};
    for (std::size_t cluster = 0; cluster < 6; ++cluster) {
        const auto centre = static_cast<double>(generator.below(1u << 20)) * 1024.0;
        for (std::size_t sample = 0; sample < 8; ++sample) {
            for (std::size_t feature = 0; feature < 3; ++feature) {
                data.push_back(centre + static_cast<double>(generator.below(8)) * 0.0625);
            }
        }
    }
    const auto samples = ffcl::make_samples_view(data, 3);

    for (const std::size_t min_samples : {std::size_t{0}, std::size_t{2}}) {
        expect_dbscan_matches(data, samples, 0.1, min_samples, label_of(0.1, min_samples, 3));
    }
}

// A cell's coordinate on the last axis is stored in 32 bits. A chain of samples half a radius apart that crosses
// the 2^32-th cell of that axis used to be split there: the coordinates wrapped, the row sweep of the adjacency
// found the two cells on either side 2^32 apart, and the chain became two clusters (or noise). Such a grid is now
// refused and the dispatcher takes the tree.
TEST(GridDBSCANTest, ALastAxisOfMoreThanTwoToThe32CellsFallsBackToTheTree) {
    for (const std::size_t n_features : {1, 2}) {
        // At radius 1 the cell side is 0.9 / sqrt(n_features) and the grid is padded with 2 cells, so the chain,
        // 4.4 cells long, starts 2.5 cells before the padded cell 2^32 of the last axis.
        const auto cell_width = 0.9 / std::sqrt(static_cast<double>(n_features));
        const auto start      = (4294967296.0 - 4.5) * cell_width;

        auto data = std::vector<double>(n_features, 0.0);
        for (std::size_t sample = 0; sample < 8; ++sample) {
            data.insert(data.end(), n_features - 1, 0.0);
            data.push_back(start + 0.5 * static_cast<double>(sample));
        }
        const auto samples = ffcl::make_samples_view(data, n_features);

        using Grid = GridOf<std::remove_cvref_t<decltype(samples)>>;
        auto grid  = Grid();
        EXPECT_FALSE(grid.build(samples, typename Grid::Options().radius(1.0))) << n_features << " features";

        const auto expected = oracles::dbscan(data, n_features, 1.0, 1);
        EXPECT_EQ(expected, (std::vector<std::size_t>{0, 1, 1, 1, 1, 1, 1, 1, 1}));

        expect_dbscan_matches(data, samples, 1.0, 1, label_of(1.0, 1, n_features));
    }
}

// All-duplicate samples: every sample is within any positive radius of every other.
TEST(GridDBSCANTest, AllDuplicateSamplesAreOneClusterOrNoise) {
    for (const std::size_t n_features : {1, 3, 6}) {
        const auto data    = std::vector<double>(12 * n_features, 0.25);
        const auto samples = ffcl::make_samples_view(data, n_features);

        expect_dbscan_matches(data, samples, 0.5, 11, label_of(0.5, 11, n_features));
        expect_dbscan_matches(data, samples, 0.5, 12, label_of(0.5, 12, n_features));
    }
}

// One sample: core only with min_samples 0.
TEST(GridDBSCANTest, OneSampleIsAClusterOnlyWithMinSamplesZero) {
    for (const std::size_t n_features : {2, 4}) {
        const auto data    = std::vector<float>(n_features, 1.0f);
        const auto samples = ffcl::make_samples_view(data, n_features);

        expect_dbscan_matches(data, samples, 0.5, 0, label_of(0.5, 0, n_features));
        expect_dbscan_matches(data, samples, 0.5, 1, label_of(0.5, 1, n_features));
    }
}

// Two samples exactly `radius` apart (the second at (radius, 0, ...)): the grid path (2-D) and the tree path (4-D,
// the same geometry padded with zeros) must agree, for radii whose float square rounds down as well as up. Both
// compare the float squared distance, widened to double, strictly against the radius squared in double: the pair
// is within the radius exactly when the float square of the radius rounds down, and is then one cluster.
template <std::size_t NFeatures>
auto labels_of_a_pair_radius_apart(float radius) -> std::vector<std::size_t> {
    auto data       = std::vector<float>(2 * NFeatures, 0.0f);
    data[NFeatures] = radius;

    const auto samples = ffcl::make_samples_view<NFeatures>(data);

    const auto dbscan = ffcl::DBSCAN<>(ffcl::DBSCAN<>::Options().radius(static_cast<double>(radius)).min_samples(1));
    return dbscan.predict(samples);
}

TEST(GridDBSCANTest, GridAndTreeAgreeOnASampleExactlyOneRadiusAway) {
    for (const float radius : {0.1f, 0.3f, 0.7f, 1.1f, 1.3f, 2.2f, 3.3f, 1e-3f, 1e3f}) {
        const auto grid = labels_of_a_pair_radius_apart<2>(radius);
        const auto tree = labels_of_a_pair_radius_apart<4>(radius);
        EXPECT_EQ(grid, tree) << "radius " << radius;

        const auto float_square = radius * radius;
        const bool within =
            static_cast<double>(float_square) < static_cast<double>(radius) * static_cast<double>(radius);
        const auto expected = within ? std::vector<std::size_t>{1, 1} : std::vector<std::size_t>{0, 0};
        EXPECT_EQ(grid, expected) << "radius " << radius;
    }
}

// A negative, NaN or infinite radius has no meaning: both entry points refuse it.
TEST(GridDBSCANTest, ANonFiniteOrNegativeRadiusIsRejected) {
    auto       data    = std::vector<float>{0.0f, 0.0f, 1.0f, 0.0f};
    const auto samples = ffcl::make_samples_view<2>(data);
    using Samples      = std::remove_cvref_t<decltype(samples)>;

    for (const float radius :
         {-1.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        const auto dbscan = DBSCANOf<Samples>(typename DBSCANOf<Samples>::Options().radius(radius).min_samples(1));
        EXPECT_THROW(dbscan.predict(samples), std::invalid_argument) << "radius " << radius;

        auto indices = std::vector<std::size_t>{0, 1};
        EXPECT_THROW(dbscan.predict(TreeOf<Samples>(std::span<std::size_t>(indices), samples)), std::invalid_argument)
            << "radius " << radius;
    }
}

// The specialised classes stay usable on their own: a caller that already holds a grid or a tree constructs
// `GridDBSCAN` or `TreeDBSCAN` and calls it, without going through the dispatcher.
TEST(GridDBSCANTest, SpecialisedClassesAreUsableDirectly) {
    constexpr std::size_t kSamples = 300;

    for (const std::size_t n_features : {2, 4}) {
        const auto data    = oracles::lattice_samples<float>(kSamples, n_features, 70 + n_features, 32);
        const auto samples = ffcl::make_samples_view(data, n_features);
        const auto radius  = oracles::off_lattice_radius(6 * n_features);

        const auto expected = oracles::dbscan(data, n_features, static_cast<double>(radius), 3);

        auto indices = std::vector<std::size_t>(kSamples);
        std::iota(indices.begin(), indices.end(), std::size_t{0});

        const auto tree = TreeOf<std::remove_cvref_t<decltype(samples)>>(std::span<std::size_t>(indices), samples);
        const auto tree_dbscan = ffcl::dbscan::TreeDBSCAN<TreeOf<std::remove_cvref_t<decltype(samples)>>>(
            ffcl::dbscan::TreeOptions<float>().radius(static_cast<float>(radius)).min_samples(3));

        EXPECT_EQ(tree_dbscan.predict(tree), expected) << "TreeDBSCAN, " << n_features << " features";

        if (n_features <= ffcl::datastruct::grid::kMaxGridFeatures) {
            using Grid = GridOf<std::remove_cvref_t<decltype(samples)>>;

            auto grid = Grid();
            ASSERT_TRUE(grid.build(samples, typename Grid::Options().radius(static_cast<float>(radius))));

            const auto grid_dbscan = ffcl::dbscan::GridDBSCAN<Grid>(ffcl::dbscan::GridOptions().min_samples(3));

            EXPECT_EQ(grid_dbscan.predict(grid), expected) << "GridDBSCAN, " << n_features << " features";
        }
    }
}

// `max_features` lets a caller send more than three features to the grid. The grid then holds four to eight
// features, and the grid phases used to measure every distance on the first feature only (a four-feature grid took
// the one-feature kernel), so samples far apart on the other features were neighbours. Up to seven features the
// grid is built and must give the definition's labels; at eight its cell neighbourhood is too large, `build`
// refuses it and the dispatcher takes the tree.
TEST(GridDBSCANTest, AMaxFeaturesAboveThreeStillMeasuresEveryFeature) {
    constexpr std::size_t kSamples = 300;

    for (const std::size_t n_features : {4, 5, 7, 8}) {
        const auto data    = oracles::lattice_samples<double>(kSamples, n_features, 90 + n_features);
        const auto samples = ffcl::make_samples_view(data, n_features);

        for (const std::size_t min_samples : {std::size_t{0}, std::size_t{2}}) {
            const auto radius   = oracles::off_lattice_radius(12 * n_features * n_features);
            const auto expected = oracles::dbscan(data, n_features, radius, min_samples);
            const auto label    = label_of(radius, min_samples, n_features);

            // several clusters, so that a distance measured on one feature only cannot give the same labels
            ASSERT_GT(std::ranges::max(expected), 2u) << label;

            const auto dispatcher = ffcl::DBSCAN<>(
                ffcl::DBSCAN<>::Options().radius(radius).min_samples(min_samples).max_features(n_features));
            EXPECT_EQ(dispatcher.predict(samples), expected) << "DBSCAN<>, " << label;

            using Grid        = GridOf<std::remove_cvref_t<decltype(samples)>>;
            using GridOptions = typename Grid::Options;

            const auto grid_options = GridOptions().radius(radius).max_features(n_features);
            auto       grid         = Grid();
            const bool built        = grid.build(samples, grid_options);

            EXPECT_EQ(built, n_features <= 7) << label;
            if (built) {
                const auto grid_dbscan = GridDBSCANOf<std::remove_cvref_t<decltype(samples)>>(
                    ffcl::dbscan::GridOptions().min_samples(min_samples));
                EXPECT_EQ(grid_dbscan.predict(samples, grid_options), expected) << "grid, " << label;
            }
        }
    }
}

}  // namespace
