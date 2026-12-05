// Compiles every algorithm of the library once, so a library build is a real check of the headers.
//
// FFCL is header-only: a template is only compiled where it is used, and a header that merely parses says
// little about the algorithms inside it. The functions below use each algorithm the way the README does,
// with float and double features, dynamic and static feature counts (3 keeps DBSCAN's grid path, 4 the tree
// path), quantized range images and both sensor geometries. Nothing calls them and nothing links the object file; they only have to
// compile, with g++ and with clang++.

#include "ffcl.hpp"
#include "ffcl/common/math/heuristics/SilhouetteMethod.hpp"
#include "ffcl/range_image.hpp"
#include "ffcl/range_segmentation.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <numeric>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace ffcl::compile_check {

template <typename Samples>
auto make_indices(const Samples& samples) -> std::vector<std::size_t> {
    auto indices = std::vector<std::size_t>(ffcl::n_samples(samples));
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    return indices;
}

template <typename Samples>
void clustering(const Samples& samples) {
    using Value   = std::remove_cv_t<ffcl::feature_type_t<Samples>>;
    using Indexer = ffcl::datastruct::KDTree<std::span<std::size_t>, Samples>;

    auto kmeans = ffcl::KMeans<Value>(2);
    kmeans.template fit<ffcl::Lloyd>(samples);
    kmeans.template fit<ffcl::Hamerly>(samples);
    const auto kmeans_labels = kmeans.predict(samples);
    ffcl::common::math::heuristics::get_average_silhouette(
        ffcl::common::math::heuristics::silhouette(samples, kmeans_labels));

    auto kmedoids = ffcl::KMedoids<Value>(2);
    kmedoids.template fit<ffcl::FasterPAM>(samples);
    kmedoids.template fit<ffcl::FasterMSC>(samples);
    kmedoids.predict(samples);

    auto dbscan = ffcl::DBSCAN<Indexer>();
    dbscan.set_options(typename ffcl::DBSCAN<Indexer>::Options().radius(Value{1}).min_samples(2));
    dbscan.predict(samples);

    auto hdbscan_indices = make_indices(samples);
    auto hdbscan         = ffcl::HDBSCAN<Indexer>();
    hdbscan.set_options(typename ffcl::HDBSCAN<Indexer>::Options().min_cluster_size(4).k_nearest_neighbors(2));
    hdbscan.predict(Indexer(std::span{hdbscan_indices}, samples));

    auto single_indices = make_indices(samples);
    auto dual_indices   = make_indices(samples);
    auto boruvka        = ffcl::BoruvkasAlgorithm<Indexer>();
    boruvka.set_options(typename ffcl::BoruvkasAlgorithm<Indexer>::Options().k_nearest_neighbors(3));
    boruvka.make_tree(Indexer(std::span{single_indices}, samples));
    boruvka.make_tree_2(Indexer(std::span{dual_indices}, samples));

    auto search_indices = make_indices(samples);
    auto tree           = Indexer(std::span{search_indices}, samples);
    tree.serialize(std::filesystem::path("tree.json"));
    auto searcher = ffcl::search::Searcher<Indexer>(std::move(tree));
    searcher(ffcl::search::buffer::Unsorted(searcher.features(0), std::size_t{2}));
    searcher(ffcl::search::buffer::Unsorted(ffcl::datastruct::bounds::Ball(searcher.features(0), Value{1})));
}

// The dynamic view for both value types; the static feature counts, which are a separate set of
// instantiations each, for float only. That is enough to compile every branch of every algorithm: 3 features
// keeps DBSCAN on its grid path, 4 takes it to the tree path.
template <typename Value>
void clustering_of_every_extent(std::vector<Value>& data) {
    clustering(ffcl::make_samples_view(data, 3));
}

void clustering_of_every_static_extent(std::vector<float>& data) {
    clustering(ffcl::make_samples_view<3>(data));
    clustering(ffcl::make_samples_view<4>(data));
}

template <typename Value, typename Geometry, typename Label>
void range_segmentation(const Geometry& geometry, double scale) {
    const auto values = std::vector<Value>(geometry.n_pixels());
    const auto mask   = std::vector<std::uint8_t>(geometry.n_pixels());
    const auto image =
        ffcl::datastruct::RangeImageView<Value>(values.begin(), values.end(), geometry.n_columns(), scale);
    const auto classes = ffcl::datastruct::make_range_mask_view(mask.begin(), mask.end(), geometry.n_columns());

    using Segmentation = ffcl::RangeSegmentation<Value, std::size_t, Label, Geometry>;
    auto segmentation  = Segmentation(geometry);
    segmentation.set_options(
        typename Segmentation::Options().stencil(ffcl::datastruct::PixelStencil::eight_connected()));
    auto labels = segmentation.predict(image);
    segmentation.predict(image, classes);
    segmentation.predict(image, std::span<Label>(labels));
}

void range_segmentation_of_every_sensor() {
    const auto scanner = ffcl::datastruct::SensorGeometry::full_turn(0.5, 0.01);
    const auto camera  = ffcl::datastruct::PinholeGeometry({600.0, 600.0, 320.0, 240.0}, 480, 640);
    range_segmentation<float, ffcl::datastruct::SensorGeometry, std::uint32_t>(scanner, 1.0);
    range_segmentation<std::uint16_t, ffcl::datastruct::SensorGeometry, std::uint16_t>(scanner, 0.001);
    range_segmentation<float, ffcl::datastruct::PinholeGeometry, std::uint32_t>(camera, 1.0);
    range_segmentation<std::uint16_t, ffcl::datastruct::PinholeGeometry, std::uint64_t>(camera, 0.001);
}

// External linkage, so the compiler cannot drop the functions unchecked.
void compile_everything() {
    auto float_data  = std::vector<float>(48);
    auto double_data = std::vector<double>(48);
    clustering_of_every_extent(float_data);
    clustering_of_every_extent(double_data);
    clustering_of_every_static_extent(float_data);

    range_segmentation_of_every_sensor();

    // the bounds are compared by the defaulted operators, which clang's -Wfloat-equal reports inside
    const auto segment = ffcl::datastruct::bounds::Segment<float>{0.0f, 1.0f};
    const auto box     = ffcl::datastruct::bounds::Box<float, 2>{segment, segment};
    (void)(box == box);
}

}  // namespace ffcl::compile_check
