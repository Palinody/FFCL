#pragma once

// The parameters of a DBSCAN run.
//
// Every strategy takes its own `Options`, because the strategies do not need the same parameters: a grid is
// built for a radius, so its radius is a build parameter of the grid and not of the algorithm, while a tree
// answers a radius query and so takes the radius at prediction time. The fields they do share — `min_samples`
// and the parallel threshold — carry the same names and the same defaults in both, so a call site reads the
// same whichever strategy it names.

#include "ffcl/common/Constraints.hpp"

#include <cstddef>

namespace ffcl::dbscan {

// The parameters of the grid strategy. The radius is not one of them: it sizes the grid's cells, so it belongs
// to the grid's own `Options` and the grid hands it back through `squared_radius()`.
struct GridOptions {
    GridOptions() = default;

    GridOptions& min_samples(std::size_t min_samples) {
        min_samples_ = min_samples;
        return *this;
    }

    GridOptions& min_parallel_samples(std::size_t min_parallel_samples) {
        min_parallel_samples_ = min_parallel_samples;
        return *this;
    }

    // A sample is core when more than this many samples, itself included, are strictly within the radius.
    std::size_t min_samples_ = 5;
    // Below this many samples the thread team costs more than the loop it splits.
    std::size_t min_parallel_samples_ = 1024;
};

// The parameters of the tree strategy: the same, plus the query radius. `squared_radius_` is derived from
// `radius_` by the setter, and again by TreeDBSCAN when the options are applied (the field is public), and is
// what every distance test compares against, so the radius is squared once.
template <floating_feature_value DataType>
struct TreeOptions {
    TreeOptions() = default;

    TreeOptions& min_samples(std::size_t min_samples) {
        min_samples_ = min_samples;
        return *this;
    }

    TreeOptions& radius(const DataType& radius) {
        radius_         = radius;
        squared_radius_ = static_cast<double>(radius) * static_cast<double>(radius);
        return *this;
    }

    TreeOptions& min_parallel_samples(std::size_t min_parallel_samples) {
        min_parallel_samples_ = min_parallel_samples;
        return *this;
    }

    // The largest feature count the dispatcher still sends to a grid.
    TreeOptions& max_features(std::size_t max_features) {
        max_features_ = max_features;
        return *this;
    }

    std::size_t min_samples_          = 5;
    DataType    radius_               = static_cast<DataType>(0.1);
    double      squared_radius_       = 0.01;
    std::size_t min_parallel_samples_ = 1024;
    std::size_t max_features_         = 3;
};

// What the dispatcher takes: the tree's options are a superset of the grid's, and the dispatcher may run
// either strategy.
template <floating_feature_value DataType>
using Options = TreeOptions<DataType>;

}  // namespace ffcl::dbscan
