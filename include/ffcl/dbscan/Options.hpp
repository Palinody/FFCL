#pragma once

// The parameters every DBSCAN strategy takes.
//
// The derived values are computed once here rather than per call: the squared radius is stored squared,
// so the inner loops compare against it directly. The grid cap and the parallel threshold are only read
// by the grid strategy; the tree strategy ignores them.

#include "ffcl/datastruct/grid/Constants.hpp"

#include <cstddef>
#include <type_traits>

namespace ffcl::dbscan {

template <typename DataType>
struct Options {
    static_assert(std::is_arithmetic_v<DataType>, "the feature type must be arithmetic");

    Options& min_samples(std::size_t min_samples) {
        min_samples_ = min_samples;
        return *this;
    }

    Options& radius(DataType radius) {
        radius_         = radius;
        squared_radius_ = static_cast<double>(radius) * static_cast<double>(radius);
        radius_is_set_  = true;
        return *this;
    }

    // The largest feature count the grid strategy is built for; the tree handles the rest.
    Options& max_features(std::size_t max_features) {
        max_features_ = max_features;
        return *this;
    }

    // Below this many samples the thread team costs more than the loop it splits.
    Options& min_parallel_samples(std::size_t min_parallel_samples) {
        min_parallel_samples_ = min_parallel_samples;
        return *this;
    }

    // 0.1 for floating-point features. An integral feature type cannot hold 0.1, and truncating it gave
    // a radius of 0, under which every sample is noise: the default is 1 there.
    static constexpr DataType default_radius() {
        if constexpr (std::is_floating_point_v<DataType>) {
            return static_cast<DataType>(0.1);
        } else {
            return static_cast<DataType>(1);
        }
    }

    std::size_t min_samples_          = 5;
    DataType    radius_               = default_radius();
    double      squared_radius_       = static_cast<double>(radius_) * static_cast<double>(radius_);
    bool        radius_is_set_        = false;
    std::size_t max_features_         = datastruct::grid::kMaxGridFeatures;
    std::size_t min_parallel_samples_ = datastruct::grid::kMinParallelSamples;
};

}  // namespace ffcl::dbscan
