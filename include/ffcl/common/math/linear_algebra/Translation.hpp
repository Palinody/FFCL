#pragma once

#include "ffcl/common/math/heuristics/Distances.hpp"

#include <algorithm>
#include <functional>
#include <ranges>
#include <vector>

namespace ffcl::common::math::linear_algebra {

// `right - left`, feature by feature: the right samples translated so that the left sample is the origin.
//
// `left` is the origin and `right` is a flat, row-major array of samples, so the origin is subtracted from every
// sample in turn and its feature count decides the stride. Taking the count from `right` made the subtraction
// read past the end of `left` as soon as `right` held more than one sample.
template <heuristics::features_range Left, heuristics::features_range Right>
auto translate_right_range_to_origin(const Left& left, const Right& right) {
    using ValueType = std::ranges::range_value_t<Right>;

    const auto n_features = std::ranges::size(left);
    const auto n_values   = std::ranges::size(right);

    auto translated = std::vector<ValueType>(n_values);

    if (n_features == 0) {
        return translated;
    }
    for (std::size_t value_index = 0; value_index < n_values; ++value_index) {
        translated[value_index] = right[value_index] - left[value_index % n_features];
    }
    return translated;
}

}  // namespace ffcl::common::math::linear_algebra
