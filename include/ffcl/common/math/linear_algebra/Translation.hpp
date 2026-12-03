#pragma once

#include "ffcl/common/math/heuristics/Distances.hpp"

#include <algorithm>
#include <functional>
#include <ranges>
#include <vector>

namespace ffcl::common::math::linear_algebra {

// `right - left`, feature by feature: the right sample translated so that the left one is the origin.
template <heuristics::features_range Left, heuristics::features_range Right>
auto translate_right_range_to_origin(const Left& left, const Right& right) {
    auto translated = std::vector<std::ranges::range_value_t<Right>>(std::ranges::size(right));

    std::ranges::transform(right, left, translated.begin(), std::minus<>());

    return translated;
}

}  // namespace ffcl::common::math::linear_algebra
