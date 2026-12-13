#pragma once

#include "ffcl/common/Utils.hpp"

#include <algorithm>
#include <vector>

namespace ffcl::common::math::linear_algebra {

template <typename LeftFeaturesIterator, typename RightFeaturesIterator>
auto translate_right_range_to_origin(const LeftFeaturesIterator&  left_features_range_first,
                                     const LeftFeaturesIterator&  left_features_range_last,
                                     const RightFeaturesIterator& right_features_range_first,
                                     const RightFeaturesIterator& right_features_range_last) {
    using ValueType = typename std::iterator_traits<RightFeaturesIterator>::value_type;

    // The left range is the origin sample and the right range is a flat, row-major array of samples, so
    // the origin is subtracted from every sample in turn. The feature count therefore comes from the
    // *left* range: taking it from the right one made the subtraction read past the end of the origin
    // as soon as the right range held more than one sample.
    const auto n_features =
        static_cast<std::size_t>(std::distance(left_features_range_first, left_features_range_last));
    const auto n_values =
        static_cast<std::size_t>(std::distance(right_features_range_first, right_features_range_last));

    auto right_features_centered_at_origin = std::vector<ValueType>(n_values);

    if (n_features == 0) {
        return right_features_centered_at_origin;
    }
    for (std::size_t value_index = 0; value_index < n_values; ++value_index) {
        right_features_centered_at_origin[value_index] =
            right_features_range_first[value_index] - left_features_range_first[value_index % n_features];
    }
    return right_features_centered_at_origin;
}

}  // namespace ffcl::common::math::linear_algebra