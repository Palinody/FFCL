#pragma once

#include "ffcl/common/Constraints.hpp"

namespace ffcl::datastruct::bounds {

// The interval [lower_bound, upper_bound] of one feature: one side of a box.
template <feature_value Value>
class Segment {
  public:
    using ValueType = Value;

    constexpr Segment() = default;

    constexpr Segment(const ValueType& lower_bound, const ValueType& upper_bound)
      : lower_bound_{lower_bound}
      , upper_bound_{upper_bound} {}

    constexpr auto lower_bound() const -> ValueType {
        return lower_bound_;
    }

    constexpr auto upper_bound() const -> ValueType {
        return upper_bound_;
    }

    constexpr void update_lower_bound(const ValueType& new_lower_bound) {
        lower_bound_ = new_lower_bound;
    }

    constexpr void update_upper_bound(const ValueType& new_upper_bound) {
        upper_bound_ = new_upper_bound;
    }

    constexpr bool contains_value(const ValueType& value) const {
        return !(value < lower_bound_ || upper_bound_ < value);
    }

    // Exact equality is what is meant here: two segments are equal when their bounds are the same numbers. The
    // defaulted comparison uses == on the bounds, which clang's -Wfloat-equal reports at every use (g++ does
    // not look inside a defaulted comparison). The pragma is GCC and clang only: MSVC warns C4068 on an unknown
    // pragma, which /WX turns into an error.
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfloat-equal"
#endif
    constexpr bool operator==(const Segment&) const = default;
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

  private:
    ValueType lower_bound_{};
    ValueType upper_bound_{};
};

// The gap between two segments, 0 when they overlap.
template <typename Value>
constexpr auto min_distance(const Segment<Value>& first_segment, const Segment<Value>& second_segment) -> Value {
    if (first_segment.upper_bound() < second_segment.lower_bound()) {
        return second_segment.lower_bound() - first_segment.upper_bound();
    }
    if (second_segment.upper_bound() < first_segment.lower_bound()) {
        return first_segment.lower_bound() - second_segment.upper_bound();
    }
    return static_cast<Value>(0);
}

}  // namespace ffcl::datastruct::bounds
