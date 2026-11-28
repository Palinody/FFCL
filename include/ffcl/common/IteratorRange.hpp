#pragma once

// A pair of iterators that can be iterated directly.
//
// The library passes windows of an index or sample array around in several places (a node's indices, a
// range of samples, the samples of a cell). This wraps such a window so that it can be used in a
// range-for, keeps its own size, and still exposes the two iterators for the algorithms that need them.
//
// It is deliberately not the bounds' segment type: a segment describes an interval of coordinate values
// (length, centre, containment), which is a different idea from a list of elements to iterate over.

#include "ffcl/common/Utils.hpp"

#include <cstddef>
#include <iterator>
#include <type_traits>

namespace ffcl::common {

template <typename Iterator>
class IteratorRange {
  public:
    using IteratorType = Iterator;
    using ValueType    = typename std::iterator_traits<Iterator>::value_type;
    using Reference    = typename std::iterator_traits<Iterator>::reference;

    static_assert(is_iterator_v<Iterator>, "Iterator must be an iterator");

    IteratorRange() = default;

    IteratorRange(Iterator first, Iterator last)
      : first_{first}
      , last_{last} {}

    auto begin() const -> Iterator {
        return first_;
    }

    auto end() const -> Iterator {
        return last_;
    }

    auto size() const -> std::size_t {
        return static_cast<std::size_t>(std::distance(first_, last_));
    }

    auto empty() const -> bool {
        return first_ == last_;
    }

    auto operator[](std::size_t index) const -> Reference {
        return first_[static_cast<std::ptrdiff_t>(index)];
    }

    auto front() const -> Reference {
        return *first_;
    }

    auto back() const -> Reference {
        return *(last_ - 1);
    }

    // The two iterators, for the algorithms that take them separately.
    auto first() const -> Iterator {
        return first_;
    }

    auto last() const -> Iterator {
        return last_;
    }

  private:
    Iterator first_{};
    Iterator last_{};
};

template <typename Iterator>
IteratorRange(Iterator, Iterator) -> IteratorRange<Iterator>;

}  // namespace ffcl::common
