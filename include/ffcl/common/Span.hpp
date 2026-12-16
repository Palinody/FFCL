#pragma once

// A non-owning view over a contiguous buffer: a pointer and a count.
//
// `std::span` is C++20 and this branch is C++17. The library uses a span where the callee has to check the
// size of a caller's buffer, which a bare pointer cannot express. `common::Span` is that subset: `data`,
// `size`, `begin`, `end` and `operator[]`, plus an implicit conversion from a container that owns a contiguous
// buffer, so a call site passes a vector where the C++23 branch passes a `std::span`.

#include <cstddef>
#include <type_traits>
#include <utility>

namespace ffcl::common {

template <typename T>
class Span {
  public:
    using ElementType = T;
    using Iterator    = T*;

    constexpr Span() = default;

    constexpr Span(T* data_ptr, std::size_t size) noexcept
      : data_ptr_{data_ptr}
      , size_{size} {}

    // The elements are indexed with the size of `T`, so, as for `std::span`, a buffer of another element type
    // converts only by adding qualifiers (`Element (*)[]` to `T (*)[]`): a derived class's pointer converts to its
    // base's, but indexing it as an array of the base reads the wrong elements.
    template <
        typename Element,
        typename std::enable_if_t<!std::is_convertible_v<Element (*)[], T (*)[]> && std::is_convertible_v<Element*, T*>,
                                  int> = 0>
    Span(Element* data_ptr, std::size_t size) = delete;

    // Only an lvalue container converts: a view over a temporary would dangle as soon as the call returns.
    template <
        typename Container,
        typename std::enable_if_t<
            std::is_convertible_v<std::remove_pointer_t<decltype(std::declval<Container&>().data())> (*)[], T (*)[]> &&
                std::is_convertible_v<decltype(std::declval<Container&>().size()), std::size_t>,
            int> = 0>
    constexpr Span(Container& container) noexcept
      : data_ptr_{container.data()}
      , size_{static_cast<std::size_t>(container.size())} {}

    constexpr auto data() const noexcept -> T* {
        return data_ptr_;
    }

    constexpr auto size() const noexcept -> std::size_t {
        return size_;
    }

    constexpr auto empty() const noexcept -> bool {
        return size_ == 0;
    }

    constexpr auto begin() const noexcept -> Iterator {
        return data_ptr_;
    }

    constexpr auto end() const noexcept -> Iterator {
        return data_ptr_ + size_;
    }

    constexpr auto operator[](std::size_t index) const noexcept -> T& {
        return data_ptr_[index];
    }

  private:
    T*          data_ptr_{nullptr};
    std::size_t size_{0};
};

}  // namespace ffcl::common
