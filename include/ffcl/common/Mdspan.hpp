#pragma once

// `ffcl::mdspan` and its companions: the standard library's `std::mdspan` when it has one, the small
// implementation below otherwise.
//
// `<mdspan>` ships with GCC 16's libstdc++, in C++23 mode. The library still has to build with GCC 11.4,
// whose standard library has no such header, so this header provides the subset the library uses when the real
// one is missing: `extents`, `dextents`, the two layouts, `default_accessor` and `mdspan` itself, for the ranks
// and the layouts the library instantiates. The names live in `namespace ffcl`, never in `namespace std`, which
// a program may not add declarations to. With a standard `<mdspan>` they are using-declarations of the
// standard ones, so `ffcl::mdspan` and `std::mdspan` are then the same template and either spelling works.
// Everything above this header is written against `ffcl::mdspan` and does not know which of the two it gets.
//
// The header existing is not enough: a standard library can ship `<mdspan>` and leave it empty below C++23 (as
// libstdc++ does in C++20 mode), so the feature-test macro the header defines decides.
#if defined(__has_include)
#if __has_include(<mdspan>)
#include <mdspan>
#endif
#endif

#if defined(__cpp_lib_mdspan)
#define FFCL_HAS_STD_MDSPAN 1
#endif

#ifdef FFCL_HAS_STD_MDSPAN

namespace ffcl {

using std::default_accessor;
using std::dextents;
using std::extents;
using std::layout_left;
using std::layout_right;
using std::mdspan;

}  // namespace ffcl

#else

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>  // std::dynamic_extent
#include <type_traits>
#include <utility>

namespace ffcl {

// ---------------------------------------------------------------------------------------------------------------
// extents
// ---------------------------------------------------------------------------------------------------------------

template <class IndexType, std::size_t... Extents>
class extents {
  public:
    using index_type = IndexType;
    using size_type  = std::make_unsigned_t<IndexType>;

    static constexpr std::size_t rank() noexcept {
        return sizeof...(Extents);
    }

    static constexpr std::size_t rank_dynamic() noexcept {
        return ((Extents == std::dynamic_extent ? std::size_t{1} : std::size_t{0}) + ... + std::size_t{0});
    }

    static constexpr std::size_t static_extent(std::size_t rank_index) noexcept {
        constexpr std::size_t kStaticExtents[] = {Extents..., std::size_t{0}};
        return kStaticExtents[rank_index];
    }

    constexpr extents() = default;

    template <class... OtherIndexTypes>
    requires(sizeof...(OtherIndexTypes) ==
             rank_dynamic()) explicit constexpr extents(OtherIndexTypes... dynamic_extents)
      : dynamic_extents_{static_cast<IndexType>(dynamic_extents)...} {}

    constexpr auto extent(std::size_t rank_index) const noexcept -> std::size_t {
        // the static extents are known; the dynamic ones are stored in order
        constexpr std::size_t kStaticExtents[] = {Extents..., std::size_t{0}};

        if (kStaticExtents[rank_index] != std::dynamic_extent) {
            return kStaticExtents[rank_index];
        }
        std::size_t dynamic_index = 0;
        for (std::size_t index = 0; index < rank_index; ++index) {
            if (kStaticExtents[index] == std::dynamic_extent) {
                ++dynamic_index;
            }
        }
        return static_cast<std::size_t>(dynamic_extents_[dynamic_index]);
    }

  private:
    std::array<IndexType, rank_dynamic()> dynamic_extents_{};
};

namespace detail {

template <class IndexType, std::size_t Rank, std::size_t... Indices>
constexpr auto make_dextents(std::index_sequence<Indices...>)
    -> extents<IndexType, ((void)Indices, std::dynamic_extent)...>;

}  // namespace detail

template <class IndexType, std::size_t Rank>
using dextents = decltype(detail::make_dextents<IndexType, Rank>(std::make_index_sequence<Rank>{}));

// ---------------------------------------------------------------------------------------------------------------
// layouts
// ---------------------------------------------------------------------------------------------------------------

struct layout_right {
    static constexpr std::size_t stride(std::size_t rank_index, const std::size_t* extents_values, std::size_t rank) {
        std::size_t stride = 1;
        for (std::size_t index = rank_index + 1; index < rank; ++index) {
            stride *= extents_values[index];
        }
        return stride;
    }
};

struct layout_left {
    static constexpr std::size_t stride(std::size_t rank_index, const std::size_t* extents_values, std::size_t) {
        std::size_t stride = 1;
        for (std::size_t index = 0; index < rank_index; ++index) {
            stride *= extents_values[index];
        }
        return stride;
    }
};

// ---------------------------------------------------------------------------------------------------------------
// default_accessor
// ---------------------------------------------------------------------------------------------------------------

template <class ElementType>
struct default_accessor {
    using offset_policy    = default_accessor;
    using element_type     = ElementType;
    using reference        = ElementType&;
    using data_handle_type = ElementType*;

    constexpr default_accessor() noexcept = default;

    template <class OtherElementType>
    requires std::is_convertible_v<OtherElementType (*)[], ElementType (*)[]> constexpr default_accessor(
        default_accessor<OtherElementType>) noexcept {}

    constexpr auto access(data_handle_type pointer, std::size_t offset) const -> reference {
        return pointer[offset];
    }
};

// ---------------------------------------------------------------------------------------------------------------
// mdspan
// ---------------------------------------------------------------------------------------------------------------

template <class ElementType, class Extents, class Layout = layout_right, class Accessor = default_accessor<ElementType>>
class mdspan {
  public:
    using extents_type  = Extents;
    using layout_type   = Layout;
    using accessor_type = Accessor;
    using element_type  = ElementType;
    using value_type    = std::remove_cv_t<ElementType>;
    using index_type    = typename Extents::index_type;
    using size_type     = typename Extents::size_type;
    using rank_type     = std::size_t;
    using pointer       = ElementType*;
    using reference     = typename Accessor::reference;

    static constexpr std::size_t rank() noexcept {
        return Extents::rank();
    }

    static constexpr std::size_t static_extent(std::size_t rank_index) noexcept {
        return Extents::static_extent(rank_index);
    }

    constexpr mdspan() = default;

    constexpr mdspan(pointer data, const Extents& extents_values)
      : data_{data}
      , extents_{extents_values} {}

    // A view whose extents are all static takes the data pointer alone.
    explicit constexpr mdspan(pointer data) requires(Extents::rank_dynamic() == 0)
      : data_{data}
      , extents_{} {}

    template <class... OtherIndexTypes>
    requires(sizeof...(OtherIndexTypes) ==
             Extents::rank_dynamic()) explicit constexpr mdspan(pointer data, OtherIndexTypes... dynamic_extents)
      : data_{data}
      , extents_{static_cast<index_type>(dynamic_extents)...} {}

    constexpr auto data_handle() const noexcept -> pointer {
        return data_;
    }

    constexpr auto extents() const noexcept -> const Extents& {
        return extents_;
    }

    constexpr auto extent(std::size_t rank_index) const noexcept -> std::size_t {
        return extents_.extent(rank_index);
    }

    constexpr auto size() const noexcept -> std::size_t {
        std::size_t total = 1;
        for (std::size_t rank_index = 0; rank_index < rank(); ++rank_index) {
            total *= extents_.extent(rank_index);
        }
        return total;
    }

    template <class... OtherIndexTypes>
    requires(sizeof...(OtherIndexTypes) == rank()) constexpr auto operator[](OtherIndexTypes... indices) const
        -> reference {
        std::size_t extents_values[rank() == 0 ? 1 : rank()];
        for (std::size_t rank_index = 0; rank_index < rank(); ++rank_index) {
            extents_values[rank_index] = extents_.extent(rank_index);
        }
        std::size_t offset     = 0;
        std::size_t rank_index = 0;
        ((offset += static_cast<std::size_t>(indices) * Layout::stride(rank_index++, extents_values, rank())), ...);
        return accessor_.access(data_, offset);
    }

  private:
    pointer  data_{nullptr};
    Extents  extents_{};
    Accessor accessor_{};
};

}  // namespace ffcl

#endif  // FFCL_HAS_STD_MDSPAN
