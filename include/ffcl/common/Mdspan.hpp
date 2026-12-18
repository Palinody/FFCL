#pragma once

// `ffcl::mdspan` and its companions, for a standard library that has no C++23 `<mdspan>`.
//
// This branch is C++17, so the fallback below is always what a translation unit gets: the standard header is
// included when it exists and defines `__cpp_lib_mdspan`, and the local implementation fills the gap otherwise.
// The names live in `namespace ffcl`, never in `namespace std`, which a program may not add declarations to;
// with a standard `<mdspan>` they are using-declarations of the standard ones. The C++23 branch spells them the
// same way. No library header includes it; a caller written against `ffcl::mdspan` does not know which of the
// two it gets.
//
// The header existing is not enough: a standard library can ship `<mdspan>` and leave it empty below C++23 (as
// libstdc++ does in C++17 and C++20 mode), so the feature-test macro the header defines decides.
//
// Two C++20/23 spellings have no C++17 equivalent and are spelled differently here:
//
//  - `operator[]` takes exactly one subscript in C++17, so the multi-index accessor is `operator()`. A rank-1
//    view keeps `operator[]` as well.
//  - The `requires` clauses on the constructors and on `default_accessor`'s conversion are `enable_if` on a
//    defaulted template parameter. The condition of a member template is substituted when the member is
//    deduced, so a condition on the class parameter alone is hooked through a defaulted parameter of the
//    member (`typename E = Extents`) to keep it inside SFINAE.

// MSVC ships a <mdspan> header that warns STL4038 ("available only with C++23 or later") when it is
// included below C++23, so only include it where the standard actually provides the header.
#if defined(__cplusplus) && __cplusplus >= 202302L
#if defined(__has_include)
#if __has_include(<mdspan>)
#include <mdspan>
#endif
#endif
#endif

#if defined(__cpp_lib_mdspan)
#define FFCL_HAS_STD_MDSPAN 1
#endif

#ifdef FFCL_HAS_STD_MDSPAN

namespace ffcl {

using std::default_accessor;
using std::dextents;
using std::dynamic_extent;
using std::extents;
using std::layout_left;
using std::layout_right;
using std::mdspan;

}  // namespace ffcl

#else

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

// `std::dynamic_extent` comes from `<span>`, which is C++20. This branch is C++17 and has no `<span>` to include,
// so the fallback defines the marker of an extent given at run time itself. A C++20 translation unit that does
// have `<span>` names the standard one.
#if __cplusplus > 201703L
#include <span>
#endif

namespace ffcl {

#ifdef __cpp_lib_span
using std::dynamic_extent;
#else
inline constexpr std::size_t dynamic_extent = std::numeric_limits<std::size_t>::max();
#endif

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
        return ((Extents == dynamic_extent ? std::size_t{1} : std::size_t{0}) + ... + std::size_t{0});
    }

    static constexpr std::size_t static_extent(std::size_t rank_index) noexcept {
        constexpr std::size_t kStaticExtents[] = {Extents..., std::size_t{0}};
        return kStaticExtents[rank_index];
    }

    constexpr extents() = default;

    template <class... OtherIndexTypes,
              typename std::enable_if_t<sizeof...(OtherIndexTypes) == rank_dynamic(), int> = 0>
    explicit constexpr extents(OtherIndexTypes... dynamic_extents)
      : dynamic_extents_{static_cast<IndexType>(dynamic_extents)...} {}

    constexpr auto extent(std::size_t rank_index) const noexcept -> std::size_t {
        // the static extents are known; the dynamic ones are stored in order
        constexpr std::size_t kStaticExtents[] = {Extents..., std::size_t{0}};

        if (kStaticExtents[rank_index] != dynamic_extent) {
            return kStaticExtents[rank_index];
        }
        std::size_t dynamic_index = 0;
        for (std::size_t index = 0; index < rank_index; ++index) {
            if (kStaticExtents[index] == dynamic_extent) {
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
constexpr auto make_dextents(std::index_sequence<Indices...>) -> extents<IndexType, ((void)Indices, dynamic_extent)...>;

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

    template <class OtherElementType,
              typename std::enable_if_t<std::is_convertible_v<OtherElementType (*)[], ElementType (*)[]>, int> = 0>
    constexpr default_accessor(default_accessor<OtherElementType>) noexcept {}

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

    // A view whose extents are all static takes the data pointer alone. `ViewExtents` is a dependency hook, not
    // a second parameter: without it the condition is substituted when the class is instantiated, outside
    // SFINAE.
    template <typename ViewExtents = Extents, typename std::enable_if_t<ViewExtents::rank_dynamic() == 0, int> = 0>
    explicit constexpr mdspan(pointer data)
      : data_{data}
      , extents_{} {}

    template <class... OtherIndexTypes,
              typename std::enable_if_t<sizeof...(OtherIndexTypes) == Extents::rank_dynamic(), int> = 0>
    explicit constexpr mdspan(pointer data, OtherIndexTypes... dynamic_extents)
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

    template <class... OtherIndexTypes, typename std::enable_if_t<sizeof...(OtherIndexTypes) == rank(), int> = 0>
    constexpr auto operator()(OtherIndexTypes... indices) const -> reference {
        std::size_t extents_values[rank() == 0 ? 1 : rank()];
        for (std::size_t rank_index = 0; rank_index < rank(); ++rank_index) {
            extents_values[rank_index] = extents_.extent(rank_index);
        }
        std::size_t offset     = 0;
        std::size_t rank_index = 0;
        ((offset += static_cast<std::size_t>(indices) * Layout::stride(rank_index++, extents_values, rank())), ...);
        return accessor_.access(data_, offset);
    }

    // A rank-1 view also takes the standard single subscript. `ViewExtents` is a dependency hook, not a second
    // parameter: a condition on `Extents` alone is substituted when the class is instantiated, outside SFINAE.
    template <typename IndexType2,
              typename ViewExtents                                     = Extents,
              typename std::enable_if_t<ViewExtents::rank() == 1, int> = 0>
    constexpr auto operator[](IndexType2 index) const -> reference {
        return operator()(index);
    }

  private:
    pointer  data_{nullptr};
    Extents  extents_{};
    Accessor accessor_{};
};

}  // namespace ffcl

#endif  // FFCL_HAS_STD_MDSPAN
