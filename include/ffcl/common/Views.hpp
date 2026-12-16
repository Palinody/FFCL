#pragma once

// The non-owning views every FFCL interface takes its data through.
//
// FFCL never owns the caller's data. A dataset is a row-major matrix of `n_samples` rows and `n_features`
// columns, and it is passed as an `ffcl::mdspan` over the caller's buffer. Either dimension can be fixed at
// compile time through the mdspan's extents:
//
//     SamplesView<const float>                    both dimensions known at run time
//     SamplesView<const float, dynamic_extent, 3> the feature count is a compile-time 3
//     SamplesView<const float, 10000, 3>          both are compile-time constants
//
// A compile-time feature count reaches every distance computation: a row of such a view is a
// `std::span<const float, 3>`, and the kernels unroll on the span's static extent. With a run-time count the
// library falls back to choosing the kernel per call (or per leaf, where it can hoist the choice).
//
// Index arrays (the permutation a tree reorders, the samples of a cell) are `std::span`s of an unsigned
// integral type, a single sample's features are a `std::span` of its feature type, and everything is
// checked at compile time by the concepts below, so an unsupported type or shape fails at the call site.

#include "ffcl/common/Constraints.hpp"

#include <array>
#include <concepts>
#include <cstddef>
#include <ranges>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#include "ffcl/common/Mdspan.hpp"

namespace ffcl {

inline constexpr std::size_t dynamic_extent = std::dynamic_extent;

// ---------------------------------------------------------------------------------------------------------------
// Views
// ---------------------------------------------------------------------------------------------------------------

namespace detail {

template <typename T>
struct is_mdspan : std::false_type {};

template <typename T, typename Extents, typename Layout, typename Accessor>
struct is_mdspan<ffcl::mdspan<T, Extents, Layout, Accessor>> : std::true_type {};

template <typename T>
struct is_span : std::false_type {};

template <typename T, std::size_t Extent>
struct is_span<std::span<T, Extent>> : std::true_type {};

}  // namespace detail

// A dataset: a rank-2 `ffcl::mdspan` with rows contiguous in memory (`ffcl::layout_right`) over plain
// memory (`ffcl::default_accessor`), whose element type is a feature value and whose feature extent, when
// static, is at least one. The row layout is what lets a sample be handed to the distance kernels as one
// `std::span`.
template <typename M>
concept samples_view =
    detail::is_mdspan<std::remove_cvref_t<M>>::value && (std::remove_cvref_t<M>::rank() == 2) &&
    std::same_as<typename std::remove_cvref_t<M>::layout_type, ffcl::layout_right> &&
    std::same_as<typename std::remove_cvref_t<M>::accessor_type,
                 ffcl::default_accessor<typename std::remove_cvref_t<M>::element_type>> &&
    feature_value<typename std::remove_cvref_t<M>::element_type> &&
    (std::remove_cvref_t<M>::static_extent(1) == dynamic_extent || std::remove_cvref_t<M>::static_extent(1) > 0);

// A dataset a KD-tree can index (floating point or signed integral features).
template <typename M>
concept tree_samples_view = samples_view<M> && tree_feature_value<typename std::remove_cvref_t<M>::element_type>;

// A dataset of floating point features, what the clustering algorithms take.
template <typename M>
concept floating_samples_view =
    samples_view<M> && floating_feature_value<typename std::remove_cvref_t<M>::element_type>;

// An index array: a `std::span` of sample indices.
template <typename S>
concept indices_span =
    detail::is_span<std::remove_cvref_t<S>>::value && sample_index<typename std::remove_cvref_t<S>::element_type>;

// An index array the callee reorders in place (a tree build, a sort).
template <typename S>
concept mutable_indices_span = indices_span<S> && !std::is_const_v<typename std::remove_cvref_t<S>::element_type>;

// An index array of exactly `std::size_t`, for the interfaces that store indices as such.
template <typename S>
concept size_indices_span = indices_span<S> && size_index<typename std::remove_cvref_t<S>::element_type>;

// One sample's features: a `std::span` of feature values.
template <typename S>
concept features_span =
    detail::is_span<std::remove_cvref_t<S>>::value && feature_value<typename std::remove_cvref_t<S>::element_type>;

// The view types, spelled out.
template <feature_value T, std::size_t NSamples = dynamic_extent, std::size_t NFeatures = dynamic_extent>
using SamplesView = ffcl::mdspan<T, ffcl::extents<std::size_t, NSamples, NFeatures>, ffcl::layout_right>;

template <sample_index T, std::size_t N = dynamic_extent>
using IndicesSpan = std::span<T, N>;

template <feature_value T, std::size_t NFeatures = dynamic_extent>
using FeaturesSpan = std::span<T, NFeatures>;

// ---------------------------------------------------------------------------------------------------------------
// Properties of a samples view
// ---------------------------------------------------------------------------------------------------------------

template <samples_view M>
using feature_type_t = std::remove_cv_t<typename std::remove_cvref_t<M>::element_type>;

// The feature count fixed at compile time, or `dynamic_extent`.
template <samples_view M>
inline constexpr std::size_t static_n_features_v = std::remove_cvref_t<M>::static_extent(1);

// The sample count fixed at compile time, or `dynamic_extent`.
template <samples_view M>
inline constexpr std::size_t static_n_samples_v = std::remove_cvref_t<M>::static_extent(0);

// The span type of one row of `M`, read-only.
template <samples_view M>
using row_span_t = std::span<const feature_type_t<M>, static_n_features_v<M>>;

template <samples_view M>
constexpr auto n_samples(const M& samples) -> std::size_t {
    return samples.extent(0);
}

template <samples_view M>
constexpr auto n_features(const M& samples) -> std::size_t {
    return samples.extent(1);
}

// The features of sample `sample_index`, as a read-only span with the view's static feature extent.
template <samples_view M>
constexpr auto row(const M& samples, std::size_t sample_index) -> row_span_t<M> {
    constexpr auto kNFeatures = static_n_features_v<M>;

    const std::size_t n_features_value = kNFeatures != dynamic_extent ? kNFeatures : samples.extent(1);

    return row_span_t<M>(samples.data_handle() + sample_index * n_features_value, n_features_value);
}

// Element (`sample_index`, `feature_index`), read through the row-major address arithmetic the concept
// guarantees, with the feature count a constant when it is static.
//
// The library reads elements through this rather than through `mdspan::operator[]`: with mixed extents (a
// run-time sample count and a compile-time feature count) GCC 16 does not inline libstdc++'s index computation
// behind `operator[]` in the hot loops of the tree build (`std::__mdspan::__linear_index_right` stays an
// out-of-line call), which made that configuration's tree build 20 to 60% slower than with run-time extents.
template <samples_view M>
constexpr auto element(const M& samples, std::size_t sample_index, std::size_t feature_index) ->
    typename std::remove_cvref_t<M>::reference {
    constexpr auto kNFeatures = static_n_features_v<M>;

    const std::size_t n_features_value = kNFeatures != dynamic_extent ? kNFeatures : samples.extent(1);

    return samples.data_handle()[sample_index * n_features_value + feature_index];
}

// The same view with its feature count fixed at compile time to `NFeatures`. The caller has checked that
// the run-time count is `NFeatures`; the sample extent and the data are unchanged.
template <std::size_t NFeatures, samples_view M>
constexpr auto with_static_n_features(const M& samples) {
    using View = std::remove_cvref_t<M>;
    using Out  = ffcl::mdspan<typename View::element_type,
                              ffcl::extents<std::size_t, View::static_extent(0), NFeatures>,
                              ffcl::layout_right>;
    if constexpr (View::static_extent(0) == dynamic_extent) {
        return Out(samples.data_handle(), samples.extent(0));
    } else {
        return Out(samples.data_handle());
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Per-feature storage
// ---------------------------------------------------------------------------------------------------------------

// One value per feature: a `std::array` when the feature count is a compile-time constant, a `std::vector`
// otherwise. Boxes (one segment per feature) and per-feature accumulators use it.
template <typename T, std::size_t NFeatures>
using features_array_t = std::conditional_t<NFeatures == dynamic_extent, std::vector<T>, std::array<T, NFeatures>>;

// A value-initialised `features_array_t` for `n_features` features (`n_features` is ignored for a static count).
template <typename T, std::size_t NFeatures>
constexpr auto make_features_array(std::size_t n_features) -> features_array_t<T, NFeatures> {
    if constexpr (NFeatures == dynamic_extent) {
        return std::vector<T>(n_features);
    } else {
        return std::array<T, NFeatures>{};
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Constructing views from the caller's buffers
// ---------------------------------------------------------------------------------------------------------------

// A dataset view over a contiguous buffer of `n_samples * n_features` values, both counts at run time. The
// buffer must be whole rows: zero features, or a feature count that does not divide the number of values, is
// a shape error and throws `std::invalid_argument` (it would divide by zero or drop the trailing values).
template <std::ranges::contiguous_range Range>
requires feature_value<std::remove_reference_t<std::ranges::range_reference_t<Range>>> constexpr auto make_samples_view(
    Range&&     values,
    std::size_t n_features) {
    using T = std::remove_reference_t<std::ranges::range_reference_t<Range>>;

    const auto n_values = static_cast<std::size_t>(std::ranges::size(values));
    if (n_features == 0) {
        throw std::invalid_argument("FFCL: a samples view needs at least one feature.");
    }
    if (n_values % n_features != 0) {
        throw std::invalid_argument("FFCL: the buffer of a samples view must be whole rows of n_features values.");
    }
    return SamplesView<T>(std::ranges::data(values), n_values / n_features, n_features);
}

// The same with the feature count fixed at compile time. The buffer must be whole rows.
template <std::size_t NFeatures, std::ranges::contiguous_range Range>
    requires                       feature_value<std::remove_reference_t<std::ranges::range_reference_t<Range>>> &&
    (NFeatures > 0) constexpr auto make_samples_view(Range&& values) {
    using T = std::remove_reference_t<std::ranges::range_reference_t<Range>>;

    const auto n_values = static_cast<std::size_t>(std::ranges::size(values));
    if (n_values % NFeatures != 0) {
        throw std::invalid_argument("FFCL: the buffer of a samples view must be whole rows of n_features values.");
    }
    return SamplesView<T, dynamic_extent, NFeatures>(std::ranges::data(values), n_values / NFeatures);
}

// The same with both counts fixed at compile time. The buffer must hold exactly `NSamples * NFeatures`
// values: a shorter one would be read past its end, a longer one silently cut.
template <std::size_t NSamples, std::size_t NFeatures, std::ranges::contiguous_range Range>
    requires                       feature_value<std::remove_reference_t<std::ranges::range_reference_t<Range>>> &&
    (NFeatures > 0) constexpr auto make_samples_view(Range&& values) {
    using T = std::remove_reference_t<std::ranges::range_reference_t<Range>>;

    if (static_cast<std::size_t>(std::ranges::size(values)) != NSamples * NFeatures) {
        throw std::invalid_argument("FFCL: the buffer of a fixed-size samples view must hold NSamples * NFeatures "
                                    "values.");
    }
    return SamplesView<T, NSamples, NFeatures>(std::ranges::data(values));
}

// ---------------------------------------------------------------------------------------------------------------
// Run-time feature count to compile-time feature count
// ---------------------------------------------------------------------------------------------------------------

// Calls `function.template operator()<N>()` with `N` the compile-time feature count to use: the view's
// own static extent when it has one, otherwise the run-time count when it is one of the unrolled kernels
// (2, 3, 4, 1, in the order the searches hit them), otherwise `dynamic_extent`.
//
// This is the one place a run-time feature count is turned into a compile-time one. The hot loops (a leaf
// scan, a base case of the dual-tree traversal, a grid's distance loops) call it once and then run with a
// fixed kernel, so a dataset whose feature count is only known at run time costs one comparison chain per
// loop instead of one per distance.
//
// The chain runs to 16 features because falling through to `dynamic_extent` is not a neutral fallback: the
// leaf scan's fast path needs a compile-time count to hoist the query into registers and to call the
// pointer kernel, so a 10-feature dataset used to pay a span construction and a second dispatch per
// candidate. Ten features cost seven comparisons here, once per leaf. Above 16 the run-time kernel is
// still the right trade.
template <std::size_t StaticNFeatures, typename Function>
constexpr decltype(auto) dispatch_n_features(std::size_t n_features, Function&& function) {
    if constexpr (StaticNFeatures != dynamic_extent) {
        return std::forward<Function>(function).template operator()<StaticNFeatures>();
    } else {
        if (n_features == 2) {
            return std::forward<Function>(function).template operator()<2>();
        }
        if (n_features == 3) {
            return std::forward<Function>(function).template operator()<3>();
        }
        if (n_features == 4) {
            return std::forward<Function>(function).template operator()<4>();
        }
        if (n_features == 1) {
            return std::forward<Function>(function).template operator()<1>();
        }
        if (n_features == 10) {
            return std::forward<Function>(function).template operator()<10>();
        }
        if (n_features == 5) {
            return std::forward<Function>(function).template operator()<5>();
        }
        if (n_features == 6) {
            return std::forward<Function>(function).template operator()<6>();
        }
        if (n_features == 7) {
            return std::forward<Function>(function).template operator()<7>();
        }
        if (n_features == 8) {
            return std::forward<Function>(function).template operator()<8>();
        }
        if (n_features == 9) {
            return std::forward<Function>(function).template operator()<9>();
        }
        if (n_features == 11) {
            return std::forward<Function>(function).template operator()<11>();
        }
        if (n_features == 12) {
            return std::forward<Function>(function).template operator()<12>();
        }
        if (n_features == 13) {
            return std::forward<Function>(function).template operator()<13>();
        }
        if (n_features == 14) {
            return std::forward<Function>(function).template operator()<14>();
        }
        if (n_features == 15) {
            return std::forward<Function>(function).template operator()<15>();
        }
        if (n_features == 16) {
            return std::forward<Function>(function).template operator()<16>();
        }
        return std::forward<Function>(function).template operator()<dynamic_extent>();
    }
}

}  // namespace ffcl
