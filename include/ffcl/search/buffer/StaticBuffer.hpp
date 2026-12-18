#pragma once

#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/common/math/statistics/Statistics.hpp"
#include "ffcl/datastruct/bounds/Ball.hpp"
#include "ffcl/datastruct/bounds/Box.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

namespace ffcl::search::buffer {

// A buffer's capacity when it has none: the k of the k-nearest-neighbours is "every candidate inside the
// bound". A capacity of zero is different: it keeps no candidate and prunes every subtree.
inline constexpr std::size_t kUnlimitedCapacity = std::numeric_limits<std::size_t>::max();

// What the base class needs to know about a derived buffer before the derived class is complete.
template <typename DerivedBuffer>
struct static_base_traits;

template <typename Bound, bool RanksBySquaredDistance, bool HoistsFeatureDispatch = true>
struct static_base_traits_defaults {
    using BoundType = Bound;

    // Whether the buffer ranks its candidates by the squared distance. The union-find buffer ranks by the mutual
    // reachability distance instead, which is already Euclidean.
    static constexpr bool kRanksBySquaredDistance = RanksBySquaredDistance;

    // Whether a leaf scan with a run-time feature count chooses the distance kernel once per leaf. With a
    // compile-time feature count there is nothing to choose.
    static constexpr bool kHoistsFeatureDispatch = HoistsFeatureDispatch;
};

// The shared part of every search buffer: the k best candidates found so far around a query `bound_`, and the
// leaf scan that feeds them. The derived buffer decides whether a candidate is offered (`update_impl`) and how a
// leaf is searched (`partial_search_impl`).
template <class DerivedBuffer>
class StaticBuffer {
  public:
    using BoundType = typename static_base_traits<DerivedBuffer>::BoundType;

    static_assert(datastruct::bounds::query_bound<BoundType>,
                  "StaticBuffer: the bound must satisfy datastruct::bounds::query_bound.");

    using IndexType    = std::size_t;
    using DistanceType = typename BoundType::ValueType;

    static_assert(feature_value<DistanceType>,
                  "StaticBuffer: the query's features (and so the distances) must be an arithmetic type other than "
                  "bool.");

    using IndicesType   = std::vector<IndexType>;
    using DistancesType = std::vector<DistanceType>;

    // the query's static feature count, or `dynamic_extent`
    static constexpr std::size_t kNFeatures = BoundType::kNFeatures;

    explicit StaticBuffer(BoundType bound, IndexType max_capacity = kUnlimitedCapacity)
      : bound_{bound}
      , closest_index_{0}
      , closest_distance_{datastruct::bounds::unreachable_distance<DistanceType>()}
      , buffer_index_of_furthest_index_{0}
      , furthest_distance_{datastruct::bounds::unreachable_distance<DistanceType>()}
      , furthest_ranking_{datastruct::bounds::unreachable_distance<DistanceType>()}
      , max_capacity_{max_capacity} {
        if (max_capacity_ != kUnlimitedCapacity) {
            indices_.reserve(max_capacity_);
            distances_.reserve(max_capacity_);
        }
    }

    // The query's features.
    constexpr auto centroid() const {
        return bound_.centroid();
    }

    const BoundType& bound() const {
        return bound_;
    }

    auto indices() const -> IndicesType {
        return indices_;
    }

    // The distances the buffer reports are always the metric's own, whatever it ranks the candidates by.
    auto distances() const -> DistancesType {
        auto distances = DistancesType{};
        distances.reserve(size());

        for (const auto& ranking : distances_) {
            distances.emplace_back(ranking_to_distance(ranking));
        }
        return distances;
    }

    const auto& indices_const_ref() const& {
        return indices_;
    }

    auto move_indices() && -> IndicesType {
        return std::move(indices_);
    }

    std::size_t size() const {
        return indices_.size();
    }

    std::size_t max_capacity() const {
        return max_capacity_;
    }

    std::size_t remaining_capacity() const {
        return max_capacity() - size();
    }

    bool has_capacity() const {
        return max_capacity_ != 0;
    }

    bool empty() const {
        return indices_.empty();
    }

    IndexType closest_index() const {
        return closest_index_;
    }

    DistanceType closest_distance() const {
        return closest_distance_;
    }

    IndexType furthest_index() const {
        return indices_[buffer_index_of_furthest_index_];
    }

    DistanceType furthest_distance() const {
        return furthest_distance_;
    }

    // A lower bound on the distance of any candidate the buffer could still accept. A full buffer whose furthest
    // candidate already sits at the floor cannot be improved, so the traversal stops there. Zero for a plain
    // k-nearest-neighbours buffer, the query's own core distance for the union-find buffer: mutual reachability
    // is never below it.
    DistanceType distance_floor() const {
        return DistanceType{};
    }

    // Whether a box can still hold a candidate that improves the buffer. A buffer with room left always can; a full
    // one compares the squared distance from the query to the closest point of the box against the squared bound
    // it ranks by. This is the box-to-point lower bound the single-tree traversal prunes a sibling subtree with.
    // It dominates the split-plane test, because the gap along the cut axis is one term of the sum and a node's
    // box is tight.
    //
    // Out of line on purpose: it is reached once per sibling test that survives the plane test, and inlined into the
    // recursive traversal its loop costs the 2- and 3-feature paths, which never call it, about 6% by register
    // pressure alone.
    template <typename Box>
#if defined(__GNUC__) || defined(__clang__)
    [[gnu::noinline]]
#endif
    bool can_improve(const Box& box) const {
        if (!has_capacity()) {
            return false;
        }
        // Not full: the ranking does not prune yet, and the furthest ranking is still the unreachable sentinel,
        // the type's largest value, whose square in the union-find comparison below overflows an integer type.
        // The traversal only asks a full buffer; this keeps a direct call defined.
        if (remaining_capacity()) {
            return true;
        }
        const auto squared_lower_bound = datastruct::bounds::squared_min_distance(centroid(), box);

        if constexpr (kRanksBySquaredDistance) {
            return squared_lower_bound < furthest_ranking_;

        } else {
            // the union-find buffer ranks by the mutual reachability distance, which is already Euclidean
            return squared_lower_bound < furthest_ranking_ * furthest_ranking_;
        }
    }

    // `ranking_candidate` is the value the buffer ranks by: the squared distance for the plain buffers, the
    // mutual reachability distance for the union-find one.
    void update(const IndexType& index_candidate, const DistanceType& ranking_candidate) {
        derived().update_impl(index_candidate, ranking_candidate);
    }

    template <typename OptionalType>
    void update(const IndexType&             index_candidate,
                const DistanceType&          ranking_candidate,
                std::optional<OptionalType>& optional_parameter) {
        derived().update_impl(index_candidate, ranking_candidate, optional_parameter);
    }

    // Offers the samples `indices` lists (a leaf of a tree over `samples`) to the buffer.
    template <indices_span Indices, samples_view Samples>
    void partial_search(const Indices& indices, const Samples& samples) {
        derived().partial_search_impl(indices, samples);
    }

    // The same, reporting through `optional_parameter` the value every accepted candidate agreed on (the
    // union-find buffer reports the leaf's component), or `std::nullopt`.
    template <indices_span Indices, samples_view Samples, typename OptionalType>
    void partial_search(const Indices&               indices,
                        const Samples&               samples,
                        std::optional<OptionalType>& optional_parameter) {
        derived().partial_search_impl(indices, samples, optional_parameter);
    }

  protected:
    static constexpr bool kRanksBySquaredDistance = static_base_traits<DerivedBuffer>::kRanksBySquaredDistance;

    static constexpr bool kHoistsFeatureDispatch = static_base_traits<DerivedBuffer>::kHoistsFeatureDispatch;

    auto derived() -> DerivedBuffer& {
        return static_cast<DerivedBuffer&>(*this);
    }

    static auto ranking_to_distance(const DistanceType& ranking) -> DistanceType {
        if constexpr (kRanksBySquaredDistance) {
            return common::math::heuristics::distance_from_squared(ranking);
        } else {
            return ranking;
        }
    }

    // Admission and insertion of one candidate. The square root is only taken for a candidate that is actually
    // kept, so a rejected candidate costs no square root.
    //
    // A capacity of zero is rejected by the same test as a full buffer: it has no room left and is empty, so
    // the first candidate never enters. Testing it here rather than in a separate `has_capacity()` branch keeps
    // the per-candidate path at the two loads it already made; the branch cost 7% on the 1-feature radius row.
    void try_update_static_buffers(const IndexType& index_candidate, const DistanceType& ranking_candidate) {
        // reject on the ranking value before the square root
        if (!remaining_capacity() && (empty() || !(ranking_candidate < furthest_ranking_))) {
            return;
        }
        insert_candidate(index_candidate, ranking_candidate, ranking_to_distance(ranking_candidate));
    }

    // The leaf scan every buffer shares: measure the squared distance from the query to each sample `indices`
    // lists and offer it to the derived buffer when the bound accepts it.
    //
    // The distance kernel is fixed for the whole scan. A compile-time feature count (of the samples view or of
    // the query) fixes it at compile time; otherwise, for the buffers that hoist the dispatch, the run-time count
    // is dispatched on once per leaf. Dispatching per candidate instead put a branch and a feature-count check in
    // the loop the searches spend most of their time in.
    //
    // Out of line on purpose: inlined into the recursive traversal, the unrolled kernel of every feature count
    // becomes part of the recursion's frame and the traversal spills the leaf's span pointers around each insert
    // call. On the 1-feature radius row that cost 1% of the row.
    template <indices_span Indices, samples_view Samples>
#if defined(__GNUC__) || defined(__clang__)
    [[gnu::noinline]]
#endif
    void scan_indices(const Indices& indices, const Samples& samples) {
        assert(bound_.n_features() == n_features(samples));

        constexpr auto kStaticNFeatures =
            static_n_features_v<Samples> != dynamic_extent ? static_n_features_v<Samples> : kNFeatures;

        if constexpr (kStaticNFeatures != dynamic_extent || kHoistsFeatureDispatch) {
            dispatch_n_features<kStaticNFeatures>(n_features(samples), [&]<std::size_t NFeatures>() {
                scan_indices_n<NFeatures>(indices, samples);
            });
        } else {
            scan_indices_n<dynamic_extent>(indices, samples);
        }
    }

    // One leaf scan with the feature count fixed to `NFeatures` (or the run-time count for `dynamic_extent`).
    template <std::size_t NFeatures, indices_span Indices, samples_view Samples>
    void scan_indices_n(const Indices& indices, const Samples& samples) {
        if (!has_capacity()) {
            return;
        }
        using SampleValueType = feature_type_t<Samples>;

        const std::size_t n_features_value = NFeatures != dynamic_extent ? NFeatures : n_features(samples);
        const auto*       data             = samples.data_handle();

        const auto sample_of = [&](std::size_t sample_index) {
            return std::span<const SampleValueType, NFeatures>(data + sample_index * n_features_value,
                                                               n_features_value);
        };
        if constexpr (NFeatures != dynamic_extent && kRanksBySquaredDistance &&
                      std::is_same_v<SampleValueType, DistanceType>) {
            // The query and the admission threshold live in registers for the whole leaf: the insert path stores
            // through pointers the compiler cannot tell apart from them, so it would reload both per candidate
            // otherwise.
            std::array<SampleValueType, NFeatures> query;
            const auto                             centroid = bound_.centroid();
            for (std::size_t feature_index = 0; feature_index < NFeatures; ++feature_index) {
                query[feature_index] = centroid[feature_index];
            }
            bool full      = !remaining_capacity();
            auto threshold = furthest_ranking_;

            // Floating point features take the unrolled kernel straight off the two pointers; the integral ones
            // keep the generic metric. The choice is made at compile time, so there is no branch in the loop.
            const auto squared_distance_of = [&](const std::size_t sample_index) {
                if constexpr (std::is_floating_point_v<SampleValueType>) {
                    return common::math::heuristics::squared_euclidean_distance_n<NFeatures>(
                        data + sample_index * n_features_value,
                        query.data());
                } else {
                    return common::math::heuristics::squared_auto_distance(sample_of(sample_index), query);
                }
            };

            for (const auto index : indices) {
                const auto squared_candidate_distance = squared_distance_of(static_cast<std::size_t>(index));

                if (full && !(squared_candidate_distance < threshold)) {
                    continue;
                }
                if (bound_.is_within_squared_bounds(squared_candidate_distance)) {
                    derived().update_impl(static_cast<IndexType>(index), squared_candidate_distance);
                    full      = !remaining_capacity();
                    threshold = furthest_ranking_;
                }
            }
            return;
        }
        for (const auto index : indices) {
            const auto squared_candidate_distance =
                bound_.squared_distance_to_centroid(sample_of(static_cast<std::size_t>(index)));

            if constexpr (kRanksBySquaredDistance) {
                if (!(remaining_capacity() || squared_candidate_distance < furthest_ranking_)) {
                    continue;
                }
            }
            if (bound_.is_within_squared_bounds(squared_candidate_distance)) {
                derived().update_impl(static_cast<IndexType>(index), squared_candidate_distance);
            }
        }
    }

    // The same scan, remembering the first accepted candidate's optional value and giving up on it as soon as a
    // later candidate differs. The two buffers that carry a per-node cache use this.
    template <indices_span Indices, samples_view Samples, typename OptionalType>
    void scan_indices(const Indices& indices, const Samples& samples, std::optional<OptionalType>& shared_value) {
        shared_value = std::nullopt;

        bool first = true;
        for (const auto index : indices) {
            const auto squared_candidate_distance =
                bound_.squared_distance_to_centroid(row(samples, static_cast<std::size_t>(index)));

            if (!bound_.is_within_squared_bounds(squared_candidate_distance)) {
                first = false;
                continue;
            }
            auto candidate_value = std::optional<OptionalType>{std::nullopt};

            derived().update_impl(static_cast<IndexType>(index), squared_candidate_distance, candidate_value);

            if (first) {
                shared_value = candidate_value;

            } else if (candidate_value != shared_value) {
                // the candidates do not agree, so the node has no single value
                shared_value = std::nullopt;
            }
            first = false;
        }
    }

  private:
    // `try_update_static_buffers` has already rejected a buffer with no capacity, so this keeps whatever it is
    // given.
    void insert_candidate(const IndexType&    index_candidate,
                          const DistanceType& ranking_candidate,
                          const DistanceType& distance_candidate) {
        // the first candidate is always kept
        if (!size()) {
            closest_index_    = index_candidate;
            closest_distance_ = distance_candidate;
            // buffer_index_of_furthest_index_ stays 0
            furthest_distance_ = distance_candidate;
            furthest_ranking_  = ranking_candidate;

            indices_.emplace_back(index_candidate);
            distances_.emplace_back(ranking_candidate);
        }
        // below the capacity every candidate is kept
        else if (remaining_capacity()) {
            if (distance_candidate < closest_distance()) {
                closest_index_    = index_candidate;
                closest_distance_ = distance_candidate;
            }
            // a candidate ranked after the current furthest one becomes the new furthest
            if (ranking_candidate > furthest_ranking_) {
                buffer_index_of_furthest_index_ = indices_.size();
                furthest_distance_              = distance_candidate;
                furthest_ranking_               = ranking_candidate;
            }
            indices_.emplace_back(index_candidate);
            distances_.emplace_back(ranking_candidate);
        }
        // at capacity, a candidate ranked before the furthest one replaces it
        else if (ranking_candidate < furthest_ranking_) {
            // Fast path for the single-candidate buffers (the common Boruvka case): the closest and the furthest
            // candidate are the same element, so no rescan of the buffer is needed.
            if (max_capacity_ == 1) {
                closest_index_                  = index_candidate;
                closest_distance_               = distance_candidate;
                furthest_distance_              = distance_candidate;
                furthest_ranking_               = ranking_candidate;
                buffer_index_of_furthest_index_ = 0;
                indices_[0]                     = index_candidate;
                distances_[0]                   = ranking_candidate;
                return;
            }
            if (distance_candidate < closest_distance()) {
                closest_index_    = index_candidate;
                closest_distance_ = distance_candidate;
            }
            indices_[buffer_index_of_furthest_index_]   = index_candidate;
            distances_[buffer_index_of_furthest_index_] = ranking_candidate;
            // the new furthest candidate
            std::tie(buffer_index_of_furthest_index_, furthest_ranking_) =
                common::math::statistics::get_max_index_value_pair(distances_);
            furthest_distance_ = ranking_to_distance(furthest_ranking_);
        }
    }

  protected:
    BoundType bound_;

    IndicesType indices_;
    // The value the candidates are ranked by, parallel to `indices_`. For the plain buffers it is the squared
    // distance; the union-find buffer ranks by the mutual reachability distance instead.
    DistancesType distances_;

    IndexType    closest_index_;
    DistanceType closest_distance_;

    IndexType    buffer_index_of_furthest_index_;
    DistanceType furthest_distance_;
    DistanceType furthest_ranking_;

    IndexType max_capacity_;
};

// Buffers sorted by decreasing size, then by increasing furthest distance. The iterator version tied
// temporaries with `std::tie` and did not compile.
struct StaticBufferLessComparator {
    template <typename Buffer1, typename Buffer2>
    bool operator()(const Buffer1& buffer1, const Buffer2& buffer2) const {
        return std::make_tuple(buffer2.size(), buffer1.furthest_distance()) <
               std::make_tuple(buffer1.size(), buffer2.furthest_distance());
    }
};

}  // namespace ffcl::search::buffer
