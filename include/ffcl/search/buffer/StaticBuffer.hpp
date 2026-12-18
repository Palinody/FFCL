#pragma once

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/math/statistics/Statistics.hpp"

#include "ffcl/datastruct/bounds/BoxDistances.hpp"
#include "ffcl/datastruct/bounds/StaticBoundWithCentroid.hpp"

#include "ffcl/datastruct/bounds/UnboundedBall.hpp"  // default bound

#include "ffcl/datastruct/vector/SmallVector.hpp"

#include <cstddef>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

namespace ffcl::search::buffer {

// Number of results a buffer holds inside itself before it spills to the heap. A k-nearest-neighbours
// query with k up to this value therefore never allocates.
inline constexpr std::size_t kInlineBufferCapacity = 16;

// https://stackoverflow.com/questions/6006614/c-static-polymorphism-crtp-and-using-typedefs-from-derived-classes
template <typename DerivedBuffer>
struct static_base_traits;

// What every buffer's traits have in common: the index and distance types, the two small vectors, the
// ranking convention and the four forwarders the base calls through the CRTP. A buffer whose traits differ
// in nothing but its type arguments therefore only has to name itself.
template <typename DerivedBuffer,
          typename Bound,
          typename DistancesIterator,
          bool RanksBySquaredDistance,
          bool HoistsFeatureDispatch = true>
struct static_base_traits_defaults {
    using BoundType = Bound;

    using IndexType    = std::size_t;
    using DistanceType = typename std::iterator_traits<DistancesIterator>::value_type;

    using IndicesType   = datastruct::SmallVector<IndexType, kInlineBufferCapacity>;
    using DistancesType = datastruct::SmallVector<DistanceType, kInlineBufferCapacity>;

    using IndicesIteratorType   = typename IndicesType::iterator;
    using DistancesIteratorType = DistancesIterator;

    // Whether the buffer ranks its candidates by the squared distance.
    static constexpr bool kRanksBySquaredDistance = RanksBySquaredDistance;

    // Whether the leaf scan dispatches on the feature count once per leaf instead of once per candidate.
    // That is faster for a buffer whose admission is a couple of comparisons, because the unrolled
    // distance then sits in the loop. For a buffer with a large admission step it is slower: the scan is
    // instantiated once per supported dimension and the loop bodies no longer fit the instruction cache.
    static constexpr bool kHoistsFeatureDispatch = HoistsFeatureDispatch;

    static constexpr void call_update(DerivedBuffer*      buffer,
                                      const IndexType&    index_candidate,
                                      const DistanceType& ranking_candidate) {
        buffer->update_impl(index_candidate, ranking_candidate);
    }

    template <typename OtherIndicesIterator, typename OtherSamplesIterator>
    static constexpr void call_partial_search(DerivedBuffer*              buffer,
                                              const OtherIndicesIterator& indices_range_first,
                                              const OtherIndicesIterator& indices_range_last,
                                              const OtherSamplesIterator& samples_range_first,
                                              const OtherSamplesIterator& samples_range_last,
                                              std::size_t                 n_features) {
        buffer->partial_search_impl(indices_range_first,
                                    indices_range_last,
                                    samples_range_first,
                                    samples_range_last,
                                    n_features);
    }

    template <typename OptionalType>
    static constexpr void call_update(DerivedBuffer*               buffer,
                                      const IndexType&             index_candidate,
                                      const DistanceType&          ranking_candidate,
                                      std::optional<OptionalType>& optional_parameter) {
        buffer->update_impl(index_candidate, ranking_candidate, optional_parameter);
    }

    template <typename OtherIndicesIterator, typename OtherSamplesIterator, typename OptionalType>
    static constexpr void call_partial_search(DerivedBuffer*               buffer,
                                              const OtherIndicesIterator&  indices_range_first,
                                              const OtherIndicesIterator&  indices_range_last,
                                              const OtherSamplesIterator&  samples_range_first,
                                              const OtherSamplesIterator&  samples_range_last,
                                              std::size_t                  n_features,
                                              std::optional<OptionalType>& optional_parameter) {
        buffer->partial_search_impl(indices_range_first,
                                    indices_range_last,
                                    samples_range_first,
                                    samples_range_last,
                                    n_features,
                                    optional_parameter);
    }
};

template <class DerivedBuffer>
class StaticBuffer {
  public:
    using BoundType = typename static_base_traits<DerivedBuffer>::BoundType;

    static_assert(common::is_crtp_of<BoundType, datastruct::bounds::StaticBoundWithCentroid>::value,
                  "BoundType does not inherit from datastruct::bounds::StaticBoundWithCentroid<Derived>");

    using IndexType    = typename static_base_traits<DerivedBuffer>::IndexType;
    using DistanceType = typename static_base_traits<DerivedBuffer>::DistanceType;

    static_assert(std::is_trivial_v<IndexType>, "IndexType must be trivial.");
    static_assert(std::is_trivial_v<DistanceType>, "DistanceType must be trivial.");

    using IndicesType   = typename static_base_traits<DerivedBuffer>::IndicesType;
    using DistancesType = typename static_base_traits<DerivedBuffer>::DistancesType;

    using IndicesIteratorType   = typename static_base_traits<DerivedBuffer>::IndicesIteratorType;
    using DistancesIteratorType = typename static_base_traits<DerivedBuffer>::DistancesIteratorType;

    static_assert(common::is_iterator<IndicesIteratorType>::value, "IndicesIteratorType is not an iterator");
    static_assert(common::is_iterator<DistancesIteratorType>::value, "DistancesIteratorType is not an iterator");

    explicit StaticBuffer(BoundType&& bound, const IndexType& max_capacity = common::infinity<IndexType>())
      : bound_{std::forward<BoundType>(bound)}
      , indices_{}
      , distances_{}
      , closest_index_{0}
      , closest_distance_{common::infinity<DistanceType>()}
      , buffer_index_of_furthest_index_{0}
      , furthest_distance_{common::infinity<DistanceType>()}
      , furthest_ranking_{common::infinity<DistanceType>()}
      , max_capacity_{max_capacity} {
        // A capacity-bounded buffer (kNN) knows its final size up front. Up to `kInlineBufferCapacity`
        // results the small vectors hold it in place, so the reserve only matters for a larger k. An
        // unbounded buffer (radius search) has no size to reserve for: its sentinel capacity is the
        // index type's infinity, which is its largest value.
        if (max_capacity_ != common::infinity<IndexType>()) {
            indices_.reserve(max_capacity_);
            distances_.reserve(max_capacity_);
        }
    }

    constexpr auto centroid_begin() const {
        return bound_.centroid_begin();
    }

    const BoundType& bound() const {
        return bound_;
    }

    constexpr auto centroid_end() const {
        return bound_.centroid_end();
    }

    auto indices() const {
        return indices_;
    }

    // The distances the buffer reports are always Euclidean, whatever it ranks the candidates by.
    auto distances() const {
        auto distances = std::vector<DistanceType>{};
        distances.reserve(size());

        for (const auto& ranking : distances_) {
            distances.emplace_back(ranking_to_distance(ranking));
        }
        return distances;
    }

    const auto& indices_const_ref() const& {
        return indices_;
    }

    auto&& move_indices() && {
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

    DistanceType furthest_distance(const IndexType& feature_index) const {
        common::ignore_parameters(feature_index);
        return furthest_distance();
    }

    // A lower bound on the distance of any candidate the buffer could still accept. A full buffer whose
    // furthest candidate already sits at the floor cannot be improved, so the traversal stops there.
    // Zero for a plain k-nearest-neighbours buffer, the query's own core distance for the union-find
    // buffer: mutual reachability is never below it.
    DistanceType distance_floor() const {
        return DistanceType{};
    }

    // Whether a box can still hold a candidate that improves the buffer. A buffer with room left always can; a
    // full one compares the squared distance from the query's centroid to the closest point of the box against
    // the squared bound it ranks by. This is the box-to-point lower bound the single-tree traversal prunes a
    // sibling subtree with. It dominates the split-plane test, because the gap along the cut axis is one term
    // of the sum and a node's box is tight.
    //
    // Out of line on purpose: it is reached once per sibling test that survives the plane test, and
    // inlined into the recursive traversal its loop costs the 2- and 3-feature paths, which never call
    // it, about 6% by register pressure alone.
    template <typename Box>
#if defined(__GNUC__) || defined(__clang__)
    [[gnu::noinline]]
#endif
    bool can_improve(const Box& box) const {
        // a capacity of zero keeps nothing, so no box can improve it
        if (empty() && !remaining_capacity()) {
            return false;
        }
        // Not full: the ranking does not prune yet, and the furthest ranking is still the unreachable sentinel,
        // the type's largest value, whose square in the union-find comparison below overflows an integer type.
        // The traversal only asks a full buffer; this keeps a direct call defined.
        if (remaining_capacity()) {
            return true;
        }
        const auto squared_lower_bound =
            datastruct::bounds::box_squared_min_distance(centroid_begin(), centroid_end(), box);

        if constexpr (kRanksBySquaredDistance) {
            return squared_lower_bound < furthest_ranking_;

        } else {
            // the union-find buffer ranks by the mutual reachability distance, which is already Euclidean
            return squared_lower_bound < furthest_ranking_ * furthest_ranking_;
        }
    }

    // `ranking_candidate` is the value the buffer ranks by: the squared distance for the plain buffers,
    // the mutual reachability distance for the union-find one.
    void update(const IndexType& index_candidate, const DistanceType& ranking_candidate) {
        static_base_traits<DerivedBuffer>::call_update(static_cast<DerivedBuffer*>(this),
                                                       index_candidate,
                                                       ranking_candidate);
    }

    template <typename OtherIndicesIterator, typename OtherSamplesIterator>
    void partial_search(const OtherIndicesIterator& indices_range_first,
                        const OtherIndicesIterator& indices_range_last,
                        const OtherSamplesIterator& samples_range_first,
                        const OtherSamplesIterator& samples_range_last,
                        std::size_t                 n_features) {
        static_base_traits<DerivedBuffer>::call_partial_search(static_cast<DerivedBuffer*>(this),
                                                               indices_range_first,
                                                               indices_range_last,
                                                               samples_range_first,
                                                               samples_range_last,
                                                               n_features);
    }

    template <typename OptionalType>
    void update(const IndexType&             index_candidate,
                const DistanceType&          ranking_candidate,
                std::optional<OptionalType>& optional_parameter) {
        static_base_traits<DerivedBuffer>::call_update(static_cast<DerivedBuffer*>(this),
                                                       index_candidate,
                                                       ranking_candidate,
                                                       optional_parameter);
    }

    template <typename OtherIndicesIterator, typename OtherSamplesIterator, typename OptionalType>
    void partial_search(const OtherIndicesIterator&  indices_range_first,
                        const OtherIndicesIterator&  indices_range_last,
                        const OtherSamplesIterator&  samples_range_first,
                        const OtherSamplesIterator&  samples_range_last,
                        std::size_t                  n_features,
                        std::optional<OptionalType>& optional_parameter) {
        static_base_traits<DerivedBuffer>::call_partial_search(static_cast<DerivedBuffer*>(this),
                                                               indices_range_first,
                                                               indices_range_last,
                                                               samples_range_first,
                                                               samples_range_last,
                                                               n_features,
                                                               optional_parameter);
    }

  protected:
    // Whether the buffer ranks its candidates by the squared distance. The union-find buffer ranks by
    // the mutual reachability distance instead, which is already Euclidean.
    static constexpr bool kRanksBySquaredDistance = static_base_traits<DerivedBuffer>::kRanksBySquaredDistance;

    static constexpr bool kHoistsFeatureDispatch = static_base_traits<DerivedBuffer>::kHoistsFeatureDispatch;

    static auto ranking_to_distance(const DistanceType& ranking) -> DistanceType {
        if constexpr (kRanksBySquaredDistance) {
            return common::math::heuristics::distance_from_squared(ranking);
        } else {
            return ranking;
        }
    }

    // Admission and insertion of one candidate, ranked by its squared distance. The square root is only
    // taken for a candidate that is actually kept, so a rejected candidate costs no square root.
    void try_update_static_buffers(const IndexType& index_candidate, const DistanceType& ranking_candidate) {
        // reject on the ranking value before the square root. A full buffer that is also empty has a
        // capacity of zero (k = 0) and keeps nothing.
        if (!remaining_capacity() && (empty() || !(ranking_candidate < furthest_ranking_))) {
            return;
        }
        insert_candidate(index_candidate, ranking_candidate, ranking_to_distance(ranking_candidate));
    }

    // The leaf scan every buffer shares: measure the squared distance from the query to each index of the
    // range and offer it to the derived buffer when the bound accepts it.
    //
    // The feature count is fixed for the whole scan, so it is dispatched on once here and the inner loop
    // then calls the unrolled distance of that dimension. Dispatching per candidate instead put a jump
    // table and a feature-count check in the loop the searches spend most of their time in.
    //
    // The chain runs to 16 features because falling through to the run-time kernel is not a neutral
    // fallback: the fast path needs a compile-time count to hoist the query into registers and to call
    // the pointer kernel, so a 10-feature dataset used to pay a second dispatch and a run-time loop per
    // candidate. Ten features cost six comparisons here, once per leaf. Above 16 the run-time kernel is
    // still the right trade.
    template <typename OtherIndicesIterator, typename OtherSamplesIterator>
    void scan_indices(const OtherIndicesIterator& indices_range_first,
                      const OtherIndicesIterator& indices_range_last,
                      const OtherSamplesIterator& samples_range_first,
                      std::size_t                 n_features) {
        assert(bound_.n_features() == n_features);

        if constexpr (kHoistsFeatureDispatch) {
            // A comparison chain, not a `switch`: with seventeen cases the switch compiles to a jump
            // table, and the indirect jump in the per-leaf path measured 4 to 5% slower on the 2-D
            // dual-tree rows than the two predictable comparisons the common cases need. The cases
            // are ordered by how often the searches hit them.
            if (n_features == 2) {
                return scan_indices_n<2>(indices_range_first, indices_range_last, samples_range_first, n_features);
            }
            if (n_features == 3) {
                return scan_indices_n<3>(indices_range_first, indices_range_last, samples_range_first, n_features);
            }
            if (n_features == 1) {
                return scan_indices_n<1>(indices_range_first, indices_range_last, samples_range_first, n_features);
            }
            if (n_features == 4) {
                return scan_indices_n<4>(indices_range_first, indices_range_last, samples_range_first, n_features);
            }
            if (n_features == 10) {
                return scan_indices_n<10>(indices_range_first, indices_range_last, samples_range_first, n_features);
            }
            if (n_features == 5) {
                return scan_indices_n<5>(indices_range_first, indices_range_last, samples_range_first, n_features);
            }
            if (n_features == 6) {
                return scan_indices_n<6>(indices_range_first, indices_range_last, samples_range_first, n_features);
            }
            if (n_features == 7) {
                return scan_indices_n<7>(indices_range_first, indices_range_last, samples_range_first, n_features);
            }
            if (n_features == 8) {
                return scan_indices_n<8>(indices_range_first, indices_range_last, samples_range_first, n_features);
            }
            if (n_features == 9) {
                return scan_indices_n<9>(indices_range_first, indices_range_last, samples_range_first, n_features);
            }
            if (n_features == 11) {
                return scan_indices_n<11>(indices_range_first, indices_range_last, samples_range_first, n_features);
            }
            if (n_features == 12) {
                return scan_indices_n<12>(indices_range_first, indices_range_last, samples_range_first, n_features);
            }
            if (n_features == 13) {
                return scan_indices_n<13>(indices_range_first, indices_range_last, samples_range_first, n_features);
            }
            if (n_features == 14) {
                return scan_indices_n<14>(indices_range_first, indices_range_last, samples_range_first, n_features);
            }
            if (n_features == 15) {
                return scan_indices_n<15>(indices_range_first, indices_range_last, samples_range_first, n_features);
            }
            if (n_features == 16) {
                return scan_indices_n<16>(indices_range_first, indices_range_last, samples_range_first, n_features);
            }
        }
        scan_indices_n<0>(indices_range_first, indices_range_last, samples_range_first, n_features);
    }

    // One leaf scan with the feature count fixed to `NFeatures` (zero: the run-time `n_features`).
    //
    // The query point and the admission threshold are hoisted out of the loop. The insertion writes
    // members of this same object, so the compiler cannot tell them apart from the query point and would
    // reload both for every candidate; the threshold is refreshed only after a candidate was offered.
    template <std::size_t NFeatures, typename OtherIndicesIterator, typename OtherSamplesIterator>
    void scan_indices_n(const OtherIndicesIterator& indices_range_first,
                        const OtherIndicesIterator& indices_range_last,
                        const OtherSamplesIterator& samples_range_first,
                        std::size_t                 n_features) {
        const auto centroid_first = bound_.centroid_begin();
        auto       threshold      = squared_admission_threshold();

        for (auto index_it = indices_range_first; index_it != indices_range_last; ++index_it) {
            const auto sample_first = samples_range_first + static_cast<std::ptrdiff_t>(*index_it * n_features);

            const auto squared_candidate_distance =
                bound_.template squared_distance_to_centroid_n<NFeatures>(sample_first, centroid_first);

            // A candidate that cannot enter a full buffer is rejected here, before the buffer is called.
            if (!(squared_candidate_distance < threshold)) {
                continue;
            }
            if (!bound_.is_within_squared_bounds(squared_candidate_distance)) {
                continue;
            }
            static_cast<DerivedBuffer*>(this)->update_impl(*index_it, squared_candidate_distance);

            threshold = squared_admission_threshold();
        }
    }

    // The largest squared distance a candidate may have and still enter the buffer, infinite while there
    // is room. Only a buffer that ranks by the squared distance can be pre-filtered on it: one that ranks
    // by a distance keeps its own admission test, which the scan cannot replace without a square root per
    // candidate.
    auto squared_admission_threshold() const -> DistanceType {
        // `common::infinity` is zero for integral types, which is the sentinel for an unbounded capacity
        // elsewhere; here the largest representable value is the one that accepts everything.
        static constexpr auto kNoThreshold = std::numeric_limits<DistanceType>::max();

        if constexpr (kRanksBySquaredDistance) {
            if (!size() || remaining_capacity()) {
                return kNoThreshold;
            }
            return furthest_ranking_;
        } else {
            return kNoThreshold;
        }
    }

    // The same scan, remembering the first accepted candidate's optional value and giving up on it as soon
    // as a later candidate differs. The two buffers that carry a per-node cache use this.
    template <typename OtherIndicesIterator, typename OtherSamplesIterator, typename OptionalType>
    void scan_indices(const OtherIndicesIterator&  indices_range_first,
                      const OtherIndicesIterator&  indices_range_last,
                      const OtherSamplesIterator&  samples_range_first,
                      std::size_t                  n_features,
                      std::optional<OptionalType>& shared_value) {
        shared_value = std::nullopt;

        for (auto index_it = indices_range_first; index_it != indices_range_last; ++index_it) {
            const auto squared_candidate_distance = bound_.squared_distance_to_centroid(
                samples_range_first + static_cast<std::ptrdiff_t>(*index_it * n_features),
                samples_range_first + static_cast<std::ptrdiff_t>((*index_it + 1) * n_features));

            if (!bound_.is_within_squared_bounds(squared_candidate_distance)) {
                continue;
            }
            auto candidate_value = std::optional<OptionalType>{std::nullopt};

            static_cast<DerivedBuffer*>(this)->update_impl(*index_it, squared_candidate_distance, candidate_value);

            if (index_it == indices_range_first) {
                shared_value = candidate_value;

            } else if (candidate_value != shared_value) {
                // the candidates do not agree, so the node has no single value
                shared_value = std::nullopt;
            }
        }
    }

  private:
    void insert_candidate(const IndexType&    index_candidate,
                          const DistanceType& ranking_candidate,
                          const DistanceType& distance_candidate) {
        // update by default if it's being updated for the first time
        if (!size()) {
            closest_index_    = index_candidate;
            closest_distance_ = distance_candidate;
            // buffer_index_of_furthest_index_ stays 0 (default initialized)
            furthest_distance_ = distance_candidate;
            furthest_ranking_  = ranking_candidate;

            indices_.emplace_back(index_candidate);
            distances_.emplace_back(ranking_candidate);
        }
        // always populate if the max capacity isnt reached
        else if (remaining_capacity()) {
            if (distance_candidate < closest_distance()) {
                closest_index_    = index_candidate;
                closest_distance_ = distance_candidate;
            }
            // if the candidate ranks after the current furthest one, it becomes the new furthest
            if (ranking_candidate > furthest_ranking_) {
                buffer_index_of_furthest_index_ = indices_.size();
                furthest_distance_              = distance_candidate;
                furthest_ranking_               = ranking_candidate;
            }
            indices_.emplace_back(index_candidate);
            distances_.emplace_back(ranking_candidate);
        }
        // populate if the max capacity is reached and the candidate ranks before the furthest one
        else if (ranking_candidate < furthest_ranking_) {
            // Fast path for the single-candidate buffers (the common Boruvka case): the closest and the
            // furthest candidate are the same element, so no rescan of the buffer is needed.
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
            // If distance_candidate is lesser than furthest_distance, it could as well be lesser than the closest one.
            if (distance_candidate < closest_distance()) {
                closest_index_    = index_candidate;
                closest_distance_ = distance_candidate;
            }
            // replace the previous greatest distance now that the vectors overflow the max capacity
            indices_[buffer_index_of_furthest_index_]   = index_candidate;
            distances_[buffer_index_of_furthest_index_] = ranking_candidate;
            // find the new furthest neighbor and update the cache accordingly
            std::tie(buffer_index_of_furthest_index_, furthest_ranking_) =
                common::math::statistics::get_max_index_value_pair(distances_.begin(), distances_.end());
            furthest_distance_ = ranking_to_distance(furthest_ranking_);
        }
    }

  protected:
    BoundType bound_;

    IndicesType indices_;
    // The value the candidates are ranked by, parallel to `indices_`. For the plain buffers it is the
    // squared distance; the union-find buffer ranks by the mutual reachability distance instead.
    DistancesType distances_;

    IndexType    closest_index_;
    DistanceType closest_distance_;

    IndexType    buffer_index_of_furthest_index_;
    DistanceType furthest_distance_;
    DistanceType furthest_ranking_;

    IndexType max_capacity_;
};

struct StaticBufferLessComparator {
    template <typename Buffer1, typename Buffer2>
    bool operator()(const Buffer1& buffer1, const Buffer2& buffer2) const {
        static_assert(common::is_crtp_of<Buffer1, StaticBuffer>::value,
                      "Provided a Buffer that does not inherit from ffcl::search::buffer::StaticBuffer<Derived>");

        static_assert(common::is_crtp_of<Buffer2, StaticBuffer>::value,
                      "Provided a Buffer that does not inherit from ffcl::search::buffer::StaticBuffer<Derived>");

        // Ensures that buffers are sorted by decreasing sizes. If 2 buffers have the same size,
        // sort by increasing furthest_distance.
        return std::tie(buffer2.size(), buffer1.furthest_distance()) <
               std::tie(buffer1.size(), buffer2.furthest_distance());
    }
};

}  // namespace ffcl::search::buffer
