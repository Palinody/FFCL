#pragma once

#include "ffcl/common/IteratorRange.hpp"
#include "ffcl/common/Utils.hpp"

#include "ffcl/search/buffer/StaticBuffer.hpp"

#include "ffcl/datastruct/bounds/AABBSegmentsView.hpp"
#include "ffcl/datastruct/bounds/BoxDistances.hpp"
#include "ffcl/datastruct/bounds/segment/StaticSegment.hpp"

#include <algorithm>
#include <cstddef>  // std::ptrdiff_t
#include <memory>
#include <utility>

#include "ffcl/common/RapidJson.hpp"

namespace ffcl::datastruct {

// One node of a KD-tree.
//
// The tree owns every node in one vector and links them with raw pointers, so a node is walked through
// thousands of times per query and has to stay small. Its box is not stored here: the tree keeps all
// boxes in one flat array of segments and the node only holds a 16-byte view into it.
template <typename IndicesIterator, typename Segment>
struct KDNodeView {
    using IndicesIteratorType = IndicesIterator;

    static_assert(common::is_iterator<IndicesIteratorType>::value, "IndicesIteratorType is not an iterator");

    using IndexType = typename std::iterator_traits<IndicesIterator>::value_type;

    static_assert(std::is_trivial_v<IndexType>, "IndexType must be trivial.");
    static_assert(common::is_crtp_of<Segment, bounds::segment::StaticSegment>::value,
                  "Provided a Segment that does not inherit from segment::StaticSegment<Derived>");

    using SegmentType = Segment;
    using DataType    = typename SegmentType::ValueType;

    static_assert(std::is_trivial_v<DataType>, "DataType must be trivial.");

    using NodeType  = KDNodeView<IndicesIterator, Segment>;
    using NodePtr   = NodeType*;
    using BoundType = bounds::AABBSegmentsView<SegmentType>;

    using IndicesRangeType = common::IteratorRange<IndicesIterator>;
    // kept for the callers that still spell the type out
    using IteratorPairType = IndicesRangeType;

    KDNodeView(const IndicesRangeType& indices_range,
               std::ptrdiff_t          cut_axis_feature_index,
               const DataType&         cut_value,
               const BoundType&        bound);

    KDNodeView(const KDNodeView&) = delete;
    // Only needed so that the tree can keep its nodes in a vector; with the array reserved to its final
    // size no node is ever actually moved, so the raw links never have to be fixed up.
    KDNodeView(KDNodeView&&) noexcept = default;

    constexpr auto begin() const;

    constexpr auto end() const;

    auto diameter() const -> DataType;

    bool is_empty() const;

    std::size_t n_samples() const;

    bool is_leaf() const;

    void set_pivot_index(std::size_t pivot_index) {
        pivot_index_ = pivot_index;
    }

    std::size_t pivot_index() const {
        return pivot_index_;
    }

    void set_node_id(std::size_t node_id) {
        node_id_ = node_id;
    }

    std::size_t node_id() const {
        return node_id_;
    }

    bool has_parent() const;

    bool has_children() const;

    template <typename QueryBuffer>
    auto select_sibling_node(const QueryBuffer& query_buffer) const
        -> std::enable_if_t<common::is_crtp_of<QueryBuffer, search::buffer::StaticBuffer>::value, NodePtr>;

    // Whether a query bound reaches into a node's bounding box. The boxes the tree stores contain
    // every sample of their subtree, so a box that misses the bound cannot contribute a sample.
    template <typename QueryBuffer>
    static bool reaches_bound(const KDNodeView& node, const QueryBuffer& query_buffer);

    template <typename QuerySamplesIterator>
    auto select_closest_child(const QuerySamplesIterator& query_features_range_first,
                              const QuerySamplesIterator& query_features_range_last) const -> NodePtr;

    template <typename ReferenceSamplesIterator>
    void serialize(rapidjson::Writer<rapidjson::StringBuffer>& writer,
                   const ReferenceSamplesIterator&             reference_samples_range_first,
                   const ReferenceSamplesIterator&             reference_samples_range_last,
                   std::size_t                                 reference_n_features) const;

    // A pair of iterators representing a window in the index array, referring to samples in the dataset.
    // This window is the set of samples *owned* by the node: the whole bucket for a leaf, and empty for an
    // internal node (its pivot sample also lives in a leaf, see `pivot_index_`).
    IndicesRangeType indices_range_;
    // Sample index of the pivot of an internal node. It is kept for serialisation only: the queries are
    // routed against `cut_value_`.
    std::size_t pivot_index_;
    // Dense identifier of the node in its tree (pre-order). It lets the search buffers keep their per-node
    // caches in flat vectors instead of hash maps keyed by node pointer.
    std::size_t node_id_;
    // Cached AABB diagonal length. `diameter()` is called for every node combination of the dual-tree
    // traversal, so it must not be recomputed from the segments each time.
    DataType diameter_;
    // Coordinate of the pivot along the cut axis. Routing a query against this value instead of reading
    // the pivot sample keeps the pivot's features out of the query's cache footprint.
    DataType cut_value_;
    // The index of the feature dimension selected for cutting the dataset at this node. -1 means no cut (leaf node)
    std::ptrdiff_t cut_axis_feature_index_;
    // The node's box, a window into the tree's flat segment array.
    BoundType bound_;
    // A child node representing the left partition of the dataset concerning the chosen cut dimension.
    // This child node may be empty if no further partitioning occurs.
    NodePtr left_{nullptr};
    // A child node representing the right partition of the dataset concerning the chosen cut dimension.
    // This child node may be empty if no further partitioning occurs.
    NodePtr right_{nullptr};
    // The unique parent node, nullptr at the root. Ownership flows downward only, through the children.
    NodePtr parent_{nullptr};

  private:
    bool is_left_child() const;

    bool is_right_child() const;
};

template <typename IndicesIterator, typename Segment>
KDNodeView<IndicesIterator, Segment>::KDNodeView(const IndicesRangeType& indices_range,
                                                 std::ptrdiff_t          cut_axis_feature_index,
                                                 const DataType&         cut_value,
                                                 const BoundType&        bound)
  : indices_range_{indices_range}
  , pivot_index_{0}
  , node_id_{0}
  , diameter_{bound.diameter()}
  , cut_value_{cut_value}
  , cut_axis_feature_index_{cut_axis_feature_index}
  , bound_{bound} {}

template <typename IndicesIterator, typename Segment>
constexpr auto KDNodeView<IndicesIterator, Segment>::begin() const {
    return indices_range_.first();
}

template <typename IndicesIterator, typename Segment>
constexpr auto KDNodeView<IndicesIterator, Segment>::end() const {
    return indices_range_.last();
}

template <typename IndicesIterator, typename Segment>
auto KDNodeView<IndicesIterator, Segment>::diameter() const -> DataType {
    return diameter_;
}

template <typename IndicesIterator, typename Segment>
bool KDNodeView<IndicesIterator, Segment>::is_empty() const {
    return n_samples() == static_cast<std::size_t>(0);
}

template <typename IndicesIterator, typename Segment>
std::size_t KDNodeView<IndicesIterator, Segment>::n_samples() const {
    return indices_range_.size();
}

template <typename IndicesIterator, typename Segment>
bool KDNodeView<IndicesIterator, Segment>::is_leaf() const {
    return !left_ && !right_;
}

template <typename IndicesIterator, typename Segment>
bool KDNodeView<IndicesIterator, Segment>::is_left_child() const {
    assert(has_parent());

    return this == parent_->left_;
}

template <typename IndicesIterator, typename Segment>
bool KDNodeView<IndicesIterator, Segment>::is_right_child() const {
    assert(has_parent());

    return this == parent_->right_;
}

template <typename IndicesIterator, typename Segment>
bool KDNodeView<IndicesIterator, Segment>::has_parent() const {
    return parent_ != nullptr;
}

template <typename IndicesIterator, typename Segment>
bool KDNodeView<IndicesIterator, Segment>::has_children() const {
    return left_ && right_;
}

template <typename IndicesIterator, typename Segment>
template <typename QueryBuffer>
auto KDNodeView<IndicesIterator, Segment>::select_sibling_node(const QueryBuffer& query_buffer) const
    -> std::enable_if_t<common::is_crtp_of<QueryBuffer, search::buffer::StaticBuffer>::value, NodePtr> {
    assert(has_parent());

    const auto parent_node = parent_;

    if (parent_node) {
        const bool is_left_child_ret = is_left_child();

        const auto sibling_node = is_left_child_ret ? parent_node->right_ : parent_node->left_;

        // the decision depends on the bound of the query, not on the box this node stores
        if constexpr (bounds::is_distance_bounded<typename QueryBuffer::BoundType>::value) {
            // A distance-bounded query wants every sample inside its bound, so the sibling has to be
            // visited whenever its box reaches into it. Neither test below can rule the sibling out
            // here: the buffer never fills up (a radius query has no k), and the distance of the
            // samples it holds so far says nothing about the ones still to come.
            return sibling_node && reaches_bound(*sibling_node, query_buffer) ? sibling_node : nullptr;

        } else {
            // A full buffer that already holds a candidate at the distance floor cannot be improved by
            // anything on the other side of the plane.
            if (!query_buffer.remaining_capacity() &&
                query_buffer.furthest_distance() <= query_buffer.distance_floor()) {
                return nullptr;
            }
            if (query_buffer.remaining_capacity()) {
                return sibling_node;
            }
            // Two lower bounds, cheapest first. The plane test is the gap along the parent's cut axis
            // alone, one subtraction and one comparison; it rejects most siblings at 2 to 4 features,
            // where the box bound's per-feature loop costs more than the subtrees it saves. The box bound
            // then runs on what is left and rejects the rest: it is the same lower bound summed over
            // every axis, so it dominates the plane test, and it is what keeps the traversal from
            // degrading to a full scan at 10 features, where the plane test misses 54% (k = 2) to 71%
            // (k = 10) of the subtrees the box bound prunes.
            //
            // The values equal to the pivot are routed right, so a query on the left side exactly at the
            // cut still reaches the right sibling: its box starts at the cut and the gap is zero.
            const auto axis_distance = common::abs(parent_node->cut_value_ -
                                                   query_buffer.centroid_begin()[parent_node->cut_axis_feature_index_]);
            const auto furthest      = query_buffer.furthest_distance();

            if (is_left_child_ret ? furthest < axis_distance : furthest <= axis_distance) {
                return nullptr;
            }
            // The box bound only pays for its per-feature loop where the plane test still lets a lot
            // through. Up to 4 features the plane test rejects 80 to 95% of the siblings on its own and
            // the box bound adds one or two prunes per query, which the loop costs more than it saves.
            if (query_buffer.bound().n_features() <= 4) {
                return sibling_node;
            }
            return query_buffer.can_improve(sibling_node->bound_) ? sibling_node : nullptr;
        }
    }
    return nullptr;
}

template <typename IndicesIterator, typename Segment>
template <typename QueryBuffer>
bool KDNodeView<IndicesIterator, Segment>::reaches_bound(const KDNodeView& node, const QueryBuffer& query_buffer) {
    // The bound is squared in double, as Ball squares its radius: squared in an integral feature type, a radius
    // of 65536 or more overflows (65536 squared is 0 in 32 bits, and undefined in a signed type) and the walk
    // pruned every node but the query's own.
    const auto bound_of_query = static_cast<double>(query_buffer.bound().centroid_to_furthest_bound_distance());

    // The squared gap from the query's centroid to the node's box, the same primitive the Boruvka pass
    // prunes with.
    const auto squared_gap = datastruct::bounds::box_squared_min_distance(query_buffer.centroid_begin(),
                                                                          query_buffer.centroid_end(),
                                                                          node.bound_);

    return static_cast<double>(squared_gap) <= bound_of_query * bound_of_query;
}

template <typename IndicesIterator, typename Segment>
template <typename QuerySamplesIterator>
auto KDNodeView<IndicesIterator, Segment>::select_closest_child(
    const QuerySamplesIterator& query_features_range_first,
    const QuerySamplesIterator& query_features_range_last) const -> NodePtr {
    static_assert(common::is_iterator<QuerySamplesIterator>::value, "QuerySamplesIterator is not an iterator");

    common::ignore_parameters(query_features_range_last);

    // get the value of the query according to the split dimension
    const auto query_split_value = query_features_range_first[cut_axis_feature_index_];

    // traverse either the left or right child node depending on where the target sample is located relatively
    // to the cut value
    return query_split_value < cut_value_ ? left_ : right_;
}

template <typename IndicesIterator, typename Segment>
template <typename ReferenceSamplesIterator>
void KDNodeView<IndicesIterator, Segment>::serialize(rapidjson::Writer<rapidjson::StringBuffer>& writer,
                                                     const ReferenceSamplesIterator& reference_samples_range_first,
                                                     const ReferenceSamplesIterator& reference_samples_range_last,
                                                     std::size_t                     reference_n_features) const {
    static_assert(common::is_iterator<ReferenceSamplesIterator>::value, "ReferenceSamplesIterator is not an iterator");

    const auto indices_range_first = indices_range_.first();
    const auto indices_range_last  = indices_range_.last();

    common::ignore_parameters(reference_samples_range_last);

    writer.StartArray();
    // An internal node owns no sample (its pivot lives in a leaf), so the pivot is written instead to keep
    // one entry per node in the serialized tree. The pivot is a member rather than part of the index range,
    // so the two cases are written separately: their iterators do not share a type.
    const auto write_sample = [&](std::size_t sample_index) {
        writer.StartArray();
        for (std::size_t feature_index = 0; feature_index < reference_n_features; ++feature_index) {
            if constexpr (std::is_integral_v<DataType>) {
                writer.Int64(reference_samples_range_first[sample_index * reference_n_features + feature_index]);

            } else if constexpr (std::is_floating_point_v<DataType>) {
                writer.Double(reference_samples_range_first[sample_index * reference_n_features + feature_index]);
            }
        }
        writer.EndArray();
    };

    if (is_leaf()) {
        for (auto indices_it = indices_range_first; indices_it != indices_range_last; ++indices_it) {
            write_sample(static_cast<std::size_t>(*indices_it));
        }

    } else {
        write_sample(pivot_index_);
    }
    writer.EndArray();
}

}  // namespace ffcl::datastruct
