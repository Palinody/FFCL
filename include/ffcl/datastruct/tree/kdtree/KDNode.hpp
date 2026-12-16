#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/Arithmetic.hpp"
#include "ffcl/datastruct/bounds/Box.hpp"

#include <cassert>
#include <cstddef>
#include <span>
#include <type_traits>

#include "rapidjson/writer.h"

namespace ffcl::datastruct {

// One node of a `KDTree`. The tree owns every node in one array; the nodes link to each other with raw
// pointers and keep two windows into the tree's flat arrays:
//  - `indices_`: the sample indices of the node, a `std::span` into the tree's index array (empty for an
//    internal node: its pivot lives in a leaf and is kept in `pivot_index_` for the serialisation);
//  - `bound_`: the node's tight box, a `std::span` of `NFeatures` segments into the tree's segment array.
// `NFeatures` is the tree's static feature count or `dynamic_extent`, so with a compile-time feature count
// every box distance has a fixed loop count.
template <sample_index Index, tree_feature_value Data, std::size_t NFeatures = dynamic_extent>
struct KDNode {
    using IndexType   = Index;
    using DataType    = Data;
    using SegmentType = bounds::Segment<DataType>;
    using BoundType   = bounds::BoxView<DataType, NFeatures>;
    using NodeType    = KDNode;
    using NodePtr     = KDNode*;

    static constexpr std::size_t kNFeatures = NFeatures;

    KDNode(std::span<IndexType> indices,
           std::ptrdiff_t       cut_axis_feature_index,
           const DataType&      cut_value,
           BoundType            bound)
      : indices_{indices}
      , diameter_{bounds::box_diameter(bound)}
      , cut_value_{cut_value}
      , cut_axis_feature_index_{cut_axis_feature_index}
      , bound_{bound} {}

    KDNode(const KDNode&)     = delete;
    KDNode(KDNode&&) noexcept = default;

    auto begin() const {
        return indices_.begin();
    }

    auto end() const {
        return indices_.end();
    }

    auto diameter() const -> DataType {
        return diameter_;
    }

    bool is_empty() const {
        return indices_.empty();
    }

    std::size_t n_samples() const {
        return indices_.size();
    }

    bool is_leaf() const {
        return !left_ && !right_;
    }

    bool has_parent() const {
        return parent_ != nullptr;
    }

    bool has_children() const {
        return left_ && right_;
    }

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

    // The child on the query's side of the cut.
    template <common::math::heuristics::features_range Query>
    auto select_closest_child(const Query& query) const -> NodePtr {
        return std::ranges::data(query)[cut_axis_feature_index_] < cut_value_ ? left_ : right_;
    }

    // The sibling of this node if the query can still find something in it, `nullptr` otherwise.
    template <typename QueryBuffer>
    auto select_sibling_node(const QueryBuffer& query_buffer) const -> NodePtr;

    // Whether the node's box reaches into the query's distance bound.
    template <typename QueryBuffer>
    static bool reaches_bound(const KDNode& node, const QueryBuffer& query_buffer);

    template <samples_view Samples>
    void serialize(rapidjson::Writer<rapidjson::StringBuffer>& writer, const Samples& samples) const;

    // the samples of a leaf (empty for an internal node)
    std::span<IndexType> indices_;
    // the pivot sample of an internal node, which lives in its left subtree's last leaf
    std::size_t pivot_index_ = 0;
    // pre-order id, also the block index of the node's box in the tree's segment array
    std::size_t node_id_ = 0;
    // the length of the box's diagonal, cached for the dual-tree traversals
    DataType diameter_;
    // the pivot's value along the cut axis: `query < cut_value_` routes left
    DataType cut_value_;
    // the cut axis, -1 for a leaf
    std::ptrdiff_t cut_axis_feature_index_;
    // the tight box of the node's subtree
    BoundType bound_;

    NodePtr left_{nullptr};
    NodePtr right_{nullptr};
    NodePtr parent_{nullptr};

  private:
    bool is_left_child() const {
        assert(has_parent());
        return this == parent_->left_;
    }
};

template <sample_index Index, tree_feature_value Data, std::size_t NFeatures>
template <typename QueryBuffer>
auto KDNode<Index, Data, NFeatures>::select_sibling_node(const QueryBuffer& query_buffer) const -> NodePtr {
    assert(has_parent());

    const auto parent_node = parent_;

    if (!parent_node) {
        return nullptr;
    }
    const bool is_left_child_ret = is_left_child();

    const auto sibling_node = is_left_child_ret ? parent_node->right_ : parent_node->left_;

    // the decision depends on the bound of the query, not on the box this node stores
    if constexpr (QueryBuffer::BoundType::kIsDistanceBounded) {
        // A distance-bounded query wants every sample inside its bound, so the sibling has to be visited
        // whenever its box reaches into it. Neither test below can rule the sibling out here: the buffer never
        // fills up (a radius query has no k), and the distance of the samples it holds so far says nothing about
        // the ones still to come.
        return sibling_node && reaches_bound(*sibling_node, query_buffer) ? sibling_node : nullptr;

    } else {
        // A full buffer that already holds a candidate at the distance floor cannot be improved by anything on
        // the other side of the plane.
        if (!query_buffer.remaining_capacity() && query_buffer.furthest_distance() <= query_buffer.distance_floor()) {
            return nullptr;
        }
        if (query_buffer.remaining_capacity()) {
            return sibling_node;
        }
        // Two lower bounds, cheapest first. The plane test is the gap along the parent's cut axis alone, one
        // subtraction and one comparison; it rejects most siblings at 2 to 4 features, where the box bound's
        // per-feature loop costs more than the subtrees it saves. The box bound then runs on what is left and
        // rejects the rest: it is the same lower bound summed over every axis, so it dominates the plane test and
        // is what keeps the traversal from degrading to a full scan at 10 features, where the plane test misses
        // 54% (k = 2) to 71% (k = 10) of the subtrees the box bound prunes.
        //
        // The values equal to the pivot are routed right, so a query on the left side exactly at the cut still
        // reaches the right sibling: its box starts at the cut, the gap is zero.
        const auto axis_distance = common::abs(
            parent_node->cut_value_ - std::ranges::data(query_buffer.centroid())[parent_node->cut_axis_feature_index_]);
        const auto furthest = query_buffer.furthest_distance();

        if (is_left_child_ret ? furthest < axis_distance : furthest <= axis_distance) {
            return nullptr;
        }
        // The box bound only pays for its per-feature loop where the plane test still lets a lot through. Up to 4
        // features it rejects 80 to 90% of the siblings on its own and the box bound adds one or two prunes per
        // query, which the loop costs more than it saves.
        if (std::ranges::size(query_buffer.centroid()) <= 4) {
            return sibling_node;
        }
        return query_buffer.can_improve(sibling_node->bound_) ? sibling_node : nullptr;
    }
}

template <sample_index Index, tree_feature_value Data, std::size_t NFeatures>
template <typename QueryBuffer>
bool KDNode<Index, Data, NFeatures>::reaches_bound(const KDNode& node, const QueryBuffer& query_buffer) {
    const auto bound_of_query = static_cast<double>(query_buffer.bound().centroid_to_furthest_bound_distance());

    // the squared gap from the query to the node's box, the same primitive the Boruvka pass prunes with
    const auto squared_gap = bounds::squared_min_distance(query_buffer.centroid(), node.bound_);

    // Squared in double, as the ball squares its radius: an integral radius above the square root of the feature
    // type's maximum would overflow it.
    return static_cast<double>(squared_gap) <= bound_of_query * bound_of_query;
}

template <sample_index Index, tree_feature_value Data, std::size_t NFeatures>
template <samples_view Samples>
void KDNode<Index, Data, NFeatures>::serialize(rapidjson::Writer<rapidjson::StringBuffer>& writer,
                                               const Samples&                              samples) const {
    // An internal node owns no sample (its pivot lives in a leaf), so the pivot is written instead to keep one
    // entry per node in the serialized tree.
    const auto write_sample = [&](std::size_t sample_index) {
        writer.StartArray();
        for (const auto value : row(samples, sample_index)) {
            if constexpr (std::is_integral_v<DataType>) {
                writer.Int64(value);
            } else {
                writer.Double(value);
            }
        }
        writer.EndArray();
    };
    writer.StartArray();
    if (is_leaf()) {
        for (const auto index : indices_) {
            write_sample(static_cast<std::size_t>(index));
        }
    } else {
        write_sample(pivot_index_);
    }
    writer.EndArray();
}

}  // namespace ffcl::datastruct
