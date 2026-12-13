#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Json.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/Finite.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"

#include "ffcl/datastruct/bounds/Box.hpp"
#include "ffcl/datastruct/tree/kdtree/KDNode.hpp"
#include "ffcl/datastruct/tree/kdtree/policy/AxisSelectionPolicy.hpp"
#include "ffcl/datastruct/tree/kdtree/policy/SplittingRulePolicy.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "rapidjson/stringbuffer.h"
#include "rapidjson/writer.h"

namespace ffcl::datastruct {

namespace fs = std::filesystem;

// A KD-tree over the caller's samples. It owns nothing of the caller's: it reorders the caller's index array
// in place and reads the samples through the view.
//
//  - `Indices` is the index span type (`std::span<std::size_t>`, ...): writable, of an unsigned integral type.
//  - `Samples` is the samples view type (`SamplesView<const float, dynamic_extent, 3>`, ...): floating point or
//    signed integral features. A static feature extent is carried into every node's box and every distance.
template <mutable_indices_span Indices, tree_samples_view Samples>
class KDTree {
  public:
    using IndexType       = std::remove_cv_t<typename Indices::element_type>;
    using DataType        = feature_type_t<Samples>;
    using SamplesViewType = Samples;
    // the caller's index span type, as given (it may carry a static extent)
    using IndicesType = Indices;
    // the span type of a node's indices, whatever the static extent of the caller's span
    using IndicesSpanType = std::span<IndexType>;

    static constexpr std::size_t kNFeatures = static_n_features_v<Samples>;

    using SegmentType = bounds::Segment<DataType>;
    // The box the build recurses with: a full object, because the build mutates it while descending. The nodes
    // only keep a window into the flat segment array.
    using BoundType = bounds::Box<DataType, kNFeatures>;

    using NodeType = KDNode<IndexType, DataType, kNFeatures>;
    using NodePtr  = typename NodeType::NodePtr;

    using AxisSelectionPolicyType = kdtree::policy::AxisSelectionPolicy<IndicesSpanType, Samples, BoundType>;
    using SplittingRulePolicyType = kdtree::policy::SplittingRulePolicy<IndicesSpanType, Samples>;

    struct Options {
        Options()
          // `infinity` is 0 for integer types, which used to make a default-constructed tree a single leaf, so
          // the largest depth is the "no limit" value here
          : bucket_size_{40}
          , max_depth_{std::numeric_limits<std::size_t>::max()}
          , axis_selection_policy_ptr_{std::make_shared<
                kdtree::policy::HighestVarianceBuild<IndicesSpanType, Samples, BoundType>>()}
          , splitting_rule_policy_ptr_{
                std::make_shared<kdtree::policy::QuickselectMedianRange<IndicesSpanType, Samples>>()} {}

        Options& bucket_size(std::size_t bucket_size) {
            bucket_size_ = bucket_size;
            return *this;
        }

        Options& max_depth(std::size_t max_depth) {
            max_depth_ = max_depth;
            return *this;
        }

        template <std::derived_from<AxisSelectionPolicyType> AxisSelectionPolicy>
        Options& axis_selection_policy(const AxisSelectionPolicy& axis_selection_policy) {
            axis_selection_policy_ptr_ = std::make_shared<AxisSelectionPolicy>(axis_selection_policy);
            return *this;
        }

        template <std::derived_from<SplittingRulePolicyType> SplittingRulePolicy>
        Options& splitting_rule_policy(const SplittingRulePolicy& splitting_rule_policy) {
            splitting_rule_policy_ptr_ = std::make_shared<SplittingRulePolicy>(splitting_rule_policy);
            return *this;
        }

        void serialize(rapidjson::Writer<rapidjson::StringBuffer>& writer) const {
            writer.String("options");
            writer.StartObject();
            writer.String("bucket_size");
            writer.Int64(bucket_size_);
            writer.String("max_depth");
            writer.Int64(max_depth_);
            writer.EndObject();
        }

        // the maximum number of samples per leaf node
        std::size_t bucket_size_;
        // the maximum recursion depth
        std::size_t max_depth_;
        // selects the axis a node is cut along
        std::shared_ptr<AxisSelectionPolicyType> axis_selection_policy_ptr_;
        // splits a node's indices along the selected axis
        std::shared_ptr<SplittingRulePolicyType> splitting_rule_policy_ptr_;
    };

    KDTree(Indices indices, Samples samples, const Options& options = Options());

    KDTree(const KDTree&) = default;

    KDTree(KDTree&&) noexcept = default;

    // The samples the tree indexes.
    auto samples() const -> const Samples& {
        return samples_;
    }

    std::size_t n_samples() const {
        return ffcl::n_samples(samples_);
    }

    std::size_t n_features() const {
        return ffcl::n_features(samples_);
    }

    std::size_t n_nodes() const {
        return n_nodes_;
    }

    // The features of sample `sample_index`, with the view's static feature extent.
    auto features(std::size_t sample_index) const {
        return row(samples_, sample_index);
    }

    auto root() const -> NodePtr {
        return root_;
    }

    // The tree's own box.
    auto bound() const -> const BoundType& {
        return bound_;
    }

    // The sample indices in tree order: internal nodes own no samples, so the span runs from the leftmost leaf's
    // first index to the rightmost leaf's last one. Empty when the leaves do not cover the samples in one
    // contiguous block, which a caller has to treat as "no tree order available".
    auto samples_in_tree_order() const -> IndicesSpanType;

    // The `radius_index` capability: calls `visitor(neighbour_index)` for every sample strictly within
    // `squared_radius` of `sample_index`, the query sample included, and stops as soon as the visitor returns
    // true. Returns whether it stopped. `squared_radius` is a `double` so that a `float` tree and a `double` tree
    // classify a sample exactly on the radius the same way.
    template <typename Visitor>
    auto radius_search(std::size_t sample_index, double squared_radius, Visitor&& visitor) const -> bool;

    // The `knn_index` capability: calls `visitor(neighbour_index, squared_distance)` for the `k` samples nearest
    // to `sample_index`, the query sample included, closest first.
    template <typename Visitor>
    auto k_nearest_neighbors(std::size_t sample_index, std::size_t k, Visitor&& visitor) const -> void;

    void serialize(const NodePtr& kdnode, rapidjson::Writer<rapidjson::StringBuffer>& writer) const;

    void serialize(const fs::path& filepath) const;

  private:
    // Recompute every node's box from its subtree's samples, children before parents.
    void tighten_bounds(NodePtr kdnode);

    void reserve_nodes();

    // Append one box worth of segments to the flat array and return where they start.
    auto append_node_segments(const BoundType& bound) -> SegmentType*;

    // Where a node's box lives in the flat segment array. Node ids are pre-order and the segments are appended
    // in the same order, so the id is also the block index.
    auto node_segments_of(const NodePtr& kdnode) -> SegmentType*;

    auto node_box(const SegmentType* segments) const -> typename NodeType::BoundType {
        return typename NodeType::BoundType(segments, n_features());
    }

    // The radius walk: prune the subtree when its box is out of reach, scan the leaf otherwise. The child on the
    // query's side of the cut is visited first, so a visitor that stops early finishes sooner.
    template <typename Query, typename Visitor>
    auto visit_within_radius(const NodePtr& node, const Query& query, double squared_radius, Visitor& visitor) const
        -> bool;

    // The k-nearest walk: the same pruning against the worst distance kept so far, with the `k` best candidates
    // held in a max-heap so that the worst one is the one to replace.
    template <typename Query>
    void visit_k_nearest(const NodePtr&                               node,
                         const Query&                                 query,
                         std::size_t                                  k,
                         std::vector<std::pair<double, std::size_t>>& nearest) const;

    NodePtr build(IndicesSpanType indices, std::size_t depth, BoundType& bound);

    // Build the root box. With `FFCL_VALIDATE_INPUT` on, the samples are checked first so that non-finite input
    // is rejected instead of being walked by the split policies.
    static auto make_validated_bound(const IndicesSpanType& indices, const Samples& samples) -> BoundType;

    Options options_;
    // the caller's samples
    Samples samples_;
    // the caller's indices, reordered by the build
    IndicesSpanType indices_;
    std::size_t     n_nodes_;
    // Every node, in one container whose addresses stay valid as it grows. Shared so that copying a tree keeps
    // the same nodes.
    std::shared_ptr<std::vector<NodeType>> nodes_;
    // Every node's box, `n_features()` segments per node in node order. The nodes hold views into it, so it is
    // reserved to its final size before the first node is created and never reallocates.
    std::shared_ptr<std::vector<SegmentType>> node_segments_;
    // the tight box of every sample
    BoundType bound_;
    NodePtr   root_;
};

// Deduction from an index span and a samples view: `KDTree(std::span(indices), samples_view, options)`.
template <typename IndexType, std::size_t Extent, samples_view Samples>
KDTree(std::span<IndexType, Extent>, Samples) -> KDTree<std::span<IndexType, Extent>, Samples>;

template <typename IndexType, std::size_t Extent, samples_view Samples, typename Options>
KDTree(std::span<IndexType, Extent>, Samples, Options) -> KDTree<std::span<IndexType, Extent>, Samples>;

template <mutable_indices_span Indices, tree_samples_view Samples>
KDTree<Indices, Samples>::KDTree(Indices indices, Samples samples, const Options& options)
  : options_{options}
  , samples_{samples}
  , indices_{indices}
  , n_nodes_{0}
  , nodes_{std::make_shared<std::vector<NodeType>>()}
  , node_segments_{std::make_shared<std::vector<SegmentType>>()}
  , bound_{make_validated_bound(indices_, samples_)}
  , root_{nullptr} {
    // A bucket size of zero never reduces the index range, so the build would recurse until the stack overflows.
    if (options_.bucket_size_ == 0) {
        throw std::invalid_argument("FFCL: KDTree needs a bucket size greater than zero.");
    }
    root_ = build(indices_, 0, bound_);
    // Replace every node's cell by the bounding box of its own samples. The cell is what the split produced and
    // it is loose: it spans the parent's extent on every axis but the cut one. The tight box is a valid (it
    // still contains the subtree's samples) and strictly smaller bound, which strengthens the box distance used
    // to prune node pairs in the dual-tree traversals and the radius visits of DBSCAN.
    tighten_bounds(root_);
    // the tree's own box is the root's tight box
    std::ranges::copy(root_->bound_, bound_.begin());
}

template <mutable_indices_span Indices, tree_samples_view Samples>
auto KDTree<Indices, Samples>::make_validated_bound(const IndicesSpanType& indices, const Samples& samples)
    -> BoundType {
#if FFCL_VALIDATE_INPUT == 1
    common::validate_finite_samples(samples);
#endif

    auto bound = bounds::make_tight_bound(indices, samples);

#if FFCL_VALIDATE_INPUT == 1
    // An integral tree squares the Manhattan distance in the feature type. The largest squared distance is the
    // square of the box's Manhattan diameter, so one O(d) check here bounds every distance the tree computes.
    if constexpr (std::is_integral_v<DataType>) {
        if (indices.empty()) {
            return bound;
        }
        auto diameter = std::uintmax_t{0};

        for (const auto& segment : bound) {
            const auto extent =
                static_cast<std::uintmax_t>(segment.upper_bound()) - static_cast<std::uintmax_t>(segment.lower_bound());

            if (diameter > std::numeric_limits<std::uintmax_t>::max() - extent) {
                throw std::invalid_argument(
                    "FFCL: the samples' Manhattan diameter is too large to square in the feature type. Use a wider "
                    "feature type or floating point.");
            }
            diameter += extent;
        }
        const auto maximum = static_cast<std::uintmax_t>(std::numeric_limits<DataType>::max());

        if (diameter != 0 && diameter > maximum / diameter) {
            throw std::invalid_argument(
                "FFCL: the samples' squared Manhattan distance overflows the feature type. Use a wider feature type "
                "or floating point.");
        }
    }
#endif

    return bound;
}

template <mutable_indices_span Indices, tree_samples_view Samples>
void KDTree<Indices, Samples>::tighten_bounds(NodePtr kdnode) {
    if (!kdnode) {
        return;
    }
    auto* segments = node_segments_of(kdnode);

    if (kdnode->is_leaf()) {
        // the node's own segments are rewritten in place, so the box needs no storage of its own
        for (std::size_t feature_index = 0; feature_index < n_features(); ++feature_index) {
            segments[feature_index] = bounds::make_tight_segment(kdnode->indices_, samples_, feature_index);
        }
    } else {
        tighten_bounds(kdnode->left_);
        tighten_bounds(kdnode->right_);

        for (std::size_t feature_index = 0; feature_index < n_features(); ++feature_index) {
            const auto& left_segment  = kdnode->left_->bound_[feature_index];
            const auto& right_segment = kdnode->right_->bound_[feature_index];

            segments[feature_index] = SegmentType{std::min(left_segment.lower_bound(), right_segment.lower_bound()),
                                                  std::max(left_segment.upper_bound(), right_segment.upper_bound())};
        }
    }
    kdnode->diameter_ = bounds::box_diameter(kdnode->bound_);
}

template <mutable_indices_span Indices, tree_samples_view Samples>
auto KDTree<Indices, Samples>::samples_in_tree_order() const -> IndicesSpanType {
    if (!root_) {
        return {};
    }
    auto leftmost = root_;
    while (leftmost && !leftmost->is_leaf()) {
        leftmost = leftmost->left_;
    }
    auto rightmost = root_;
    while (rightmost && !rightmost->is_leaf()) {
        rightmost = rightmost->right_;
    }
    if (!leftmost || !rightmost) {
        return {};
    }
    const auto* first = leftmost->indices_.data();
    const auto* last  = rightmost->indices_.data() + rightmost->indices_.size();

    // The leaves partition the index range, so a contiguous span is exactly `n_samples` long. Anything longer
    // means the leaves are not one block and the callers must not rely on the order.
    if (static_cast<std::size_t>(last - first) != indices_.size()) {
        return {};
    }
    return IndicesSpanType(leftmost->indices_.data(), indices_.size());
}

template <mutable_indices_span Indices, tree_samples_view Samples>
template <typename Visitor>
auto KDTree<Indices, Samples>::radius_search(const std::size_t sample_index,
                                             const double      squared_radius,
                                             Visitor&&         visitor) const -> bool {
    if (!root_) {
        return false;
    }
    auto visitor_ref = std::forward<Visitor>(visitor);

    return visit_within_radius(root_, features(sample_index), squared_radius, visitor_ref);
}

template <mutable_indices_span Indices, tree_samples_view Samples>
template <typename Query, typename Visitor>
auto KDTree<Indices, Samples>::visit_within_radius(const NodePtr& node,
                                                   const Query&   query,
                                                   const double   squared_radius,
                                                   Visitor&       visitor) const -> bool {
    // every sample of the node is at least this far away: nothing of it is strictly within the radius
    if (!(static_cast<double>(datastruct::bounds::squared_min_distance(query, node->bound_)) < squared_radius)) {
        return false;
    }
    if (node->is_leaf()) {
        // The query and the rows share the samples view's feature extent: with a static one every distance is the
        // unrolled kernel of that count, with a run-time one the kernel is chosen per distance.
        for (const auto index : node->indices_) {
            const auto squared_distance =
                common::math::heuristics::squared_auto_distance(query, features(static_cast<std::size_t>(index)));

            if (static_cast<double>(squared_distance) < squared_radius && visitor(static_cast<std::size_t>(index))) {
                return true;
            }
        }
        return false;
    }
    const auto axis       = static_cast<std::size_t>(node->cut_axis_feature_index_);
    const auto split      = node->cut_value_;
    const bool go_left    = query[axis] < split;
    const auto near_child = go_left ? node->left_ : node->right_;
    const auto far_child  = go_left ? node->right_ : node->left_;

    return visit_within_radius(near_child, query, squared_radius, visitor) ||
           visit_within_radius(far_child, query, squared_radius, visitor);
}

template <mutable_indices_span Indices, tree_samples_view Samples>
template <typename Visitor>
auto KDTree<Indices, Samples>::k_nearest_neighbors(const std::size_t sample_index,
                                                   const std::size_t k,
                                                   Visitor&&         visitor) const -> void {
    if (!root_ || k == 0) {
        return;
    }
    // a max-heap of the k best candidates, the worst one at the front
    auto nearest = std::vector<std::pair<double, std::size_t>>{};
    nearest.reserve(k + 1);

    visit_k_nearest(root_, features(sample_index), k, nearest);

    std::sort(nearest.begin(), nearest.end());
    for (const auto& [squared_distance, neighbour_index] : nearest) {
        visitor(neighbour_index, squared_distance);
    }
}

template <mutable_indices_span Indices, tree_samples_view Samples>
template <typename Query>
void KDTree<Indices, Samples>::visit_k_nearest(const NodePtr&                               node,
                                               const Query&                                 query,
                                               const std::size_t                            k,
                                               std::vector<std::pair<double, std::size_t>>& nearest) const {
    // once the heap holds k candidates, the furthest of them is the pruning radius
    const auto worst_squared_distance =
        nearest.size() < k ? std::numeric_limits<double>::infinity() : nearest.front().first;

    if (!(static_cast<double>(datastruct::bounds::squared_min_distance(query, node->bound_)) <
          worst_squared_distance)) {
        return;
    }
    if (node->is_leaf()) {
        for (const auto index : node->indices_) {
            const auto neighbour_index = static_cast<std::size_t>(index);
            const auto squared_distance =
                static_cast<double>(common::math::heuristics::squared_auto_distance(query, features(neighbour_index)));

            if (nearest.size() < k) {
                nearest.emplace_back(squared_distance, neighbour_index);
                std::push_heap(nearest.begin(), nearest.end());
            } else if (squared_distance < nearest.front().first) {
                std::pop_heap(nearest.begin(), nearest.end());
                nearest.back() = {squared_distance, neighbour_index};
                std::push_heap(nearest.begin(), nearest.end());
            }
        }
        return;
    }
    const auto axis       = static_cast<std::size_t>(node->cut_axis_feature_index_);
    const auto split      = node->cut_value_;
    const bool go_left    = query[axis] < split;
    const auto near_child = go_left ? node->left_ : node->right_;
    const auto far_child  = go_left ? node->right_ : node->left_;

    visit_k_nearest(near_child, query, k, nearest);
    visit_k_nearest(far_child, query, k, nearest);
}

template <mutable_indices_span Indices, tree_samples_view Samples>
void KDTree<Indices, Samples>::reserve_nodes() {
    // A tree over n samples has at most 2n - 1 nodes (n leaves, n - 1 internal). Reserving that up front means
    // the node array never reallocates, so the raw child and parent pointers stay valid and the build makes no
    // node allocation at all.
    if (nodes_->capacity() == 0) {
        const auto n_indices = indices_.size();
        const auto max_nodes = n_indices > 1 ? 2 * n_indices - 1 : 1;

        nodes_->reserve(max_nodes);
        // one box worth of segments per node, reserved so that every node's view stays valid
        node_segments_->reserve(max_nodes * n_features());
    }
}

template <mutable_indices_span Indices, tree_samples_view Samples>
auto KDTree<Indices, Samples>::append_node_segments(const BoundType& bound) -> SegmentType* {
    const auto offset = node_segments_->size();

    node_segments_->insert(node_segments_->end(), std::ranges::begin(bound), std::ranges::end(bound));

    return node_segments_->data() + offset;
}

template <mutable_indices_span Indices, tree_samples_view Samples>
auto KDTree<Indices, Samples>::node_segments_of(const NodePtr& kdnode) -> SegmentType* {
    return node_segments_->data() + kdnode->node_id() * n_features();
}

template <mutable_indices_span Indices, tree_samples_view Samples>
auto KDTree<Indices, Samples>::build(IndicesSpanType indices, std::size_t depth, BoundType& bound) -> NodePtr {
    NodePtr kdnode;

    reserve_nodes();

    // a node with more samples than the bucket size is split
    if (depth < options_.max_depth_ && indices.size() > options_.bucket_size_) {
        const auto feature_cut_index = (*options_.axis_selection_policy_ptr_)(indices, samples_, depth, bound);

        const auto split = (*options_.splitting_rule_policy_ptr_)(indices, samples_, feature_cut_index);

        const auto feature_cut_value = element(samples_, static_cast<std::size_t>(split.pivot[0]), feature_cut_index);

        // The current node. Its pivot sample is owned by the left child (so that the leaves of the tree cover
        // every sample exactly once); the node keeps the pivot's index for serialisation and its cut value for
        // the query routing.
        {
            const auto* node_segments = append_node_segments(bound);

            kdnode = &nodes_->emplace_back(indices.first(0),
                                           static_cast<std::ptrdiff_t>(feature_cut_index),
                                           feature_cut_value,
                                           node_box(node_segments));
            kdnode->set_pivot_index(static_cast<std::size_t>(split.pivot[0]));
            kdnode->set_node_id(n_nodes_++);
        }
        // the left child: the box ends at the cut value
        {
            bound[feature_cut_index].update_upper_bound(feature_cut_value);

            kdnode->left_          = build(split.left, depth + 1, bound);
            kdnode->left_->parent_ = kdnode;

            bound[feature_cut_index].update_upper_bound(kdnode->bound_[feature_cut_index].upper_bound());
        }
        // the right child: the box starts at the cut value
        {
            bound[feature_cut_index].update_lower_bound(feature_cut_value);

            kdnode->right_          = build(split.right, depth + 1, bound);
            kdnode->right_->parent_ = kdnode;

            bound[feature_cut_index].update_lower_bound(kdnode->bound_[feature_cut_index].lower_bound());
        }
    } else {
        const auto* node_segments = append_node_segments(bound);

        kdnode = &nodes_->emplace_back(indices, std::ptrdiff_t{-1}, DataType{}, node_box(node_segments));
        kdnode->set_node_id(n_nodes_++);
    }
    return kdnode;
}

template <mutable_indices_span Indices, tree_samples_view Samples>
void KDTree<Indices, Samples>::serialize(const NodePtr&                              kdnode,
                                         rapidjson::Writer<rapidjson::StringBuffer>& writer) const {
    writer.StartObject();
    writer.String("axis");
    writer.Int64(kdnode->cut_axis_feature_index_);

    writer.String("points");
    kdnode->serialize(writer, samples_);

    if (!kdnode->is_leaf()) {
        writer.String("left");
        serialize(kdnode->left_, writer);

        writer.String("right");
        serialize(kdnode->right_, writer);
    }
    writer.EndObject();
}

template <mutable_indices_span Indices, tree_samples_view Samples>
void KDTree<Indices, Samples>::serialize(const fs::path& filepath) const {
    common::write_json_file(filepath, [&](auto& writer) {
        writer.String("n_samples");
        writer.Int64(n_samples());

        writer.String("n_features");
        writer.Int64(n_features());

        options_.serialize(writer);

        writer.String("bounding_box");
        writer.StartArray();
        for (const auto& segment : bound_) {
            writer.StartArray();
            if constexpr (std::is_integral_v<DataType>) {
                writer.Int64(segment.lower_bound());
                writer.Int64(segment.upper_bound());
            } else {
                writer.Double(segment.lower_bound());
                writer.Double(segment.upper_bound());
            }
            writer.EndArray();
        }
        writer.EndArray();

        writer.String("root");
        serialize(root_, writer);
    });
}

}  // namespace ffcl::datastruct
