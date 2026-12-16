#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/math/Arithmetic.hpp"
#include "ffcl/datastruct/tree/LeafVisitor.hpp"
#include "ffcl/datastruct/tree/condensed_cluster_tree/CondensedClusterNode.hpp"
#include "ffcl/datastruct/tree/kdtree/KDTree.hpp"
#include "ffcl/datastruct/tree/single_linkage_cluster_tree/SingleLinkageClusterTree.hpp"

#include <algorithm>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace ffcl::datastruct {

namespace fs = std::filesystem;

template <typename Index, typename Value>
class CondensedClusterTree {
  public:
    using IndexType = Index;
    using ValueType = Value;

    static_assert(sample_index<IndexType>, "CondensedClusterTree: IndexType must be an unsigned integral type.");
    static_assert(
        floating_feature_value<ValueType>,
        "CondensedClusterTree: ValueType must be floating point (levels start at infinity, lambda = 1 / level).");

    using CondensedClusterNodeType = CondensedClusterNode<IndexType, ValueType>;
    using CondensedClusterNodePtr  = typename CondensedClusterNodeType::NodePtr;

    using SingleLinkageClusterTreeType   = SingleLinkageClusterTree<IndexType, ValueType>;
    using SingleLinkageClusterNodeType   = typename SingleLinkageClusterTreeType::SingleLinkageClusterNodeType;
    using SingleLinkageClusterNodePtr    = typename SingleLinkageClusterTreeType::SingleLinkageClusterNodePtr;
    using SingleLinkageClusterNodeHandle = typename SingleLinkageClusterTreeType::SingleLinkageClusterNodeHandle;

    using ClusterIndexType = IndexType;

    struct Options {
        Options() = default;

        Options(const Options& other) = default;

        Options& min_cluster_size(std::size_t min_cluster_size) {
            min_cluster_size_ = min_cluster_size;
            return *this;
        }

        Options& allow_single_cluster(bool allow_single_cluster) {
            allow_single_cluster_ = allow_single_cluster;
            return *this;
        }

        Options& return_leaf_nodes(bool return_leaf_nodes) {
            return_leaf_nodes_ = return_leaf_nodes;
            return *this;
        }

        Options& operator=(const Options& options) {
            min_cluster_size_     = options.min_cluster_size_;
            allow_single_cluster_ = options.allow_single_cluster_;
            return_leaf_nodes_    = options.return_leaf_nodes_;
            return *this;
        }

        std::size_t min_cluster_size_     = 1;
        bool        allow_single_cluster_ = false;
        bool        return_leaf_nodes_    = false;
    };

    // The handle returned by SingleLinkageClusterTree::root(): it keeps the single linkage nodes alive, which
    // the condensed nodes refer to until predict().
    CondensedClusterTree(SingleLinkageClusterNodeHandle single_linkage_cluster_root);

    CondensedClusterTree(SingleLinkageClusterNodeHandle single_linkage_cluster_root, const Options& options);

    CondensedClusterTree(const Options& options);

    auto extract_flat_clusters() const;

    auto predict() const;

  private:
    auto build(const SingleLinkageClusterNodePtr& slink_root_node);

    void preorder_traversal_single_linkage_clustering(const ClusterIndexType&            cluster_label,
                                                      const SingleLinkageClusterNodePtr& single_linkage_cluster_node,
                                                      std::vector<ClusterIndexType>&     flat_cluster) const;

    void preorder_traversal_build(CondensedClusterNodePtr            condensed_cluster_node,
                                  const SingleLinkageClusterNodePtr& single_linkage_cluster_node);

    auto select_subtree(CondensedClusterNodePtr condensed_cluster_node);

    auto return_shallowest_cluster_selection() const;

    void preorder_traversal_fill_shallowest_selected_nodes(
        const CondensedClusterNodePtr&        condensed_cluster_node,
        std::vector<CondensedClusterNodePtr>& selected_condensed_cluster_nodes) const;

    Options options_;
    // keeps the single linkage tree's nodes alive
    SingleLinkageClusterNodeHandle single_linkage_cluster_root_;
    // owns the condensed nodes; a deque keeps their addresses stable while it grows
    std::shared_ptr<std::deque<CondensedClusterNodeType>> storage_;

    CondensedClusterNodePtr root_;
};

// Class template argument deduction (CTAD)
template <typename SingleLinkageClusterNode>
CondensedClusterTree(std::shared_ptr<SingleLinkageClusterNode>)
    -> CondensedClusterTree<typename SingleLinkageClusterNode::IndexType, typename SingleLinkageClusterNode::ValueType>;

template <typename SingleLinkageClusterNode, typename Options>
CondensedClusterTree(std::shared_ptr<SingleLinkageClusterNode>, const Options&)
    -> CondensedClusterTree<typename SingleLinkageClusterNode::IndexType, typename SingleLinkageClusterNode::ValueType>;

template <typename IndexType, typename ValueType>
CondensedClusterTree<IndexType, ValueType>::CondensedClusterTree(
    SingleLinkageClusterNodeHandle single_linkage_cluster_root)
  : CondensedClusterTree(std::move(single_linkage_cluster_root), Options{}) {}

template <typename IndexType, typename ValueType>
CondensedClusterTree<IndexType, ValueType>::CondensedClusterTree(
    SingleLinkageClusterNodeHandle single_linkage_cluster_root,
    const Options&                 options)
  : options_{options}
  , single_linkage_cluster_root_{std::move(single_linkage_cluster_root)}
  , storage_{std::make_shared<std::deque<CondensedClusterNodeType>>()}
  , root_{build(single_linkage_cluster_root_.get())} {
    // Don't perform cluster selection if the leaf nodes are requested. The build already marks the leaves as
    // selected.
    if (!options_.return_leaf_nodes_) {
        select_subtree(root_);
    }
    // The root is one cluster only when `allow_single_cluster` is set. Unselecting it is right in both modes,
    // including when the root is a leaf: the hierarchy then never split and every sample is noise. When it is
    // selected it is labelled from its tip, so the runts that fell out of it earlier stay noise.
    //
    // With allow_single_cluster and return_leaf_nodes, a root that is also a leaf is returned as the single
    // cluster, as in the excess-of-mass mode. The reference HDBSCAN differs here: its leaf selection returns
    // every sample as noise when the root has no child cluster, whatever allow_single_cluster says.
    if (!options_.allow_single_cluster_) {
        root_->is_selected() = false;
    }
}

template <typename IndexType, typename ValueType>
auto CondensedClusterTree<IndexType, ValueType>::build(const SingleLinkageClusterNodePtr& slink_root_node) {
    auto condensed_cluster_root_node = &storage_->emplace_back(slink_root_node);

    preorder_traversal_build(condensed_cluster_root_node, slink_root_node);

    // A single root cluster holds the samples that leave it at its last lambda value or later, as in the reference
    // implementation. The runts that fell out at that same lambda value, on the way down to the root's last event,
    // are among them, so the root's tip moves up over every event of that lambda value.
    auto& root_tip = condensed_cluster_root_node->single_linkage_cluster_node_tip_;
    while (root_tip->has_parent() && CondensedClusterNodeType::lambda_of(root_tip->parent_->level_) >=
                                         CondensedClusterNodeType::lambda_of(root_tip->level_)) {
        root_tip = root_tip->parent_;
    }
    return condensed_cluster_root_node;
}

template <typename IndexType, typename ValueType>
void CondensedClusterTree<IndexType, ValueType>::preorder_traversal_build(
    CondensedClusterNodePtr            condensed_cluster_root_node,
    const SingleLinkageClusterNodePtr& single_linkage_cluster_root_node) {
    // The walk keeps its own stack of (condensed node, single linkage node) pairs instead of recursing: the
    // single linkage tree is as deep as it has samples when they join one at a time, and the condensed tree as
    // deep as it has clusters, both too deep for the call stack. The right branch is pushed before the left one,
    // so the branches are walked in the order of a pre-order recursion.
    auto pending = std::vector<std::pair<CondensedClusterNodePtr, SingleLinkageClusterNodePtr>>{
        {condensed_cluster_root_node, single_linkage_cluster_root_node}};

    while (!pending.empty()) {
        const auto [condensed_cluster_node, single_linkage_cluster_node] = pending.back();
        pending.pop_back();

        if (!single_linkage_cluster_node->is_leaf()) {
            const bool is_left_child_split_candidate =
                single_linkage_cluster_node->left_->size() >= options_.min_cluster_size_;

            const bool is_right_child_split_candidate =
                single_linkage_cluster_node->right_->size() >= options_.min_cluster_size_;

            // the lambda value needs to be computed for any of the if/else branches
            const auto lambda_value = CondensedClusterNodeType::lambda_of(single_linkage_cluster_node->level_);

            // if both children are split candidates (they hold enough samples to be considered as their own cluster),
            // we consider the event as a true split and split the condensed cluster node in two new condensed cluster
            // nodes
            if (is_left_child_split_candidate && is_right_child_split_candidate) {
                // update the stability of the current condensed cluster node with the final slink node. Both children
                // persist, so every sample of the node is still in the cluster at this lambda value.
                condensed_cluster_node->add_excess_of_mass(single_linkage_cluster_node,
                                                           single_linkage_cluster_node,
                                                           lambda_value);
                // make the new left and right condensed cluster nodes, linked to the current node, and continue the
                // walk from each with the single linkage node that starts it
                condensed_cluster_node->left_          = &storage_->emplace_back(single_linkage_cluster_node->left_);
                condensed_cluster_node->left_->parent_ = condensed_cluster_node;

                condensed_cluster_node->right_          = &storage_->emplace_back(single_linkage_cluster_node->right_);
                condensed_cluster_node->right_->parent_ = condensed_cluster_node;

                pending.emplace_back(condensed_cluster_node->right_, single_linkage_cluster_node->right_);
                pending.emplace_back(condensed_cluster_node->left_, single_linkage_cluster_node->left_);
            }
            // if only the left child is a split candidate, it persists in the current condensed cluster node and the
            // right child is simply discarded (it "falls out of the cluster")
            else if (is_left_child_split_candidate) {
                // update the condensed cluster node with the samples that fell out from the cluster at the current
                // level. The left child is what persists, so it holds the samples that stay in the cluster.
                condensed_cluster_node->add_excess_of_mass(single_linkage_cluster_node->right_,
                                                           single_linkage_cluster_node->left_,
                                                           lambda_value);
                // continue to traverse the tree with the left single linkage node that didn't fall out of the cluster
                // in the same condensed cluster node
                pending.emplace_back(condensed_cluster_node, single_linkage_cluster_node->left_);
            }
            // if only the right child is a split candidate, it persists in the current condensed cluster node and the
            // left child is simply discarded (it "falls out of the cluster")
            else if (is_right_child_split_candidate) {
                // update the condensed cluster node with the samples that fell out from the cluster at the current
                // level. The right child is what persists, so it holds the samples that stay in the cluster.
                condensed_cluster_node->add_excess_of_mass(single_linkage_cluster_node->left_,
                                                           single_linkage_cluster_node->right_,
                                                           lambda_value);
                // continue to traverse the tree with the right single linkage node that didn't fall out of the cluster
                // in the same condensed cluster node
                pending.emplace_back(condensed_cluster_node, single_linkage_cluster_node->right_);
            }
            // if none of the children are split candidates, then the tree branch is terminated
            else {
                // update the condensed cluster node with the samples that fell out from the cluster at the current
                // level. The whole node falls out here, so it is also the last one the branch reaches.
                condensed_cluster_node->add_excess_of_mass(single_linkage_cluster_node,
                                                           single_linkage_cluster_node,
                                                           lambda_value);
                // The condensed cluster node can finally be considered a leaf node if no children are splitting
                // candidates. All the samples descendant to the node split fall out of the cluster and thus terminate
                // the tree build.
                condensed_cluster_node->is_selected() = true;
            }
        }
        // if single_linkage_cluster_node is a leaf node,
        else {
            // theres no need to compute the excess of mass since falling in that branch means that either the parent
            // node already added the right excess of mass or the condensed cluster node is root. In the latter case,
            // there's no need to compute the excess of mass so we just flag the condensed cluster as selected
            condensed_cluster_node->is_selected() = true;
        }
    }
}

template <typename IndexType, typename ValueType>
auto CondensedClusterTree<IndexType, ValueType>::extract_flat_clusters() const {
    // the flat cluster represented as an array vector of labels mapping each sample to their respective cluster label
    auto flat_cluster = std::vector<ClusterIndexType>(root_->size());
    // The cluster hierarchy for each condensed cluster node will be assigned consecutive cluster labels beginning from
    // 1, with 0 denoting noise. The condensed tree's order depends on the randomised tree build, so the clusters are
    // numbered by their smallest sample index instead: the same partition then gets the same numbers on every run.
    auto selected_nodes = return_shallowest_cluster_selection();

    // A selected root is the only cluster and holds the samples that are still in it at its last lambda value. The
    // runts that fell out of the root before that are noise. Every other selected node keeps all of its descendants.
    const auto labelled_node_of = [this](const CondensedClusterNodePtr& condensed_cluster_node) {
        return condensed_cluster_node == root_ && options_.allow_single_cluster_
                   ? condensed_cluster_node->single_linkage_cluster_node_tip_
                   : condensed_cluster_node->single_linkage_cluster_node_root_;
    };

    // The smallest sample index of every selected node, computed once and used as the sort key.
    auto nodes_by_smallest_sample = std::vector<std::pair<ClusterIndexType, CondensedClusterNodePtr>>{};
    nodes_by_smallest_sample.reserve(selected_nodes.size());

    for (const auto& node : selected_nodes) {
        auto smallest = std::numeric_limits<ClusterIndexType>::max();

        visit_leaves_with_label(
            labelled_node_of(node),
            ClusterIndexType{0},
            [](const SingleLinkageClusterNodePtr&, ClusterIndexType label) { return label; },
            [&smallest](const SingleLinkageClusterNodePtr& leaf, ClusterIndexType) {
                smallest = std::min(smallest, leaf->representative_);
            });
        nodes_by_smallest_sample.emplace_back(smallest, node);
    }
    std::ranges::sort(nodes_by_smallest_sample,
                      [](const auto& left, const auto& right) { return left.first < right.first; });

    ClusterIndexType cluster_label = 1;
    for (const auto& [smallest_sample, condensed_cluster_node] : nodes_by_smallest_sample) {
        (void)smallest_sample;
        // assign all descendant samples in the node hierarchy with the same cluster label
        // then increment the cluster label for the next non-overlapping cluster
        preorder_traversal_single_linkage_clustering(cluster_label++,
                                                     labelled_node_of(condensed_cluster_node),
                                                     flat_cluster);
    }
    return flat_cluster;
}

template <typename IndexType, typename ValueType>
auto CondensedClusterTree<IndexType, ValueType>::predict() const {
    return extract_flat_clusters();
}

template <typename IndexType, typename ValueType>
void CondensedClusterTree<IndexType, ValueType>::preorder_traversal_single_linkage_clustering(
    const ClusterIndexType&            cluster_label,
    const SingleLinkageClusterNodePtr& single_linkage_cluster_node,
    std::vector<ClusterIndexType>&     flat_cluster) const {
    // the label is fixed here, so the walk only has to carry it down to the leaves
    const auto label_of = [](const SingleLinkageClusterNodePtr&, ClusterIndexType label) { return label; };
    const auto on_leaf  = [&flat_cluster](const SingleLinkageClusterNodePtr& leaf, ClusterIndexType label) {
        // a leaf is its own sample at level zero
        flat_cluster[leaf->representative_] = label;
    };

    visit_leaves_with_label(single_linkage_cluster_node, cluster_label, label_of, on_leaf);
}

template <typename IndexType, typename ValueType>
auto CondensedClusterTree<IndexType, ValueType>::select_subtree(CondensedClusterNodePtr condensed_cluster_node) {
    // A post-order walk with its own stack, as the condensed tree can be as deep as it has clusters. A node is
    // pushed once to expand its children and once more, after them, to compare its stability with theirs; the
    // stabilities of the finished subtrees wait on their own stack, the right one on top of the left one.
    auto pending             = std::vector<std::pair<CondensedClusterNodePtr, bool>>{{condensed_cluster_node, false}};
    auto subtree_stabilities = std::vector<ValueType>{};

    while (!pending.empty()) {
        const auto [node, children_done] = pending.back();
        pending.pop_back();

        // the stability of a leaf is its own
        if (node->is_leaf()) {
            subtree_stabilities.push_back(node->stability_);
            continue;
        }
        if (!children_done) {
            pending.emplace_back(node, true);
            pending.emplace_back(node->right_, false);
            pending.emplace_back(node->left_, false);
            continue;
        }
        const auto right_stability = subtree_stabilities.back();
        subtree_stabilities.pop_back();
        const auto left_stability = subtree_stabilities.back();
        subtree_stabilities.pop_back();

        const auto children_stability = left_stability + right_stability;
        // If the sum of the stabilities of the child clusters is greater than the stability of the cluster, then we set
        // the cluster stability to be the sum of the child stabilities and the cluster remains unselected
        if (children_stability > node->stability_) {
            subtree_stabilities.push_back(children_stability);
        } else {
            // If, on the other hand, the cluster’s stability is greater than the sum of its children then we declare
            // the cluster to be a selected cluster
            node->is_selected() = true;
            // and we return its stability
            subtree_stabilities.push_back(node->stability_);
        }
    }
    return subtree_stabilities.back();
}

template <typename IndexType, typename ValueType>
auto CondensedClusterTree<IndexType, ValueType>::return_shallowest_cluster_selection() const {
    // an array vector of CondensedClusterNodePtr containing the shallowest non overlapping nodes marked as selected
    std::vector<CondensedClusterNodePtr> selected_condensed_cluster_nodes;

    preorder_traversal_fill_shallowest_selected_nodes(root_, selected_condensed_cluster_nodes);

    return selected_condensed_cluster_nodes;
}

template <typename IndexType, typename ValueType>
void CondensedClusterTree<IndexType, ValueType>::preorder_traversal_fill_shallowest_selected_nodes(
    const CondensedClusterNodePtr&        condensed_cluster_node,
    std::vector<CondensedClusterNodePtr>& selected_condensed_cluster_nodes) const {
    // a pre-order walk with its own stack, as the condensed tree can be as deep as it has clusters
    auto pending = std::vector<CondensedClusterNodePtr>{condensed_cluster_node};

    while (!pending.empty()) {
        const auto node = pending.back();
        pending.pop_back();

        if (!node) {
            continue;
        }
        // if the node is selected, we simply add it to the array vector and do not walk below it
        if (node->is_selected()) {
            selected_condensed_cluster_nodes.emplace_back(node);
        }
        // else we still need to walk the tree until we end up finding the first selected node of the branch
        else {
            pending.emplace_back(node->right_);
            pending.emplace_back(node->left_);
        }
    }
}

}  // namespace ffcl::datastruct