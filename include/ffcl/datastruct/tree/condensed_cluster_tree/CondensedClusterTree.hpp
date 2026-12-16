#pragma once

#include "ffcl/common/Utils.hpp"
#include "ffcl/datastruct/tree/LeafVisitor.hpp"
#include "ffcl/datastruct/tree/condensed_cluster_tree/CondensedClusterNode.hpp"
#include "ffcl/datastruct/tree/kdtree/KDTree.hpp"
#include "ffcl/datastruct/tree/single_linkage_cluster_tree/SingleLinkageClusterTree.hpp"

#include <deque>
#include <map>
#include <memory>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ffcl::datastruct {

namespace fs = std::filesystem;

template <typename Index, typename Value>
class CondensedClusterTree {
  public:
    using IndexType = Index;
    using ValueType = Value;

    static_assert(std::is_fundamental<IndexType>::value, "IndexType must be a fundamental type.");
    static_assert(std::is_fundamental<ValueType>::value, "ValueType must be a fundamental type.");

    using CondensedClusterNodeType = CondensedClusterNode<IndexType, ValueType>;
    using CondensedClusterNodePtr  = typename CondensedClusterNodeType::NodePtr;

    using SingleLinkageClusterTreeType   = SingleLinkageClusterTree<IndexType, ValueType>;
    using SingleLinkageClusterNodeType   = typename SingleLinkageClusterTreeType::SingleLinkageClusterNodeType;
    using SingleLinkageClusterNodePtr    = typename SingleLinkageClusterTreeType::SingleLinkageClusterNodePtr;
    using SingleLinkageClusterNodeHandle = typename SingleLinkageClusterTreeType::SingleLinkageClusterNodeHandle;

    using ClusterIndexType = IndexType;

    struct Options {
        Options() = default;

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
    // Don't perform cluster selection if the leaf nodes are requested.
    // The build already marks the leaves as selected.
    if (!options_.return_leaf_nodes_) {
        select_subtree(root_);
    }
    // Without allow_single_cluster the root is never a cluster, in either selection mode. When the root is
    // also a leaf (no split reaches min_cluster_size) nothing is left selected and every sample is noise,
    // as in the reference HDBSCAN; otherwise the selection below the root stands. When the root is selected
    // it is labelled from its tip, so the runts that fell out of it earlier stay noise.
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

    return condensed_cluster_root_node;
}

template <typename IndexType, typename ValueType>
void CondensedClusterTree<IndexType, ValueType>::preorder_traversal_build(
    CondensedClusterNodePtr            condensed_cluster_root_node,
    const SingleLinkageClusterNodePtr& single_linkage_cluster_root_node) {
    // The walk keeps its own stack of (condensed cluster node, single linkage node) pairs: on chained data the single
    // linkage tree is as deep as it has samples, and one call per level overflowed the call stack. A condensed
    // cluster node follows a single chain of single linkage nodes, so its events are still added in the order of the
    // chain, from its root downwards.
    auto pending = std::vector<std::pair<CondensedClusterNodePtr, SingleLinkageClusterNodePtr>>{
        {condensed_cluster_root_node, single_linkage_cluster_root_node}};

    while (!pending.empty()) {
        const auto [condensed_cluster_node, single_linkage_cluster_node] = pending.back();
        pending.pop_back();

        // if single_linkage_cluster_node is a leaf node, theres no need to compute the excess of mass since falling in
        // that branch means that either the parent node already added the right excess of mass or the condensed
        // cluster node is root. In the latter case, there's no need to compute the excess of mass so we just flag the
        // condensed cluster as selected
        if (single_linkage_cluster_node->is_leaf()) {
            condensed_cluster_node->is_selected() = true;
            continue;
        }
        const bool is_left_child_split_candidate =
            single_linkage_cluster_node->left_->size() >= options_.min_cluster_size_;

        const bool is_right_child_split_candidate =
            single_linkage_cluster_node->right_->size() >= options_.min_cluster_size_;

        // the lambda value needs to be computed for any of the if/else branches
        const auto lambda_value = lambda_of_level(single_linkage_cluster_node->level_);

        // if both children are split candidates (they hold enough samples to be considered as their own cluster), we
        // consider the event as a true split and split the condensed cluster node in two new condensed cluster nodes
        if (is_left_child_split_candidate && is_right_child_split_candidate) {
            // update the stability of the current condensed cluster node with the final slink node. Both children
            // persist, so every sample of the node is still in the cluster at this lambda value.
            condensed_cluster_node->add_excess_of_mass(single_linkage_cluster_node,
                                                       single_linkage_cluster_node,
                                                       lambda_value);
            // make the new left and right condensed cluster nodes and link them to the current node
            condensed_cluster_node->left_          = &storage_->emplace_back(single_linkage_cluster_node->left_);
            condensed_cluster_node->left_->parent_ = condensed_cluster_node;

            condensed_cluster_node->right_          = &storage_->emplace_back(single_linkage_cluster_node->right_);
            condensed_cluster_node->right_->parent_ = condensed_cluster_node;
            // continue to traverse the tree with each new condensed cluster node and the single linkage node that
            // didn't fall out of the cluster, the left one first
            pending.emplace_back(condensed_cluster_node->right_, single_linkage_cluster_node->right_);
            pending.emplace_back(condensed_cluster_node->left_, single_linkage_cluster_node->left_);
        }
        // if only the left child is a split candidate, it persists in the current condensed cluster node and the right
        // child is simply discarded (it "falls out of the cluster")
        else if (is_left_child_split_candidate) {
            // update the condensed cluster node with the samples that fell out from the cluster at the current level.
            condensed_cluster_node->add_excess_of_mass(single_linkage_cluster_node->right_,
                                                       single_linkage_cluster_node,
                                                       lambda_value);
            // continue to traverse the tree with the left single linkage node that didn't fall out of the cluster
            // in the same condensed cluster node
            pending.emplace_back(condensed_cluster_node, single_linkage_cluster_node->left_);
        }
        // if only the right child is a split candidate, it persists in the current condensed cluster node and the left
        // child is simply discarded (it "falls out of the cluster")
        else if (is_right_child_split_candidate) {
            // update the condensed cluster node with the samples that fell out from the cluster at the current level.
            condensed_cluster_node->add_excess_of_mass(single_linkage_cluster_node->left_,
                                                       single_linkage_cluster_node,
                                                       lambda_value);
            // continue to traverse the tree with the right single linkage node that didn't fall out of the cluster
            // in the same condensed cluster node
            pending.emplace_back(condensed_cluster_node, single_linkage_cluster_node->right_);
        }
        // if none of the children are split candidates, then the tree branch is terminated
        else {
            // update the condensed cluster node with the samples that fell out from the cluster at the current level.
            // The whole node falls out here, so this is the branch's last event.
            condensed_cluster_node->add_excess_of_mass(single_linkage_cluster_node,
                                                       single_linkage_cluster_node,
                                                       lambda_value);
            // The condensed cluster node can finally be considered a leaf node if no children are splitting
            // candidates. All the samples descendant to the node split fall out of the cluster and thus terminate
            // the tree build.
            condensed_cluster_node->is_selected() = true;
        }
    }
}

template <typename IndexType, typename ValueType>
auto CondensedClusterTree<IndexType, ValueType>::extract_flat_clusters() const {
    // the flat cluster represented as an array vector of labels mapping each sample to their respective cluster label
    auto flat_cluster = std::vector<ClusterIndexType>(root_->size());
    // The cluster hierarchy for each condensed cluster node will be assigned consecutive cluster labels beginning from
    // 1, with 0 denoting noise.
    //
    // A selected root is the only cluster and holds the samples that are still in it at its last lambda value,
    // the ones that leave it at that lambda value included. The runts that fell out of the root at a smaller
    // lambda value are noise. Every other selected node keeps all of its descendants.
    const auto labelled_node_of = [this](const CondensedClusterNodePtr& condensed_cluster_node) {
        return condensed_cluster_node == root_ && options_.allow_single_cluster_
                   ? condensed_cluster_node->single_linkage_cluster_node_tip_
                   : condensed_cluster_node->single_linkage_cluster_node_root_;
    };

    ClusterIndexType cluster_label = 1;
    for (const auto& condensed_cluster_node : return_shallowest_cluster_selection()) {
        // assign all descendant samples in the node hierarchy with the same cluster label
        // then increment the cluster label for the next non-overlapping cluster
        preorder_traversal_single_linkage_clustering(cluster_label++,
                                                     labelled_node_of(condensed_cluster_node),
                                                     flat_cluster);
    }
    // The selection order follows the orientation of the tree, which depends on how the MST was built. Renumber
    // the clusters by their smallest sample index, so the same partition always gets the same labels.
    auto canonical_label = std::vector<ClusterIndexType>(static_cast<std::size_t>(cluster_label), ClusterIndexType{0});
    ClusterIndexType next_label = 1;
    for (auto& label : flat_cluster) {
        if (label != ClusterIndexType{0}) {
            auto& renumbered = canonical_label[static_cast<std::size_t>(label)];
            if (renumbered == ClusterIndexType{0}) {
                renumbered = next_label++;
            }
            label = renumbered;
        }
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
auto CondensedClusterTree<IndexType, ValueType>::select_subtree(CondensedClusterNodePtr condensed_cluster_root_node) {
    // Every node's stability is compared with the best stability of its children's subtrees, so the children are
    // decided first. The nodes are listed parent before children and decided in the reverse order, with no call per
    // level: the condensed tree is as deep as the hierarchy on chained data.
    auto preorder = std::vector<CondensedClusterNodePtr>{};
    for (auto pending = std::vector<CondensedClusterNodePtr>{condensed_cluster_root_node}; !pending.empty();) {
        const auto condensed_cluster_node = pending.back();
        pending.pop_back();
        preorder.push_back(condensed_cluster_node);
        if (!condensed_cluster_node->is_leaf()) {
            pending.push_back(condensed_cluster_node->right_);
            pending.push_back(condensed_cluster_node->left_);
        }
    }
    // the best stability of the subtree below every node decided so far
    auto subtree_stability = std::unordered_map<CondensedClusterNodePtr, ValueType>{};
    subtree_stability.reserve(preorder.size());

    for (auto node_it = preorder.rbegin(); node_it != preorder.rend(); ++node_it) {
        const auto condensed_cluster_node = *node_it;
        // the stability of a leaf is its own
        if (condensed_cluster_node->is_leaf()) {
            subtree_stability[condensed_cluster_node] = condensed_cluster_node->stability_;
            continue;
        }
        const auto children_stability =
            subtree_stability.at(condensed_cluster_node->left_) + subtree_stability.at(condensed_cluster_node->right_);
        // If the sum of the stabilities of the child clusters is greater than the stability of the cluster, then we set
        // the cluster stability to be the sum of the child stabilities and the cluster remains unselected
        if (children_stability > condensed_cluster_node->stability_) {
            subtree_stability[condensed_cluster_node] = children_stability;

        } else {
            // If, on the other hand, the cluster’s stability is greater than the sum of its children then we declare
            // the cluster to be a selected cluster
            condensed_cluster_node->is_selected()     = true;
            subtree_stability[condensed_cluster_node] = condensed_cluster_node->stability_;
        }
    }
    return subtree_stability.at(condensed_cluster_root_node);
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
    const CondensedClusterNodePtr&        condensed_cluster_root_node,
    std::vector<CondensedClusterNodePtr>& selected_condensed_cluster_nodes) const {
    // a pre-order walk with its own stack, the left subtree first: the condensed tree can be as deep as it has nodes
    auto pending = std::vector<CondensedClusterNodePtr>{condensed_cluster_root_node};

    while (!pending.empty()) {
        const auto condensed_cluster_node = pending.back();
        pending.pop_back();
        // if condensed_cluster_node is selected, we simply add it to the array vector and do not look below it
        if (condensed_cluster_node->is_selected()) {
            selected_condensed_cluster_nodes.emplace_back(condensed_cluster_node);
        }
        // else we still need to walk down the tree until we end up finding the first selected node of the branch.
        // An unselected leaf (the root, without allow_single_cluster) holds no cluster.
        else if (!condensed_cluster_node->is_leaf()) {
            pending.push_back(condensed_cluster_node->right_);
            pending.push_back(condensed_cluster_node->left_);
        }
    }
}

}  // namespace ffcl::datastruct