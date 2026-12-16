#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/math/Infinity.hpp"

#include "ffcl/datastruct/tree/single_linkage_cluster_tree/SingleLinkageClusterNode.hpp"

#include <memory>

namespace ffcl::datastruct {

template <typename Index, typename Value>
struct CondensedClusterNode {
    using IndexType = Index;
    using ValueType = Value;

    static_assert(sample_index<IndexType>, "CondensedClusterNode: IndexType must be an unsigned integral type.");
    static_assert(
        floating_feature_value<ValueType>,
        "CondensedClusterNode: ValueType must be floating point (levels start at infinity, lambda = 1 / level).");

    using NodeType = CondensedClusterNode<IndexType, ValueType>;
    // owned by their CondensedClusterTree, in one deque, and linked with raw pointers
    using NodePtr = NodeType*;

    using SingleLinkageClusterNodeType = typename SingleLinkageClusterNode<IndexType, ValueType>::NodeType;
    using SingleLinkageClusterNodePtr  = typename SingleLinkageClusterNode<IndexType, ValueType>::NodePtr;

    CondensedClusterNode(SingleLinkageClusterNodePtr single_linkage_cluster_node);

    // The lambda value of a single linkage level: 1 / level, and infinity for a level of zero (duplicate samples, or
    // samples whose core distances are zero), which is how the reference implementation scores a merge at no
    // distance. Every positive level keeps its own lambda value, however small it is.
    static constexpr auto lambda_of(const ValueType& level) -> ValueType {
        return level > static_cast<ValueType>(0) ? static_cast<ValueType>(1) / level : common::infinity<ValueType>();
    }

    bool is_leaf() const;

    bool& is_selected();

    bool is_selected() const;

    std::size_t size() const;

    void add_excess_of_mass(const SingleLinkageClusterNodePtr& falling_out_single_linkage_cluster_node,
                            const SingleLinkageClusterNodePtr& surviving_single_linkage_cluster_node,
                            const ValueType&                   lambda_value);

    // the single linkage cluster node pointer that led to a split of the single linkage tree.
    SingleLinkageClusterNodePtr single_linkage_cluster_node_root_;
    // the single linkage cluster node the branch had reached at its last lambda value. Its leaves are the samples
    // still in the cluster then, so they are the cluster's own samples: the ones that fell out of the branch earlier
    // are the runts `min_cluster_size` pruned. The two differ only for the root, which starts at lambda zero and
    // loses samples before it splits.
    SingleLinkageClusterNodePtr single_linkage_cluster_node_tip_;
    // the initial lambda value: 1 / distance. It results from the creation of the current node after a split.
    ValueType lambda_min_;
    // the total accumulated lambda values for each points persisting in the same cluster.
    // stability: sum(lambda(p) - lambda_init), with p a point in the cluster.
    ValueType stability_;
    // whether this node is marked as selected. Used for flat cluster extraction algorithm and might not be the actual
    // selected cluster if marked as true if shallower cluster nodes are also marked as selected.
    bool is_selected_;
    // parent pointer used to parse from the leaves to the root and the left/right ones for the opposite direction
    NodePtr parent_ = nullptr, left_ = nullptr, right_ = nullptr;
};

template <typename IndexType, typename ValueType>
CondensedClusterNode<IndexType, ValueType>::CondensedClusterNode(
    SingleLinkageClusterNodePtr single_linkage_cluster_node)
  : single_linkage_cluster_node_root_{single_linkage_cluster_node}
  , single_linkage_cluster_node_tip_{single_linkage_cluster_node}
  , lambda_min_{single_linkage_cluster_node_root_->has_parent()
                    ? lambda_of(single_linkage_cluster_node_root_->parent_->level_)
                    : 0}
  , stability_{0}
  , is_selected_{false} {}

template <typename IndexType, typename ValueType>
bool CondensedClusterNode<IndexType, ValueType>::is_leaf() const {
    return left_ == nullptr && right_ == nullptr;
}

template <typename IndexType, typename ValueType>
bool& CondensedClusterNode<IndexType, ValueType>::is_selected() {
    return is_selected_;
}

template <typename IndexType, typename ValueType>
bool CondensedClusterNode<IndexType, ValueType>::is_selected() const {
    return is_selected_;
}

template <typename IndexType, typename ValueType>
std::size_t CondensedClusterNode<IndexType, ValueType>::size() const {
    // takes into account only the initiating node of the branch that persists along different lambda values
    return single_linkage_cluster_node_root_->size();
}

template <typename IndexType, typename ValueType>
void CondensedClusterNode<IndexType, ValueType>::add_excess_of_mass(
    const SingleLinkageClusterNodePtr& falling_out_single_linkage_cluster_node,
    const SingleLinkageClusterNodePtr& surviving_single_linkage_cluster_node,
    const ValueType&                   lambda_value) {
    stability_ += falling_out_single_linkage_cluster_node->size() * (lambda_value - lambda_min_);
    // the single linkage tree is walked from its root downwards, so the lambda values of one branch only grow:
    // the last event of a branch is the one that leaves the fewest samples in it.
    single_linkage_cluster_node_tip_ = surviving_single_linkage_cluster_node;
}

}  // namespace ffcl::datastruct