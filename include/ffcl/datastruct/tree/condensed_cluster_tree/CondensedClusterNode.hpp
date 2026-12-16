#pragma once

#include "ffcl/common/Utils.hpp"

#include "ffcl/datastruct/tree/single_linkage_cluster_tree/SingleLinkageClusterNode.hpp"

#include <memory>

namespace ffcl::datastruct {

// The lambda value of a merge at `level`: 1 / distance. A merge at distance zero, between duplicate samples, is
// at an infinite lambda value: the samples never separate. Every positive distance is divided, however small, so
// the hierarchy does not depend on the scale of the data.
template <typename Value>
constexpr auto lambda_of_level(const Value& level) -> Value {
    return level > Value{0} ? Value{1} / level : common::infinity<Value>();
}

template <typename Index, typename Value>
struct CondensedClusterNode {
    using IndexType = Index;
    using ValueType = Value;

    static_assert(std::is_fundamental<IndexType>::value, "IndexType must be a fundamental type.");
    static_assert(std::is_fundamental<ValueType>::value, "ValueType must be a fundamental type.");

    using NodeType = CondensedClusterNode<IndexType, ValueType>;
    // owned by their CondensedClusterTree, in one deque, and linked with raw pointers
    using NodePtr = NodeType*;

    using SingleLinkageClusterNodeType = typename SingleLinkageClusterNode<IndexType, ValueType>::NodeType;
    using SingleLinkageClusterNodePtr  = typename SingleLinkageClusterNode<IndexType, ValueType>::NodePtr;

    CondensedClusterNode(SingleLinkageClusterNodePtr single_linkage_cluster_node);

    bool is_leaf() const;

    bool& is_selected();

    bool is_selected() const;

    std::size_t size() const;

    // `event_single_linkage_cluster_node` is the single linkage node whose split is the event: at
    // `lambda_value` the samples of `falling_out_single_linkage_cluster_node` leave the cluster.
    void add_excess_of_mass(const SingleLinkageClusterNodePtr& falling_out_single_linkage_cluster_node,
                            const SingleLinkageClusterNodePtr& event_single_linkage_cluster_node,
                            const ValueType&                   lambda_value);

    // the single linkage cluster node pointer that led to a split of the single linkage tree.
    SingleLinkageClusterNodePtr single_linkage_cluster_node_root_;
    // the single linkage cluster node of the branch's first event at its last lambda value. Its leaves are the
    // samples still in the cluster at that lambda value, those that leave at it included, so they are the
    // cluster's own samples: the ones that fell out of the branch at a smaller lambda value are the runts
    // `min_cluster_size` pruned. Several merges at the same distance are several events at the same lambda value,
    // in an order the tree does not define, so the tip is the first of them and not the last. The tip and the
    // root differ only for the root, which starts at lambda zero and loses samples before it splits.
    SingleLinkageClusterNodePtr single_linkage_cluster_node_tip_;
    // the lambda value of the tip's event, below any lambda value until the branch has its first event
    ValueType tip_lambda_;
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
  , tip_lambda_{-common::infinity<ValueType>()}
  , lambda_min_{single_linkage_cluster_node_root_->has_parent()
                    ? lambda_of_level(single_linkage_cluster_node_root_->parent_->level_)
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
    const SingleLinkageClusterNodePtr& event_single_linkage_cluster_node,
    const ValueType&                   lambda_value) {
    // A cluster born at an infinite lambda value only has events at that value too; it persists for no lambda,
    // and the subtraction would be inf - inf.
    const auto persistence = lambda_value > lambda_min_ ? lambda_value - lambda_min_ : ValueType{0};

    stability_ += falling_out_single_linkage_cluster_node->size() * persistence;
    // The single linkage tree is walked from its root downwards, so the lambda values of one branch never
    // decrease. Only a strictly larger lambda value moves the tip: an event at the tip's own lambda value is a
    // merge at the same distance, whose samples are still in the cluster at that lambda value.
    if (lambda_value > tip_lambda_) {
        single_linkage_cluster_node_tip_ = event_single_linkage_cluster_node;
        tip_lambda_                      = lambda_value;
    }
}

}  // namespace ffcl::datastruct