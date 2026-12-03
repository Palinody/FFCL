#pragma once

#include "ffcl/common/Constraints.hpp"

#include <cstdio>
#include <memory>
#include <numeric>

#include "rapidjson/writer.h"

namespace ffcl::datastruct {

template <typename Index, typename Value>
struct SingleLinkageClusterNode {
    using IndexType = Index;
    using ValueType = Value;

    static_assert(sample_index<IndexType>, "SingleLinkageClusterNode: IndexType must be an unsigned integral type.");
    static_assert(floating_feature_value<ValueType>,
                  "SingleLinkageClusterNode: ValueType must be floating point (levels start at infinity, lambda = 1 / level).");

    using NodeType = SingleLinkageClusterNode<IndexType, ValueType>;
    // The nodes are owned by their SingleLinkageClusterTree, in one contiguous array, and link to each other
    // with raw pointers: a tree is walked thousands of times and a shared_ptr link costs a reference count
    // update per step.
    using NodePtr = NodeType*;
    // An owning handle to a node. It aliases the tree's node array, so a condensed tree built from `root()`
    // keeps every node alive even if the single linkage tree goes away first.
    using NodeHandle = std::shared_ptr<NodeType>;

    SingleLinkageClusterNode(const IndexType& representative, const ValueType& level = 0, std::size_t cluster_size = 1);

    bool is_leaf() const;

    std::size_t size() const;

    bool has_parent() const;

    void serialize(rapidjson::Writer<rapidjson::StringBuffer>& writer) const;

    // a node indexes itself if the node is leaf or the sample's index used as a cluster index representative otherwise
    IndexType representative_;
    // the distance that separates this node's left and right children and which represents its hight in the tree
    ValueType level_;
    // the number of nodes that this node is an ancestor of (counting itself)
    std::size_t cluster_size_;
    // Ownership flows downward only, through the tree's node array: the links are plain pointers in both
    // directions.
    NodePtr parent_ = nullptr, left_ = nullptr, right_ = nullptr;
};

template <typename IndexType, typename ValueType>
SingleLinkageClusterNode<IndexType, ValueType>::SingleLinkageClusterNode(const IndexType& representative,
                                                                         const ValueType& level,
                                                                         std::size_t      cluster_size)
  : representative_{representative}
  , level_{level}
  , cluster_size_{cluster_size} {}

template <typename IndexType, typename ValueType>
bool SingleLinkageClusterNode<IndexType, ValueType>::is_leaf() const {
    // could do level_ == 0 but that might require performing float equality
    return left_ == nullptr && right_ == nullptr;
}

template <typename IndexType, typename ValueType>
std::size_t SingleLinkageClusterNode<IndexType, ValueType>::size() const {
    return cluster_size_;
}

template <typename IndexType, typename ValueType>
bool SingleLinkageClusterNode<IndexType, ValueType>::has_parent() const {
    return parent_ != nullptr;
}

template <typename IndexType, typename ValueType>
void SingleLinkageClusterNode<IndexType, ValueType>::serialize(
    rapidjson::Writer<rapidjson::StringBuffer>& writer) const {
    static_assert(std::is_floating_point_v<ValueType> || std::is_integral_v<ValueType>,
                  "Unsupported type during kdnode serialization");

    writer.String("representative");
    writer.Int64(representative_);

    writer.String("level");
    if constexpr (std::is_integral_v<ValueType>) {
        writer.Int64(level_);

    } else if constexpr (std::is_floating_point_v<ValueType>) {
        writer.Double(level_);
    }
    writer.String("cluster_size");
    writer.Int64(cluster_size_);
}

}  // namespace ffcl::datastruct