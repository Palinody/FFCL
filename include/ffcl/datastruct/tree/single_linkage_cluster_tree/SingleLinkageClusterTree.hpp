#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Json.hpp"
#include "ffcl/common/math/Infinity.hpp"
#include "ffcl/datastruct/UnionFind.hpp"
#include "ffcl/datastruct/graph/spanning_tree/MinimumSpanningTree.hpp"
#include "ffcl/datastruct/tree/LeafVisitor.hpp"
#include "ffcl/datastruct/tree/single_linkage_cluster_tree/SingleLinkageClusterNode.hpp"

#include <filesystem>
#include <memory>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cstdio>
#include <fstream>
#include <iostream>

#include "rapidjson/document.h"
#include "rapidjson/ostreamwrapper.h"
#include "rapidjson/stringbuffer.h"
#include "rapidjson/writer.h"

namespace ffcl::datastruct {

namespace fs = std::filesystem;

template <typename Index, typename Value>
class SingleLinkageClusterTree {
  public:
    using IndexType = Index;
    using ValueType = Value;

    static_assert(sample_index<IndexType>, "SingleLinkageClusterTree: IndexType must be an unsigned integral type.");
    static_assert(
        floating_feature_value<ValueType>,
        "SingleLinkageClusterTree: ValueType must be floating point (levels start at infinity, lambda = 1 / level).");

    using MinimumSpanningTreeType = mst::EdgesList<IndexType, ValueType>;
    using UnionFindType           = UnionFind<IndexType>;

    using SingleLinkageClusterNodeType   = SingleLinkageClusterNode<IndexType, ValueType>;
    using NodeStorageType                = std::vector<SingleLinkageClusterNodeType>;
    using SingleLinkageClusterNodePtr    = typename SingleLinkageClusterNodeType::NodePtr;
    using SingleLinkageClusterNodeHandle = typename SingleLinkageClusterNodeType::NodeHandle;

    using ClusterIndexType = IndexType;

    struct Options {
        Options() = default;

        Options(const Options& other) = default;

        Options& cut_level(const ValueType& cut_level) {
            cut_level_ = cut_level;
            return *this;
        }

        Options& min_cluster_size(std::size_t min_cluster_size) {
            min_cluster_size_ = min_cluster_size;
            return *this;
        }

        Options& operator=(const Options& options) {
            cut_level_        = options.cut_level_;
            min_cluster_size_ = options.min_cluster_size_;
            return *this;
        }

        // The flat clustering keeps every merge at a distance up to and including `cut_level_` and cuts every merge
        // above it: each node at or below the cut whose parent is above it (or which is the root) is one cluster.
        ValueType cut_level_ = common::infinity<ValueType>();
        // A cluster of fewer samples is noise.
        std::size_t min_cluster_size_ = 1;
    };

    SingleLinkageClusterTree(const MinimumSpanningTreeType& mst);

    SingleLinkageClusterTree(const MinimumSpanningTreeType& mst, const Options& options);

    SingleLinkageClusterTree(MinimumSpanningTreeType&& mst);

    SingleLinkageClusterTree(MinimumSpanningTreeType&& mst, const Options& options);

    SingleLinkageClusterTree<IndexType, ValueType>& set_options(const Options& options);

    constexpr auto root() const;

    auto extract_flat_clusters() const;

    auto predict() const;

    void print() const;

    void serialize(const fs::path& filepath) const;

  private:
    auto build() -> SingleLinkageClusterNodePtr;

    void preorder_traversal_single_linkage_clustering(ClusterIndexType                   cluster_label,
                                                      const SingleLinkageClusterNodePtr& kdnode,
                                                      std::vector<ClusterIndexType>&     flat_cluster) const;

    void serialize(const SingleLinkageClusterNodePtr& node, rapidjson::Writer<rapidjson::StringBuffer>& writer) const;

    void print_node(const SingleLinkageClusterNodePtr& node) const;

    MinimumSpanningTreeType sorted_mst_;

    // Every node of the tree, in one array. The handle returned by root() aliases it, so a condensed tree
    // built from the root keeps the nodes alive even if this tree goes away first. Declared before the root:
    // `build()` runs in the root's initialiser and assigns this member, so it has to be constructed first.
    std::shared_ptr<NodeStorageType> nodes_;

    SingleLinkageClusterNodePtr root_;

    Options options_;
};

template <typename IndexType, typename ValueType>
SingleLinkageClusterTree<IndexType, ValueType>::SingleLinkageClusterTree(const MinimumSpanningTreeType& mst)
  : sorted_mst_{mst::sort_copy(mst)}
  , root_{build()} {}

template <typename IndexType, typename ValueType>
SingleLinkageClusterTree<IndexType, ValueType>::SingleLinkageClusterTree(const MinimumSpanningTreeType& mst,
                                                                         const Options&                 options)
  : sorted_mst_{mst::sort_copy(mst)}
  , root_{build()}
  , options_{options} {}

template <typename IndexType, typename ValueType>
SingleLinkageClusterTree<IndexType, ValueType>::SingleLinkageClusterTree(MinimumSpanningTreeType&& mst)
  : sorted_mst_{mst::sort(std::move(mst))}
  , root_{build()} {}

template <typename IndexType, typename ValueType>
SingleLinkageClusterTree<IndexType, ValueType>::SingleLinkageClusterTree(MinimumSpanningTreeType&& mst,
                                                                         const Options&            options)
  : sorted_mst_{mst::sort(std::move(mst))}
  , root_{build()}
  , options_{options} {}

template <typename IndexType, typename ValueType>
SingleLinkageClusterTree<IndexType, ValueType>& SingleLinkageClusterTree<IndexType, ValueType>::set_options(
    const Options& options) {
    options_ = options;
    return *this;
}

template <typename IndexType, typename ValueType>
constexpr auto SingleLinkageClusterTree<IndexType, ValueType>::root() const {
    // an owning handle: it points at the root and shares ownership of the whole node array
    return SingleLinkageClusterNodeHandle(nodes_, root_);
}

template <typename IndexType, typename ValueType>
auto SingleLinkageClusterTree<IndexType, ValueType>::extract_flat_clusters() const {
    auto flat_cluster = std::vector<ClusterIndexType>(root_->size());

    preorder_traversal_single_linkage_clustering(static_cast<ClusterIndexType>(root_->representative_ + 1),
                                                 root_,
                                                 flat_cluster);

    // The traversal labels a cluster with its representative + 1, so that 0 stays the noise label even for the
    // cluster whose representative is sample 0. The clusters are renumbered 1, 2, ... by their smallest sample
    // index, as the condensed cluster tree does, so the labels do not depend on the union-find representatives.
    auto canonical_label = std::vector<ClusterIndexType>(flat_cluster.size() + 1, ClusterIndexType{0});
    auto next_label      = ClusterIndexType{1};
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
auto SingleLinkageClusterTree<IndexType, ValueType>::predict() const {
    return extract_flat_clusters();
}

template <typename IndexType, typename ValueType>
void SingleLinkageClusterTree<IndexType, ValueType>::preorder_traversal_single_linkage_clustering(
    ClusterIndexType                   cluster_label,
    const SingleLinkageClusterNodePtr& single_linkage_cluster_node,
    std::vector<ClusterIndexType>&     flat_cluster) const {
    // A node at or below the cut level whose parent is above it, or which is the root, is the top of one flat
    // cluster: it hands its own label to every descendant. A node above the cut belongs to no cluster, and a node
    // below the top of its cluster keeps the label it was handed.
    const auto label_of = [this](const SingleLinkageClusterNodePtr& node, ClusterIndexType label) {
        const bool is_below_the_cut    = !(node->level_ > options_.cut_level_);
        const bool is_top_of_a_cluster = !node->has_parent() || node->parent_->level_ > options_.cut_level_;

        if (is_below_the_cut && is_top_of_a_cluster) {
            // noise if the node is the parent of fewer than `min_cluster_size` leaves, else the label at
            // this level
            return node->size() < options_.min_cluster_size_ ? ClusterIndexType{0}
                                                             : static_cast<ClusterIndexType>(node->representative_ + 1);
        }
        return label;
    };
    const auto on_leaf = [&flat_cluster](const SingleLinkageClusterNodePtr& leaf, ClusterIndexType label) {
        // a leaf is its own sample at level zero
        flat_cluster[leaf->representative_] = label;
    };

    visit_leaves_with_label(single_linkage_cluster_node, cluster_label, label_of, on_leaf);
}

template <typename IndexType, typename ValueType>
auto SingleLinkageClusterTree<IndexType, ValueType>::build() -> SingleLinkageClusterNodePtr {
    const std::size_t n_samples = sorted_mst_.size() + 1;

    // Every merge creates one internal node over the n leaves, so the tree has exactly 2n - 1 nodes. They are
    // all allocated once, in one array reserved to that size, and linked with plain pointers: no per-node
    // allocation and no reference counting anywhere in the tree. The children handles alias the array, so
    // they share ownership of it instead of owning their targets.
    auto nodes = std::make_shared<NodeStorageType>();
    nodes->reserve(2 * n_samples - 1);

    UnionFindType union_find(n_samples);

    // the current node of every live component, indexed by its union-find representative
    auto component_to_node = std::vector<SingleLinkageClusterNodeType*>(n_samples, nullptr);

    for (std::size_t cluster_index = 0; cluster_index < n_samples; ++cluster_index) {
        component_to_node[cluster_index] = &nodes->emplace_back(static_cast<ClusterIndexType>(cluster_index));
    }
    for (const auto& [sample_index_1, sample_index_2, samples_edge_weight] : sorted_mst_) {
        const auto representative_1 = union_find.find(sample_index_1);
        const auto representative_2 = union_find.find(sample_index_2);

        const auto common_representative = union_find.merge(sample_index_1, sample_index_2);

        if (common_representative != representative_1 || common_representative != representative_2) {
            auto* const left_node  = component_to_node[representative_1];
            auto* const right_node = component_to_node[representative_2];

            auto& cluster_node =
                nodes->emplace_back(common_representative, samples_edge_weight, left_node->size() + right_node->size());

            left_node->parent_  = &cluster_node;
            right_node->parent_ = &cluster_node;

            cluster_node.left_  = left_node;
            cluster_node.right_ = right_node;

            // the common representative is one of the two, so clear them before setting it
            component_to_node[representative_1]      = nullptr;
            component_to_node[representative_2]      = nullptr;
            component_to_node[common_representative] = &cluster_node;
        }
    }
    auto* const root_node = &nodes->back();

    nodes_ = std::move(nodes);

    return root_node;
}

template <typename IndexType, typename ValueType>
void SingleLinkageClusterTree<IndexType, ValueType>::print() const {
    print_node(root_);
}

template <typename IndexType, typename ValueType>
void SingleLinkageClusterTree<IndexType, ValueType>::print_node(const SingleLinkageClusterNodePtr& node) const {
    // A pre-order walk with its own stack, the left subtree first: on chained data the tree is as deep as it has
    // samples, and one call per level overflowed the call stack.
    auto pending = std::vector<SingleLinkageClusterNodePtr>{node};

    while (!pending.empty()) {
        const auto current = pending.back();
        pending.pop_back();

        std::cout << "representative "
                  << "(" << current->level_ << "): " << current->representative_ << "\n---\n";

        if (!current->is_leaf()) {
            pending.push_back(current->right_);
            pending.push_back(current->left_);
        }
    }
}

template <typename IndexType, typename ValueType>
void SingleLinkageClusterTree<IndexType, ValueType>::serialize(
    const SingleLinkageClusterNodePtr&          node,
    rapidjson::Writer<rapidjson::StringBuffer>& writer) const {
    // Every node is an object with its own fields and, unless it is a leaf, a "left" and a "right" object. The walk
    // keeps the path of open nodes on its own stack, with whether their right subtree was entered, instead of one
    // call per level, which overflowed the call stack on a tree as deep as it has samples.
    auto open_nodes = std::vector<std::pair<SingleLinkageClusterNodePtr, bool>>{};
    auto next       = node;

    while (true) {
        if (next) {
            writer.StartObject();
            next->serialize(writer);

            if (!next->is_leaf()) {
                writer.String("left");
                open_nodes.emplace_back(next, false);
                next = next->left_;
                continue;
            }
            writer.EndObject();
            next = nullptr;
        }
        if (open_nodes.empty()) {
            break;
        }
        auto& [open_node, right_entered] = open_nodes.back();
        if (!right_entered) {
            right_entered = true;
            writer.String("right");
            next = open_node->right_;
        } else {
            writer.EndObject();
            open_nodes.pop_back();
        }
    }
}

template <typename IndexType, typename ValueType>
void SingleLinkageClusterTree<IndexType, ValueType>::serialize(const fs::path& filepath) const {
    common::write_json_file(filepath, [&](auto& writer) {
        writer.String("root");
        serialize(root_, writer);
    });
}

}  // namespace ffcl::datastruct