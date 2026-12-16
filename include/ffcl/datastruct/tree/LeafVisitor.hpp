#pragma once

// The pre-order walk down to the leaves of a single-linkage cluster tree.
//
// Both the single-linkage tree and the condensed tree walk the same tree to the same leaves to assign a
// cluster label to every sample. Only the rule that updates the label on the way down differs, so the walk
// is written once and the rule is passed in.

#include <utility>
#include <vector>

namespace ffcl::datastruct {

// `label_of(node, label)` returns the label the node passes to its children, `on_leaf(leaf, label)` is
// called for every leaf with the label the walk carried down to it, from the leftmost leaf to the rightmost.
//
// The walk keeps its own stack: a single linkage tree is as deep as it has samples on chained data, and one call per
// level overflowed the call stack.
template <typename NodePtr, typename LabelType, typename LabelOf, typename OnLeaf>
void visit_leaves_with_label(const NodePtr& node, LabelType label, const LabelOf& label_of, const OnLeaf& on_leaf) {
    if (!node) {
        return;
    }
    auto pending = std::vector<std::pair<NodePtr, LabelType>>{{node, label}};

    while (!pending.empty()) {
        const auto [current, inherited_label] = pending.back();
        pending.pop_back();

        const auto current_label = label_of(current, inherited_label);

        // a single linkage cluster node is guaranteed to have a left and a right child if it is not a leaf
        if (current->is_leaf()) {
            on_leaf(current, current_label);
            continue;
        }
        // the right child is pushed first, so the left subtree is walked first
        pending.emplace_back(current->right_, current_label);
        pending.emplace_back(current->left_, current_label);
    }
}

}  // namespace ffcl::datastruct
