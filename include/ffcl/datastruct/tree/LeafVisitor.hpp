#pragma once

// The pre-order walk down to the leaves of a single-linkage cluster tree.
//
// Both the single-linkage tree and the condensed tree walk the same tree to the same leaves to assign a
// cluster label to every sample. Only the rule that updates the label on the way down differs, so the walk
// is written once and the rule is passed in.

namespace ffcl::datastruct {

// `label_of(node, label)` returns the label the node passes to its children, `on_leaf(leaf, label)` is
// called for every leaf with the label the walk carried down to it.
template <typename NodePtr, typename LabelType, typename LabelOf, typename OnLeaf>
void visit_leaves_with_label(const NodePtr&  node,
                             LabelType       label,
                             const LabelOf&  label_of,
                             const OnLeaf&   on_leaf) {
    if (!node) {
        return;
    }
    label = label_of(node, label);

    // a single linkage cluster node is guaranteed to have a left and a right child if it is not a leaf
    if (node->is_leaf()) {
        on_leaf(node, label);
        return;
    }
    visit_leaves_with_label(node->left_, label, label_of, on_leaf);
    visit_leaves_with_label(node->right_, label, label_of, on_leaf);
}

}  // namespace ffcl::datastruct
