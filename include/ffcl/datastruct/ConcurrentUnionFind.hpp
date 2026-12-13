#pragma once

// Union-find that several threads may merge into at the same time.
//
// The representative of a component is always its smallest sample index: a merge links the larger root
// under the smaller one with a compare-and-swap. That makes the root the natural key for a dense
// numbering in discovery order, which is what DBSCAN's label assignment needs, and it keeps the merge
// lock free - a failed compare-and-swap only means another thread linked the same root first, so the
// merge is retried.

#include <atomic>
#include <cstddef>
#include <utility>
#include <vector>
#include "ffcl/common/Constraints.hpp"

namespace ffcl::datastruct {

template <typename Index>
class ConcurrentUnionFind {
  public:
    static_assert(sample_index<Index>,
                  "ConcurrentUnionFind: Index must be an unsigned integral type (it subscripts the parent array).");

    explicit ConcurrentUnionFind(std::size_t n_samples)
      : parents_(n_samples) {
        for (std::size_t index = 0; index < n_samples; ++index) {
            parents_[index].store(static_cast<Index>(index), std::memory_order_relaxed);
        }
    }

    ConcurrentUnionFind(const ConcurrentUnionFind&) = delete;

    // Representative of `index`, with path halving through compare-and-swap so concurrent lookups also
    // shorten the tree.
    auto find(Index index) const -> Index {
        while (true) {
            const auto parent = parents_[index].load(std::memory_order_relaxed);

            if (parent == index) {
                return index;
            }
            const auto grandparent = parents_[parent].load(std::memory_order_relaxed);

            if (grandparent == parent) {
                return parent;
            }
            auto expected = parent;
            parents_[index].compare_exchange_weak(expected, grandparent, std::memory_order_relaxed);
            index = grandparent;
        }
    }

    // Link the components of the two indices, the smaller representative becoming the root.
    void merge(Index index_1, Index index_2) {
        while (true) {
            auto root_1 = find(index_1);
            auto root_2 = find(index_2);

            if (root_1 == root_2) {
                return;
            }
            if (root_1 > root_2) {
                std::swap(root_1, root_2);
            }
            // root_2 is a root, so its parent is itself; link it under the smaller root_1
            auto expected = root_2;

            if (parents_[root_2].compare_exchange_strong(expected, root_1, std::memory_order_relaxed)) {
                return;
            }
            // another thread linked root_2 first: retry with the new roots
        }
    }

    auto n_samples() const -> std::size_t {
        return parents_.size();
    }

  private:
    mutable std::vector<std::atomic<Index>> parents_;
};

}  // namespace ffcl::datastruct
