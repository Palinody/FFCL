#pragma once

// Shortest outgoing edge of every component, kept in a flat array indexed by the component
// representative.
//
// A Boruvka step produces one candidate per component, from one buffer or from several buffers that ran
// on different threads. Both cases reduce into this container: `offer` keeps the lighter of two edges
// for the same component, and `components` lists the components that have one, so a step never has to
// scan the whole array. The list keeps insertion order, which makes the merge order reproducible.

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/math/Finite.hpp"
#include "ffcl/common/math/Infinity.hpp"
#include "ffcl/datastruct/graph/spanning_tree/MinimumSpanningTree.hpp"

#include <algorithm>
#include <cstddef>
#include <tuple>
#include <vector>

namespace ffcl::datastruct::mst {

template <typename Index, typename Distance>
class ComponentShortestEdges {
  public:
    using EdgeType = Edge<Index, Distance>;

    static_assert(sample_index<Index>, "ComponentShortestEdges: Index must be an unsigned integral type.");
    static_assert(floating_feature_value<Distance>,
                  "ComponentShortestEdges: Distance must be floating point (an edge starts at infinity).");

    // `n_components` is the number of samples: a component representative is always a sample index.
    explicit ComponentShortestEdges(std::size_t n_components)
      : edges_(n_components, make_infinity_edge<Index, Distance>())
      , has_edge_(n_components, 0) {}

    // Drop every candidate. Only the components that actually hold one are touched, so this is
    // proportional to the number of components of the previous step and not to the sample count.
    void clear() {
        for (const auto& component : components_) {
            edges_[component]    = make_infinity_edge<Index, Distance>();
            has_edge_[component] = 0;
        }
        components_.clear();
    }

    // Keep `edge` for `component` if it is lighter than the one already stored. An infinite or NaN weight is no
    // edge: a search that found nothing returns one with no endpoints, so it is dropped before its component index
    // is even read. The weight is tested on its bits: under -ffast-math a comparison with infinity folds to true
    // and the endpoint-less edge would reach the merge.
    void offer(Index component, const EdgeType& edge) {
        if (!common::is_finite_value(std::get<2>(edge))) {
            return;
        }
        if (!has_edge_[component]) {
            has_edge_[component] = 1;
            components_.emplace_back(component);
        }
        if (std::get<2>(edge) < std::get<2>(edges_[component])) {
            edges_[component] = edge;
        }
    }

    auto components() const -> const std::vector<Index>& {
        return components_;
    }

    auto edge(Index component) const -> const EdgeType& {
        return edges_[component];
    }

    auto has_edge(Index component) const -> bool {
        return has_edge_[component] != 0;
    }

    auto empty() const -> bool {
        return components_.empty();
    }

    auto size() const -> std::size_t {
        return components_.size();
    }

    // The stored edges, in the order their components were first offered one.
    auto edges() const -> std::vector<EdgeType> {
        auto result = std::vector<EdgeType>{};
        result.reserve(components_.size());

        for (const auto& component : components_) {
            result.emplace_back(edges_[component]);
        }
        return result;
    }

  private:
    std::vector<EdgeType> edges_;
    std::vector<char>     has_edge_;
    std::vector<Index>    components_;
};

}  // namespace ffcl::datastruct::mst
