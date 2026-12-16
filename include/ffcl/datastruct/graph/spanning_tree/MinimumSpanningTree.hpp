#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/math/Infinity.hpp"

#include <algorithm>
#include <tuple>
#include <vector>

#include <iostream>

namespace ffcl::datastruct::mst {

template <typename Index, typename Distance>
using Edge = std::tuple<Index, Index, Distance>;

template <typename Index, typename Distance>
using EdgesList = std::vector<Edge<Index, Distance>>;

template <typename Index, typename Distance>
constexpr auto make_edge(const Index& index_1, const Index& index_2, const Distance& distance) {
    return std::make_tuple(index_1, index_2, distance);
}

// The "no edge yet" marker: its weight is infinity, which only exists for floating point weights.
template <typename Index, typename Distance>
requires floating_feature_value<Distance> constexpr auto make_infinity_edge() {
    return make_edge(common::infinity<Index>(), common::infinity<Index>(), common::infinity<Distance>());
}

// Orders the edges by weight. Edges of the same weight keep their order: the single linkage tree built from them
// then does not depend on the standard library's sort, whose order for equal elements is unspecified.
template <typename Index, typename Distance>
auto sort(EdgesList<Index, Distance>&& mst) {
    std::ranges::stable_sort(mst, std::ranges::less{}, [](const Edge<Index, Distance>& edge) {
        return std::get<2>(edge);
    });

    return mst;
}

template <typename Index, typename Distance>
auto sort_copy(const EdgesList<Index, Distance>& mst) {
    return sort(EdgesList<Index, Distance>(mst));
}

template <typename Index, typename Distance>
void print(const EdgesList<Index, Distance>& mst) {
    std::cout << "Minimum Spanning Tree (MST):\n";

    for (const auto& edge : mst) {
        std::cout << "(" << std::get<0>(edge) << ", " << std::get<1>(edge) << ", " << std::get<2>(edge) << "), \n";
    }
    std::cout << "\n";
}

}  // namespace ffcl::datastruct::mst
