#pragma once

#include "ffcl/common/Utils.hpp"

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

template <typename Index, typename Distance>
constexpr auto make_infinity_edge() {
    return make_edge(common::infinity<Index>(), common::infinity<Index>(), common::infinity<Distance>());
}

// Edges are ordered by weight alone, and edges of equal weight keep their order, whatever the standard library: the
// single linkage tree, and HDBSCAN on tied distances, then only depend on the spanning tree. (std::less is not
// specialised for the edge type: an Edge is a std::tuple, and a program may not change std::less for a standard
// type, which would also have changed std::set and std::map of such tuples everywhere.)
template <typename Index, typename Distance>
constexpr bool lighter(const Edge<Index, Distance>& left, const Edge<Index, Distance>& right) {
    return std::get<2>(left) < std::get<2>(right);
}

template <typename Index, typename Distance>
auto sort(EdgesList<Index, Distance>&& mst) {
    std::stable_sort(mst.begin(), mst.end(), lighter<Index, Distance>);

    return mst;
}

template <typename Index, typename Distance>
auto sort_copy(const EdgesList<Index, Distance>& mst) {
    auto mst_copy = mst;

    std::stable_sort(mst_copy.begin(), mst_copy.end(), lighter<Index, Distance>);

    return mst_copy;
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
