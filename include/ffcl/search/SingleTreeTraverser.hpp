#pragma once

// The single-tree traversal strategy over a reference tree.
//
// A traverser is what an algorithm takes when it needs to search a tree: it holds the indexer and answers the
// buffer query. `SingleTreeTraverser` does one search at a time, descending the reference tree against the
// buffer's bound. `DualTreeTraverser` derives from it and adds the dual-tree shortest-edge step.
//
// The strategy is a template argument, so switching it costs nothing at run time and does not change the rest
// of the call site. The traverser owns the indexer and validates the queries.

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/Finite.hpp"

#include "ffcl/datastruct/bounds/Box.hpp"

#include "ffcl/search/buffer/StaticBuffer.hpp"

#include <concepts>
#include <cstddef>
#include <ranges>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace ffcl::search {

// A search buffer: anything that derives from `buffer::StaticBuffer`.
template <typename Buffer>
concept search_buffer =
    std::derived_from<std::remove_cvref_t<Buffer>, buffer::StaticBuffer<std::remove_cvref_t<Buffer>>>;

// A batch of search buffers: a range of them.
template <typename Batch>
concept search_buffer_batch = std::ranges::range<std::remove_cvref_t<Batch>> &&
                              search_buffer<std::ranges::range_value_t<std::remove_cvref_t<Batch>>>;

// What a traverser needs from its reference indexer (a `KDTree`): the index and feature types, the samples
// view, the node pointer, and the accessors the traversal reads.
template <typename T>
concept tree_indexer = requires(const T& indexer, std::size_t sample_index) {
    typename T::IndexType;
    typename T::DataType;
    typename T::IndicesSpanType;
    typename T::SamplesViewType;
    typename T::NodePtr;
    {indexer.n_samples()}->std::convertible_to<std::size_t>;
    {indexer.n_features()}->std::convertible_to<std::size_t>;
    {indexer.root()}->std::same_as<typename T::NodePtr>;
    {indexer.samples()}->std::same_as<const typename T::SamplesViewType&>;
    {indexer.features(sample_index)};
    {indexer.samples_in_tree_order()}->std::same_as<typename T::IndicesSpanType>;
};

// The single-tree strategy: one search at a time, descending the reference tree against the buffer's bound.
template <tree_indexer Indexer>
class SingleTreeTraverser {
  public:
    using IndexerType     = Indexer;
    using IndexType       = typename Indexer::IndexType;
    using DataType        = typename Indexer::DataType;
    using IndicesSpanType = typename Indexer::IndicesSpanType;
    using SamplesViewType = typename Indexer::SamplesViewType;
    using NodePtr         = typename Indexer::NodePtr;

    static_assert(sample_index<IndexType>,
                  "SingleTreeTraverser: the indexer's indices must be of an unsigned integral type.");
    static_assert(tree_feature_value<DataType>,
                  "SingleTreeTraverser: the indexer's samples must be floating point or signed integral.");

    static_assert(tree_samples_view<SamplesViewType>,
                  "SingleTreeTraverser: the indexer's samples must be a samples view (rank-2 row-major ffcl::mdspan).");

    explicit SingleTreeTraverser(const Indexer& indexer);

    explicit SingleTreeTraverser(Indexer&& indexer) noexcept;

    auto n_samples() const -> std::size_t;

    auto n_features() const -> std::size_t;

    auto samples() const -> const SamplesViewType&;

    auto root() const -> NodePtr;

    auto indexer() const -> const IndexerType&;

    auto features(std::size_t sample_index) const;

    auto samples_in_tree_order() const -> IndicesSpanType;

    template <search_buffer Buffer>
    auto operator()(Buffer&& buffer) const -> std::remove_cvref_t<Buffer>;

    template <search_buffer_batch Batch>
    auto operator()(Batch&& buffer_batch) const -> std::remove_cvref_t<Batch>;

  protected:
    // The raw single-tree walk. The buffer queries above go through it; `DualTreeTraverser` adds the dual
    // walk on top.
    template <typename Buffer>
    void single_tree_traversal(NodePtr node, Buffer& buffer) const;

  private:
    // Throws `std::invalid_argument` when the query point cannot be searched:
    //  - it has another feature count than the tree (always checked: it would be read past its end or
    //    truncated);
    //  - with FFCL_VALIDATE_INPUT, a NaN or infinite coordinate: it has no nearest neighbour, and a NaN never
    //    compares below a bound, so the search would return an arbitrary answer;
    //  - with FFCL_VALIDATE_INPUT and integral features, a squared Manhattan distance to the tree's samples that
    //    overflows the feature type: the tree's own check bounds the distances between its samples, not from a
    //    query anywhere.
    // O(d) per query.
    template <typename Buffer>
    void validate_query(const Buffer& buffer) const;

    Indexer indexer_;
};

template <tree_indexer Indexer>
SingleTreeTraverser(Indexer) -> SingleTreeTraverser<Indexer>;

template <tree_indexer Indexer>
SingleTreeTraverser<Indexer>::SingleTreeTraverser(const Indexer& indexer)
  : indexer_{indexer} {}

template <tree_indexer Indexer>
SingleTreeTraverser<Indexer>::SingleTreeTraverser(Indexer&& indexer) noexcept
  : indexer_{std::move(indexer)} {}

template <tree_indexer Indexer>
auto SingleTreeTraverser<Indexer>::n_samples() const -> std::size_t {
    return indexer_.n_samples();
}

template <tree_indexer Indexer>
auto SingleTreeTraverser<Indexer>::n_features() const -> std::size_t {
    return indexer_.n_features();
}

template <tree_indexer Indexer>
auto SingleTreeTraverser<Indexer>::samples() const -> const SamplesViewType& {
    return indexer_.samples();
}

template <tree_indexer Indexer>
auto SingleTreeTraverser<Indexer>::root() const -> NodePtr {
    return indexer_.root();
}

template <tree_indexer Indexer>
auto SingleTreeTraverser<Indexer>::indexer() const -> const IndexerType& {
    return indexer_;
}

template <tree_indexer Indexer>
auto SingleTreeTraverser<Indexer>::features(const std::size_t sample_index) const {
    return indexer_.features(sample_index);
}

template <tree_indexer Indexer>
auto SingleTreeTraverser<Indexer>::samples_in_tree_order() const -> IndicesSpanType {
    return indexer_.samples_in_tree_order();
}

template <tree_indexer Indexer>
template <search_buffer Buffer>
auto SingleTreeTraverser<Indexer>::operator()(Buffer&& forwarded_buffer) const -> std::remove_cvref_t<Buffer> {
    auto buffer = std::forward<Buffer>(forwarded_buffer);

    validate_query(buffer);

    single_tree_traversal(indexer_.root(), buffer);

    return buffer;
}

template <tree_indexer Indexer>
template <search_buffer_batch Batch>
auto SingleTreeTraverser<Indexer>::operator()(Batch&& forwarded_buffer_batch) const -> std::remove_cvref_t<Batch> {
    auto buffer_batch = std::forward<Batch>(forwarded_buffer_batch);

    for (const auto& buffer : buffer_batch) {
        validate_query(buffer);
    }
    for (auto& buffer : buffer_batch) {
        single_tree_traversal(indexer_.root(), buffer);
    }
    return buffer_batch;
}

template <tree_indexer Indexer>
template <typename Buffer>
void SingleTreeTraverser<Indexer>::single_tree_traversal(NodePtr reference_node, Buffer& buffer) const {
    // Only leaves own samples: an internal node's pivot lives in a leaf, so its own index range is empty
    // and scanning it would be a call per node for nothing.
    if (reference_node->is_leaf()) {
        buffer.partial_search(reference_node->indices_, indexer_.samples());
        return;
    }
    // Visit the child on the query's side first, then the other one only if the buffer's current bound can still
    // reach it. The recursion returns through the call stack instead of through parent links.
    const auto closest_child = reference_node->select_closest_child(buffer.centroid());

    single_tree_traversal(closest_child, buffer);

    // the sibling of the child just visited, not of this node: `select_sibling_node` answers for the node it is
    // called on
    if (const auto sibling_node = closest_child->select_sibling_node(buffer)) {
        single_tree_traversal(sibling_node, buffer);
    }
}

template <tree_indexer Indexer>
template <typename Buffer>
void SingleTreeTraverser<Indexer>::validate_query(const Buffer& buffer) const {
    const auto query = buffer.centroid();

    if (std::ranges::size(query) != indexer_.n_features()) {
        throw std::invalid_argument("FFCL: the query has another feature count than the tree it searches.");
    }
#if FFCL_VALIDATE_INPUT == 1
    for (const auto& value : query) {
        if (!common::is_finite_value(value)) {
            throw std::invalid_argument(
                "FFCL: a query coordinate is NaN or infinite. Filter non-finite queries before searching; see "
                "the 'Non-finite input' section of the README.");
        }
    }
    if constexpr (std::is_integral_v<DataType> && requires { indexer_.bound(); }) {
        if (!indexer_.samples_in_tree_order().empty() &&
            !datastruct::bounds::squared_manhattan_diameter_fits(indexer_.bound(), query)) {
            throw std::invalid_argument(
                "FFCL: the query's squared Manhattan distance to the samples overflows the feature type. Use a "
                "wider feature type or floating point.");
        }
    }
#endif
}

}  // namespace ffcl::search
