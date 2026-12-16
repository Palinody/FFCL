#pragma once

// The single-tree traversal strategy over a reference tree.
//
// A traverser is what an algorithm takes when it needs to search a tree: it owns the indexer and answers the
// buffer query. `SingleTreeTraverser` does one search at a time, descending the reference tree against the
// buffer's bound. `DualTreeTraverser` derives from it and adds the dual-tree shortest-edge step.
//
// The strategy is a template argument, so switching it costs nothing at run time and does not change the rest
// of the call site. The traverser owns the indexer by value and validates the queries.

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/math/Finite.hpp"

#include "ffcl/datastruct/bounds/BoxDistances.hpp"

#include "ffcl/search/buffer/StaticBuffer.hpp"

#include <cstddef>
#include <iterator>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace ffcl::search {

template <typename Indexer>
class SingleTreeTraverser {
  public:
    // The indexer this traverser carries. An algorithm templated on the traverser alone pulls the indexer,
    // and the types derived from it, out through this alias.
    using IndexerType = Indexer;

    static_assert(common::is_tree_index_v<Indexer>,
                  "SingleTreeTraverser: Indexer must be a tree index (IndexType, DataType, the iterator types, "
                  "NodePtr, n_samples(), n_features(), root() and features_range_first()/last())");

    using IndexType = typename Indexer::IndexType;
    using DataType  = typename Indexer::DataType;

    static_assert(std::is_trivial_v<IndexType>, "SingleTreeTraverser: IndexType must be trivial.");
    static_assert(std::is_trivial_v<DataType>, "SingleTreeTraverser: DataType must be trivial.");

    using IndicesIteratorType = typename Indexer::IndicesIteratorType;
    using SamplesIteratorType = typename Indexer::SamplesIteratorType;

    static_assert(common::is_iterator<IndicesIteratorType>::value,
                  "SingleTreeTraverser: IndicesIteratorType is not an iterator");
    static_assert(common::is_iterator<SamplesIteratorType>::value,
                  "SingleTreeTraverser: SamplesIteratorType is not an iterator");

    using NodePtr = typename Indexer::NodePtr;

    static_assert(common::is_raw_or_smart_ptr<NodePtr>, "SingleTreeTraverser: NodePtr is not a raw or smart pointer");

    explicit SingleTreeTraverser(const Indexer& indexer);

    explicit SingleTreeTraverser(Indexer&& indexer) noexcept;

    std::size_t n_samples() const;

    std::size_t n_features() const;

    constexpr auto begin() const;

    constexpr auto end() const;

    constexpr auto cbegin() const;

    constexpr auto cend() const;

    constexpr auto root() const;

    auto indexer() const -> const IndexerType&;

    constexpr auto features_range_first(std::size_t sample_index) const;

    constexpr auto features_range_last(std::size_t sample_index) const;

    template <typename ForwardedBuffer,
              typename std::enable_if_t<!common::is_iterable_v<ForwardedBuffer> &&
                                            common::is_crtp_of<ForwardedBuffer, buffer::StaticBuffer>::value,
                                        bool> = true>
    ForwardedBuffer operator()(ForwardedBuffer&& forwarded_buffer) const;

    template <
        typename ForwardedBufferBatch,
        typename std::enable_if_t<common::is_iterable_of_static_base<ForwardedBufferBatch, buffer::StaticBuffer>::value,
                                  bool> = true>
    ForwardedBufferBatch operator()(ForwardedBufferBatch&& forwarded_buffer_batch) const;

  private:
    // The walk: descend the reference tree against the buffer's bound and let it keep its candidates.
    template <typename Buffer>
    void single_tree_traversal(NodePtr node, Buffer& buffer) const;

    // Throws `std::invalid_argument` when the query point does not have the indexer's feature count: the walk
    // and the leaf scans read `n_features()` coordinates from it, past its end when it is shorter (always on,
    // O(1) for a random-access query).
    template <typename Buffer>
    void validate_query_shape(const Buffer& buffer) const;

    // Throws `std::invalid_argument` when the features are integral and the query is so far from the samples
    // that a squared Manhattan distance to one of them, or a squared gap to one of the boxes, would overflow the
    // feature type (O(d) per query).
    template <typename Buffer>
    void validate_integral_query_range(const Buffer& buffer) const;

    // Throws `std::invalid_argument` when the query point has a NaN or infinite coordinate: it has no
    // nearest neighbour, and a NaN never compares below a bound, so the search would return an arbitrary
    // answer (O(d) per query).
    template <typename Buffer>
    static void validate_finite_query(const Buffer& buffer);

    Indexer indexer_;
};

template <typename Indexer>
SingleTreeTraverser(Indexer) -> SingleTreeTraverser<Indexer>;

template <typename Indexer>
SingleTreeTraverser<Indexer>::SingleTreeTraverser(const Indexer& indexer)
  : indexer_{indexer} {}

template <typename Indexer>
SingleTreeTraverser<Indexer>::SingleTreeTraverser(Indexer&& indexer) noexcept
  : indexer_{std::move(indexer)} {}

template <typename Indexer>
std::size_t SingleTreeTraverser<Indexer>::n_samples() const {
    return indexer_.n_samples();
}

template <typename Indexer>
std::size_t SingleTreeTraverser<Indexer>::n_features() const {
    return indexer_.n_features();
}

template <typename Indexer>
constexpr auto SingleTreeTraverser<Indexer>::begin() const {
    return indexer_.cbegin();
}

template <typename Indexer>
constexpr auto SingleTreeTraverser<Indexer>::end() const {
    return indexer_.cend();
}

template <typename Indexer>
constexpr auto SingleTreeTraverser<Indexer>::cbegin() const {
    return indexer_.cbegin();
}

template <typename Indexer>
constexpr auto SingleTreeTraverser<Indexer>::cend() const {
    return indexer_.cend();
}

template <typename Indexer>
constexpr auto SingleTreeTraverser<Indexer>::root() const {
    return indexer_.root();
}

template <typename Indexer>
auto SingleTreeTraverser<Indexer>::indexer() const -> const IndexerType& {
    return indexer_;
}

template <typename Indexer>
constexpr auto SingleTreeTraverser<Indexer>::features_range_first(std::size_t sample_index) const {
    return indexer_.features_range_first(sample_index);
}

template <typename Indexer>
constexpr auto SingleTreeTraverser<Indexer>::features_range_last(std::size_t sample_index) const {
    return indexer_.features_range_last(sample_index);
}

template <typename Indexer>
template <typename ForwardedBuffer,
          typename std::enable_if_t<!common::is_iterable_v<ForwardedBuffer> &&
                                        common::is_crtp_of<ForwardedBuffer, buffer::StaticBuffer>::value,
                                    bool>>
ForwardedBuffer SingleTreeTraverser<Indexer>::operator()(ForwardedBuffer&& forwarded_buffer) const {
    validate_query_shape(forwarded_buffer);
#if FFCL_VALIDATE_INPUT == 1
    validate_finite_query(forwarded_buffer);
    validate_integral_query_range(forwarded_buffer);
#endif

    auto buffer = std::forward<ForwardedBuffer>(forwarded_buffer);

    single_tree_traversal(indexer_.root(), buffer);

    return buffer;
}

template <typename Indexer>
template <typename ForwardedBufferBatch,
          typename std::
              enable_if_t<common::is_iterable_of_static_base<ForwardedBufferBatch, buffer::StaticBuffer>::value, bool>>
ForwardedBufferBatch SingleTreeTraverser<Indexer>::operator()(ForwardedBufferBatch&& forwarded_buffer_batch) const {
    for (const auto& buffer : forwarded_buffer_batch) {
        validate_query_shape(buffer);
#if FFCL_VALIDATE_INPUT == 1
        validate_finite_query(buffer);
        validate_integral_query_range(buffer);
#endif
    }
    auto buffer_batch = std::forward<ForwardedBufferBatch>(forwarded_buffer_batch);

    // the queries were validated above, so the walk is called directly rather than through the single-buffer
    // overload, which would validate them a second time
    for (auto& buffer : buffer_batch) {
        single_tree_traversal(indexer_.root(), buffer);
    }
    return buffer_batch;
}

template <typename Indexer>
template <typename Buffer>
void SingleTreeTraverser<Indexer>::single_tree_traversal(NodePtr reference_node, Buffer& buffer) const {
    // Only leaves own samples: an internal node's pivot lives in a leaf, so its own index range is empty
    // and scanning it would be a call per node for nothing.
    if (reference_node->is_leaf()) {
        buffer.partial_search(reference_node->indices_range_.first(),
                              reference_node->indices_range_.last(),
                              indexer_.begin(),
                              indexer_.end(),
                              indexer_.n_features());
        return;
    }
    // Visit the child on the query's side first, then the other one only if the buffer's current bound can
    // still reach it. Same visiting order and same pruning test as the descend-then-climb traversal this
    // replaces, without the climb: the recursion returns through the call stack instead of through parent
    // links.
    const auto closest_child = reference_node->select_closest_child(buffer.centroid_begin(), buffer.centroid_end());

    single_tree_traversal(closest_child, buffer);

    // the sibling of the child just visited, not of this node: `select_sibling_node` answers for the node
    // it is called on
    if (const auto sibling_node = closest_child->select_sibling_node(buffer)) {
        single_tree_traversal(sibling_node, buffer);
    }
}

template <typename Indexer>
template <typename Buffer>
void SingleTreeTraverser<Indexer>::validate_query_shape(const Buffer& buffer) const {
    const auto n_query_features = std::distance(buffer.centroid_begin(), buffer.centroid_end());

    if (n_query_features < 0 || static_cast<std::size_t>(n_query_features) != indexer_.n_features()) {
        throw std::invalid_argument("FFCL: the query has " + std::to_string(n_query_features) +
                                    " features, the index " + std::to_string(indexer_.n_features()) +
                                    ". A query is one sample: as many features as the indexed samples.");
    }
}

template <typename Indexer>
template <typename Buffer>
void SingleTreeTraverser<Indexer>::validate_integral_query_range(const Buffer& buffer) const {
    using QueryValueType = typename std::iterator_traits<decltype(buffer.centroid_begin())>::value_type;

    if constexpr (std::is_integral_v<DataType> && std::is_integral_v<QueryValueType>) {
        const auto root = indexer_.root();

        if (root && !datastruct::bounds::integral_manhattan_diameter_fits(root->bound_,
                                                                          buffer.centroid_begin(),
                                                                          buffer.centroid_end())) {
            throw std::invalid_argument(
                "FFCL: the integral query is too far from the samples: its squared Manhattan distance to one of "
                "them would overflow the feature type. See 'Requirements and caveats' in the README.");
        }
    }
}

template <typename Indexer>
template <typename Buffer>
void SingleTreeTraverser<Indexer>::validate_finite_query(const Buffer& buffer) {
    for (auto value_it = buffer.centroid_begin(); value_it != buffer.centroid_end(); ++value_it) {
        if (!common::is_finite_value(*value_it)) {
            throw std::invalid_argument(
                "FFCL: a query coordinate is NaN or infinite. Filter non-finite queries before searching; see "
                "the 'Non-finite input' section of the README.");
        }
    }
}

}  // namespace ffcl::search
