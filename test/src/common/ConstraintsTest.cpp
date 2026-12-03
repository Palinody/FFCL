#include <gtest/gtest.h>

#include "ffcl/common/Constraints.hpp"

#include <cstddef>
#include <cstdint>
#include <list>
#include <ranges>
#include <utility>
#include <vector>

// The concepts are compile-time rules, so the assertions here are `static_assert`s: the test exists to
// state, in one place, which types each rule accepts and which it rejects. A change that widens or narrows
// an interface has to change this file too.

namespace {

// --- feature values ---------------------------------------------------------------------------------

static_assert(ffcl::feature_value<float>);
static_assert(ffcl::feature_value<double>);
static_assert(ffcl::feature_value<int>);
static_assert(ffcl::feature_value<unsigned>);
static_assert(ffcl::feature_value<const float>);
static_assert(!ffcl::feature_value<bool>);
static_assert(!ffcl::feature_value<char*>);
static_assert(!ffcl::feature_value<std::vector<float>>);

// A tree indexes floating point and signed integral features. Unsigned features are rejected because the
// query routing takes the absolute value of `query - cut`, which wraps around for them.
static_assert(ffcl::tree_feature_value<float>);
static_assert(ffcl::tree_feature_value<int>);
static_assert(!ffcl::tree_feature_value<unsigned>);
static_assert(!ffcl::tree_feature_value<bool>);

// The clustering algorithms take averages and square roots, and they mark "no distance yet" with the
// type's infinity, so they need floating point features.
static_assert(ffcl::floating_feature_value<float>);
static_assert(ffcl::floating_feature_value<double>);
static_assert(!ffcl::floating_feature_value<int>);

// --- indices and labels -----------------------------------------------------------------------------

static_assert(ffcl::sample_index<std::size_t>);
static_assert(ffcl::sample_index<std::uint32_t>);
static_assert(!ffcl::sample_index<int>);
static_assert(!ffcl::sample_index<bool>);

// The buffers, the union-find, DBSCAN and the MST hard-wire `std::size_t`.
static_assert(ffcl::size_index<std::size_t>);
static_assert(!ffcl::size_index<std::uint32_t>);

static_assert(ffcl::cluster_label<int>);
static_assert(ffcl::cluster_label<std::size_t>);
static_assert(!ffcl::cluster_label<bool>);
static_assert(!ffcl::cluster_label<float>);

// --- iterators --------------------------------------------------------------------------------------

using FloatIterator    = std::vector<float>::iterator;
using FloatConstIt     = std::vector<float>::const_iterator;
using IntIterator      = std::vector<int>::iterator;
using UnsignedIterator = std::vector<unsigned>::iterator;
using SizeIterator     = std::vector<std::size_t>::iterator;
using ListIterator     = std::list<float>::iterator;

static_assert(ffcl::samples_iterator<FloatIterator>);
static_assert(ffcl::samples_iterator<FloatConstIt>);
static_assert(ffcl::samples_iterator<IntIterator>);
// a list iterator is not random access, which every distance kernel needs
static_assert(!ffcl::samples_iterator<ListIterator>);
// the value type has to be a feature value
static_assert(!ffcl::samples_iterator<std::vector<bool>::iterator>);

static_assert(ffcl::tree_samples_iterator<FloatIterator>);
static_assert(ffcl::tree_samples_iterator<IntIterator>);
static_assert(!ffcl::tree_samples_iterator<UnsignedIterator>);

static_assert(ffcl::floating_samples_iterator<FloatIterator>);
static_assert(!ffcl::floating_samples_iterator<IntIterator>);

static_assert(ffcl::indices_iterator<SizeIterator>);
static_assert(ffcl::indices_iterator<std::vector<std::uint32_t>::iterator>);
static_assert(ffcl::mutable_indices_iterator<SizeIterator>);
static_assert(ffcl::size_indices_iterator<SizeIterator>);
static_assert(!ffcl::size_indices_iterator<std::vector<std::uint32_t>::iterator>);
static_assert(!ffcl::indices_iterator<FloatIterator>);

// --- ranges -----------------------------------------------------------------------------------------

static_assert(ffcl::feature_range<std::vector<float>>);
static_assert(ffcl::feature_range<std::list<int>>);
static_assert(!ffcl::feature_range<std::vector<bool>>);
static_assert(ffcl::floating_feature_range<std::vector<double>>);
static_assert(!ffcl::floating_feature_range<std::vector<int>>);
static_assert(ffcl::sample_index_range<std::vector<std::size_t>>);
static_assert(!ffcl::sample_index_range<std::vector<int>>);
static_assert(ffcl::cluster_label_range<std::vector<int>>);
static_assert(ffcl::sized_feature_range<std::vector<float>>);
// a filtered view is a feature range whose size is not known in constant time
static_assert(ffcl::feature_range<decltype(std::declval<std::vector<float>&>() | std::views::filter([](float) {
                                                      return true;
                                                  }))>);
static_assert(!ffcl::sized_feature_range<decltype(std::declval<std::vector<float>&>() | std::views::filter([](float) {
                                                                   return true;
                                                               }))>);

}  // namespace

// The file is a compile-time check; this keeps the test target non-empty and reports it in the run.
TEST(ConstraintsTest, TheConceptsAreCheckedAtCompileTime) {
    SUCCEED();
}
