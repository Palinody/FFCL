#pragma once

// The tuning constants the grid structures and the grid strategy share.

#include <cstddef>

namespace ffcl::datastruct::grid {

// Above this many features the (2k+1)^d cell neighbourhood grows faster than the tree traversal it
// replaces. At four features the cell side is 0.45 of the radius and the neighbourhood has 7^4 = 2401
// offsets: the 4-D benchmark datasets take 14 to 20 ms on the grid against 5.5 to 10 ms on the tree.
inline constexpr std::size_t kMaxGridFeatures = 3;

// Below this many samples the thread team costs more than the loop it splits.
inline constexpr std::size_t kMinParallelSamples = 1024;

}  // namespace ffcl::datastruct::grid
