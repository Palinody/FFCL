#pragma once

// The tree search: searchers, traversers, buffers and the closest pair of samples.

// Umbrella header: include this instead of the individual headers below.

#include "ffcl/search/ClosestPairOfSamples.hpp"
#include "ffcl/search/Search.hpp"
#include "ffcl/search/Traverser.hpp"
#include "ffcl/search/TreeTraverser.hpp"
#include "ffcl/search/buffer/EdgesBuffer.hpp"
#include "ffcl/search/buffer/StaticBuffer.hpp"
#include "ffcl/search/buffer/Unsorted.hpp"
#include "ffcl/search/buffer/WithMemory.hpp"
#include "ffcl/search/buffer/WithUnionFind.hpp"
