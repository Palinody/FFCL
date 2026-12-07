#pragma once

// The shared utilities: parallel helpers, algorithms, math, statistics and JSON.

// Umbrella header: include this instead of the individual headers below.

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Json.hpp"
#include "ffcl/common/Parallel.hpp"
#include "ffcl/common/Timer.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/common/algorithms/NthNearest.hpp"
#include "ffcl/common/algorithms/RestartDriver.hpp"
#include "ffcl/common/algorithms/Sorting.hpp"
#include "ffcl/common/math/Arithmetic.hpp"
#include "ffcl/common/math/Comparison.hpp"
#include "ffcl/common/math/Finite.hpp"
#include "ffcl/common/math/Infinity.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/common/math/heuristics/SilhouetteMethod.hpp"
#include "ffcl/common/math/linear_algebra/Translation.hpp"
#include "ffcl/common/math/linear_algebra/Transpose.hpp"
#include "ffcl/common/math/random/Distributions.hpp"
#include "ffcl/common/math/random/Sampling.hpp"
#include "ffcl/common/math/random/VosesAliasMethod.hpp"
#include "ffcl/common/math/statistics/Statistics.hpp"
