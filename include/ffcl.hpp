#pragma once

// The clustering library: every part below. The range images and their segmentation are not included; they
// have their own umbrellas, `ffcl/range_image` and `ffcl/range_segmentation`.

// Umbrella header: include this instead of the individual headers below. Each part also has its own
// umbrella (`ffcl/common`, `ffcl/datastruct`, `ffcl/search`, `ffcl/dbscan`, `ffcl/hdbscan`,
// `ffcl/kmeans`, `ffcl/kmedoids`) for a translation unit that only needs that part.

#include "ffcl/common.hpp"
#include "ffcl/datastruct.hpp"
#include "ffcl/dbscan.hpp"
#include "ffcl/hdbscan.hpp"
#include "ffcl/kmeans.hpp"
#include "ffcl/kmedoids.hpp"
#include "ffcl/search.hpp"
