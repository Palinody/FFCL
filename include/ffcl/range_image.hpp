#pragma once

// The 2.5D range image: the sensor geometries (spherical and pinhole), the rank-2 range and mask views, the pixel
// stencil and the neighbourhood lookups.

// Umbrella header: include this instead of the individual headers below.

#include "ffcl/datastruct/range_image/PinholeGeometry.hpp"
#include "ffcl/datastruct/range_image/PixelNeighbourhood.hpp"
#include "ffcl/datastruct/range_image/PixelStencil.hpp"
#include "ffcl/datastruct/range_image/RangeGeometry.hpp"
#include "ffcl/datastruct/range_image/RangeImage.hpp"
#include "ffcl/datastruct/range_image/SensorGeometry.hpp"
