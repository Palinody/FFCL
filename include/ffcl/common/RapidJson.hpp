#pragma once

// The vendored rapidjson, for the tree serialisers.
//
// Every FFCL header reaches rapidjson through this one. It is marked as a system header, and so is
// everything it includes: rapidjson is third-party code, and a diagnostic in it must not fail the
// -Werror build of a project that includes FFCL.
//
// The headers live under ffcl/third_party/ rather than at the root of the include directory, so an
// installed FFCL never shadows a system-wide rapidjson.

#if defined(__GNUC__)
#pragma GCC system_header
#endif

#include "ffcl/third_party/rapidjson/document.h"
#include "ffcl/third_party/rapidjson/istreamwrapper.h"
#include "ffcl/third_party/rapidjson/ostreamwrapper.h"
#include "ffcl/third_party/rapidjson/stream.h"
#include "ffcl/third_party/rapidjson/stringbuffer.h"
#include "ffcl/third_party/rapidjson/writer.h"
