#pragma once

// The vendored rapidjson, for the tree serialisers.
//
// Every FFCL header reaches rapidjson through this one. It is marked as a system header, and so is
// everything it includes: rapidjson is third-party code, and a diagnostic in it must not fail the
// -Werror build of a project that includes FFCL.

#if defined(__GNUC__)
#pragma GCC system_header
#endif

#include "rapidjson/document.h"
#include "rapidjson/istreamwrapper.h"
#include "rapidjson/ostreamwrapper.h"
#include "rapidjson/stream.h"
#include "rapidjson/stringbuffer.h"
#include "rapidjson/writer.h"
