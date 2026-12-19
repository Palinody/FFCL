#pragma once

// The JSON file writer the two tree serialisers share.
//
// Both trees build the same thing: one JSON object written to a file. Only the contents of the object differ, so
// the caller fills it in through a callback.

// rapidjson's internal/stack.h uses ssize_t, which MSVC does not define. It is the signed counterpart of
// size_t, and SSIZE_T is the same type on Windows.
#if defined(_MSC_VER)
#include <BaseTsd.h>
using ssize_t = SSIZE_T;
#endif

#include "rapidjson/document.h"
#include "rapidjson/ostreamwrapper.h"
#include "rapidjson/stringbuffer.h"
#include "rapidjson/writer.h"

#include <filesystem>
#include <fstream>
#include <ios>

namespace ffcl::common {

// Write one JSON object to `filepath`. `fill` receives the writer and writes the members of the object;
// the braces around it are added here.
template <typename Fill>
void write_json_file(const std::filesystem::path& filepath, const Fill& fill) {
    rapidjson::StringBuffer                    buffer;
    rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);

    writer.StartObject();
    fill(writer);
    writer.EndObject();

    // The buffer already holds the compact JSON text. It used to be parsed into a document and written out again,
    // which changed nothing but recursed once per nesting level in both rapidjson's reader and its writer: a single
    // linkage tree as deep as it has samples overflowed the call stack there.
    std::ofstream output_file(filepath);

    output_file.write(buffer.GetString(), static_cast<std::streamsize>(buffer.GetSize()));

    output_file.close();
}

}  // namespace ffcl::common
