#pragma once

// The JSON file writer the two tree serialisers share.
//
// Both trees build the same thing: one JSON object, parsed into a document and then written to a file
// through an output stream. Only the contents of the object differ, so the caller fills it in through a
// callback.

#include "rapidjson/document.h"
#include "rapidjson/ostreamwrapper.h"
#include "rapidjson/stringbuffer.h"
#include "rapidjson/writer.h"

#include <concepts>
#include <filesystem>
#include <fstream>

namespace ffcl::common {

// Write one JSON object to `filepath`. `fill` receives the writer and writes the members of the object;
// the braces around it are added here.
template <typename Fill>
    requires std::invocable<const Fill&, rapidjson::Writer<rapidjson::StringBuffer>&>
void write_json_file(const std::filesystem::path& filepath, const Fill& fill) {
    rapidjson::StringBuffer buffer;
    rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);

    writer.StartObject();
    fill(writer);
    writer.EndObject();

    rapidjson::Document document;
    document.Parse(buffer.GetString());

    std::ofstream output_file(filepath);

    rapidjson::OStreamWrapper           output_stream_wrapper(output_file);
    rapidjson::Writer<rapidjson::OStreamWrapper> file_writer(output_stream_wrapper);

    document.Accept(file_writer);

    output_file.close();
}

}  // namespace ffcl::common
