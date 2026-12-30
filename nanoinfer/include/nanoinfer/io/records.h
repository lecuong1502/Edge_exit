#pragma once

// Reading the JSONL data files that a manifest lists (docs/SPEC.md §6). CUDA-free.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "nanoinfer/io/json.h"

namespace nanoinfer::io {

// The text of file `name` of `dir`, if it still has the SHA-256 that `files`, from the directory's
// manifest, records. Throws std::runtime_error, naming the manifest, if it does not.
std::string read_listed(const std::filesystem::path& dir,
                        const std::map<std::string, std::string>& files, const std::string& name);

// Calls f(record) for each line of `text`, the contents of `path`. A std::runtime_error it throws
// gets the file and line number in front.
void each_record(const std::filesystem::path& path, std::string_view text,
                 const std::function<void(const JsonValue&)>& f);

// The fields that say which trace a record is about.
std::uint32_t record_query_id(const JsonValue& record);
std::optional<std::uint64_t> record_seed(const JsonValue& record);
// An array of token IDs, each a non-negative 32-bit integer.
std::vector<std::int32_t> record_token_ids(const JsonValue& array);

}  // namespace nanoinfer::io
