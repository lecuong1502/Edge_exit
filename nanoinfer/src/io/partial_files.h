#pragma once

// What OutputDir and AnswerCache share: files of a run that goes on, and comparing the manifest it
// will write with the one an earlier run left.

#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>

#include "nanoinfer/io/manifest.h"

namespace nanoinfer::io {

// <path>.partial, the name of a file until the run is complete.
std::filesystem::path partial(const std::filesystem::path& path);

std::string read_text(const std::filesystem::path& path);

// Throws std::runtime_error unless the manifest at `path` is what `want` makes of its created_at
// and `files`. The message names the first field that differs, after `what` ("holds an interrupted
// run").
void check_same_manifest(const std::filesystem::path& path, const ManifestText& want,
                         const std::map<std::string, std::string>& files, const std::string& what);

}  // namespace nanoinfer::io
