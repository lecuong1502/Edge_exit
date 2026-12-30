#include "nanoinfer/io/answers.h"

#include <chrono>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

#include "nanoinfer/io/json.h"
#include "nanoinfer/io/records.h"
#include "partial_files.h"

namespace nanoinfer::io {

namespace {

namespace fs = std::filesystem;

constexpr const char* kAnswers = "answers.jsonl";
const std::map<std::string, std::string> kUnhashed = {{kAnswers, ""}};

AnswerKey answer_key(const JsonValue& r) {
  const std::uint64_t suffix = r.at("exit_suffix_id").as_uint64();
  const AnswerKey key{.query_id = record_query_id(r),
                      .position = r.at("position").as_int64(),
                      .exit_suffix_id = static_cast<std::uint32_t>(suffix)};
  if (key.position < 0) throw std::runtime_error("position is negative");
  if (suffix > std::numeric_limits<std::uint32_t>::max()) {
    throw std::runtime_error("exit_suffix_id does not fit in 32 bits");
  }
  return key;
}

std::string joined(const std::map<AnswerKey, std::string>& lines) {
  std::string text;
  for (const auto& [key, line] : lines) text += line + "\n";
  return text;
}

// Written whole, then renamed, so that a stopped run never leaves part of it.
void replace_file(const fs::path& path, const std::string& text) {
  const fs::path tmp = fs::path(path) += ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    out << text;
    if (!out.flush()) throw std::runtime_error("cannot write " + tmp.string());
  }
  fs::rename(tmp, path);
}

}  // namespace

std::string answer_json(const AnswerRecord& r) {
  JsonWriter w;
  w.begin_object().key("query_id").value(r.key.query_id).key("seed").value_or_null(r.seed);
  w.key("position").value(r.key.position).key("exit_suffix_id").value(r.key.exit_suffix_id);
  w.key("output_ids").array(r.output_ids).key("finish_reason").value(r.finish_reason);
  w.end_object();
  return w.finish();
}

std::vector<AnswerKey> read_answer_requests(const fs::path& path) {
  std::set<AnswerKey> keys;
  each_record(path, read_text(path), [&](const JsonValue& r) { keys.insert(answer_key(r)); });
  return {keys.begin(), keys.end()};
}

AnswerCache::AnswerCache(fs::path dir, ManifestText manifest)
    : dir_(std::move(dir)), manifest_(std::move(manifest)) {
  fs::create_directories(dir_);
  const fs::path data = dir_ / kAnswers, manifest_path = dir_ / "manifest.json";
  std::string text;
  if (fs::exists(partial(manifest_path))) {
    check_same_manifest(partial(manifest_path), manifest_, kUnhashed, "holds an interrupted run");
    // A run stopped inside commit() has renamed the answers already.
    text = read_text(fs::exists(partial(data)) ? partial(data) : data);
    text.resize(text.rfind('\n') + 1);  // The last record may be cut off.
  } else if (fs::exists(manifest_path)) {
    const JsonDocument doc = JsonDocument::read_file(manifest_path);
    std::map<std::string, std::string> files;
    for (const auto& [name, digest] : doc.root().at("files").members()) {
      files.emplace(name, digest.as_string());
    }
    check_same_manifest(manifest_path, manifest_, files, "holds answers");
    text = read_listed(dir_, files, kAnswers);
    complete_ = true;
  } else if (fs::exists(data)) {
    throw std::runtime_error(data.string() + " exists already, without a manifest");
  }
  each_record(data, text, [&](const JsonValue& r) {
    // The line as this version writes it, which is the line itself.
    lines_.emplace(answer_key(r),
                   answer_json({.key = answer_key(r),
                                .seed = record_seed(r),
                                .output_ids = record_token_ids(r.at("output_ids")),
                                .finish_reason = r.at("finish_reason").as_string()}));
  });
}

void AnswerCache::begin() {
  // The answers first: without a partial manifest they are ignored.
  replace_file(partial(dir_ / kAnswers), joined(lines_));
  const fs::path manifest = partial(dir_ / "manifest.json");
  if (!fs::exists(manifest)) {
    replace_file(manifest, manifest_(utc_timestamp(std::chrono::system_clock::now()), kUnhashed));
  }
  out_.open(partial(dir_ / kAnswers), std::ios::binary | std::ios::app);
}

void AnswerCache::add(const AnswerRecord& r) {
  if (contains(r.key)) throw std::invalid_argument("AnswerCache: the answer is there already");
  if (!out_.is_open()) begin();
  complete_ = false;
  const std::string line = answer_json(r);
  out_ << line << '\n' << std::flush;
  if (!out_) throw std::runtime_error("cannot write " + partial(dir_ / kAnswers).string());
  lines_.emplace(r.key, line);
}

void AnswerCache::commit() {
  if (complete_) return;
  if (!out_.is_open()) begin();
  out_.close();
  replace_file(partial(dir_ / kAnswers), joined(lines_));
  // From here to the end the directory has a partial manifest, so a stopped run can be resumed.
  fs::remove(dir_ / "manifest.json");
  fs::rename(partial(dir_ / kAnswers), dir_ / kAnswers);
  write_manifest(dir_, manifest_, std::vector<std::string>{kAnswers});
  fs::remove(partial(dir_ / "manifest.json"));
  complete_ = true;
}

}  // namespace nanoinfer::io
