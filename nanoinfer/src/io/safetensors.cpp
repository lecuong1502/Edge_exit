#include "nanoinfer/io/safetensors.h"

#include <algorithm>
#include <array>
#include <limits>
#include <utility>

#include "nanoinfer/io/json.h"

namespace nanoinfer::io {

namespace {

struct DTypeInfo {
  DType dtype;
  std::string_view name;
  std::size_t size;
};

constexpr std::array<DTypeInfo, 15> kDTypes = {{
    {DType::kBool, "BOOL", 1},
    {DType::kU8, "U8", 1},
    {DType::kI8, "I8", 1},
    {DType::kF8E5M2, "F8_E5M2", 1},
    {DType::kF8E4M3, "F8_E4M3", 1},
    {DType::kI16, "I16", 2},
    {DType::kU16, "U16", 2},
    {DType::kF16, "F16", 2},
    {DType::kBF16, "BF16", 2},
    {DType::kI32, "I32", 4},
    {DType::kU32, "U32", 4},
    {DType::kF32, "F32", 4},
    {DType::kF64, "F64", 8},
    {DType::kI64, "I64", 8},
    {DType::kU64, "U64", 8},
}};

const DTypeInfo& info(DType dtype) {
  for (const auto& d : kDTypes) {
    if (d.dtype == dtype) return d;
  }
  throw std::logic_error("unknown DType value");
}

// The reference implementation caps the header at 100 MB.
constexpr std::uint64_t kMaxHeaderBytes = 100'000'000;

struct Entry {
  TensorView view;
  std::uint64_t begin;
  std::uint64_t end;
};

Entry parse_entry(std::string_view name, const JsonValue& v) {
  if (!v.is_object()) {
    throw SafetensorsError("tensor '" + std::string(name) + "' is not a JSON object");
  }
  for (const auto& [key, _] : v.members()) {
    if (key != "dtype" && key != "shape" && key != "data_offsets") {
      throw SafetensorsError("tensor '" + std::string(name) + "' has unknown key '" +
                             std::string(key) + "'");
    }
  }
  Entry e;
  e.view.name = std::string(name);
  const std::string_view dtype = v.at("dtype").as_string();
  const auto parsed = parse_dtype(dtype);
  if (!parsed) {
    throw SafetensorsError("tensor '" + e.view.name + "' has unknown dtype '" + std::string(dtype) +
                           "'");
  }
  e.view.dtype = *parsed;

  // Element count, refusing any overflow of int64.
  std::uint64_t numel = 1;
  for (const JsonValue& d : v.at("shape").elements()) {
    const std::uint64_t dim = d.as_uint64();
    if (dim > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ||
        (dim != 0 &&
         numel > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) / dim)) {
      throw SafetensorsError("tensor '" + e.view.name + "' has a shape too large to address");
    }
    numel *= dim;
    e.view.shape.push_back(static_cast<std::int64_t>(dim));
  }

  const JsonValue offsets = v.at("data_offsets");
  if (offsets.size() != 2) {
    throw SafetensorsError("tensor '" + e.view.name + "' needs data_offsets [begin, end]");
  }
  e.begin = offsets[0].as_uint64();
  e.end = offsets[1].as_uint64();
  if (e.end < e.begin) {
    throw SafetensorsError("tensor '" + e.view.name +
                           "' has data_offsets that end before they "
                           "begin");
  }
  const std::size_t itemsize = dtype_size(e.view.dtype);
  if (numel > std::numeric_limits<std::uint64_t>::max() / itemsize) {
    throw SafetensorsError("tensor '" + e.view.name + "' has a shape too large to address");
  }
  if (numel * itemsize != e.end - e.begin) {
    throw SafetensorsError("tensor '" + e.view.name + "': " + std::to_string(numel) +
                           " elements of " + std::string(dtype) + " need " +
                           std::to_string(numel * itemsize) + " bytes, but data_offsets span " +
                           std::to_string(e.end - e.begin));
  }
  return e;
}

}  // namespace

std::string_view dtype_name(DType dtype) { return info(dtype).name; }

std::size_t dtype_size(DType dtype) { return info(dtype).size; }

std::optional<DType> parse_dtype(std::string_view name) {
  for (const auto& d : kDTypes) {
    if (d.name == name) return d.dtype;
  }
  return std::nullopt;
}

std::int64_t TensorView::numel() const {
  std::int64_t n = 1;
  for (std::int64_t d : shape) n *= d;
  return n;
}

SafetensorsFile SafetensorsFile::parse(std::span<const std::byte> bytes, std::string label) {
  SafetensorsFile f;
  f.path_ = label;
  try {
    if (bytes.size() < 8) throw SafetensorsError("file is shorter than 8 bytes");
    std::uint64_t n = 0;
    for (int i = 7; i >= 0; --i) n = (n << 8) | std::to_integer<std::uint64_t>(bytes[i]);
    if (n > kMaxHeaderBytes || n > bytes.size() - 8) {
      throw SafetensorsError("header length " + std::to_string(n) + " exceeds the file (" +
                             std::to_string(bytes.size()) + " bytes) or the 100 MB limit");
    }
    const std::string_view header(reinterpret_cast<const char*>(bytes.data() + 8), n);
    const std::span<const std::byte> data = bytes.subspan(8 + n);

    const JsonDocument doc = JsonDocument::parse(header);
    const JsonValue root = doc.root();
    if (!root.is_object()) throw SafetensorsError("header is not a JSON object");

    std::vector<Entry> entries;
    for (const auto& [name, v] : root.members()) {
      if (name == "__metadata__") {
        for (const auto& [k, mv] : v.members()) {
          f.metadata_.emplace(std::string(k), std::string(mv.as_string()));
        }
        continue;
      }
      entries.push_back(parse_entry(name, v));
    }

    // Tensors must tile the data section exactly.
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
      return a.begin != b.begin ? a.begin < b.begin : a.end < b.end;
    });
    std::uint64_t cursor = 0;
    for (Entry& e : entries) {
      if (e.end > data.size()) {
        throw SafetensorsError("tensor '" + e.view.name + "' ends at byte " +
                               std::to_string(e.end) + ", past the end of the data section (" +
                               std::to_string(data.size()) + " bytes)");
      }
      if (e.begin < cursor) {
        throw SafetensorsError("tensor '" + e.view.name + "' and the tensor before it overlap");
      }
      if (e.begin > cursor) {
        throw SafetensorsError("gap of " + std::to_string(e.begin - cursor) +
                               " bytes before tensor '" + e.view.name + "'");
      }
      cursor = e.end;
      e.view.data = data.subspan(e.begin, e.end - e.begin);
    }
    if (cursor != data.size()) {
      throw SafetensorsError(std::to_string(data.size() - cursor) +
                             " trailing bytes after the last tensor");
    }

    f.tensors_.reserve(entries.size());
    for (Entry& e : entries) f.tensors_.push_back(std::move(e.view));
    std::sort(f.tensors_.begin(), f.tensors_.end(),
              [](const TensorView& a, const TensorView& b) { return a.name < b.name; });
  } catch (const std::runtime_error& e) {  // SafetensorsError or JsonError.
    throw SafetensorsError(label + ": " + e.what());
  }
  return f;
}

SafetensorsFile SafetensorsFile::open(const std::filesystem::path& path) {
  MappedFile map;
  try {
    map = MappedFile::open(path);
  } catch (const std::runtime_error& e) {
    throw SafetensorsError(e.what());  // The message already names the file.
  }
  SafetensorsFile f = parse(map.bytes(), path.string());
  f.path_ = path;
  f.map_ = std::move(map);  // The mapping's address does not change, so the views stay valid.
  return f;
}

const TensorView* SafetensorsFile::find(std::string_view name) const {
  auto it = std::lower_bound(tensors_.begin(), tensors_.end(), name,
                             [](const TensorView& t, std::string_view n) { return t.name < n; });
  return it != tensors_.end() && it->name == name ? &*it : nullptr;
}

const TensorView& SafetensorsFile::at(std::string_view name) const {
  if (const TensorView* t = find(name)) return *t;
  throw SafetensorsError(path_.string() + " has no tensor '" + std::string(name) + "'");
}

// ---- WeightSet ----

WeightSet WeightSet::open(const std::filesystem::path& model_dir) {
  namespace fs = std::filesystem;
  WeightSet ws;
  const fs::path single = model_dir / "model.safetensors";
  const fs::path index = model_dir / "model.safetensors.index.json";

  if (fs::exists(single)) {
    ws.files_.push_back(SafetensorsFile::open(single));
  } else if (fs::exists(index)) {
    const JsonDocument doc = JsonDocument::read_file(index);
    // Shard file name -> names the index assigns to it, in first-seen order of shards.
    std::vector<std::pair<std::string, std::vector<std::string>>> shards;
    for (const auto& [name, file] : doc.root().at("weight_map").members()) {
      const std::string shard(file.as_string());
      if (shard.empty() || shard.find('/') != std::string::npos || shard == "." || shard == "..") {
        throw SafetensorsError(index.string() + ": shard '" + shard + "' of tensor '" +
                               std::string(name) + "' is not a plain file name");
      }
      auto it = std::find_if(shards.begin(), shards.end(),
                             [&](const auto& s) { return s.first == shard; });
      if (it == shards.end()) it = shards.insert(shards.end(), {shard, {}});
      it->second.emplace_back(name);
    }
    for (const auto& [shard, names] : shards) {
      SafetensorsFile f = SafetensorsFile::open(model_dir / shard);
      for (const std::string& name : names) {
        if (f.find(name) == nullptr) {
          throw SafetensorsError(index.string() + " maps tensor '" + name + "' to " + shard +
                                 ", which does not hold it");
        }
      }
      if (f.tensors().size() != names.size()) {
        for (const TensorView& t : f.tensors()) {
          if (std::find(names.begin(), names.end(), t.name) == names.end()) {
            throw SafetensorsError(shard + " holds tensor '" + t.name + "', which " +
                                   index.string() + " does not map to it");
          }
        }
      }
      ws.files_.push_back(std::move(f));
    }
  } else {
    throw SafetensorsError(model_dir.string() +
                           " has neither model.safetensors nor model.safetensors.index.json");
  }

  // Built after files_ stops growing, so the pointers stay valid.
  for (const SafetensorsFile& f : ws.files_) {
    for (const TensorView& t : f.tensors()) {
      if (!ws.by_name_.emplace(t.name, &t).second) {
        throw SafetensorsError("tensor '" + t.name + "' appears in more than one shard");
      }
    }
  }
  return ws;
}

const TensorView* WeightSet::find(std::string_view name) const {
  auto it = by_name_.find(name);
  return it != by_name_.end() ? it->second : nullptr;
}

const TensorView& WeightSet::at(std::string_view name) const {
  if (const TensorView* t = find(name)) return *t;
  throw SafetensorsError("the weights have no tensor '" + std::string(name) + "'");
}

std::vector<std::string_view> WeightSet::names() const {
  std::vector<std::string_view> out;
  out.reserve(by_name_.size());
  for (const auto& [name, _] : by_name_) out.push_back(name);
  return out;
}

}  // namespace nanoinfer::io
