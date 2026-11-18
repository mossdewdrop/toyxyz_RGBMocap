// Inspect and round-trip numpy artifacts from C++.
//
// Prints one JSON object per archive so `check_artifacts.py` can compare the same
// numbers numpy reports; `--write in.npz out.npz` proves the written archive loads
// back in both worlds.
//
// usage: check_artifacts <file.npz|file.npy> [...]
//        check_artifacts --write <in.npz> <out.npz>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/json.h"

namespace {

jsonlite::Value describe(const artifacts::Array& array) {
    jsonlite::Value item = jsonlite::Value::object();
    item.set("name", array.name);
    item.set("dtype", artifacts::dtype_name(array.dtype));
    jsonlite::Value shape = jsonlite::Value::array();
    for (const int64_t dimension : array.shape) shape.push(jsonlite::Value(dimension));
    item.set("shape", std::move(shape));
    item.set("count", array.count());
    if (array.dtype == artifacts::Dtype::Text) {
        item.set("text", array.text());
        return item;
    }
    double sum = 0.0, minimum = 0.0, maximum = 0.0;
    switch (array.dtype) {
        case artifacts::Dtype::F32: {
            const float* data = array.f32();
            minimum = maximum = data[0];
            for (int64_t index = 0; index < array.count(); ++index) {
                const double value = data[index];
                sum += value;
                minimum = std::min(minimum, value);
                maximum = std::max(maximum, value);
            }
            break;
        }
        case artifacts::Dtype::F64: {
            const double* data = reinterpret_cast<const double*>(array.bytes.data());
            minimum = maximum = data[0];
            for (int64_t index = 0; index < array.count(); ++index) {
                sum += data[index];
                minimum = std::min(minimum, data[index]);
                maximum = std::max(maximum, data[index]);
            }
            break;
        }
        case artifacts::Dtype::I64: {
            const int64_t* data = array.i64();
            minimum = maximum = static_cast<double>(data[0]);
            for (int64_t index = 0; index < array.count(); ++index) {
                sum += static_cast<double>(data[index]);
                minimum = std::min(minimum, static_cast<double>(data[index]));
                maximum = std::max(maximum, static_cast<double>(data[index]));
            }
            break;
        }
        default: {
            const uint8_t* data = array.u8();
            minimum = maximum = data[0];
            for (int64_t index = 0; index < array.count(); ++index) {
                sum += data[index];
                minimum = std::min(minimum, static_cast<double>(data[index]));
                maximum = std::max(maximum, static_cast<double>(data[index]));
            }
            break;
        }
    }
    item.set("sum", sum);
    item.set("min", minimum);
    item.set("max", maximum);
    return item;
}

int inspect(const std::vector<std::string>& paths) {
    for (const std::string& path : paths) {
        artifacts::Archive archive;
        std::string error;
        if (!artifacts::load_any(path, archive, error)) {
            std::fprintf(stderr, "error: %s: %s\n", path.c_str(), error.c_str());
            return 1;
        }
        jsonlite::Value output = jsonlite::Value::object();
        output.set("path", path);
        output.set("members", static_cast<int>(archive.arrays.size()));
        jsonlite::Value arrays = jsonlite::Value::array();
        for (const artifacts::Array& array : archive.arrays) arrays.push(describe(array));
        output.set("arrays", std::move(arrays));
        std::printf("%s\n", output.dump().c_str());
    }
    return 0;
}

int round_trip(const std::string& source, const std::string& target) {
    artifacts::Archive archive;
    std::string error;
    if (!artifacts::load_npz(source, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    if (!artifacts::save_npz(target, archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    artifacts::Archive reloaded;
    if (!artifacts::load_npz(target, reloaded, error)) {
        std::fprintf(stderr, "error: reload: %s\n", error.c_str());
        return 1;
    }
    if (reloaded.arrays.size() != archive.arrays.size()) {
        std::fprintf(stderr, "error: member count changed\n");
        return 1;
    }
    for (size_t index = 0; index < archive.arrays.size(); ++index) {
        const auto& before = archive.arrays[index];
        const auto& after = reloaded.arrays[index];
        if (before.name != after.name || before.shape != after.shape ||
            before.dtype != after.dtype || before.bytes != after.bytes) {
            std::fprintf(stderr, "error: member %s changed\n", before.name.c_str());
            return 1;
        }
    }
    std::printf("round trip ok: %zu members\n", archive.arrays.size());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: check_artifacts <file> [...] | --write <in> <out>\n");
        return 2;
    }
    if (std::strcmp(argv[1], "--write") == 0) {
        if (argc < 4) {
            std::fprintf(stderr, "usage: check_artifacts --write <in.npz> <out.npz>\n");
            return 2;
        }
        return round_trip(argv[2], argv[3]);
    }
    std::vector<std::string> paths(argv + 1, argv + argc);
    return inspect(paths);
}
