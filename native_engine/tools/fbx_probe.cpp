// Write one binary FBX from a prepared npz, for diffing against the reference
// writer. The archive carries the same arrays the Python exporter hands over:
// parents, rest, rest_frames, display, tip, frames, fps and the bone names.
//
// usage: fbx_probe <in.npz> <out.fbx> [--rig <name>] [--tpose] [--transform <npz>]
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/fbx_writer.h"

namespace {

bool read_matrix(const artifacts::Archive& archive, const char* name, size_t rows, size_t columns,
                 std::vector<double>& out) {
    const artifacts::Array* array = archive.find(name);
    if (array == nullptr || array->dtype != artifacts::Dtype::F64 || array->shape.size() != 2 ||
        array->shape[0] != static_cast<int64_t>(rows) ||
        array->shape[1] != static_cast<int64_t>(columns))
        return false;
    out.assign(array->f64(), array->f64() + array->count());
    return true;
}

bool read_matrix3(const artifacts::Archive& archive, const char* name, size_t count,
                  std::vector<double>& out) {
    const artifacts::Array* array = archive.find(name);
    if (array == nullptr || array->dtype != artifacts::Dtype::F64 || array->shape.size() != 3 ||
        array->shape[0] != static_cast<int64_t>(count) || array->shape[1] != 3 ||
        array->shape[2] != 3)
        return false;
    out.assign(array->f64(), array->f64() + array->count());
    return true;
}

std::vector<std::string> read_names(const artifacts::Array& array) {
    std::vector<std::string> names;
    const size_t stride = array.itemsize;
    if (stride < 4) return names;
    for (int64_t index = 0; index < array.count(); ++index) {
        std::string name;
        const uint8_t* element = array.bytes.data() + static_cast<size_t>(index) * stride;
        for (size_t offset = 0; offset + 4 <= stride; offset += 4) {
            const uint32_t code = static_cast<uint32_t>(element[offset]) |
                                  (static_cast<uint32_t>(element[offset + 1]) << 8) |
                                  (static_cast<uint32_t>(element[offset + 2]) << 16) |
                                  (static_cast<uint32_t>(element[offset + 3]) << 24);
            if (code == 0) break;
            if (code < 0x80) name.push_back(static_cast<char>(code));
        }
        names.push_back(name);
    }
    return names;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: fbx_probe <in.npz> <out.fbx> [--rig <name>] [--tpose]\n");
        return 2;
    }
    std::string rig_name = "SourceAnimation";
    bool tpose = false;
    for (int index = 3; index < argc; ++index) {
        if (std::strcmp(argv[index], "--tpose") == 0) tpose = true;
        if (std::strcmp(argv[index], "--rig") == 0 && index + 1 < argc) rig_name = argv[index + 1];
    }

    artifacts::Archive archive;
    std::string error;
    if (!artifacts::load_npz(argv[1], archive, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }

    fbx_writer::Take take;
    take.rig_name = rig_name;
    take.prepend_tpose = tpose;

    const artifacts::Array* parents = archive.find("parents");
    if (parents == nullptr ||
        (parents->dtype != artifacts::Dtype::I64 && parents->dtype != artifacts::Dtype::I32)) {
        std::fprintf(stderr, "error: the archive has no int parents\n");
        return 1;
    }
    for (int64_t index = 0; index < parents->count(); ++index)
        take.parents.push_back(static_cast<int>(parents->dtype == artifacts::Dtype::I64
                                                    ? parents->i64()[index]
                                                    : static_cast<int64_t>(
                                                          reinterpret_cast<const int32_t*>(
                                                              parents->bytes.data())[index])));

    // The writer is general over the joint count, so the probe is too: `parents` is what
    // says how many there are, not the shipping rig's 52.
    const int64_t joints = parents->count();
    std::vector<double> rest, tip;
    if (!read_matrix(archive, "rest", joints, 3, rest) ||
        !read_matrix(archive, "tip", joints, 3, tip) ||
        !read_matrix3(archive, "rest_frames", joints, take.rest_frames) ||
        !read_matrix3(archive, "display", joints, take.display)) {
        std::fprintf(stderr, "error: the rest arrays are missing or mistyped\n");
        return 1;
    }
    for (int joint = 0; joint < static_cast<int>(joints); ++joint) {
        take.rest.push_back({rest[static_cast<size_t>(joint) * 3],
                             rest[static_cast<size_t>(joint) * 3 + 1],
                             rest[static_cast<size_t>(joint) * 3 + 2]});
        take.tip.push_back({tip[static_cast<size_t>(joint) * 3],
                            tip[static_cast<size_t>(joint) * 3 + 1],
                            tip[static_cast<size_t>(joint) * 3 + 2]});
    }

    const artifacts::Array* frames = archive.find("frames");
    if (frames == nullptr || frames->dtype != artifacts::Dtype::F64 || frames->shape.size() != 4 ||
        frames->shape[1] != joints || frames->shape[2] != 4 || frames->shape[3] != 4) {
        std::fprintf(stderr, "error: frames must be (n, %lld, 4, 4) float64\n",
                     static_cast<long long>(joints));
        return 1;
    }
    take.count = static_cast<int>(frames->shape[0]);
    take.frames.assign(frames->f64(), frames->f64() + frames->count());

    const artifacts::Array* fps = archive.find("fps");
    if (fps == nullptr || fps->count() < 1 || fps->dtype != artifacts::Dtype::F64) {
        std::fprintf(stderr, "error: fps is missing\n");
        return 1;
    }
    take.fps = fps->f64()[0];

    const artifacts::Array* transform = archive.find("transform");
    if (transform != nullptr && transform->dtype == artifacts::Dtype::F64 && transform->count() == 16)
        std::memcpy(take.transform.data(), transform->f64(), sizeof(double) * 16);

    const artifacts::Array* names = archive.find("names");
    if (names == nullptr || names->count() != joints) {
        std::fprintf(stderr, "error: names must hold 52 entries\n");
        return 1;
    }
    take.names = read_names(*names);
    // Optional: joints whose translation animates. Absent means the old contract, where
    // only the root moves and every other bone must hold its offset.
    if (const artifacts::Array* moving = archive.find("translate")) {
        std::vector<double> flags;
        if (moving->dtype == artifacts::Dtype::F64) {
            flags.assign(moving->f64(), moving->f64() + moving->count());
        } else if (moving->dtype == artifacts::Dtype::F32) {
            for (size_t index = 0; index < moving->count(); ++index)
                flags.push_back(moving->f32()[index]);
        } else if (moving->dtype == artifacts::Dtype::I64) {
            for (size_t index = 0; index < moving->count(); ++index)
                flags.push_back(static_cast<double>(moving->i64()[index]));
        }
        for (double value : flags) take.translate.push_back(value != 0.0 ? 1 : 0);
    }

    if (!fbx_writer::write(argv[2], take, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf("wrote %s: %d frames, %d joints, %.3f fps\n", argv[2], take.count,
                static_cast<int>(take.parents.size()), take.fps);
    return 0;
}
