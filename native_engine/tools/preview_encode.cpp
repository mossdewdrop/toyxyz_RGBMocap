// Encode a frame sequence to an H.264 MP4 with the OS encoder.
//
// usage: preview_encode --frames <in.npz> --out <out.mp4> [--fps 30]
//        preview_encode --raw <frames.rgb> --width <w> --height <h> --out <out.mp4>
//                       [--fps 30]
//
// The archive holds one `frames` array of shape (N, H, W, 3), uint8, BGR24. The
// raw form is the same pixels back to back, which is what the page uploads when
// it composes the clip and the viewport into a preview.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "../src/artifacts.h"
#include "../src/mp4_writer.h"

namespace {

std::string option(int argc, char** argv, const char* name) {
    for (int index = 1; index + 1 < argc; ++index)
        if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
    return {};
}

bool encode(const uint8_t* data, int count, int width, int height, double fps,
            const std::string& out_path) {
    std::string error;
    mp4_writer::Writer writer;
    if (!writer.open(out_path, width, height, fps, error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return false;
    }
    const size_t stride = static_cast<size_t>(width) * height * 3;
    for (int index = 0; index < count; ++index) {
        if (!writer.write(data + static_cast<size_t>(index) * stride, error)) {
            std::fprintf(stderr, "error: %s\n", error.c_str());
            writer.close();
            return false;
        }
    }
    if (!writer.finish(error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return false;
    }
    std::printf("encoded %d frames %dx%d at %.3f fps to %s\n", count, width, height, fps,
                out_path.c_str());
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string frames_path = option(argc, argv, "--frames");
    const std::string raw_path = option(argc, argv, "--raw");
    const std::string out_path = option(argc, argv, "--out");
    const std::string fps_text = option(argc, argv, "--fps");
    const std::string width_text = option(argc, argv, "--width");
    const std::string height_text = option(argc, argv, "--height");
    if (out_path.empty() || (frames_path.empty() == raw_path.empty())) {
        std::fprintf(stderr,
                     "usage: preview_encode --frames <in.npz> | --raw <file.rgb> --width <w> "
                     "--height <h> --out <out.mp4> [--fps 30]\n");
        return 2;
    }
    const double fps = fps_text.empty() ? 30.0 : std::atof(fps_text.c_str());

    if (!raw_path.empty()) {
        const int width = std::atoi(width_text.c_str());
        const int height = std::atoi(height_text.c_str());
        if (width < 2 || height < 2) {
            std::fprintf(stderr, "error: --raw needs --width and --height\n");
            return 1;
        }
        std::ifstream stream(raw_path, std::ios::binary);
        if (!stream) {
            std::fprintf(stderr, "error: cannot open %s\n", raw_path.c_str());
            return 1;
        }
        std::vector<uint8_t> data((std::istreambuf_iterator<char>(stream)),
                                  std::istreambuf_iterator<char>());
        const size_t stride = static_cast<size_t>(width) * height * 3;
        if (data.empty() || data.size() % stride != 0) {
            std::fprintf(stderr, "error: the raw file is not a whole number of frames\n");
            return 1;
        }
        const int count = static_cast<int>(data.size() / stride);
        return encode(data.data(), count, width, height, fps, out_path) ? 0 : 1;
    }

    artifacts::Archive archive;
    std::string error;
    if (!artifacts::load_npz(frames_path, archive, error)) {
        std::fprintf(stderr, "error: frames: %s\n", error.c_str());
        return 1;
    }
    const artifacts::Array* frames = archive.find("frames");
    if (frames == nullptr || frames->dtype != artifacts::Dtype::U8 ||
        frames->shape.size() != 4 || frames->shape[3] != 3) {
        std::fprintf(stderr, "error: frames must be (N, H, W, 3) uint8\n");
        return 1;
    }
    const int count = static_cast<int>(frames->shape[0]);
    const int height = static_cast<int>(frames->shape[1]);
    const int width = static_cast<int>(frames->shape[2]);
    if (count < 1) {
        std::fprintf(stderr, "error: the sequence is empty\n");
        return 1;
    }
    return encode(frames->u8(), count, width, height, fps, out_path) ? 0 : 1;
}

