// Converts an exported BVH into the 3ds Max Biped flavour.
//
// usage: biped_probe <in.bvh> <out.bvh>
#include <cstdio>
#include <string>

#include "../src/biped_bvh.h"

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: biped_probe <in.bvh> <out.bvh>\n");
        return 2;
    }
    std::string error;
    if (!biped_bvh::convert(argv[1], argv[2], error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf("wrote %s\n", argv[2]);
    return 0;
}
