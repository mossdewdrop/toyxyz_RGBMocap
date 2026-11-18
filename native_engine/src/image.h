// Crop and resize helpers for the appearance encoder.
//
// The ReID crops have to match `cv2.resize(..., (128, 256))` pixel for pixel,
// otherwise the embeddings drift; OpenCV's linear resize maps destination pixel
// centres, clamps the taps at the borders and rounds through 11-bit fixed point,
// which is what this implements.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace image {

// Bilinear resize of an 8-bit interleaved image, matching cv2.INTER_LINEAR.
void resize_bilinear(const uint8_t* source, int source_width, int source_height,
                     uint8_t* target, int target_width, int target_height, int channels);

// Bicubic resize matching PIL's BICUBIC: support scaled by the reduction factor
// and normalised weights, which is what the camera stage feeds the network.
void resize_bicubic(const uint8_t* source, int source_width, int source_height,
                    uint8_t* target, int target_width, int target_height, int channels);

// Integer rectangle clipped to the image; returns false when it is empty.
struct Rect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;
};

Rect clip_rect(float x1, float y1, float x2, float y2, int image_width, int image_height);

// Writes an 8-bit RGB PNG. The image data goes out as stored deflate blocks, so
// the file is valid but not compressed; thumbnails are small and this keeps the
// encoder dependency-free.
bool write_png(const std::string& path, const uint8_t* rgb, int width, int height,
               std::string& error);

// Copies the rectangle out of an 8-bit interleaved image.
void copy_rect(const uint8_t* source, int image_width, int image_height, int channels,
               const Rect& rect, uint8_t* target);

}  // namespace image
