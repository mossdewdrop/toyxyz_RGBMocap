#include "identity.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "image.h"

namespace identity {
namespace {

// cv2's 8-bit BGR to HSV: hue scaled to 0..179, saturation and value to 0..255.
struct Hsv {
    int hue;
    int saturation;
    int value;
};

// cv2 rounds the hue division; plain truncation shifts about a third of the
// pixels by one degree, which is enough to move them between histogram bins.
int rounded_division(int numerator, int denominator) {
    if (numerator >= 0) return (2 * numerator + denominator) / (2 * denominator);
    return -((-2 * numerator + denominator) / (2 * denominator));
}

Hsv to_hsv(int blue, int green, int red) {
    const int lowest = std::min(std::min(blue, green), red);
    const int highest = std::max(std::max(blue, green), red);
    Hsv hsv{0, 0, highest};
    const int span = highest - lowest;
    if (highest != 0) hsv.saturation = ((highest - lowest) * 255 + highest / 2) / highest;
    if (span == 0) return hsv;
    int hue = 0;
    if (highest == red) {
        hue = rounded_division(30 * (green - blue), span);
    } else if (highest == green) {
        hue = 60 + rounded_division(30 * (blue - red), span);
    } else {
        hue = 120 + rounded_division(30 * (red - green), span);
    }
    if (hue < 0) hue += 180;
    hsv.hue = hue;
    return hsv;
}

}  // namespace

void color_signature(const uint8_t* bgr, int width, int height, const float* box,
                     float* signature) {
    std::fill(signature, signature + kColorBins, 0.0f);
    const float box_width = box[2] - box[0];
    const float box_height = box[3] - box[1];
    // The upper body only: the reference trims 20% off each side and takes the
    // top half, which is where clothing colour lives.
    int left = static_cast<int>(box[0] + box_width * 0.2f);
    int top = static_cast<int>(box[1] + box_height * 0.05f);
    int right = static_cast<int>(box[2] - box_width * 0.2f);
    int bottom = static_cast<int>(box[1] + box_height * 0.5f);
    left = std::max(0, left);
    top = std::max(0, top);
    right = std::min(width, right);
    bottom = std::min(height, bottom);
    if (right <= left || bottom <= top) return;

    const int crop_width = right - left;
    const int crop_height = bottom - top;
    std::vector<uint8_t> crop(static_cast<size_t>(crop_width) * crop_height * 3);
    for (int row = 0; row < crop_height; ++row)
        std::memcpy(crop.data() + static_cast<size_t>(row) * crop_width * 3,
                    bgr + (static_cast<size_t>(top + row) * width + left) * 3,
                    static_cast<size_t>(crop_width) * 3);

    std::vector<uint8_t> resized(64 * 96 * 3);
    image::resize_bilinear(crop.data(), crop_width, crop_height, resized.data(), 64, 96, 3);

    float histogram[kColorBins] = {0.0f};
    for (int index = 0; index < 64 * 96; ++index) {
        const Hsv hsv = to_hsv(resized[index * 3 + 0], resized[index * 3 + 1],
                               resized[index * 3 + 2]);
        // 18 hue bins over [0, 180) and 8 saturation bins over [0, 256).
        const int hue = std::min(17, hsv.hue * 18 / 180);
        const int saturation = std::min(7, hsv.saturation * 8 / 256);
        histogram[hue * 8 + saturation] += 1.0f;
    }
    float total = 0.0f;
    for (float value : histogram) total += value;
    const float scale = total > 0.0f ? 1.0f / total : 0.0f;
    for (int index = 0; index < kColorBins; ++index)
        signature[index] = std::sqrt(histogram[index] * scale);
}

namespace {

double dot(const std::vector<float>& first, const std::vector<float>& second) {
    double total = 0.0;
    const size_t size = std::min(first.size(), second.size());
    for (size_t index = 0; index < size; ++index) total += static_cast<double>(first[index]) * second[index];
    return total;
}

double dot(const float* first, const std::vector<float>& second) {
    double total = 0.0;
    for (size_t index = 0; index < second.size(); ++index)
        total += static_cast<double>(first[index]) * second[index];
    return total;
}

}  // namespace

Registry::Registry(double fps, int max_people) : fps_(fps), max_people_(max_people) {
    people_.resize(1);  // ids start at 1
}

int Registry::alias(int track_id) const {
    if (track_id < 0 || track_id >= static_cast<int>(aliases_.size())) return 0;
    return aliases_[static_cast<size_t>(track_id)];
}

int Registry::identify(int track_id, int frame, const float* box, const std::vector<float>& feature,
                       const std::vector<int>& occupied, const float* color) {
    if (track_id >= 0 && track_id < static_cast<int>(aliases_.size())) {
        const int existing = aliases_[static_cast<size_t>(track_id)];
        if (existing != 0) return existing;
    }
    struct Candidate {
        double similarity;
        int ident;
    };
    std::vector<Candidate> candidates;
    for (int ident = 1; ident < static_cast<int>(people_.size()); ++ident) {
        Person& person = people_[static_cast<size_t>(ident)];
        const int gap = frame - person.last;
        const bool busy = std::find(occupied.begin(), occupied.end(), ident) != occupied.end();
        if (busy || gap <= 0 || gap > fps_ * 20.0) continue;
        double similarity = 0.0;
        for (const auto& reference : person.gallery)
            similarity = std::max(similarity, dot(feature, reference));
        bool recovered = false;
        double own = 0.0, competing = 0.0, distance = 0.0, height = 0.0;
        if (color != nullptr && box != nullptr && person.has_box && gap <= fps_ * 0.5) {
            // Centre distance, scaled by the taller of the two boxes, decides
            // whether a colour match is even plausible.
            const double old_x = (person.box[0] + person.box[2]) * 0.5;
            const double old_y = (person.box[1] + person.box[3]) * 0.5;
            const double new_x = (box[0] + box[2]) * 0.5;
            const double new_y = (box[1] + box[3]) * 0.5;
            distance = std::hypot(old_x - new_x, old_y - new_y);
            height = std::max(1.0, std::max(static_cast<double>(person.box[3] - person.box[1]),
                                            static_cast<double>(box[3] - box[1])));
            if (!person.color_anchor.empty()) own = dot(color, person.color_anchor);
            competing = 1.0;
            bool found = false;
            for (int other = 1; other < static_cast<int>(people_.size()); ++other) {
                if (other == ident) continue;
                const Person& rival = people_[static_cast<size_t>(other)];
                if (rival.color_anchor.empty()) continue;
                const double score = dot(color, rival.color_anchor);
                competing = found ? std::max(competing, score) : score;
                found = true;
            }
            recovered = distance <= height * 0.65 && own >= 0.45 && own - competing >= 0.12 &&
                        similarity >= 0.38;
        }
        Decision decision;
        decision.frame = frame;
        decision.tracker = track_id;
        decision.candidate = ident;
        decision.similarity = similarity;
        decision.gap = gap;
        decision.color = own;
        decision.competing_color = competing;
        decision.distance = distance;
        decision.height = height;
        decision.recovered = recovered;
        decisions_.push_back(decision);
        if (decisions_.size() > 128) decisions_.erase(decisions_.begin());
        if (similarity >= 0.88 || recovered) candidates.push_back({similarity, ident});
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& first, const Candidate& second) {
                  if (first.similarity != second.similarity)
                      return first.similarity > second.similarity;
                  return first.ident > second.ident;
              });
    int ident = 0;
    if (!candidates.empty() &&
        (candidates.size() == 1 || candidates[0].similarity - candidates[1].similarity >= 0.08)) {
        ident = candidates[0].ident;
    } else {
        if (static_cast<int>(people_.size()) > max_people_) return -1;
        ident = static_cast<int>(people_.size());
        Person person;
        person.last = frame;
        person.gallery.push_back(feature);
        if (color != nullptr) {
            person.colors.emplace_back(color, color + kColorBins);
            person.color_anchor.assign(color, color + kColorBins);
        }
        if (box != nullptr) {
            std::copy(box, box + 4, person.box);
            person.has_box = true;
        }
        people_.push_back(std::move(person));
    }
    if (track_id >= static_cast<int>(aliases_.size()))
        aliases_.resize(static_cast<size_t>(track_id) + 1, 0);
    aliases_[static_cast<size_t>(track_id)] = ident;
    return ident;
}

void Registry::observe(int ident, int frame, const std::vector<float>& feature, bool clear,
                       const float* color, const float* box) {
    if (ident <= 0 || ident >= static_cast<int>(people_.size())) return;
    Person& person = people_[static_cast<size_t>(ident)];
    person.last = frame;
    ++person.count;
    if (box != nullptr) {
        std::copy(box, box + 4, person.box);
        person.has_box = true;
    }
    if (clear && color != nullptr && !person.anchor_confirmed) {
        person.color_anchor.assign(color, color + kColorBins);
        person.anchor_confirmed = true;
    }
    if (clear && frame - person.gallery_frame >= std::max(1, static_cast<int>(std::lround(fps_ / 2)))) {
        person.gallery.push_back(feature);
        if (person.gallery.size() > 8) {
            // Keep the seed prototype and the most recent seven.
            person.gallery.erase(person.gallery.begin() + 1, person.gallery.begin() + 2);
        }
        person.gallery_frame = frame;
        if (color != nullptr) {
            person.colors.emplace_back(color, color + kColorBins);
            if (person.colors.size() > 8) person.colors.erase(person.colors.begin());
        }
    }
}

}  // namespace identity
