// Colour cue for person identity recovery.
//
// A histogram of the upper body's hue and saturation, used only when a briefly
// occluded person comes back as a head or torso. Port of `color_signature` in
// `mocap/person_tracking.py`.
#pragma once

#include <cstdint>
#include <vector>

namespace identity {

// 18 hue bins by 8 saturation bins = 144 values, square-rooted so the dot product
// behaves like a Bhattacharyya coefficient.
constexpr int kColorBins = 144;

// `box` is (x1, y1, x2, y2) in pixels. The crop is resized to 64 x 96 first,
// exactly like the reference.
void color_signature(const uint8_t* bgr, int width, int height, const float* box,
                     float* signature);

// Reconnects disjoint short tracker ids into one person, conservatively.
//
// Mirrors `IdentityRegistry`: a new tracker id joins an existing person only when
// the appearance similarity clears 0.88 (or the colour recovery rule fires) and
// beats the runner-up by 0.08, so a stale match never merges two people.
class Registry {
public:
    struct Decision {
        int frame = 0;
        int tracker = 0;
        int candidate = 0;
        double similarity = 0.0;
        int gap = 0;
        double color = 0.0;
        double competing_color = 0.0;
        double distance = 0.0;
        double height = 0.0;
        bool recovered = false;
    };

    explicit Registry(double fps, int max_people = 256);

    // Returns the person id for this tracker id, creating one when needed.
    int identify(int track_id, int frame, const float* box, const std::vector<float>& feature,
                 const std::vector<int>& occupied, const float* color);
    // Records an observation; `clear` means no other person overlaps the box.
    void observe(int ident, int frame, const std::vector<float>& feature, bool clear,
                 const float* color, const float* box);

    const std::vector<Decision>& decisions() const { return decisions_; }
    int people() const { return static_cast<int>(people_.size()); }
    int alias(int track_id) const;

private:
    struct Person {
        int last = 0;
        std::vector<std::vector<float>> gallery;
        int count = 0;
        std::vector<std::vector<float>> colors;
        float box[4] = {0, 0, 0, 0};
        bool has_box = false;
        std::vector<float> color_anchor;
        bool anchor_confirmed = false;
        int gallery_frame = -10000;
    };

    double fps_;
    int max_people_;
    std::vector<Person> people_;      // index 0 is unused; ids are 1-based
    std::vector<int> aliases_;        // tracker id -> person id, 0 when unmapped
    std::vector<Decision> decisions_;
};

}  // namespace identity
