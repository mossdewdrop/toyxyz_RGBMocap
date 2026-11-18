// BoT-SORT tracking for the people stage, in C++.
//
// A port of `mocap/tracker_numpy.py`, which itself mirrors ultralytics' tracker:
// constant-velocity Kalman filter over centre/size, two-stage association of high
// and low score detections, cosine appearance fusion and the same track
// lifecycle. Boxes stay in the detector's `(x1, y1, w, h, idx)` convention so the
// Kalman measurement, the association cost and the appearance crops all see
// exactly what they saw in the Python path.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace track {

enum State { kNew = 0, kTracked = 1, kLost = 2, kRemoved = 3 };

struct Options {
    float high_threshold = 0.5f;
    float low_threshold = 0.1f;
    float new_track_threshold = 0.6f;
    float match_threshold = 0.8f;
    float proximity_threshold = 0.5f;
    float appearance_threshold = 0.25f;
    int buffer = 60;
    bool with_reid = true;
};

// One detector row: box in (x1, y1, w, h), the detector index and, optionally,
// the appearance embedding for that crop.
struct Detection {
    float box[4] = {0, 0, 0, 0};
    int idx = 0;
    float score = 0;
    int cls = 0;
    std::vector<float> feature;
};

class Track {
public:
    Track(const float* box, float score, int cls, const std::vector<float>* feature, int history = 50,
          float alpha = 0.9f);

    void update_features(const std::vector<float>& feature);
    void activate(double frame_id);
    void predict();
    void update(const Detection& detection, int frame_id);
    void re_activate(const Detection& detection, int frame_id, bool new_id);
    void mark_lost() { state_ = kLost; }
    void mark_removed() { state_ = kRemoved; }
    bool started() const { return has_mean_; }

    void tlwh(double* out) const;
    void xywh(double* out) const;
    void xyxy(double* out) const;

    int idx() const { return idx_; }
    int track_id() const { return track_id_; }
    int state() const { return state_; }
    bool is_activated() const { return is_activated_; }
    int frame_id() const { return frame_id_; }
    int start_frame() const { return start_frame_; }
    float score() const { return score_; }
    int cls() const { return cls_; }
    const std::vector<float>& smooth_feature() const { return smooth_feat_; }
    const double* mean() const { return mean_; }

    static void multi_predict(const std::vector<std::shared_ptr<Track>>& tracks);
    static void reset_id() { next_id_ = 0; }

private:
    static int next_id_;

    float stored_[4];      // the detector box, used until the filter takes over
    float score_;
    int cls_;
    int idx_;
    int track_id_ = 0;
    int state_ = kNew;
    bool is_activated_ = false;
    int start_frame_ = 0;
    int frame_id_ = 0;
    int tracklet_len_ = 0;
    bool has_mean_ = false;
    double mean_[8] = {0};
    double covariance_[8][8] = {{0}};
    float alpha_;
    std::vector<float> smooth_feat_;
    std::vector<float> curr_feat_;
};

class Tracker {
public:
    Tracker(const Options& options, double frame_rate);

    // Embedding length of the rows handed to `update`; set before the first frame.
    void set_feature_dim(size_t dim) { feature_dim_ = dim; }

    // `boxes` is count x 5 (x1, y1, w, h, idx), `scores` and `classes` are count
    // long, `features` is count x dim or null. Returns
    // (x1, y1, x2, y2, track_id, score, cls, idx) rows for activated tracks.
    std::vector<float> update(const float* boxes, const float* scores, const float* classes,
                              const float* features, int count);

    const std::vector<std::shared_ptr<Track>>& tracked_tracks() const { return tracked_; }
    const std::vector<std::shared_ptr<Track>>& lost_tracks() const { return lost_; }
    std::vector<std::shared_ptr<Track>>& removed_tracks() { return removed_; }
    int frame_id() const { return frame_id_; }

private:
    std::vector<double> costs(const std::vector<std::shared_ptr<Track>>& tracks,
                              const std::vector<Detection>& detections, int* rows,
                              int* columns) const;
    std::vector<Detection> init_track(const float* boxes, const float* scores, const float* classes,
                                     const float* features, const std::vector<int>& selection) const;

    Options options_;
    int max_time_lost_;
    std::vector<std::shared_ptr<Track>> tracked_;
    std::vector<std::shared_ptr<Track>> lost_;
    std::vector<std::shared_ptr<Track>> removed_;
    int frame_id_ = 0;
    size_t feature_dim_ = 0;
};

}  // namespace track
