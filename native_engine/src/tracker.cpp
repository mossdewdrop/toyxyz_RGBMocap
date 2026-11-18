#include "tracker.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace track {
namespace {

constexpr double kStdWeightPosition = 1.0 / 20.0;
constexpr double kStdWeightVelocity = 1.0 / 160.0;
constexpr double kDuplicateIou = 0.15;
constexpr double kSecondStageThreshold = 0.5;
constexpr double kUnconfirmedThreshold = 0.7;

// mean' = mean M^T and covariance' = M covariance M^T + motion, with M the
// constant-velocity motion model (M[i][i] = 1, M[i][4 + i] = 1 for i < 4).
void predict_once(double mean[8], double covariance[8][8]) {
    const double spread[8] = {kStdWeightPosition * mean[2], kStdWeightPosition * mean[3],
                              kStdWeightPosition * mean[2], kStdWeightPosition * mean[3],
                              kStdWeightVelocity * mean[2], kStdWeightVelocity * mean[3],
                              kStdWeightVelocity * mean[2], kStdWeightVelocity * mean[3]};
    double next[8][8];
    for (int row = 0; row < 8; ++row) {
        for (int column = 0; column < 8; ++column) {
            double value = covariance[row][column];
            if (row < 4) value += covariance[4 + row][column];
            if (column < 4) value += covariance[row][4 + column];
            if (row < 4 && column < 4) value += covariance[4 + row][4 + column];
            next[row][column] = value;
        }
    }
    double moved[8];
    for (int index = 0; index < 8; ++index)
        moved[index] = mean[index] + (index < 4 ? mean[4 + index] : 0.0);
    for (int index = 0; index < 8; ++index) {
        mean[index] = moved[index];
        next[index][index] += spread[index] * spread[index];
    }
    std::copy(&next[0][0], &next[0][0] + 64, &covariance[0][0]);
}

void initiate(const double measurement[4], double mean[8], double covariance[8][8]) {
    for (int index = 0; index < 4; ++index) {
        mean[index] = measurement[index];
        mean[4 + index] = 0.0;
    }
    const double spread[8] = {2 * kStdWeightPosition * measurement[2],
                              2 * kStdWeightPosition * measurement[3],
                              2 * kStdWeightPosition * measurement[2],
                              2 * kStdWeightPosition * measurement[3],
                              10 * kStdWeightVelocity * measurement[2],
                              10 * kStdWeightVelocity * measurement[3],
                              10 * kStdWeightVelocity * measurement[2],
                              10 * kStdWeightVelocity * measurement[3]};
    for (int row = 0; row < 8; ++row)
        for (int column = 0; column < 8; ++column) covariance[row][column] = 0.0;
    for (int index = 0; index < 8; ++index)
        covariance[index][index] = spread[index] * spread[index];
}

// In-place Cholesky solve for a 4x4 symmetric positive definite matrix.
bool cholesky_solve(const double matrix[4][4], const double* right, int columns, double* out) {
    double lower[4][4] = {{0}};
    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column <= row; ++column) {
            double sum = matrix[row][column];
            for (int index = 0; index < column; ++index) sum -= lower[row][index] * lower[column][index];
            if (row == column) {
                if (sum <= 0.0) return false;
                lower[row][column] = std::sqrt(sum);
            } else {
                lower[row][column] = sum / lower[column][column];
            }
        }
    }
    for (int column = 0; column < columns; ++column) {
        double forward[4];
        for (int row = 0; row < 4; ++row) {
            double sum = right[row * columns + column];
            for (int index = 0; index < row; ++index) sum -= lower[row][index] * forward[index];
            forward[row] = sum / lower[row][row];
        }
        for (int row = 3; row >= 0; --row) {
            double sum = forward[row];
            for (int index = row + 1; index < 4; ++index) sum -= lower[index][row] * out[index * columns + column];
            out[row * columns + column] = sum / lower[row][row];
        }
    }
    return true;
}

// Kalman correction step; returns false when the innovation covariance is not
// positive definite (the Python path would raise here as well).
bool update_once(double mean[8], double covariance[8][8], const double measurement[4]) {
    const double spread[4] = {kStdWeightPosition * mean[2], kStdWeightPosition * mean[3],
                              kStdWeightPosition * mean[2], kStdWeightPosition * mean[3]};
    double projected[4][4];
    for (int row = 0; row < 4; ++row)
        for (int column = 0; column < 4; ++column) projected[row][column] = covariance[row][column];
    for (int index = 0; index < 4; ++index)
        projected[index][index] += spread[index] * spread[index];
    // Invert the innovation covariance by solving against the identity.
    const double identity[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    double inverse[4][4];
    if (!cholesky_solve(projected, &identity[0][0], 4, &inverse[0][0])) return false;
    double gain[8][4];
    for (int row = 0; row < 8; ++row)
        for (int column = 0; column < 4; ++column) {
            double sum = 0.0;
            for (int index = 0; index < 4; ++index) sum += covariance[row][index] * inverse[index][column];
            gain[row][column] = sum;
        }
    // The innovation has to come from the predicted mean: the position rows are
    // written back into `mean` below, so reading it there would use corrected values.
    double innovation[4];
    for (int column = 0; column < 4; ++column) innovation[column] = measurement[column] - mean[column];
    for (int index = 0; index < 8; ++index) {
        double delta = 0.0;
        for (int column = 0; column < 4; ++column) delta += gain[index][column] * innovation[column];
        mean[index] += delta;
    }
    double reduced[8][8];
    for (int row = 0; row < 8; ++row) {
        for (int column = 0; column < 8; ++column) {
            double sum = 0.0;
            for (int first = 0; first < 4; ++first)
                for (int second = 0; second < 4; ++second)
                    sum += gain[row][first] * projected[first][second] * gain[column][second];
            reduced[row][column] = covariance[row][column] - sum;
        }
    }
    std::copy(&reduced[0][0], &reduced[0][0] + 64, &covariance[0][0]);
    return true;
}

double iou(const double* first, const double* second) {
    const double width = std::min(first[2], second[2]) - std::max(first[0], second[0]);
    const double height = std::min(first[3], second[3]) - std::max(first[1], second[1]);
    const double intersection = std::max(0.0, width) * std::max(0.0, height);
    const double outer = (first[2] - first[0]) * (first[3] - first[1]);
    const double inner = (second[2] - second[0]) * (second[3] - second[1]);
    return intersection / (outer + inner - intersection + 1e-7);
}

// Minimum-cost assignment on a padded square matrix, then pairs above the
// threshold are dropped; that is what `linear_assignment` does upstream.
void assign(const std::vector<double>& cost, int rows, int columns, double threshold,
            std::vector<std::pair<int, int>>& matches, std::vector<int>& unmatched_rows,
            std::vector<int>& unmatched_columns) {
    matches.clear();
    unmatched_rows.clear();
    unmatched_columns.clear();
    if (rows == 0 || columns == 0) {
        for (int row = 0; row < rows; ++row) unmatched_rows.push_back(row);
        for (int column = 0; column < columns; ++column) unmatched_columns.push_back(column);
        return;
    }
    const int size = std::max(rows, columns);
    const double pad = 1e6;
    std::vector<double> square(static_cast<size_t>(size) * size, pad);
    for (int row = 0; row < rows; ++row)
        for (int column = 0; column < columns; ++column)
            square[static_cast<size_t>(row) * size + column] = cost[static_cast<size_t>(row) * columns + column];

    // Hungarian algorithm with potentials (shortest augmenting paths).
    std::vector<double> u(static_cast<size_t>(size) + 1), v(static_cast<size_t>(size) + 1);
    std::vector<int> p(static_cast<size_t>(size) + 1), way(static_cast<size_t>(size) + 1);
    for (int row = 1; row <= size; ++row) {
        p[0] = row;
        int column0 = 0;
        std::vector<double> minimum(static_cast<size_t>(size) + 1,
                                    std::numeric_limits<double>::infinity());
        std::vector<char> used(static_cast<size_t>(size) + 1, 0);
        do {
            used[column0] = 1;
            const int row0 = p[column0];
            double delta = std::numeric_limits<double>::infinity();
            int column1 = 0;
            for (int column = 1; column <= size; ++column) {
                if (used[column]) continue;
                const double current =
                    square[static_cast<size_t>(row0 - 1) * size + column - 1] - u[row0] - v[column];
                if (current < minimum[column]) {
                    minimum[column] = current;
                    way[column] = column0;
                }
                if (minimum[column] < delta) {
                    delta = minimum[column];
                    column1 = column;
                }
            }
            for (int column = 0; column <= size; ++column) {
                if (used[column]) {
                    u[p[column]] += delta;
                    v[column] -= delta;
                } else {
                    minimum[column] -= delta;
                }
            }
            column0 = column1;
        } while (p[column0] != 0);
        do {
            const int column1 = way[column0];
            p[column0] = p[column1];
            column0 = column1;
        } while (column0);
    }
    std::vector<int> row_of_column(static_cast<size_t>(size) + 1, 0);
    for (int column = 1; column <= size; ++column)
        if (p[column]) row_of_column[p[column]] = column;
    std::vector<char> row_used(static_cast<size_t>(size) + 1, 0);
    for (int row = 1; row <= size; ++row) {
        const int column = row_of_column[row];
        if (column == 0) continue;
        if (row > rows || column > columns) continue;  // padding
        const double value = cost[static_cast<size_t>(row - 1) * columns + column - 1];
        if (value <= threshold) {
            matches.emplace_back(row - 1, column - 1);
            row_used[row] = 1;
        }
    }
    std::vector<char> column_used(static_cast<size_t>(size) + 1, 0);
    for (const auto& match : matches) column_used[match.second + 1] = 1;
    for (int row = 0; row < rows; ++row)
        if (!row_used[row + 1]) unmatched_rows.push_back(row);
    for (int column = 0; column < columns; ++column)
        if (!column_used[column + 1]) unmatched_columns.push_back(column);
}

double cosine_distance(const std::vector<float>& first, const std::vector<float>& second) {
    double dot = 0.0, left = 0.0, right = 0.0;
    const size_t size = std::min(first.size(), second.size());
    for (size_t index = 0; index < size; ++index) {
        const double a = first[index];
        const double b = second[index];
        dot += a * b;
        left += a * a;
        right += b * b;
    }
    if (left <= 0.0 || right <= 0.0) return 1.0;
    return std::max(0.0, 1.0 - dot / std::sqrt(left * right));
}

}  // namespace

int Track::next_id_ = 0;

Track::Track(const float* box, float score, int cls, const std::vector<float>* feature, int history,
             float alpha)
    : score_(score), cls_(cls), idx_(0), alpha_(alpha) {
    (void)history;  // only the smoothed prototype is kept; the history is never read
    for (int index = 0; index < 4; ++index) stored_[index] = box[index];
    idx_ = static_cast<int>(box[4]);
    if (feature != nullptr) update_features(*feature);
}

void Track::update_features(const std::vector<float>& feature) {
    double norm = 0.0;
    for (float value : feature) norm += static_cast<double>(value) * value;
    norm = std::sqrt(norm);
    const float divisor = static_cast<float>(norm);
    std::vector<float> values(feature.size());
    for (size_t index = 0; index < feature.size(); ++index)
        values[index] = divisor > 0.0f ? feature[index] / divisor : 0.0f;
    curr_feat_ = values;
    if (smooth_feat_.empty()) {
        smooth_feat_ = values;
    } else {
        for (size_t index = 0; index < values.size() && index < smooth_feat_.size(); ++index)
            smooth_feat_[index] = alpha_ * smooth_feat_[index] + (1.0f - alpha_) * values[index];
    }
    double length = 0.0;
    for (float value : smooth_feat_) length += static_cast<double>(value) * value;
    length = std::sqrt(length);
    if (length > 0.0)
        for (float& value : smooth_feat_) value = static_cast<float>(value / length);
}

void Track::tlwh(double* out) const {
    if (!has_mean_) {
        for (int index = 0; index < 4; ++index) out[index] = stored_[index];
        return;
    }
    out[0] = mean_[0] - mean_[2] / 2.0;
    out[1] = mean_[1] - mean_[3] / 2.0;
    out[2] = mean_[2];
    out[3] = mean_[3];
}

void Track::xywh(double* out) const {
    tlwh(out);
    out[0] += out[2] / 2.0;
    out[1] += out[3] / 2.0;
}

void Track::xyxy(double* out) const {
    tlwh(out);
    out[2] += out[0];
    out[3] += out[1];
}

void Track::activate(double frame_id) {
    // The filter works on centres; the detection box is (x1, y1, w, h).
    const double measurement[4] = {stored_[0] + stored_[2] / 2.0, stored_[1] + stored_[3] / 2.0,
                                   stored_[2], stored_[3]};
    initiate(measurement, mean_, covariance_);
    has_mean_ = true;
    tracklet_len_ = 0;
    state_ = kTracked;
    if (frame_id == 1) is_activated_ = true;
    frame_id_ = static_cast<int>(frame_id);
    start_frame_ = static_cast<int>(frame_id);
    track_id_ = ++next_id_;
}

void Track::predict() {
    if (!has_mean_) return;
    if (state_ != kTracked) {
        mean_[6] = 0.0;
        mean_[7] = 0.0;
    }
    predict_once(mean_, covariance_);
}

void Track::update(const Detection& detection, int frame_id) {
    if (!detection.feature.empty()) update_features(detection.feature);
    frame_id_ = frame_id;
    ++tracklet_len_;
    const double measurement[4] = {detection.box[0] + detection.box[2] / 2.0,
                                   detection.box[1] + detection.box[3] / 2.0, detection.box[2],
                                   detection.box[3]};
    update_once(mean_, covariance_, measurement);
    state_ = kTracked;
    is_activated_ = true;
    score_ = detection.score;
    cls_ = detection.cls;
    idx_ = detection.idx;
}

void Track::re_activate(const Detection& detection, int frame_id, bool new_id) {
    if (!detection.feature.empty()) update_features(detection.feature);
    const double measurement[4] = {detection.box[0] + detection.box[2] / 2.0,
                                   detection.box[1] + detection.box[3] / 2.0, detection.box[2],
                                   detection.box[3]};
    update_once(mean_, covariance_, measurement);
    tracklet_len_ = 0;
    state_ = kTracked;
    is_activated_ = true;
    frame_id_ = frame_id;
    if (new_id) track_id_ = ++next_id_;
    score_ = detection.score;
    cls_ = detection.cls;
    idx_ = detection.idx;
}

void Track::multi_predict(const std::vector<std::shared_ptr<Track>>& tracks) {
    for (const auto& track : tracks) {
        if (!track->has_mean_) continue;
        predict_once(track->mean_, track->covariance_);
    }
}

Tracker::Tracker(const Options& options, double frame_rate)
    : options_(options), max_time_lost_(static_cast<int>(frame_rate / 30.0 * options.buffer)) {
    Track::reset_id();
}

std::vector<Detection> Tracker::init_track(const float* boxes, const float* scores,
                                           const float* classes, const float* features,
                                           const std::vector<int>& selection) const {
    std::vector<Detection> out;
    out.reserve(selection.size());
    for (int index : selection) {
        Detection detection;
        for (int axis = 0; axis < 4; ++axis) detection.box[axis] = boxes[index * 5 + axis];
        detection.idx = static_cast<int>(boxes[index * 5 + 4]);
        detection.score = scores[index];
        detection.cls = classes == nullptr ? 0 : static_cast<int>(classes[index]);
        if (features != nullptr && feature_dim_ > 0) {
            detection.feature.assign(features + static_cast<size_t>(index) * feature_dim_,
                                     features + static_cast<size_t>(index + 1) * feature_dim_);
        }
        out.emplace_back(std::move(detection));
    }
    return out;
}

std::vector<double> Tracker::costs(const std::vector<std::shared_ptr<Track>>& tracks,
                                   const std::vector<Detection>& detections, int* rows,
                                   int* columns) const {
    *rows = static_cast<int>(tracks.size());
    *columns = static_cast<int>(detections.size());
    std::vector<double> result(static_cast<size_t>(*rows) * *columns, 0.0);
    if (*rows == 0 || *columns == 0) return result;

    for (int row = 0; row < *rows; ++row) {
        double first[4];
        tracks[row]->xyxy(first);
        for (int column = 0; column < *columns; ++column) {
            const Detection& detection = detections[column];
            const double second[4] = {detection.box[0], detection.box[1],
                                      detection.box[0] + detection.box[2],
                                      detection.box[1] + detection.box[3]};
            // The reference quantises the overlap to float32 before fusing.
            const float overlap = static_cast<float>(iou(first, second));
            const float distance = 1.0f - overlap;
            result[static_cast<size_t>(row) * *columns + column] =
                1.0 - static_cast<double>(1.0f - distance) * detection.score;
        }
    }
    if (!options_.with_reid) return result;
    for (int row = 0; row < *rows; ++row) {
        double first[4];
        tracks[row]->xyxy(first);
        const std::vector<float>& feature = tracks[row]->smooth_feature();
        if (feature.empty()) continue;
        for (int column = 0; column < *columns; ++column) {
            const Detection& detection = detections[column];
            const double second[4] = {detection.box[0], detection.box[1],
                                      detection.box[0] + detection.box[2],
                                      detection.box[1] + detection.box[3]};
            const float overlap = static_cast<float>(iou(first, second));
            double appearance = 1.0;
            // Appearance only refines pairs that already overlap: the reference
            // masks it out where the IoU distance exceeds the proximity threshold,
            // so it can break a tie between similar people but never pull a track
            // onto a box it barely covers.
            if (!detection.feature.empty() && overlap >= options_.proximity_threshold) {
                appearance = cosine_distance(feature, detection.feature) / 2.0;
                if (appearance > options_.appearance_threshold) appearance = 1.0;
            }
            const size_t index = static_cast<size_t>(row) * *columns + column;
            result[index] = std::min(result[index], appearance);
        }
    }
    return result;
}

std::vector<float> Tracker::update(const float* boxes, const float* scores, const float* classes,
                                   const float* features, int count) {
    ++frame_id_;
    std::vector<int> high, low;
    for (int index = 0; index < count; ++index) {
        if (scores[index] >= options_.high_threshold) {
            high.push_back(index);
        } else if (scores[index] > options_.low_threshold &&
                   scores[index] < options_.high_threshold) {
            low.push_back(index);
        }
    }
    std::vector<Detection> detections = init_track(boxes, scores, classes, features, high);

    std::vector<std::shared_ptr<Track>> unconfirmed, confirmed;
    for (const auto& track : tracked_)
        (track->is_activated() ? confirmed : unconfirmed).push_back(track);
    std::vector<std::shared_ptr<Track>> pool = confirmed;
    {
        std::unordered_set<int> seen;
        for (const auto& track : pool) seen.insert(track->track_id());
        for (const auto& track : lost_)
            if (!seen.count(track->track_id())) pool.push_back(track);
    }
    Track::multi_predict(pool);

    std::vector<std::shared_ptr<Track>> activated, refind, lost, removed;
    int rows = 0, columns = 0;
    std::vector<double> cost = costs(pool, detections, &rows, &columns);
    std::vector<std::pair<int, int>> matches;
    std::vector<int> unmatched_pool, unmatched_detections;
    assign(cost, rows, columns, options_.match_threshold, matches, unmatched_pool,
           unmatched_detections);
    for (const auto& match : matches) {
        std::shared_ptr<Track>& track = pool[match.first];
        const Detection& detection = detections[match.second];
        if (track->state() == kTracked) {
            track->update(detection, frame_id_);
            activated.push_back(track);
        } else {
            track->re_activate(detection, frame_id_, false);
            refind.push_back(track);
        }
    }

    std::vector<Detection> second = init_track(boxes, scores, classes, features, low);
    std::vector<std::shared_ptr<Track>> remaining;
    for (int index : unmatched_pool)
        if (pool[index]->state() == kTracked) remaining.push_back(pool[index]);
    {
        const int second_rows = static_cast<int>(remaining.size());
        const int second_columns = static_cast<int>(second.size());
        std::vector<double> iou_cost(static_cast<size_t>(second_rows) * second_columns, 0.0);
        for (int row = 0; row < second_rows; ++row) {
            double first[4];
            remaining[row]->xyxy(first);
            for (int column = 0; column < second_columns; ++column) {
                const Detection& detection = second[column];
                const double other[4] = {detection.box[0], detection.box[1],
                                         detection.box[0] + detection.box[2],
                                         detection.box[1] + detection.box[3]};
                iou_cost[static_cast<size_t>(row) * second_columns + column] =
                    1.0 - static_cast<double>(static_cast<float>(iou(first, other)));
            }
        }
        std::vector<int> unmatched_remaining, unused_columns;
        assign(iou_cost, second_rows, second_columns, kSecondStageThreshold, matches,
               unmatched_remaining, unused_columns);
        for (const auto& match : matches) {
            std::shared_ptr<Track>& track = remaining[match.first];
            const Detection& detection = second[match.second];
            if (track->state() == kTracked) {
                track->update(detection, frame_id_);
                activated.push_back(track);
            } else {
                track->re_activate(detection, frame_id_, false);
                refind.push_back(track);
            }
        }
        for (int index : unmatched_remaining) {
            std::shared_ptr<Track>& track = remaining[index];
            if (track->state() != kLost) {
                track->mark_lost();
                lost.push_back(track);
            }
        }
    }

    std::vector<Detection> leftovers;
    for (int index : unmatched_detections) leftovers.push_back(detections[index]);
    {
        cost = costs(unconfirmed, leftovers, &rows, &columns);
        std::vector<int> unmatched_unconfirmed;
        std::vector<int> unused_columns;
        assign(cost, rows, columns, kUnconfirmedThreshold, matches, unmatched_unconfirmed,
               unused_columns);
        for (const auto& match : matches) {
            unconfirmed[match.first]->update(leftovers[match.second], frame_id_);
            activated.push_back(unconfirmed[match.first]);
        }
        for (int index : unmatched_unconfirmed) {
            unconfirmed[index]->mark_removed();
            removed.push_back(unconfirmed[index]);
        }
    }

    for (const Detection& detection : leftovers) {
        if (detection.score < options_.new_track_threshold) continue;
        auto track = std::make_shared<Track>(&detection.box[0], detection.score, detection.cls,
                                             detection.feature.empty() ? nullptr : &detection.feature);
        track->activate(frame_id_);
        activated.push_back(track);
    }

    for (const auto& track : lost_)
        if (frame_id_ - track->frame_id() > max_time_lost_) {
            track->mark_removed();
            removed.push_back(track);
        }

    auto joint = [](const std::vector<std::shared_ptr<Track>>& first,
                    const std::vector<std::shared_ptr<Track>>& second) {
        std::unordered_set<int> seen;
        std::vector<std::shared_ptr<Track>> rows_out;
        rows_out.reserve(first.size() + second.size());
        for (const auto& track : first) {
            seen.insert(track->track_id());
            rows_out.push_back(track);
        }
        for (const auto& track : second)
            if (!seen.count(track->track_id())) rows_out.push_back(track);
        return rows_out;
    };
    auto minus = [](const std::vector<std::shared_ptr<Track>>& first,
                    const std::vector<std::shared_ptr<Track>>& second) {
        std::unordered_set<int> removed_ids;
        for (const auto& track : second) removed_ids.insert(track->track_id());
        std::vector<std::shared_ptr<Track>> rows_out;
        for (const auto& track : first)
            if (!removed_ids.count(track->track_id())) rows_out.push_back(track);
        return rows_out;
    };

    std::vector<std::shared_ptr<Track>> kept;
    for (const auto& track : tracked_)
        if (track->state() == kTracked) kept.push_back(track);
    tracked_ = joint(kept, activated);
    tracked_ = joint(tracked_, refind);
    lost_ = minus(lost_, tracked_);
    lost_.insert(lost_.end(), lost.begin(), lost.end());
    lost_ = minus(lost_, removed_);
    // Duplicate suppression: drop the younger of any pair of near-identical boxes.
    {
        const int first_rows = static_cast<int>(tracked_.size());
        const int second_rows = static_cast<int>(lost_.size());
        std::vector<char> drop_first(static_cast<size_t>(first_rows), 0);
        std::vector<char> drop_second(static_cast<size_t>(second_rows), 0);
        for (int row = 0; row < first_rows; ++row) {
            double first[4];
            tracked_[row]->xyxy(first);
            for (int column = 0; column < second_rows; ++column) {
                double second[4];
                lost_[column]->xyxy(second);
                if (1.0 - static_cast<double>(static_cast<float>(iou(first, second))) >= kDuplicateIou)
                    continue;
                const int first_age = tracked_[row]->frame_id() - tracked_[row]->start_frame();
                const int second_age = lost_[column]->frame_id() - lost_[column]->start_frame();
                if (first_age > second_age) {
                    drop_second[column] = 1;
                } else {
                    drop_first[row] = 1;
                }
            }
        }
        std::vector<std::shared_ptr<Track>> kept_first, kept_second;
        for (int row = 0; row < first_rows; ++row)
            if (!drop_first[row]) kept_first.push_back(tracked_[row]);
        for (int column = 0; column < second_rows; ++column)
            if (!drop_second[column]) kept_second.push_back(lost_[column]);
        tracked_ = std::move(kept_first);
        lost_ = std::move(kept_second);
    }
    removed_.insert(removed_.end(), removed.begin(), removed.end());
    if (removed_.size() > 1000) removed_.erase(removed_.begin(), removed_.end() - 999);

    std::vector<float> out;
    for (const auto& track : tracked_) {
        if (!track->is_activated()) continue;
        double box[4];
        track->xyxy(box);
        out.push_back(static_cast<float>(box[0]));
        out.push_back(static_cast<float>(box[1]));
        out.push_back(static_cast<float>(box[2]));
        out.push_back(static_cast<float>(box[3]));
        out.push_back(static_cast<float>(track->track_id()));
        out.push_back(track->score());
        out.push_back(static_cast<float>(track->cls()));
        out.push_back(static_cast<float>(track->idx()));
    }
    return out;
}

}  // namespace track
