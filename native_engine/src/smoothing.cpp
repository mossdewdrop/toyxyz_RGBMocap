#include "smoothing.h"

#include <algorithm>
#include <cmath>

namespace smoothing {

void gaussian_filter1d(const double* input, int frames, double sigma, std::vector<double>& out,
                       double truncate) {
    out.assign(input, input + frames);
    if (frames <= 0 || !(sigma > 0.0)) return;
    const int radius = static_cast<int>(truncate * sigma + 0.5);
    if (radius < 1) return;
    std::vector<double> weights(static_cast<size_t>(2 * radius + 1));
    double total = 0.0;
    for (int offset = -radius; offset <= radius; ++offset) {
        const double value = std::exp(-0.5 / (sigma * sigma) * static_cast<double>(offset) * offset);
        weights[static_cast<size_t>(offset + radius)] = value;
        total += value;
    }
    for (double& weight : weights) weight /= total;
    for (int frame = 0; frame < frames; ++frame) {
        double sum = 0.0;
        for (int offset = -radius; offset <= radius; ++offset) {
            int index = frame + offset;
            if (index < 0) index = 0;
            if (index >= frames) index = frames - 1;
            sum += weights[static_cast<size_t>(offset + radius)] * input[index];
        }
        out[static_cast<size_t>(frame)] = sum;
    }
}

void minimum_filter1d(const double* input, int frames, int size, std::vector<double>& out) {
    out.assign(input, input + frames);
    if (frames <= 0 || size <= 1) return;
    const int before = (size - 1) / 2;
    const int after = size - 1 - before;
    for (int frame = 0; frame < frames; ++frame) {
        double lowest = input[frame];
        for (int offset = -before; offset <= after; ++offset) {
            int index = frame + offset;
            if (index < 0) index = 0;
            if (index >= frames) index = frames - 1;
            lowest = std::min(lowest, input[index]);
        }
        out[static_cast<size_t>(frame)] = lowest;
    }
}

void maximum_filter1d(const double* input, int frames, int size, std::vector<double>& out) {
    out.assign(input, input + frames);
    if (frames <= 0 || size <= 1) return;
    const int before = (size - 1) / 2;
    const int after = size - 1 - before;
    for (int frame = 0; frame < frames; ++frame) {
        double highest = input[frame];
        for (int offset = -before; offset <= after; ++offset) {
            int index = frame + offset;
            if (index < 0) index = 0;
            if (index >= frames) index = frames - 1;
            highest = std::max(highest, input[index]);
        }
        out[static_cast<size_t>(frame)] = highest;
    }
}

void gradient(const double* input, int frames, std::vector<double>& out) {
    out.assign(input, input + frames);
    if (frames < 2) {
        for (double& value : out) value = 0.0;
        return;
    }
    out[0] = input[1] - input[0];
    out[static_cast<size_t>(frames - 1)] = input[frames - 1] - input[frames - 2];
    for (int frame = 1; frame + 1 < frames; ++frame)
        out[static_cast<size_t>(frame)] =
            0.5 * (input[frame + 1] - input[frame - 1]);
}

}  // namespace smoothing
