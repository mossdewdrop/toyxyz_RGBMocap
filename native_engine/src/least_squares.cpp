#include "least_squares.h"

#include <algorithm>
#include <cmath>

#include "banded.h"

namespace least_squares {
namespace {

double clamp(double value, double low, double high) { return std::min(high, std::max(low, value)); }

}  // namespace

bool solve(const std::function<double(const std::vector<double>&)>& cost,
           const NormalEquations& normal, const std::vector<double>& lower,
           const std::vector<double>& upper, std::vector<double>& x, Report& report,
           int iterations) {
    report = Report{};
    const size_t size = x.size();
    const int width = normal.width();
    if (size == 0 || lower.size() != size || upper.size() != size) return false;
    if (width < 0 || static_cast<size_t>(width) >= size) return false;
    report.cost_before = cost(x);
    double best = report.cost_before;
    std::vector<double> step(size, 0.0);
    std::vector<double> trial(size, 0.0);
    report.converged = false;
    double damping = 1e-13;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        report.iterations = iteration + 1;
        std::vector<double> diagonal, gradient;
        std::vector<std::vector<double>> off;
        normal(x, diagonal, off, gradient);
        if (diagonal.size() != size || gradient.size() != size ||
            static_cast<int>(off.size()) != width)
            return false;
        // Projected Gauss-Newton: a variable resting on a bound whose gradient
        // pushes further out is frozen, which turns the step into the reduced
        // problem's Newton direction.
        size_t free_count = 0;
        for (size_t index = 0; index < size; ++index) {
            const bool at_lower = x[index] <= lower[index] + 1e-15 * (1.0 + std::fabs(lower[index]));
            const bool at_upper = x[index] >= upper[index] - 1e-15 * (1.0 + std::fabs(upper[index]));
            // A variable with no curvature at all is unconstrained: holding it
            // still keeps a singular direction out of the factorisation.
            const bool inert = !(diagonal[index] > 0.0);
            const bool frozen = inert || (at_lower && gradient[index] > 0.0) ||
                                (at_upper && gradient[index] < 0.0);
            if (!frozen) {
                ++free_count;
                continue;
            }
            diagonal[index] = 1.0;
            gradient[index] = 0.0;
            for (int depth = 1; depth <= width; ++depth) {
                const size_t ahead = index + static_cast<size_t>(depth);
                if (ahead < size) off[static_cast<size_t>(depth - 1)][index] = 0.0;
                const size_t behind = index - static_cast<size_t>(depth);
                if (index >= static_cast<size_t>(depth))
                    off[static_cast<size_t>(depth - 1)][behind] = 0.0;
            }
        }
        if (free_count == 0) {
            report.converged = true;
            break;
        }
        double largest = 0.0;
        for (double value : diagonal) largest = std::max(largest, std::fabs(value));
        if (!(largest > 0.0)) break;
        const std::vector<double> plain_diagonal = diagonal;
        const std::vector<std::vector<double>> plain_off = off;
        // Levenberg-Marquardt: a step that cannot be accepted is retried with more
        // damping, which bounds the near-degenerate directions instead of giving up.
        bool accepted = false;
        double moved = 0.0;
        for (; damping <= 1e3; damping *= 10.0) {
            diagonal = plain_diagonal;
            off = plain_off;
            for (double& value : diagonal) value += damping * largest;
            step = gradient;
            for (double& value : step) value = -value;
            if (!banded::symmetric_solve(diagonal, off, 1, step)) return false;
            for (double scale = 1.0; scale > 1.0 / 4096.0; scale *= 0.5) {
                double distance = 0.0;
                for (size_t index = 0; index < size; ++index) {
                    trial[index] =
                        clamp(x[index] + scale * step[index], lower[index], upper[index]);
                    distance = std::max(distance, std::fabs(trial[index] - x[index]));
                }
                const double value = cost(trial);
                if (value < best) {
                    std::copy(trial.begin(), trial.end(), x.begin());
                    best = value;
                    moved = distance;
                    accepted = true;
                    break;
                }
            }
            if (accepted) break;
        }
        if (!accepted) {
            report.converged = true;
            break;
        }
        damping = std::max(damping * 0.25, 1e-13);
        if (moved < 1e-13) {
            report.converged = true;
            break;
        }
    }
    report.cost_after = best;
    return true;
}

}  // namespace least_squares
