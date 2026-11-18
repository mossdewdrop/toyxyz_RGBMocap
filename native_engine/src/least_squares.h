// Bounded nonlinear least squares for the contact planners.
//
// Both planners minimize a least-squares objective whose Jacobian is banded, so
// the normal equations are a small band system we can factor directly. The
// reference drives scipy's trust-region-reflective solver (`trf`, lsmr); this is
// a projected Levenberg-Marquardt instead, which reaches the same minimizer for
// these problems without needing a sparse direct solver.
#pragma once

#include <functional>
#include <vector>

namespace least_squares {

// Supplies J^T J and J^T r for the least-squares objective at `x`.
// `diagonal` holds n entries, `off[d]` holds n - d - 1 entries; there are
// `width()` off-diagonals in total.
class NormalEquations {
public:
    virtual ~NormalEquations() = default;
    virtual int width() const = 0;
    virtual void operator()(const std::vector<double>& x, std::vector<double>& diagonal,
                            std::vector<std::vector<double>>& off,
                            std::vector<double>& gradient) const = 0;
};

struct Report {
    int iterations = 0;
    double cost_before = 0.0;
    double cost_after = 0.0;
    bool converged = false;
};

// `cost` is 0.5 * |r|^2. Returns false when the normal equations cannot be
// factored at all, which means the caller handed over a degenerate problem.
bool solve(const std::function<double(const std::vector<double>&)>& cost,
           const NormalEquations& normal, const std::vector<double>& lower,
           const std::vector<double>& upper, std::vector<double>& x, Report& report,
           int iterations = 60);

}  // namespace least_squares
