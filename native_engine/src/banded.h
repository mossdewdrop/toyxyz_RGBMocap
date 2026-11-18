// Banded linear solves for the contact plan.
//
// The reference builds two symmetric positive-definite band systems: a
// tridiagonal one that couples neighbouring stance adjustments and a
// pentadiagonal one that smooths the grounding target. scipy calls LAPACK's
// dgbsv (general band LU with partial pivoting); the systems here are provably
// symmetric positive definite, so a banded Cholesky gives the same solution
// with a smaller kernel and no pivoting. Expect agreement at round-off, not
// bit-identical digits.
#pragma once

#include <vector>

namespace banded {

// Solves `A x = b` for a symmetric positive-definite banded `A`.
//
// `diagonal` holds the main diagonal (n values) and `off[d]` the d-th
// off-diagonal above it (n - d - 1 values). `rhs` is n x columns, row-major,
// and is replaced by the solution. Returns false for a non-positive pivot,
// which means the caller handed over a system that is not positive definite.
bool symmetric_solve(const std::vector<double>& diagonal,
                     const std::vector<std::vector<double>>& off, int columns,
                     std::vector<double>& rhs);

}  // namespace banded
