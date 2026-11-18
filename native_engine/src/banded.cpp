#include "banded.h"

#include <algorithm>
#include <cmath>

namespace banded {

bool symmetric_solve(const std::vector<double>& diagonal,
                     const std::vector<std::vector<double>>& off, int columns,
                     std::vector<double>& rhs) {
    const int size = static_cast<int>(diagonal.size());
    const int width = static_cast<int>(off.size());
    if (size <= 0 || columns < 0) return false;
    if (width >= size) return false;
    for (int depth = 0; depth < width; ++depth)
        if (static_cast<int>(off[static_cast<size_t>(depth)].size()) != size - depth - 1)
            return false;
    if (static_cast<int>(rhs.size()) != size * columns) return false;

    // lower[d][i] = L[i][i - d]; the first d entries of each band are unused.
    std::vector<std::vector<double>> lower(
        static_cast<size_t>(width + 1), std::vector<double>(static_cast<size_t>(size), 0.0));
    for (int row = 0; row < size; ++row) {
        for (int column = std::max(0, row - width); column <= row; ++column) {
            double sum = (column == row)
                             ? diagonal[static_cast<size_t>(row)]
                             : off[static_cast<size_t>(row - column - 1)]
                                  [static_cast<size_t>(column)];
            // Both L[row][inner] and L[column][inner] vanish once inner drops
            // more than `width` below their row, so the row bound is the one
            // that matters here.
            for (int inner = std::max(0, row - width); inner < column; ++inner)
                sum -= lower[static_cast<size_t>(row - inner)][static_cast<size_t>(row)] *
                       lower[static_cast<size_t>(column - inner)][static_cast<size_t>(column)];
            if (column == row) {
                if (!(sum > 0.0)) return false;
                lower[0][static_cast<size_t>(row)] = std::sqrt(sum);
            } else {
                lower[static_cast<size_t>(row - column)][static_cast<size_t>(row)] =
                    sum / lower[0][static_cast<size_t>(column)];
            }
        }
    }

    for (int column = 0; column < columns; ++column) {
        double* values = rhs.data() + static_cast<size_t>(column) * static_cast<size_t>(size);
        // Forward substitution: L y = b.
        for (int row = 0; row < size; ++row) {
            double sum = values[row];
            for (int inner = std::max(0, row - width); inner < row; ++inner)
                sum -= lower[static_cast<size_t>(row - inner)][static_cast<size_t>(row)] *
                       values[inner];
            values[row] = sum / lower[0][static_cast<size_t>(row)];
        }
        // Back substitution: L^T x = y.
        for (int row = size - 1; row >= 0; --row) {
            double sum = values[row];
            for (int inner = row + 1; inner <= std::min(size - 1, row + width); ++inner)
                sum -= lower[static_cast<size_t>(inner - row)][static_cast<size_t>(inner)] *
                       values[inner];
            values[row] = sum / lower[0][static_cast<size_t>(row)];
        }
    }
    return true;
}

}  // namespace banded
