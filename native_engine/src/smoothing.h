// One-dimensional smoothing with scipy's semantics.
//
// The reference pipeline leans on `scipy.ndimage.gaussian_filter1d` everywhere
// (roll stabilisation, contact envelopes, speed estimates). Reproducing its
// kernel and boundary rule keeps the C++ stages comparable number for number.
#pragma once

#include <vector>

namespace smoothing {

// Gaussian smoothing of one sequence, equivalent to
// `gaussian_filter1d(input, sigma, mode='nearest', truncate=truncate)`: the
// kernel radius is `truncate * sigma + 0.5` rounded down, weights are normalised,
// and out-of-range samples repeat the nearest edge value. The default matches
// scipy's own default; a reference that passes `truncate=3` must say so.
void gaussian_filter1d(const double* input, int frames, double sigma, std::vector<double>& out,
                       double truncate = 4.0);

// Sliding maximum over a centred window, edges extended with the nearest sample
// (`scipy.ndimage.maximum_filter1d(..., mode='nearest')`).
void maximum_filter1d(const double* input, int frames, int size, std::vector<double>& out);

// Sliding minimum over a centred window, edges extended with the nearest sample
// (`scipy.ndimage.minimum_filter1d(..., mode='nearest')`). `size` should be odd.
void minimum_filter1d(const double* input, int frames, int size, std::vector<double>& out);

// One-dimensional gradient with unit spacing, as `numpy.gradient` computes it:
// one-sided differences at the ends, central differences inside.
void gradient(const double* input, int frames, std::vector<double>& out);

}  // namespace smoothing
