#pragma once

#include <opencv2/core.hpp>
#include <cstddef>

namespace ebsd_restore {

struct MaskedAmdResult {
    double amd_rad = 0.0;
    std::size_t evaluated_pixels = 0;
};

// predicted/reference: 2D CV_64FC3 normalized Euler maps.
// mask: same-size CV_8UC1, strictly 0 or 1.
// Only selected Euler values are inspected.
// Empty selection is an error.
MaskedAmdResult masked_amd(
    const cv::Mat& predicted,
    const cv::Mat& reference,
    const cv::Mat& mask
);

}  // namespace ebsd_restore
