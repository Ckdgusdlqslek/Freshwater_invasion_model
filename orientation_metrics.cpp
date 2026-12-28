#include "ebsd_restore/orientation_metrics.hpp"
#include "ebsd_restore/rotation.hpp"

#include <stdexcept>

namespace ebsd_restore {

MaskedAmdResult masked_amd(
    const cv::Mat& predicted,
    const cv::Mat& reference,
    const cv::Mat& mask
) {
    if (predicted.empty() || reference.empty() || mask.empty()) {
        throw std::invalid_argument("Maps and mask must not be empty.");
    }

    if (predicted.dims != 2 || reference.dims != 2 || mask.dims != 2) {
        throw std::invalid_argument("Maps and mask must be two-dimensional.");
    }

    if (predicted.type() != CV_64FC3 ||
        reference.type() != CV_64FC3) {
        throw std::invalid_argument(
            "Orientation maps must have type CV_64FC3."
        );
    }

    if (mask.type() != CV_8UC1) {
        throw std::invalid_argument("Mask must have type CV_8UC1.");
    }

    if (predicted.size() != reference.size() ||
        predicted.size() != mask.size()) {
        throw std::invalid_argument("Maps and mask must have identical sizes.");
    }

    // Validate the entire mask before computing any distances.
    for (int y = 0; y < mask.rows; ++y) {
        const auto* row = mask.ptr<unsigned char>(y);
        for (int x = 0; x < mask.cols; ++x) {
            if (row[x] != 0 && row[x] != 1) {
                throw std::invalid_argument(
                    "Mask values must be strictly 0 or 1."
                );
            }
        }
    }

    MaskedAmdResult result;
    double angle_sum = 0.0;

    for (int y = 0; y < mask.rows; ++y) {
        const auto* mask_row = mask.ptr<unsigned char>(y);
        const auto* predicted_row = predicted.ptr<cv::Vec3d>(y);
        const auto* reference_row = reference.ptr<cv::Vec3d>(y);

        for (int x = 0; x < mask.cols; ++x) {
            if (mask_row[x] == 0) {
                continue;
            }

            const auto& p = predicted_row[x];
            const auto& r = reference_row[x];

            angle_sum += orientation_angle(
                EulerNormalized{p[0], p[1], p[2]},
                EulerNormalized{r[0], r[1], r[2]}
            );
            ++result.evaluated_pixels;
        }
    }

    if (result.evaluated_pixels == 0) {
        throw std::invalid_argument("Mask selects no evaluation pixels.");
    }

    result.amd_rad =
        angle_sum / static_cast<double>(result.evaluated_pixels);

    return result;
}

}  // namespace ebsd_restore
