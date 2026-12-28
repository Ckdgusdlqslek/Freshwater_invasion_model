#include "ebsd_restore/orientation_metrics.hpp"

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>

namespace {

cv::Mat zero_map(int rows = 1, int cols = 2) {
    return cv::Mat(rows, cols, CV_64FC3, cv::Scalar(0, 0, 0));
}

cv::Mat full_mask(int rows = 1, int cols = 2) {
    return cv::Mat(rows, cols, CV_8UC1, cv::Scalar(1));
}

}  // namespace

TEST(MaskedAmd, IdenticalMaps) {
    const auto map = zero_map();
    const auto result =
        ebsd_restore::masked_amd(map, map, full_mask());

    EXPECT_DOUBLE_EQ(result.amd_rad, 0.0);
    EXPECT_EQ(result.evaluated_pixels, 2U);
}

TEST(MaskedAmd, KnownMean) {
    const auto reference = zero_map();
    auto predicted = zero_map();

    // Angles: pi/2 and 0, so mean = pi/4.
    predicted.at<cv::Vec3d>(0, 0) = cv::Vec3d(0.25, 0, 0);

    const auto result =
        ebsd_restore::masked_amd(predicted, reference, full_mask());

    EXPECT_NEAR(result.amd_rad, std::acos(-1.0) / 4.0, 1e-12);
    EXPECT_EQ(result.evaluated_pixels, 2U);
}

TEST(MaskedAmd, ExcludesUnselectedPixels) {
    const auto reference = zero_map();
    auto predicted = zero_map();
    auto mask = full_mask();

    predicted.at<cv::Vec3d>(0, 0) = cv::Vec3d(0.25, 0, 0);
    predicted.at<cv::Vec3d>(0, 1) = cv::Vec3d(0.5, 0, 0);
    mask.at<unsigned char>(0, 1) = 0;

    const auto result =
        ebsd_restore::masked_amd(predicted, reference, mask);

    EXPECT_NEAR(result.amd_rad, std::acos(-1.0) / 2.0, 1e-12);
    EXPECT_EQ(result.evaluated_pixels, 1U);
}

TEST(MaskedAmd, EmptySelectionIsRejected) {
    const auto map = zero_map();
    const cv::Mat mask(1, 2, CV_8UC1, cv::Scalar(0));

    EXPECT_THROW(
        ebsd_restore::masked_amd(map, map, mask),
        std::invalid_argument
    );
}

TEST(MaskedAmd, SizeMismatchIsRejected) {
    const auto map = zero_map();

    EXPECT_THROW(
        ebsd_restore::masked_amd(map, map, full_mask(2, 2)),
        std::invalid_argument
    );
}

TEST(MaskedAmd, IncorrectTypesAreRejected) {
    const auto map = zero_map();
    const cv::Mat float_map(1, 2, CV_32FC3, cv::Scalar(0, 0, 0));
    const cv::Mat float_mask(1, 2, CV_32FC1, cv::Scalar(1));

    EXPECT_THROW(
        ebsd_restore::masked_amd(float_map, map, full_mask()),
        std::invalid_argument
    );
    EXPECT_THROW(
        ebsd_restore::masked_amd(map, map, float_mask),
        std::invalid_argument
    );
}

TEST(MaskedAmd, Mask255IsRejected) {
    const auto map = zero_map();
    const cv::Mat mask(1, 2, CV_8UC1, cv::Scalar(255));

    EXPECT_THROW(
        ebsd_restore::masked_amd(map, map, mask),
        std::invalid_argument
    );
}

TEST(MaskedAmd, InvalidSelectedEulerIsRejected) {
    const auto reference = zero_map();
    auto predicted = zero_map();

    predicted.at<cv::Vec3d>(0, 0)[0] =
        std::numeric_limits<double>::quiet_NaN();

    EXPECT_THROW(
        ebsd_restore::masked_amd(predicted, reference, full_mask()),
        std::invalid_argument
    );

    predicted.at<cv::Vec3d>(0, 0)[0] = 1.1;

    EXPECT_THROW(
        ebsd_restore::masked_amd(predicted, reference, full_mask()),
        std::invalid_argument
    );
}
