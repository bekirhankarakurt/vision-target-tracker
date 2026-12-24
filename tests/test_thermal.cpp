// All frames here are synthetic; no recording from a real IR sensor is involved.
#include "test_harness.hpp"

#include "vtt/thermal.hpp"

#include <opencv2/core.hpp>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

using vtt::ContrastRange;
using vtt::ThermalConfig;

namespace {

/// Message of the std::runtime_error raised while reading @p data, or "" if there is none.
std::string read_error(const std::string& data) {
    std::istringstream in(data);
    cv::Mat image;
    try {
        static_cast<void>(vtt::read_pgm16(in, image));
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return {};
}

bool fails_with(const std::string& data, const std::string& message) {
    return read_error(data).find(message) != std::string::npos;
}

bool rejects(const cv::Mat& image, const ThermalConfig& config) {
    try {
        static_cast<void>(vtt::normalise_thermal(image, config));
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

/// 100x100 horizontal ramp from 7000 to 7990 counts.
cv::Mat ramp() {
    cv::Mat image(100, 100, CV_16UC1);
    for (int y = 0; y < image.rows; ++y) {
        for (int x = 0; x < image.cols; ++x) {
            image.at<std::uint16_t>(y, x) = static_cast<std::uint16_t>(7000 + 10 * x);
        }
    }
    return image;
}

int gray_at(const cv::Mat& bgr, int y, int x) {
    return bgr.at<cv::Vec3b>(y, x)[0];
}

}  // namespace

VTT_TEST(pgm_decodes_big_endian_samples_and_comments) {
    std::istringstream in(std::string("P5 # sensor\n# second comment\n2 1\n16383\n") +
                          std::string("\x01\x02\x3f\xff", 4));
    cv::Mat image;
    CHECK(vtt::read_pgm16(in, image));
    CHECK(image.type() == CV_16UC1 && image.size() == cv::Size(2, 1));
    CHECK(image.at<std::uint16_t>(0, 0) == 0x0102);
    CHECK(image.at<std::uint16_t>(0, 1) == 0x3fff);
    CHECK(!vtt::read_pgm16(in, image));
}

VTT_TEST(pgm_round_trip_of_concatenated_frames) {
    cv::Mat first = ramp();
    first.at<std::uint16_t>(0, 0) = 0;
    first.at<std::uint16_t>(99, 99) = 65535;
    const cv::Mat second(3, 5, CV_16UC1, cv::Scalar(0x0a23));  // bytes that look like header text
    std::stringstream stream;
    vtt::write_pgm16(stream, first);
    vtt::write_pgm16(stream, second);
    cv::Mat image;
    CHECK(vtt::read_pgm16(stream, image));
    CHECK(image.size() == first.size() && cv::norm(image, first, cv::NORM_INF) == 0.0);
    CHECK(vtt::read_pgm16(stream, image));
    CHECK(image.size() == second.size() && cv::norm(image, second, cv::NORM_INF) == 0.0);
    CHECK(!vtt::read_pgm16(stream, image));
}

VTT_TEST(pgm_rejects_malformed_headers) {
    CHECK(fails_with("P", "not a binary PGM"));
    CHECK(fails_with("P2\n1 1\n65535\n1", "not a binary PGM"));
    CHECK(fails_with("P51 1\n65535\n", "not a binary PGM"));
    CHECK(fails_with("RIFF", "not a binary PGM"));
    CHECK(fails_with("P5\n", "expected width"));
    CHECK(fails_with("P5\n# never ends", "expected width"));
    CHECK(fails_with("P5\n-2 1\n65535\n", "expected width"));
    CHECK(fails_with("P5\n2 x\n65535\n", "expected height"));
    CHECK(fails_with("P5\n2 1\n", "expected maxval"));
    CHECK(fails_with("P5\n2x1\n65535\n", "no whitespace after width"));
    CHECK(fails_with("P5\n2 1\n65535", "no whitespace after maxval"));
    CHECK(fails_with("P5\n0 1\n65535\n", "width is zero"));
    CHECK(fails_with("P5\n1 0\n65535\n", "height is zero"));
    CHECK(fails_with("P5\n8193 1\n65535\n", "width is above 8192"));
    CHECK(fails_with("P5\n1 99999999999999999999\n65535\n", "height is above 8192"));
    CHECK(fails_with("P5\n1 1\n65536\n", "maxval is above 65535"));
    CHECK(fails_with("P5\n1 1\n255\nA", "8-bit"));
}

VTT_TEST(pgm_rejects_bad_pixel_data) {
    CHECK(fails_with("P5\n2 1\n65535\nabc", "truncated"));
    CHECK(fails_with("P5\n8192 8192\n65535\n", "truncated"));
    CHECK(fails_with("P5\n1 1\n1023\n" + std::string("\x04\x00", 2), "above maxval"));
    CHECK(read_error("P5\n1 1\n1023\n" + std::string("\x03\xff", 2)).empty());
}

VTT_TEST(normalise_stretches_a_narrow_band) {
    const cv::Mat bgr = vtt::normalise_thermal(ramp());
    CHECK(bgr.type() == CV_8UC3 && bgr.size() == cv::Size(100, 100));
    CHECK(gray_at(bgr, 50, 0) == 0);
    CHECK(gray_at(bgr, 50, 99) == 255);
    CHECK_NEAR(gray_at(bgr, 50, 50), 128.8, 1.0);
    const cv::Vec3b& pixel = bgr.at<cv::Vec3b>(50, 50);
    CHECK(pixel[0] == pixel[1] && pixel[1] == pixel[2]);
}

VTT_TEST(normalise_ignores_hot_and_dead_pixels) {
    cv::Mat image = ramp();
    const ContrastRange clean = vtt::contrast_range(image);
    for (int i = 0; i < 5; ++i) {
        image.at<std::uint16_t>(10 * i, 50) = 65535;
        image.at<std::uint16_t>(10 * i + 5, 50) = 0;
    }
    const ContrastRange noisy = vtt::contrast_range(image);
    CHECK_NEAR(noisy.low, clean.low, 1e-9);
    CHECK_NEAR(noisy.high, clean.high, 1e-9);
    const cv::Mat bgr = vtt::normalise_thermal(image);
    CHECK(gray_at(bgr, 0, 50) == 255);
    CHECK(gray_at(bgr, 5, 50) == 0);
    // Min/max scaling is what the percentiles protect against.
    const ContrastRange full = vtt::contrast_range(image, ThermalConfig{0.0, 100.0, 1});
    CHECK_NEAR(full.low, 0.0, 1e-9);
    CHECK_NEAR(full.high, 65535.0, 1e-9);
}

VTT_TEST(normalise_handles_flat_and_low_contrast_frames) {
    for (const int level : {0, 7000, 65535}) {
        const cv::Mat bgr = vtt::normalise_thermal(cv::Mat(20, 20, CV_16UC1, cv::Scalar(level)));
        CHECK_NEAR(gray_at(bgr, 10, 10), 127.5, 0.6);
    }
    cv::Mat hot(20, 20, CV_16UC1, cv::Scalar(7000));
    hot.at<std::uint16_t>(3, 3) = 65535;
    const cv::Mat bgr = vtt::normalise_thermal(hot);
    CHECK_NEAR(gray_at(bgr, 10, 10), 127.5, 0.6);
    CHECK(gray_at(bgr, 3, 3) == 255);

    // Two counts of difference stay two parts in min_span instead of filling 0..255.
    const cv::Mat faint(20, 20, CV_16UC1, cv::Scalar(7000));
    cv::Mat right_half = faint.colRange(10, 20);
    right_half.setTo(cv::Scalar(7002));
    const cv::Mat gentle = vtt::normalise_thermal(faint);
    CHECK_NEAR(gray_at(gentle, 5, 15) - gray_at(gentle, 5, 5), 2.0 * 255.0 / 32.0, 1.1);
    const cv::Mat harsh = vtt::normalise_thermal(faint, ThermalConfig{0.5, 99.9, 1});
    CHECK(gray_at(harsh, 5, 5) == 0 && gray_at(harsh, 5, 15) == 255);
}

VTT_TEST(normalise_handles_tiny_frames) {
    const cv::Mat one(1, 1, CV_16UC1, cv::Scalar(500));
    CHECK_NEAR(gray_at(vtt::normalise_thermal(one), 0, 0), 127.5, 0.6);
    cv::Mat two(1, 2, CV_16UC1, cv::Scalar(100));
    two.at<std::uint16_t>(0, 1) = 900;
    const ContrastRange range = vtt::contrast_range(two);
    CHECK_NEAR(range.low, 100.0, 1e-9);
    CHECK_NEAR(range.high, 900.0, 1e-9);
}

VTT_TEST(normalise_rejects_bad_arguments) {
    const cv::Mat good = ramp();
    CHECK(rejects(cv::Mat(), {}));
    CHECK(rejects(cv::Mat(4, 4, CV_8UC1, cv::Scalar(1)), {}));
    CHECK(rejects(cv::Mat(4, 4, CV_16UC3, cv::Scalar::all(1)), {}));
    CHECK(rejects(good, ThermalConfig{50.0, 50.0, 32}));
    CHECK(rejects(good, ThermalConfig{-1.0, 99.0, 32}));
    CHECK(rejects(good, ThermalConfig{1.0, 101.0, 32}));
    CHECK(rejects(good, ThermalConfig{std::numeric_limits<double>::quiet_NaN(), 99.0, 32}));
    CHECK(rejects(good, ThermalConfig{1.0, 99.0, 0}));
}

VTT_TEST(reader_yields_frames_and_reports_a_size_change) {
    const std::string path = "vtt_test_thermal.pgm";
    {
        std::ofstream out(path, std::ios::binary);
        vtt::write_pgm16(out, ramp());
        vtt::write_pgm16(out, ramp());
        vtt::write_pgm16(out, cv::Mat(50, 100, CV_16UC1, cv::Scalar(7000)));
    }
    vtt::ThermalReader reader(path);
    cv::Mat frame;
    CHECK(reader.read(frame));
    CHECK(reader.read(frame));
    CHECK(frame.type() == CV_8UC3 && frame.size() == cv::Size(100, 100));
    std::string message;
    try {
        static_cast<void>(reader.read(frame));
    } catch (const std::runtime_error& e) {
        message = e.what();
    }
    CHECK(message == path + ": frame 2: frame size changed");
    CHECK(std::remove(path.c_str()) == 0);

    bool missing = false;
    try {
        const vtt::ThermalReader absent("does_not_exist.pgm");
    } catch (const std::runtime_error&) {
        missing = true;
    }
    CHECK(missing);
}

VTT_TEST_MAIN()
