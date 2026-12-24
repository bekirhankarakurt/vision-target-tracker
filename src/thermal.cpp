#include "vtt/thermal.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace vtt {

namespace {

constexpr int kEof = std::istream::traits_type::eof();
constexpr int kMaxSide = 8192;
constexpr int kMaxSample = 65535;

bool is_space(int c) {
    return std::isspace(c) != 0;
}

bool is_digit(int c) {
    return std::isdigit(c) != 0;
}

/// Header integer in 1..limit, after optional whitespace and # comments.
/// Consumes the single whitespace byte that ends it.
int read_header_number(std::istream& in, int limit, const std::string& name) {
    int c = in.get();
    while (is_space(c) || c == '#') {
        if (c == '#') {
            while (c != '\n' && c != '\r' && c != kEof) {
                c = in.get();
            }
        } else {
            c = in.get();
        }
    }
    if (!is_digit(c)) {
        throw std::runtime_error("malformed PGM header: expected " + name);
    }
    int value = 0;
    while (is_digit(c)) {
        value = value * 10 + (c - '0');
        if (value > limit) {
            throw std::runtime_error("PGM " + name + " is above " + std::to_string(limit));
        }
        c = in.get();
    }
    if (!is_space(c)) {
        throw std::runtime_error("malformed PGM header: no whitespace after " + name);
    }
    if (value == 0) {
        throw std::runtime_error("PGM " + name + " is zero");
    }
    return value;
}

void require_thermal(const cv::Mat& image) {
    if (image.empty() || image.type() != CV_16UC1) {
        throw std::invalid_argument("thermal frame must be non-empty 16-bit single-channel");
    }
}

/// Value of the sample at zero-based @p rank in sorted order.
double value_at_rank(const std::vector<std::size_t>& histogram, std::size_t rank) {
    std::size_t seen = 0;
    std::size_t value = 0;
    while (value + 1 < histogram.size()) {
        seen += histogram[value];
        if (seen > rank) {
            break;
        }
        ++value;
    }
    return static_cast<double>(value);
}

}  // namespace

bool read_pgm16(std::istream& in, cv::Mat& image) {
    const int first = in.get();
    if (first == kEof) {
        return false;
    }
    if (first != 'P' || in.get() != '5' || !is_space(in.peek())) {
        throw std::runtime_error("not a binary PGM (P5) image");
    }
    const int width = read_header_number(in, kMaxSide, "width");
    const int height = read_header_number(in, kMaxSide, "height");
    const int max_sample = read_header_number(in, kMaxSample, "maxval");
    if (max_sample < 256) {
        throw std::runtime_error("PGM is 8-bit (maxval " + std::to_string(max_sample) +
                                 "), expected 16-bit samples");
    }

    cv::Mat pixels(height, width, CV_16UC1);
    std::vector<char> bytes(static_cast<std::size_t>(width) * 2U);
    for (int y = 0; y < height; ++y) {
        if (!in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) {
            throw std::runtime_error("truncated PGM pixel data");
        }
        auto* row = pixels.ptr<std::uint16_t>(y);
        for (int x = 0; x < width; ++x) {
            // PGM stores 16-bit samples most significant byte first.
            const std::size_t at = static_cast<std::size_t>(x) * 2U;
            const int sample = static_cast<unsigned char>(bytes[at]) * 256 +
                               static_cast<unsigned char>(bytes[at + 1U]);
            if (sample > max_sample) {
                throw std::runtime_error("PGM sample " + std::to_string(sample) + " is above maxval " +
                                         std::to_string(max_sample));
            }
            row[x] = static_cast<std::uint16_t>(sample);
        }
    }
    image = pixels;
    return true;
}

void write_pgm16(std::ostream& out, const cv::Mat& image) {
    require_thermal(image);
    out << "P5\n" << image.cols << ' ' << image.rows << '\n' << kMaxSample << '\n';
    std::vector<char> bytes(static_cast<std::size_t>(image.cols) * 2U);
    for (int y = 0; y < image.rows; ++y) {
        const auto* row = image.ptr<std::uint16_t>(y);
        for (int x = 0; x < image.cols; ++x) {
            const std::size_t at = static_cast<std::size_t>(x) * 2U;
            bytes[at] = static_cast<char>(row[x] / 256);
            bytes[at + 1U] = static_cast<char>(row[x] % 256);
        }
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
}

ContrastRange contrast_range(const cv::Mat& image, const ThermalConfig& config) {
    require_thermal(image);
    // Tested in the positive form so that NaN percentiles are rejected as well.
    const bool ordered = config.low_percentile >= 0.0 && config.low_percentile < config.high_percentile &&
                         config.high_percentile <= 100.0;
    if (!ordered || config.min_span < 1) {
        throw std::invalid_argument("thermal percentiles must satisfy 0 <= low < high <= 100, min span >= 1");
    }
    std::vector<std::size_t> histogram(static_cast<std::size_t>(kMaxSample) + 1U, 0U);
    for (int y = 0; y < image.rows; ++y) {
        const auto* row = image.ptr<std::uint16_t>(y);
        for (int x = 0; x < image.cols; ++x) {
            ++histogram[row[x]];
        }
    }
    const double last = static_cast<double>(image.total()) - 1.0;
    const double low_rank = std::ceil(last * config.low_percentile / 100.0);
    const double high_rank = std::floor(last * config.high_percentile / 100.0);
    // Inward rounding can cross the ranks in a frame of very few pixels.
    ContrastRange range;
    range.low = value_at_rank(histogram, static_cast<std::size_t>(std::min(low_rank, high_rank)));
    range.high = value_at_rank(histogram, static_cast<std::size_t>(std::max(low_rank, high_rank)));
    const auto min_span = static_cast<double>(config.min_span);
    if (range.high - range.low < min_span) {
        const double middle = 0.5 * (range.low + range.high);
        range.low = middle - 0.5 * min_span;
        range.high = middle + 0.5 * min_span;
    }
    return range;
}

cv::Mat normalise_thermal(const cv::Mat& image, const ThermalConfig& config) {
    const ContrastRange range = contrast_range(image, config);
    const double gain = 255.0 / (range.high - range.low);
    cv::Mat gray;
    image.convertTo(gray, CV_8U, gain, -range.low * gain);  // saturates outside the range
    cv::Mat bgr;
    cv::cvtColor(gray, bgr, cv::COLOR_GRAY2BGR);
    return bgr;
}

ThermalReader::ThermalReader(const std::string& path, const ThermalConfig& config)
    : in_(path, std::ios::binary), path_(path), config_(config) {
    if (!in_) {
        throw std::runtime_error("cannot open " + path);
    }
}

bool ThermalReader::read(cv::Mat& bgr) {
    cv::Mat raw;
    try {
        if (!read_pgm16(in_, raw)) {
            return false;
        }
        if (frame_ > 0 && raw.size() != size_) {
            throw std::runtime_error("frame size changed");
        }
    } catch (const std::runtime_error& e) {
        throw std::runtime_error(path_ + ": frame " + std::to_string(frame_) + ": " + e.what());
    }
    size_ = raw.size();
    ++frame_;
    bgr = normalise_thermal(raw, config_);
    return true;
}

}  // namespace vtt
