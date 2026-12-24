/// @file thermal.hpp
/// @brief 16-bit single-channel (thermal / IR) input: binary PGM frames and
///        percentile contrast normalisation to the 8-bit BGR working format.
#pragma once

#include <opencv2/core.hpp>

#include <fstream>
#include <iosfwd>
#include <string>

namespace vtt {

struct ThermalConfig {
    double low_percentile = 0.5;    ///< Counts at or below this percentile map to 0.
    double high_percentile = 99.9;  ///< Counts at or above this percentile map to 255.
    int min_span = 32;              ///< Smallest count range stretched to 0..255; limits noise gain.
};

/// Sensor counts mapped to black and white. high - low is at least ThermalConfig::min_span.
struct ContrastRange {
    double low = 0.0;
    double high = 0.0;
};

/// Read the next binary PGM (P5) image with maxval 256..65535 as CV_16UC1.
/// @return false at a clean end of stream.
/// @throws std::runtime_error on a malformed header, truncated pixels or a sample above maxval.
[[nodiscard]] bool read_pgm16(std::istream& in, cv::Mat& image);

/// Append @p image (CV_16UC1) to @p out as a binary PGM with maxval 65535.
void write_pgm16(std::ostream& out, const cv::Mat& image);

/// Percentile range of a CV_16UC1 frame. Ranks round inwards, so with percentiles inside
/// (0, 100) a single hot or dead pixel is excluded even in a small frame.
[[nodiscard]] ContrastRange contrast_range(const cv::Mat& image, const ThermalConfig& config = {});

/// Stretch a CV_16UC1 frame to 8-bit gray, stored as BGR. A flat frame becomes mid-gray.
[[nodiscard]] cv::Mat normalise_thermal(const cv::Mat& image, const ThermalConfig& config = {});

/// Sequence of concatenated 16-bit PGM images, all of the same size.
class ThermalReader {
public:
    /// @throws std::runtime_error if @p path cannot be opened.
    explicit ThermalReader(const std::string& path, const ThermalConfig& config = {});

    /// Read and normalise the next frame; false at the end of the file.
    /// @throws std::runtime_error naming the file and frame if the data is malformed.
    [[nodiscard]] bool read(cv::Mat& bgr);

private:
    std::ifstream in_;
    std::string path_;
    ThermalConfig config_;
    cv::Size size_;
    long frame_ = 0;
};

}  // namespace vtt
