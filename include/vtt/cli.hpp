/// @file cli.hpp
/// @brief Command-line parsing for the vtt application.
#pragma once

#include "vtt/gimbal.hpp"
#include "vtt/thermal.hpp"
#include "vtt/types.hpp"

#include <opencv2/core.hpp>

#include <optional>
#include <string>
#include <vector>

namespace vtt {

struct AppOptions {
    double cam_fps = 0.0;               ///< Requested capture FPS; 0 keeps the driver default.
    long max_frames = 0;                ///< 0 = unlimited.
    double detector_confidence = 0.5;   ///< Minimum detection confidence (0..1).
    double smooth_min_cutoff = 1.5;     ///< One Euro minimum cutoff (Hz) for the drawn box.
    double smooth_beta = 0.02;          ///< One Euro speed coefficient (1/px).
    std::optional<double> psr_threshold;
    std::optional<double> min_iou;      ///< Exit non-zero if mean IoU is lower.
    std::optional<double> max_center_error;
    std::optional<std::string> input;   ///< Video file; camera when empty.
    std::optional<cv::Rect2d> roi;
    std::optional<std::string> ground_truth;
    std::optional<std::string> csv_path;
    std::optional<std::string> output_video;
    std::optional<std::string> detector;  ///< "HOST:PORT" of the detector; enables detect + track.
    GimbalConfig gimbal{};
    ThermalConfig thermal_config{};     ///< Contrast stretch used with --thermal.
    int camera_index = 0;
    int cam_width = 0;                  ///< Requested capture width; 0 keeps the driver default.
    int cam_height = 0;                 ///< Requested capture height; 0 keeps the driver default.
    int click_box = 80;                 ///< Square side, in px, locked by a click (16..400).
    int detector_listen = 5602;         ///< Local UDP port for detector replies.
    int detect_every = 1;               ///< Send every Nth frame to the detector (1..30).
    Algorithm algorithm = Algorithm::Kcf;
    bool thermal = false;               ///< Input is a 16-bit PGM sequence, not a video.
    bool headless = false;
    bool disable_scale = false;
    bool auto_lock = false;             ///< Lock onto detections when nothing is locked.
    bool smooth = true;                 ///< Smooth the drawn box and the gimbal aim point.
    bool show_help = false;
    bool show_version = false;
};

struct ParseResult {
    AppOptions options;
    std::string error;  ///< Non-empty on failure.
    [[nodiscard]] bool ok() const noexcept { return error.empty(); }
};

[[nodiscard]] ParseResult parse_arguments(const std::vector<std::string>& args);
[[nodiscard]] std::string usage();

/// Parse "x,y,w,h" into a rectangle (w, h > 0).
[[nodiscard]] std::optional<cv::Rect2d> parse_rect(const std::string& text);

}  // namespace vtt
