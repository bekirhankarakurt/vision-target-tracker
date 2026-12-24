#include "vtt/cli.hpp"

#include "vtt/udp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <utility>

namespace vtt {

namespace {

std::optional<double> to_double(const std::string& text) {
    if (text.empty()) {
        return std::nullopt;
    }
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (end == nullptr || *end != '\0') {
        return std::nullopt;
    }
    return value;
}

std::optional<long> to_long(const std::string& text) {
    if (text.empty()) {
        return std::nullopt;
    }
    char* end = nullptr;
    const long value = std::strtol(text.c_str(), &end, 10);
    if (end == nullptr || *end != '\0') {
        return std::nullopt;
    }
    return value;
}

bool takes_value(const std::string& flag) {
    static const std::array<const char*, 30> flags{
        "--input", "-i", "--camera", "--algo", "--roi", "--gt", "--csv", "--output",
        "--max-frames", "--psr-threshold", "--hfov", "--pid-kp", "--pid-ki", "--pid-kd",
        "--max-rate", "--max-accel", "--min-iou", "--max-center-error", "--click-box",
        "--detector", "--detector-listen", "--detect-every", "--det-conf",
        "--cam-width", "--cam-height", "--cam-fps", "--smooth-min-cutoff", "--smooth-beta",
        "--thermal-percentiles", "--thermal-min-span"};
    return std::any_of(flags.begin(), flags.end(), [&flag](const char* f) { return flag == f; });
}

/// Parse "LO,HI" with 0 <= LO < HI <= 100.
std::optional<std::pair<double, double>> parse_percentiles(const std::string& text) {
    const std::size_t comma = text.find(',');
    if (comma == std::string::npos) {
        return std::nullopt;
    }
    const std::optional<double> low = to_double(text.substr(0, comma));
    const std::optional<double> high = to_double(text.substr(comma + 1));
    if (!low || !high) {
        return std::nullopt;
    }
    const bool ordered = *low >= 0.0 && *low < *high && *high <= 100.0;  // false for NaN
    if (!ordered) {
        return std::nullopt;
    }
    return std::make_pair(*low, *high);
}

}  // namespace

std::optional<cv::Rect2d> parse_rect(const std::string& text) {
    std::array<double, 4> v{};
    std::istringstream in(text);
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (!(in >> v[i])) {
            return std::nullopt;
        }
        if (i + 1 < v.size()) {
            char comma = 0;
            if (!(in >> comma) || comma != ',') {
                return std::nullopt;
            }
        }
    }
    std::string rest;
    if (in >> rest || v[2] <= 0.0 || v[3] <= 0.0) {
        return std::nullopt;
    }
    return cv::Rect2d(v[0], v[1], v[2], v[3]);
}

ParseResult parse_arguments(const std::vector<std::string>& args) {
    ParseResult result;
    AppOptions& o = result.options;
    bool thermal_tuning = false;
    auto fail = [&result](const std::string& message) {
        result.error = message;
        return result;
    };
    for (std::size_t i = 0; i < args.size(); ++i) {
        std::string flag = args[i];
        std::string value;
        const std::size_t eq = flag.find('=');
        const bool inline_value = flag.rfind("--", 0) == 0 && eq != std::string::npos;
        if (inline_value) {
            value = flag.substr(eq + 1);
            flag.resize(eq);
        }
        if (takes_value(flag) && !inline_value) {
            if (i + 1 >= args.size()) {
                return fail("missing value for " + flag);
            }
            value = args[++i];
        } else if (!takes_value(flag) && inline_value) {
            return fail("option " + flag + " does not take a value");
        }

        const auto number = [&]() { return to_double(value); };
        if (flag == "--help" || flag == "-h") {
            o.show_help = true;
        } else if (flag == "--version") {
            o.show_version = true;
        } else if (flag == "--headless") {
            o.headless = true;
        } else if (flag == "--auto-lock") {
            o.auto_lock = true;
        } else if (flag == "--no-scale") {
            o.disable_scale = true;
        } else if (flag == "--input" || flag == "-i") {
            o.input = value;
        } else if (flag == "--thermal") {
            o.thermal = true;
        } else if (flag == "--thermal-percentiles") {
            const auto percentiles = parse_percentiles(value);
            if (!percentiles) {
                return fail("invalid thermal percentiles: " + value + " (expected LO,HI with 0 <= LO < HI <= 100)");
            }
            o.thermal_config.low_percentile = percentiles->first;
            o.thermal_config.high_percentile = percentiles->second;
            thermal_tuning = true;
        } else if (flag == "--thermal-min-span") {
            const auto span = to_long(value);
            if (!span || *span < 1 || *span > 65535) {
                return fail("invalid thermal min span: " + value + " (expected 1..65535)");
            }
            o.thermal_config.min_span = static_cast<int>(*span);
            thermal_tuning = true;
        } else if (flag == "--camera") {
            const auto index = to_long(value);
            if (!index || *index < 0) {
                return fail("invalid camera index: " + value);
            }
            o.camera_index = static_cast<int>(*index);
        } else if (flag == "--cam-width" || flag == "--cam-height") {
            const auto size = to_long(value);
            if (!size || *size < 0 || *size > 8192) {
                std::string message = "invalid ";
                message += flag;
                message += ": ";
                message += value;
                message += " (expected 0..8192, 0 = driver default)";
                return fail(message);
            }
            int AppOptions::*field = &AppOptions::cam_height;
            if (flag == "--cam-width") {
                field = &AppOptions::cam_width;
            }
            o.*field = static_cast<int>(*size);
        } else if (flag == "--cam-fps") {
            if (!number() || !std::isfinite(*number()) || *number() <= 0.0 || *number() > 1000.0) {
                return fail("invalid camera fps: " + value + " (expected 0 < fps <= 1000)");
            }
            o.cam_fps = *number();
        } else if (flag == "--algo") {
            const auto algorithm = parse_algorithm(value);
            if (!algorithm) {
                return fail("unknown algorithm: " + value + " (expected mosse or kcf)");
            }
            o.algorithm = *algorithm;
        } else if (flag == "--roi") {
            o.roi = parse_rect(value);
            if (!o.roi) {
                return fail("invalid ROI '" + value + "' (expected x,y,w,h)");
            }
        } else if (flag == "--gt") {
            o.ground_truth = value;
        } else if (flag == "--csv") {
            o.csv_path = value;
        } else if (flag == "--output") {
            o.output_video = value;
        } else if (flag == "--max-frames") {
            const auto frames = to_long(value);
            if (!frames || *frames < 0) {
                return fail("invalid frame count: " + value);
            }
            o.max_frames = *frames;
        } else if (flag == "--psr-threshold") {
            if (!number() || *number() <= 0.0) {
                return fail("invalid PSR threshold: " + value);
            }
            o.psr_threshold = number();
        } else if (flag == "--hfov") {
            if (!number() || *number() <= 0.0 || *number() >= 180.0) {
                return fail("invalid horizontal FOV: " + value);
            }
            o.gimbal.horizontal_fov_deg = *number();
        } else if (flag == "--pid-kp" || flag == "--pid-ki" || flag == "--pid-kd") {
            if (!number() || *number() < 0.0) {
                return fail("invalid gain: " + value);
            }
            double PidConfig::*gain = &PidConfig::kd;
            if (flag == "--pid-kp") {
                gain = &PidConfig::kp;
            } else if (flag == "--pid-ki") {
                gain = &PidConfig::ki;
            }
            o.gimbal.pan_pid.*gain = *number();
            o.gimbal.tilt_pid.*gain = *number();
        } else if (flag == "--max-rate") {
            if (!number() || *number() <= 0.0) {
                return fail("invalid rate limit: " + value);
            }
            o.gimbal.pan_limits.max_rate_dps = *number();
            o.gimbal.tilt_limits.max_rate_dps = *number();
            o.gimbal.pan_pid.output_limit = *number();
            o.gimbal.tilt_pid.output_limit = *number();
        } else if (flag == "--max-accel") {
            if (!number() || *number() <= 0.0) {
                return fail("invalid acceleration limit: " + value);
            }
            o.gimbal.pan_limits.max_accel_dps2 = *number();
            o.gimbal.tilt_limits.max_accel_dps2 = *number();
        } else if (flag == "--min-iou") {
            if (!number() || *number() < 0.0 || *number() > 1.0) {
                return fail("invalid IoU threshold: " + value);
            }
            o.min_iou = number();
        } else if (flag == "--max-center-error") {
            if (!number() || *number() <= 0.0) {
                return fail("invalid centre error threshold: " + value);
            }
            o.max_center_error = number();
        } else if (flag == "--click-box") {
            const auto size = to_long(value);
            if (!size || *size < 16 || *size > 400) {
                return fail("invalid click box: " + value + " (expected 16..400)");
            }
            o.click_box = static_cast<int>(*size);
        } else if (flag == "--detector") {
            if (!parse_endpoint(value)) {
                return fail("invalid detector address: " + value + " (expected HOST:PORT)");
            }
            o.detector = value;
        } else if (flag == "--detector-listen") {
            const auto port = to_long(value);
            if (!port || *port < 1 || *port > 65535) {
                return fail("invalid detector listen port: " + value);
            }
            o.detector_listen = static_cast<int>(*port);
        } else if (flag == "--detect-every") {
            const auto every = to_long(value);
            if (!every || *every < 1 || *every > 30) {
                return fail("invalid --detect-every: " + value + " (expected 1..30)");
            }
            o.detect_every = static_cast<int>(*every);
        } else if (flag == "--det-conf") {
            if (!number() || *number() < 0.0 || *number() > 1.0) {
                return fail("invalid detector confidence: " + value);
            }
            o.detector_confidence = *number();
        } else if (flag == "--no-smooth") {
            o.smooth = false;
        } else if (flag == "--smooth-min-cutoff") {
            if (!number() || !std::isfinite(*number()) || *number() <= 0.0 || *number() > 1000.0) {
                return fail("invalid smooth min cutoff: " + value + " (expected 0 < Hz <= 1000)");
            }
            o.smooth_min_cutoff = *number();
        } else if (flag == "--smooth-beta") {
            if (!number() || !std::isfinite(*number()) || *number() < 0.0 || *number() > 100.0) {
                return fail("invalid smooth beta: " + value + " (expected 0 <= beta <= 100)");
            }
            o.smooth_beta = *number();
        } else {
            return fail("unknown option: " + flag);
        }
    }
    if (o.thermal && !o.input) {
        return fail("--thermal requires --input with a 16-bit PGM file");
    }
    if (thermal_tuning && !o.thermal) {
        return fail("--thermal-percentiles and --thermal-min-span require --thermal");
    }
    if (o.headless && !o.roi && !o.ground_truth) {
        return fail("--headless requires --roi or --gt to initialise the target");
    }
    return result;
}

std::string usage() {
    return R"(Usage: vtt [options]

Input
  -i, --input PATH          Video file (default: webcam)
      --camera N            Webcam index (default: 0)
      --cam-width N         Requested capture width (0 = driver default, max 8192)
      --cam-height N        Requested capture height (0 = driver default, max 8192)
      --cam-fps X           Requested capture frame rate (max 1000)
      --max-frames N        Stop after N frames (0 = all)
      --thermal             --input is a file of concatenated 16-bit binary PGM frames
      --thermal-percentiles LO,HI  Percentiles mapped to black and white (default: 0.5,99.9)
      --thermal-min-span N  Smallest count range stretched to 0..255 (default: 32)

Tracker
      --algo mosse|kcf      Correlation filter (default: kcf)
      --roi x,y,w,h         Initial target box (GUI default: drag or click the live view)
      --click-box N         Square locked by a click, in pixels (default: 80, range 16..400)
      --no-scale            Disable the scale pyramid
      --psr-threshold X     Override the PSR tracking threshold

Detect + track (python/vtt_detector_server.py runs YOLO)
      --detector HOST:PORT  Send frames to a detector, e.g. 127.0.0.1:5601
      --detector-listen N   UDP port for detector replies (default: 5602)
      --detect-every N      Send every Nth frame (default: 1, range 1..30)
      --det-conf X          Minimum detection confidence (default: 0.5)
      --auto-lock           Lock onto the detected object when nothing is locked
      --smooth-min-cutoff HZ  One Euro minimum cutoff for the drawn box (default: 1.5)
      --smooth-beta V       One Euro speed coefficient, 1/px (default: 0.02)
      --no-smooth           Draw and aim with the raw tracker box

Gimbal simulation
      --hfov DEG            Scene camera horizontal FOV (default: 60)
      --pid-kp/--pid-ki/--pid-kd X   PID gains for both axes (default: 10 / 20 / 0.1)
      --max-rate DPS        Axis rate limit (default: 120)
      --max-accel DPS2      Axis acceleration limit (default: 600)

Output
      --headless            No window; requires --roi or --gt
      --csv PATH            Per-frame telemetry CSV
      --output PATH         Write the overlay video (MJPG .avi)

Evaluation
      --gt PATH             Ground-truth CSV (frame,x,y,w,h); also initialises the ROI
      --min-iou X           Exit with code 2 if mean IoU < X
      --max-center-error PX Exit with code 2 if mean centre error > PX

  -h, --help                Show this help
      --version             Show the version
)";
}

}  // namespace vtt
