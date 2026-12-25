// vtt_synth: render the deterministic synthetic test sequence and its ground truth.

#include "vtt/synthetic.hpp"
#include "vtt/thermal.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr const char* kUsage = R"(Usage: vtt_synth --out VIDEO.avi [--gt GT.csv] [options]
       vtt_synth --frames-dir DIR [--gt GT.csv] [options]

  --out PATH              Output video (MJPG .avi)
  --frames-dir DIR        Write an OTB-layout sequence (DIR/img/0001.png ... and
                          DIR/groundtruth_rect.txt, 1-based) instead of a video
  --gt PATH               Ground-truth CSV (frame,x,y,w,h,visibility)
  --frames N              Number of frames (default 300)
  --size WxH              Frame size (default 640x480)
  --fps X                 Frame rate (default 30)
  --seed N                Texture/noise seed (default 7)
  --occlusion-start N     First occluded frame (default 120)
  --occlusion-hold N      Frames of full occlusion (default 10)
  --noise X               Sensor noise std-dev in gray levels (default 4)
  --thermal               Write --out as 16-bit binary PGM frames with simulated hot
                          and dead pixels instead of a video (--fps is not stored)
)";

std::optional<long> to_long(const std::string& s) {
    char* end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    return (!s.empty() && end != nullptr && *end == '\0') ? std::optional<long>(v) : std::nullopt;
}

std::optional<double> to_double(const std::string& s) {
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    return (!s.empty() && end != nullptr && *end == '\0') ? std::optional<double>(v) : std::nullopt;
}

/// Gray scene as raw counts in a narrow band, with stuck pixels. Not a radiometric model.
cv::Mat to_thermal(const cv::Mat& bgr) {
    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    cv::Mat counts;
    gray.convertTo(counts, CV_16U, 4.0, 7000.0);
    for (int i = 1; i <= 4; ++i) {
        counts.at<std::uint16_t>(counts.rows * i / 5, counts.cols * i / 5) = 65535;
        counts.at<std::uint16_t>(counts.rows * i / 5, counts.cols * (5 - i) / 5) = 0;
    }
    return counts;
}

int fail(const std::string& message) {
    std::cerr << "error: " << message << "\n\n" << kUsage;
    return 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::vector<std::string> args(argv + 1, argv + argc);
        vtt::SyntheticConfig config;
        std::string video_path;
        std::string frames_dir;
        std::string gt_path;
        bool thermal = false;
        for (std::size_t i = 0; i < args.size(); ++i) {
            const std::string& flag = args[i];
            if (flag == "-h" || flag == "--help") {
                std::cout << kUsage;
                return 0;
            }
            if (flag == "--thermal") {
                thermal = true;
                continue;
            }
            if (i + 1 >= args.size()) {
                return fail("missing value for " + flag);
            }
            const std::string& value = args[++i];
            const auto integer = to_long(value);
            const auto real = to_double(value);
            if (flag == "--out") {
                video_path = value;
            } else if (flag == "--frames-dir") {
                frames_dir = value;
            } else if (flag == "--gt") {
                gt_path = value;
            } else if (flag == "--frames" && integer && *integer > 0) {
                config.num_frames = static_cast<int>(*integer);
            } else if (flag == "--fps" && real && *real > 0.0) {
                config.fps = *real;
            } else if (flag == "--seed" && integer && *integer >= 0) {
                config.seed = static_cast<std::uint64_t>(*integer);
            } else if (flag == "--occlusion-start" && integer) {
                config.occlusion_start = static_cast<int>(*integer);
            } else if (flag == "--occlusion-hold" && integer && *integer >= 0) {
                config.occlusion_hold = static_cast<int>(*integer);
            } else if (flag == "--noise" && real && *real >= 0.0) {
                config.noise_std = *real;
            } else if (flag == "--size") {
                const std::size_t x = value.find('x');
                const auto w = x == std::string::npos ? std::nullopt : to_long(value.substr(0, x));
                const auto h = x == std::string::npos ? std::nullopt : to_long(value.substr(x + 1));
                if (!w || !h || *w < 64 || *h < 64) {
                    return fail("invalid size: " + value);
                }
                config.frame_size = cv::Size(static_cast<int>(*w), static_cast<int>(*h));
            } else {
                return fail("invalid option or value: " + flag);
            }
        }
        if (video_path.empty() && frames_dir.empty()) {
            return fail("--out or --frames-dir is required");
        }
        if (thermal && !frames_dir.empty()) {
            return fail("--thermal cannot be combined with --frames-dir");
        }
        if (thermal && video_path.empty()) {
            return fail("--thermal requires --out");
        }

        const vtt::SyntheticScene scene(config);
        cv::VideoWriter writer;
        std::ofstream thermal_out;
        std::ofstream otb_gt;
        std::filesystem::path image_dir;
        if (!frames_dir.empty()) {
            image_dir = std::filesystem::path(frames_dir) / "img";
            std::error_code ec;
            std::filesystem::create_directories(image_dir, ec);
            if (ec) {
                return fail("cannot create " + image_dir.string());
            }
            const std::filesystem::path gt_rect = std::filesystem::path(frames_dir) / "groundtruth_rect.txt";
            otb_gt.open(gt_rect);
            if (!otb_gt) {
                return fail("cannot open " + gt_rect.string());
            }
            otb_gt.setf(std::ios::fixed);
            otb_gt.precision(3);
        }
        if (!video_path.empty()) {
            if (thermal) {
                thermal_out.open(video_path, std::ios::binary);
                if (!thermal_out) {
                    return fail("cannot open " + video_path);
                }
            } else {
                writer.open(video_path, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'), config.fps,
                            config.frame_size);
                if (!writer.isOpened()) {
                    return fail("cannot open video writer for " + video_path);
                }
                writer.set(cv::VIDEOWRITER_PROP_QUALITY, 95.0);
            }
        }
        std::ofstream gt;
        if (!gt_path.empty()) {
            gt.open(gt_path);
            if (!gt) {
                return fail("cannot open " + gt_path);
            }
            gt.setf(std::ios::fixed);
            gt.precision(3);
            gt << "frame,x,y,w,h,visibility\n";
        }
        for (int f = 0; f < config.num_frames; ++f) {
            const cv::Mat image = scene.render(f);
            if (!frames_dir.empty()) {
                std::ostringstream name;
                name << std::setw(4) << std::setfill('0') << (f + 1) << ".png";
                const std::filesystem::path png = image_dir / name.str();
                if (!cv::imwrite(png.string(), image)) {
                    return fail("cannot write " + png.string());
                }
                const vtt::GroundTruth truth = scene.ground_truth(f);
                otb_gt << (truth.box.x + 1.0) << ',' << (truth.box.y + 1.0) << ',' << truth.box.width
                       << ',' << truth.box.height << '\n';
            }
            if (!video_path.empty()) {
                if (thermal) {
                    vtt::write_pgm16(thermal_out, to_thermal(image));
                } else {
                    writer.write(image);
                }
            }
            if (gt.is_open()) {
                const vtt::GroundTruth truth = scene.ground_truth(f);
                gt << f << ',' << truth.box.x << ',' << truth.box.y << ',' << truth.box.width << ','
                   << truth.box.height << ',' << truth.visibility << '\n';
            }
        }
        if (thermal && !thermal_out.flush()) {
            std::cerr << "error: cannot write " << video_path << '\n';
            return 1;
        }
        if (otb_gt.is_open() && !otb_gt.flush()) {
            std::cerr << "error: cannot write " << frames_dir << "/groundtruth_rect.txt\n";
            return 1;
        }
        const cv::Rect2d first = scene.ground_truth(0).box;
        const std::string written_to = !frames_dir.empty() ? frames_dir : video_path;
        std::cout << "wrote " << config.num_frames << " frames to " << written_to
                  << "\ninitial ROI: " << cvRound(first.x) << ',' << cvRound(first.y) << ','
                  << cvRound(first.width) << ',' << cvRound(first.height) << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
