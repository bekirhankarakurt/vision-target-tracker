#include "test_harness.hpp"

#include "vtt/cli.hpp"
#include "vtt/csv.hpp"
#include "vtt/metrics.hpp"
#include "vtt/overlay.hpp"
#include "vtt/types.hpp"

#include <filesystem>
#include <fstream>
#include <string>

using namespace vtt;

VTT_TEST(iou_and_center_error) {
    const cv::Rect2d a(0, 0, 10, 10);
    CHECK_NEAR(iou(a, a), 1.0, 1e-12);
    CHECK_NEAR(iou(a, cv::Rect2d(5, 0, 10, 10)), 50.0 / 150.0, 1e-12);
    CHECK_NEAR(iou(a, cv::Rect2d(20, 20, 5, 5)), 0.0, 1e-12);
    CHECK_NEAR(iou(cv::Rect2d(), cv::Rect2d()), 0.0, 1e-12);
    CHECK_NEAR(center_error(a, cv::Rect2d(3, 4, 10, 10)), 5.0, 1e-12);
}

VTT_TEST(accuracy_stats_aggregate) {
    AccuracyStats stats;
    CHECK_NEAR(stats.mean_iou(), 0.0, 1e-12);
    stats.add(cv::Rect2d(0, 0, 10, 10), cv::Rect2d(0, 0, 10, 10));
    stats.add(cv::Rect2d(0, 0, 10, 10), cv::Rect2d(100, 0, 10, 10));
    CHECK(stats.count() == 2U);
    CHECK_NEAR(stats.mean_iou(), 0.5, 1e-12);
    CHECK_NEAR(stats.mean_center_error(), 50.0, 1e-12);
    CHECK_NEAR(stats.success_rate(), 0.5, 1e-12);
    CHECK_NEAR(stats.precision_20px(), 0.5, 1e-12);
}

VTT_TEST(latency_percentiles) {
    LatencyStats stats;
    CHECK_NEAR(stats.percentile(50.0), 0.0, 1e-12);
    for (int i = 1; i <= 100; ++i) {
        stats.add(static_cast<double>(i));
    }
    CHECK_NEAR(stats.mean(), 50.5, 1e-12);
    CHECK_NEAR(stats.percentile(50.0), 50.0, 1e-12);
    CHECK_NEAR(stats.percentile(95.0), 95.0, 1e-12);
    CHECK_NEAR(stats.percentile(0.0), 1.0, 1e-12);
    CHECK_NEAR(stats.max(), 100.0, 1e-12);
}

VTT_TEST(rate_meter_smooths) {
    RateMeter meter(0.5);
    meter.tick(0.0);
    CHECK_NEAR(meter.rate(), 0.0, 1e-12);
    meter.tick(0.1);
    CHECK_NEAR(meter.rate(), 10.0, 1e-9);
    meter.tick(0.05);
    CHECK_NEAR(meter.rate(), 15.0, 1e-9);
}

VTT_TEST(enum_strings_roundtrip) {
    CHECK(to_string(Algorithm::Mosse) == "MOSSE");
    CHECK(to_string(TrackState::Lost) == "LOST");
    CHECK(to_string(TrackState::Idle) == "IDLE");
    CHECK(parse_algorithm("KcF") == Algorithm::Kcf);
    CHECK(parse_algorithm("mosse") == Algorithm::Mosse);
    CHECK(!parse_algorithm("csrt"));
}

VTT_TEST(cli_parses_full_command_line) {
    const ParseResult r = parse_arguments({"-i", "video.avi", "--algo=mosse", "--roi", "10,20,30,40",
                                           "--headless", "--csv", "out.csv", "--max-frames", "50",
                                           "--pid-kp", "3.5", "--max-rate", "90", "--hfov", "45",
                                           "--min-iou", "0.6", "--no-scale", "--click-box", "96"});
    CHECK(r.ok());
    const AppOptions& o = r.options;
    CHECK(o.input && *o.input == "video.avi");
    CHECK(o.algorithm == Algorithm::Mosse);
    CHECK(o.roi && o.roi->x == 10.0 && o.roi->height == 40.0);
    CHECK(o.headless && o.disable_scale);
    CHECK(o.click_box == 96);
    CHECK(o.max_frames == 50);
    CHECK_NEAR(o.gimbal.pan_pid.kp, 3.5, 1e-12);
    CHECK_NEAR(o.gimbal.tilt_pid.kp, 3.5, 1e-12);
    CHECK_NEAR(o.gimbal.tilt_limits.max_rate_dps, 90.0, 1e-12);
    CHECK_NEAR(o.gimbal.horizontal_fov_deg, 45.0, 1e-12);
    CHECK(o.min_iou && *o.min_iou == 0.6);
}

VTT_TEST(cli_thermal_options) {
    const AppOptions defaults = parse_arguments({"--input", "video.avi"}).options;
    CHECK(!defaults.thermal);
    CHECK(defaults.thermal_config.min_span == 32);
    const ParseResult r = parse_arguments({"--thermal", "--input", "ir.pgm", "--thermal-percentiles", "1,99.5",
                                           "--thermal-min-span=64"});
    CHECK(r.ok());
    CHECK(r.options.thermal);
    CHECK_NEAR(r.options.thermal_config.low_percentile, 1.0, 1e-12);
    CHECK_NEAR(r.options.thermal_config.high_percentile, 99.5, 1e-12);
    CHECK(r.options.thermal_config.min_span == 64);
    CHECK(!parse_arguments({"--thermal"}).ok());
    CHECK(!parse_arguments({"--thermal=1", "--input", "ir.pgm"}).ok());
    CHECK(!parse_arguments({"--input", "ir.pgm", "--thermal-min-span", "64"}).ok());
    for (const char* bad : {"", "1", "1,", ",99", "99,1", "5,5", "-1,99", "1,101", "nan,99", "1,nan", "1,99,2"}) {
        CHECK(!parse_arguments({"--thermal", "--input", "ir.pgm", "--thermal-percentiles", bad}).ok());
    }
    for (const char* bad : {"0", "-5", "65536", "x", ""}) {
        CHECK(!parse_arguments({"--thermal", "--input", "ir.pgm", "--thermal-min-span", bad}).ok());
    }
}

VTT_TEST(cli_rejects_invalid_input) {
    CHECK(!parse_arguments({"--algo", "csrt"}).ok());
    CHECK(!parse_arguments({"--roi", "1,2,3"}).ok());
    CHECK(!parse_arguments({"--roi", "1,2,0,4"}).ok());
    CHECK(!parse_arguments({"--camera"}).ok());
    CHECK(!parse_arguments({"--bogus"}).ok());
    CHECK(!parse_arguments({"--headless"}).ok());
    CHECK(!parse_arguments({"--headless=1"}).ok());
    CHECK(!parse_arguments({"--hfov", "200"}).ok());
    CHECK(!parse_arguments({"--min-iou", "x"}).ok());
    CHECK(!parse_arguments({"--click-box", "15"}).ok());
    CHECK(!parse_arguments({"--click-box", "401"}).ok());
    CHECK(!parse_arguments({"--click-box", "abc"}).ok());
    CHECK(!parse_arguments({"--click-box"}).ok());
    const ParseResult click = parse_arguments({"--click-box", "400"});
    CHECK(click.ok());
    CHECK(click.options.click_box == 400);
    CHECK(parse_arguments({"--click-box=16"}).options.click_box == 16);
    CHECK(parse_arguments({}).options.click_box == 80);
    const ParseResult det = parse_arguments({"--detector", "127.0.0.1:5601", "--detector-listen", "6000",
                                             "--detect-every", "5", "--det-conf", "0.4", "--auto-lock"});
    CHECK(det.ok());
    CHECK(det.options.detector && *det.options.detector == "127.0.0.1:5601");
    CHECK(det.options.detector_listen == 6000 && det.options.detect_every == 5);
    CHECK(det.options.detector_confidence > 0.39 && det.options.detector_confidence < 0.41);
    CHECK(det.options.auto_lock);
    CHECK(!parse_arguments({}).options.detector && parse_arguments({}).options.detect_every == 1);
    CHECK(!parse_arguments({"--detector", "localhost"}).ok());
    CHECK(!parse_arguments({"--detect-every", "0"}).ok());
    CHECK(!parse_arguments({"--detect-every", "31"}).ok());
    CHECK(!parse_arguments({"--det-conf", "1.5"}).ok());
    CHECK(parse_arguments({"--smooth-min-cutoff", "2.5"}).options.smooth_min_cutoff == 2.5);
    CHECK(parse_arguments({"--smooth-beta=0"}).options.smooth_beta == 0.0);
    CHECK(parse_arguments({"--no-smooth"}).options.smooth == false);
    CHECK(!parse_arguments({"--smooth-min-cutoff", "0"}).ok());
    CHECK(!parse_arguments({"--smooth-min-cutoff", "nan"}).ok());
    CHECK(!parse_arguments({"--smooth-beta", "-0.1"}).ok());
    CHECK(!parse_arguments({"--no-smooth=1"}).ok());
    CHECK(!parse_arguments({"--detector-listen", "0"}).ok());
    CHECK(!parse_arguments({"--auto-lock=1"}).ok());
    const ParseResult cam = parse_arguments(
        {"--cam-width", "1280", "--cam-height", "720", "--cam-fps", "30"});
    CHECK(cam.ok());
    CHECK(cam.options.cam_width == 1280 && cam.options.cam_height == 720);
    CHECK_NEAR(cam.options.cam_fps, 30.0, 1e-12);
    CHECK(parse_arguments({}).options.cam_width == 0);
    CHECK(parse_arguments({}).options.cam_height == 0);
    CHECK(parse_arguments({}).options.cam_fps == 0.0);
    CHECK(parse_arguments({"--cam-width", "0"}).options.cam_width == 0);
    CHECK(parse_arguments({"--cam-height=0"}).ok());
    CHECK(parse_arguments({"--cam-height=0"}).options.cam_height == 0);
    CHECK(parse_arguments({"--cam-width=8192"}).options.cam_width == 8192);
    CHECK(parse_arguments({"--cam-fps=1000"}).ok());
    CHECK(!parse_arguments({"--cam-width", "-1"}).ok());
    CHECK(!parse_arguments({"--cam-width", "8193"}).ok());
    CHECK(!parse_arguments({"--cam-height", "x"}).ok());
    CHECK(!parse_arguments({"--cam-height", "-1"}).ok());
    CHECK(!parse_arguments({"--cam-fps", "0"}).ok());
    CHECK(!parse_arguments({"--cam-fps", "-5"}).ok());
    CHECK(!parse_arguments({"--cam-fps", "1001"}).ok());
    CHECK(!parse_arguments({"--cam-fps", "nan"}).ok());
    CHECK(!parse_arguments({"--cam-fps", "inf"}).ok());
    CHECK(!parse_arguments({"--cam-width"}).ok());
    CHECK(!parse_arguments({"--cam-fps"}).ok());
    CHECK(parse_arguments({"--help"}).options.show_help);
    CHECK(!usage().empty());
    CHECK(parse_rect("1.5,2,3,4").has_value());
    CHECK(!parse_rect("1,2,3,4,5").has_value());
}

VTT_TEST(ground_truth_loads_and_csv_writes) {
    const std::string gt_path = "vtt_test_gt.csv";
    {
        std::ofstream out(gt_path);
        out << "frame,x,y,w,h,visibility\n0,1,2,3,4,1\n1,5.5,6,7,8,0.5\n";
    }
    const auto rows = load_ground_truth(gt_path);
    CHECK(rows.size() == 2U);
    CHECK(rows[1].frame == 1 && rows[1].box.x == 5.5 && rows[1].box.height == 8.0);
    {
        std::ofstream bad(gt_path);
        bad << "0;1;2;3;4\n";
    }
    bool threw = false;
    try {
        static_cast<void>(load_ground_truth(gt_path));
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
    std::filesystem::remove(gt_path);

    const std::string csv_path = "vtt_test_out.csv";
    {
        CsvWriter writer(csv_path);
        TrackOutput track;
        track.state = TrackState::Tracking;
        track.box = cv::Rect2d(1, 2, 3, 4);
        writer.write(0, 1.5, track, GimbalState{}, cv::Rect2d(1, 2, 3, 4));
        writer.write(1, 1.5, track, GimbalState{}, std::nullopt, cv::Point2d(9.5, 8.25));
    }
    std::ifstream in(csv_path);
    std::string header;
    std::string row;
    std::string row2;
    std::getline(in, header);
    std::getline(in, row);
    std::getline(in, row2);
    CHECK(header == CsvWriter::header());
    const std::string suffix = "smooth_cx,smooth_cy";
    CHECK(header.size() >= suffix.size() &&
          header.compare(header.size() - suffix.size(), suffix.size(), suffix) == 0);
    CHECK(row.find("TRACKING") != std::string::npos);
    CHECK(row.find(",1.000,0.000") != std::string::npos);
    const std::string smooth_tail = "9.500,8.250";
    CHECK(row2.size() >= smooth_tail.size() &&
          row2.compare(row2.size() - smooth_tail.size(), smooth_tail.size(), smooth_tail) == 0);
    in.close();  // Windows refuses to delete a file that is still open
    std::filesystem::remove(csv_path);
}

VTT_TEST(overlay_draws_without_touching_size) {
    const cv::Mat canvas(480, 640, CV_8UC3, cv::Scalar::all(50));
    GimbalSim gimbal(GimbalConfig{}, canvas.size());
    static_cast<void>(gimbal.step(cv::Point2d(400.0, 200.0), 0.1));
    for (const TrackState state :
         {TrackState::Idle, TrackState::Tracking, TrackState::Occluded, TrackState::Lost}) {
        TrackOutput track;
        track.state = state;
        track.box = cv::Rect2d(300, 200, 40, 30);
        track.search_region = cv::Rect2d(250, 150, 140, 130);
        track.predicted = cv::Point2d(320, 215);
        cv::Mat image = canvas.clone();
        draw_overlay(image, track, gimbal, Telemetry{}, OverlayOptions{true, true});
        CHECK(image.size() == canvas.size());
        CHECK(cv::norm(image, canvas, cv::NORM_L1) > 0.0);
    }
    CHECK(state_color(TrackState::Tracking) != state_color(TrackState::Lost));
}

VTT_TEST_MAIN()
