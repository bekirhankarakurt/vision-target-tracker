#include "test_harness.hpp"

#include "vtt/dataset.hpp"
#include "vtt/metrics.hpp"

#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using vtt::OnePassStats;

namespace {

#ifndef VTT_TEST_DIR
#define VTT_TEST_DIR "."
#endif

std::filesystem::path test_root() {
    const std::filesystem::path root = std::filesystem::path(VTT_TEST_DIR) / "dataset_unit";
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    return root;
}

void write_text(const std::filesystem::path& path, const std::string& text) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out << text;
}

void touch_image(const std::filesystem::path& path) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out << "x";
}

void write_images(const std::filesystem::path& dir, int count, const char* prefix = "") {
    std::filesystem::create_directories(dir);
    for (int i = 1; i <= count; ++i) {
        std::string name = prefix;
        name += std::to_string(i);
        name += ".jpg";
        touch_image(dir / name);
    }
}

void check_box(const std::optional<cv::Rect2d>& box, double x, double y, double w, double h) {
    CHECK(box.has_value());
    if (!box) {
        return;
    }
    CHECK_NEAR(box->x, x, 1e-12);
    CHECK_NEAR(box->y, y, 1e-12);
    CHECK_NEAR(box->width, w, 1e-12);
    CHECK_NEAR(box->height, h, 1e-12);
}

}  // namespace

VTT_TEST(parse_separators_and_polygons) {
    const auto root = test_root();
    const auto comma = root / "comma.txt";
    const auto tab = root / "tab.txt";
    const auto space = root / "space.txt";
    const auto mixed = root / "mixed.txt";
    const auto poly = root / "poly.txt";
    write_text(comma, "10,20,30,40\n");
    write_text(tab, "10\t20\t30\t40\n");
    write_text(space, "10 20 30 40\n");
    write_text(mixed, "10, 20\t30 40\n");
    write_text(poly, "10,20,40,20,40,60,10,60\n");

    for (const auto& path : {comma, tab, space, mixed}) {
        const auto rows = vtt::load_sequence_ground_truth(path, false);
        CHECK(rows.size() == 1U);
        check_box(rows[0], 10.0, 20.0, 30.0, 40.0);
    }
    const auto boxes = vtt::load_sequence_ground_truth(poly, false);
    CHECK(boxes.size() == 1U);
    check_box(boxes[0], 10.0, 20.0, 30.0, 40.0);
}

VTT_TEST(parse_bom_crlf_nan_and_one_based) {
    const auto root = test_root();
    const auto path = root / "groundtruth_rect.txt";
    std::string body;
    body += "\xEF\xBB\xBF";
    body += "11,21,30,40\r\n";
    body += "NaN,NaN,NaN,NaN\r\n";
    body += "5,6,0,10\r\n";
    write_text(path, body);
    const auto rows = vtt::load_sequence_ground_truth(path, true);
    CHECK(rows.size() == 3U);
    check_box(rows[0], 10.0, 20.0, 30.0, 40.0);
    CHECK(!rows[1].has_value());
    CHECK(!rows[2].has_value());
}

VTT_TEST(parse_malformed_line_names_file_and_line) {
    const auto root = test_root();
    const auto path = root / "bad.txt";
    write_text(path, "1,2,3,4\nnot-a-box\n");
    bool threw = false;
    std::string message;
    try {
        static_cast<void>(vtt::load_sequence_ground_truth(path, false));
    } catch (const std::runtime_error& e) {
        threw = true;
        message = e.what();
    }
    CHECK(threw);
    CHECK(message.find("bad.txt") != std::string::npos);
    CHECK(message.find(":2") != std::string::npos);
}

VTT_TEST(vot_coordinates_are_unchanged) {
    const auto root = test_root();
    const auto path = root / "groundtruth.txt";
    write_text(path, "10,20,30,40\n");
    const auto rows = vtt::load_sequence_ground_truth(path, false);
    CHECK(rows.size() == 1U);
    check_box(rows[0], 10.0, 20.0, 30.0, 40.0);
}

VTT_TEST(discover_natural_order_and_layouts) {
    const auto root = test_root();
    const auto seq = root / "Car";
    write_images(seq / "img", 0);
    touch_image(seq / "img" / "10.jpg");
    touch_image(seq / "img" / "2.jpg");
    touch_image(seq / "img" / "1.PNG");
    write_text(seq / "groundtruth_rect.txt", "2,3,10,10\n3,4,10,10\n4,5,10,10\n");

    const auto vot = root / "Ball";
    write_images(vot / "color", 2);
    write_text(vot / "groundtruth.txt", "1,1,8,8\n2,2,8,8\n");

    const auto self = root / "Solo";
    touch_image(self / "0001.bmp");
    touch_image(self / "0002.bmp");
    write_text(self / "groundtruth.txt", "0,0,4,4\n1,1,4,4\n");

    const auto found = vtt::discover_sequences(root);
    CHECK(found.size() == 3U);
    CHECK(found[0].name == "Ball");
    CHECK(found[1].name == "Car");
    CHECK(found[2].name == "Solo");
    CHECK(found[1].images.size() == 3U);
    CHECK(found[1].images[0].filename() == "1.PNG");
    CHECK(found[1].images[1].filename() == "2.jpg");
    CHECK(found[1].images[2].filename() == "10.jpg");
    CHECK(found[1].one_based);
    check_box(found[1].ground_truth[0], 1.0, 2.0, 10.0, 10.0);
    CHECK(!found[0].one_based);
    check_box(found[0].ground_truth[0], 1.0, 1.0, 8.0, 8.0);

    const auto as_root = vtt::discover_sequences(seq);
    CHECK(as_root.size() == 1U);
    CHECK(as_root[0].name == "Car");
}

VTT_TEST(discover_multi_target_files) {
    const auto root = test_root();
    const auto seq = root / "Jogging";
    write_images(seq / "img", 2);
    write_text(seq / "groundtruth_rect.1.txt", "2,2,5,5\n3,3,5,5\n");
    write_text(seq / "groundtruth_rect.2.txt", "10,10,6,6\n11,11,6,6\n");
    const auto found = vtt::discover_sequences(root);
    CHECK(found.size() == 2U);
    CHECK(found[0].name == "Jogging.1");
    CHECK(found[1].name == "Jogging.2");
    check_box(found[0].ground_truth[0], 1.0, 1.0, 5.0, 5.0);
    check_box(found[1].ground_truth[0], 9.0, 9.0, 6.0, 6.0);
}

VTT_TEST(frames_txt_and_david_alignment) {
    const auto root = test_root();
    const auto seq = root / "Clip";
    write_images(seq / "img", 6);
    write_text(seq / "groundtruth.txt", "1,1,4,4\n2,2,4,4\n");
    write_text(seq / "frames.txt", "3,4\n");
    const auto found = vtt::discover_sequences(seq);
    CHECK(found.size() == 1U);
    CHECK(found[0].images.size() == 2U);
    CHECK(found[0].images[0].filename() == "3.jpg");
    CHECK(found[0].images[1].filename() == "4.jpg");

    const auto david = root / "David";
    write_images(david / "img", 302);
    write_text(david / "groundtruth_rect.txt", "11,21,8,8\n12,22,8,8\n");
    const auto david_found = vtt::discover_sequences(david);
    CHECK(david_found.size() == 1U);
    CHECK(david_found[0].images.size() == 2U);
    CHECK(david_found[0].images[0].filename() == "300.jpg");
    CHECK(david_found[0].images[1].filename() == "301.jpg");
    check_box(david_found[0].ground_truth[0], 10.0, 20.0, 8.0, 8.0);
}

VTT_TEST(too_many_annotation_lines_throw) {
    const auto root = test_root();
    const auto seq = root / "Short";
    write_images(seq / "img", 1);
    write_text(seq / "groundtruth.txt", "1,1,4,4\n2,2,4,4\n");
    bool threw = false;
    try {
        static_cast<void>(vtt::discover_sequences(seq));
    } catch (const std::runtime_error&) {
        threw = true;
    }
    CHECK(threw);
}

VTT_TEST(one_pass_metrics_hand_computed) {
    OnePassStats stats;
    CHECK_NEAR(stats.auc(), 0.0, 1e-12);
    // Frame A: identical boxes, IoU = 1, centre error = 0.
    stats.add(cv::Rect2d(0, 0, 10, 10), cv::Rect2d(0, 0, 10, 10));
    // Frame B: shift by 6 px in x on a 10x10 box.
    // Intersection 4x10 = 40, union 160, IoU = 0.25. Centre error = 6.
    // Normalised error = hypot(6/10, 0) = 0.6 > 0.2.
    stats.add(cv::Rect2d(6, 0, 10, 10), cv::Rect2d(0, 0, 10, 10));
    CHECK(stats.count() == 2U);
    CHECK_NEAR(stats.mean_iou(), (1.0 + 0.25) / 2.0, 1e-12);
    CHECK_NEAR(stats.precision_20px(), 1.0, 1e-12);  // 0 px and 6 px, both <= 20
    CHECK_NEAR(stats.normalised_precision(), 0.5, 1e-12);

    // Success(t) for t = 0, 0.05, ..., 1.0 with IoU > t.
    // IoU 1.0 and 0.25:
    // t = 0.00 .. 0.20 (5 values): both succeed -> 1.0
    // t = 0.25: 1.0 > 0.25, 0.25 > 0.25 is false -> 0.5
    // t = 0.30 .. 0.95 (14 values): only the first -> 0.5
    // t = 1.00: 1.0 > 1.0 is false -> 0.0
    const double auc = (5.0 * 1.0 + 1.0 * 0.5 + 14.0 * 0.5 + 0.0) / 21.0;
    CHECK_NEAR(stats.auc(), auc, 1e-12);

    OnePassStats far;
    far.add(cv::Rect2d(0, 0, 10, 10), cv::Rect2d(40, 0, 10, 10));  // centre error 40
    CHECK_NEAR(far.precision_20px(), 0.0, 1e-12);
    CHECK_NEAR(far.mean_iou(), 0.0, 1e-12);
}

VTT_TEST_MAIN()
