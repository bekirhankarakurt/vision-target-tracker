#include "vtt/dataset.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace vtt {

namespace {

constexpr int kDavidStartImage = 300;  ///< 1-based index of the first annotated David frame.

[[nodiscard]] std::string path_text(const std::filesystem::path& path) {
    return path.string();
}

[[nodiscard]] std::string ascii_lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return text;
}

[[nodiscard]] bool is_image_file(const std::filesystem::path& path) {
    const std::string ext = ascii_lower(path.extension().string());
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp";
}

/// Natural order: digit runs compare as integers, so "2.jpg" < "10.jpg".
[[nodiscard]] bool natural_less(const std::string& a, const std::string& b) {
    std::size_t i = 0;
    std::size_t j = 0;
    while (i < a.size() && j < b.size()) {
        const bool a_digit = std::isdigit(static_cast<unsigned char>(a[i])) != 0;
        const bool b_digit = std::isdigit(static_cast<unsigned char>(b[j])) != 0;
        if (a_digit && b_digit) {
            while (i < a.size() && a[i] == '0') {
                ++i;
            }
            while (j < b.size() && b[j] == '0') {
                ++j;
            }
            std::size_t a_end = i;
            std::size_t b_end = j;
            while (a_end < a.size() && std::isdigit(static_cast<unsigned char>(a[a_end])) != 0) {
                ++a_end;
            }
            while (b_end < b.size() && std::isdigit(static_cast<unsigned char>(b[b_end])) != 0) {
                ++b_end;
            }
            const std::size_t a_len = a_end - i;
            const std::size_t b_len = b_end - j;
            if (a_len != b_len) {
                return a_len < b_len;
            }
            while (i < a_end) {
                if (a[i] != b[j]) {
                    return a[i] < b[j];
                }
                ++i;
                ++j;
            }
            continue;
        }
        if (a[i] != b[j]) {
            return static_cast<unsigned char>(a[i]) < static_cast<unsigned char>(b[j]);
        }
        ++i;
        ++j;
    }
    return a.size() < b.size();
}

[[nodiscard]] std::vector<std::filesystem::path> list_images(const std::filesystem::path& dir) {
    std::vector<std::filesystem::path> images;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        return images;
    }
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) {
            break;
        }
        if (entry.is_regular_file(ec) && is_image_file(entry.path())) {
            images.push_back(entry.path());
        }
    }
    std::sort(images.begin(), images.end(), [](const std::filesystem::path& a, const std::filesystem::path& b) {
        return natural_less(a.filename().string(), b.filename().string());
    });
    return images;
}

[[nodiscard]] std::filesystem::path image_directory(const std::filesystem::path& seq) {
    std::filesystem::path img = seq / "img";
    std::error_code ec;
    if (std::filesystem::is_directory(img, ec)) {
        return img;
    }
    std::filesystem::path color = seq / "color";
    if (std::filesystem::is_directory(color, ec)) {
        return color;
    }
    return seq;
}

[[nodiscard]] bool is_multi_target_name(const std::string& filename, int& index) {
    constexpr std::string_view prefix = "groundtruth_rect.";
    constexpr std::string_view suffix = ".txt";
    if (filename.size() <= prefix.size() + suffix.size()) {
        return false;
    }
    if (filename.compare(0, prefix.size(), prefix) != 0) {
        return false;
    }
    if (filename.compare(filename.size() - suffix.size(), suffix.size(), suffix) != 0) {
        return false;
    }
    const std::string mid = filename.substr(prefix.size(), filename.size() - prefix.size() - suffix.size());
    if (mid.empty()) {
        return false;
    }
    const bool digits = std::all_of(mid.begin(), mid.end(), [](unsigned char c) {
        return std::isdigit(c) != 0;
    });
    if (!digits) {
        return false;
    }
    try {
        index = std::stoi(mid);
    } catch (const std::exception&) {
        return false;
    }
    return index > 0;
}

struct GroundTruthFile {
    std::filesystem::path path;
    std::string name_suffix;  ///< Empty, or ".1", ".2", ...
    bool one_based = false;
};

[[nodiscard]] std::vector<GroundTruthFile> ground_truth_files(const std::filesystem::path& seq) {
    std::vector<GroundTruthFile> files;
    std::error_code ec;
    const std::filesystem::path rect = seq / "groundtruth_rect.txt";
    if (std::filesystem::is_regular_file(rect, ec)) {
        files.push_back(GroundTruthFile{rect, {}, true});
    }
    if (std::filesystem::is_directory(seq, ec)) {
        std::vector<std::pair<int, std::filesystem::path>> numbered;
        for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(seq, ec)) {
            if (ec) {
                break;
            }
            if (!entry.is_regular_file(ec)) {
                continue;
            }
            int index = 0;
            if (is_multi_target_name(entry.path().filename().string(), index)) {
                numbered.emplace_back(index, entry.path());
            }
        }
        std::sort(numbered.begin(), numbered.end());
        std::transform(numbered.begin(), numbered.end(), std::back_inserter(files),
                       [](const std::pair<int, std::filesystem::path>& item) {
                           return GroundTruthFile{item.second, "." + std::to_string(item.first), true};
                       });
    }
    if (files.empty()) {
        const std::filesystem::path vot = seq / "groundtruth.txt";
        if (std::filesystem::is_regular_file(vot, ec)) {
            files.push_back(GroundTruthFile{vot, {}, false});
        }
    }
    return files;
}

[[nodiscard]] bool looks_like_sequence(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        return false;
    }
    return !ground_truth_files(dir).empty();
}

void strip_bom(std::string& text) {
    if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF &&
        static_cast<unsigned char>(text[1]) == 0xBB && static_cast<unsigned char>(text[2]) == 0xBF) {
        text.erase(0, 3);
    }
}

[[nodiscard]] std::vector<std::string> split_lines(std::string text) {
    strip_bom(text);
    std::vector<std::string> lines;
    std::string line;
    for (const char c : text) {
        if (c == '\n') {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            lines.push_back(line);
            line.clear();
        } else {
            line.push_back(c);
        }
    }
    if (!line.empty()) {
        if (line.back() == '\r') {
            line.pop_back();
        }
        lines.push_back(line);
    }
    return lines;
}

[[nodiscard]] std::string read_file(const std::filesystem::path& path) {
    const std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open ground truth file: " + path_text(path));
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

[[nodiscard]] std::vector<double> parse_numbers(const std::string& line, bool& ok) {
    std::string normalised = line;
    std::replace_if(
        normalised.begin(), normalised.end(),
        [](char c) { return c == ',' || c == '\t'; }, ' ');
    std::istringstream in(normalised);
    std::vector<double> values;
    std::string token;
    ok = true;
    while (in >> token) {
        char* end = nullptr;
        const double value = std::strtod(token.c_str(), &end);
        if (end == nullptr || end == token.c_str() || *end != '\0') {
            ok = false;
            return values;
        }
        values.push_back(value);
    }
    return values;
}

[[nodiscard]] bool line_is_blank(const std::string& line) {
    return std::all_of(line.begin(), line.end(),
                       [](unsigned char c) { return std::isspace(c) != 0; });
}

[[nodiscard]] cv::Rect2d polygon_aabb(const std::vector<double>& v) {
    double min_x = v[0];
    double max_x = v[0];
    double min_y = v[1];
    double max_y = v[1];
    for (std::size_t i = 0; i < 4; ++i) {
        min_x = std::min(min_x, v[2 * i]);
        max_x = std::max(max_x, v[2 * i]);
        min_y = std::min(min_y, v[2 * i + 1]);
        max_y = std::max(max_y, v[2 * i + 1]);
    }
    return {min_x, min_y, max_x - min_x, max_y - min_y};
}

[[nodiscard]] bool has_nan(const std::vector<double>& values) {
    return std::any_of(values.begin(), values.end(), [](double v) { return std::isnan(v); });
}

struct FrameRange {
    int first = 1;  ///< 1-based inclusive.
    int last = 0;   ///< 1-based inclusive; 0 means "to the end of the image list".
};

[[nodiscard]] FrameRange load_frames_txt(const std::filesystem::path& path) {
    const std::vector<std::string> lines = split_lines(read_file(path));
    for (const std::string& line : lines) {
        if (line_is_blank(line)) {
            continue;
        }
        bool ok = false;
        const std::vector<double> values = parse_numbers(line, ok);
        if (!ok || values.size() != 2 || std::isnan(values[0]) || std::isnan(values[1])) {
            throw std::runtime_error("malformed frames.txt at " + path_text(path));
        }
        const int first = static_cast<int>(values[0]);
        const int last = static_cast<int>(values[1]);
        if (first < 1 || last < first) {
            throw std::runtime_error("malformed frames.txt at " + path_text(path));
        }
        return FrameRange{first, last};
    }
    throw std::runtime_error("malformed frames.txt at " + path_text(path));
}

[[nodiscard]] int annotation_start(const std::filesystem::path& seq, const std::string& seq_name,
                                   std::size_t image_count, std::size_t annotation_count) {
    const std::filesystem::path frames_path = seq / "frames.txt";
    std::error_code ec;
    if (std::filesystem::is_regular_file(frames_path, ec)) {
        const FrameRange range = load_frames_txt(frames_path);
        return range.first;
    }
    if (seq_name == "David" && image_count > annotation_count) {
        return kDavidStartImage;
    }
    return 1;
}

[[nodiscard]] DatasetSequence make_sequence(const std::filesystem::path& seq, const GroundTruthFile& gt,
                                            const std::string& name) {
    DatasetSequence out;
    out.name = name;
    out.directory = seq;
    out.ground_truth_path = gt.path;
    out.one_based = gt.one_based;

    const std::vector<std::filesystem::path> images = list_images(image_directory(seq));
    const std::vector<std::optional<cv::Rect2d>> annotations =
        load_sequence_ground_truth(gt.path, gt.one_based);

    const int first = annotation_start(seq, seq.filename().string(), images.size(), annotations.size());
    if (first < 1) {
        throw std::runtime_error("invalid annotation start for sequence " + name);
    }
    const auto start = static_cast<std::size_t>(first - 1);
    if (start > images.size()) {
        throw std::runtime_error("annotation start is past the last image in sequence " + name);
    }
    std::size_t available = images.size() - start;
    const std::filesystem::path frames_path = seq / "frames.txt";
    std::error_code ec;
    if (std::filesystem::is_regular_file(frames_path, ec)) {
        const FrameRange range = load_frames_txt(frames_path);
        if (static_cast<std::size_t>(range.last) < images.size()) {
            const auto last_index = static_cast<std::size_t>(range.last);
            if (last_index < start) {
                throw std::runtime_error("malformed frames.txt at " + path_text(frames_path));
            }
            available = last_index - start;
        }
    }
    if (annotations.size() > available) {
        throw std::runtime_error("more annotation lines than images in sequence " + name);
    }
    const std::size_t count = annotations.size();
    out.images.assign(images.begin() + static_cast<std::ptrdiff_t>(start),
                      images.begin() + static_cast<std::ptrdiff_t>(start + count));
    out.ground_truth = annotations;
    return out;
}

void collect_from_directory(const std::filesystem::path& dir, std::vector<DatasetSequence>& out) {
    const std::string seq_name = dir.filename().string();
    const std::vector<GroundTruthFile> files = ground_truth_files(dir);
    for (const GroundTruthFile& gt : files) {
        const std::string name = seq_name + gt.name_suffix;
        out.push_back(make_sequence(dir, gt, name));
    }
}

void discover_into(const std::filesystem::path& root, std::vector<DatasetSequence>& out, int depth) {
    if (looks_like_sequence(root)) {
        collect_from_directory(root, out);
        return;
    }
    std::error_code ec;
    if (!std::filesystem::is_directory(root, ec)) {
        throw std::runtime_error("dataset path is not a directory: " + path_text(root));
    }
    std::vector<std::filesystem::path> children;
    for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(root, ec)) {
        if (ec) {
            break;
        }
        if (entry.is_directory(ec)) {
            children.push_back(entry.path());
        }
    }
    std::sort(children.begin(), children.end());
    for (const std::filesystem::path& child : children) {
        if (looks_like_sequence(child)) {
            collect_from_directory(child, out);
        } else if (depth < 1) {
            // One extra nesting level covers the common OTB zip layout (root/OTB100/Seq).
            discover_into(child, out, depth + 1);
        }
    }
}

}  // namespace

std::vector<std::optional<cv::Rect2d>> load_sequence_ground_truth(const std::filesystem::path& path,
                                                                 bool one_based) {
    std::vector<std::string> lines = split_lines(read_file(path));
    // Blank lines at the end are editor leftovers; blank lines between rows would shift frames.
    while (!lines.empty() && line_is_blank(lines.back())) {
        lines.pop_back();
    }
    std::vector<std::optional<cv::Rect2d>> rows;
    rows.reserve(lines.size());
    int line_number = 0;
    for (const std::string& line : lines) {
        ++line_number;
        if (line_is_blank(line)) {
            throw std::runtime_error("malformed ground truth at " + path_text(path) + ":" +
                                     std::to_string(line_number));
        }
        bool ok = false;
        const std::vector<double> values = parse_numbers(line, ok);
        if (!ok || (values.size() != 4 && values.size() != 8)) {
            throw std::runtime_error("malformed ground truth at " + path_text(path) + ":" +
                                     std::to_string(line_number));
        }
        if (has_nan(values)) {
            rows.emplace_back(std::nullopt);
            continue;
        }
        cv::Rect2d box = values.size() == 4 ? cv::Rect2d(values[0], values[1], values[2], values[3])
                                            : polygon_aabb(values);
        if (one_based) {
            box.x -= 1.0;
            box.y -= 1.0;
        }
        if (box.width <= 0.0 || box.height <= 0.0) {
            rows.emplace_back(std::nullopt);
            continue;
        }
        rows.emplace_back(box);
    }
    return rows;
}

std::vector<DatasetSequence> discover_sequences(const std::filesystem::path& root) {
    std::error_code ec;
    if (!std::filesystem::exists(root, ec)) {
        throw std::runtime_error("dataset path does not exist: " + path_text(root));
    }
    std::vector<DatasetSequence> sequences;
    discover_into(root, sequences, 0);
    std::sort(sequences.begin(), sequences.end(),
              [](const DatasetSequence& a, const DatasetSequence& b) { return a.name < b.name; });
    return sequences;
}

}  // namespace vtt
