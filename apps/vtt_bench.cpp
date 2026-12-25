// vtt_bench: one-pass evaluation of the tracker on OTB / VOT / GOT-10k layout sequences.

#include "vtt/dataset.hpp"
#include "vtt/metrics.hpp"
#include "vtt/tracker.hpp"
#include "vtt/types.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

constexpr int kExitError = 1;
constexpr int kExitThreshold = 2;

constexpr const char* kUsage = R"(Usage: vtt_bench --dataset DIR [options]

  --dataset DIR           Root of OTB / VOT / GOT-10k layout sequences (or one sequence)
  --algo mosse|kcf|both   Correlation filter (default: kcf)
  --no-scale              Disable the scale pyramid
  --sequence NAME         Evaluate only this sequence (repeatable)
  --csv PATH              Write per-sequence rows (algo,sequence,frames,auc,precision20,
                          norm_precision,mean_iou,fps)
  --results DIR           Write DIR/<algo>/<sequence>.txt with one x,y,w,h line per frame
  --min-auc X             Exit with code 2 if overall AUC < X
  --min-precision X       Exit with code 2 if overall precision@20px < X
  -h, --help              Show this help
      --version           Show the version
)";

struct BenchOptions {
    std::optional<std::string> dataset;
    std::optional<std::string> csv_path;
    std::optional<std::string> results_dir;
    std::optional<double> min_auc;
    std::optional<double> min_precision;
    std::vector<std::string> sequences;
    std::string algorithm = "kcf";
    bool disable_scale = false;
    bool show_help = false;
    bool show_version = false;
};

struct ParseOutcome {
    BenchOptions options;
    std::string error;
    [[nodiscard]] bool ok() const noexcept { return error.empty(); }
};

struct SequenceScore {
    std::string algorithm;
    std::string sequence;
    std::size_t frames = 0;
    double auc = 0.0;
    double precision = 0.0;
    double norm_precision = 0.0;
    double mean_iou = 0.0;
    double fps = 0.0;
};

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

bool takes_value(const std::string& flag) {
    return flag == "--dataset" || flag == "--algo" || flag == "--sequence" || flag == "--csv" ||
           flag == "--results" || flag == "--min-auc" || flag == "--min-precision";
}

ParseOutcome parse_bench_arguments(const std::vector<std::string>& args) {
    ParseOutcome result;
    BenchOptions& o = result.options;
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

        if (flag == "--help" || flag == "-h") {
            o.show_help = true;
        } else if (flag == "--version") {
            o.show_version = true;
        } else if (flag == "--no-scale") {
            o.disable_scale = true;
        } else if (flag == "--dataset") {
            o.dataset = value;
        } else if (flag == "--algo") {
            if (value != "mosse" && value != "kcf" && value != "both") {
                return fail("unknown algorithm: " + value + " (expected mosse, kcf or both)");
            }
            o.algorithm = value;
        } else if (flag == "--sequence") {
            if (value.empty()) {
                return fail("empty --sequence name");
            }
            o.sequences.push_back(value);
        } else if (flag == "--csv") {
            o.csv_path = value;
        } else if (flag == "--results") {
            o.results_dir = value;
        } else if (flag == "--min-auc") {
            const auto number = to_double(value);
            if (!number || *number < 0.0 || *number > 1.0) {
                return fail("invalid --min-auc: " + value);
            }
            o.min_auc = number;
        } else if (flag == "--min-precision") {
            const auto number = to_double(value);
            if (!number || *number < 0.0 || *number > 1.0) {
                return fail("invalid --min-precision: " + value);
            }
            o.min_precision = number;
        } else {
            return fail("unknown option: " + flag);
        }
    }
    if (!o.show_help && !o.show_version && !o.dataset) {
        return fail("--dataset is required");
    }
    return result;
}

[[nodiscard]] std::string csv_quote(const std::string& text) {
    const bool needed = text.find_first_of(",\"\n\r") != std::string::npos;
    if (!needed) {
        return text;
    }
    std::string out = "\"";
    for (const char c : text) {
        if (c == '"') {
            out += "\"\"";
        } else {
            out.push_back(c);
        }
    }
    out.push_back('"');
    return out;
}

[[nodiscard]] cv::Rect2d to_output_base(const cv::Rect2d& box, bool one_based) {
    if (!one_based) {
        return box;
    }
    return {box.x + 1.0, box.y + 1.0, box.width, box.height};
}

void write_results(const std::filesystem::path& path, const std::vector<cv::Rect2d>& boxes, bool one_based) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("cannot write results file: " + path.string());
    }
    out.setf(std::ios::fixed);
    out.precision(3);
    for (const cv::Rect2d& box : boxes) {
        const cv::Rect2d written = to_output_base(box, one_based);
        out << written.x << ',' << written.y << ',' << written.width << ',' << written.height << '\n';
    }
}

[[nodiscard]] cv::Mat load_image(const std::filesystem::path& path) {
    const cv::Mat image = cv::imread(path.string(), cv::IMREAD_COLOR);
    if (image.empty()) {
        throw std::runtime_error("unreadable image: " + path.string());
    }
    return image;
}

SequenceScore evaluate_sequence(const vtt::DatasetSequence& sequence, vtt::Algorithm algorithm,
                                bool disable_scale, const std::optional<std::string>& results_dir) {
    if (sequence.images.empty() || sequence.images.size() != sequence.ground_truth.size()) {
        throw std::runtime_error("sequence " + sequence.name + " has no aligned frames");
    }
    std::optional<std::size_t> first_annotated;
    for (std::size_t i = 0; i < sequence.ground_truth.size(); ++i) {
        if (sequence.ground_truth[i]) {
            first_annotated = i;
            break;
        }
    }
    if (!first_annotated) {
        throw std::runtime_error("sequence " + sequence.name + " has no annotated frames");
    }

    vtt::TrackerConfig config = vtt::default_tracker_config(algorithm);
    if (disable_scale) {
        config.estimate_scale = false;
    }
    vtt::Tracker tracker(config);
    vtt::OnePassStats stats;
    std::vector<cv::Rect2d> boxes(sequence.images.size());
    double update_ms = 0.0;
    std::size_t updates = 0;

    for (std::size_t i = 0; i < sequence.images.size(); ++i) {
        const cv::Mat frame = load_image(sequence.images[i]);
        if (i < *first_annotated) {
            continue;
        }
        const std::optional<cv::Rect2d>& truth = sequence.ground_truth[i];
        if (i == *first_annotated) {
            const cv::Rect2d init_box = truth.value_or(cv::Rect2d{});
            tracker.init(frame, init_box);
            boxes[i] = init_box;
            stats.add(init_box, init_box);
            continue;
        }
        const Clock::time_point t0 = Clock::now();
        const vtt::TrackOutput track = tracker.update(frame);
        update_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        ++updates;
        boxes[i] = track.box;
        if (truth) {
            stats.add(track.box, *truth);
        }
    }

    if (results_dir) {
        const std::filesystem::path out_dir =
            std::filesystem::path(*results_dir) / std::string(algorithm == vtt::Algorithm::Mosse ? "mosse" : "kcf");
        write_results(out_dir / (sequence.name + ".txt"), boxes, sequence.one_based);
    }

    SequenceScore score;
    score.algorithm = algorithm == vtt::Algorithm::Mosse ? "mosse" : "kcf";
    score.sequence = sequence.name;
    score.frames = stats.count();
    score.auc = stats.auc();
    score.precision = stats.precision_20px();
    score.norm_precision = stats.normalised_precision();
    score.mean_iou = stats.mean_iou();
    score.fps = updates > 0 && update_ms > 0.0 ? 1000.0 * static_cast<double>(updates) / update_ms : 0.0;
    return score;
}

SequenceScore overall_of(const std::vector<SequenceScore>& rows, const std::string& algorithm) {
    SequenceScore overall;
    overall.algorithm = algorithm;
    overall.sequence = "OVERALL";
    if (rows.empty()) {
        return overall;
    }
    const auto n = static_cast<double>(rows.size());
    for (const SequenceScore& row : rows) {
        overall.frames += row.frames;
        overall.auc += row.auc;
        overall.precision += row.precision;
        overall.norm_precision += row.norm_precision;
        overall.mean_iou += row.mean_iou;
        overall.fps += row.fps;
    }
    overall.auc /= n;
    overall.precision /= n;
    overall.norm_precision /= n;
    overall.mean_iou /= n;
    overall.fps /= n;
    return overall;
}

void print_header() {
    std::cout << std::left << std::setw(16) << "sequence" << std::right << std::setw(8) << "frames"
              << std::setw(10) << "AUC" << std::setw(12) << "precision" << std::setw(12) << "norm_prec"
              << std::setw(10) << "mean_IoU" << std::setw(10) << "FPS" << '\n';
}

void print_row(const SequenceScore& row) {
    std::cout << std::left << std::setw(16) << row.sequence << std::right << std::setw(8) << row.frames
              << std::fixed << std::setprecision(3) << std::setw(10) << row.auc << std::setw(12)
              << row.precision << std::setw(12) << row.norm_precision << std::setw(10) << row.mean_iou
              << std::setprecision(1) << std::setw(10) << row.fps << '\n';
}

void write_csv_row(std::ofstream& out, const SequenceScore& row) {
    out << csv_quote(row.algorithm) << ',' << csv_quote(row.sequence) << ',' << row.frames << ',' << row.auc
        << ',' << row.precision << ',' << row.norm_precision << ',' << row.mean_iou << ',' << row.fps
        << '\n';
}

std::vector<vtt::DatasetSequence> select_sequences(std::vector<vtt::DatasetSequence> found,
                                                   const std::vector<std::string>& wanted) {
    if (wanted.empty()) {
        return found;
    }
    std::vector<vtt::DatasetSequence> selected;
    for (const std::string& name : wanted) {
        const auto it = std::find_if(found.begin(), found.end(),
                                     [&name](const vtt::DatasetSequence& seq) { return seq.name == name; });
        if (it == found.end()) {
            throw std::runtime_error("unknown sequence: " + name);
        }
        selected.push_back(*it);
    }
    std::sort(selected.begin(), selected.end(),
              [](const vtt::DatasetSequence& a, const vtt::DatasetSequence& b) { return a.name < b.name; });
    selected.erase(std::unique(selected.begin(), selected.end(),
                               [](const vtt::DatasetSequence& a, const vtt::DatasetSequence& b) {
                                   return a.name == b.name;
                               }),
                   selected.end());
    return selected;
}

int run(const BenchOptions& options) {
    const std::vector<vtt::DatasetSequence> sequences =
        select_sequences(vtt::discover_sequences(options.dataset.value_or("")), options.sequences);
    if (sequences.empty()) {
        std::cerr << "error: no sequences found\n";
        return kExitError;
    }

    std::vector<vtt::Algorithm> algorithms;
    if (options.algorithm == "both") {
        algorithms = {vtt::Algorithm::Mosse, vtt::Algorithm::Kcf};
    } else if (options.algorithm == "mosse") {
        algorithms = {vtt::Algorithm::Mosse};
    } else {
        algorithms = {vtt::Algorithm::Kcf};
    }

    std::optional<std::ofstream> csv;
    if (options.csv_path) {
        csv.emplace(*options.csv_path);
        if (!*csv) {
            throw std::runtime_error("cannot open CSV output: " + *options.csv_path);
        }
        csv->setf(std::ios::fixed);
        csv->precision(6);
        *csv << "algo,sequence,frames,auc,precision20,norm_precision,mean_iou,fps\n";
    }

    int exit_code = 0;
    for (const vtt::Algorithm algorithm : algorithms) {
        const std::string algo_name = algorithm == vtt::Algorithm::Mosse ? "mosse" : "kcf";
        std::cout << algo_name << '\n';
        print_header();
        std::vector<SequenceScore> rows;
        rows.reserve(sequences.size());
        for (const vtt::DatasetSequence& sequence : sequences) {
            const SequenceScore score =
                evaluate_sequence(sequence, algorithm, options.disable_scale, options.results_dir);
            print_row(score);
            if (csv) {
                write_csv_row(*csv, score);
            }
            rows.push_back(score);
        }
        const SequenceScore overall = overall_of(rows, algo_name);
        print_row(overall);
        if (csv) {
            write_csv_row(*csv, overall);
        }
        if (options.min_auc && overall.auc < *options.min_auc) {
            std::cerr << "FAIL: overall AUC " << overall.auc << " < " << *options.min_auc << '\n';
            exit_code = kExitThreshold;
        }
        if (options.min_precision && overall.precision < *options.min_precision) {
            std::cerr << "FAIL: overall precision " << overall.precision << " < " << *options.min_precision
                      << '\n';
            exit_code = kExitThreshold;
        }
    }
    return exit_code;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::vector<std::string> args(argv + 1, argv + argc);
        const ParseOutcome parsed = parse_bench_arguments(args);
        if (!parsed.ok()) {
            std::cerr << "error: " << parsed.error << "\n\n" << kUsage;
            return kExitError;
        }
        if (parsed.options.show_help) {
            std::cout << kUsage;
            return 0;
        }
        if (parsed.options.show_version) {
            std::cout << "vtt_bench " << VTT_VERSION << " (OpenCV " << CV_VERSION << ")\n";
            return 0;
        }
        return run(parsed.options);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return kExitError;
    }
}
