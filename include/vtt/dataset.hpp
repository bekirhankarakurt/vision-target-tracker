/// @file dataset.hpp
/// @brief Discover and load public tracking-dataset sequences (OTB, VOT, GOT-10k layouts).
#pragma once

#include <opencv2/core.hpp>

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace vtt {

/// One annotated tracking sequence with images aligned to ground truth.
struct DatasetSequence {
    std::string name;  ///< Directory name; multi-target OTB files become "Name.1", "Name.2".
    std::filesystem::path directory;
    std::filesystem::path ground_truth_path;
    std::vector<std::filesystem::path> images;  ///< Evaluated frames in natural file-name order.
    /// Ground truth per evaluated frame; empty when that frame is not annotated.
    std::vector<std::optional<cv::Rect2d>> ground_truth;
    bool one_based = false;  ///< True when the source file used 1-based OTB coordinates.
};

/// Parse a ground-truth file. @p one_based subtracts 1 from x and y (OTB).
/// Throws std::runtime_error naming the file and line on malformed input.
[[nodiscard]] std::vector<std::optional<cv::Rect2d>> load_sequence_ground_truth(
    const std::filesystem::path& path, bool one_based);

/// Discover sequences under @p root. @p root may itself be a sequence directory.
/// Results are sorted by sequence name. Throws std::runtime_error on a bad layout.
[[nodiscard]] std::vector<DatasetSequence> discover_sequences(const std::filesystem::path& root);

}  // namespace vtt
