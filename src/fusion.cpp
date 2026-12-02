#include "vtt/fusion.hpp"

#include "vtt/metrics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <istream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace vtt {
namespace {

constexpr std::size_t kHistoryFrames = 120;
constexpr std::array<std::uint8_t, 4> kMagic{'V', 'T', 'F', '1'};

void put_u32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (int shift = 0; shift < 32; shift += 8) {
        out.push_back(static_cast<std::uint8_t>((v >> shift) & 0xFFU));
    }
}

void put_u16(std::vector<std::uint8_t>& out, std::uint16_t v) {
    out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
    out.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
}

std::uint32_t get_u32(const std::vector<std::uint8_t>& in, std::size_t at) {
    std::uint32_t v = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        v |= static_cast<std::uint32_t>(in[at + i]) << (8U * i);
    }
    return v;
}

std::uint16_t get_u16(const std::vector<std::uint8_t>& in, std::size_t at) {
    return static_cast<std::uint16_t>(in[at] | (in[at + 1] << 8U));
}

/// Optional trailing inference time. Absent is success with @p infer_ms left empty.
/// A present value must be finite and >= 0, and it must be the last token.
bool read_optional_infer_ms(std::istream& in, std::optional<double>& infer_ms) {
    in >> std::ws;
    if (in.eof() || in.peek() == std::istream::traits_type::eof()) {
        return true;
    }
    double ms = 0.0;
    if (!(in >> ms) || !std::isfinite(ms) || ms < 0.0) {
        return false;
    }
    in >> std::ws;
    const bool at_end = in.eof() || in.peek() == std::istream::traits_type::eof();
    if (!at_end) {
        return false;
    }
    infer_ms = ms;
    return true;
}

cv::Point2d box_centre(const cv::Rect2d& box) {
    return {box.x + 0.5 * box.width, box.y + 0.5 * box.height};
}

void validate_fusion_config(const FusionConfig& config) {
    auto bad = [](const char* what) {
        throw std::invalid_argument(std::string("invalid fusion configuration: ") + what);
    };
    if (config.motion_window < 2 || config.motion_window > 120) {
        bad("motion_window must be from 2 to 120");
    }
    if (!std::isfinite(config.min_motion_px) || config.min_motion_px < 0.0) {
        bad("min_motion_px must be finite and >= 0");
    }
    if (!std::isfinite(config.refine_deadband) || config.refine_deadband < 0.0 ||
        config.refine_deadband > 1.0) {
        bad("refine_deadband must be in [0, 1]");
    }
    if (!std::isfinite(config.refine_size_tolerance) || config.refine_size_tolerance < 0.0 ||
        config.refine_size_tolerance > 1.0) {
        bad("refine_size_tolerance must be in [0, 1]");
    }
    if (!std::isfinite(config.refine_blend) || config.refine_blend < 0.0 || config.refine_blend > 1.0) {
        bad("refine_blend must be in [0, 1]");
    }
}

/// Centre and size, each moved @p blend of the way from @p from toward @p to.
cv::Rect2d blend_rect(const cv::Rect2d& from, const cv::Rect2d& to, double blend) {
    const cv::Point2d a = box_centre(from);
    const cv::Point2d b = box_centre(to);
    const double x = a.x + blend * (b.x - a.x);
    const double y = a.y + blend * (b.y - a.y);
    const double w = from.width + blend * (to.width - from.width);
    const double h = from.height + blend * (to.height - from.height);
    return {x - 0.5 * w, y - 0.5 * h, w, h};
}

/// True when the shifted detection is already close enough to the current box.
bool inside_refine_deadband(const cv::Rect2d& current, const cv::Rect2d& shifted,
                            const FusionConfig& config) {
    const bool positive_size = current.width > 0.0 && current.height > 0.0 && shifted.width > 0.0 &&
                               shifted.height > 0.0;
    if (!positive_size) {
        return false;
    }
    const cv::Point2d a = box_centre(current);
    const cv::Point2d b = box_centre(shifted);
    const double dx = std::abs(b.x - a.x);
    const double dy = std::abs(b.y - a.y);
    const bool within_centre = dx < config.refine_deadband * current.width &&
                               dy < config.refine_deadband * current.height;
    if (!within_centre) {
        return false;
    }
    const double width_ratio = shifted.width / current.width;
    const double height_ratio = shifted.height / current.height;
    const double tolerance = config.refine_size_tolerance;
    return std::abs(width_ratio - 1.0) <= tolerance && std::abs(height_ratio - 1.0) <= tolerance;
}

}  // namespace

std::vector<std::uint8_t> encode_frame_header(const FrameHeader& header) {
    std::vector<std::uint8_t> out(std::begin(kMagic), std::end(kMagic));
    out.reserve(kFrameHeaderSize);
    put_u32(out, header.frame_id);
    put_u16(out, header.width);
    put_u16(out, header.height);
    return out;
}

std::optional<FrameHeader> decode_frame_header(const std::vector<std::uint8_t>& bytes) {
    if (bytes.size() < kFrameHeaderSize) {
        return std::nullopt;
    }
    for (std::size_t i = 0; i < 4; ++i) {
        if (bytes[i] != kMagic[i]) {
            return std::nullopt;
        }
    }
    return FrameHeader{get_u32(bytes, 4), get_u16(bytes, 8), get_u16(bytes, 10)};
}

std::optional<Detection> parse_detection_line(const std::string& line) {
    std::istringstream in(line);
    std::string kind;
    long frame = 0;
    if (!(in >> kind >> frame) || frame < 0) {
        return std::nullopt;
    }
    Detection detection;
    detection.frame_id = frame;
    if (kind == "NONE") {
        if (!read_optional_infer_ms(in, detection.infer_ms)) {
            return std::nullopt;
        }
        return detection;
    }
    if (kind != "DET") {
        return std::nullopt;
    }
    double x = 0.0;
    double y = 0.0;
    double w = 0.0;
    double h = 0.0;
    double conf = 0.0;
    if (!(in >> x >> y >> w >> h >> conf) || !read_optional_infer_ms(in, detection.infer_ms)) {
        return std::nullopt;
    }
    for (const double v : {x, y, w, h, conf}) {
        if (!std::isfinite(v)) {
            return std::nullopt;
        }
    }
    if (w <= 0.0 || h <= 0.0 || conf < 0.0 || conf > 1.0) {
        return std::nullopt;
    }
    detection.box = cv::Rect2d(x, y, w, h);
    detection.confidence = conf;
    return detection;
}

DetectionFusion::DetectionFusion(const FusionConfig& config) : config_(config) {
    validate_fusion_config(config_);
}

void DetectionFusion::record(long frame_id, TrackState state, const cv::Rect2d& box) {
    history_.push_back(Entry{frame_id, state, box});
    while (history_.size() > kHistoryFrames) {
        history_.pop_front();
    }
}

void DetectionFusion::on_target_changed(bool locked, bool detector_backed) noexcept {
    locked_ = locked;
    backed_ = locked && detector_backed;
    disagreements_ = 0;
    idle_hits_ = 0;
    last_idle_box_.reset();
}

const DetectionFusion::Entry* DetectionFusion::find(long frame_id) const noexcept {
    const auto it = std::find_if(history_.rbegin(), history_.rend(), [frame_id](const Entry& entry) {
        return entry.frame_id == frame_id;
    });
    if (it == history_.rend()) {
        return nullptr;
    }
    return &*it;
}

cv::Point2d DetectionFusion::motion_shift(long age) const {
    if (age <= 0 || config_.motion_window < 2) {
        return {};
    }
    const Entry* newest = nullptr;
    const Entry* oldest = nullptr;
    int seen = 0;
    for (auto it = history_.rbegin(); it != history_.rend(); ++it) {
        if (it->state != TrackState::Tracking) {
            continue;
        }
        if (newest == nullptr) {
            newest = &*it;
        }
        oldest = &*it;
        ++seen;
        if (seen >= config_.motion_window) {
            break;
        }
    }
    if (seen < 2 || newest == nullptr || oldest == nullptr) {
        return {};
    }
    const auto span = static_cast<double>(newest->frame_id - oldest->frame_id);
    if (!(span > 0.0)) {
        return {};
    }
    const cv::Point2d latest = box_centre(newest->box);
    const cv::Point2d earliest = box_centre(oldest->box);
    const cv::Point2d velocity{(latest.x - earliest.x) / span, (latest.y - earliest.y) / span};
    const double speed = std::hypot(velocity.x, velocity.y);
    if (!(speed > config_.min_motion_px)) {
        return {};
    }
    const auto frames = static_cast<double>(age);
    return {velocity.x * frames, velocity.y * frames};
}

FusionDecision DetectionFusion::on_detection(const Detection& detection, long current_frame) {
    const long age = current_frame - detection.frame_id;
    if (age < 0 || age > config_.max_age_frames) {
        return {};
    }
    const bool usable = detection.box && detection.confidence >= config_.min_confidence;

    if (!locked_) {
        if (!config_.auto_lock || !usable) {
            idle_hits_ = 0;
            last_idle_box_.reset();
            return {};
        }
        if (last_idle_box_ && iou(*last_idle_box_, *detection.box) >= config_.match_iou) {
            ++idle_hits_;
        } else {
            idle_hits_ = 1;
        }
        last_idle_box_ = *detection.box;
        if (idle_hits_ >= config_.confirmations) {
            return {FusionAction::AutoLock, *detection.box};
        }
        return {};
    }

    // A missed detection is no evidence of drift: the object may just be hidden.
    if (!usable) {
        return {};
    }
    const Entry* entry = find(detection.frame_id);
    if (entry == nullptr) {
        return {};
    }
    const double overlap = iou(entry->box, *detection.box);
    if (overlap >= config_.match_iou) {
        backed_ = true;
        disagreements_ = 0;
        if (overlap < config_.refine_iou && age <= config_.refine_max_age && !history_.empty()) {
            const Entry& now = history_.back();
            const cv::Point2d shift = motion_shift(age);
            cv::Rect2d shifted = *detection.box;
            shifted.x += shift.x;
            shifted.y += shift.y;
            if (inside_refine_deadband(now.box, shifted, config_)) {
                return {};
            }
            return {FusionAction::Refine, blend_rect(now.box, shifted, config_.refine_blend)};
        }
        return {};
    }
    if (!backed_) {
        return {};  // The user tracks something the detector does not know.
    }
    if (entry->state == TrackState::Lost) {
        disagreements_ = 0;
        return {FusionAction::Reanchor, *detection.box};
    }
    if (++disagreements_ >= config_.confirmations) {
        disagreements_ = 0;
        return {FusionAction::Reanchor, *detection.box};
    }
    return {};
}

}  // namespace vtt
