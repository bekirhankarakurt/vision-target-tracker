#include "vtt/one_euro.hpp"

#include <cmath>
#include <stdexcept>

namespace vtt {
namespace {

double lowpass_alpha(double cutoff_hz, double dt) {
    const double tau = 1.0 / (2.0 * CV_PI * cutoff_hz);
    return 1.0 / (1.0 + tau / dt);
}

void validate_one_euro(double min_cutoff, double beta, double d_cutoff) {
    if (!std::isfinite(min_cutoff) || min_cutoff <= 0.0 || !std::isfinite(beta) || beta < 0.0 ||
        !std::isfinite(d_cutoff) || d_cutoff <= 0.0) {
        throw std::invalid_argument(
            "invalid one euro configuration: min_cutoff > 0, beta >= 0, d_cutoff > 0");
    }
}

}  // namespace

OneEuroFilter::OneEuroFilter(double min_cutoff, double beta, double d_cutoff)
    : min_cutoff_(min_cutoff), beta_(beta), d_cutoff_(d_cutoff) {
    validate_one_euro(min_cutoff_, beta_, d_cutoff_);
}

double OneEuroFilter::filter(double value, double dt) {
    if (!initialized_) {
        initialized_ = true;
        x_hat_ = value;
        dx_hat_ = 0.0;
        return value;
    }
    if (!(dt > 0.0) || !std::isfinite(dt) || !std::isfinite(value)) {
        return x_hat_;
    }
    const double dx = (value - x_hat_) / dt;
    const double alpha_d = lowpass_alpha(d_cutoff_, dt);
    dx_hat_ = alpha_d * dx + (1.0 - alpha_d) * dx_hat_;
    const double cutoff = min_cutoff_ + beta_ * std::abs(dx_hat_);
    const double alpha = lowpass_alpha(cutoff, dt);
    x_hat_ = alpha * value + (1.0 - alpha) * x_hat_;
    return x_hat_;
}

void OneEuroFilter::reset() noexcept {
    initialized_ = false;
    x_hat_ = 0.0;
    dx_hat_ = 0.0;
}

BoxSmoother::BoxSmoother(double min_cutoff, double beta, double d_cutoff)
    : x_(min_cutoff, beta, d_cutoff),
      y_(min_cutoff, beta, d_cutoff),
      w_(min_cutoff, beta, d_cutoff),
      h_(min_cutoff, beta, d_cutoff) {}

cv::Rect2d BoxSmoother::filter(const cv::Rect2d& box, double dt) {
    const double cx = x_.filter(box.x + 0.5 * box.width, dt);
    const double cy = y_.filter(box.y + 0.5 * box.height, dt);
    const double width = w_.filter(box.width, dt);
    const double height = h_.filter(box.height, dt);
    return {cx - 0.5 * width, cy - 0.5 * height, width, height};
}

void BoxSmoother::reset() noexcept {
    x_.reset();
    y_.reset();
    w_.reset();
    h_.reset();
}

}  // namespace vtt
