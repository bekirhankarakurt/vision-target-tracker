/// @file one_euro.hpp
/// @brief One Euro filter (Casiez et al., CHI 2012) for a scalar and for a box.
#pragma once

#include <opencv2/core.hpp>

namespace vtt {

/// Adaptive first-order low-pass. Speed raises the cutoff through @p beta.
///
/// @p beta is in 1/px when the signal is a pixel coordinate, as in the paper.
/// The first sample after construction or reset() is returned unchanged.
/// A non-positive @p dt after the first sample repeats the previous output.
class OneEuroFilter {
public:
    explicit OneEuroFilter(double min_cutoff = 1.5, double beta = 0.02, double d_cutoff = 1.0);

    [[nodiscard]] double filter(double value, double dt);
    void reset() noexcept;

    [[nodiscard]] double min_cutoff() const noexcept { return min_cutoff_; }
    [[nodiscard]] double beta() const noexcept { return beta_; }
    [[nodiscard]] double d_cutoff() const noexcept { return d_cutoff_; }

private:
    double min_cutoff_;
    double beta_;
    double d_cutoff_;
    bool initialized_ = false;
    double x_hat_ = 0.0;
    double dx_hat_ = 0.0;
};

/// One Euro filter on a box: centre x, centre y, width, and height, each on its own filter.
class BoxSmoother {
public:
    explicit BoxSmoother(double min_cutoff = 1.5, double beta = 0.02, double d_cutoff = 1.0);

    [[nodiscard]] cv::Rect2d filter(const cv::Rect2d& box, double dt);
    void reset() noexcept;

private:
    OneEuroFilter x_;
    OneEuroFilter y_;
    OneEuroFilter w_;
    OneEuroFilter h_;
};

}  // namespace vtt
