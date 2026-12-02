#include "test_harness.hpp"

#include "vtt/one_euro.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

using namespace vtt;

namespace {

constexpr double kPi = 3.14159265358979323846;

double expected_alpha(double cutoff_hz, double dt) {
    const double tau = 1.0 / (2.0 * kPi * cutoff_hz);
    return 1.0 / (1.0 + tau / dt);
}

double stddev(const std::vector<double>& values) {
    const double mean = std::accumulate(values.begin(), values.end(), 0.0) /
                        static_cast<double>(values.size());
    const double variance = std::accumulate(values.begin(), values.end(), 0.0,
                                             [mean](double acc, double value) {
                                                 const double delta = value - mean;
                                                 return acc + delta * delta;
                                             }) /
                            static_cast<double>(values.size());
    return std::sqrt(variance);
}

double unit_noise(int index) {
    std::uint32_t x = static_cast<std::uint32_t>(index + 1) * 747796405U + 2891336453U;
    x = (x ^ (x >> 16U)) * 2246822519U;
    x = (x ^ (x >> 13U)) * 3266489917U;
    x ^= x >> 16U;
    const double unit = static_cast<double>(x) / static_cast<double>(0xFFFFFFFFU);
    return unit * 2.0 - 1.0;
}

}  // namespace

VTT_TEST(constant_input_stays_constant) {
    OneEuroFilter filter;
    for (int i = 0; i < 40; ++i) {
        CHECK_NEAR(filter.filter(3.5, 1.0 / 30.0), 3.5, 1e-12);
    }
}

VTT_TEST(step_converges) {
    OneEuroFilter filter;
    double output = 0.0;
    for (int i = 0; i < 5; ++i) {
        output = filter.filter(0.0, 1.0 / 30.0);
    }
    CHECK_NEAR(output, 0.0, 1e-12);
    for (int i = 0; i < 10; ++i) {
        output = filter.filter(1.0, 1.0 / 30.0);
    }
    CHECK(output > 0.2);
    CHECK(output < 1.0);
    for (int i = 0; i < 150; ++i) {
        output = filter.filter(1.0, 1.0 / 30.0);
    }
    CHECK_NEAR(output, 1.0, 1e-3);
}

VTT_TEST(beta_zero_matches_first_order_lowpass) {
    constexpr double dt = 0.05;
    constexpr double cutoff = 1.25;
    const double alpha = expected_alpha(cutoff, dt);
    const std::array<double, 6> samples{0.0, 1.0, 0.5, -0.25, 0.8, 0.8};
    OneEuroFilter filter(cutoff, 0.0, 1.0);
    double previous = 0.0;
    for (std::size_t i = 0; i < samples.size(); ++i) {
        const double output = filter.filter(samples[i], dt);
        const double expected = i == 0 ? samples[i] : alpha * samples[i] + (1.0 - alpha) * previous;
        CHECK_NEAR(output, expected, 1e-9);
        previous = output;
    }
}

VTT_TEST(default_filter_reduces_noise_at_30hz) {
    constexpr double dt = 1.0 / 30.0;
    constexpr int n = 400;
    std::vector<double> input;
    std::vector<double> output;
    input.reserve(static_cast<std::size_t>(n));
    output.reserve(static_cast<std::size_t>(n));
    OneEuroFilter filter;
    for (int i = 0; i < n; ++i) {
        const double sample = unit_noise(i);
        input.push_back(sample);
        output.push_back(filter.filter(sample, dt));
    }
    CHECK(stddev(output) < 0.4 * stddev(input));
}

VTT_TEST(fast_motion_lags_less_when_beta_is_positive) {
    constexpr double dt = 1.0 / 30.0;
    OneEuroFilter plain(1.5, 0.0, 1.0);
    OneEuroFilter adaptive(1.5, 0.02, 1.0);
    double lag_plain = 0.0;
    double lag_adaptive = 0.0;
    for (int i = 0; i < 40; ++i) {
        const double sample = static_cast<double>(i) * 200.0;
        const double slow = plain.filter(sample, dt);
        const double fast = adaptive.filter(sample, dt);
        if (i == 0) {
            continue;
        }
        lag_plain += std::abs(slow - sample);
        lag_adaptive += std::abs(fast - sample);
    }
    CHECK(lag_adaptive < lag_plain);
}

VTT_TEST(reset_lets_the_next_sample_pass_through) {
    constexpr double dt = 1.0 / 30.0;
    OneEuroFilter filter;
    CHECK_NEAR(filter.filter(1.0, dt), 1.0, 1e-12);
    const double filtered = filter.filter(0.0, dt);
    CHECK(std::abs(filtered) > 1e-6);
    filter.reset();
    CHECK_NEAR(filter.filter(4.0, dt), 4.0, 1e-12);
}

VTT_TEST(box_smoother_passes_the_first_sample_and_holds_a_constant) {
    constexpr double dt = 1.0 / 30.0;
    BoxSmoother smoother;
    const cv::Rect2d box(10, 20, 30, 40);
    const cv::Rect2d first = smoother.filter(box, dt);
    CHECK_NEAR(first.x, box.x, 1e-9);
    CHECK_NEAR(first.y, box.y, 1e-9);
    CHECK_NEAR(first.width, box.width, 1e-9);
    CHECK_NEAR(first.height, box.height, 1e-9);
    for (int i = 0; i < 20; ++i) {
        const cv::Rect2d held = smoother.filter(box, dt);
        CHECK_NEAR(held.x, box.x, 1e-9);
        CHECK_NEAR(held.width, box.width, 1e-9);
    }
    smoother.reset();
    const cv::Rect2d again = smoother.filter(cv::Rect2d(1, 2, 3, 4), dt);
    CHECK_NEAR(again.x, 1.0, 1e-9);
    CHECK_NEAR(again.y, 2.0, 1e-9);
    CHECK_NEAR(again.width, 3.0, 1e-9);
    CHECK_NEAR(again.height, 4.0, 1e-9);
}

VTT_TEST(one_euro_config_rejects_out_of_range) {
    auto rejects = [](double min_cutoff, double beta, double d_cutoff) {
        bool threw = false;
        try {
            const OneEuroFilter filter(min_cutoff, beta, d_cutoff);
            static_cast<void>(filter);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    };
    rejects(0.0, 0.02, 1.0);
    rejects(-1.0, 0.02, 1.0);
    rejects(1.5, -0.01, 1.0);
    rejects(1.5, 0.02, 0.0);
    const OneEuroFilter ok;
    CHECK_NEAR(ok.min_cutoff(), 1.5, 1e-12);
    CHECK_NEAR(ok.beta(), 0.02, 1e-12);
}

VTT_TEST_MAIN()
