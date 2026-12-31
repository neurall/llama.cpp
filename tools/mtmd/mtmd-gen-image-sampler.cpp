#include "mtmd-gen-image.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

// Schedules and samplers for flow-matching models, by the names that users of picture tools know.
// The noise level s runs from 1 to 0, x = (1 - s) * picture + s * noise, and the model gives the velocity v = noise - picture:
//   picture = x - s * v    noise = x + (1 - s) * v
// Formulas after k-diffusion (MIT) and stable-diffusion.cpp (MIT, see licenses/), other sources stand at the function.

using vec = std::vector<float>;

template <typename T, typename F>
static std::string join_names(const T & table, F name) {
    std::string res;
    for (const auto & entry : table) {
        res += std::string(res.empty() ? "" : ", ") + name(entry);
    }
    return res;
}

//
// schedules
//

static constexpr double pi = 3.14159265358979323846;

// the noise of Stable Diffusion at its 1000 levels, as a logarithm: the square roots of its betas are evenly spaced
static const std::vector<double> & sd_log_sigmas() {
    static const std::vector<double> res = [] {
        std::vector<double> v;
        const double lo = std::sqrt(0.00085), hi = std::sqrt(0.012);
        double kept = 1.0; // of the picture
        for (int i = 0; i < 1000; i++) {
            const double beta = lo + (hi - lo) * i / 999.0;
            kept *= 1.0 - beta * beta;
            v.push_back(0.5 * std::log((1.0 - kept) / kept));
        }
        return v;
    }();
    return res;
}

static double sd_log_sigma(double level) {
    const auto & v = sd_log_sigmas();
    const int i = std::min(998, std::max(0, (int) level));
    return v[i] + (level - i) * (v[i + 1] - v[i]);
}

float mtmd_gen_image_sd_sigma(int level) { return (float) std::exp(sd_log_sigmas().at(level)); }

mtmd_gen_image_sd_level mtmd_gen_image_sd_level_of(float s) {
    const auto & v = sd_log_sigmas();
    const double log_sigma = std::min(v.back(), std::max(v.front(), std::log((double) s / std::max(1e-9, 1.0 - s)))); // the network knows no more and no less noise
    const double sigma = std::exp(log_sigma);
    const int i = std::min(998, std::max(0, (int) (std::upper_bound(v.begin(), v.end(), log_sigma) - v.begin()) - 1));
    return { (float) sigma, (float) ((1.0 + sigma) / std::sqrt(sigma * sigma + 1.0)), (float) (i + (log_sigma - v[i]) / (v[i + 1] - v[i])) };
}

void mtmd_gen_image_sd_velocity(const mtmd_gen_image_sd_level & level, bool v_prediction, const std::vector<float> & x, std::vector<float> & out) {
    GGML_ASSERT(x.size() == out.size());
    const float s = level.sigma, a = 1.0f / std::sqrt(s * s + 1.0f); // x = a * picture + s * a * noise
    for (size_t i = 0; i < x.size(); i++) {
        const float noise   = v_prediction ? s * a * x[i] + a * out[i] : out[i];
        const float picture = v_prediction ? a * x[i] - s * a * out[i] : x[i] / a - s * noise;
        out[i] = noise - picture;
    }
}

// some schedules space the steps by the noise itself, which is our level only where the picture gets weaker with it
static double noise_of(double s, double shift)     { return shift == 0.0 ? s / (1.0 - s) : s; }
static double of_noise(double noise, double shift) { return shift == 0.0 ? noise / (1.0 + noise) : noise; }

// noise level of one of the 1000 levels of the training, with the shift
static double level_sigma(double level, double shift) {
    if (shift == 0.0) {
        const double sigma = std::exp(sd_log_sigma(level));
        return sigma / (1.0 + sigma);
    }
    const double t = (level + 1.0) / 1000.0;
    return shift * t / (1.0 + (shift - 1.0) * t);
}

// way through the steps: 0 at the first one, 1 at the last one before the final 0
static double way(int i, int n_steps) {
    return n_steps == 1 ? 0.0 : (double) i / (n_steps - 1);
}

// evenly spaced from the highest level to the lowest one, both are used
static double schedule_discrete(int i, int n_steps, double shift) {
    return level_sigma(999.0 * (1.0 - way(i, n_steps)), shift);
}

// evenly spaced from the highest level on, 0 would be the next one after the last step
static double schedule_simple(int i, int n_steps, double shift) {
    return level_sigma(999.0 - (int) (i * (1000.0f / n_steps)), shift);
}

// evenly spaced, the lowest level would be the next one after the last step
static double schedule_sgm_uniform(int i, int n_steps, double shift) {
    return level_sigma(999.0 * (1.0 - (double) i / n_steps), shift);
}

// evenly spaced in the 7th root of the noise level: many steps at low noise
static double schedule_karras(int i, int n_steps, double shift) {
    const double rho = 7.0;
    const double lo = std::pow(noise_of(level_sigma(0.0, shift), shift), 1.0 / rho), hi = std::pow(noise_of(level_sigma(999.0, shift), shift), 1.0 / rho);
    return of_noise(std::pow(hi + way(i, n_steps) * (lo - hi), rho), shift);
}

// evenly spaced in the logarithm of the noise level
static double schedule_exponential(int i, int n_steps, double shift) {
    const double lo = std::log(noise_of(level_sigma(0.0, shift), shift)), hi = std::log(noise_of(level_sigma(999.0, shift), shift));
    return of_noise(std::exp(hi + way(i, n_steps) * (lo - hi)), shift);
}

// evenly spaced in the angle whose tangent is the noise level ("Align Your Steps", the optimum for one normal distribution)
static double schedule_kl_optimal(int i, int n_steps, double shift) {
    const double lo = std::atan(noise_of(level_sigma(0.0, shift), shift)), hi = std::atan(noise_of(level_sigma(999.0, shift), shift));
    return of_noise(std::tan(hi + way(i, n_steps) * (lo - hi)), shift);
}

// small steps at both ends, on the curve 3 u^2 - 2 u^3
static double schedule_smoothstep(int i, int n_steps, double shift) {
    const double u = 1.0 - (double) i / n_steps;
    return level_sigma(999.0 * u * u * (3.0 - 2.0 * u), shift);
}

// small steps at both ends, on the quantiles of the beta distribution with a = b = 0.6 ("Beta Sampling is All You Need")
static double schedule_beta(int i, int n_steps, double shift) {
    // with level = sin(angle)^2 the density becomes (sin * cos)^(2 * 0.6 - 1), which has no poles
    static const std::vector<double> sums = [] {
        std::vector<double> res(4097, 0.0);
        const double step = pi / 2 / 4096;
        for (int j = 0; j < 4096; j++) {
            const double angle = (j + 0.5) * step;
            res[j + 1] = res[j] + std::pow(std::sin(angle) * std::cos(angle), 2 * 0.6 - 1.0);
        }
        return res;
    }();
    const double target = (1.0 - (double) i / n_steps) * sums.back();
    const size_t j = std::min<size_t>(std::upper_bound(sums.begin(), sums.end(), target) - sums.begin(), sums.size() - 1);
    const double angle = (j - 1 + (target - sums[j - 1]) / (sums[j] - sums[j - 1])) * pi / 2 / 4096;
    return level_sigma(999.0 * std::sin(angle) * std::sin(angle), shift);
}

// two arctangent curves that meet in the middle of the noise levels after 0.6 of the steps
static double schedule_bong_tangent(int i, int n_steps, double shift) {
    const double hi = level_sigma(999.0, shift), lo = level_sigma(0.0, shift), middle = (hi + lo) / 2;
    if (i == 0) {
        return hi;
    }
    const int    n_all = n_steps + 2;                  // the reference counts both ends twice
    const int    n_first = (int) (n_all * 0.6);        // the first curve ends where the second one begins
    const double slope = 0.2 / (n_all / 40.0);
    auto curve = [&](int k, int n, double pivot, double from, double to) {
        auto f = [&](int k) { return std::atan(-slope * (k - pivot)); };
        return n < 2 ? from : to + (from - to) * (f(k) - f(n - 1)) / (f(0) - f(n - 1));
    };
    return i < n_first - 1 ? curve(i, n_first, n_first, hi, middle) : curve(i - (n_first - 1), n_all - n_first, 0.0, middle, lo);
}

// evenly spaced on the quantiles of a normal distribution over the logarithm of the noise level, as Ideogram 4.6 was distilled: a width of 2.25, the shift is its middle
static double schedule_logit_normal(int i, int n_steps, double shift) {
    const double p = (double) i / n_steps;
    double lo = -8.0, hi = 8.0; // where so much of the distribution lies above
    for (int j = 0; j < 60; j++) {
        const double z = (lo + hi) / 2;
        (0.5 * std::erfc(z / std::sqrt(2.0)) > p ? lo : hi) = z;
    }
    return 1.0 / (1.0 + std::exp(-2.25 * lo) / (shift > 0.0 ? shift : 1.0));
}

static const std::vector<std::pair<const char *, double (*)(int, int, double)>> schedules = {
    { "discrete",     schedule_discrete     },
    { "simple",       schedule_simple       },
    { "sgm_uniform",  schedule_sgm_uniform  },
    { "karras",       schedule_karras       },
    { "exponential",  schedule_exponential  },
    { "beta",         schedule_beta         },
    { "kl_optimal",   schedule_kl_optimal   },
    { "smoothstep",   schedule_smoothstep   },
    { "bong_tangent", schedule_bong_tangent },
    { "logit_normal", schedule_logit_normal },
};

std::vector<std::string> mtmd_gen_image_schedule_names() {
    std::vector<std::string> res;
    for (const auto & s : schedules) {
        res.push_back(s.first);
    }
    return res;
}

std::vector<float> mtmd_gen_image_schedule(const std::string & name, int n_steps, float shift) {
    for (const auto & [key, sigma] : schedules) {
        if (name == key) {
            vec res;
            for (int i = 0; i < n_steps; i++) {
                res.push_back((float) sigma(i, n_steps, shift));
            }
            res.push_back(0.0f);
            return res;
        }
    }
    throw std::runtime_error("unknown scheduler '" + name + "', known are: " + join_names(schedules, [](const auto & s) { return s.first; }));
}

std::vector<float> mtmd_gen_image_own_sigmas(std::vector<float> sigmas) {
    if (!sigmas.empty() && sigmas.back() != 0.0f) {
        sigmas.push_back(0.0f);
    }
    bool ok = sigmas.size() > 1 && sigmas[0] <= 1.0f;
    for (size_t i = 0; ok && i + 1 < sigmas.size(); i++) {
        ok = sigmas[i] > sigmas[i + 1]; // false for a NaN too
    }
    if (!ok) {
        throw std::runtime_error("the noise levels must fall from at most 1 to 0");
    }
    return sigmas;
}

int mtmd_gen_image_first_step(int n_steps, float strength) {
    return n_steps - 1 - std::min((int) (n_steps * strength), n_steps - 1);
}

void mtmd_gen_image_start(std::vector<float> & x, const std::vector<float> & init, float s) {
    for (size_t i = 0; i < x.size(); i++) {
        x[i] = s * x[i] + (i < init.size() ? (1.0f - s) * init[i] : 0.0f);
    }
}

//
// samplers
//

// x = a * x + b * y
static void mix(vec & x, double a, double b, const vec & y) {
    for (size_t i = 0; i < x.size(); i++) {
        x[i] = (float) (a * x[i] + b * y[i]);
    }
}

// the picture that the model sees in x
static bool predict_picture(const mtmd_gen_image_run & run, const vec & x, double sigma, int step, vec & picture) {
    if (!run.predict(x, (float) sigma, step, picture)) {
        return false;
    }
    mix(picture, -sigma, 1.0, x);
    return true;
}

// a step to the level `next` with new noise: down to a lower level first, then x * scale + noise * up
struct ancestral_step {
    double down;
    double up    = 0.0;
    double scale = 1.0;
};

static ancestral_step ancestral(double s, double next, double eta) {
    if (next <= 0.0 || eta <= 0.0) {
        return { next };
    }
    ancestral_step res { next * (1.0 + (next / s - 1.0) * std::min(eta, 1.0)) };
    res.scale = (1.0 - next) / (1.0 - res.down);
    const double kept = std::min(res.down / next * res.scale, 1.0); // share of the old noise
    res.up = next * std::sqrt(1.0 - kept * kept);
    return res;
}

static void add_noise(vec & x, const mtmd_gen_image_run & run, double scale, double up) {
    if (up > 0.0) {
        vec noise(x.size());
        run.noise(noise);
        mix(x, scale, up, noise);
    }
}

// without noise (eta = 0) the plain Euler step, which is also the step of DDIM for a flow model
static bool sample_euler(vec & x, const mtmd_gen_image_run & run) {
    vec v;
    for (size_t i = 0; i + 1 < run.sigmas.size(); i++) {
        const auto a = ancestral(run.sigmas[i], run.sigmas[i + 1], run.eta);
        if (!run.predict(x, run.sigmas[i], (int) i, v)) {
            return false;
        }
        mix(x, 1.0, a.down - run.sigmas[i], v);
        add_noise(x, run, a.scale, a.up);
    }
    return true;
}

// the mean of the velocities at both ends of the step
static bool sample_heun(vec & x, const mtmd_gen_image_run & run) {
    vec v, v2;
    for (size_t i = 0; i + 1 < run.sigmas.size(); i++) {
        const double s = run.sigmas[i], next = run.sigmas[i + 1];
        if (!run.predict(x, run.sigmas[i], (int) i, v)) {
            return false;
        }
        if (next > 0.0) {
            vec x2 = x;
            mix(x2, 1.0, next - s, v);
            if (!run.predict(x2, run.sigmas[i + 1], (int) i, v2)) {
                return false;
            }
            mix(v, 0.5, 0.5, v2);
        }
        mix(x, 1.0, next - s, v);
    }
    return true;
}

// the picture at the middle of the step, on a line through the last two predictions over the logarithm of the noise level
static bool sample_dpmpp_2m(vec & x, const mtmd_gen_image_run & run) {
    vec picture, last;
    double h_last = 0.0;
    for (size_t i = 0; i + 1 < run.sigmas.size(); i++) {
        const double s = run.sigmas[i], next = run.sigmas[i + 1];
        if (!predict_picture(run, x, s, (int) i, picture)) {
            return false;
        }
        const double h = std::log(s / next); // infinite for the last step
        vec used = picture;
        if (i > 0 && next > 0.0) {
            mix(used, 1.0 + h / h_last / 2, -h / h_last / 2, last);
        }
        mix(x, next / s, 1.0 - next / s, used);
        last.swap(picture);
        h_last = h;
    }
    return true;
}

// "UniPC", second order, with the function B(h) = e^h - 1 ("bh2"): each prediction also corrects the step before it
static bool sample_unipc(vec & x, const mtmd_gen_image_run & run) {
    vec m, m0, m1; // the pictures seen in this step and in the two before it
    vec x_last;
    for (size_t i = 0; i + 1 < run.sigmas.size(); i++) {
        const double s = run.sigmas[i], next = run.sigmas[i + 1];
        if (!predict_picture(run, x, s, (int) i, m)) {
            return false;
        }
        if (i > 0) {
            const double prev = run.sigmas[i - 1];
            const double h = std::log(prev / s), b = std::expm1(-h);
            double w_new = 0.5, w_old = 0.0;
            if (i > 1) {
                const double r   = std::log(prev / run.sigmas[i - 2]) / h; // place of the older prediction, in steps
                const double phi = b / -h - 1.0;
                const double b1  = phi / b, b2 = 2.0 * (phi / -h - 0.5) / b;
                w_old = (b1 - b2) / (1.0 - r);
                w_new = b1 - w_old;
                w_old /= r;
            }
            x = x_last;
            mix(x, s / prev, -b * (1.0 - w_new - w_old), m0);
            mix(x, 1.0, -b * w_new, m);
            if (i > 1) {
                mix(x, 1.0, -b * w_old, m1);
            }
        }
        x_last = x;
        m1.swap(m0);
        m0.swap(m);
        const double b = next / s - 1.0;
        const double w = i > 0 && next > 0.0 ? 0.5 * std::log(s / next) / std::log(s / run.sigmas[i - 1]) : 0.0;
        mix(x, next / s, -b * (1.0 - w), m0);
        if (w != 0.0) {
            mix(x, 1.0, -b * w, m1);
        }
    }
    return true;
}

// weights of an exponential integrator over a step h of the logarithm of the noise level
static double phi1(double h) { return -std::expm1(-h) / h; }
static double phi2(double h) { return (1.0 - phi1(h)) / h; }

// "Refined Exponential Solver" with the prediction of the step before
static bool sample_res_multistep(vec & x, const mtmd_gen_image_run & run) {
    vec picture, last;
    double down_last = 0.0;
    for (size_t i = 0; i + 1 < run.sigmas.size(); i++) {
        const double s = run.sigmas[i];
        const auto   a = ancestral(s, run.sigmas[i + 1], run.eta);
        if (!predict_picture(run, x, s, (int) i, picture)) {
            return false;
        }
        double w = 0.0; // of the last prediction
        if (i > 0 && a.down > 0.0) {
            const double h = std::log(s / a.down);
            w = h * phi2(h) * h / std::log(down_last / run.sigmas[i - 1]);
        }
        mix(x, a.down / s, 1.0 - a.down / s - w, picture);
        if (w != 0.0) {
            mix(x, 1.0, w, last);
        }
        add_noise(x, run, a.scale, a.up);
        last.swap(picture);
        down_last = a.down;
    }
    return true;
}

// the velocity at the middle of the step, on the logarithm of the noise level
static bool sample_dpm2(vec & x, const mtmd_gen_image_run & run) {
    vec v;
    for (size_t i = 0; i + 1 < run.sigmas.size(); i++) {
        const double s = run.sigmas[i], next = run.sigmas[i + 1], middle = std::sqrt(s * next);
        if (!run.predict(x, run.sigmas[i], (int) i, v)) {
            return false;
        }
        if (next > 0.0) {
            vec x2 = x;
            mix(x2, 1.0, middle - s, v);
            if (!run.predict(x2, (float) middle, (int) i, v)) {
                return false;
            }
        }
        mix(x, 1.0, next - s, v);
    }
    return true;
}

// noise in units of the picture; infinite for s = 1
static double noise_ratio(double s) { return s / (1.0 - s); }

// the picture at the middle of the step, on the logarithm of the noise ratio
static bool sample_dpmpp_2s_a(vec & x, const mtmd_gen_image_run & run) {
    vec picture;
    for (size_t i = 0; i + 1 < run.sigmas.size(); i++) {
        const double s = run.sigmas[i];
        const auto   a = ancestral(s, run.sigmas[i + 1], run.eta);
        if (!predict_picture(run, x, s, (int) i, picture)) {
            return false;
        }
        if (a.down > 0.0 && s < 1.0) { // the middle of a step from pure noise is pure noise too
            const double ratio  = std::sqrt(noise_ratio(s) * noise_ratio(a.down));
            const double middle = ratio / (1.0 + ratio);
            vec x2 = x;
            mix(x2, middle / s, 1.0 - middle / s, picture);
            if (!predict_picture(run, x2, middle, (int) i, picture)) {
                return false;
            }
        }
        mix(x, a.down / s, 1.0 - a.down / s, picture);
        add_noise(x, run, a.scale, a.up);
    }
    return true;
}

// dpm++2m with means of the last two steps for uneven steps
// the weights do not add up to 1 when two steps differ, so the order is 1 there; kept as users know it
static bool sample_dpmpp_2m_v2(vec & x, const mtmd_gen_image_run & run) {
    vec picture, last;
    double h_last = 0.0;
    for (size_t i = 0; i + 1 < run.sigmas.size(); i++) {
        const double s = run.sigmas[i], next = run.sigmas[i + 1];
        if (!predict_picture(run, x, s, (int) i, picture)) {
            return false;
        }
        const double h = std::log(s / next); // infinite for the last step
        if (i == 0 || next <= 0.0) {
            mix(x, next / s, 1.0 - next / s, picture);
        } else {
            const double r = std::max(h, h_last) / std::min(h, h_last);
            vec used = picture;
            mix(used, 1.0 + 1.0 / (2.0 * r), -1.0 / (2.0 * r), last);
            mix(x, next / s, -std::expm1(-(h + h_last) / 2), used);
        }
        last.swap(picture);
        h_last = h;
    }
    return true;
}

// dpm++2s with a share of the noise replaced in both halves of the step
static bool sample_dpmpp_sde(vec & x, const mtmd_gen_image_run & run) {
    vec picture, noise, noise_half;
    for (size_t i = 0; i + 1 < run.sigmas.size(); i++) {
        const double s = run.sigmas[i], next = run.sigmas[i + 1];
        // from s to a lower level with what the model saw, `up` new noise in units of the picture
        auto step = [&](const vec & from, double to, const vec & fresh) {
            const double r = noise_ratio(to), old = r / noise_ratio(s);
            const double up   = std::min(r, run.eta * r * std::sqrt(1.0 - old * old));
            const double down = std::sqrt((r - up) * (r + up)); // not r * r - up * up: below zero by a bit when both are equal and the compiler joins the operations
            vec res = from;
            mix(res, (1.0 - to) * down / s, (1.0 - to) * (1.0 - down / noise_ratio(s)), picture);
            if (up > 0.0) {
                mix(res, 1.0, (1.0 - to) * up, fresh);
            }
            return res;
        };
        if (!predict_picture(run, x, s, (int) i, picture)) {
            return false;
        }
        if (next <= 0.0) {
            x = picture;
            continue;
        }
        if (run.eta > 0.0f) {
            noise.resize(x.size());
            run.noise(noise);
        }
        if (s < 1.0) { // the middle of a step from pure noise is pure noise too
            const double ratio  = std::sqrt(noise_ratio(s) * noise_ratio(next));
            const double middle = ratio / (1.0 + ratio);
            if (run.eta > 0.0f) {
                noise_half.resize(x.size());
                run.noise(noise_half);
            }
            if (!predict_picture(run, step(x, middle, noise_half), middle, (int) i, picture)) {
                return false;
            }
            if (run.eta > 0.0f) {
                // one path of noise: that of the whole step contains that of its first half
                const double share = (s - middle) / (s - next);
                mix(noise, std::sqrt(1.0 - share), std::sqrt(share), noise_half);
            }
        }
        x = step(x, next, noise);
    }
    return true;
}

// dpm++2m with a share of the noise replaced in each step, on the logarithm of the noise ratio
// the picture weighs 1 - next - a * (1 - s) here: with 1 - a, the weight for models without a falling share of the picture, flow models lose brightness
static bool sample_dpmpp_2m_sde(vec & x, const mtmd_gen_image_run & run) {
    vec picture, last;
    double h_last = 0.0;
    for (size_t i = 0; i + 1 < run.sigmas.size(); i++) {
        const double s = run.sigmas[i], next = run.sigmas[i + 1];
        if (!predict_picture(run, x, s, (int) i, picture)) {
            return false;
        }
        const double h = std::log(noise_ratio(s) / noise_ratio(next)); // infinite for a step from pure noise and for the last one
        const double kept = run.eta > 0.0f ? std::exp(-run.eta * h) : 1.0;
        const double a = next / s * kept, b = 1.0 - next - a * (1.0 - s);
        const double w = i > 0 && next > 0.0 ? b * h / h_last / 2 : 0.0;
        mix(x, a, b + w, picture);
        if (w != 0.0) {
            mix(x, 1.0, -w, last);
        }
        add_noise(x, run, 1.0, next * std::sqrt(1.0 - kept * kept));
        last.swap(picture);
        h_last = h;
    }
    return true;
}

// "Trajectory Consistency Distillation": to the level (1 - eta) * next without noise, then up to next with new noise
// eta = 1 is the sampler of the latent consistency models: to the picture and back. For models that were made for few steps
static bool sample_tcd(vec & x, const mtmd_gen_image_run & run) {
    vec v;
    for (size_t i = 0; i + 1 < run.sigmas.size(); i++) {
        const double s = run.sigmas[i], next = run.sigmas[i + 1];
        const double down  = next * std::max(1.0 - run.eta, 0.0);
        const double scale = (1.0 - next) / (1.0 - down);
        if (!run.predict(x, run.sigmas[i], (int) i, v)) {
            return false;
        }
        mix(x, 1.0, down - s, v);
        add_noise(x, run, scale, std::sqrt(std::max(next * next - scale * scale * down * down, 0.0)));
    }
    return true;
}

// a polynomial through the last velocities (Adams-Bashforth)
// even: with the weights for even steps, whatever the steps are
static bool sample_adams(vec & x, const mtmd_gen_image_run & run, size_t max_order, bool even) {
    static constexpr double even_weights[4][4] = {
        { 1.0 },
        { 3.0 / 2, -1.0 / 2 },
        { 23.0 / 12, -16.0 / 12, 5.0 / 12 },
        { 55.0 / 24, -59.0 / 24, 37.0 / 24, -9.0 / 24 },
    };
    std::vector<vec> v; // the newest first
    for (size_t i = 0; i + 1 < run.sigmas.size(); i++) {
        const double s = run.sigmas[i], next = run.sigmas[i + 1];
        v.insert(v.begin(), vec());
        if (!run.predict(x, run.sigmas[i], (int) i, v[0])) {
            return false;
        }
        v.resize(std::min(v.size(), max_order));
        const size_t order = !even && next <= 0.0 ? 1 : v.size(); // a polynomial reaches too far in a long last step
        for (size_t k = 0; k < order; k++) {
            double w = even_weights[order - 1][k];
            if (!even) {
                // mean over the step of the polynomial that is 1 at the k-th velocity and 0 at the others: two points of Gauss are exact up to order 4
                w = 0.0;
                for (double side : { -0.5, 0.5 }) {
                    const double at = (s + next) / 2 + side * (next - s) / std::sqrt(3.0);
                    double l = 1.0;
                    for (size_t j = 0; j < order; j++) {
                        l *= j == k ? 1.0 : (at - run.sigmas[i - j]) / ((double) run.sigmas[i - k] - run.sigmas[i - j]);
                    }
                    w += l / 2;
                }
            }
            mix(x, 1.0, w * (next - s), v[k]);
        }
    }
    return true;
}

// "PNDM" with a start of lower order
static bool sample_ipndm(vec & x, const mtmd_gen_image_run & run) {
    return sample_adams(x, run, 4, true);
}

// the same with the weights for the real steps
static bool sample_ipndm_v(vec & x, const mtmd_gen_image_run & run) {
    return sample_adams(x, run, 4, false);
}

// "DEIS" with polynomials over the time: for a flow model the time is the noise level and nothing else is left to integrate
static bool sample_deis(vec & x, const mtmd_gen_image_run & run) {
    return sample_adams(x, run, 3, false);
}

// "Refined Exponential Solver" with a second prediction at the middle of the step
static bool sample_res_2s(vec & x, const mtmd_gen_image_run & run) {
    vec picture, picture2;
    for (size_t i = 0; i + 1 < run.sigmas.size(); i++) {
        const double s = run.sigmas[i];
        const auto   a = ancestral(s, run.sigmas[i + 1], run.eta);
        if (!predict_picture(run, x, s, (int) i, picture)) {
            return false;
        }
        double w = 0.0; // of the second prediction
        if (a.down > 0.0) {
            const double h = std::log(s / a.down), middle = std::sqrt(s * a.down);
            vec x2 = x;
            mix(x2, middle / s, 1.0 - middle / s, picture);
            if (!predict_picture(run, x2, middle, (int) i, picture2)) {
                return false;
            }
            w = 2.0 * h * phi2(h);
        }
        mix(x, a.down / s, 1.0 - a.down / s - w, picture);
        if (w != 0.0) {
            mix(x, 1.0, w, picture2);
        }
        add_noise(x, run, a.scale, a.up);
    }
    return true;
}

// "ER-SDE-Solver", third stage. With r = noise ratio, the amount of noise that is replaced follows from a function phi(r) = r * g(r)
// the paper has g(r) = exp(r^0.3) + 10; here it is g(r)^eta, so 0 gives the way without noise and any eta keeps the right amount of noise
static bool sample_er_sde(vec & x, const mtmd_gen_image_run & run) {
    auto log_g = [&](double r) { return run.eta * std::log(std::exp(std::min(std::pow(r, 0.3), 700.0)) + 10.0); };
    vec picture, last, slope, slope_last;
    for (size_t i = 0; i + 1 < run.sigmas.size(); i++) {
        const double s = run.sigmas[i], next = run.sigmas[i + 1];
        if (!predict_picture(run, x, s, (int) i, picture)) {
            return false;
        }
        if (next <= 0.0) {
            x = picture;
            continue;
        }
        const double rs = noise_ratio(s), rt = noise_ratio(next); // rs is infinite at the start: nothing is left of x then, but for eta = 0
        const double kept = std::exp(log_g(rt) - log_g(rs));
        mix(x, next / s * kept, (1.0 - next) * (1.0 - rt / rs * kept), picture);

        if (i > 0) {
            // change of the picture over r, and the change of that
            const double r1 = noise_ratio(run.sigmas[i - 1]);
            slope = picture;
            mix(slope, 1.0 / (rs - r1), -1.0 / (rs - r1), last);

            // integrals of 1 / phi and (r - rs) / phi from rt to rs, on the logarithm of r
            double sum = 0.0, sum_r = 0.0;
            const int    n    = 200;
            const double width = std::log(rs / rt) / n;
            for (int p = 0; p < n; p++) {
                const double r = rt * std::exp((p + 0.5) * width);
                const double w = std::exp(log_g(rt) - log_g(r)) * width;
                sum   += w;
                sum_r += w * (r - rs);
            }
            const double dr = rt - rs;
            mix(x, 1.0, (1.0 - next) * (dr + rt * sum), slope);
            if (i > 1) {
                const double r2   = noise_ratio(run.sigmas[i - 2]);
                const double w    = (1.0 - next) * (dr * dr / 2 + rt * sum_r) / ((rs - r2) / 2);
                mix(x, 1.0, w, slope);
                mix(x, 1.0, -w, slope_last);
            }
            slope_last = slope;
        }
        add_noise(x, run, 1.0, next * std::sqrt(std::max(1.0 - kept * kept, 0.0)));
        last = picture;
    }
    return true;
}

const std::vector<mtmd_gen_image_sampler> & mtmd_gen_image_samplers() {
    static const std::vector<mtmd_gen_image_sampler> samplers = {
        // name, function, model calls per step, adds noise, eta
        { "euler",         sample_euler,         1, false, 0.0f },
        { "euler_a",       sample_euler,         1, true,  1.0f },
        { "heun",          sample_heun,          2, false, 0.0f },
        { "dpm++2m",       sample_dpmpp_2m,      1, false, 0.0f },
        { "unipc",         sample_unipc,         1, false, 0.0f },
        { "res_multistep", sample_res_multistep, 1, true,  0.0f },
        { "dpm2",          sample_dpm2,          2, false, 0.0f },
        { "dpm++2s_a",     sample_dpmpp_2s_a,    2, true,  1.0f },
        { "dpm++2mv2",     sample_dpmpp_2m_v2,   1, false, 0.0f },
        { "dpm++_sde",     sample_dpmpp_sde,     2, true,  1.0f },
        { "dpm++2m_sde",   sample_dpmpp_2m_sde,  1, true,  1.0f },
        { "lcm",           sample_tcd,           1, true,  1.0f },
        { "tcd",           sample_tcd,           1, true,  0.3f },
        { "ddim",          sample_euler,         1, true,  0.0f },
        { "ddim_trailing", sample_euler,         1, true,  0.0f },
        { "ipndm",         sample_ipndm,         1, false, 0.0f },
        { "ipndm_v",       sample_ipndm_v,       1, false, 0.0f },
        { "deis",          sample_deis,          1, false, 0.0f },
        { "er_sde",        sample_er_sde,        1, true,  1.0f },
        { "res_2s",        sample_res_2s,        2, true,  0.0f },
    };
    return samplers;
}

const mtmd_gen_image_sampler & mtmd_gen_image_sampler_get(const std::string & name) {
    for (const auto & sampler : mtmd_gen_image_samplers()) {
        if (name == sampler.name) {
            return sampler;
        }
    }
    throw std::runtime_error("unknown sampling method '" + name + "', known are: " + join_names(mtmd_gen_image_samplers(), [](const auto & s) { return s.name; }));
}
