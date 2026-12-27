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

// noise level of one of the 1000 levels of the training, with the shift
static double level_sigma(double level, double shift) {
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
    const double lo = std::pow(level_sigma(0.0, shift), 1.0 / rho), hi = std::pow(level_sigma(999.0, shift), 1.0 / rho);
    return std::pow(hi + way(i, n_steps) * (lo - hi), rho);
}

// evenly spaced in the logarithm of the noise level
static double schedule_exponential(int i, int n_steps, double shift) {
    const double lo = std::log(level_sigma(0.0, shift)), hi = std::log(level_sigma(999.0, shift));
    return std::exp(hi + way(i, n_steps) * (lo - hi));
}

// evenly spaced in the angle whose tangent is the noise level ("Align Your Steps", the optimum for one normal distribution)
static double schedule_kl_optimal(int i, int n_steps, double shift) {
    const double lo = std::atan(level_sigma(0.0, shift)), hi = std::atan(level_sigma(999.0, shift));
    return std::tan(hi + way(i, n_steps) * (lo - hi));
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

const std::vector<mtmd_gen_image_sampler> & mtmd_gen_image_samplers() {
    static const std::vector<mtmd_gen_image_sampler> samplers = {
        // name, function, model calls per step, adds noise, eta
        { "euler",         sample_euler,         1, false, 0.0f },
        { "euler_a",       sample_euler,         1, true,  1.0f },
        { "heun",          sample_heun,          2, false, 0.0f },
        { "dpm++2m",       sample_dpmpp_2m,      1, false, 0.0f },
        { "unipc",         sample_unipc,         1, false, 0.0f },
        { "res_multistep", sample_res_multistep, 1, true,  0.0f },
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
