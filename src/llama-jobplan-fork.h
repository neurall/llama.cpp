#pragma once
// fork: the planner for every job that GPUs can share: a pass of a prompt, a step of a picture, a group of frames, a piece of sound (user 2026-12-28: "make split and merge components
// hiding task specific logic that planner can just call no matter if text audio video image"). It knows GPUs, pieces, seconds and bytes, nothing of tokens or frames.
//   gpu_now   a GPU as the request finds it: what is left of its memory, how fast its link is
//   gpu_job   what the request has to do: equal pieces, how often it runs, how to time it on one GPU, and its ways
//   job_way   one way to do it. costs() and report() are its estimator, split() gives each GPU its part. Where it can be cut and how the parts are put together stays behind them
//   planner   times the GPUs, divides the pieces, gives a GPU without room fewer of them, compares what the ways claim and picks one. Nobody else decides
// One request at a time: the next one finds the memory that this one left. Any number of GPUs of any speed, memory and link: one that would hold up the others gets nothing.

#include "llama.h"
#include "llama-splitplan-fork.h" // dsb_target: the rule that divides
#include "llama-waypick-fork.h"   // way_pick: the rule that picks

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

struct gpu_now {
    std::string name;
    double link = 0.0; // bytes a second from RAM and to the other GPUs
    double room = 0.0; // bytes that are left for the request
};

// what its part of the job asks of one GPU
struct gpu_share {
    double compute = 0.0; // seconds of a run, with all weights there
    double crosses = 0.0; // bytes it gives to the other GPUs and gets from them in each run
    double waits   = 0.0; // seconds for what others compute first: it is free for another job then
    double weights = 0.0; // bytes it computes with
    double there   = 0.0; // of them that lie there already
    double in_ram  = 0.0; // of them that wait in RAM by decision (layer_need), whatever room there is: each run gets them
    double state   = 0.0; // bytes until the request is done
    double work    = 0.0; // bytes while it runs
    int    sends   = 1;   // how often in a run the weights without room come from RAM, 0: all have to lie there

    double sent    = 0.0; // the planner's: bytes of weights that wait in RAM, those without room beside the rest too

    double lacks(const gpu_now & g) const { return sends ? in_ram + std::max(0.0, weights - in_ram - there - (g.room - state - work)) : 0.0; }
    bool fits(const gpu_now & g) const { return state + work + (sends ? 0.0 : weights - in_ram - there) <= g.room; }
    // ahead: the next weights are sent while it computes with these
    double end(const gpu_now & g, bool ahead) const {
        const double send = sent > 0.0 ? sends * sent / g.link : 0.0, part = weights > 0.0 ? sent / weights : 0.0;
        return waits + (ahead ? compute * (1.0 - part) + std::max(compute * part, send) : compute + send) + (crosses > 0.0 ? crosses / g.link : 0.0);
    }
};

// Auto layer offload (user 2026-12-28): a layer waits in RAM when the link brings the next one in no more time than the GPU computes this one. Then two have to be there, the one that computes
// and the next one; else each layer that waits costs the difference in every run and all that have room stay. The same rule for text, pictures, video and sound
struct layer_need {
    double layer   = 0.0; // bytes of the largest layer
    int    layers  = 0;
    double outside = 0.0; // bytes of the weights of no layer, they are read once a run
    double state   = 0.0;
    double work    = 0.0; // without the places of weights on their way

    static constexpr int LEAST = 2;

    // compute: seconds of a run with all weights there
    bool offload(double compute, double link) const { return layers > LEAST && link > 0.0 && compute > 0.0 && layer / link <= compute / layers; }
    int  stay(double compute, double link) const { return offload(compute, link) ? LEAST : layers; }
    // bytes that this GPU needs for the request. The outside weights are sent too when that takes less than 1 % of a run
    double bytes(double compute, double link) const {
        const bool sent = offload(compute, link) && outside / link < 0.01 * compute;
        return stay(compute, link) * layer + (sent ? 0.0 : outside) + state + work;
    }
};

struct job_way {
    std::string name;
    double once = 0.0; // seconds before the first run, 0 when no request pays for them
    // seconds: of a run with all pieces on each GPU, 0: it can take no part. For each GPU: those seconds, the ones it needs whatever its part is, the share of the job whose weights it
    // holds and the seconds to send all of them
    std::function<std::vector<dsb_card>(const std::vector<double> & seconds)> costs;
    // to: the piece behind the last one of each GPU; the way may move a border to where it can cut. Empty: it cannot run like that
    std::function<std::vector<gpu_share>(const std::vector<double> & seconds, std::vector<int> & to)> report;
    std::function<bool(const std::vector<int> & to)> split; // each GPU takes its part. false: there is no room after all
};

struct gpu_job {
    std::string name;  // its GPUs are timed once in the life of the process
    std::string key;   // the same for requests with the same plan
    double size = 1.0; // its seconds grow with it. shortcut: in a line; time two sizes when a request far from the timed one is planned wrong
    int  pieces = 1;
    int  runs   = 1;   // in a request
    // seconds of a run with all pieces on each of these GPUs, measured at the same time where that is possible, 0: it cannot. Not set: the GPUs are as fast against each other as in a
    // job that was timed
    std::function<std::vector<double>(const std::vector<size_t> & gpus)> time;
    std::vector<job_way> ways;              // the first one asks the least of the PC: another one has to be 3 % faster
    bool share = false;                     // several GPUs as soon as they are faster at all (user 2026-12-28, for all that is not text), not from 3 % on
};

struct job_division {
    std::vector<int>       to;     // the piece behind the last one of each GPU
    std::vector<gpu_share> shares; // of each GPU
    double seconds = INFINITY;     // until the last GPU is ready with a run; INFINITY: the way cannot run here

    int pieces(size_t gpu) const { return to[gpu] - (gpu == 0 ? 0 : to[gpu - 1]); }
};

// All GPUs of a division end at the same time; one that has no room for its part gets as much as it has room for, in the end nothing, and the others take the rest
static inline job_division job_divide(const job_way & way, int pieces, const std::vector<double> & seconds, const std::vector<gpu_now> & gpus, bool ahead) {
    std::vector<int> most(gpus.size(), pieces);
    while (true) {
        std::vector<dsb_card> cards = way.costs(seconds);
        for (size_t j = 0; j < cards.size(); j++) {
            if (most[j] == 0) {
                cards[j].a = 0.0;
            } else if (most[j] < pieces) {
                cards[j].cap = std::min(cards[j].cap, most[j] / (double) pieces);
                cards[j].up  = 0.0;
            }
        }
        job_division res;
        double sum = 0.0;
        for (double share : dsb_target(cards, 1.0, 1.0 / pieces, -1)) {
            sum += share;
            res.to.push_back((int) std::lround(pieces * sum));
        }
        if (res.to.empty() || res.to.back() == 0) {
            return {};
        }
        res.shares = way.report(seconds, res.to);
        if (res.shares.size() != gpus.size()) {
            return {};
        }
        bool fits = true;
        res.seconds = 0.0;
        for (size_t j = 0; j < gpus.size(); j++) {
            const int own = res.pieces(j);
            gpu_share & s = res.shares[j];
            if (own == 0) {
                continue;
            }
            const double left = gpus[j].room - (s.sends ? 0.0 : s.weights - s.there); // for its state and its work
            if (!s.fits(gpus[j])) {
                most[j] = left > 0.0 ? std::min(std::min(most[j], own) - 1, (int) (own * left / (s.state + s.work))) : 0;
                fits    = false;
                continue;
            }
            s.sent      = s.lacks(gpus[j]);
            res.seconds = std::max(res.seconds, s.end(gpus[j], ahead));
        }
        if (fits) {
            return res;
        }
    }
}

struct job_plan {
    size_t way = 0;                 // the one that runs
    std::vector<job_division> ways; // what each of them would be; empty: only the first GPU was worth asking
    std::vector<double> seconds;    // of a run with all pieces on each GPU, 0: it cannot
    std::vector<double> room;       // that the GPUs had
    bool timed = false;             // this job, not another one
    bool ahead = false;             // the next weights are sent while a GPU computes
    int  used  = 0;                 // times it was asked for
    const job_division & taken() const { return ways[way]; }
};

class gpu_planner {
  public:
    std::function<double()> clock; // seconds

    // The plan for a request. The same one again finds the same plan as long as the GPUs have the same room left. ahead: the next weights are sent while a GPU computes.
    // waits: the request waits for the plan, then the other GPUs are timed only when that can pay
    const job_plan & plan(const gpu_job & job, const std::vector<gpu_now> & gpus, bool ahead, bool waits) {
        std::vector<double> room;
        for (const auto & g : gpus) {
            room.push_back(g.room);
        }
        job_plan & p = plans[{ job.name, job.key }];
        if (p.room == room) {
            p.used++;
            return p;
        }
        p = {};
        p.used    = 1;
        p.room    = room;
        p.timed   = (bool) job.time;
        p.ahead   = ahead;
        p.seconds = p.timed ? time(job, gpus, ahead, waits) : ratios(gpus.size());
        if (p.seconds.size() == gpus.size()) {
            std::vector<double> claims;
            for (const auto & w : job.ways) {
                p.ways.push_back(job_divide(w, job.pieces, p.seconds, gpus, ahead));
                const auto & ran = timed[job.name].ways;
                const auto m = ran.find(w.name);
                const double promised = p.ways.back().seconds;
                claims.push_back(job.runs * (m != ran.end() && !std::isinf(promised) ? std::max(promised, m->second * job.size) : promised) + w.once);
            }
            p.way = (size_t) way_pick(claims);
            if (job.share && claims.size() > 1 && !job.ways[0].split) {
                const auto best = std::min_element(claims.begin() + 1, claims.end());
                p.way = *best < claims[0] ? (size_t) (best - claims.begin()) : 0;
            }
        }
        return p;
    }
    // seconds of a run of this size with all pieces on each GPU. Only the first one: the others were not worth it
    std::vector<double> time(const gpu_job & job, const std::vector<gpu_now> & gpus, bool ahead, bool waits) {
        timing & t = timed[job.name];
        while (t.seconds.size() < gpus.size()) {
            const size_t first = t.seconds.size();
            if (first == 1 && waits && !worth_timing(job, t, gpus, ahead)) {
                break;
            }
            std::vector<size_t> next;
            for (size_t j = first; j < (first == 0 && waits ? 1 : gpus.size()); j++) {
                next.push_back(j);
            }
            const double t0 = clock();
            for (double s : job.time(next)) {
                t.seconds.push_back(s / job.size);
            }
            GGML_ASSERT(t.seconds.size() == first + next.size());
            t.took = std::max(t.took, clock() - t0);
        }
        std::vector<double> res = t.seconds;
        for (double & s : res) {
            s *= job.size;
        }
        return res;
    }
    // What a run really took this way: the next plans of the job compare that with the promises of the other ways
    void ran(const std::string & name, const std::string & way, double size, double seconds) {
        timed[name].ways[way] = seconds / size;
        forget(name);
    }
    void forget(const std::string & name) { // its plans; the times stay
        for (auto it = plans.begin(); it != plans.end();) {
            it = it->first.first == name ? plans.erase(it) : std::next(it);
        }
    }

  private:
    struct timing {
        std::vector<double> seconds; // of each GPU, for size 1
        double took = 0.0;           // to time them
        std::map<std::string, double> ways; // of a run that kept no promise, for size 1, by the name of its way
    };
    std::map<std::string, timing> timed; // by the name of the job
    std::map<std::pair<std::string, std::string>, job_plan> plans;

    // At best n equal GPUs leave 1/n of a run and nothing to send. That has to be more than timing the others, at the same time, as long as the first one took and bringing the weights to them
    static bool worth_timing(const gpu_job & job, const timing & t, const std::vector<gpu_now> & gpus, bool ahead) {
        const size_t n = gpus.size();
        std::vector<double> alone(n, 0.0);
        alone[0] = t.seconds[0] * job.size;
        double once = INFINITY;
        for (size_t i = 1; i < job.ways.size(); i++) {
            once = std::min(once, job.ways[i].once);
        }
        const double one = alone[0] > 0.0 ? job_divide(job.ways[0], job.pieces, alone, gpus, ahead).seconds : INFINITY;
        return job.runs * (one - alone[0] / n) > t.took + once;
    }
    // how fast the GPUs are against the first one, from a job that was timed on all of them; without one as fast as each other
    std::vector<double> ratios(size_t n) const {
        for (const auto & [name, t] : timed) {
            if (t.seconds.size() == n && t.seconds[0] > 0.0) {
                std::vector<double> res = t.seconds;
                for (double & s : res) {
                    s /= t.seconds[0];
                }
                return res;
            }
        }
        return std::vector<double>(n, 1.0);
    }
};

// what the ways claim and what the one that runs asks of each GPU, for the log
static inline std::string job_say(const gpu_job & job, const job_plan & plan, const std::vector<gpu_now> & gpus) {
    char buf[256];
    std::string res;
    auto say = [&](const char * f, auto... args) {
        snprintf(buf, sizeof(buf), f, args...);
        res += buf;
    };
    auto seconds = [&](double s) {
        if (std::isinf(s)) {
            say("%s", "no way");
        } else {
            plan.timed ? say("%.0f ms", 1e3 * s) : say("%.2f of the first GPU's time", s);
        }
    };
    if (plan.ways.empty()) {
        return "one GPU: " + job.name + " is over before the others are timed and loaded";
    }
    res = job.ways[plan.way].name + ";";
    for (size_t i = 0; i < job.ways.size(); i++) {
        say("%s %s ", i == 0 ? "" : ",", job.ways[i].name.c_str());
        seconds(plan.ways[i].seconds);
    }
    for (size_t j = 0; j < plan.seconds.size(); j++) {
        say("; %s with %.0f MiB left and %.1f GB/s ", gpus[j].name.c_str(), gpus[j].room / 1048576.0, gpus[j].link / 1e9);
        const auto & d = plan.taken();
        if (std::isinf(d.seconds) || d.pieces(j) == 0) {
            say("%s", "gets nothing, it needs for all ");
            seconds(plan.seconds[j] > 0.0 ? plan.seconds[j] : INFINITY);
            continue;
        }
        const auto & s = d.shares[j];
        say("gets %d of %d pieces: ", d.pieces(j), job.pieces);
        seconds(s.end(gpus[j], plan.ahead));
        say(" (all: ");
        seconds(plan.seconds[j]);
        say("), %.0f MiB of weights (%.0f sent), %.0f of state, %.0f of work", s.weights / 1048576.0, s.sends * s.sent / 1048576.0, s.state / 1048576.0, s.work / 1048576.0);
    }
    return res;
}

LLAMA_API gpu_planner & llama_gpu_planner_fork(); // the one of this process: it sees the jobs of all models (src/llama-gpu-probe-fork.cpp)
