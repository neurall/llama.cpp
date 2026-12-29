#pragma once
// fork: what a resting model draft has not read yet (common/spec-joint-fork.h). While several users answer without the draft it does not follow the main model: a call of its own
// every round cost 4.4 ms of 12.6 (Qwen3.6 35B, two users, 2026-12-29). Each user's last `most` rows wait here; they go into the draft in one call when it is wanted again,
// and before the user's text is saved, copied, shifted or dropped. A row is a token with the main model's state of the row before it.
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

struct spec_rest_fork {
    struct row  { int32_t id; int32_t pos; std::vector<float> h; };
    // cut: older rows were let go, so the draft's memory of this user ends before the rows kept: it is emptied first, a memory with a gap refuses every call
    struct user { std::deque<row> rows; bool cut = false; };
    std::vector<user> users;
    size_t most = 512;

    // the main model reads user u from pos on: rows kept from there are of guesses it refused, or of a text that is gone
    void from(size_t u, int32_t pos) {
        if (u >= users.size()) { return; }
        auto & r = users[u].rows;
        while (!r.empty() && r.back().pos >= pos) { r.pop_back(); }
    }
    void add(size_t u, int32_t id, int32_t pos, const float * h, size_t n_embd) {
        if (u >= users.size()) { users.resize(u + 1); }
        auto & x = users[u];
        x.rows.push_back({ id, pos, std::vector<float>(h, h + n_embd) });
        if (x.rows.size() > most) { x.rows.pop_front(); x.cut = true; }
    }
    // the main model refused the last n rows of user u
    void refused(size_t u, int n) {
        if (u >= users.size()) { return; }
        for (auto & r = users[u].rows; n > 0 && !r.empty(); --n) { r.pop_back(); }
    }
    bool any() const {
        for (const auto & x : users) { if (x.cut || !x.rows.empty()) { return true; } }
        return false;
    }
    // every user's rows go to read(user, rows, empty_first); then nothing waits. false: a read failed
    template <class F> bool out(F && read) {
        bool ok = true;
        for (size_t u = 0; u < users.size(); ++u) {
            auto & x = users[u];
            if (x.cut || !x.rows.empty()) { ok = read(u, x.rows, x.cut) && ok; }
            x = {};
        }
        return ok;
    }
};
