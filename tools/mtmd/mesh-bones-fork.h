#pragma once

#include "voxel-mesh-fork.h"

#include <nlohmann/json.hpp>

#include <functional>
#include <map>
#include <random>
#include <stdexcept>

// Bones for a mesh. A text model writes them as words: where each joint lies, behind that four words a bone which say how much it moves each point. Here: the order of these words, the search
// for good ones, the points of a mesh that the model reads, and the .glb file with bones.

//
// the words
//

struct bone_words {
    static constexpr int n_places = 256, branch = 256, begin = 257, end_of_bones = 258, no_part = 260, last_part = 262, any_class = 263, last_class = 266; // of an axis; then words by themselves
    static constexpr int skin = 267, n_skin = 32768, end = skin + n_skin, n_all = end + 1, per_bone = 4;
};

// what may come next. The first two words, the begin and the class, are given
struct bone_grammar {
    enum { FREE, SECOND, THIRD, FIRST, BEHIND, SKIN, DONE } state = FREE;
    bool bones_alone = false; // the text ends behind the bones
    bool of_parent = false; // the three places belong to the parent of a new branch
    int  n_bones = 0, n_skin = 0;

    bool may(int word) const {
        using w = bone_words;
        const bool place = word < w::n_places, part = word >= w::no_part && word <= w::last_part;
        switch (state) {
            case FREE:   return place || part || (word == w::end_of_bones && n_bones > 0);
            case BEHIND: return place || part || word == w::end_of_bones || word == w::branch;
            case SKIN:   return n_skin == n_bones * w::per_bone ? word == w::end : word >= w::skin && word < w::end;
            case DONE:   return false;
            default:     return place;
        }
    }
    std::array<int, 2> range() const { // all words that may come lie here
        return state == SKIN ? std::array<int, 2>{ bone_words::skin, bone_words::n_all } : std::array<int, 2>{ 0, bone_words::skin };
    }
    void add(int word) {
        using w = bone_words;
        if (state == SKIN) { word == w::end ? (void) (state = DONE) : (void) n_skin++; return; }
        if (state == SECOND) { state = THIRD; return; }
        if (state == THIRD) {
            if (of_parent) { of_parent = false; state = FIRST; } else { n_bones++; state = BEHIND; }
            return;
        }
        if (word < w::n_places) { state = SECOND; return; }
        if (word == w::end_of_bones) { state = bones_alone ? DONE : SKIN; return; }
        of_parent = word == w::branch;
        state     = of_parent || state == BEHIND ? FIRST : FREE;
    }
};

struct mesh_bones {
    std::vector<std::array<float, 3>> joints; // from -1 to 1
    std::vector<int>                  parents; // -1: the first one
    std::vector<std::array<int, bone_words::per_bone>> skin; // codes
};

// words: behind the first two, up to the end
inline mesh_bones bones_of_words(const std::vector<int> & words, bool bones_alone = false) {
    using w = bone_words;
    mesh_bones res;
    bone_grammar g;
    g.bones_alone = bones_alone;
    std::vector<float> places;
    int from = -1; // the parent of the next joint
    for (int word : words) {
        if (!g.may(word)) { throw std::runtime_error("the model wrote bones that cannot be read"); }
        if (g.state != bone_grammar::SKIN && word < w::n_places) { places.push_back((word + 0.5f) / w::n_places * 2.0f - 1.0f); }
        if (g.state == bone_grammar::SKIN && word != w::end) {
            if (g.n_skin % w::per_bone == 0) { res.skin.push_back({}); }
            res.skin.back()[g.n_skin % w::per_bone] = word - w::skin;
        }
        const bool parent = g.state == bone_grammar::THIRD && g.of_parent, joint = g.state == bone_grammar::THIRD && !g.of_parent;
        if (parent) { // the nearest joint so far, the later one of two
            float least = std::numeric_limits<float>::max();
            for (int i = (int) res.joints.size() - 1; i >= 0; i--) {
                float d = 0.0f;
                for (int c = 0; c < 3; c++) { d += (res.joints[i][c] - places[c]) * (res.joints[i][c] - places[c]); }
                if (d < least) { least = d; from = i; }
            }
        }
        if (joint) {
            res.joints.push_back({ places[0], places[1], places[2] });
            res.parents.push_back(from);
            from = (int) res.joints.size() - 1;
        }
        if (parent || joint) { places.clear(); }
        g.add(word);
    }
    if (g.state != bone_grammar::DONE) { throw std::runtime_error("the model did not come to an end with the bones"); }
    return res;
}

// the values of a code: five digits of base 8, each from -1 to 0.75
inline std::array<float, 5> skin_values(int code) {
    std::array<float, 5> res;
    for (float & v : res) { v = (code % 8 - 4) / 4.0f; code /= 8; }
    return res;
}

// Several texts at once: in each step the words are drawn from what all of them could go on with, by how likely the whole text is then
struct bone_search {
    struct text { std::vector<int> words; double score = 0.0; bone_grammar grammar; };
    static constexpr int   n_likely = 5;       // words that a text may go on with, at most
    static constexpr float most = 0.95f;       // or as many as have this share together
    float again = 2.0f;                        // a word that is there already counts as so many times less likely (its logarithm)
    float heat  = 1.0f;                        // above 1: less likely words come more often
    int   n_all = bone_words::n_all;           // that the text model knows

    std::vector<text> texts;
    std::vector<text> done; // the best first, the score is that of a word
    std::mt19937_64   draw;

    bone_search(int n, uint64_t seed) : texts(n), draw(seed) {}

    // logits: of each text. Gives the text that each of the next ones goes on with; its new word is its last one
    std::vector<int> step(const float * logits) {
        using w = bone_words;
        struct next { int from, word; double score, key; };
        std::vector<next> all;
        std::uniform_real_distribution<double> any(1e-300, 1.0);
        for (int i = 0; i < (int) texts.size(); i++) {
            const float * x = logits + (size_t) i * n_all;
            const double top = *std::max_element(x, x + n_all);
            double sum = 0.0;
            for (int j = 0; j < n_all; j++) { sum += std::exp(x[j] - top); }
            const double less = top + std::log(sum);
            const auto range = texts[i].grammar.range();
            std::vector<std::pair<double, int>> may;
            std::vector<bool> there(range[1] - range[0], false);
            for (int word : texts[i].words) { if (word >= range[0] && word < range[1]) { there[word - range[0]] = true; } }
            for (int j = range[0]; j < range[1]; j++) {
                if (texts[i].grammar.may(j)) { may.push_back({ (x[j] - less) * (there[j - range[0]] ? again : 1.0) / heat, j }); }
            }
            const size_t n = std::min<size_t>(n_likely, may.size());
            std::partial_sort(may.begin(), may.begin() + n, may.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            double share = 0.0, before = 0.0;
            for (size_t j = 0; j < n; j++) { share += std::exp(may[j].first - may[0].first); }
            for (size_t j = 0; j < n && (j < 2 || before < most * share); j++) {
                before += std::exp(may[j].first - may[0].first);
                const double score = texts[i].score + may[j].first;
                all.push_back({ i, may[j].second, score, score - std::log(-std::log(any(draw))) }); // the largest of these keys are a draw without putting back
            }
        }
        const size_t n = std::min(all.size(), 2 * texts.size());
        std::partial_sort(all.begin(), all.begin() + n, all.end(), [](const next & a, const next & b) { return a.key > b.key; });
        all.resize(n);
        std::stable_sort(all.begin(), all.end(), [](const next & a, const next & b) { return a.score > b.score; });
        std::vector<text> to;
        std::vector<int>  from;
        for (const auto & a : all) {
            text t = texts[a.from];
            t.words.push_back(a.word);
            t.score = a.score;
            t.grammar.add(a.word);
            if (t.grammar.state == bone_grammar::DONE) {
                t.score /= t.words.size();
                done.insert(std::upper_bound(done.begin(), done.end(), t, [](const text & l, const text & r) { return l.score > r.score; }), std::move(t));
            } else if (to.size() < texts.size()) {
                to.push_back(std::move(t));
                from.push_back(a.from);
            }
        }
        if (done.size() > texts.size()) { done.resize(texts.size()); }
        n_most = texts.size();
        texts  = std::move(to);
        return from;
    }
    bool over() const { // no text can become better than those that are done
        return texts.empty() || (done.size() >= n_most && done.back().score >= texts[0].score / texts[0].words.size());
    }

private:
    size_t n_most = SIZE_MAX;
};

//
// the points of a mesh
//

struct mesh_points { std::vector<std::array<float, 3>> at, normals; };

inline mesh_points points_on_mesh(const voxel_mesh & mesh, size_t n, uint64_t seed) { // as many on a triangle as it is large
    std::vector<double> until;
    std::vector<std::array<float, 3>> normals;
    double sum = 0.0;
    for (const auto & f : mesh.faces) {
        const auto & a = mesh.vertices[f[0]], & b = mesh.vertices[f[1]], & c = mesh.vertices[f[2]];
        const float u[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] }, v[3] = { c[0] - a[0], c[1] - a[1], c[2] - a[2] };
        std::array<float, 3> x = { u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0] };
        const float len = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
        for (float & y : x) { y /= std::max(len, 1e-30f); }
        normals.push_back(x);
        until.push_back(sum += len);
    }
    mesh_points res;
    if (!(sum > 0.0)) { return res; }
    std::mt19937_64 draw(seed);
    std::uniform_real_distribution<double> any(0.0, 1.0);
    for (size_t i = 0; i < n; i++) {
        const size_t j = std::min<size_t>(std::upper_bound(until.begin(), until.end(), any(draw) * sum) - until.begin(), until.size() - 1);
        float s = (float) any(draw), t = (float) any(draw);
        if (s + t > 1.0f) { s = 1.0f - s; t = 1.0f - t; }
        const auto & f = mesh.faces[j];
        std::array<float, 3> p;
        for (int c = 0; c < 3; c++) { p[c] = mesh.vertices[f[0]][c] * (1.0f - s - t) + mesh.vertices[f[1]][c] * s + mesh.vertices[f[2]][c] * t; }
        res.at.push_back(p);
        res.normals.push_back(normals[j]);
    }
    return res;
}

// n points that lie far from each other, out of four times as many of them
inline mesh_points points_apart(const mesh_points & p, size_t n, uint64_t seed) {
    std::vector<uint32_t> of(p.at.size());
    for (size_t i = 0; i < of.size(); i++) { of[i] = (uint32_t) i; }
    std::mt19937_64 draw(seed);
    const size_t m = std::min(4 * n, of.size());
    for (size_t i = 0; i < m; i++) { std::swap(of[i], of[i + draw() % (of.size() - i)]); }
    std::vector<float> far_off(m, std::numeric_limits<float>::max());
    mesh_points res;
    for (size_t now = 0; res.at.size() < std::min(n, m); ) {
        const auto a = p.at[of[now]];
        res.at.push_back(a);
        res.normals.push_back(p.normals[of[now]]);
        for (size_t i = 0; i < m; i++) {
            const auto & b = p.at[of[i]];
            far_off[i] = std::min(far_off[i], (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
        }
        now = std::max_element(far_off.begin(), far_off.end()) - far_off.begin();
    }
    return res;
}

// 54 values a point: its place, sines and cosines of eight speeds for each axis, its normal. with_phases: the waves that the network for the skin learned, each with a slow one added
inline std::vector<float> point_waves(const std::vector<std::array<float, 3>> & at, const std::vector<std::array<float, 3>> & normals, bool with_phases) {
    static constexpr int n_speeds = 8, n_values = 54;
    static constexpr double pi = 3.14159265358979323846;
    std::vector<float> res(at.size() * n_values);
    voxel_threads(at.size(), [&](size_t from, size_t to) {
        for (size_t i = from; i < to; i++) {
            float * row = &res[i * n_values];
            for (int c = 0; c < 3; c++) {
                row[c]      = at[i][c];
                row[51 + c] = normals[i][c];
                for (int j = 0; j < n_speeds; j++) {
                    const double x = at[i][c] * (double) (1 << j) * (with_phases ? pi : 1.0);
                    double s = std::sin(x), k = std::cos(x);
                    if (with_phases) {
                        const double part = (j + 1.0) / n_speeds, y = at[i][c] * pi * 0.5 + 2.0 * pi * (std::pow((double) n_speeds, 1.0 - part) + part);
                        s += std::sin(y);
                        k += std::cos(y);
                    }
                    row[3 + c * n_speeds + j]                = (float) s;
                    row[3 + (3 + c) * n_speeds + j] = (float) k;
                }
            }
        }
    });
    return res;
}

//
// .glb files
//

struct glb_file {
    using json = nlohmann::json;
    struct piece { size_t node, mesh, primitive, first, n; }; // where the vertices of a part of a mesh lie among all
    json                about;
    std::string         bin;
    voxel_mesh          mesh; // all parts, as they stand in the scene, the third side is up
    std::vector<piece>  pieces;

    explicit glb_file(const std::string & path) {
        std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
        uint32_t head[5] = {}, second[2] = {};
        f.read((char *) head, sizeof(head));
        if (!f || head[0] != 0x46546C67u || head[1] != 2 || head[4] != 0x4E4F534Au || head[3] > head[2]) { throw std::runtime_error("this is not a .glb file: " + path); }
        std::string text(head[3], ' ');
        f.read(&text[0], text.size());
        about = json::parse(text, nullptr, false);
        f.read((char *) second, sizeof(second));
        if (!f || about.is_discarded() || !about.is_object() || second[1] != 0x004E4942u || second[0] > head[2]) { throw std::runtime_error("the .glb file is damaged: " + path); }
        bin.resize(second[0]);
        f.read(&bin[0], bin.size());
        if (!f) { throw std::runtime_error("the .glb file is cut off: " + path); }
        try {
            const auto & scene = about.at("scenes").at(about.value("scene", 0));
            const turn none = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
            for (const auto & n : scene.at("nodes")) { walk(n.get<size_t>(), none, 0); }
        } catch (const json::exception & e) { throw std::runtime_error(std::string("the .glb file cannot be read: ") + e.what()); }
        if (mesh.faces.empty()) { throw std::runtime_error("the .glb file holds no triangles: " + path); }
    }

    // for who writes a page with it: how large it is, where it stands, what it can do
    std::string told() const {
        std::array<float, 3> least = { 1e30f, 1e30f, 1e30f }, most = { -1e30f, -1e30f, -1e30f };
        for (const auto & v : mesh.vertices) { const auto g = glb_axes(v); for (int c = 0; c < 3; c++) { least[c] = std::min(least[c], g[c]); most[c] = std::max(most[c], g[c]); } }
        char text[200];
        std::snprintf(text, sizeof(text), "%.2f wide, %.2f high, %.2f deep, its lowest point at y = %.2f, its front looks along +z", most[0] - least[0], most[1] - least[1], most[2] - least[2], least[1]);
        std::string res = text;
        const auto all = about.value("animations", json::array());
        for (size_t i = 0; i < all.size(); i++) {
            float seconds = 0;
            for (const auto & s : all[i].value("samplers", json::array())) { seconds = std::max(seconds, about.at("accessors").at(s.at("input").get<size_t>()).value("max", std::vector<float>{ 0 }).at(0)); }
            std::snprintf(text, sizeof(text), " %.1f s", seconds);
            res += (i ? ", '" : ", motions: '") + all[i].value("name", "") + "'" + text;
        }
        return res;
    }

    // joints: where the file has them, as in mesh. skin: the weight of each bone for each vertex, bone by bone
    bool write(const std::string & path, const std::vector<std::array<float, 3>> & joints, const std::vector<int> & parents, const std::vector<std::vector<float>> & skin) const {
        return write_changed(path, [&](json & out, const adder & add) {
            const size_t first = out["nodes"].size();
            std::vector<size_t> bones;
            for (size_t i = 0; i < joints.size(); i++) {
                const auto g = glb_axes(joints[i]);
                const auto p = parents[i] >= 0 ? glb_axes(joints[parents[i]]) : std::array<float, 3>{ 0, 0, 0 };
                out["nodes"].push_back({ { "name", "bone_" + std::to_string(i) }, { "translation", { g[0] - p[0], g[1] - p[1], g[2] - p[2] } } });
                bones.push_back(first + i);
                if (parents[i] >= 0) { out["nodes"][first + parents[i]]["children"].push_back(first + i); }
                else { out["scenes"][out.value("scene", 0)]["nodes"].push_back(first + i); }
            }
            std::map<size_t, size_t> meshes; // of a node: its own copy, for a mesh may stand in several places
            for (size_t k = 0; k < pieces.size(); k++) {
                const auto & p = pieces[k];
                if (!meshes.count(p.node)) {
                    std::vector<float> back; // from where the mesh stands to each bone
                    for (const auto & joint : joints) {
                        turn t = stands.at(p.node);
                        const auto g = glb_axes(joint);
                        for (int c = 0; c < 3; c++) { t[12 + c] -= g[c]; }
                        back.insert(back.end(), t.begin(), t.end());
                    }
                    const size_t i_back = add(back.data(), back.size() * sizeof(float), 5126, "MAT4", joints.size());
                    out["skins"].push_back({ { "joints", bones }, { "inverseBindMatrices", i_back }, { "skeleton", first } });
                    const json copy = out["meshes"][p.mesh];
                    out["meshes"].push_back(copy);
                    meshes[p.node] = out["meshes"].size() - 1;
                    out["nodes"][p.node]["mesh"] = out["meshes"].size() - 1;
                    out["nodes"][p.node]["skin"] = out["skins"].size() - 1;
                }
                std::vector<std::array<uint16_t, 4>> of(p.n);
                std::vector<std::array<float, 4>>    weights(p.n);
                for (size_t i = 0; i < p.n; i++) {
                    of[i] = {}; weights[i] = {};
                    for (size_t b = 0; b < skin.size(); b++) { // the four largest
                        float    w = skin[b][p.first + i];
                        uint16_t j = (uint16_t) b;
                        for (int c = 0; c < 4; c++) { if (w > weights[i][c]) { std::swap(w, weights[i][c]); std::swap(j, of[i][c]); } }
                    }
                    const float sum = weights[i][0] + weights[i][1] + weights[i][2] + weights[i][3];
                    if (!(sum > 1e-8f)) { weights[i] = { 1, 0, 0, 0 }; of[i] = {}; continue; }
                    for (int c = 0; c < 4; c++) { weights[i][c] /= sum; if (weights[i][c] == 0.0f) { of[i][c] = 0; } }
                }
                const size_t i_of = add(of.data(), of.size() * sizeof(of[0]), 5123, "VEC4", p.n), i_weights = add(weights.data(), weights.size() * sizeof(weights[0]), 5126, "VEC4", p.n);
                auto & has = out["meshes"][meshes[p.node]]["primitives"][p.primitive]["attributes"];
                has["JOINTS_0"]  = i_of;
                has["WEIGHTS_0"] = i_weights;
            }
        });
    }

    // the file with more in it: change() gets what the file says of itself, and a function that adds numbers and gives their place among the "accessors"
    using adder = std::function<size_t(const void * data, size_t size, int type, const char * shape, size_t n)>;
    bool write_changed(const std::string & path, const std::function<void(json & out, const adder & add)> & change) const {
        json out = about;
        std::string to = bin;
        change(out, [&](const void * data, size_t size, int type, const char * shape, size_t n) {
            to.resize((to.size() + 3) / 4 * 4, '\0');
            out["bufferViews"].push_back({ { "buffer", 0 }, { "byteOffset", to.size() }, { "byteLength", size } });
            to.append((const char *) data, size);
            out["accessors"].push_back({ { "bufferView", out["bufferViews"].size() - 1 }, { "componentType", type }, { "count", n }, { "type", shape } });
            return out["accessors"].size() - 1;
        });
        to.resize((to.size() + 3) / 4 * 4, '\0');
        out["buffers"][0]["byteLength"] = to.size();
        std::string text = out.dump();
        text.resize((text.size() + 3) / 4 * 4, ' ');
        if (to.size() + text.size() + 28 > UINT32_MAX) { return false; }
        const uint32_t head[5] = { 0x46546C67u, 2, (uint32_t) (28 + text.size() + to.size()), (uint32_t) text.size(), 0x4E4F534Au }, second[2] = { (uint32_t) to.size(), 0x004E4942u };
        std::ofstream f(std::filesystem::u8path(path), std::ios::binary);
        f.write((const char *) head, sizeof(head));
        f.write(text.data(), (std::streamsize) text.size());
        f.write((const char *) second, sizeof(second));
        f.write(to.data(), (std::streamsize) to.size());
        f.close();
        return f.good();
    }

    using turn = std::array<float, 16>; // column by column
    std::map<size_t, turn> stands; // of each node with a mesh

    static std::array<float, 3> glb_axes(const std::array<float, 3> & v) { return { v[0], v[2], -v[1] }; } // in the file the second side is up

    struct values { const char * at; size_t step, n; int type; };
    values values_of(size_t i, const char * shape) const {
        const auto & a = about.at("accessors").at(i);
        if (a.contains("sparse") || !a.contains("bufferView") || a.at("type") != shape) { throw std::runtime_error("the .glb file keeps its triangles in a way that is not supported"); }
        const auto & view = about.at("bufferViews").at(a.at("bufferView").get<size_t>());
        const int type = a.at("componentType");
        const size_t size = (type == 5126 || type == 5125 ? 4 : type == 5123 || type == 5122 ? 2 : 1) * (std::string(shape) == "VEC3" ? 3 : std::string(shape) == "VEC4" ? 4 : std::string(shape) == "MAT4" ? 16 : 1);
        const size_t from = view.value("byteOffset", (size_t) 0) + a.value("byteOffset", (size_t) 0), step = view.value("byteStride", size), n = a.at("count");
        if (view.value("buffer", 0) != 0 || step < size || from > bin.size() || n == 0 || n > UINT32_MAX || (n - 1) > (bin.size() - from) / step || (n - 1) * step + size > bin.size() - from) {
            throw std::runtime_error("the .glb file points outside of itself");
        }
        return { bin.data() + from, step, n, type };
    }

private:
    void walk(size_t i, const turn & above, int deep) {
        const auto & node = about.at("nodes").at(i);
        if (deep > 256) { throw std::runtime_error("the parts of the .glb file hold each other"); }
        turn own = { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1 };
        if (node.contains("matrix")) { own = node.at("matrix").get<turn>(); }
        else {
            const auto t = node.value("translation", std::array<float, 3>{ 0, 0, 0 }), s = node.value("scale", std::array<float, 3>{ 1, 1, 1 });
            const auto q = node.value("rotation", std::array<float, 4>{ 0, 0, 0, 1 });
            const float x = q[0], y = q[1], z = q[2], w = q[3];
            own = { (1 - 2 * (y * y + z * z)) * s[0], 2 * (x * y + z * w) * s[0], 2 * (x * z - y * w) * s[0], 0, 2 * (x * y - z * w) * s[1], (1 - 2 * (x * x + z * z)) * s[1], 2 * (y * z + x * w) * s[1], 0,
                2 * (x * z + y * w) * s[2], 2 * (y * z - x * w) * s[2], (1 - 2 * (x * x + y * y)) * s[2], 0, t[0], t[1], t[2], 1 };
        }
        turn all = {};
        for (int c = 0; c < 4; c++) { for (int r = 0; r < 4; r++) { for (int k = 0; k < 4; k++) { all[4 * c + r] += above[4 * k + r] * own[4 * c + k]; } } }
        if (node.contains("mesh")) {
            stands[i] = all;
            const size_t m = node.at("mesh");
            const auto & parts = about.at("meshes").at(m).at("primitives");
            for (size_t j = 0; j < parts.size(); j++) {
                if (parts[j].value("mode", 4) != 4) { continue; }
                const auto at = values_of(parts[j].at("attributes").at("POSITION"), "VEC3");
                if (at.type != 5126) { throw std::runtime_error("the .glb file keeps its corners in a way that is not supported"); }
                const size_t first = mesh.vertices.size();
                pieces.push_back({ i, m, j, first, at.n });
                for (size_t v = 0; v < at.n; v++) {
                    float p[3], g[3];
                    std::memcpy(p, at.at + v * at.step, sizeof(p));
                    for (int r = 0; r < 3; r++) { g[r] = all[r] * p[0] + all[4 + r] * p[1] + all[8 + r] * p[2] + all[12 + r]; }
                    mesh.vertices.push_back({ g[0], -g[2], g[1] });
                }
                std::vector<uint32_t> index;
                if (parts[j].contains("indices")) {
                    const auto from = values_of(parts[j].at("indices"), "SCALAR");
                    for (size_t v = 0; v < from.n; v++) {
                        const char * p = from.at + v * from.step;
                        uint32_t a = 0;
                        std::memcpy(&a, p, from.type == 5125 ? 4 : from.type == 5123 ? 2 : 1);
                        if (a >= at.n) { throw std::runtime_error("the .glb file points outside of itself"); }
                        index.push_back(a);
                    }
                } else { for (size_t v = 0; v < at.n; v++) { index.push_back((uint32_t) v); } }
                for (size_t v = 0; v + 2 < index.size(); v += 3) { mesh.faces.push_back({ (uint32_t) first + index[v], (uint32_t) first + index[v + 1], (uint32_t) first + index[v + 2] }); }
            }
        }
        for (const auto & c : node.value("children", nlohmann::json::array())) { walk(c.get<size_t>(), all, deep + 1); }
    }
};
