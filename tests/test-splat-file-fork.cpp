// .ply of Gaussians to .spz: the file is unpacked here and every number read back
#undef NDEBUG
#include "splat-file-fork.h"

#include <cassert>
#include <cstdio>
#include <functional>
#include <random>

// unpacks what gzip_fork writes: blocks with codes of their own
static std::string gunzip(const std::string & in) {
    size_t at = in.at(3) == 16 ? 8 * (in.find('\0', 10) + 1) : 80; // bits; the head has 10 bytes, a text may follow
    const auto bits = [&](int n) { uint32_t v = 0; for (int i = 0; i < n; i++, at++) { v |= (uint32_t) ((uint8_t) in.at(at / 8) >> at % 8 & 1) << i; } return v; };
    const auto symbol = [&](const std::vector<uint8_t> & len) {
        int code = 0, first = 0, before = 0;
        for (int l = 1; l <= 15; l++) {
            code = code << 1 | (int) bits(1);
            const int n = (int) std::count(len.begin(), len.end(), l);
            if (code - first < n) { int k = code - first; for (size_t i = 0; i < len.size(); i++) { if (len[i] == l && k-- == 0) { return (int) i; } } }
            before += n;
            first = (first + n) << 1;
        }
        throw std::runtime_error("no such code");
    };
    static const int order[] = { 16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15 };
    std::string out;
    for (bool last = false; !last;) {
        last = bits(1);
        assert(bits(2) == 2);
        const int n_len = bits(5) + 257, n_far = bits(5) + 1, n_code = bits(4) + 4;
        std::vector<uint8_t> code(19, 0), all;
        for (int i = 0; i < n_code; i++) { code[order[i]] = (uint8_t) bits(3); }
        while ((int) all.size() < n_len + n_far) { const int s = symbol(code); assert(s < 16); all.push_back((uint8_t) s); }
        const std::vector<uint8_t> len(all.begin(), all.begin() + n_len), back(all.begin() + n_len, all.end());
        for (int s; (s = symbol(len)) != 256;) {
            if (s < 256) { out += (char) s; continue; }
            const int a = s - 257, more = a < 8 || a == 28 ? 0 : a / 4 - 1;
            int n = a == 28 ? 258 : a < 8 ? a + 3 : ((4 + a % 4) << more) + 3;
            n += bits(more);
            const int b = symbol(back), extra = b < 4 ? 0 : b / 2 - 1;
            const size_t back = (b < 4 ? b + 1 : ((2 + b % 2) << extra) + 1) + bits(extra);
            for (assert(back <= out.size()); n > 0; n--) { out += out[out.size() - back]; }
        }
    }
    uint32_t n = 0;
    std::memcpy(&n, in.data() + in.size() - 4, 4);
    assert(n == out.size() && (at + 7) / 8 + 8 == in.size());
    return out;
}

static std::string ply_of(size_t n, int n_rest, const std::function<float(size_t, const std::string &)> & value, const std::string & without = "") {
    std::vector<std::string> names = { "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2" };
    for (int i = 0; i < n_rest; i++) { names.push_back("f_rest_" + std::to_string(i)); }
    names.insert(names.end(), { "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3" });
    names.erase(std::remove(names.begin(), names.end(), without), names.end());
    std::string res = "ply\nformat binary_little_endian 1.0\ncomment made by a test\nelement vertex " + std::to_string(n) + "\nproperty uchar odd\n";
    for (const auto & name : names) { res += "property float " + name + "\n"; }
    res += "end_header\n";
    for (size_t i = 0; i < n; i++) { res += 'x'; for (const auto & name : names) { const float v = value(i, name); res.append((const char *) &v, 4); } }
    return res;
}

static bool refused(const std::string & file) { try { splats_of_ply(file); } catch (const std::invalid_argument &) { return true; } return false; }

int main() {
    { // turned upright: a place, what an axis of its own points to and its colour from each side go with it
        splats_fork s;
        s.n = 1; s.n_sh = 15;
        s.places = { 1.0f, 2.0f, 3.0f };
        s.turns  = { 0.5f, 0.1f, -0.7f, 0.5f };
        s.opacity = { 0.0f }; s.colours = { 0.0f, 0.0f, 0.0f }; s.sizes = { 0.0f, 0.0f, 0.0f };
        for (int i = 0; i < 45; i++) { s.sh.push_back(std::sin(1.7f * i)); }
        const auto old = s;
        splats_upright(s);
        assert(s.places == std::vector<float>({ 2.0f, 3.0f, 1.0f }));
        auto axis = [](const std::vector<float> & q) { // the first one
            return std::array<float, 3>{ 1.0f - 2.0f * (q[2] * q[2] + q[3] * q[3]), 2.0f * (q[1] * q[2] + q[0] * q[3]), 2.0f * (q[1] * q[3] - q[0] * q[2]) };
        };
        const auto a = axis(old.turns), b = axis(s.turns);
        assert(std::fabs(b[0] - a[1]) < 1e-5f && std::fabs(b[1] - a[2]) < 1e-5f && std::fabs(b[2] - a[0]) < 1e-5f);
        for (const auto & d : { std::array<double, 3>{ 0.6, 0.0, 0.8 }, { 0.0, -0.6, 0.8 }, { 0.36, 0.48, -0.8 }, { -0.48, 0.64, 0.6 } }) {
            const auto before = splat_waves(d[0], d[1], d[2]), after = splat_waves(d[1], d[2], d[0]);
            for (int c = 0; c < 3; c++) {
                double x = 0.0, y = 0.0;
                for (int i = 0; i < 15; i++) { x += before[i] * old.sh[3 * i + c]; y += after[i] * s.sh[3 * i + c]; }
                assert(std::fabs(x - y) < 1e-4);
            }
        }
    }
    std::mt19937 rng(1);
    for (const std::string & text : { std::string(), std::string("a"), std::string(100000, 'a'), std::string("abababababab") }) { assert(gunzip(gzip_fork(text)) == text); }
    { std::string some; for (int i = 0; i < 90000; i++) { some += (char) (rng() % 3 ? rng() % 7 : rng()); } assert(gunzip(gzip_fork(some)) == some); }

    for (const int n_rest : { 0, 9, 24, 45 }) {
        const size_t n = 300;
        std::map<std::string, std::vector<float>> given;
        const auto ply = ply_of(n, n_rest, [&](size_t, const std::string & name) {
            const float u = (float) (rng() % 20001) / 10000.0f - 1.0f; // -1 to 1
            const float v = name.size() == 1 ? 3.0f * u : name.compare(0, 6, "f_rest") == 0 ? 0.5f * u : name.compare(0, 5, "scale") == 0 ? -6.0f + u : name == "opacity" ? 4.0f * u : u;
            given[name].push_back(v);
            return v;
        });
        const auto raw = gunzip(splats_to_spz(splats_of_ply(ply)));
        const auto u8 = [&](size_t i) { return (int) (uint8_t) raw.at(i); };
        const auto u32 = [&](size_t i) { return (uint32_t) (u8(i) | u8(i + 1) << 8 | u8(i + 2) << 16) | (uint32_t) u8(i + 3) << 24; };
        const int n_sh = n_rest / 3;
        assert(u32(0) == 0x5053474e && u32(4) == 3 && u32(8) == n && u8(12) == (n_sh == 15 ? 3 : n_sh == 8 ? 2 : n_sh == 3 ? 1 : 0));
        assert(raw.size() == 16 + n * (9 + 1 + 3 + 3 + 4 + 3 * n_sh));
        const double step = std::ldexp(1.0, -u8(13));
        assert(step < std::exp(-6.0) / 4 && 3.0 / step < 8388608.0);
        for (size_t i = 0; i < n; i++) {
            size_t at = 16;
            const char * axis[] = { "x", "y", "z" };
            for (int c = 0; c < 3; c++) {
                const size_t p = at + 9 * i + 3 * c;
                assert(std::fabs(((int32_t) ((uint32_t) (u8(p) | u8(p + 1) << 8 | u8(p + 2) << 16) << 8) >> 8) * step - given[axis[c]][i]) <= 0.51 * step);
            }
            at += 9 * n;
            assert(std::fabs(u8(at + i) / 255.0 - 1.0 / (1.0 + std::exp(-given["opacity"][i]))) < 0.0021);
            at += n;
            for (int c = 0; c < 3; c++) { assert(std::fabs((u8(at + 3 * i + c) / 255.0 - 0.5) / 0.15 - given["f_dc_" + std::to_string(c)][i]) < 0.014); }
            at += 3 * n;
            for (int c = 0; c < 3; c++) { assert(std::fabs(u8(at + 3 * i + c) / 16.0 - 10.0 - given["scale_" + std::to_string(c)][i]) < 0.032); }
            at += 3 * n;
            const uint32_t turn = u32(at + 4 * i);
            double q[4], rest = 1.0;
            const int most = turn >> 30;
            for (int k = 3, shift = 0; k >= 0; k--) {
                if (k == most) { continue; }
                q[k] = (turn >> shift & 511) / 511.0 / std::sqrt(2.0) * (turn >> shift & 512 ? -1 : 1);
                rest -= q[k] * q[k];
                shift += 10;
            }
            q[most] = std::sqrt(std::max(0.0, rest));
            double dot = 0.0, len = 0.0;
            for (int k = 0; k < 4; k++) { const double g = given["rot_" + std::to_string((k + 1) % 4)][i]; dot += g * q[k]; len += g * g; }
            assert(std::fabs(dot) / std::sqrt(len) > 0.9999);
            at += 4 * n;
            for (int k = 0; k < n_sh; k++) {
                for (int c = 0; c < 3; c++) { assert(std::fabs((u8(at + 3 * (n_sh * i + k) + c) - 128) / 128.0 - given["f_rest_" + std::to_string(c * n_sh + k)][i]) < (k < 3 ? 0.036 : 0.067)); }
            }
        }
    }
    const auto one = [](size_t, const std::string &) { return 1.0f; };
    const auto good = ply_of(3, 9, one);
    assert(!refused(good) && refused(good.substr(0, good.size() - 1)) && refused("") && refused("ply\n") && refused("glTF") && refused(ply_of(3, 9, one, "opacity")) && refused(ply_of(3, 9, one, "rot_2")));
    { auto huge = good; huge.replace(huge.find("vertex 3"), 8, "vertex 9999999999999999999"); assert(refused(huge)); }
    { const auto spz = gunzip(splats_to_spz(splats_of_ply(ply_of(2, 45, [](size_t, const std::string &) { return NAN; })))); assert(spz.size() == 16 + 2 * 65); } // no crash, nothing undefined
    { const auto spz = gunzip(splats_to_spz(splats_of_ply(ply_of(0, 0, one)))); assert(spz.size() == 16); }
    { // a room seen from its middle, 1.5 above the floor: the file tells where the floor lies and how far nothing stands on it; a thing beside the middle has only its size
        const auto room = [](float aside) {
            return splats_of_ply(ply_of(40000, 0, [aside](size_t i, const std::string & what) {
                const double up = 1 - 2 * (i + 0.5) / 40000, round = i * 2.399963, flat = std::sqrt(1 - up * up);
                const double d[3] = { flat * std::cos(round), up, flat * std::sin(round) };
                double reach = std::min({ 3 / std::max(1e-9, std::fabs(d[0])), 3 / std::max(1e-9, std::fabs(d[2])), d[1] > 0 ? 2 / std::max(1e-9, d[1]) : 1.5 / std::max(1e-9, -d[1]) });
                if (reach * flat > 1 && reach * d[1] < -0.75) { reach = std::min(reach, std::max(1 / flat, 0.75 / -d[1])); } // tables all around, one away
                return (float) (what == "x" ? reach * d[0] + aside : what == "y" ? reach * d[1] : what == "z" ? reach * d[2] : 1.0);
            }));
        };
        const auto told = splats_told(room(0));
        assert(told.find("its floor at y = -1.50") != std::string::npos && told.find("y from -1.50 to 2.00") != std::string::npos);
        assert(std::fabs(std::stof(told.substr(told.find("free of things up to ") + 21)) - 1.0f) < 0.05f);
        const auto file = splats_to_spz(room(0));
        assert(spz_told(file.substr(0, 400)) == told && spz_told("").empty() && spz_told(std::string("\x1f\x8b\x08\0\0\0\0\0\0\xff..", 12)).empty());
        const auto thing = splats_told(room(4));
        assert(!thing.empty() && thing.find("floor") == std::string::npos);
    }
    std::printf("OK\n");
    return 0;
}
