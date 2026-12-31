#pragma once

// Writes gzip files: matches of 4 bytes and more in the last 32 KiB, and the codes of each block made for what the block holds.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <queue>
#include <string>
#include <vector>

// the length of the code of each symbol, none longer than most; 0: the symbol does not occur
inline std::vector<uint8_t> gzip_lengths(std::vector<uint32_t> often, int most) {
    const size_t n = often.size();
    for (size_t i = 0; i < n && std::count(often.begin(), often.end(), 0u) > (long) n - 2; i++) { often[i] = std::max(often[i], 1u); } // a code of one symbol alone is not allowed everywhere
    for (;;) {
        std::vector<int> above(2 * n, -1);
        using entry = std::pair<uint64_t, int>;
        std::priority_queue<entry, std::vector<entry>, std::greater<entry>> open;
        for (size_t i = 0; i < n; i++) { if (often[i]) { open.push({ often[i], (int) i }); } }
        int next = (int) n;
        while (open.size() > 1) {
            const auto a = open.top(); open.pop();
            const auto b = open.top(); open.pop();
            above[a.second] = above[b.second] = next;
            open.push({ a.first + b.first, next++ });
        }
        std::vector<uint8_t> res(n, 0);
        int longest = 0;
        for (size_t i = 0; i < n; i++) {
            int len = 0;
            if (often[i]) { for (int k = (int) i; above[k] >= 0; k = above[k]) { len++; } }
            res[i] = (uint8_t) len;
            longest = std::max(longest, len);
        }
        if (longest <= most) { return res; }
        for (auto & v : often) { v = v ? v / 2 + 1 : 0; } // flatter, until all fit
    }
}

inline std::string gzip_fork(const std::string & in) {
    static const auto crc_of = [] {
        std::vector<uint32_t> t(256);
        for (uint32_t i = 0; i < 256; i++) { t[i] = i; for (int k = 0; k < 8; k++) { t[i] = t[i] & 1 ? 0xedb88320u ^ t[i] >> 1 : t[i] >> 1; } }
        return t;
    }();
    static constexpr int LEN_FROM[] = { 3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258 }, LEN_MORE[] = { 0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0 };
    static constexpr int FAR_FROM[] = { 1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577 }, FAR_MORE[] = { 0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13 };
    static constexpr int ORDER[] = { 16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15 };

    std::string out("\x1f\x8b\x08\0\0\0\0\0\0\xff", 10);
    uint64_t held = 0;
    int n_held = 0;
    const auto put = [&](uint32_t v, int n) { held |= (uint64_t) v << n_held; for (n_held += n; n_held >= 8; n_held -= 8) { out += (char) held; held >>= 8; } };
    const auto codes = [](const std::vector<uint8_t> & len) { // the first bit of a code is written first
        std::vector<uint32_t> res(len.size(), 0);
        uint32_t code = 0;
        for (int l = 1; l <= 15; l++) {
            for (size_t i = 0; i < len.size(); i++) {
                if (len[i] != l) { continue; }
                for (int b = 0; b < l; b++) { res[i] |= (code >> b & 1) << (l - 1 - b); }
                code++;
            }
            code <<= 1;
        }
        return res;
    };
    const auto step = [](const int * from, int n, int v) { return (int) (std::upper_bound(from, from + n, v) - from) - 1; };

    struct piece { uint16_t len, back; }; // back 0: len is a byte
    std::vector<piece> some;
    const auto block = [&](bool last) {
        std::vector<uint32_t> often(286, 0), often_far(30, 0);
        often[256] = 1;
        for (const auto & p : some) {
            if (!p.back) { often[p.len]++; continue; }
            often[257 + step(LEN_FROM, 29, p.len)]++;
            often_far[step(FAR_FROM, 30, p.back)]++;
        }
        const auto len = gzip_lengths(often, 15), len_far = gzip_lengths(often_far, 15);
        std::vector<uint32_t> often_len(19, 0);
        for (const auto & all : { len, len_far }) { for (const uint8_t l : all) { often_len[l]++; } }
        const auto len_len = gzip_lengths(often_len, 7);
        const auto code = codes(len), code_far = codes(len_far), code_len = codes(len_len);
        put(last, 1); put(2, 2); put(286 - 257, 5); put(30 - 1, 5); put(19 - 4, 4);
        for (const int i : ORDER) { put(len_len[i], 3); }
        for (const auto & all : { len, len_far }) { for (const uint8_t l : all) { put(code_len[l], len_len[l]); } }
        for (const auto & p : some) {
            if (!p.back) { put(code[p.len], len[p.len]); continue; }
            const int a = step(LEN_FROM, 29, p.len), b = step(FAR_FROM, 30, p.back);
            put(code[257 + a], len[257 + a]); put(p.len - LEN_FROM[a], LEN_MORE[a]);
            put(code_far[b], len_far[b]);     put(p.back - FAR_FROM[b], FAR_MORE[b]);
        }
        put(code[256], len[256]);
        some.clear();
    };
    std::vector<int64_t> seen(1 << 15, -1);
    const size_t n = in.size();
    for (size_t i = 0; i < n;) {
        size_t len = 0;
        int64_t at = -1;
        if (i + 4 <= n) {
            uint32_t v;
            std::memcpy(&v, in.data() + i, 4);
            auto & slot = seen[v * 2654435761u >> 17];
            at = slot;
            slot = (int64_t) i;
            if (at >= 0 && i - at <= 32768) { while (len < 258 && i + len < n && in[at + len] == in[i + len]) { len++; } }
        }
        if (len >= 4) { some.push_back({ (uint16_t) len, (uint16_t) (i - at) }); i += len; } else { some.push_back({ (uint8_t) in[i], 0 }); i++; }
        if (some.size() == 65536) { block(false); }
    }
    block(true);
    put(0, 7);
    uint32_t crc = 0xffffffffu;
    for (const char c : in) { crc = crc_of[(crc ^ (uint8_t) c) & 255] ^ crc >> 8; }
    for (const uint32_t v : { ~crc, (uint32_t) n }) { for (int b = 0; b < 32; b += 8) { out += (char) (v >> b); } }
    return out;
}
