// inpainting: which pixels are drawn anew and which come back exactly
#include "mtmd-picture-mask.h"
#undef NDEBUG
#include <cassert>
#include <cstdlib>

int main() {
    const int w = 256, h = 192;
    const auto at = [&](const picture_mask & m, int x, int y) { return m[(size_t) y * w + x] != 0; };
    auto m = picture_mask_box("64,32,128,96", w, h);
    assert(at(m, 64, 32) && at(m, 127, 95) && !at(m, 63, 32) && !at(m, 128, 95));
    assert(picture_mask_box("25%,0,50%,50%", w, h) == picture_mask_box("64,0,128,96", w, h));
    for (const char * no : { "auto", "1,2,3", "9,9,5,5", "1,2,3,4,5", "a.png", "-1,0,5,5", "300,0,400,9" }) { assert(picture_mask_box(no, w, h).empty()); }
    const auto cells = picture_mask_cells(m, w, h, 16); // 4..7 x 2..5, one more on each side
    assert(cells[1 * 16 + 3] && cells[6 * 16 + 8] && !cells[0 * 16 + 3] && !cells[6 * 16 + 9]);
    const auto d = picture_mask_distance(m, w, h);
    assert(d[40 * w + 70] == 0 && d[40 * w + 60] == 4 && d[100 * w + 100] == 5);

    // an edit: a square of another colour, all colours shifted and a little noise
    std::srand(1);
    std::vector<unsigned char> before((size_t) w * h * 3), after((size_t) w * h * 4, 255);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            const size_t i = (size_t) y * w + x;
            const bool in = x >= 80 && x < 144 && y >= 48 && y < 112;
            const int v[3] = { 40 + x / 2, 60 + y / 2, 90 + (x + y) / 4 }, anew[3] = { 20, 170, 40 };
            for (int c = 0; c < 3; c++) {
                before[i * 3 + c] = (unsigned char) v[c];
                after[i * 4 + c]  = (unsigned char) ((in ? anew[c] : v[c]) * 1.15 - 6 + std::rand() % 5 - 2);
            }
        }
    }
    auto shifted = after;
    m = picture_mask_changed(after.data(), before.data(), w, h);
    assert(!m.empty() && at(m, 80, 48) && at(m, 143, 111) && at(m, 110, 80) && !at(m, 60, 48) && !at(m, 143, 135) && !at(m, 10, 10));
    assert(std::abs(after[(80 * w + 110) * 4 + 1] - 170) <= 4); // the shift of the colours is taken out of what stays
    picture_mask_apply(after.data(), before.data(), m, w, h, 16);
    for (const auto & [x, y] : { std::pair { 0, 0 }, { 255, 191 }, { 50, 80 }, { 110, 150 } }) { for (int c = 0; c < 3; c++) { assert(after[(y * w + x) * 4 + c] == before[(y * w + x) * 3 + c]); } }
    assert(std::abs(after[(80 * w + 110) * 4] - 20) <= 4);
    // nothing changed but the colours
    std::vector<unsigned char> as((size_t) w * h * 4, 255);
    for (size_t i = 0; i < (size_t) w * h; i++) { for (int c = 0; c < 3; c++) { as[i * 4 + c] = (unsigned char) (before[i * 3 + c] * 0.9 + 9); } }
    assert(picture_mask_changed(as.data(), before.data(), w, h).empty());
    printf("ok\n");
}
