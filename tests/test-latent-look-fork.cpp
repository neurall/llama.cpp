#include "../tools/mtmd/latent-look-fork.h"

#include <random>

#undef NDEBUG
#include <cassert>

int main() {
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    const int n_values = 16, n_out = 3;
    const size_t n = 4000;
    std::vector<float> weights((n_values + 1) * n_out), cells(n * n_values), made(n * n_out);
    for (float & w : weights) { w = 0.3f * normal(rng); }
    for (float & v : cells) { v = normal(rng); }
    for (size_t i = 0; i < n; i++) { cells[i * n_values + 5] = 0.25f; } // never changes
    const latent_look real { n_values, n_out, weights };
    for (size_t i = 0; i < n; i++) { real.apply(&cells[i * n_values], &made[i * n_out]); }
    const auto found = latent_look_of(cells, n_values, made, n_out);
    assert(!found.empty() && latent_look_fits(found, cells, made) > 0.999);
    for (int o = 0; o < n_out; o++) {
        for (int i = 0; i < n_values; i++) { assert(i == 5 || std::fabs(found.weights[o * (n_values + 1) + i] - weights[o * (n_values + 1) + i]) < 0.02f); }
    }
    assert(latent_look_of({ cells.begin(), cells.begin() + 20 * n_values }, n_values, { made.begin(), made.begin() + 20 * n_out }, n_out).empty()); // too few
    assert(latent_look_line("a", { 1, 1, { 1.0f, -0.25f } }) == "{ \"a\", { 1, 1, { 1.0f, -0.25f } } },");
    for (const auto & [name, look] : latent_looks_known()) { assert(look.weights.size() == (size_t) (look.n_values + 1) * look.n_out); }
    std::printf("ok\n");
    return 0;
}
