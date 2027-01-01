#include "../tools/mtmd/mesh-views-fork.h"

#undef NDEBUG
#include <cassert>

static bool near_to(float a, float b, float by = 1e-3f) { return std::fabs(a - b) <= by; }

// a box whose sides are grids of n x n squares, each side with corners of its own. size: half of it along x, y, z
static voxel_mesh box(const std::array<float, 3> & size, int n) {
    voxel_mesh res;
    for (int axis = 0; axis < 3; axis++) { for (float end : { -1.0f, 1.0f }) {
        const uint32_t from = (uint32_t) res.vertices.size();
        for (int i = 0; i <= n; i++) { for (int j = 0; j <= n; j++) {
            std::array<float, 3> v;
            v[axis] = end * size[axis];
            v[(axis + 1) % 3] = (2.0f * i / n - 1.0f) * size[(axis + 1) % 3];
            v[(axis + 2) % 3] = (2.0f * j / n - 1.0f) * size[(axis + 2) % 3];
            res.vertices.push_back(v);
        } }
        for (int i = 0; i < n; i++) { for (int j = 0; j < n; j++) {
            const uint32_t a = from + i * (n + 1) + j, b = a + n + 1;
            if (end > 0) { res.faces.push_back({ a, b, b + 1 }); res.faces.push_back({ a, b + 1, a + 1 }); }
            else         { res.faces.push_back({ a, b + 1, b }); res.faces.push_back({ a, a + 1, b + 1 }); }
        } }
    } }
    return res;
}

int main() {
    // each camera sees right hand, up and back as one turned system
    for (const auto * cameras : { mesh_cameras, mesh_cameras_low }) { for (const auto & c : std::vector<mesh_camera>(cameras, cameras + 6)) {
        const float cross[3] = { c.right[1] * c.up[2] - c.right[2] * c.up[1], c.right[2] * c.up[0] - c.right[0] * c.up[2], c.right[0] * c.up[1] - c.right[1] * c.up[0] };
        for (int k = 0; k < 3; k++) { assert(cross[k] == c.back[k]); }
    } }

    // an object whose front is at -y stands with it at +x, its longest side is 1
    voxel_mesh mesh = box({ 1.0f, 0.5f, 2.0f }, 40);
    mesh.vertices.push_back({ 0.0f, -0.5f, 0.0f });
    const voxel_mesh before = mesh_before_cameras(mesh);
    assert(near_to(before.vertices.back()[0], 0.125f) && near_to(before.vertices.back()[1], 0.0f));
    const auto normals = mesh_normals(before);

    const int side = 64;
    std::vector<mesh_view> views;
    for (const auto & c : mesh_cameras) { views.push_back(mesh_seen(before, normals, c, side)); }
    // the front: 0.5 wide and 1 high, in the middle
    const auto & front = views[0];
    const size_t mid = (size_t) 32 * side + 32, left = (size_t) 32 * side + 17, bare = (size_t) 32 * side + 8;
    assert(near_to(front.place[3 * mid], 0.125f) && near_to(front.place[3 * mid + 1], 0.5f / side) && near_to(front.place[3 * mid + 2], -0.5f / side));
    assert(front.place[3 * left + 1] < -0.2f && front.depth[bare] == 0.0f && front.facing[bare] == 0.0f && near_to(front.depth[mid], 1.0f));
    assert(near_to(front.normal[3 * mid], 1.0f / std::sqrt(1.5f)) && near_to(front.normal[3 * mid + 1], 0.5f / std::sqrt(1.5f)));
    assert(near_to(front.facing[mid], 1.0f) && near_to(front.flat[3 * mid], 1.0f) && near_to(front.flat[3 * mid + 1], 0.0f));
    // from above the left border of the picture is the side at +x, its upper one at -y
    const auto & above = views[4];
    const size_t corner = (size_t) 20 * side + 29;
    assert(above.place[3 * corner] > 0.0f && above.place[3 * corner + 1] < 0.0f && near_to(above.place[3 * corner + 2], 0.5f));

    // the border of what is seen is not believed, its middle is
    const auto sure = mesh_trust(front, 55.0f);
    assert(sure[mid] > 0.9f && sure[(size_t) 32 * side + 16] == 0.0f && sure[(size_t) 32 * side + 19] == 0.0f && sure[(size_t) 32 * side + 21] > 0.0f);

    // each side takes the colour of its own picture, the corners at the borders too
    std::vector<std::vector<float>> pictures;
    for (int k = 0; k < 6; k++) {
        std::vector<float> p;
        for (int i = 0; i < side * side; i++) { for (float v : { (k & 1) * 1.0f, (k >> 1 & 1) * 1.0f, (k >> 2 & 1) * 1.0f, 0.25f, 0.5f }) { p.push_back(v); } }
        pictures.push_back(p);
    }
    std::vector<float> looks;
    const size_t n_known = mesh_paint(before, views, pictures, looks);
    assert(n_known > before.vertices.size() / 3 && n_known < before.vertices.size() && looks.size() == 6 * before.vertices.size());
    for (size_t i = 0; i + 1 < before.vertices.size(); i++) {
        const int axis = (int) (i / (2 * 41 * 41)), end = (int) (i / (41 * 41)) % 2; // of `box`: x, y, z; the front is its low side along y
        const int k = axis == 1 ? (end ? 2 : 0) : axis == 0 ? (end ? 1 : 3) : (end ? 4 : 5);
        for (int q = 0; q < 3; q++) { assert(near_to(looks[6 * i + q], (k >> q & 1) * 1.0f)); }
        assert(near_to(looks[6 * i + 3], 0.25f) && near_to(looks[6 * i + 4], 0.5f) && looks[6 * i + 5] == 1.0f);
    }
    printf("ok\n");
    return 0;
}
