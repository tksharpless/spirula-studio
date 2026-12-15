// The grid Bubble (data/GridBubble.h) on a synthetic room. Given a dataset
// folder and an output path (and optionally an up), it builds that dataset's
// bubble_grid.bin instead.

#include "data/DatasetParser.h"
#include "data/GridBubble.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>

namespace {
void check(bool ok, const char* name) {
    if (!ok) throw std::runtime_error(name);
    std::printf("PASS %s\n", name);
}

double sdf_at(const dsparse::GridBubble& g, double x, double y, double z) {
    const double p[3] = {x, y, z};
    int ijk[3];
    for (int a = 0; a < 3; a++) {
        const double t = g.axes[a * 3] * p[0] + g.axes[a * 3 + 1] * p[1] + g.axes[a * 3 + 2] * p[2];
        ijk[a] = (int)std::floor((t - g.origin[a]) / g.cell);
        if (ijk[a] < 0 || ijk[a] >= g.n[a]) return INFINITY;
    }
    return g.sdf[((size_t)ijk[0] * g.n[1] + ijk[1]) * g.n[2] + ijk[2]];
}

int build_dataset(const char* dir, const char* out, char** up_arg) {
    DatasetParserConfig cfg;
    const auto t0 = std::chrono::steady_clock::now();
    const ParsedDataset ds = parse_colmap_dataset(dir, cfg);
    double up[3] = {ds.normalized_rotation[6], ds.normalized_rotation[7], ds.normalized_rotation[8]};
    if (up_arg)
        for (int a = 0; a < 3; a++) up[a] = std::atof(up_arg[a]);
    std::vector<std::string> log;
    const auto g = dsparse::build_grid_bubble(dsparse::bubble_cameras(ds), dsparse::bubble_points(ds), up, {}, &log);
    for (const auto& l : log) std::printf("%s\n", l.c_str());
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%.1f s\n", s);
    return dsparse::write_grid_bubble(out, g) ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 || argc == 6) return build_dataset(argv[1], argv[2], argc == 6 ? argv + 3 : nullptr);
        // A 6 x 4 x 2.5 room, z up, its walls sampled, a box in one corner.
        std::mt19937 rng(3);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        std::vector<double> pts;
        auto face = [&](int axis, double at, int n) {
            const double size[3] = {6, 4, 2.5};
            for (int i = 0; i < n; i++) {
                double p[3] = {u(rng) * size[0], u(rng) * size[1], u(rng) * size[2]};
                p[axis] = at;
                pts.insert(pts.end(), p, p + 3);
            }
        };
        for (int a = 0; a < 3; a++) {
            const double size[3] = {6, 4, 2.5};
            face(a, 0, 4000);
            face(a, size[a], 4000);
        }
        for (int i = 0; i < 3000; i++) {
            const double p[3] = {0.2 + u(rng), 0.2 + u(rng), u(rng) * 0.8};
            pts.insert(pts.end(), p, p + 3);
        }
        std::vector<dsparse::BubbleCamera> cams;
        for (int i = 0; i < 5; i++)
            for (int j = 0; j < 3; j++)
                for (int k = 0; k < 8; k++) {
                    dsparse::BubbleCamera c{};
                    c.c[0] = 1.5 + 0.75 * i, c.c[1] = 1.25 + 0.75 * j, c.c[2] = 1.5;
                    const double a = k * 3.14159265358979 / 4;
                    const double f[3] = {std::cos(a), std::sin(a), 0}, d[3] = {0, 0, -1};
                    // Rows right, down, forward; right = down x forward.
                    const double r[3] = {d[1] * f[2] - d[2] * f[1], d[2] * f[0] - d[0] * f[2], d[0] * f[1] - d[1] * f[0]};
                    for (int t = 0; t < 3; t++) c.r[t] = r[t], c.r[3 + t] = d[t], c.r[6 + t] = f[t];
                    c.width = 640, c.height = 480, c.fx = c.fy = 320, c.cx = 320, c.cy = 240;
                    cams.push_back(c);
                }
        dsparse::GridBubbleParams p;
        p.cells = 64;
        p.views = 1500;
        const double up[3] = {0, 0, 2};
        std::vector<std::string> log;
        const auto g = dsparse::build_grid_bubble(cams, pts, up, p, &log);
        for (const auto& l : log) std::printf("  %s\n", l.c_str());
        check(!g.empty(), "builds a grid");
        check(sdf_at(g, 3, 2, 1.5) < 0, "the room's middle is inside");
        bool all_in = true;
        for (const auto& c : cams) all_in &= sdf_at(g, c.c[0], c.c[1], c.c[2]) < 0;
        check(all_in, "every camera is inside");
        check(!(sdf_at(g, 6.0, 2, 1.2) < 0) && !(sdf_at(g, 3, 0.0, 1.2) < 0), "the walls are not inside");
        check(!(sdf_at(g, 0.7, 0.7, 0.4) < 0), "the box is not inside");
        const std::string bin = dsparse::grid_bubble_bin(g);
        check(bin.rfind("{\"format\": \"spirula-bubble-grid\"", 0) == 0 &&
              bin.size() == bin.find('\n') + 1 + g.sdf.size(), "writes bubble_grid.bin");
        check(dsparse::build_grid_bubble({}, pts, up).empty(), "no cameras builds nothing");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
    return 0;
}
