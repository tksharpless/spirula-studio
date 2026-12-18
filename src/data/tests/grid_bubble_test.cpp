// The grid Bubble (data/GridBubble.h) on a synthetic room. Given a dataset
// folder and an output path (and optionally an up), it builds that dataset's
// bubble_grid.bin instead; with --refine <run .ply>, refined from that model.

#include "checkpoint/SplatPly.h"
#include "data/DatasetParser.h"
#include "data/GridBubble.h"
#include "data/Json.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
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

// Eight photos around a station at height 1.5, z up.
void add_station(std::vector<dsparse::BubbleCamera>& cams, double x, double y) {
    for (int k = 0; k < 8; k++) {
        dsparse::BubbleCamera c{};
        c.c[0] = x, c.c[1] = y, c.c[2] = 1.5;
        const double a = k * 3.14159265358979 / 4;
        const double f[3] = {std::cos(a), std::sin(a), 0}, d[3] = {0, 0, -1};
        // Rows right, down, forward; right = down x forward.
        const double r[3] = {d[1] * f[2] - d[2] * f[1], d[2] * f[0] - d[0] * f[2], d[0] * f[1] - d[1] * f[0]};
        for (int t = 0; t < 3; t++) c.r[t] = r[t], c.r[3 + t] = d[t], c.r[6 + t] = f[t];
        c.width = 640, c.height = 480, c.fx = c.fy = 320, c.cx = 320, c.cy = 240;
        cams.push_back(c);
    }
}

// Two 8 x 8 x 3 rooms side by side, the wall between them at x = 8 with a
// doorway the photographer walks through and a window nobody does.
void panel_rooms() {
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<double> pts;
    auto add = [&](double x, double y, double z) { pts.insert(pts.end(), {x, y, z}); };
    for (int i = 0; i < 400000; i++) {
        const double a = u(rng) * 16, b = u(rng) * 8, h = u(rng) * 3;
        const int face = i % 6;
        if (face == 0) add(a, b, 0);
        else if (face == 1) add(a, b, 3);
        else if (face == 2) add(a, 0, h);
        else if (face == 3) add(a, 8, h);
        else if (face == 4) add(i % 12 < 6 ? 0.0 : 16.0, b, h);
        else {
            const bool door = b > 1 && b < 2.2 && h < 2.2, window = b > 5 && b < 7 && h > 1 && h < 2.2;
            if (!door && !window) add(8, b, h);
        }
    }
    // Round room one, through the doorway, round room two.
    std::vector<dsparse::BubbleCamera> cams;
    for (double x = 1.5; x <= 6.5; x += 0.4) add_station(cams, x, 1.6);
    for (double y = 2.0; y <= 6.5; y += 0.4) add_station(cams, 6.5, y);
    for (double x = 6.5; x >= 1.5; x -= 0.4) add_station(cams, x, 6.5);
    for (double x = 6.9; x <= 9.3; x += 0.4) add_station(cams, x, 1.6);
    for (double x = 9.7; x <= 14.5; x += 0.4) add_station(cams, x, 1.6);
    for (double y = 2.0; y <= 6.5; y += 0.4) add_station(cams, 14.5, y);
    for (double x = 14.5; x >= 9.5; x -= 0.4) add_station(cams, x, 6.5);
    dsparse::GridBubbleParams gp;
    gp.cells = 96;
    gp.views = 1500;
    const double up[3] = {0, 0, 1};
    std::vector<std::string> log;
    const auto g = dsparse::build_grid_bubble(cams, pts, up, gp, &log);
    std::vector<dsparse::BubbleDepth> depths;
    for (const auto& cam : cams) depths.push_back(dsparse::points_depth(cam, pts));
    log.clear();
    dsparse::GridRefineParams rp;
    rp.panels = true;
    const auto r = dsparse::refine_grid_bubble(g, cams, depths, rp, &log);
    for (const auto& l : log) std::printf("  %s\n", l.c_str());
    check(sdf_at(r, 3, 4, 1.5) < 0 && sdf_at(r, 12, 4, 1.5) < 0, "panels: both rooms are inside");
    check(sdf_at(r, 8, 1.6, 1.2) < 0, "the doorway walked through is open");
    check(!(sdf_at(r, 8, 6.0, 1.6) < 0), "the window nobody walked through is closed");
}

// A wall one cell thick across a 2 x 1 x 0.5 grid: a quick move must not pass it.
void thin_wall() {
    dsparse::GridBubble g;
    g.n[0] = 20, g.n[1] = 10, g.n[2] = 5, g.cell = 0.1;
    g.sdf.assign(20 * 10 * 5, -0.05f);
    for (int j = 0; j < 10; j++)
        for (int k = 0; k < 5; k++) g.sdf[(size_t)(10 * 10 + j) * 5 + k] = 0.05f;
    double a[3] = {0.75, 0.3, 0.25}, b[3] = {1.35, 0.3, 0.25};
    double jumped[3] = {b[0], b[1], b[2]};
    dsparse::keep_in_grid(g, jumped);
    check(jumped[0] > 1.1, "a point check alone lets a quick move through the wall");
    dsparse::sweep_in_grid(g, a, b);
    check(b[0] < 1.0, "the swept check stops it at the wall");
    double c[3] = {1.35, 0.6, 0.25};
    dsparse::sweep_in_grid(g, a, c);
    check(c[0] < 1.0 && c[1] > 0.45, "and slides it along the wall");
    double e[3] = {1.85, 0.3, 0.25};
    dsparse::sweep_in_grid(g, a, e);
    check(e[0] <= 1.0 + 1e-9, "however long the move");
    // Far beyond a wall whose stored distance has run out, flat.
    dsparse::GridBubble f = g;
    for (int i = 10; i < 20; i++)
        for (int j = 0; j < 10; j++)
            for (int k = 0; k < 5; k++) f.sdf[(size_t)(i * 10 + j) * 5 + k] = 0.05f;
    double flat_out[3] = {1.85, 0.5, 0.25};
    dsparse::keep_in_grid(f, flat_out);
    check(dsparse::grid_distance(f, flat_out) <= 0, "an eye far out where the distance is flat comes back in");
    // At 1 a second, 60 frames a second, toward the wall from 0.25.
    double x[3] = {0.25, 0.5, 0.25}, prev = 1.0 / 60, last = 0;
    bool slowing = true;
    for (int t = 0; t < 120; t++) {
        double y[3] = {x[0] + 1.0 / 60, x[1], x[2]};
        dsparse::brake_in_grid(g, x, y, 1.0 / 60);
        dsparse::sweep_in_grid(g, x, y);
        slowing = slowing && y[0] - x[0] <= prev + 1e-12;
        prev = y[0] - x[0];
        if (t == 60) last = prev;
        std::copy(y, y + 3, x);
    }
    check(slowing && last < 0.5 / 60 && x[0] < 1.0, "braking slows an approach steadily, short of the wall");
    double side[3] = {0.95, 0.5 + 1.0 / 60, 0.25};
    const double at[3] = {0.95, 0.5, 0.25};
    check(!dsparse::brake_in_grid(g, at, side, 1.0 / 60), "and leaves a move along the wall alone");
}

// For research: refines a trainer's SS_BUBBLE_DUMP folder again, settings from the environment.
int refine_dump(const char* dir, const char* out) {
    const char* pre_path = std::getenv("PRE");
    const auto pre = dsparse::read_grid_bubble(pre_path ? std::filesystem::path(pre_path)
                                                        : std::filesystem::path(dir) / "pre.bin");
    std::ifstream f(std::filesystem::path(dir) / "depths.bin", std::ios::binary);
    int64_t n = 0;
    f.read((char*)&n, sizeof n);
    std::vector<dsparse::BubbleCamera> cams((size_t)n);
    std::vector<dsparse::BubbleDepth> depths((size_t)n);
    for (int64_t i = 0; i < n; i++) {
        f.read((char*)&cams[(size_t)i], sizeof cams[0]);
        f.read((char*)&depths[(size_t)i].w, sizeof(int)), f.read((char*)&depths[(size_t)i].h, sizeof(int));
        depths[(size_t)i].range.resize((size_t)depths[(size_t)i].w * depths[(size_t)i].h);
        f.read((char*)depths[(size_t)i].range.data(), (std::streamsize)(depths[(size_t)i].range.size() * sizeof(float)));
    }
    dsparse::GridRefineParams p;
    std::vector<std::string> log, dbg;
    p.debug = &dbg;
    size_t photos = 0;
    if (std::ifstream pf{std::filesystem::path(dir) / "photos.txt"}) pf >> photos;
    if (photos > 0 && photos < cams.size()) {
        p.photos = photos;
        if (const char* v = std::getenv("EXTRA"); v && std::atoi(v) == 0) cams.resize(photos), depths.resize(photos);
    }
    if (const char* v = std::getenv("PANELS")) p.panels = std::atoi(v) != 0;
    if (const char* v = std::getenv("PANEL_CLOSE")) p.panel_close = std::atof(v);
    if (const char* v = std::getenv("PANEL_MIN")) p.panel_min = std::atof(v);
    if (const char* v = std::getenv("CLEARANCE")) p.clearance = std::atof(v);
    if (const char* v = std::getenv("SMOOTH")) p.smooth = std::atof(v);
    if (const char* v = std::getenv("FLOOR")) p.floor = std::atoi(v) != 0;
    if (const char* v = std::getenv("NEAR")) p.close = std::atof(v);
    if (const char* v = std::getenv("NEAR_COUNT")) p.close_count = std::atof(v);
    const auto t0 = std::chrono::steady_clock::now();
    const auto g = dsparse::refine_grid_bubble(pre, cams, depths, p, &log);
    for (const auto& l : log) std::printf("%s\n", l.c_str());
    for (const auto& l : dbg) std::printf("%s\n", l.c_str());
    std::printf("refine %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return dsparse::write_grid_bubble(out, g) ? 0 : 1;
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

// The run's splats into the dataset's frame (scene_transform.json beside it).
int refine_dataset(const char* dir, const char* out, const char* ply) {
    DatasetParserConfig cfg;
    const ParsedDataset ds = parse_colmap_dataset(dir, cfg);
    const double up[3] = {ds.normalized_rotation[6], ds.normalized_rotation[7], ds.normalized_rotation[8]};
    const auto cams = dsparse::bubble_cameras(ds);
    std::vector<std::string> log;
    const auto pre = dsparse::build_grid_bubble(cams, dsparse::bubble_points(ds), up, {}, &log);
    const spirula::SplatCloud c = spirula::read_splat_ply(ply, false);
    double s = 1, R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, t[3] = {0, 0, 0};
    const auto st = std::filesystem::path(ply).parent_path() / "scene_transform.json";
    if (std::filesystem::is_regular_file(st)) {
        const JsonValue j = json_parse_file(st.string());
        if (const JsonValue* tf = j.find("train_from_world")) {
            s = tf->get_double("scale", 1);
            const JsonValue* tr = tf->find("translation");
            const JsonValue* rot = tf->find("rotation");
            const JsonValue* m = rot ? rot->find("matrix_3x3_flat_row_major") : nullptr;
            for (int a = 0; a < 3 && tr; a++) t[a] = tr->arr[(size_t)a].as_double();
            for (int a = 0; a < 9 && m; a++) R[a] = m->arr[(size_t)a].as_double();
        }
    }
    // Opaque splat centres, x = R^T (p - t) / s, z-buffered per photo.
    std::vector<double> surface;
    for (int64_t i = 0; i < c.num; i++) {
        if (!(c.opacities[(size_t)i] > 0)) continue;
        const double q[3] = {c.means[3 * i] - t[0], c.means[3 * i + 1] - t[1], c.means[3 * i + 2] - t[2]};
        for (int a = 0; a < 3; a++) surface.push_back((R[a] * q[0] + R[3 + a] * q[1] + R[6 + a] * q[2]) / s);
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<dsparse::BubbleDepth> depths;
    for (const auto& cam : cams) depths.push_back(dsparse::points_depth(cam, surface));
    const auto g = dsparse::refine_grid_bubble(pre, cams, depths, {}, &log);
    for (const auto& l : log) std::printf("%s\n", l.c_str());
    std::printf("refine %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    dsparse::write_grid_bubble(std::string(out) + ".pre.bin", pre);
    return dsparse::write_grid_bubble(out, g) ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 4 && std::string(argv[3]) == "--dump") return refine_dump(argv[1], argv[2]);
        if (argc == 5 && std::string(argv[3]) == "--refine") return refine_dataset(argv[1], argv[2], argv[4]);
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
        {
            const auto file = std::filesystem::temp_directory_path() / "grid_bubble_test.bin";
            dsparse::write_grid_bubble(file, g);
            const auto back = dsparse::read_grid_bubble(file);
            std::filesystem::remove(file);
            const double mid[3] = {3, 2, 1.5};
            check(!back.empty() && back.n[0] == g.n[0] && back.n[2] == g.n[2] &&
                      std::fabs(dsparse::grid_distance(back, mid) - sdf_at(g, 3, 2, 1.5)) < back.cell,
                  "bubble_grid.bin reads back");
            double c[3];
            check(dsparse::grid_center(back, c) && dsparse::grid_distance(back, c) < 0, "its centre is inside");
            double in[3] = {3, 2, 1.5}, out[3] = {3, 2, 3.5}, distant[3] = {30, 2, 1.5};
            check(!dsparse::keep_in_grid(back, in), "an eye inside stays");
            check(dsparse::keep_in_grid(back, out) && dsparse::grid_distance(back, out) <= 1e-6 &&
                      std::fabs(out[0] - 3) < back.cell && out[2] < 3.5,
                  "an eye above comes down onto the boundary");
            check(dsparse::keep_in_grid(back, distant) && dsparse::grid_distance(back, distant) <= back.cell,
                  "and one far past the grid comes back");
            check(dsparse::read_grid_bubble("no such file.bin").empty(), "a missing file reads empty");
        }
        {
            // The room's own points stand in for trained splats; its photos
            // stand far apart, so a smaller clearance.
            dsparse::GridRefineParams rp;
            rp.clearance = 0.3;
            log.clear();
            std::vector<dsparse::BubbleDepth> depths;
            for (const auto& cam : cams) depths.push_back(dsparse::points_depth(cam, pts, 64));
            const auto r = dsparse::refine_grid_bubble(g, cams, depths, rp, &log);
            for (const auto& l : log) std::printf("  %s\n", l.c_str());
            int64_t before = 0, after = 0;
            for (size_t c = 0; c < g.sdf.size(); c++) before += g.sdf[c] < 0, after += r.sdf[c] < 0;
            bool in = true;
            for (const auto& c : cams) in &= sdf_at(r, c.c[0], c.c[1], c.c[2]) < 0;
            check(after >= before && in, "refining keeps the cameras and grows");
            check(!(sdf_at(r, 6.0, 2, 1.2) < 0) && !(sdf_at(r, 0.7, 0.7, 0.4) < 0), "and stays off the walls and box");
            check(dsparse::refine_grid_bubble(g, cams, {}).sdf == g.sdf, "no depths keep the Bubble");
        }
        check(dsparse::build_grid_bubble({}, pts, up).empty(), "no cameras builds nothing");
        panel_rooms();
        thin_wall();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
    return 0;
}
