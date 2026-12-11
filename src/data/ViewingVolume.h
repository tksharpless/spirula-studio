#pragma once

// The dataset's viewing volume: the union of the balls in its bubbles.ply,
// dataset frame, which training writes once (build_viewing_volume) and
// tools/bubbles/build_bubbles.py can build alike. The viewers can keep their
// eye inside it; docs/notes/viewer-navigation.md.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace dsparse {

struct ViewBall {
    double c[3] = {0, 0, 0};
    double r = 0;
};

// An ASCII PLY with vertex properties x, y, z and radius, in any order; empty
// when the file is missing or not that. `up`, when given, gets the dataset's
// up from a "comment spirula_up" line, else stays as it was.
inline std::vector<ViewBall> read_viewing_volume(const std::filesystem::path& path,
                                                 double* up = nullptr, bool* has_up = nullptr) {
    std::vector<ViewBall> out;
    if (has_up) *has_up = false;
    std::ifstream f(path, std::ios::binary);
    std::string line;
    if (!f || !std::getline(f, line) || line.rfind("ply", 0) != 0) return out;
    long long count = -1;
    bool ascii = false, in_vertex = false;
    std::vector<std::string> props;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream s(line);
        std::string word, a, b;
        s >> word;
        if (word == "format") { s >> a; ascii = a == "ascii"; }
        else if (word == "comment" && s >> a && a == "spirula_up") {
            double u[3];
            if (s >> u[0] >> u[1] >> u[2]) {
                const double n = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
                if (n > 1e-9 && std::isfinite(n)) {
                    if (up) for (int k = 0; k < 3; k++) up[k] = u[k] / n;
                    if (has_up) *has_up = true;
                }
            }
        }
        else if (word == "element") {
            s >> a >> count;
            in_vertex = a == "vertex";
            if (!in_vertex) return out;
        } else if (word == "property" && in_vertex) { s >> a >> b; props.push_back(b); }
        else if (word == "end_header") break;
    }
    int at[4] = {-1, -1, -1, -1};
    const char* names[4] = {"x", "y", "z", "radius"};
    for (int k = 0; k < 4; k++)
        for (size_t i = 0; i < props.size(); i++)
            if (props[i] == names[k]) at[k] = (int)i;
    if (!ascii || count <= 0 || at[0] < 0 || at[1] < 0 || at[2] < 0 || at[3] < 0) return out;
    std::vector<double> row(props.size());
    for (long long n = 0; n < count && std::getline(f, line); n++) {
        std::istringstream s(line);
        for (double& v : row) s >> v;
        if (!s) return {};
        ViewBall ball{{row[(size_t)at[0]], row[(size_t)at[1]], row[(size_t)at[2]]},
                      row[(size_t)at[3]]};
        if (std::isfinite(ball.c[0] + ball.c[1] + ball.c[2] + ball.r) && ball.r > 0)
            out.push_back(ball);
    }
    return out;
}

// An eye put on the surface and rounded to float must not be moved again every
// frame, which keeps the view re-rendering: this much of a radius out is in.
constexpr double kVolumeSlack = 1e-4;
inline double ball_gap(const ViewBall& ball, const double p[3]) {
    const double dx = p[0] - ball.c[0], dy = p[1] - ball.c[1], dz = p[2] - ball.c[2];
    return std::sqrt(dx*dx + dy*dy + dz*dz) - ball.r;
}

// Move `p` back into the union when it is outside; true when it moved. A step
// from `from`, inside, goes onto the nearest ball holding `from`: the nearest
// ball overall can flip frame to frame, and the eye with it. A jump, anywhere.
inline bool keep_in_volume(const std::vector<ViewBall>& balls, double p[3],
                           const double* from = nullptr) {
    double best = INFINITY, best_held = INFINITY;
    const ViewBall* closest = nullptr;
    const ViewBall* held = nullptr;
    const double step = from ? std::sqrt((p[0] - from[0]) * (p[0] - from[0]) +
                                         (p[1] - from[1]) * (p[1] - from[1]) +
                                         (p[2] - from[2]) * (p[2] - from[2]))
                             : INFINITY;
    for (const ViewBall& ball : balls) {
        const double gap = ball_gap(ball, p);
        if (gap <= ball.r * kVolumeSlack) return false;
        if (gap < best) best = gap, closest = &ball;
        if (step < ball.r && gap < best_held && ball_gap(ball, from) <= ball.r * kVolumeSlack)
            best_held = gap, held = &ball;
    }
    if (held) best = best_held, closest = held;
    if (!closest) return false;
    const double scale = closest->r / (closest->r + best);
    for (int k = 0; k < 3; k++) p[k] = closest->c[k] + (p[k] - closest->c[k]) * scale;
    return true;
}

// The cameras' hull scaled about its centroid, plus `margin` times the 60th
// percentile point-to-camera distance, covered by at most 64 balls; empty
// without two cameras and some points. docs/notes/viewer-navigation.md.
inline std::vector<ViewBall> build_viewing_volume(const std::vector<double>& cams,
                                                  const std::vector<double>& points,
                                                  double scale = 1.25, double margin = 0.1) {
    std::vector<ViewBall> out;
    const size_t n = cams.size() / 3, np = points.size() / 3;
    if (n < 2 || np == 0) return out;
    auto cam = [&](size_t i) { return &cams[i * 3]; };
    double c0[3] = {0, 0, 0};
    for (size_t i = 0; i < n; ++i)
        for (int a = 0; a < 3; ++a) c0[a] += cam(i)[a] / (double)n;

    std::vector<double> depth;
    const size_t stride = std::max<size_t>(1, np / 20000);
    for (size_t i = 0; i < np; i += stride) {
        double best = INFINITY;
        for (size_t j = 0; j < n; ++j) {
            double d = 0;
            for (int a = 0; a < 3; ++a) d += (points[i*3+a] - cam(j)[a]) * (points[i*3+a] - cam(j)[a]);
            best = std::min(best, d);
        }
        depth.push_back(std::sqrt(best));
    }
    std::nth_element(depth.begin(), depth.begin() + depth.size() * 6 / 10, depth.end());
    const double grow = margin * depth[depth.size() * 6 / 10];
    scale = std::max(scale, 1.0);

    // The scaled hull as 256 support planes; sdist is <= 0 inside it.
    const int kDirs = 256;
    std::vector<double> dirs(kDirs * 3), support(kDirs);
    for (int k = 0; k < kDirs; ++k) {
        const double z = 1.0 - 2.0 * (k + 0.5) / kDirs;
        const double r = std::sqrt(std::max(0.0, 1.0 - z * z)), az = 2.39996323 * k;
        double* d = &dirs[k * 3];
        d[0] = r * std::cos(az); d[1] = r * std::sin(az); d[2] = z;
        double h = -INFINITY;
        for (size_t j = 0; j < n; ++j) h = std::max(h, d[0]*cam(j)[0] + d[1]*cam(j)[1] + d[2]*cam(j)[2]);
        const double hc = d[0]*c0[0] + d[1]*c0[1] + d[2]*c0[2];
        support[k] = hc + scale * (h - hc);
    }
    auto sdist = [&](const double p[3]) {
        double s = -INFINITY;
        for (int k = 0; k < kDirs; ++k)
            s = std::max(s, dirs[k*3]*p[0] + dirs[k*3+1]*p[1] + dirs[k*3+2]*p[2] - support[k]);
        return s;
    };

    // Candidates: the cameras and random averages of 2 to 4 of them.
    std::mt19937 rng(9001u);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<ViewBall> cand;
    for (size_t j = 0; j < n; ++j) cand.push_back({{cam(j)[0], cam(j)[1], cam(j)[2]}, 0});
    for (int m = 2; m <= 4; ++m)
        for (int i = 0; i < 1024; ++i) {
            double w[4], ws = 0, p[3] = {0, 0, 0};
            for (int j = 0; j < m; ++j) { w[j] = -std::log(std::max(uni(rng), 1e-7)); ws += w[j]; }
            for (int j = 0; j < m; ++j) {
                const double* c = cam(rng() % n);
                for (int a = 0; a < 3; ++a) p[a] += w[j] / ws * c[a];
            }
            cand.push_back({{p[0], p[1], p[2]}, 0});
        }
    for (ViewBall& b : cand) b.r = grow - sdist(b.c);

    // Samples of the volume, then a greedy cover with incremental gains.
    double lo[3], hi[3];
    for (int a = 0; a < 3; ++a) { lo[a] = INFINITY; hi[a] = -INFINITY; }
    for (size_t j = 0; j < n; ++j)
        for (int a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], cam(j)[a]); hi[a] = std::max(hi[a], cam(j)[a]); }
    for (int a = 0; a < 3; ++a) {
        const double ext = scale * (hi[a] - lo[a]) + grow;
        lo[a] -= ext; hi[a] += ext;
    }
    std::vector<double> samp;
    for (int i = 0; i < 400000 && samp.size() < 8000 * 3; ++i) {
        double p[3];
        for (int a = 0; a < 3; ++a) p[a] = lo[a] + (hi[a] - lo[a]) * uni(rng);
        if (sdist(p) <= grow) samp.insert(samp.end(), p, p + 3);
    }
    const size_t nc = cand.size(), ns = samp.size() / 3;
    std::vector<uint8_t> hit(nc * ns);
    std::vector<int32_t> gain(nc, 0);
    for (size_t j = 0; j < nc; ++j)
        for (size_t i = 0; i < ns; ++i) {
            double d = 0;
            for (int a = 0; a < 3; ++a) d += (samp[i*3+a] - cand[j].c[a]) * (samp[i*3+a] - cand[j].c[a]);
            hit[j * ns + i] = cand[j].r > 0 && d <= cand[j].r * cand[j].r;
            gain[j] += hit[j * ns + i];
        }
    std::vector<uint8_t> covered(ns, 0);
    while (out.size() < 64) {
        const size_t j = size_t(std::max_element(gain.begin(), gain.end()) - gain.begin());
        if (gain[j] <= 0) break;
        out.push_back(cand[j]);
        for (size_t i = 0; i < ns; ++i)
            if (hit[j * ns + i] && !covered[i]) {
                covered[i] = 1;
                for (size_t k = 0; k < nc; ++k) gain[k] -= hit[k * ns + i];
            }
    }
    return out;
}

// The volume-weighted mean of the balls' centres: a pivot inside the union for
// the volumes build_viewing_volume makes; false when there are none.
inline bool viewing_volume_center(const std::vector<ViewBall>& balls, double c[3]) {
    double w = 0, s[3] = {0, 0, 0};
    for (const ViewBall& b : balls) {
        const double v = b.r * b.r * b.r;
        for (int k = 0; k < 3; k++) s[k] += v * b.c[k];
        w += v;
    }
    if (!(w > 0)) return false;
    for (int k = 0; k < 3; k++) c[k] = s[k] / w;
    return true;
}

// The ASCII PLY read_viewing_volume reads, as text, with the dataset's up.
inline std::string viewing_volume_ply(const std::vector<ViewBall>& balls, const double* up = nullptr) {
    std::ostringstream ply;
    ply.precision(7);
    ply << "ply\nformat ascii 1.0\ncomment spirula viewing-volume bubbles, dataset frame\n";
    if (up) ply << "comment spirula_up " << up[0] << ' ' << up[1] << ' ' << up[2] << "\n";
    ply << "element vertex " << balls.size() << "\n"
        << "property float x\nproperty float y\nproperty float z\n"
        << "property float radius\nend_header\n";
    for (const ViewBall& b : balls) ply << b.c[0] << ' ' << b.c[1] << ' ' << b.c[2] << ' ' << b.r << '\n';
    return ply.str();
}

}  // namespace dsparse
