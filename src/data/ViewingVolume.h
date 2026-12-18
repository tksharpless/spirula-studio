#pragma once

// Balls about the cameras: where the grid Bubble (data/GridBubble.h) samples
// viewpoints, and bg_class_reg's volume. The viewers use the grid.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace dsparse {

struct ViewBall {
    double c[3] = {0, 0, 0};
    double r = 0;
};

// The cameras' hull scaled about its centroid, plus `margin` times the 60th
// percentile point-to-camera distance, covered by at most 64 balls; empty
// without two cameras and some points. Sized by bg_sweet_scale and _margin.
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

}  // namespace dsparse
