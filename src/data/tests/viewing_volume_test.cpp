#include "data/ViewingVolume.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace {
void check(bool ok, const char* name) {
    if (!ok) throw std::runtime_error(name);
    std::printf("PASS %s\n", name);
}
bool inside(const std::vector<dsparse::ViewBall>& balls, const double p[3]) {
    for (const auto& b : balls)
        if (std::hypot(p[0] - b.c[0], p[1] - b.c[1], p[2] - b.c[2]) <= b.r * (1 + 1e-6)) return true;
    return false;
}
}

int main() {
    try {
        // Cameras on a ring looking in, points on a wall beyond them.
        std::vector<double> cams, points;
        for (int i = 0; i < 24; i++) {
            const double a = 0.2618 * i;
            cams.insert(cams.end(), {2 * std::cos(a), 2 * std::sin(a), 0.1 * (i % 3)});
            for (int k = 0; k < 20; k++)
                points.insert(points.end(), {5 * std::cos(a + 0.01 * k), 5 * std::sin(a + 0.01 * k), 0.1 * k - 1});
        }
        const auto built = dsparse::build_viewing_volume(cams, points);
        bool cams_inside = !built.empty() && built.size() <= 64;
        for (size_t i = 0; i < cams.size(); i += 3) cams_inside = cams_inside && inside(built, &cams[i]);
        check(cams_inside, "the built volume holds every camera");
        const double wall[3] = {5, 0, 0};
        check(!inside(built, wall), "and stops short of the points");
        check(dsparse::build_viewing_volume({0, 0, 0}, points).empty(), "one camera builds nothing");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
    return 0;
}
