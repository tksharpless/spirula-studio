#include "data/ViewingVolume.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace {
void check(bool ok, const char* name) {
    if (!ok) throw std::runtime_error(name);
    std::printf("PASS %s\n", name);
}
bool near3(const double a[3], double x, double y, double z) {
    return std::fabs(a[0] - x) < 1e-5 && std::fabs(a[1] - y) < 1e-5 && std::fabs(a[2] - z) < 1e-5;
}
}

int main() {
    try {
        namespace fs = std::filesystem;
        const fs::path file = fs::temp_directory_path() / "viewing_volume_test.ply";
        {
            std::ofstream f(file, std::ios::binary);
            f << "ply\r\nformat ascii 1.0\r\ncomment test\r\nelement vertex 3\r\n"
                 "property float radius\r\nproperty float x\r\nproperty float y\r\n"
                 "property float z\r\nend_header\r\n"
                 "1 0 0 0\r\n1 1.5 0 0\r\n0 9 9 9\r\n";
        }
        const auto balls = dsparse::read_viewing_volume(file.string());
        fs::remove(file);
        check(balls.size() == 2 && balls[1].c[0] == 1.5 && balls[1].r == 1,
              "reads properties in any order, drops a zero radius");
        check(dsparse::read_viewing_volume("no such file.ply").empty(), "missing file");

        double in[3] = {0.75, 0.5, 0};
        check(!dsparse::keep_in_volume(balls, in) && near3(in, 0.75, 0.5, 0), "inside stays");
        double out[3] = {-3, 0, 0};
        check(dsparse::keep_in_volume(balls, out) && near3(out, -1, 0, 0), "outside comes to the nearest ball");
        // Above the seam between the two balls: the nearest point of the union
        // is on whichever ball is nearer, not at the seam itself.
        double seam[3] = {0.8, 2, 0};
        check(dsparse::keep_in_volume(balls, seam), "above the seam moves");
        const double d0 = std::hypot(seam[0], seam[1]), d1 = std::hypot(seam[0] - 1.5, seam[1]);
        check(std::fabs(std::min(d0, d1) - 1) < 1e-5 && seam[1] > 0.9, "lands on the boundary");
        check(!dsparse::keep_in_volume(balls, seam), "and then counts as inside");
        // The same place reached by a step out of the first ball stays on it,
        // though the second is nearer; a jump goes to the nearer.
        const double from[3] = {0.3, 0.9, 0};
        double stepped[3] = {0.8, 1.2, 0};
        check(dsparse::keep_in_volume(balls, stepped, from) &&
                  std::fabs(std::hypot(stepped[0], stepped[1]) - 1) < 1e-9,
              "a step stays on the ball it left");
        const double far_from[3] = {-0.9, 0, 0};
        double jumped[3] = {0.8, 1.2, 0};
        check(dsparse::keep_in_volume(balls, jumped, far_from) &&
                  std::fabs(std::hypot(jumped[0] - 1.5, jumped[1]) - 1) < 1e-9,
              "a jump goes to the nearest ball");
        double anywhere[3] = {5, 5, 5};
        check(!dsparse::keep_in_volume({}, anywhere), "no balls, no limit");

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
        for (size_t i = 0; i < cams.size(); i += 3) {
            double p[3] = {cams[i], cams[i + 1], cams[i + 2]};
            cams_inside = cams_inside && !dsparse::keep_in_volume(built, p);
        }
        check(cams_inside, "the built volume holds every camera");
        double wall[3] = {5, 0, 0};
        check(dsparse::keep_in_volume(built, wall), "and stops short of the points");
        {
            std::ofstream f(file, std::ios::binary);
            f << dsparse::viewing_volume_ply(built);
        }
        const auto back = dsparse::read_viewing_volume(file.string());
        check(back.size() == built.size() && std::fabs(back[0].r - built[0].r) < 1e-5 * built[0].r,
              "its ply reads back");
        check(dsparse::build_viewing_volume({0, 0, 0}, points).empty(), "one camera builds nothing");
        fs::remove(file);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
    return 0;
}
