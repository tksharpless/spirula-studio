#pragma once
// The grid Bubble: a viewing volume as a signed-distance grid, built from any
// calibrated cameras and point set (tools/bubbles/grid_bubble.py is the
// research version). Viewpoints are rated by how well the photos support views
// from them; cells sightlines end in are solid and stay outside; the volume is
// where good viewpoints dominate, smoothed, about the cameras. Conservative:
// pieces stay apart, as joining them opens doorways, left to after training.

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

struct ParsedDataset;

namespace dsparse {

// One photo: centre, world-to-camera rotation (rows: right, down, forward),
// intrinsics and model (core/CameraModel.h CameraModelType as int).
struct BubbleCamera {
    double c[3];
    double r[9];
    double fx, fy, cx, cy;
    int width, height, model;
};

struct GridBubbleParams {
    int cells = 192;           // along the longest side
    double keep = 0.6;         // share of good viewpoints kept
    double smooth = 1.0;       // opening and closing, camera spacings
    double around = 1.5;       // kept about each camera, spacings
    int views = 10000;         // sampled viewpoints, besides the cameras
    int dirs = 64;
    int points = 20000;        // scored points, one per voxel
    int occluders = 300000;    // depth-test and sightline points
    double angle = 30.0;       // degrees from an observer's ray
    int min_obs = 2;
    double surround_gap = 120.0, surround_widest = 75.0;  // degrees
    double far_spread = 8.0;         // background past this times the cameras' spread
    double bad = 0.7;          // a view's support below this is bad
    double good_share = 0.8;   // of a viewpoint's scored views
    int min_pts = 30;
    double seen = 3.0, solid = 0.5;  // sightline counts for a solid cell
    uint64_t seed = 1;
};

struct GridBubble {
    int n[3] = {0, 0, 0};
    double origin[3] = {0, 0, 0};
    double axes[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};  // rows: grid axes
    double cell = 0.0;
    double up[3] = {0, 0, 1};
    std::vector<float> sdf;  // negative inside, C order
    bool empty() const { return sdf.empty(); }
};

// A parsed dataset's photos in its own frame (the training frame plus its
// centre), and its points there, x, y, z flat.
std::vector<BubbleCamera> bubble_cameras(const ::ParsedDataset& ds);
std::vector<double> bubble_points(const ::ParsedDataset& ds);

// Points are x, y, z flat, in the cameras' frame; `up` need not be unit.
// Empty without two cameras and some points. `log` gets a line per stage.
GridBubble build_grid_bubble(const std::vector<BubbleCamera>& cams,
                             const std::vector<double>& points, const double up[3],
                             const GridBubbleParams& p = {},
                             std::vector<std::string>* log = nullptr);

// bubble_grid.bin: a line of JSON, then a signed byte a cell of cell / 16.
std::string grid_bubble_bin(const GridBubble& g);
bool write_grid_bubble(const std::filesystem::path& path, const GridBubble& g);

}  // namespace dsparse
