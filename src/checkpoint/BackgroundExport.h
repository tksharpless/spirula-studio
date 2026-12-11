#pragma once

#include "backend/api/BackendTypes.h"

#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <vector>

namespace ckpt {

// The (degree + 1)^2 real SH at `dir` (degree <= 4), index l * l + l + m,
// signs as gsplat's.
void sh_basis(int degree, float3 dir, float* out);
float3 eval_sh_direction(int degree, float3 dir, float3 dc, const float3* coeffs);

// color_matrix is an optional row-major working-gamut to Rec.709 transform.
// The image is in the training axes (+Y up, +Z at the centre), or with y_up
// upright as SuperSplat shows the Y-up PLY: native +Z up, -Y at the centre.
bool render_background_sh_equirectangular(const float3* coeffs, int degree,
                                          int width, int height,
                                          std::vector<uint8_t>& out_rgb8,
                                          int transfer = 0,
                                          bool is_linear = false,
                                          const float* color_matrix = nullptr,
                                          bool y_up = false);

// Missing color metadata leaves the caller's transfer and linear defaults intact.
bool load_background_sh(const std::filesystem::path& ckpt_dir,
                        int& out_degree,
                        std::vector<float3>& out_coeffs,
                        int& out_transfer,
                        bool& out_is_linear,
                        std::vector<float>* out_color_matrix = nullptr);

// A trained skybox as a checkpoint stores it: SH coefficient rows, the
// spherical Voronoi parameters (core/SphericalVoronoi.h), or a cube's delta
// and base (core/Cubemap.h).
struct Skybox {
    enum class Format { Sh, Sv, Cube } format = Format::Sh;
    int size = 0;             // SH degree, SV cell count, or cube face size
    int sv_version = 0;       // sv_version_of(state.json's background mode)
    int base_size = 0;        // cube: base face size, 0 none
    std::vector<float> data;  // SH: (degree + 1)^2 RGB rows; SV: 7 floats a cell; cube: delta
    std::vector<float> base;  // cube: the base
};

// A cube of face `size` from an 8-bit equirectangular image in training axes
// (alpha below half unseen; unseen texels take a degree-2 SH fit), in the
// working space before the +0.5, gamut not inverted.
bool cube_from_equirectangular(const uint8_t* pixels, int width, int height, int channels,
                               int size, int transfer, bool is_linear,
                               std::vector<float>& out);

// SH rows ((degree + 1)^2 RGB, as Skybox::data, degree <= 4) fitting the same
// image by least squares, before the +0.5; pixels with alpha below half are
// left out.
bool sh_from_equirectangular(const uint8_t* pixels, int width, int height, int channels,
                             int degree, int transfer, bool is_linear,
                             std::vector<float>& out);

// The height background.webp is written at: at least min_height, and for a cube
// twice its larger face, so the panorama keeps the cube's detail (at most 8192).
int skybox_export_height(bool cube, int size, int base_size, int min_height);
inline int skybox_export_height(const Skybox& sky, int min_height) {
    return skybox_export_height(sky.format == Skybox::Format::Cube, sky.size, sky.base_size,
                                min_height);
}

bool render_skybox_equirectangular(const Skybox& sky, int width, int height,
                                   std::vector<uint8_t>& out_rgb8, int transfer = 0,
                                   bool is_linear = false, const float* color_matrix = nullptr,
                                   bool y_up = false);

// Every sky image carries this chunk naming its frame (viewer/js/main.js
// reads it too).
inline constexpr char kSkyFrameTag[4] = {'S', 'P', 'R', 'L'};
inline constexpr const char* kSkyFrameYUp = "sky_frame supersplat_y_up";
inline constexpr const char* kSkyFrameTraining = "sky_frame training_axes";

// How a sky image Spirula wrote is laid out, from the bytes of `file`: by its
// tag, else training axes if an older untagged background.webp. Other: not ours.
enum class SkyImageFrame { Other, Training, YUp };
SkyImageFrame sky_image_frame(const std::filesystem::path& file, const uint8_t* data,
                              size_t size);

bool export_skybox_webp(std::ostream& out, const Skybox& sky, int width, int height,
                        int transfer, bool is_linear, const float* color_matrix,
                        bool y_up = false);

// Any format; the same colour metadata rules as load_background_sh.
bool load_skybox(const std::filesystem::path& ckpt_dir, Skybox& out, int& out_transfer,
                 bool& out_is_linear, std::vector<float>* out_color_matrix = nullptr);

// height 0: skybox_export_height with a floor of 512; width 0: twice the height.
bool export_background_from_checkpoint(const std::filesystem::path& ckpt_dir,
                                       const std::filesystem::path& out_path = "",
                                       int width = 0, int height = 0,
                                       bool y_up = false);

}  // namespace ckpt
