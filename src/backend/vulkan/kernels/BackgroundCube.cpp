// Vulkan implementation of the cube skybox launch API
// (kernels/background/BackgroundCube.cuh); the device work is
// shaders/background_cube.slang.

#include <kernels/background/BackgroundCube.cuh>
#include <core/Common.cuh>
#include <core/Cubemap.h>

#include "backend/vulkan/kernels/KernelCommon.h"

namespace {

// Mirrors CubeFwdParams in shaders/background_cube.slang.
struct CubeFwdParams {
    uint64_t viewmats, intrins, dist_coeffs, base, delta, out_img;
    uint32_t width, height, B;
    int32_t camera_model, base_n, n;
    uint32_t _pad0, _pad1;
};
static_assert(sizeof(CubeFwdParams) == 6 * 8 + 8 * 4, "params layout must match the slang struct");

// Mirrors CubeBwdParams.
struct CubeBwdParams {
    uint64_t viewmats, intrins, dist_coeffs, out_color, v_render, transmittance, draw_mask,
        v_delta, vis;
    uint32_t width, height, B;
    int32_t camera_model, n;
    uint32_t draw, masked;
    int32_t mask_h, mask_w;
    uint32_t has_vis;
    uint64_t gate;
    uint32_t has_gate, _pad;
};
static_assert(sizeof(CubeBwdParams) == 10 * 8 + 12 * 4, "params layout must match the slang struct");

// Mirrors CubeSmoothParams.
struct CubeSmoothParams {
    uint64_t delta, v_delta;
    int32_t n;
    float weight;
};
static_assert(sizeof(CubeSmoothParams) == 2 * 8 + 2 * 4, "params layout must match the slang struct");

int64_t _count(const TorchTensorView& t, int64_t per_item) {
    int64_t n = 1;
    for (auto s : std::get<2>(t)) n *= s;
    return n / per_item;
}

void _check_cube(int n, const TorchTensorView& t, const char* who) {
    if (n < 1 || n > kCubeMaxSize || _count(t, 1) != 18LL * n * n)
        throw std::runtime_error(std::string(who) + ": a cube must hold 6 x size x size RGB texels");
}

int64_t _batch(const TorchTensorView& out_color, const TorchTensorView& viewmats,
               const TorchTensorView& intrins, int w, int h, const char* who) {
    const int64_t b = _count(out_color, (int64_t)h * w * 3);
    if (b * h * w == 0) return 0;
    if (_count(viewmats, 16) != b || _count(intrins, 4) != b)
        throw std::runtime_error(std::string(who) + ": batch dims disagree");
    if (b > 65535 || h > 65535) throw std::runtime_error(std::string(who) + ": grid too large");
    return b;
}

}  // namespace

/* API definitions matching kernels/background/BackgroundCube.cuh */

void render_background_cube_forward(
    int w,
    int h,
    std::string camera_model,
    std::string distortion,
    TorchTensorView viewmats,
    TorchTensorView intrins,
    TorchTensorView dist_coeffs,
    int base_size,
    TorchTensorView base,
    int size,
    TorchTensorView delta,
    TorchTensorView out_color
) {
    const char* who = "render_background_cube_forward";
    _check_cube(size, delta, who);
    if (base_size) _check_cube(base_size, base, who);
    const vkk::CamDistSpec cd = vkk::cam_dist_spec(camera_model, distortion, true);
    const int64_t b = _batch(out_color, viewmats, intrins, w, h, who);
    if (!b) return;
    CubeFwdParams p{};
    p.viewmats = std::get<0>(viewmats);
    p.intrins = std::get<0>(intrins);
    p.dist_coeffs = vkk::or_fallback(std::get<0>(dist_coeffs));
    p.base = vkk::or_fallback(base_size ? std::get<0>(base) : 0);
    p.delta = std::get<0>(delta);
    p.out_img = std::get<0>(out_color);
    p.width = (uint32_t)w;
    p.height = (uint32_t)h;
    p.B = (uint32_t)b;
    p.camera_model = (int32_t)cd.cam;
    p.base_n = base_size;
    p.n = size;
    vkk::dispatch("background_cube.background_cube_fwd", backend::vk::SpecList{cd.dist},
                  (uint32_t)((w + 127) / 128), (uint32_t)h, (uint32_t)b, &p, sizeof(p));
}

void render_background_cube_backward(
    int w,
    int h,
    std::string camera_model,
    std::string distortion,
    TorchTensorView viewmats,
    TorchTensorView intrins,
    TorchTensorView dist_coeffs,
    int size,
    TorchTensorView out_color,
    const SkyboxImageGrad& grad,
    TorchTensorView v_delta,
    TorchTensorView vis
) {
    const char* who = "render_background_cube_backward";
    _check_cube(size, v_delta, who);
    const bool has_vis = std::get<0>(vis) != 0;
    if (has_vis && (std::get<1>(vis) != 4 || _count(vis, 1) != 12LL * size * size))
        throw std::runtime_error(std::string(who) + ": vis must be [6, size, size, 2] float");
    if (!grad.v_render || !grad.transmittance)
        throw std::runtime_error(std::string(who) + ": no image gradient");
    const vkk::CamDistSpec cd = vkk::cam_dist_spec(camera_model, distortion);
    const int64_t b = _batch(out_color, viewmats, intrins, w, h, who);
    if (!b) return;
    CubeBwdParams p{};
    p.viewmats = std::get<0>(viewmats);
    p.intrins = std::get<0>(intrins);
    p.dist_coeffs = vkk::or_fallback(std::get<0>(dist_coeffs));
    p.out_color = std::get<0>(out_color);
    p.v_render = (uint64_t)grad.v_render;
    p.transmittance = (uint64_t)grad.transmittance;
    p.draw_mask = vkk::or_fallback(grad.draw_mask);
    p.v_delta = std::get<0>(v_delta);
    p.vis = vkk::or_fallback(std::get<0>(vis));
    p.has_vis = has_vis ? 1u : 0u;
    p.width = (uint32_t)w;
    p.height = (uint32_t)h;
    p.B = (uint32_t)b;
    p.camera_model = (int32_t)cd.cam;
    p.n = size;
    p.draw = grad.draw ? 1u : 0u;
    p.masked = grad.draw && grad.draw_mask ? 1u : 0u;
    p.mask_h = grad.mask_h;
    p.mask_w = grad.mask_w;
    p.gate = vkk::or_fallback(grad.gate);
    p.has_gate = grad.gate ? 1u : 0u;
    vkk::dispatch("background_cube.background_cube_bwd", backend::vk::SpecList{cd.dist},
                  (uint32_t)((w + 127) / 128), (uint32_t)h, (uint32_t)b, &p, sizeof(p));
}

void background_cube_smooth_grad(
    int size,
    TorchTensorView delta,
    float weight,
    TorchTensorView v_delta
) {
    _check_cube(size, delta, "background_cube_smooth_grad");
    _check_cube(size, v_delta, "background_cube_smooth_grad");
    if (weight == 0.0f) return;
    CubeSmoothParams p{};
    p.delta = std::get<0>(delta);
    p.v_delta = std::get<0>(v_delta);
    p.n = size;
    p.weight = weight;
    vkk::dispatch("background_cube.background_cube_smooth", backend::vk::SpecList{0u},
                  (uint32_t)(((int64_t)size * size + 127) / 128), 6, 1, &p, sizeof(p));
}
