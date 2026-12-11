// The cube skybox is Vulkan-only (backend/vulkan/kernels/BackgroundCube.cpp);
// these keep the CUDA build linking and refuse at run time.

#include "kernels/background/BackgroundCube.cuh"

#include <stdexcept>

static void _vulkan_only() {
    throw std::runtime_error("the cube skybox needs the Vulkan backend");
}


/*[AutoHeaderGeneratorExport]*/
void render_background_cube_forward(
    int w,
    int h,
    std::string camera_model,
    std::string distortion,
    TorchTensorView viewmats,            // [B, 4, 4] row-major world->camera
    TorchTensorView intrins,             // [B, 4]
    TorchTensorView dist_coeffs,         // [B, 8]; null/empty -> zeros
    int base_size,                       // 0: no base
    TorchTensorView base,                // [6, base_size, base_size, 3] (core/Cubemap.h)
    int size,
    TorchTensorView delta,               // [6, size, size, 3]
    TorchTensorView out_color            // [B, H, W, 3]
) {
    _vulkan_only();
}


/*[AutoHeaderGeneratorExport]*/
void render_background_cube_backward(
    int w,
    int h,
    std::string camera_model,
    std::string distortion,
    TorchTensorView viewmats,
    TorchTensorView intrins,
    TorchTensorView dist_coeffs,
    int size,
    TorchTensorView out_color,           // the forward's output, for the clamp
    const SkyboxImageGrad& grad,         // dL/d out_color
    TorchTensorView v_delta,             // [6, size, size, 3] accumulated into
    TorchTensorView vis                  // [6, size, size, 2] coverage, transmittance
                                         // summed over pixels into; null: skipped
) {
    _vulkan_only();
}


/*[AutoHeaderGeneratorExport]*/
void background_cube_smooth_grad(
    int size,
    TorchTensorView delta,               // [6, size, size, 3]
    float weight,                        // per neighbour pair
    TorchTensorView v_delta              // accumulated into
) {
    _vulkan_only();
}
