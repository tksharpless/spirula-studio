#pragma once

#include "core/Tensor.h"

#include "backend/api/BackendTypes.h"
#include "kernels/background/SkyboxImageGrad.h"
#include <cstdint>
#include <string>


/* == AUTO HEADER GENERATOR - DO NOT EDIT THIS LINE OR ANYTHING BELOW THIS LINE == */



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
);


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
);


void background_cube_smooth_grad(
    int size,
    TorchTensorView delta,               // [6, size, size, 3]
    float weight,                        // per neighbour pair
    TorchTensorView v_delta              // accumulated into
);
