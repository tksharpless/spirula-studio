#pragma once

// How the per-cell optimizers treat the lobe cells of a features_sh row
// (core/ColorBasis.h, SbOptimCells): their own rate, no colour trust region
// and no regularizer, except FPBO's opt-in pair below.

#include "shaders/spherical_beta.slang"

static const uint kSbNoLobes = 0xffffffffu;

// Gradient of 0.5 * w * softplus(x)^2 on amplitude cell i (of a lobe's six).
[ForceInline]
float sb_amp_reg_grad(int i, float x, float w) {
    if (i >= 3 || !(w > 0.0f)) return 0.0f;
    return w * sb_softplus(x) / (1.0f + exp(-kSbSoftplusBeta * x));
}

// Sharpness cell (i = 5) held at or above beta_min: no broader lobes.
[ForceInline]
float sb_floor(int i, float x, float beta_min) {
    return i == 5 ? max(x, beta_min) : x;
}
