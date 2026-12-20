#pragma once

// How the per-cell optimizers treat the lobe cells of a features_sh row
// (core/ColorBasis.h, SbOptimCells): their own rate, no colour trust region
// and no regularizer, except FPBO's opt-in ones below.

#include "shaders/spherical_beta.slang"

static const uint kSbNoLobes = 0xffffffffu;

// Gradient of 0.5 * w * softplus(x)^2 on amplitude cell i (of a lobe's six).
[ForceInline]
float sb_amp_reg_grad(int i, float x, float w) {
    if (i >= 3 || !(w > 0.0f)) return 0.0f;
    return w * sb_softplus(x) / (1.0f + exp(-kSbSoftplusBeta * x));
}

// Amplitude-penalty scale from the linear light a lobe adds to its base: copying the
// base's hue costs, whiter light more (white in 0..1 softens that), dark bases little.
float3 sb_srgb_decode(float3 x) {
    return select(x < 0.04045f, x * (1.0f / 12.92f), pow((x + 0.055f) * (1.0f / 1.055f), float3(2.4f)));
}

float sb_color_reg_scale(float3 lobe, float3 base, float white) {
    const float3 b = saturate(base), bl = sb_srgb_decode(b);
    const float3 add = max(sb_srgb_decode(saturate(b + lobe)) - bl, 0.0f);
    const float as = add.x + add.y + add.z, bs = bl.x + bl.y + bl.z;
    if (!(as > 1e-6f) || !(bs > 1e-6f)) return 0.0f;
    const float3 d = abs(add / as - bl / bs), w = abs(add / as - 1.0f / 3.0f);
    const float hue = max(1.0f - (d.x + d.y + d.z), 0.0f);     // 1 same, 0 from L1 1 apart
    const float whiteness = 1.0f - 0.75f * (w.x + w.y + w.z);  // 1 white, 0 primary
    const float bright = bs / (bs + as);
    return hue * (1.0f - white * (1.0f - whiteness)) * bright * bright;
}

// Sharpness cell (i = 5) held at or above beta_min: no broader lobes.
[ForceInline]
float sb_floor(int i, float x, float beta_min) {
    return i == 5 ? max(x, beta_min) : x;
}
