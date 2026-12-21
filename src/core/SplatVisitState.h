#pragma once

// Per-splat render bookkeeping: renders since creation or last split (low 16
// bits) | steps since last render (high 16 bits), both saturating. Rendered
// means a nonzero world opacity gradient, which excludes occluded and masked
// splats. Bit layout must match backend/vulkan/shaders/visit.slang.

#include "backend/api/BackendTypes.h"

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define SS_VISIT_FN __host__ __device__ __forceinline__
#else
#define SS_VISIT_FN inline
#endif

struct SplatVisitState {
    uint32_t* counters           = nullptr;  // [N], null = off
    bool      skip_unrendered_reg = false;   // per-splat regularizers only on rendered splats
    // Opacity penalty far from the cameras: clusters of camera centres as
    // (centre, radius), null = off. far_weight is per splat, already over N.
    const float4* far_clusters = nullptr;
    int32_t   far_count  = 0;
    float     far_weight = 0.0f, far_near = 0.0f, far_far = 1.0f;
    // Background class: bubbles (centre, radius) filling the view volume,
    // null = off. bg_near is the parallax (rad) from which a splat counts as near.
    const float4* bg_bubbles = nullptr;
    int32_t   bg_count  = 0;
    float     bg_weight = 0.0f, bg_cx = 0.0f, bg_cy = 0.0f, bg_cz = 0.0f;
    float     bg_lo = 0.05f, bg_hi = 0.2f, bg_near = 1.0472f, bg_fp_ref = 0.0f;
    // Opacity penalty inside the grid Bubble: bubble_opacity_weight's grid,
    // null = off; bubble_margin in training units.
    const float* bubble_grid = nullptr;
    float     bubble_weight = 0.0f, bubble_margin = 0.0f;
    // Lobes: L2 on activated amplitudes, per splat over N; floor on the
    // sharpness cell (exponent 4 e^beta), -3e38 off.
    float     sb_reg_weight = 0.0f, sb_beta_min = -3.0e38f;
    float     sb_color_weight = 0.0f, sb_color_white = 0.5f;
    float     sb_depth_decay = 0.0f;
    float     sb_depth_power = 1.0f;
};

// Grid Bubble: header nx, ny, nz, cell edge, a 3x3 matrix and offset to cell indices,
// the trim weight (of bubble_weight), its start distance and the cameras' centre;
// then signed distance per cell, negative inside, x slowest.
constexpr int kBubbleHeader = 21;

// The far penalty's opacity weight at `mean`. min(|x - c| - r) bounds the
// distance to the nearest camera from below; a smoothstep from far_near to
// far_far takes the weight from 0 to far_weight. Mirrored in visit.slang.
SS_VISIT_FN float far_opacity_weight(const SplatVisitState& v, float x, float y, float z) {
    if (v.far_count <= 0) return 0.0f;
    float d = 3.0e38f;
    for (int32_t k = 0; k < v.far_count; ++k) {
        const float4 c = v.far_clusters[k];
        const float dx = x - c.x, dy = y - c.y, dz = z - c.z;
        d = fminf(d, sqrtf(dx * dx + dy * dy + dz * dz) - c.w);
    }
    float t = (d - v.far_near) / (v.far_far - v.far_near);
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    return v.far_weight * t * t * (3.0f - 2.0f * t);
}

// The background class's opacity weight. Parallax is the angle the bubbles
// span seen from the splat; blur is its long axis's FWHM over its distance
// from (bg_cx, bg_cy, bg_cz). Mirrored in visit.slang.
SS_VISIT_FN float bg_class_weight(const SplatVisitState& v, float x, float y, float z,
                                  float max_log_scale) {
    if (v.bg_count <= 0) return 0.0f;
    const float dx = v.bg_cx - x, dy = v.bg_cy - y, dz = v.bg_cz - z;
    const float dist = sqrtf(dx * dx + dy * dy + dz * dz);
    if (!(dist > 1e-6f)) return 0.0f;
    float amax = 0.0f;
    for (int32_t k = 0; k < v.bg_count; ++k) {
        const float4 c = v.bg_bubbles[k];
        const float bx = c.x - x, by = c.y - y, bz = c.z - z;
        const float dk = sqrtf(bx * bx + by * by + bz * bz);
        if (dk <= c.w) return 0.0f;
        const float cs = fminf(fmaxf((bx * dx + by * dy + bz * dz) / (dk * dist), -1.0f), 1.0f);
        amax = fmaxf(amax, acosf(cs) + asinf(fminf(c.w / dk, 1.0f)));
    }
    const float par = fminf(2.0f * amax, 3.14159265f);
    if (par >= v.bg_near) return 0.0f;
    const float blur = 2.35f * expf(max_log_scale) / dist;
    float t = (blur / par - v.bg_lo) / (v.bg_hi - v.bg_lo);
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    float fp = 1.0f;
    if (v.bg_fp_ref > 0.0f) fp = fminf((blur / v.bg_fp_ref) * (blur / v.bg_fp_ref), 16.0f);
    return v.bg_weight * t * t * (3.0f - 2.0f * t) * fp;
}

// The Bubble is free space kept conservatively clear of walls and things, so
// a splat centred in it is a floater: no weight within bubble_margin of its
// boundary, full at twice that depth. Mirrored in visit.slang.
SS_VISIT_FN float bubble_opacity_weight(const SplatVisitState& v, float x, float y, float z) {
    const float* g = v.bubble_grid;
    if (!g || !(v.bubble_weight > 0.0f)) return 0.0f;
    const int n0 = (int)g[0], n1 = (int)g[1], n2 = (int)g[2];
    const int i = (int)floorf(g[4] * x + g[5] * y + g[6] * z + g[13]);
    const int j = (int)floorf(g[7] * x + g[8] * y + g[9] * z + g[14]);
    const int k = (int)floorf(g[10] * x + g[11] * y + g[12] * z + g[15]);
    // Off the grid or past the start, splats are trim beyond the walls: kept pale.
    const float trim = v.bubble_weight * g[16];
    if (i < 0 || j < 0 || k < 0 || i >= n0 || j >= n1 || k >= n2) return trim;
    const float depth = -g[kBubbleHeader + ((int64_t)i * n1 + j) * n2 + k];
    float t = (depth - v.bubble_margin) / fmaxf(v.bubble_margin, 1e-6f);
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    float u = (-depth - g[17]) / g[3];
    u = fminf(fmaxf(u, 0.0f), 1.0f);
    return v.bubble_weight * t * t * (3.0f - 2.0f * t) + trim * u * u * (3.0f - 2.0f * u);
}

// The background-driven opacity terms, added to opacity_reg's weight.
SS_VISIT_FN float bg_opacity_weight(const SplatVisitState& v, float x, float y, float z,
                                    float sx, float sy, float sz) {
    return far_opacity_weight(v, x, y, z) +
           bg_class_weight(v, x, y, z, fmaxf(sx, fmaxf(sy, sz))) +
           bubble_opacity_weight(v, x, y, z);
}

SS_VISIT_FN uint32_t visit_step(uint32_t c, bool rendered) {
    uint32_t renders = c & 0xffffu, streak = c >> 16;
    if (rendered) {
        renders = renders < 0xffffu ? renders + 1u : renders;
        streak = 0u;
    } else {
        streak = streak < 0xffffu ? streak + 1u : streak;
    }
    return renders | (streak << 16);
}
SS_VISIT_FN uint32_t visit_renders(uint32_t c) { return c & 0xffffu; }
SS_VISIT_FN uint32_t visit_unrendered_steps(uint32_t c) { return c >> 16; }
