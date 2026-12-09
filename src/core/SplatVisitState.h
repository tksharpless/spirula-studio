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
};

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
