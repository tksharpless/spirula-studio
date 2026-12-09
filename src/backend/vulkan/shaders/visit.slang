#pragma once

// Per-splat render counters; bit layout must match core/SplatVisitState.h.
[ForceInline]
uint visit_step(uint c, bool rendered) {
    uint renders = c & 0xffffu, streak = c >> 16;
    if (rendered) {
        renders = renders < 0xffffu ? renders + 1u : renders;
        streak = 0u;
    } else {
        streak = streak < 0xffffu ? streak + 1u : streak;
    }
    return renders | (streak << 16);
}
[ForceInline]
uint visit_renders(uint c) { return c & 0xffffu; }
[ForceInline]
uint visit_unrendered_steps(uint c) { return c >> 16; }

// far_opacity_weight in core/SplatVisitState.h; clusters are (centre, radius).
[ForceInline]
float far_opacity_weight(float4* clusters, int count, float weight, float near,
                         float far, float3 mean) {
    if (count <= 0) return 0.0f;
    float d = 3.0e38f;
    for (int k = 0; k < count; ++k) {
        const float4 c = clusters[k];
        d = min(d, length(mean - c.xyz) - c.w);
    }
    float t = saturate((d - near) / (far - near));
    return weight * t * t * (3.0f - 2.0f * t);
}
