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

// bg_class_weight in core/SplatVisitState.h; bubbles are (centre, radius).
[ForceInline]
float bg_class_weight(float4* bubbles, int count, float weight, float3 c0, float lo,
                      float hi, float near_par, float fp_ref, float3 mean, float3 log_scale) {
    if (count <= 0) return 0.0f;
    const float3 d = c0 - mean;
    const float dist = length(d);
    if (!(dist > 1e-6f)) return 0.0f;
    float amax = 0.0f;
    for (int k = 0; k < count; ++k) {
        const float4 c = bubbles[k];
        const float3 b = c.xyz - mean;
        const float dk = length(b);
        if (dk <= c.w) return 0.0f;
        const float cs = clamp(dot(b, d) / (dk * dist), -1.0f, 1.0f);
        amax = max(amax, acos(cs) + asin(min(c.w / dk, 1.0f)));
    }
    const float par = min(2.0f * amax, 3.14159265f);
    if (par >= near_par) return 0.0f;
    const float blur = 2.35f * exp(max(log_scale.x, max(log_scale.y, log_scale.z))) / dist;
    float t = saturate((blur / par - lo) / (hi - lo));
    float fp = 1.0f;
    if (fp_ref > 0.0f) fp = min((blur / fp_ref) * (blur / fp_ref), 16.0f);
    return weight * t * t * (3.0f - 2.0f * t) * fp;
}
