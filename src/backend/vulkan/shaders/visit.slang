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

// With trim on, a splat beyond the walls moves in inverse distance from the cameras'
// centre (radial steps times (r / grid half length)^2), keeping its angular size:
// new_mean adjusted, and the log scale change returned.
float trim_move(float* g, float weight, float3 mean, inout float3 new_mean) {
    if (weight <= 0.0f || g[16] <= 0.0f) return 0.0f;
    const int n0 = int(g[0]), n1 = int(g[1]), n2 = int(g[2]);
    const int i = int(floor(dot(float3(g[4], g[5], g[6]), mean) + g[13]));
    const int j = int(floor(dot(float3(g[7], g[8], g[9]), mean) + g[14]));
    const int k = int(floor(dot(float3(g[10], g[11], g[12]), mean) + g[15]));
    if (i >= 0 && j >= 0 && k >= 0 && i < n0 && j < n1 && k < n2 &&
        g[21 + (i * n1 + j) * n2 + k] < g[17])
        return 0.0f;
    const float3 c = float3(g[18], g[19], g[20]);
    const float r = max(length(mean - c), 1e-6f);
    const float3 e = (mean - c) / r;
    const float3 step = new_mean - mean;
    const float q = r / (0.5f * g[3] * float(max(n0, max(n1, n2))));
    const float gain = max(1.0f, q * q);
    const float dr = dot(step, e);
    const float moved = clamp(gain * dr, -0.5f * r, 0.5f * r);
    new_mean = mean + step + (moved - dr) * e;
    return log(max(length(new_mean - c), 1e-6f) / r);
}

// bubble_opacity_weight in core/SplatVisitState.h; the grid's layout is there.
[ForceInline]
float bubble_opacity_weight(float* g, float weight, float margin, float3 mean) {
    if (weight <= 0.0f) return 0.0f;
    const int n0 = int(g[0]), n1 = int(g[1]), n2 = int(g[2]);
    const int i = int(floor(dot(float3(g[4], g[5], g[6]), mean) + g[13]));
    const int j = int(floor(dot(float3(g[7], g[8], g[9]), mean) + g[14]));
    const int k = int(floor(dot(float3(g[10], g[11], g[12]), mean) + g[15]));
    const float trim = weight * g[16];
    if (i < 0 || j < 0 || k < 0 || i >= n0 || j >= n1 || k >= n2) return trim;
    const float depth = -g[21 + (i * n1 + j) * n2 + k];
    const float t = saturate((depth - margin) / max(margin, 1e-6f));
    const float u = saturate((-depth - g[17]) / g[3]);
    return weight * t * t * (3.0f - 2.0f * t) + trim * u * u * (3.0f - 2.0f * u);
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
