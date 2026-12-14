// Cube skybox (Vulkan backend), the kernels of
// kernels/background/BackgroundCube.cu: rgb = max(base + delta + 0.5, 0),
// both cubes sampled bilinearly by world ray. The layout and lookup repeat
// core/Cubemap.h. The backward adds into the delta's gradient, one atomic per
// distinct texel a subgroup touches, and optionally into each texel's
// coverage and transmittance sums. Workgroups are 128x1 pixel-row segments
// (REQUIRE_FULL_SUBGROUPS, README subgroup rules); grid (ceil(W/128), H, B).

#define CudaDeviceExport ForceInline
#include "int64_compat.slang"
#include "shaders/projection_utils.slang"
#undef CudaDeviceExport
#include "atomic_float.slang"
#include "dist_spec.slang"
#include "skybox_grad.slang"

int cube_face(float3 d, out float s, out float t) {
    float3 a = abs(d);
    if (a.x >= a.y && a.x >= a.z) {
        float m = 1.0f / a.x;
        s = (d.x > 0.0f ? -d.z : d.z) * m;
        t = -d.y * m;
        return d.x > 0.0f ? 0 : 1;
    }
    if (a.y >= a.z) {
        float m = 1.0f / a.y;
        s = d.x * m;
        t = (d.y > 0.0f ? d.z : -d.z) * m;
        return d.y > 0.0f ? 2 : 3;
    }
    float m = 1.0f / a.z;
    s = (d.z > 0.0f ? d.x : -d.x) * m;
    t = -d.y * m;
    return d.z > 0.0f ? 4 : 5;
}

float3 cube_dir(int face, float s, float t) {
    switch (face) {
    case 0: return float3(1.0f, -t, -s);
    case 1: return float3(-1.0f, -t, s);
    case 2: return float3(s, 1.0f, t);
    case 3: return float3(s, -1.0f, -t);
    case 4: return float3(s, -t, 1.0f);
    default: return float3(-s, -t, -1.0f);
    }
}

int cube_texel(int n, int face, int i, int j) {
    if (i < 0 || i >= n || j < 0 || j >= n) {
        float s, t;
        float3 d = cube_dir(face, (2.0f * float(i) + 1.0f) / float(n) - 1.0f,
                            (2.0f * float(j) + 1.0f) / float(n) - 1.0f);
        face = cube_face(d, s, t);
        i = clamp(int(floor((s + 1.0f) * 0.5f * float(n))), 0, n - 1);
        j = clamp(int(floor((t + 1.0f) * 0.5f * float(n))), 0, n - 1);
    }
    return (face * n + j) * n + i;
}

void cube_taps(int n, float3 d, out int texel[4], out float weight[4]) {
    float s, t;
    int face = cube_face(d, s, t);
    float u = (s + 1.0f) * 0.5f * float(n) - 0.5f, v = (t + 1.0f) * 0.5f * float(n) - 0.5f;
    float fu = floor(u), fv = floor(v);
    int i = int(fu), j = int(fv);
    float a = u - fu, b = v - fv;
    texel[0] = cube_texel(n, face, i, j);
    texel[1] = cube_texel(n, face, i + 1, j);
    texel[2] = cube_texel(n, face, i, j + 1);
    texel[3] = cube_texel(n, face, i + 1, j + 1);
    weight[0] = (1.0f - a) * (1.0f - b);
    weight[1] = a * (1.0f - b);
    weight[2] = (1.0f - a) * b;
    weight[3] = a * b;
}

float3 cube_sample(float* cube, int n, float3 d) {
    int texel[4];
    float weight[4];
    cube_taps(n, d, texel, weight);
    float3 c = float3(0.0f);
    [ForceUnroll]
    for (int q = 0; q < 4; q++) {
        uint o = 3u * uint(texel[q]);
        c += weight[q] * float3(cube[o], cube[o + 1], cube[o + 2]);
    }
    return c;
}

[ForceInline]
bool _cube_finite(float v) {
    return (asuint(v) & 0x7f800000u) != 0x7f800000u;
}

#define _cube_ray(D) ray_ok = pixel_ray<D>(p.dist_coeffs, bi, p.camera_model, uv, raydir)

// The world ray of pixel (px, py) of batch image bi.
#define CUBE_PIXEL_RAY()                                                          \
    float* vm = p.viewmats + bi * 16;                                             \
    float3x3 R;                                                                   \
    [ForceUnroll] for (int r = 0; r < 3; r++)                                     \
        R[r] = float3(vm[4 * r + 0], vm[4 * r + 1], vm[4 * r + 2]);               \
    float4 intrin = p.intrins[bi];                                                \
    float2 uv = float2((float(px) + 0.5f - intrin.z) / intrin.x,                  \
                       (float(py) + 0.5f - intrin.w) / intrin.y);                 \
    float3 raydir = float3(0.0f);                                                 \
    bool ray_ok = false;                                                          \
    SS_DISPATCH_DIST(_cube_ray)

struct CubeFwdParams {  // 64 bytes: pushed directly
    float* viewmats;     // [B,16] row-major world->camera
    float4* intrins;     // [B] fx, fy, cx, cy
    float* dist_coeffs;  // [B,8] or fallback
    float* base;         // [6, base_n, base_n, 3]; unread when base_n is 0
    float* delta;        // [6, n, n, 3]
    float* out_img;      // [B,H,W,3]
    uint32_t width, height;
    uint32_t B;
    int camera_model;
    int base_n, n;
    uint32_t _pad0, _pad1;
};

[shader("compute")]
[numthreads(128, 1, 1)]
void background_cube_fwd(uint3 gtid: SV_DispatchThreadID, uniform CubeFwdParams p) {
    uint px = gtid.x, py = gtid.y, bi = gtid.z;
    if (px >= p.width || py >= p.height || bi >= p.B) return;
    uint pix = (bi * p.height + py) * p.width + px;
    CUBE_PIXEL_RAY()
    float3 color = float3(0.0f);
    if (ray_ok) {
        float3 d = transform_ray_d(R, raydir);
        color = cube_sample(p.delta, p.n, d);
        if (p.base_n > 0) color += cube_sample(p.base, p.base_n, d);
        color = max(color + 0.5f, float3(0.0f));
    }
    p.out_img[3 * pix] = color.x;
    p.out_img[3 * pix + 1] = color.y;
    p.out_img[3 * pix + 2] = color.z;
}

// The decide-once gate: header mh, mw, the transmittance floor's bits, then
// from [4] each batch image's view; cells from [16], low byte the photo's
// background map, bits 8-9 the decision (1 trains the skybox, 2 not).
float3 bg_gate(uint* gate, float t, uint b, uint x, uint y, uint W, uint H, float3 g) {
    uint mh = gate[0], mw = gate[1];
    uint mx = min(mw - 1u, x * mw / W), my = min(mh - 1u, y * mh / H);
    uint i = 16u + (gate[4u + b] * mh + my) * mw + mx;
    uint c = gate[i];
    if ((c >> 8) == 0u) {
        // First sight: any pixel that says no wins, and none trains yet.
        bool train = t > asfloat(gate[2]) && (c & 255u) >= 128u;
        InterlockedMax(gate[i], (c & 255u) | ((train ? 1u : 2u) << 8));
        return float3(0.0f);
    }
    return (c >> 8) == 1u ? g : float3(0.0f);
}

struct CubeBwdParams {  // 128 bytes: pushed directly
    float* viewmats;
    float4* intrins;
    float* dist_coeffs;
    float* out_color;     // the forward's, for the clamp
    float* v_render;      // skybox_image_grad's inputs
    float* transmittance;
    uint* draw_mask;
    float* v_delta;       // [6, n, n, 3] accumulated into
    float* vis;           // [6, n, n, 2] coverage, transmittance; used if has_vis
    uint32_t width, height;
    uint32_t B;
    int camera_model;
    int n;
    uint32_t draw, masked;
    int mask_h, mask_w;
    uint32_t has_vis;
    uint* gate;           // bg_gate's, used if has_gate
    uint32_t has_gate, _pad;
};

[shader("compute")]
[numthreads(128, 1, 1)]
void background_cube_bwd(uint3 gtid: SV_DispatchThreadID, uniform CubeBwdParams p) {
    uint px = gtid.x, py = gtid.y, bi = gtid.z;
    // No early return: every lane takes part in the subgroup sums below.
    bool live = px < p.width && py < p.height && bi < p.B;
    float3 g = float3(0.0f);
    float seen = 0.0f, shown = 0.0f;  // this pixel's coverage and transmittance
    int texel[4] = { 0, 0, 0, 0 };
    float weight[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (live) {
        uint pix = (bi * p.height + py) * p.width + px;
        g = skybox_image_grad(p.v_render, p.transmittance, p.draw != 0, p.masked != 0,
                              p.draw_mask, p.mask_w, p.mask_h, bi, px, py, p.width,
                              p.height, pix);
        if (p.has_gate != 0u)
            g = bg_gate(p.gate, p.transmittance[pix], bi, px, py, p.width, p.height, g);
        // dL/d(post-clamp) -> dL/d(pre-clamp): zero where the clamp kicked in.
        if (p.out_color[3 * pix] == 0.0f || !_cube_finite(g.x)) g.x = 0.0f;
        if (p.out_color[3 * pix + 1] == 0.0f || !_cube_finite(g.y)) g.y = 0.0f;
        if (p.out_color[3 * pix + 2] == 0.0f || !_cube_finite(g.z)) g.z = 0.0f;
        // Pixels the draw covered show no skybox, so count for neither.
        if (p.has_vis != 0 && !(p.draw != 0 && !(p.masked != 0 &&
                bg_mask_keeps_base(p.draw_mask, p.mask_w, p.mask_h, bi, px, py, p.width,
                                   p.height)))) {
            seen = 1.0f;
            shown = p.transmittance[pix];
        }
        if (any(g != float3(0.0f)) || seen != 0.0f) {
            CUBE_PIXEL_RAY()
            // The ray's gradient is dropped: the engine holds cameras fixed.
            if (ray_ok) cube_taps(p.n, transform_ray_d(R, raydir), texel, weight);
            else { g = float3(0.0f); seen = shown = 0.0f; }
        }
    }
    bool has = any(g != float3(0.0f)) || seen != 0.0f;
    uint lane = WaveGetLaneIndex();
    [ForceUnroll]
    for (int q = 0; q < 4; q++) {
        bool pending = has;
        // Each pass sums the lanes on the lowest pending texel and adds once.
        while (WaveActiveAnyTrue(pending)) {
            uint lead = WaveActiveMin(pending ? uint(texel[q]) : 0xffffffffu);
            bool mine = pending && uint(texel[q]) == lead;
            float3 s = WaveActiveSum(mine ? weight[q] * g : float3(0.0f));
            float2 v = WaveActiveSum(mine ? weight[q] * float2(seen, shown) : float2(0.0f));
            uint first = WaveActiveMin(mine ? lane : 0xffffffffu);
            if (lane == first) {
                if (any(s != float3(0.0f))) {
                    atomic_add_f32(&p.v_delta[3 * lead], s.x);
                    atomic_add_f32(&p.v_delta[3 * lead + 1], s.y);
                    atomic_add_f32(&p.v_delta[3 * lead + 2], s.z);
                }
                if (v.x != 0.0f) {
                    atomic_add_f32(&p.vis[2 * lead], v.x);
                    atomic_add_f32(&p.vis[2 * lead + 1], v.y);
                }
            }
            pending = pending && !mine;
        }
    }
}

struct CubeSmoothParams {  // 24 bytes: pushed directly
    float* delta;    // [6, n, n, 3]
    float* v_delta;  // accumulated into
    int n;
    float weight;
};

// v_delta += weight * sum over the 4 neighbours of (delta - neighbour).
// Grid (ceil(n * n / 128), 6): one face a row.
[shader("compute")]
[numthreads(128, 1, 1)]
void background_cube_smooth(uint3 gtid: SV_DispatchThreadID, uniform CubeSmoothParams p) {
    int n = p.n;
    if (int(gtid.x) >= n * n) return;
    int face = int(gtid.y), j = int(gtid.x) / n, i = int(gtid.x) % n;
    int k = face * n * n + int(gtid.x);
    int nb[4] = { cube_texel(n, face, i - 1, j), cube_texel(n, face, i + 1, j),
                  cube_texel(n, face, i, j - 1), cube_texel(n, face, i, j + 1) };
    float3 c = float3(p.delta[3 * k], p.delta[3 * k + 1], p.delta[3 * k + 2]);
    float3 lap = float3(0.0f);
    [ForceUnroll]
    for (int q = 0; q < 4; q++)
        lap += c - float3(p.delta[3 * nb[q]], p.delta[3 * nb[q] + 1], p.delta[3 * nb[q] + 2]);
    p.v_delta[3 * k] += p.weight * lap.x;
    p.v_delta[3 * k + 1] += p.weight * lap.y;
    p.v_delta[3 * k + 2] += p.weight * lap.z;
}

#undef _cube_ray

// Declared last: spec IDs follow declaration order (see dist_spec.slang).
[SpecializationConstant]
const int kDistortion = 0;
