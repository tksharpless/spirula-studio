// The far and background-class opacity penalties (SplatVisitState::far_*,
// bg_*) through fused_optim_3dgs_geometry: at full weight each must move
// opacity exactly as an opacity_reg of the same size, and not at all where
// it is off. Also checks both weights on the host.

#include <kernels/optim/Optimizer.cuh>

#include <cmath>
#include <cstdio>
#include <vector>

using backend::MemcpyKind;

template <typename T>
static T* upload(const std::vector<T>& host) {
    T* d = (T*)backend::device_malloc(host.size() * sizeof(T));
    backend::memcpy_sync(d, host.data(), host.size() * sizeof(T),
                         MemcpyKind::HostToDevice);
    return d;
}

template <typename T>
static DeviceVector<T> dv(const void* p, int64_t n) {
    return DeviceVector<T>(std::make_tuple((uint64_t)p, (uint32_t)sizeof(T),
                                           std::vector<int64_t>{n, 1}));
}

static constexpr int64_t N = 1024;  // multiple of 256 (block reduces)

// Opacities after 4 steps with no data gradient, so only regularizers move them.
static std::vector<float> run(float mcmc_opacity, const SplatVisitState& visit) {
    std::vector<float> means(3 * N), quats(4 * N), scales(3 * N, -2.f), opacs(N),
        dc(3 * N), radii(N, 0.01f), zero(4 * N, 0.f);
    for (int64_t i = 0; i < N; i++) {
        means[3 * i] = 0.05f * (float)i;  // 0 to about 51 from the cameras
        quats[4 * i] = 1.f;
        opacs[i] = -1.f + 2.f * (float)(i % 7) / 6.f;
    }
    float* d_means = upload(means);
    float* d_quats = upload(quats);
    float* d_scales = upload(scales);
    float* d_opacs = upload(opacs);
    float* d_dc = upload(dc);
    float* d_radii = upload(radii);
    float* d_v[5];
    for (int a = 0; a < 5; a++) d_v[a] = upload(zero);
    float* d_g1[4], *d_g2[4];
    for (int a = 0; a < 4; a++) {
        d_g1[a] = upload(zero);
        d_g2[a] = upload(zero);
    }
    NonShQuantState nq{};
    GradQuantBuffers gq{};
    for (int step = 1; step <= 4; step++) {
        fused_optim_3dgs_geometry(
            N,
            dv<float3>(d_means, N), dv<float3>(d_v[0], N),
            dv<float3>(d_g1[0], N), dv<float3>(d_g2[0], N),
            dv<float4>(d_quats, N), dv<float4>(d_v[1], N),
            dv<float4>(d_g1[1], N), dv<float4>(d_g2[1], N),
            dv<float3>(d_scales, N), dv<float3>(d_v[2], N),
            dv<float3>(d_g1[2], N), dv<float3>(d_g2[2], N),
            dv<float>(d_opacs, N), dv<float>(d_v[3], N),
            dv<float>(d_g1[3], N), dv<float>(d_g2[3], N),
            dv<float3>(d_dc, N), dv<float3>(d_v[4], N),
            dv<float>(d_radii, N), DeviceVector<float>(),
            1.6e-4f, 1e-3f, 5e-3f, 5e-2f, 2.5e-3f,
            /*max_gauss_ratio=*/10.f, /*scale_reg=*/0.f,
            mcmc_opacity, /*mcmc_scale=*/0.f,
            0.f, 0.f, /*quat_norm=*/0.f, false,
            /*dc_reg=*/0.f, /*sh_reg=*/0.f,
            /*max_screen_size=*/0.3f, /*max_screen_size_penalty=*/0.f,
            /*scale_agnostic_mean=*/false, ColorTrustState{}, nq, visit, gq, {},
            step, DeviceVector<int32_t>(), /*grad_scale=*/1.f,
            /*zero_grad=*/false, {});
        backend::device_synchronize();
    }
    std::vector<float> out((size_t)N);
    backend::memcpy_sync(out.data(), d_opacs, (size_t)N * sizeof(float),
                         MemcpyKind::DeviceToHost);
    for (float* p : {d_means, d_quats, d_scales, d_opacs, d_dc, d_radii})
        backend::device_free(p);
    for (int a = 0; a < 5; a++) backend::device_free(d_v[a]);
    for (int a = 0; a < 4; a++) {
        backend::device_free(d_g1[a]);
        backend::device_free(d_g2[a]);
    }
    return out;
}

static int compare(const char* label, const std::vector<float>& a,
                   const std::vector<float>& b, int64_t from, int64_t to) {
    int64_t bad = 0;
    float worst = 0.f;
    for (int64_t i = from; i < to; i++) {
        const float d = std::fabs(a[i] - b[i]);
        worst = std::fmax(worst, d);
        bad += d > 1e-6f;
    }
    std::printf("%s %s (worst %.3g)\n", bad ? "FAIL" : "ok  ", label, worst);
    return bad ? 1 : 0;
}

int main() {
    int fails = 0;
    const float w = 0.05f;
    // Two camera clusters; the second, of radius 1, is at x = 3.
    const std::vector<float4> clusters = {{0.f, 0.f, 0.f, 0.f}, {3.f, 0.f, 0.f, 1.f}};
    float4* d_clusters = upload(clusters);

    SplatVisitState host_v;
    host_v.far_clusters = clusters.data();
    host_v.far_count = 2;
    host_v.far_weight = 1.f;
    host_v.far_near = 1.f;
    host_v.far_far = 3.f;
    // Distance bound min(|x|, |x - 3| - 1); at x = 6 it is 2, t = 0.5.
    const float got[] = {far_opacity_weight(host_v, 6.f, 0.f, 0.f),
                         far_opacity_weight(host_v, 2.5f, 0.f, 0.f),
                         far_opacity_weight(host_v, 9.f, 0.f, 0.f)};
    const bool host_ok = std::fabs(got[0] - 0.5f) < 1e-6f && got[1] == 0.f &&
                         std::fabs(got[2] - 1.f) < 1e-6f;
    std::printf("%s host smoothstep (%.4f %.4f %.4f)\n", host_ok ? "ok  " : "FAIL",
                got[0], got[1], got[2]);
    fails += host_ok ? 0 : 1;

    SplatVisitState far_v;
    far_v.far_clusters = d_clusters;
    far_v.far_count = 2;
    far_v.far_weight = w / (float)N;  // the engine divides by N
    // Full weight everywhere: the same as opacity_reg = w.
    far_v.far_near = -2.f;
    far_v.far_far = -1.f;
    fails += compare("full far weight equals opacity_reg", run(w, {}), run(0.f, far_v), 0, N);
    // Ramp from 10 to 20 on the bound x - 4: x < 14 (i < 280) untouched,
    // x > 24 (i > 480) as opacity_reg.
    far_v.far_near = 10.f;
    far_v.far_far = 20.f;
    const std::vector<float> ramp = run(0.f, far_v);
    fails += compare("inside far_near untouched", run(0.f, {}), ramp, 0, 270);
    fails += compare("past far_far equals opacity_reg", run(w, {}), ramp, 490, N);
    int64_t between = 0;
    const std::vector<float> none = run(0.f, {}), full = run(w, {});
    for (int64_t i = 290; i < 470; i++) {
        const float lo = std::fmin(none[i], full[i]), hi = std::fmax(none[i], full[i]);
        between += ramp[i] < lo - 1e-6f || ramp[i] > hi + 1e-6f || lo == hi;
    }
    std::printf("%s ramp lies between off and full\n", between ? "FAIL" : "ok  ");
    fails += between ? 1 : 0;

    // Background class: one bubble at the origin, blur measured from it too.
    // On the x axis parallax is 2 asin(r / x) and blur 2.35 e^-2 / x, so
    // blur / parallax tends to 0.159 / r whatever the distance.
    std::vector<float4> bubble = {{0.f, 0.f, 0.f, 0.5f}};
    SplatVisitState hb;
    hb.bg_bubbles = bubble.data();
    hb.bg_count = 1;
    hb.bg_weight = 1.f;
    const float bw[] = {bg_class_weight(hb, 0.3f, 0.f, 0.f, -2.f),
                        bg_class_weight(hb, 10.f, 0.f, 0.f, -2.f),
                        bg_class_weight(hb, 10.f, 0.f, 0.f, -4.f)};
    const bool bg_host_ok = bw[0] == 0.f && std::fabs(bw[1] - 1.f) < 1e-6f && bw[2] == 0.f;
    std::printf("%s host background class (%.4f %.4f %.4f)\n", bg_host_ok ? "ok  " : "FAIL",
                bw[0], bw[1], bw[2]);
    fails += bg_host_ok ? 0 : 1;

    float4* d_bubble = upload(bubble);
    SplatVisitState bg_v;
    bg_v.bg_bubbles = d_bubble;
    bg_v.bg_count = 1;
    bg_v.bg_weight = w / (float)N;
    // r = 0.5: ratio about 0.32, full past the near zone (x > 1); none inside the bubble.
    const std::vector<float> wide = run(0.f, bg_v);
    fails += compare("inside the bubble untouched", none, wide, 0, 10);
    fails += compare("blurred past the near zone equals opacity_reg", full, wide, 30, N);
    // r = 5: ratio about 0.03, below bg_lo, so detail everywhere.
    bubble[0].w = 5.f;
    backend::memcpy_sync(d_bubble, bubble.data(), sizeof(float4), MemcpyKind::HostToDevice);
    fails += compare("sharp splats untouched", none, run(0.f, bg_v), 0, N);

    backend::device_free(d_bubble);
    backend::device_free(d_clusters);
    std::printf("far_opacity_reg_test: %d failures\n", fails);
    return fails ? 1 : 0;
}
