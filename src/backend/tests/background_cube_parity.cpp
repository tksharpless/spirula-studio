// Cube skybox kernels against a CPU reference built on core/Cubemap.h:
// the forward over pinhole and fisheye rays with and without a base cube, the
// backward's delta gradient from a render gradient, transmittance and draw
// mask, with its per-texel coverage and transmittance sums, and the Laplacian
// smoothing term. `bench` times the forward and
// backward at a few resolutions. Vulkan only (the CUDA stubs throw).
//
//   ./background_cube_parity check | bench

#include <backend/tests/DistortionFixture.h>
#include <core/Cubemap.h>
#include <kernels/background/BackgroundCube.cuh>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using backend::MemcpyKind;

namespace {

template <typename T>
T* upload(const std::vector<T>& host) {
    T* d = (T*)backend::device_malloc(std::max<size_t>(host.size(), 1) * sizeof(T));
    if (!host.empty())
        backend::memcpy_sync(d, host.data(), host.size() * sizeof(T), MemcpyKind::HostToDevice);
    return d;
}

std::vector<float> download(const float* d, int64_t n) {
    std::vector<float> h((size_t)n);
    backend::memcpy_sync(h.data(), d, n * sizeof(float), MemcpyKind::DeviceToHost);
    return h;
}

TorchTensorView ttv(const void* p, std::vector<int64_t> shape) {
    return std::make_tuple((uint64_t)p, (uint32_t)4, std::move(shape));
}

struct Camera {
    std::string model;
    std::vector<float> viewmats, intrins;
};

Camera make_cameras(const std::string& model, int B, int W, int H, float focal, std::mt19937& rng) {
    std::uniform_real_distribution<float> yaw(-3.14159f, 3.14159f), pitch(-1.4f, 1.4f);
    Camera c;
    c.model = model;
    for (int b = 0; b < B; b++) {
        const float y = yaw(rng), x = pitch(rng);
        const float cy = std::cos(y), sy = std::sin(y), cx = std::cos(x), sx = std::sin(x);
        const float R[9] = {cy, 0, sy, sx * sy, cx, -sx * cy, -cx * sy, sx, cx * cy};
        const float vm[16] = {R[0], R[1], R[2], 0.3f, R[3], R[4], R[5], -0.2f,
                              R[6], R[7], R[8], 1.0f, 0, 0, 0, 1};
        c.viewmats.insert(c.viewmats.end(), vm, vm + 16);
        const float in[4] = {focal * W, focal * W, 0.5f * W + 3.0f, 0.5f * H - 2.0f};
        c.intrins.insert(c.intrins.end(), in, in + 4);
    }
    return c;
}

// The world ray (pinhole or equidistant fisheye), unit length.
void cpu_ray(const Camera& c, int b, int px, int py, float d[3]) {
    const float* vm = &c.viewmats[16 * b];
    const float* in = &c.intrins[4 * b];
    const double u = (px + 0.5 - in[2]) / in[0], v = (py + 0.5 - in[3]) / in[1];
    double cam[3] = {u, v, 1.0};
    if (c.model == "FISHEYE") {
        const double r = std::sqrt(u * u + v * v);
        const double s = r < 1e-3 ? 1.0 - r * r / 6.0 : std::sin(r) / r;
        cam[0] = u * s; cam[1] = v * s; cam[2] = std::cos(r);
    }
    const double n = std::sqrt(cam[0] * cam[0] + cam[1] * cam[1] + cam[2] * cam[2]);
    for (int i = 0; i < 3; i++)
        d[i] = (float)((vm[i] * cam[0] + vm[4 + i] * cam[1] + vm[8 + i] * cam[2]) / n);
}

std::vector<float> random_cube(int n, float amp, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(-amp, amp);
    std::vector<float> c(18 * (size_t)n * n);
    for (float& v : c) v = u(rng);
    return c;
}

struct Case {
    const char* model;
    int B, W, H, n, base_n;
    bool mask;
};

int check_case(const Case& k, std::mt19937& rng) {
    const int B = k.B, W = k.W, H = k.H;
    const int64_t pix = (int64_t)B * H * W;
    const Camera cam = make_cameras(k.model, B, W, H, std::strcmp(k.model, "FISHEYE") ? 0.6f : 0.3f, rng);
    const std::vector<float> delta = random_cube(k.n, 0.3f, rng);
    const std::vector<float> base = k.base_n ? random_cube(k.base_n, 0.4f, rng) : std::vector<float>{};
    std::uniform_real_distribution<float> u(-1.0f, 1.0f), t01(0.0f, 1.0f);
    std::vector<float> v(pix * 3), T(pix);
    for (float& x : v) x = u(rng);
    for (float& x : T) x = t01(rng);
    const int mask_h = k.mask ? H / 3 + 1 : 0, mask_w = k.mask ? W / 3 + 1 : 0;
    std::vector<uint8_t> mask((size_t)B * mask_h * mask_w);
    for (auto& m : mask) m = (rng() & 1) ? 2 : 0;

    float* d_vm = upload(cam.viewmats);
    float* d_in = upload(cam.intrins);
    float* d_delta = upload(delta);
    float* d_base = upload(base);
    float* d_out = upload(std::vector<float>(pix * 3, -1.0f));
    float* d_v = upload(v);
    float* d_T = upload(T);
    uint8_t* d_mask = k.mask ? upload(mask) : nullptr;
    float* d_g = upload(std::vector<float>(delta.size(), 0.0f));
    const int64_t nv = 12LL * k.n * k.n;
    float* d_vis = upload(std::vector<float>(nv, 0.0f));
    const auto dist_tv = ttv(nullptr, {0, (int64_t)kCameraDistortionParams});
    const int64_t nd = (int64_t)delta.size();
    render_background_cube_forward(W, H, cam.model, "NONE", ttv(d_vm, {B, 4, 4}), ttv(d_in, {B, 4}),
                                   dist_tv, k.base_n, ttv(d_base, {(int64_t)base.size()}), k.n,
                                   ttv(d_delta, {nd}), ttv(d_out, {B, H, W, 3}));
    SkyboxImageGrad g;
    g.v_render = d_v;
    g.transmittance = d_T;
    g.draw = k.mask ? 1 : 0;
    g.draw_mask = d_mask;
    g.mask_h = mask_h;
    g.mask_w = mask_w;
    render_background_cube_backward(W, H, cam.model, "NONE", ttv(d_vm, {B, 4, 4}), ttv(d_in, {B, 4}),
                                    dist_tv, k.n, ttv(d_out, {B, H, W, 3}), g, ttv(d_g, {nd}),
                                    ttv(d_vis, {nv}));
    backend::device_synchronize();
    const std::vector<float> rgb = download(d_out, pix * 3), grad = download(d_g, nd);
    const std::vector<float> vis = download(d_vis, nv);
    for (float* p : {d_vm, d_in, d_delta, d_base, d_out, d_v, d_T, d_g, d_vis}) backend::device_free(p);
    if (d_mask) backend::device_free(d_mask);

    // CPU reference.
    std::vector<double> ref_grad(delta.size(), 0.0), ref_vis(nv, 0.0);
    double fwd_err = 0.0;
    int64_t fwd_off = 0;
    for (int b = 0; b < B; b++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                const int64_t i = ((int64_t)b * H + y) * W + x;
                float d[3], c[3] = {0.5f, 0.5f, 0.5f};
                cpu_ray(cam, b, x, y, d);
                cube_sample_add(delta.data(), k.n, d[0], d[1], d[2], c);
                if (k.base_n) cube_sample_add(base.data(), k.base_n, d[0], d[1], d[2], c);
                double e = 0.0;
                for (int ch = 0; ch < 3; ch++) {
                    c[ch] = std::max(c[ch], 0.0f);
                    e = std::max(e, (double)std::fabs(c[ch] - rgb[3 * i + ch]));
                }
                if (e > 1e-4) ++fwd_off;
                else fwd_err = std::max(fwd_err, e);
                if (k.mask) {
                    const float fx = (x + 0.5f) * mask_w / W - 0.5f, fy = (y + 0.5f) * mask_h / H - 0.5f;
                    const int mx = std::clamp((int)std::floor(fx + 0.5f), 0, mask_w - 1);
                    const int my = std::clamp((int)std::floor(fy + 0.5f), 0, mask_h - 1);
                    if (!(mask[((size_t)b * mask_h + my) * mask_w + mx] & 2)) continue;
                }
                const CubeTaps taps = cube_taps(k.n, d[0], d[1], d[2]);
                for (int q = 0; q < 4; q++) {
                    ref_vis[2 * taps.texel[q]] += taps.weight[q];
                    ref_vis[2 * taps.texel[q] + 1] += taps.weight[q] * T[i];
                }
                for (int q = 0; q < 4; q++)
                    for (int ch = 0; ch < 3; ch++)
                        if (rgb[3 * i + ch] != 0.0f)
                            ref_grad[3 * taps.texel[q] + ch] += taps.weight[q] * T[i] * v[3 * i + ch];
            }
    double gmax = 1e-6, gerr = 0.0;
    for (size_t j = 0; j < grad.size(); j++) {
        gmax = std::max(gmax, std::fabs(ref_grad[j]));
        gerr = std::max(gerr, std::fabs(ref_grad[j] - grad[j]));
    }
    double vmax = 1e-6, verr = 0.0;
    for (size_t j = 0; j < vis.size(); j++) {
        vmax = std::max(vmax, std::fabs(ref_vis[j]));
        verr = std::max(verr, std::fabs(ref_vis[j] - vis[j]));
    }
    // A ray on a cube edge may round onto the other face, where the lookup
    // steps near the corners: up to 1% of pixels at 3 texels a face.
    const bool ok = fwd_off * 100 <= pix && gerr < 2e-3 * gmax && verr < 2e-3 * vmax;
    std::printf("  %-8s B%d %4dx%-4d n=%-3d base=%-3d mask=%d: forward max %.2e (%lld px off), "
                "gradient max %.2e of %.2e, visibility max %.2e of %.2e %s\n", k.model, B, W,
                H, k.n, k.base_n, (int)k.mask, fwd_err, (long long)fwd_off, gerr, gmax, verr, vmax,
                ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}

int check_smooth(std::mt19937& rng) {
    const int n = 9;
    const std::vector<float> delta = random_cube(n, 1.0f, rng);
    std::vector<float> v0 = random_cube(n, 0.1f, rng);
    float* d_delta = upload(delta);
    float* d_v = upload(v0);
    const int64_t nd = (int64_t)delta.size();
    background_cube_smooth_grad(n, ttv(d_delta, {nd}), 0.25f, ttv(d_v, {nd}));
    backend::device_synchronize();
    const std::vector<float> got = download(d_v, nd);
    backend::device_free(d_delta);
    backend::device_free(d_v);
    double err = 0.0;
    for (int face = 0; face < 6; face++)
        for (int j = 0; j < n; j++)
            for (int i = 0; i < n; i++) {
                const int k = (face * n + j) * n + i;
                const int nb[4] = {cube_texel(n, face, i - 1, j), cube_texel(n, face, i + 1, j),
                                   cube_texel(n, face, i, j - 1), cube_texel(n, face, i, j + 1)};
                for (int c = 0; c < 3; c++) {
                    float lap = 0.0f;
                    for (int q = 0; q < 4; q++) lap += delta[3 * k + c] - delta[3 * nb[q] + c];
                    err = std::max(err, (double)std::fabs(v0[3 * k + c] + 0.25f * lap - got[3 * k + c]));
                }
            }
    const bool ok = err < 1e-5;
    std::printf("  smooth n=%d: max %.2e %s\n", n, err, ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}

// Every texel's neighbours across a face edge lie next to it on the sphere.
int check_seams() {
    const int n = 16;
    double worst = 0.0;
    auto centre = [&](int k, float d[3]) {
        const int face = k / (n * n), j = (k / n) % n, i = k % n;
        cube_dir(face, (2.0f * i + 1.0f) / n - 1.0f, (2.0f * j + 1.0f) / n - 1.0f, d[0], d[1], d[2]);
        const float l = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        for (int a = 0; a < 3; a++) d[a] /= l;
    };
    for (int k = 0; k < 6 * n * n; k++) {
        const int face = k / (n * n), j = (k / n) % n, i = k % n;
        float a[3];
        centre(k, a);
        for (int nb : {cube_texel(n, face, i - 1, j), cube_texel(n, face, i + 1, j),
                       cube_texel(n, face, i, j - 1), cube_texel(n, face, i, j + 1)}) {
            float b[3];
            centre(nb, b);
            worst = std::max(worst, std::acos(std::clamp(a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
                                                         -1.0f, 1.0f)) * 180.0 / 3.14159265);
        }
    }
    // Texels are at most ~7.2 deg apart at n = 16; a wrong seam is ~90 deg away.
    const bool ok = worst < 9.0;
    std::printf("  seams n=%d: farthest neighbour %.2f deg %s\n", n, worst, ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}

int bench() {
    std::mt19937 rng(7);
    for (auto [W, H] : {std::pair{1920, 1080}, std::pair{3840, 2160}, std::pair{6336, 9504}}) {
        const Camera cam = make_cameras("PINHOLE", 1, W, H, 0.6f, rng);
        const int n = 32, base_n = 512;
        const std::vector<float> delta = random_cube(n, 0.3f, rng), base = random_cube(base_n, 0.3f, rng);
        const int64_t pix = (int64_t)H * W;
        float* d_vm = upload(cam.viewmats);
        float* d_in = upload(cam.intrins);
        float* d_delta = upload(delta);
        float* d_base = upload(base);
        float* d_out = upload(std::vector<float>(pix * 3, 0.0f));
        float* d_v = upload(std::vector<float>(pix * 3, 0.01f));
        float* d_T = upload(std::vector<float>(pix, 1.0f));
        float* d_g = upload(std::vector<float>(delta.size(), 0.0f));
        float* d_vis = upload(std::vector<float>(12LL * n * n, 0.0f));
        const auto dist_tv = ttv(nullptr, {0, (int64_t)kCameraDistortionParams});
        const int64_t nd = (int64_t)delta.size();
        SkyboxImageGrad g;
        g.v_render = d_v;
        g.transmittance = d_T;
        auto fwd = [&] {
            render_background_cube_forward(W, H, cam.model, "NONE", ttv(d_vm, {1, 4, 4}), ttv(d_in, {1, 4}),
                                           dist_tv, base_n, ttv(d_base, {(int64_t)base.size()}), n,
                                           ttv(d_delta, {nd}), ttv(d_out, {1, H, W, 3}));
        };
        auto bwd = [&] {
            render_background_cube_backward(W, H, cam.model, "NONE", ttv(d_vm, {1, 4, 4}), ttv(d_in, {1, 4}),
                                            dist_tv, n, ttv(d_out, {1, H, W, 3}), g, ttv(d_g, {nd}),
                                            ttv(d_vis, {12LL * n * n}));
        };
        auto time = [&](auto f) {
            f();
            backend::device_synchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 20; r++) f();
            backend::device_synchronize();
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20;
        };
        std::printf("  %dx%d, delta %d, base %d: forward %.3f ms, backward %.3f ms\n", W, H, n, base_n,
                    time(fwd), time(bwd));
        for (float* p : {d_vm, d_in, d_delta, d_base, d_out, d_v, d_T, d_g, d_vis})
            backend::device_free(p);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "check";
    try {
        if (mode == "bench") return bench();
        std::mt19937 rng(1);
        int bad = check_seams() + check_smooth(rng);
        const Case cases[] = {
            {"PINHOLE", 2, 160, 96, 4, 0, false},  {"PINHOLE", 2, 160, 96, 32, 64, true},
            {"FISHEYE", 1, 200, 200, 8, 0, false}, {"FISHEYE", 2, 128, 160, 16, 48, true},
            {"PINHOLE", 1, 257, 131, 1, 3, false},
        };
        for (const Case& k : cases) bad += check_case(k, rng);
        std::printf(bad ? "background_cube_parity: %d FAILED\n" : "background_cube_parity: PASSED\n", bad);
        return bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "background_cube_parity: %s\n", e.what());
        return 1;
    }
}
