#include "checkpoint/BackgroundExport.h"

#include "core/CheckpointIO.h"
#include "core/ColorSpace.h"
#include "core/HardwareThreads.h"
#include "core/SphericalVoronoi.h"
#include "core/Cubemap.h"
#include "core/WebpReader.h"
#include "core/WebpWriter.h"
#include "checkpoint/Resume.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>

namespace fs = std::filesystem;

namespace ckpt {

constexpr int kShBasisMaxDegree = 4;

void sh_basis(int degree, float3 dir, float* out) {
    const float n = std::sqrt(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
    const float x = n > 1e-12f ? dir.x / n : 0.0f, y = n > 1e-12f ? dir.y / n : 0.0f;
    const float z = n > 1e-12f ? dir.z / n : 1.0f;
    // Re and Im of (x + iy)^m, and Legendre over (1 - z^2)^(m/2), by recurrence.
    float cm[kShBasisMaxDegree + 1], sm[kShBasisMaxDegree + 1];
    cm[0] = 1.0f; sm[0] = 0.0f;
    for (int m = 1; m <= degree; ++m) {
        cm[m] = x * cm[m - 1] - y * sm[m - 1];
        sm[m] = x * sm[m - 1] + y * cm[m - 1];
    }
    double pmm = 1.0;
    for (int m = 0; m <= degree; ++m) {
        if (m > 0) pmm *= 2 * m - 1;
        double p2 = 0.0, p1 = 0.0;
        for (int l = m; l <= degree; ++l) {
            const double p = l == m ? pmm : l == m + 1 ? z * (2 * m + 1) * pmm
                           : ((2 * l - 1) * z * p1 - (l + m - 1) * p2) / (l - m);
            p2 = p1; p1 = p;
            double ratio = 1.0;  // (l - m)! / (l + m)!
            for (int k = l - m + 1; k <= l + m; ++k) ratio /= k;
            const double k_lm = std::sqrt((2 * l + 1) / (4.0 * 3.14159265358979323846) * ratio);
            if (m == 0) {
                out[l * l + l] = (float)(k_lm * p);
            } else {
                const double s = (m & 1 ? -1.0 : 1.0) * std::sqrt(2.0) * k_lm * p;
                out[l * l + l + m] = (float)(s * cm[m]);
                out[l * l + l - m] = (float)(s * sm[m]);
            }
        }
    }
}

float3 eval_sh_direction(int degree, float3 dir, float3 dc, const float3* coeffs) {
    float3 colors = make_float3(0.2820947917738781f * dc.x,
                                0.2820947917738781f * dc.y,
                                0.2820947917738781f * dc.z);
    if (degree <= 0) return colors;

    float norm_sq = dir.x * dir.x + dir.y * dir.y + dir.z * dir.z;
    if (norm_sq <= 1e-12f) return colors;
    float inv_norm = 1.0f / std::sqrt(norm_sq);
    float x = dir.x * inv_norm;
    float y = dir.y * inv_norm;
    float z = dir.z * inv_norm;

    auto add = [](float3& c, float weight, float3 coeff) {
        c.x += weight * coeff.x;
        c.y += weight * coeff.y;
        c.z += weight * coeff.z;
    };

    float fTmp0A = 0.48860251190292f;
    add(colors, fTmp0A * -y, coeffs[0]);
    add(colors, fTmp0A *  z, coeffs[1]);
    add(colors, fTmp0A * -x, coeffs[2]);
    if (degree <= 1) return colors;

    float z2 = z * z;
    float fTmp0B = -1.092548430592079f * z;
    float fTmp1A = 0.5462742152960395f;
    float fC1 = x * x - y * y;
    float fS1 = 2.0f * x * y;
    float pSH6 = (0.9461746957575601f * z2 - 0.3153915652525201f);
    float pSH7 = fTmp0B * x;
    float pSH5 = fTmp0B * y;
    float pSH8 = fTmp1A * fC1;
    float pSH4 = fTmp1A * fS1;
    add(colors, pSH4, coeffs[3]);
    add(colors, pSH5, coeffs[4]);
    add(colors, pSH6, coeffs[5]);
    add(colors, pSH7, coeffs[6]);
    add(colors, pSH8, coeffs[7]);
    if (degree <= 2) return colors;

    float fTmp0C = -2.285228997322329f * z2 + 0.4570457994644658f;
    float fTmp1B = 1.445305721320277f * z;
    float fTmp2A = -0.5900435899266435f;
    float fC2 = x * fC1 - y * fS1;
    float fS2 = x * fS1 + y * fC1;
    float pSH12 = z * (1.865881662950577f * z2 - 1.119528997770346f);
    float pSH13 = fTmp0C * x;
    float pSH11 = fTmp0C * y;
    float pSH14 = fTmp1B * fC1;
    float pSH10 = fTmp1B * fS1;
    float pSH15 = fTmp2A * fC2;
    float pSH9  = fTmp2A * fS2;
    add(colors, pSH9,  coeffs[8]);
    add(colors, pSH10, coeffs[9]);
    add(colors, pSH11, coeffs[10]);
    add(colors, pSH12, coeffs[11]);
    add(colors, pSH13, coeffs[12]);
    add(colors, pSH14, coeffs[13]);
    add(colors, pSH15, coeffs[14]);
    if (degree <= 3) return colors;

    float fTmp0D = z * (-4.683325804901025f * z2 + 2.007139630671868f);
    float fTmp1C = 3.31161143515146f * z2 - 0.47308734787878f;
    float fTmp2B = -1.770130769779931f * z;
    float fC3 = x * fC2 - y * fS2;
    float fS3 = x * fS2 + y * fC2;
    float pSH20 = (1.984313483298443f * z * pSH12 - 1.006230589874905f * pSH6);
    float pSH21 = fTmp0D * x;
    float pSH19 = fTmp0D * y;
    float pSH22 = fTmp1C * fC1;
    float pSH18 = fTmp1C * fS1;
    float pSH23 = fTmp2B * fC2;
    float pSH17 = fTmp2B * fS2;
    float pSH24 = 0.6258357354491763f * fC3;
    float pSH16 = 0.6258357354491763f * fS3;
    add(colors, pSH16, coeffs[15]);
    add(colors, pSH17, coeffs[16]);
    add(colors, pSH18, coeffs[17]);
    add(colors, pSH19, coeffs[18]);
    add(colors, pSH20, coeffs[19]);
    add(colors, pSH21, coeffs[20]);
    add(colors, pSH22, coeffs[21]);
    add(colors, pSH23, coeffs[22]);
    add(colors, pSH24, coeffs[23]);

    return colors;
}

constexpr float kPi = 3.14159265358979323846f;

// The world direction at the centre of equirectangular pixel (px, py): +Y up,
// +Z at the centre, +X to its right. For y_up, the world SuperSplat shows the
// Y-up PLY in, native (x, z, -y), sampled as it does, with -X to the right.
static void equirect_dir(int px, int py, int width, int height, bool y_up, float dir[3]) {
    const float lat = (0.5f - ((float)py + 0.5f) / (float)height) * kPi;
    const float lon = (((float)px + 0.5f) / (float)width - 0.5f) * (2.0f * kPi);
    const float cl = std::cos(lat);
    const float x = cl * std::sin(lon), y = std::sin(lat), z = cl * std::cos(lon);
    dir[0] = y_up ? -x : x;
    dir[1] = y_up ? -z : y;
    dir[2] = y_up ? y : z;
}

static bool equirect_size_ok(int width, int height) {
    return width > 0 && height > 0 && width <= 16384 && height <= 16384;
}

// `eval(px, py, dir, rgb)` gives the colour before the +0.5 offset.
template<class Eval>
static bool render_equirectangular(int width, int height, std::vector<uint8_t>& out_rgb8,
                                   int transfer, bool is_linear, const float* color_matrix,
                                   bool y_up, Eval eval) {
    if (!equirect_size_ok(width, height)) return false;

    colorspace::Mat3 matrix{1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (color_matrix) std::copy_n(color_matrix, 9, matrix.begin());
    for (float v : matrix) if (!std::isfinite(v)) return false;

    out_rgb8.resize((size_t)width * height * 3);

#pragma omp parallel for schedule(static) num_threads(spirula::omp_threads())
    for (int py = 0; py < height; ++py) {
        for (int px = 0; px < width; ++px) {
            float dir[3], rgb[3];
            equirect_dir(px, py, width, height, y_up, dir);
            eval(px, py, dir, rgb);
            for (float& v : rgb) v = std::max(v + 0.5f, 0.0f);
            if (!is_linear)
                for (float& v : rgb) v = colorspace::srgb_to_linear(v);
            colorspace::apply3x3(matrix, rgb);
            size_t idx = ((size_t)py * width + px) * 3;
            for (int c = 0; c < 3; ++c) {
                float v = colorspace::tone_encode(rgb[c], (colorspace::Transfer)transfer);
                if (!std::isfinite(v)) v = v > 0 ? 1.0f : 0.0f;
                out_rgb8[idx + c] = (uint8_t)(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f);
            }
        }
    }
    return true;
}

bool render_background_sh_equirectangular(const float3* coeffs, int degree,
                                          int width, int height,
                                          std::vector<uint8_t>& out_rgb8,
                                          int transfer, bool is_linear,
                                          const float* color_matrix, bool y_up) {
    if (!coeffs || degree < 0 || degree > 4) return false;
    for (int i = 0; i < (degree + 1) * (degree + 1); ++i)
        if (!std::isfinite(coeffs[i].x) || !std::isfinite(coeffs[i].y) || !std::isfinite(coeffs[i].z))
            return false;
    const float3 dc = coeffs[0];
    const float3* higher = coeffs + 1;
    return render_equirectangular(
        width, height, out_rgb8, transfer, is_linear, color_matrix, y_up,
        [&](int, int, const float* d, float* rgb) {
            const float3 c = eval_sh_direction(degree, make_float3(d[0], d[1], d[2]), dc, higher);
            rgb[0] = c.x; rgb[1] = c.y; rgb[2] = c.z;
        });
}

static bool skybox_valid(const Skybox& sky) {
    size_t want = 0, want_base = 0;
    if (sky.format == Skybox::Format::Sh && sky.size >= 0 && sky.size <= 4)
        want = 3 * (size_t)(sky.size + 1) * (sky.size + 1);
    else if (sky.format == Skybox::Format::Sv && sky.size >= 1 && sky.size <= kSvMaxCells &&
             (sky.sv_version == 0 || sky.sv_version == 1))
        want = (size_t)kSvFloatsPerCell * sky.size;
    else if (sky.format == Skybox::Format::Cube && sky.size >= 1 && sky.size <= kCubeMaxSize &&
             sky.base_size >= 0 && sky.base_size <= kCubeMaxSize) {
        want = 18 * (size_t)sky.size * sky.size;
        want_base = 18 * (size_t)sky.base_size * sky.base_size;
    }
    if (!want || sky.data.size() != want || sky.base.size() != want_base) return false;
    for (float v : sky.base) if (!std::isfinite(v)) return false;
    for (float v : sky.data) if (!std::isfinite(v)) return false;
    return true;
}

bool render_skybox_equirectangular(const Skybox& sky, int width, int height,
                                   std::vector<uint8_t>& out_rgb8, int transfer,
                                   bool is_linear, const float* color_matrix, bool y_up) {
    if (!skybox_valid(sky)) return false;
    if (sky.format == Skybox::Format::Sh)
        return render_background_sh_equirectangular(
            reinterpret_cast<const float3*>(sky.data.data()), sky.size, width, height,
            out_rgb8, transfer, is_linear, color_matrix, y_up);
    if (sky.format == Skybox::Format::Cube)
        return render_equirectangular(
            width, height, out_rgb8, transfer, is_linear, color_matrix, y_up,
            [&](int, int, const float* d, float* rgb) {
                rgb[0] = rgb[1] = rgb[2] = 0.0f;
                cube_sample_add(sky.data.data(), sky.size, d[0], d[1], d[2], rgb);
                if (sky.base_size)
                    cube_sample_add(sky.base.data(), sky.base_size, d[0], d[1], d[2], rgb);
            });
    if (!equirect_size_ok(width, height)) return false;
    // Evaluated a tile at a time first, so each tile visits only nearby cells.
    constexpr int kTile = 16;
    const SvHostCells cells = sv_host_cells(sky.size, sky.data.data(), sky.sv_version);
    std::vector<float> image((size_t)width * height * 3);
    const int tiles_x = (width + kTile - 1) / kTile, tiles_y = (height + kTile - 1) / kTile;
#pragma omp parallel num_threads(spirula::omp_threads())
    {
        std::vector<int> cand;
        std::vector<float> dirs, rgb;
#pragma omp for schedule(dynamic)
        for (int t = 0; t < tiles_x * tiles_y; ++t) {
            const int x0 = (t % tiles_x) * kTile, y0 = (t / tiles_x) * kTile;
            const int x1 = std::min(x0 + kTile, width), y1 = std::min(y0 + kTile, height);
            dirs.clear();
            for (int py = y0; py < y1; ++py)
                for (int px = x0; px < x1; ++px) {
                    float d[3];
                    equirect_dir(px, py, width, height, y_up, d);
                    dirs.insert(dirs.end(), d, d + 3);
                }
            const int n = (int)dirs.size() / 3;
            rgb.resize(dirs.size());
            sv_host_eval_tile(cells, n, dirs.data(), rgb.data(), cand);
            int i = 0;
            for (int py = y0; py < y1; ++py)
                for (int px = x0; px < x1; ++px, ++i)
                    std::copy_n(&rgb[3 * (size_t)i], 3, &image[((size_t)py * width + px) * 3]);
        }
    }
    return render_equirectangular(
        width, height, out_rgb8, transfer, is_linear, color_matrix, y_up,
        [&](int px, int py, const float*, float* rgb) {
            std::copy_n(&image[((size_t)py * width + px) * 3], 3, rgb);
        });
}

int skybox_export_height(bool cube, int size, int base_size, int min_height) {
    const int own = cube ? 2 * std::max(size, base_size) : 0;
    return std::min(std::max(min_height, own), 8192);
}

bool export_skybox_webp(std::ostream& out, const Skybox& sky, int width, int height,
                        int transfer, bool is_linear, const float* color_matrix, bool y_up) {
    std::vector<uint8_t> rgb8, encoded;
    const spirula::WebpChunk tag{{kSkyFrameTag[0], kSkyFrameTag[1], kSkyFrameTag[2],
                                  kSkyFrameTag[3]}, y_up ? kSkyFrameYUp : kSkyFrameTraining};
    return render_skybox_equirectangular(sky, width, height, rgb8, transfer, is_linear,
                                         color_matrix, y_up) &&
        spirula::encode_webp_lossless(rgb8.data(), rgb8.size(), width, height, 3, encoded, &tag) &&
        bool(out.write(reinterpret_cast<const char*>(encoded.data()), (std::streamsize)encoded.size()));
}

bool cube_from_equirectangular(const uint8_t* pixels, int width, int height, int channels,
                               int size, int transfer, bool is_linear,
                               std::vector<float>& out) {
    if (!pixels || !equirect_size_ok(width, height) || (channels != 3 && channels != 4) ||
        size < 1 || size > kCubeMaxSize)
        return false;
    float lut[256];
    for (int v = 0; v < 256; ++v)
        lut[v] = colorspace::display_to_working(v / 255.0f, (colorspace::Transfer)transfer,
                                                is_linear) - 0.5f;
    // Bilinear in the image, wrapping in longitude: equirect_dir inverted.
    // Returns the weight of seen (alpha >= half) taps added into rgb.
    auto sample = [&](float x, float y, float z, float* rgb) {
        const float lon = std::atan2(x, z), lat = std::atan2(y, std::sqrt(x * x + z * z));
        const float u = (lon / (2.0f * kPi) + 0.5f) * width - 0.5f;
        const float v = std::clamp((0.5f - lat / kPi) * height - 0.5f, 0.0f, height - 1.0f);
        const int i0 = (int)std::floor(u), j0 = std::min((int)v, height - 1);
        const int j1 = std::min(j0 + 1, height - 1);
        const float a = u - i0, b = v - j0;
        const int ia = ((i0 % width) + width) % width, ib = (ia + 1) % width;
        const int idx[4] = {j0 * width + ia, j0 * width + ib, j1 * width + ia, j1 * width + ib};
        const float w[4] = {(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b};
        float seen = 0.0f;
        for (int q = 0; q < 4; ++q) {
            const uint8_t* s = pixels + (size_t)idx[q] * channels;
            if (channels == 4 && s[3] < 128) continue;
            seen += w[q];
            for (int c = 0; c < 3; ++c) rgb[c] += w[q] * lut[s[c]];
        }
        return seen;
    };
    // Texels the image never saw take a degree-2 fit of what it did see.
    std::vector<float> fill;
    if (channels == 4 && !sh_from_equirectangular(pixels, width, height, channels, 2, transfer,
                                                  is_linear, fill))
        fill.assign(27, 0.0f);
    out.assign(18 * (size_t)size * size, 0.0f);
    // 2x2 samples a texel, so a cube coarser than the image still averages it.
#pragma omp parallel for schedule(static) num_threads(spirula::omp_threads())
    for (int row = 0; row < 6 * size; ++row) {
        const int face = row / size, j = row % size;
        for (int i = 0; i < size; ++i) {
            float* rgb = &out[3 * ((size_t)row * size + i)];
            float seen = 0.0f;
            for (int sj = 0; sj < 2; ++sj)
                for (int si = 0; si < 2; ++si) {
                    float x, y, z;
                    cube_dir(face, (2.0f * i + 0.5f + si) / size - 1.0f,
                             (2.0f * j + 0.5f + sj) / size - 1.0f, x, y, z);
                    seen += sample(x, y, z, rgb);
                }
            if (seen > 1e-3f) {
                for (int c = 0; c < 3; ++c) rgb[c] /= seen;
            } else if (!fill.empty()) {
                float x, y, z;
                cube_dir(face, (2.0f * i + 1.0f) / size - 1.0f, (2.0f * j + 1.0f) / size - 1.0f,
                         x, y, z);
                const float3* f = reinterpret_cast<const float3*>(fill.data());
                const float3 c = eval_sh_direction(2, make_float3(x, y, z), f[0], f + 1);
                rgb[0] = c.x; rgb[1] = c.y; rgb[2] = c.z;
            }
        }
    }
    return true;
}

bool sh_from_equirectangular(const uint8_t* pixels, int width, int height, int channels,
                             int degree, int transfer, bool is_linear,
                             std::vector<float>& out) {
    if (!pixels || !equirect_size_ok(width, height) || (channels != 3 && channels != 4) ||
        degree < 0 || degree > 4)
        return false;
    const int K = (degree + 1) * (degree + 1);
    float lut[256];
    for (int v = 0; v < 256; ++v)
        lut[v] = colorspace::display_to_working(v / 255.0f, (colorspace::Transfer)transfer,
                                                is_linear) - 0.5f;
    // Normal equations over a coarse grid, area-weighted; alpha 0 is unseen.
    const int gw = std::min(width, 512), gh = std::min(height, 256);
    std::vector<double> ata((size_t)K * K, 0.0), atb((size_t)K * 3, 0.0);
    std::vector<float> b(K);
    for (int gy = 0; gy < gh; ++gy) {
        for (int gx = 0; gx < gw; ++gx) {
            const int px = (int)(((gx + 0.5) / gw) * width), py = (int)(((gy + 0.5) / gh) * height);
            const uint8_t* s = pixels + ((size_t)py * width + px) * channels;
            if (channels == 4 && s[3] < 128) continue;
            float d[3];
            equirect_dir(px, py, width, height, false, d);
            const double w = std::cos((0.5 - (py + 0.5) / height) * kPi);
            sh_basis(degree, make_float3(d[0], d[1], d[2]), b.data());
            for (int i = 0; i < K; ++i) {
                for (int j = 0; j < K; ++j) ata[(size_t)i * K + j] += w * b[i] * b[j];
                for (int c = 0; c < 3; ++c) atb[(size_t)i * 3 + c] += w * b[i] * lut[s[c]];
            }
        }
    }
    if (ata[0] <= 0.0) return false;
    // A small ridge keeps directions no pixel saw near zero.
    for (int i = 0; i < K; ++i) ata[(size_t)i * K + i] += 1e-4 * ata[0];
    for (int col = 0; col < K; ++col) {  // Gauss-Jordan; the matrix is SPD
        const double p = ata[(size_t)col * K + col];
        for (int j = 0; j < K; ++j) ata[(size_t)col * K + j] /= p;
        for (int c = 0; c < 3; ++c) atb[(size_t)col * 3 + c] /= p;
        for (int r = 0; r < K; ++r) {
            if (r == col) continue;
            const double f = ata[(size_t)r * K + col];
            for (int j = 0; j < K; ++j) ata[(size_t)r * K + j] -= f * ata[(size_t)col * K + j];
            for (int c = 0; c < 3; ++c) atb[(size_t)r * 3 + c] -= f * atb[(size_t)col * 3 + c];
        }
    }
    out.assign(atb.begin(), atb.end());
    return true;
}

SkyImageFrame sky_image_frame(const fs::path& file, const uint8_t* data, size_t size) {
    if (!data || size < 12 || std::memcmp(data, "RIFF", 4) || std::memcmp(data + 8, "WEBP", 4))
        return SkyImageFrame::Other;
    std::string tag;
    if (spirula::find_webp_chunk(data, size, kSkyFrameTag, tag)) {
        if (tag == kSkyFrameYUp) return SkyImageFrame::YUp;
        if (tag == kSkyFrameTraining) return SkyImageFrame::Training;
    }
    std::string name = file.filename().u8string();
    for (char& c : name) c = (char)std::tolower((unsigned char)c);
    return name == "background.webp" ? SkyImageFrame::Training : SkyImageFrame::Other;
}


// The colour matrix, and the background's transfer and mode from state.json;
// false when either is malformed.
static bool read_color_meta(std::istream& in, const std::vector<TarMember>& members,
                            int& out_transfer, bool& out_is_linear,
                            std::vector<float>* out_color_matrix, std::string& out_mode) {
    if (out_color_matrix) {
        out_color_matrix->clear();
        for (const auto& m : members) {
            if (m.name != "color_space.splat_matrix.npy") continue;
            if (m.size > 4096) return false;
            auto info = npy_locate(in, m.data_offset, m.size);
            // engine/EngineColorSpace.cpp reserves 3x3 float3 cells but stores nine floats.
            if (info.descr != "<f4" || (info.data_bytes != 9 * sizeof(float) &&
                                       info.data_bytes != 9 * sizeof(float3))) return false;
            out_color_matrix->resize(9);
            in.read(reinterpret_cast<char*>(out_color_matrix->data()), 9 * sizeof(float));
            if (!in) return false;
            break;
        }
    }

    for (const auto& m : members) {
        if (m.name == "state.json") {
            auto state = json_parse(tar_read_member(in, m));
            if (const auto* bg = state.find("background")) {
                double transfer = bg->get_double("splat_transfer", out_transfer);
                if (!std::isfinite(transfer) || transfer < 0 || transfer >= colorspace::kNumTransfers)
                    return false;
                out_transfer = (int)transfer;
                if (const auto* linear = bg->find("splat_is_linear"))
                    out_is_linear = linear->as_bool(linear->as_double() != 0);
                if (const auto* mode = bg->find("mode")) out_mode = mode->as_string();
            }
            break;
        }
    }
    return true;
}

// A float32 .npy member of 4..max_bytes bytes, a whole number of `unit`s.
static bool read_f32_member(std::istream& in, const TarMember& m, size_t unit, size_t max_bytes,
                            std::vector<float>& out) {
    if (m.size > max_bytes + 4096) return false;
    auto info = npy_locate(in, m.data_offset, m.size);
    if (!in || info.descr != "<f4" || info.data_bytes == 0 || info.data_bytes > max_bytes ||
        info.data_bytes % unit)
        return false;
    out.resize(info.data_bytes / sizeof(float));
    in.clear();
    in.seekg((std::streamoff)info.data_offset, std::ios::beg);
    in.read(reinterpret_cast<char*>(out.data()), (std::streamsize)info.data_bytes);
    if (!in) return false;
    for (float v : out) if (!std::isfinite(v)) return false;
    return true;
}

bool load_skybox(const fs::path& ckpt_dir, Skybox& out, int& out_transfer,
                 bool& out_is_linear, std::vector<float>* out_color_matrix) try {
    const fs::path tarpath = resolve_checkpoint(ckpt_dir).tar_path;
    std::ifstream in(tarpath, std::ios::binary);
    if (!in) return false;
    auto members = tar_index(in);
    std::string mode;
    if (!read_color_meta(in, members, out_transfer, out_is_linear, out_color_matrix, mode))
        return false;

    for (const auto& m : members) {
        if (m.name == "eng.bg_sky.sh_coeffs.npy") {
            if (!read_f32_member(in, m, sizeof(float3), 25 * sizeof(float3), out.data)) return false;
            const int64_t n_coeffs = (int64_t)out.data.size() / 3;
            const int deg = (int)std::round(std::sqrt((double)n_coeffs)) - 1;
            if (deg < 0 || deg > 4 || (deg + 1) * (deg + 1) != n_coeffs) return false;
            out.format = Skybox::Format::Sh;
            out.size = deg;
            return true;
        }
        if (m.name == "eng.bg_sky.sv_params.npy") {
            const size_t cell = kSvFloatsPerCell * sizeof(float);
            if (!read_f32_member(in, m, cell, cell * kSvMaxCells, out.data)) return false;
            out.format = Skybox::Format::Sv;
            out.size = (int)(out.data.size() / kSvFloatsPerCell);
            out.sv_version = std::max(sv_version_of(mode), 0);
            return true;
        }
    }
    // A cube: the delta, and the base when there is one.
    auto face = [](size_t floats) {
        const int n = (int)std::lround(std::sqrt(floats / 18.0));
        return 18 * (size_t)n * n == floats ? n : -1;
    };
    const size_t max_bytes = 18 * sizeof(float) * (size_t)kCubeMaxSize * kCubeMaxSize;
    bool have_delta = false;
    out.base.clear();
    out.base_size = 0;
    for (const auto& m : members) {
        if (m.name == "eng.bg_sky.cube_delta.npy") {
            if (!read_f32_member(in, m, 18 * sizeof(float), max_bytes, out.data)) return false;
            out.size = face(out.data.size());
            have_delta = true;
        } else if (m.name == "eng.bg_sky.cube_base.npy") {
            if (!read_f32_member(in, m, 18 * sizeof(float), max_bytes, out.base)) return false;
            out.base_size = face(out.base.size());
        }
    }
    out.format = Skybox::Format::Cube;
    return have_delta && out.size > 0 && out.base_size >= 0;
} catch (const std::exception&) {
    return false;
}

bool load_background_sh(const fs::path& ckpt_dir,
                        int& out_degree,
                        std::vector<float3>& out_coeffs,
                        int& out_transfer,
                        bool& out_is_linear,
                        std::vector<float>* out_color_matrix) {
    Skybox sky;
    if (!load_skybox(ckpt_dir, sky, out_transfer, out_is_linear, out_color_matrix) ||
        sky.format != Skybox::Format::Sh)
        return false;
    out_degree = sky.size;
    out_coeffs.resize(sky.data.size() / 3);
    std::copy(sky.data.begin(), sky.data.end(), reinterpret_cast<float*>(out_coeffs.data()));
    return true;
}


bool export_background_from_checkpoint(const fs::path& ckpt_dir,
                                       const fs::path& out_path,
                                       int width, int height, bool y_up) {
    int transfer = 0;
    bool is_linear = false;
    Skybox sky;
    std::vector<float> matrix;
    if (!load_skybox(ckpt_dir, sky, transfer, is_linear, &matrix))
        return false;
    if (height <= 0) height = skybox_export_height(sky, 512);
    if (width <= 0) width = 2 * height;

    fs::path dst = out_path;
    if (dst.empty()) {
        std::error_code ec;
        if (fs::is_directory(ckpt_dir, ec))
            dst = ckpt_dir / "background.webp";
        else
            dst = ckpt_dir.parent_path() / "background.webp";
    }
    std::error_code ec;
    if (!dst.parent_path().empty()) {
        fs::create_directories(dst.parent_path(), ec);
        if (ec) return false;
    }
    std::ofstream out(dst, std::ios::binary);
    if (!out || !export_skybox_webp(out, sky, width, height, transfer, is_linear,
                                    matrix.empty() ? nullptr : matrix.data(), y_up))
        return false;
    out.close();
    return !out.fail();
}

}  // namespace ckpt
