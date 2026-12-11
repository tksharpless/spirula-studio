#pragma once

// The cube skybox's texel layout and seamless bilinear lookup, shared by the
// CUDA kernels and host code; backend/vulkan/shaders/background_cube.slang
// repeats it. A cube of size N is 6 faces of N x N RGB texels, flat
// [face][row][col][3], faces +X -X +Y -Y +Z -Z with OpenGL's face axes.
// A tap past a face edge takes the texel the direction lands in on the next.

#include <cmath>

#if defined(__CUDACC__)
#define SS_CUBE_HD __host__ __device__ __forceinline__
#else
#define SS_CUBE_HD inline
#endif

inline constexpr int kCubeMaxSize = 2048;

// The face of direction (x, y, z) and its face coordinates s, t in [-1, 1].
SS_CUBE_HD int cube_face(float x, float y, float z, float& s, float& t) {
    const float ax = fabsf(x), ay = fabsf(y), az = fabsf(z);
    if (ax >= ay && ax >= az) {
        const float m = 1.0f / ax;
        s = (x > 0.0f ? -z : z) * m;
        t = -y * m;
        return x > 0.0f ? 0 : 1;
    }
    if (ay >= az) {
        const float m = 1.0f / ay;
        s = x * m;
        t = (y > 0.0f ? z : -z) * m;
        return y > 0.0f ? 2 : 3;
    }
    const float m = 1.0f / az;
    s = (z > 0.0f ? x : -x) * m;
    t = -y * m;
    return z > 0.0f ? 4 : 5;
}

// The (unnormalized) direction through face coordinates (s, t) of `face`.
SS_CUBE_HD void cube_dir(int face, float s, float t, float& x, float& y, float& z) {
    switch (face) {
    case 0: x = 1.0f; y = -t; z = -s; break;
    case 1: x = -1.0f; y = -t; z = s; break;
    case 2: x = s; y = 1.0f; z = t; break;
    case 3: x = s; y = -1.0f; z = -t; break;
    case 4: x = s; y = -t; z = 1.0f; break;
    default: x = -s; y = -t; z = -1.0f; break;
    }
}

// Flat texel index of column i, row j of `face`, either of them possibly one
// past the face's edge.
SS_CUBE_HD int cube_texel(int n, int face, int i, int j) {
    if (i < 0 || i >= n || j < 0 || j >= n) {
        float x, y, z, s, t;
        cube_dir(face, (2.0f * i + 1.0f) / n - 1.0f, (2.0f * j + 1.0f) / n - 1.0f, x, y, z);
        face = cube_face(x, y, z, s, t);
        i = (int)floorf((s + 1.0f) * 0.5f * n);
        j = (int)floorf((t + 1.0f) * 0.5f * n);
        i = i < 0 ? 0 : i >= n ? n - 1 : i;
        j = j < 0 ? 0 : j >= n ? n - 1 : j;
    }
    return (face * n + j) * n + i;
}

// The four texels bilinear filtering of direction d reads, and their weights.
struct CubeTaps {
    int texel[4];
    float weight[4];
};

SS_CUBE_HD CubeTaps cube_taps(int n, float x, float y, float z) {
    float s, t;
    const int face = cube_face(x, y, z, s, t);
    const float u = (s + 1.0f) * 0.5f * n - 0.5f, v = (t + 1.0f) * 0.5f * n - 0.5f;
    const float fu = floorf(u), fv = floorf(v);
    const int i = (int)fu, j = (int)fv;
    const float a = u - fu, b = v - fv;
    CubeTaps k;
    k.texel[0] = cube_texel(n, face, i, j);
    k.texel[1] = cube_texel(n, face, i + 1, j);
    k.texel[2] = cube_texel(n, face, i, j + 1);
    k.texel[3] = cube_texel(n, face, i + 1, j + 1);
    k.weight[0] = (1.0f - a) * (1.0f - b);
    k.weight[1] = a * (1.0f - b);
    k.weight[2] = (1.0f - a) * b;
    k.weight[3] = a * b;
    return k;
}

// Bilinear RGB of `cube` (size n) along d, added into rgb.
SS_CUBE_HD void cube_sample_add(const float* cube, int n, float x, float y, float z, float* rgb) {
    const CubeTaps k = cube_taps(n, x, y, z);
    for (int q = 0; q < 4; q++)
        for (int c = 0; c < 3; c++) rgb[c] += k.weight[q] * cube[3 * k.texel[q] + c];
}

#undef SS_CUBE_HD
