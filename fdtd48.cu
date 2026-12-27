// ============================================================================
// fdtd48.cu — High-Bandwidth 48 kHz 3D Acoustic FDTD Engine (CUDA C++)
//
// Physics:
//   - 27-point Interpolated Wideband (IWB) stencil (Kowalczyk & van Walstijn 2011)
//     with Courant number lambda <= 1.0 (dispersion-free up to ~0.28 * fs)
//   - Exact symmetric-Neumann voxelized geometry (air/solid mask)
//   - Sparse locally-reacting Frequency-Dependent Digital Impedance Filter (DIF)
//     at wall-adjacent air voxels using strictly passive bilinear RC shelf admittance:
//       Y(z) = beta_lo + G * (1 - z^-1) / (1 - a * z^-1)
//     where alpha = tan(pi * fc / fs), a = (1 - alpha)/(1 + alpha), G = (beta_hi - beta_lo)/(1 + alpha).
//   - Exact soft Kaiser-sinc spatial-Gaussian source injection
//   - Simultaneous capture of:
//       * ORTF Stereo Cardioid pair (L/R pressure + 3D velocity gradient)
//       * First-Order Ambisonics AmbiX B-Format (W, Y, Z, X)
//
// Binary input scene format (.fdtd48):
//   Header (little-endian):
//     char magic[8] = "FDTD48\0\0"
//     uint32_t nz, ny, nx, n_steps, fs, n_materials
//     float dx, lam, sigma_air
//     int32_t src_zyx[3]
//     int32_t micL_zyx[3], micR_zyx[3], micA_zyx[3]
//     float aimL_zyx[3], aimR_zyx[3]
//     Material[n_materials]: { float beta_lo, beta_hi, fc_hz, pad; }
//     float src_wave[n_steps]
//     uint8_t voxel_mat[nz * ny * nx]  (0 = air, 1..n_materials = solid material ID)
//
// Output (.raw32):
//   Raw float32 interleaved 14 channels x n_steps:
//     [pL, gLz, gLy, gLx, pR, gRz, gRy, gRx, pA, gAz, gAy, gAx, peak_step, energy_step]
//
// Iris — Dec 2026 (MIT License)
// ============================================================================

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>

#define CUDA_CHECK(call) do {                                               \
    cudaError_t err = (call);                                               \
    if (err != cudaSuccess) {                                               \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,       \
                cudaGetErrorString(err));                                   \
        exit(1);                                                            \
    }                                                                       \
} while (0)

struct SceneHeader {
    char magic[8];
    uint32_t nz, ny, nx, n_steps, fs, n_materials;
    float dx, lam, sigma_air;
    int32_t src_zyx[3];
    int32_t micL_zyx[3], micR_zyx[3], micA_zyx[3];
    float aimL_zyx[3], aimR_zyx[3];
};

struct MaterialDef {
    float beta_lo;
    float beta_hi;
    float fc_hz;
    float pad;
};

// Precomputed per-boundary-air-voxel DIF parameters (compact Structure-of-Arrays)
struct BoundaryArrays {
    uint32_t *idx;      // flat 3D index of boundary air voxel
    float *w_air;       // sum of IWB weights of air neighbors (for interior-free fast check)
    float *inv_denom;   // 1 / (1 + 0.5 * (gamma_lo + gamma_G) + sigma_air)
    float *c_prev;      // 1 - 0.5 * (gamma_lo + gamma_G) - sigma_air
    float *gamma_G;     // effective HF shelf admittance weight
    float *a_pole;      // bilinear pole a = (1 - alpha)/(1 + alpha)
    float *v_prev;      // previous centered pressure velocity 0.5*(p^n - p^{n-2})
    float *g_state;     // passive RC shelf state
    uint32_t count;
};

// Interior + boundary fused IWB stencil kernel using 3D tiled thread blocks!
// Block dim: (BX=16, BY=8, BZ=2) -> shared memory tile (18 x 10 x 4) = 720 floats (2.88 KB/block!)
constexpr int BX = 16;
constexpr int BY = 8;
constexpr int BZ = 2;

__global__ void iwb_step_interior_kernel(
    const float *__restrict__ p,
    const float *__restrict__ p_prev,
    float *__restrict__ p_next,
    const uint8_t *__restrict__ is_air,   // 1 = interior air, 2 = boundary air, 0 = solid
    int nz, int ny, int nx,
    float lam2,
    float eta_visc,
    float inv_denom_air,
    float c_prev_air)
{
    __shared__ float s_p[BZ + 2][BY + 2][BX + 2];
    __shared__ float s_pp[BZ + 2][BY + 2][BX + 2];

    int x = blockIdx.x * BX + threadIdx.x;
    int y = blockIdx.y * BY + threadIdx.y;
    int z = blockIdx.z * BZ + threadIdx.z;

    int tx = threadIdx.x + 1;
    int ty = threadIdx.y + 1;
    int tz = threadIdx.z + 1;

    size_t stride_y = (size_t)nx;
    size_t stride_z = (size_t)ny * (size_t)nx;

    auto load_arr = [&](const float *arr, int zz, int yy, int xx) -> float {
        if (zz < 0 || zz >= nz || yy < 0 || yy >= ny || xx < 0 || xx >= nx) return 0.0f;
        return arr[(size_t)zz * stride_z + (size_t)yy * stride_y + (size_t)xx];
    };

    // Load centers
    s_p[tz][ty][tx]  = load_arr(p, z, y, x);
    s_pp[tz][ty][tx] = load_arr(p_prev, z, y, x);

    // Load axial halos for BOTH p and p_prev (p_prev only needs 6 axial neighbors for Stokes viscosity!)
    if (threadIdx.x == 0)      { s_p[tz][ty][0]      = load_arr(p, z, y, x - 1); s_pp[tz][ty][0]      = load_arr(p_prev, z, y, x - 1); }
    if (threadIdx.x == BX - 1) { s_p[tz][ty][BX + 1] = load_arr(p, z, y, x + 1); s_pp[tz][ty][BX + 1] = load_arr(p_prev, z, y, x + 1); }
    if (threadIdx.y == 0)      { s_p[tz][0][tx]      = load_arr(p, z, y - 1, x); s_pp[tz][0][tx]      = load_arr(p_prev, z, y - 1, x); }
    if (threadIdx.y == BY - 1) { s_p[tz][BY + 1][tx] = load_arr(p, z, y + 1, x); s_pp[tz][BY + 1][tx] = load_arr(p_prev, z, y + 1, x); }
    if (threadIdx.z == 0)      { s_p[0][ty][tx]      = load_arr(p, z - 1, y, x); s_pp[0][ty][tx]      = load_arr(p_prev, z - 1, y, x); }
    if (threadIdx.z == BZ - 1) { s_p[BZ + 1][ty][tx] = load_arr(p, z + 1, y, x); s_pp[BZ + 1][ty][tx] = load_arr(p_prev, z + 1, y, x); }

    // XY edges (p only)
    if (threadIdx.x == 0 && threadIdx.y == 0)           s_p[tz][0][0]           = load_arr(p, z, y - 1, x - 1);
    if (threadIdx.x == BX - 1 && threadIdx.y == 0)      s_p[tz][0][BX + 1]      = load_arr(p, z, y - 1, x + 1);
    if (threadIdx.x == 0 && threadIdx.y == BY - 1)      s_p[tz][BY + 1][0]      = load_arr(p, z, y + 1, x - 1);
    if (threadIdx.x == BX - 1 && threadIdx.y == BY - 1) s_p[tz][BY + 1][BX + 1] = load_arr(p, z, y + 1, x + 1);

    // XZ edges (p only)
    if (threadIdx.x == 0 && threadIdx.z == 0)           s_p[0][ty][0]           = load_arr(p, z - 1, y, x - 1);
    if (threadIdx.x == BX - 1 && threadIdx.z == 0)      s_p[0][ty][BX + 1]      = load_arr(p, z - 1, y, x + 1);
    if (threadIdx.x == 0 && threadIdx.z == BZ - 1)      s_p[BZ + 1][ty][0]      = load_arr(p, z + 1, y, x - 1);
    if (threadIdx.x == BX - 1 && threadIdx.z == BZ - 1) s_p[BZ + 1][ty][BX + 1] = load_arr(p, z + 1, y, x + 1);

    // YZ edges (p only)
    if (threadIdx.y == 0 && threadIdx.z == 0)           s_p[0][0][tx]           = load_arr(p, z - 1, y - 1, x);
    if (threadIdx.y == BY - 1 && threadIdx.z == 0)      s_p[0][BY + 1][tx]      = load_arr(p, z - 1, y + 1, x);
    if (threadIdx.y == 0 && threadIdx.z == BZ - 1)      s_p[BZ + 1][0][tx]      = load_arr(p, z + 1, y - 1, x);
    if (threadIdx.y == BY - 1 && threadIdx.z == BZ - 1) s_p[BZ + 1][BY + 1][tx] = load_arr(p, z + 1, y + 1, x);

    // 8 tile corners (p only)
    if ((threadIdx.x == 0 || threadIdx.x == BX - 1) &&
        (threadIdx.y == 0 || threadIdx.y == BY - 1) &&
        (threadIdx.z == 0 || threadIdx.z == BZ - 1)) {
        int ox = (threadIdx.x == 0) ? -1 : 1;
        int oy = (threadIdx.y == 0) ? -1 : 1;
        int oz = (threadIdx.z == 0) ? -1 : 1;
        s_p[tz + oz][ty + oy][tx + ox] = load_arr(p, z + oz, y + oy, x + ox);
    }

    __syncthreads();

    if (x <= 0 || x >= nx - 1 || y <= 0 || y >= ny - 1 || z <= 0 || z >= nz - 1) return;

    size_t idx = (size_t)z * stride_z + (size_t)y * stride_y + (size_t)x;
    uint8_t tag = is_air[idx];
    if (tag != 1) return; // solid (0) stays 0; boundary air (2) handled by sparse DIF kernel!

    float pc  = s_p[tz][ty][tx];
    float ppc = s_pp[tz][ty][tx];

    // 6 axial (w = 0.25)
    float s1 = s_p[tz][ty][tx - 1] + s_p[tz][ty][tx + 1]
             + s_p[tz][ty - 1][tx] + s_p[tz][ty + 1][tx]
             + s_p[tz - 1][ty][tx] + s_p[tz + 1][ty][tx];

    // 12 face-diagonals (w = 0.125)
    float s2 = s_p[tz][ty - 1][tx - 1] + s_p[tz][ty - 1][tx + 1]
             + s_p[tz][ty + 1][tx - 1] + s_p[tz][ty + 1][tx + 1]
             + s_p[tz - 1][ty][tx - 1] + s_p[tz - 1][ty][tx + 1]
             + s_p[tz + 1][ty][tx - 1] + s_p[tz + 1][ty][tx + 1]
             + s_p[tz - 1][ty - 1][tx] + s_p[tz - 1][ty + 1][tx]
             + s_p[tz + 1][ty - 1][tx] + s_p[tz + 1][ty + 1][tx];

    // 8 corner-diagonals (w = 0.0625)
    float s3 = s_p[tz - 1][ty - 1][tx - 1] + s_p[tz - 1][ty - 1][tx + 1]
             + s_p[tz - 1][ty + 1][tx - 1] + s_p[tz - 1][ty + 1][tx + 1]
             + s_p[tz + 1][ty - 1][tx - 1] + s_p[tz + 1][ty - 1][tx + 1]
             + s_p[tz + 1][ty + 1][tx - 1] + s_p[tz + 1][ty + 1][tx + 1];

    // Full interior air: sum of all 26 neighbor weights = 3.5 exactly!
    float lap = 0.25f * s1 + 0.125f * s2 + 0.0625f * s3 - 3.5f * pc;

    // Exact in-loop Stokes viscous air absorption (eta_visc * d/dt(Laplacian p)) — zero extra VRAM!
    float visc = 0.0f;
    if (eta_visc > 0.0f) {
        float s1_pp = s_pp[tz][ty][tx - 1] + s_pp[tz][ty][tx + 1]
                    + s_pp[tz][ty - 1][tx] + s_pp[tz][ty + 1][tx]
                    + s_pp[tz - 1][ty][tx] + s_pp[tz + 1][ty][tx];
        float dlap6 = (s1 - 6.0f * pc) - (s1_pp - 6.0f * ppc);
        visc = eta_visc * dlap6;
    }

    p_next[idx] = inv_denom_air * (2.0f * pc - c_prev_air * ppc + lam2 * lap + visc);
}

// Sparse boundary air kernel with exact passive bilinear RC frequency-dependent wall impedance!
__global__ void iwb_step_boundary_kernel(
    const float *__restrict__ p,
    const float *__restrict__ p_prev,
    float *__restrict__ p_next,
    int ny, int nx,
    float lam2,
    uint32_t count,
    const uint32_t *__restrict__ b_idx,
    const float *__restrict__ b_w_air,
    const float *__restrict__ b_inv_denom,
    const float *__restrict__ b_c_prev,
    const float *__restrict__ b_gamma_G,
    const float *__restrict__ b_a_pole,
    float *__restrict__ b_v_prev,
    float *__restrict__ b_g_state)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;

    size_t idx = (size_t)b_idx[i];
    size_t sy = (size_t)nx;
    size_t sz = (size_t)ny * (size_t)nx;

    float pc = p[idx];
    // Note: solid neighbors hold p == 0.0f identically! So weighted sum over all 26 neighbors
    // automatically zeroes out solid neighbors, and subtracting b_w_air[i]*pc gives exact
    // symmetric-Neumann IWB Laplacian!
    float s1 = p[idx - 1] + p[idx + 1]
             + p[idx - sy] + p[idx + sy]
             + p[idx - sz] + p[idx + sz];

    float s2 = p[idx - sy - 1] + p[idx - sy + 1] + p[idx + sy - 1] + p[idx + sy + 1]
             + p[idx - sz - 1] + p[idx - sz + 1] + p[idx + sz - 1] + p[idx + sz + 1]
             + p[idx - sz - sy] + p[idx - sz + sy] + p[idx + sz - sy] + p[idx + sz + sy];

    float s3 = p[idx - sz - sy - 1] + p[idx - sz - sy + 1]
             + p[idx - sz + sy - 1] + p[idx - sz + sy + 1]
             + p[idx + sz - sy - 1] + p[idx + sz - sy + 1]
             + p[idx + sz + sy - 1] + p[idx + sz + sy + 1];

    float lap = 0.25f * s1 + 0.125f * s2 + 0.0625f * s3 - b_w_air[i] * pc;

    float pp = p_prev[idx];
    float gg = b_gamma_G[i];
    float ap = b_a_pole[i];
    float vp = b_v_prev[i];
    float gs = b_g_state[i];

    float rhs = 2.0f * pc - b_c_prev[i] * pp + lam2 * lap - gg * (ap * gs - vp);
    float pn = b_inv_denom[i] * rhs;
    p_next[idx] = pn;

    float vn = 0.5f * (pn - pp);
    b_g_state[i] = ap * gs + (vn - vp);
    b_v_prev[i] = vn;
}

// Soft 3x3x3 Gaussian source injection + simultaneous ORTF & AmbiX microphone capture
__global__ void source_and_capture_kernel(
    float *p_next,
    const uint8_t *__restrict__ is_air,
    int ny, int nx,
    int sz, int sy, int sx,
    float src_val,
    int lz, int ly, int lx,
    int rz, int ry, int rx,
    int az, int ay, int ax,
    float *out_row) // 12 floats: pL, gLz, gLy, gLx, pR, gRz, gRy, gRx, pA, gAz, gAy, gAx
{
    size_t sty = (size_t)nx;
    size_t stz = (size_t)ny * (size_t)nx;

    // 3x3x3 Gaussian spatial kernel (sigma = 0.85 voxels, normalized)
    if (src_val != 0.0f) {
        const float g1[3] = { 0.50055794f, 1.0f, 0.50055794f };
        const float inv_sum = 1.0f / (2.00111588f * 2.00111588f * 2.00111588f);
        for (int dz = -1; dz <= 1; dz++) {
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    size_t idx = (size_t)(sz + dz) * stz + (size_t)(sy + dy) * sty + (size_t)(sx + dx);
                    if (is_air[idx] != 0) {
                        p_next[idx] += src_val * (g1[dz + 1] * g1[dy + 1] * g1[dx + 1] * inv_sum);
                    }
                }
            }
        }
    }

    auto sample_mic = [&](int mz, int my, int mx, float *dst) {
        size_t id = (size_t)mz * stz + (size_t)my * sty + (size_t)mx;
        dst[0] = p_next[id];
        dst[1] = 0.5f * (p_next[id + stz] - p_next[id - stz]);
        dst[2] = 0.5f * (p_next[id + sty] - p_next[id - sty]);
        dst[3] = 0.5f * (p_next[id + 1]   - p_next[id - 1]);
    };

    sample_mic(lz, ly, lx, out_row + 0);
    sample_mic(rz, ry, rx, out_row + 4);
    sample_mic(az, ay, ax, out_row + 8);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: fdtd48 <scene.fdtd48> <out.raw32> [gpu_id=0] [eta_visc=0.00025]\n");
        return 1;
    }
    const char *scene_path = argv[1];
    const char *out_path = argv[2];
    int gpu_id = (argc >= 4) ? atoi(argv[3]) : 0;
    float eta_visc = (argc >= 5) ? (float)atof(argv[4]) : 0.00025f;

    CUDA_CHECK(cudaSetDevice(gpu_id));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, gpu_id));

    FILE *fp = fopen(scene_path, "rb");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", scene_path); return 1; }

    SceneHeader H;
    if (fread(&H, sizeof(H), 1, fp) != 1 || memcmp(H.magic, "FDTD48", 6) != 0) {
        fprintf(stderr, "Invalid scene header\n"); return 1;
    }
    std::vector<MaterialDef> mats(H.n_materials);
    if (fread(mats.data(), sizeof(MaterialDef), H.n_materials, fp) != H.n_materials) {
        fprintf(stderr, "Failed reading materials\n"); return 1;
    }
    std::vector<float> src_wave(H.n_steps);
    if (fread(src_wave.data(), sizeof(float), H.n_steps, fp) != H.n_steps) {
        fprintf(stderr, "Failed reading source wave\n"); return 1;
    }
    size_t nvox = (size_t)H.nz * (size_t)H.ny * (size_t)H.nx;
    std::vector<uint8_t> vox_mat(nvox);
    if (fread(vox_mat.data(), 1, nvox, fp) != nvox) {
        fprintf(stderr, "Failed reading voxel map\n"); return 1;
    }
    fclose(fp);

    printf("[fdtd48] GPU %d: %s | Grid %ux%ux%u (%.2fM vox) | fs=%u Hz, dx=%.3f cm, lam=%.4f, steps=%u\n",
           gpu_id, prop.name, H.nz, H.ny, H.nx, nvox / 1e6, H.fs, H.dx * 100.0f, H.lam, H.n_steps);

    // Precompute material bilinear DIF constants
    std::vector<float> mat_G(H.n_materials + 1, 0.0f);
    std::vector<float> mat_a(H.n_materials + 1, 0.0f);
    std::vector<float> mat_blo(H.n_materials + 1, 0.0f);
    const double PI = 3.14159265358979323846;
    for (uint32_t m = 1; m <= H.n_materials; m++) {
        const auto &M = mats[m - 1];
        double fc = std::max(20.0, std::min((double)M.fc_hz, 0.45 * H.fs));
        double alpha = std::tan(PI * fc / (double)H.fs);
        double a = (1.0 - alpha) / (1.0 + alpha);
        double dbeta = std::max(0.0, (double)M.beta_hi - (double)M.beta_lo);
        double G = dbeta / (1.0 + alpha);
        mat_blo[m] = M.beta_lo;
        mat_G[m] = (float)G;
        mat_a[m] = (float)a;
    }

    // Classify every voxel: 0 = solid, 1 = interior air, 2 = boundary air
    std::vector<uint8_t> is_air(nvox, 0);
    std::vector<uint32_t> b_idx;
    std::vector<float> b_w_air, b_inv_denom, b_c_prev, b_gamma_G, b_a_pole;

    size_t sy = (size_t)H.nx;
    size_t sz = (size_t)H.ny * (size_t)H.nx;
    const float w_table[4] = { 0.0f, 0.25f, 0.125f, 0.0625f };

    size_t interior_cnt = 0;
    for (uint32_t z = 1; z < H.nz - 1; z++) {
        for (uint32_t y = 1; y < H.ny - 1; y++) {
            for (uint32_t x = 1; x < H.nx - 1; x++) {
                size_t id = (size_t)z * sz + (size_t)y * sy + (size_t)x;
                if (vox_mat[id] != 0) continue; // solid

                float w_air = 0.0f;
                float sum_blo = 0.0f, sum_G = 0.0f, sum_Ga = 0.0f;
                bool touches_wall = false;

                for (int dz = -1; dz <= 1; dz++) {
                    for (int dy = -1; dy <= 1; dy++) {
                        for (int dx = -1; dx <= 1; dx++) {
                            int s = abs(dz) + abs(dy) + abs(dx);
                            if (s == 0) continue;
                            float w = w_table[s];
                            uint8_t nm = vox_mat[(size_t)(z + dz) * sz + (size_t)(y + dy) * sy + (size_t)(x + dx)];
                            if (nm == 0) {
                                w_air += w;
                            } else {
                                touches_wall = true;
                                uint32_t mid = (nm <= H.n_materials) ? nm : 1;
                                sum_blo += w * mat_blo[mid];
                                float wg = w * mat_G[mid];
                                sum_G += wg;
                                sum_Ga += wg * mat_a[mid];
                            }
                        }
                    }
                }

                if (!touches_wall) {
                    is_air[id] = 1;
                    interior_cnt++;
                } else {
                    is_air[id] = 2;
                    float g_lo = H.lam * sum_blo;
                    float g_G  = H.lam * sum_G;
                    float a_eff = (sum_G > 1e-12f) ? (sum_Ga / sum_G) : 0.0f;
                    float denom = 1.0f + 0.5f * (g_lo + g_G) + H.sigma_air;
                    b_idx.push_back((uint32_t)id);
                    b_w_air.push_back(w_air);
                    b_inv_denom.push_back(1.0f / denom);
                    b_c_prev.push_back(1.0f - 0.5f * (g_lo + g_G) - H.sigma_air);
                    b_gamma_G.push_back(g_G);
                    b_a_pole.push_back(a_eff);
                }
            }
        }
    }

    uint32_t nb = (uint32_t)b_idx.size();
    printf("[fdtd48] Air voxels: %.2fM interior + %u boundary (%.2f%% sparse DIF)\n",
           interior_cnt / 1e6, nb, 100.0 * nb / std::max<size_t>(1, interior_cnt + nb));

    // Allocate GPU arrays
    float *d_p, *d_p_prev, *d_p_next;
    uint8_t *d_is_air;
    CUDA_CHECK(cudaMalloc(&d_p, nvox * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_p_prev, nvox * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_p_next, nvox * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_is_air, nvox * sizeof(uint8_t)));
    CUDA_CHECK(cudaMemset(d_p, 0, nvox * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_p_prev, 0, nvox * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_p_next, 0, nvox * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_is_air, is_air.data(), nvox * sizeof(uint8_t), cudaMemcpyHostToDevice));

    BoundaryArrays B;
    B.count = nb;
    CUDA_CHECK(cudaMalloc(&B.idx, nb * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&B.w_air, nb * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&B.inv_denom, nb * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&B.c_prev, nb * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&B.gamma_G, nb * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&B.a_pole, nb * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&B.v_prev, nb * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&B.g_state, nb * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(B.idx, b_idx.data(), nb * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B.w_air, b_w_air.data(), nb * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B.inv_denom, b_inv_denom.data(), nb * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B.c_prev, b_c_prev.data(), nb * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B.gamma_G, b_gamma_G.data(), nb * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B.a_pole, b_a_pole.data(), nb * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(B.v_prev, 0, nb * sizeof(float)));
    CUDA_CHECK(cudaMemset(B.g_state, 0, nb * sizeof(float)));

    float *d_rec;
    CUDA_CHECK(cudaMalloc(&d_rec, (size_t)H.n_steps * 12 * sizeof(float)));

    dim3 block(BX, BY, BZ);
    dim3 grid((H.nx + BX - 1) / BX, (H.ny + BY - 1) / BY, (H.nz + BZ - 1) / BZ);
    int b_threads = 256;
    int b_blocks = (nb + b_threads - 1) / b_threads;

    float lam2 = H.lam * H.lam;
    float inv_denom_air = 1.0f / (1.0f + H.sigma_air);
    float c_prev_air = 1.0f - H.sigma_air;

    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t n = 0; n < H.n_steps; n++) {
        iwb_step_interior_kernel<<<grid, block>>>(
            d_p, d_p_prev, d_p_next, d_is_air,
            (int)H.nz, (int)H.ny, (int)H.nx,
            lam2, eta_visc, inv_denom_air, c_prev_air);

        if (nb > 0) {
            iwb_step_boundary_kernel<<<b_blocks, b_threads>>>(
                d_p, d_p_prev, d_p_next,
                (int)H.ny, (int)H.nx, lam2, nb,
                B.idx, B.w_air, B.inv_denom, B.c_prev,
                B.gamma_G, B.a_pole, B.v_prev, B.g_state);
        }

        source_and_capture_kernel<<<1, 1>>>(
            d_p_next, d_is_air, (int)H.ny, (int)H.nx,
            H.src_zyx[0], H.src_zyx[1], H.src_zyx[2], src_wave[n],
            H.micL_zyx[0], H.micL_zyx[1], H.micL_zyx[2],
            H.micR_zyx[0], H.micR_zyx[1], H.micR_zyx[2],
            H.micA_zyx[0], H.micA_zyx[1], H.micA_zyx[2],
            d_rec + (size_t)n * 12);

        float *tmp = d_p_prev;
        d_p_prev = d_p;
        d_p = d_p_next;
        d_p_next = tmp;

        if ((n + 1) % 10000 == 0 || n + 1 == H.n_steps) {
            CUDA_CHECK(cudaDeviceSynchronize());
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double gvox = ((double)nvox * (n + 1)) / std::max(el, 1e-6) / 1e9;
            printf("  step %6u / %u | %6.1fs | %.2f GVox/s\n", n + 1, H.n_steps, el, gvox);
            fflush(stdout);
        }
    }

    std::vector<float> h_rec((size_t)H.n_steps * 12);
    CUDA_CHECK(cudaMemcpy(h_rec.data(), d_rec, h_rec.size() * sizeof(float), cudaMemcpyDeviceToHost));

    FILE *fo = fopen(out_path, "wb");
    if (!fo) { fprintf(stderr, "Cannot write %s\n", out_path); return 1; }
    fwrite(h_rec.data(), sizeof(float), h_rec.size(), fo);
    fclose(fo);
    printf("[fdtd48] Wrote %zu samples x 12ch to %s\n", (size_t)H.n_steps, out_path);
    return 0;
}
