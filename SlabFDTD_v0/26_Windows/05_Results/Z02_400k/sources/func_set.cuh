#pragma once
#include <math.h>
#define pi 3.14159265358979323846

constexpr double esp_0 = 8.854187817e-12;
constexpr double mu_0 = 4 * pi * 1e-7;
constexpr size_t time_steps = 1000;

__constant__ int dimx_D;
__constant__ int dimy_D;
__constant__ int dimz_D;
__constant__ int hxNx;
__constant__ int hxNy;
__constant__ int hxNz;
__constant__ int hyNx;
__constant__ int hyNy;
__constant__ int hyNz;
__constant__ int hzNx;
__constant__ int hzNy;
__constant__ int hzNz;
__constant__ int exNx;
__constant__ int exNy;
__constant__ int exNz;
__constant__ int eyNx;
__constant__ int eyNy;
__constant__ int eyNz;
__constant__ int ezNx;
__constant__ int ezNy;
__constant__ int ezNz;
__constant__ double dx_D;
__constant__ double dt_D;
__constant__ double cb_D;
__constant__ double db_D;
__constant__ double CJ1_D;
__constant__ double CEJ_D;
__constant__ int dimx_P_D;
__constant__ int dimy_P_D;
__constant__ int dimz_P_D;
__constant__ int cellnumber_D;
__constant__ double alpha_D;
__constant__ double theta_D;
__constant__ double phi_D;
__constant__ int sl_source_D;
__constant__ double f1_D;
__constant__ int i0_D;
__constant__ int ia_D;
__constant__ int j0_D;
__constant__ int jb_D;
__constant__ int k0_D;
__constant__ int kc_D;
__constant__ double ch_D;
__constant__ double ce_D;
__constant__ int iout0_D;
__constant__ int iouta_D;
__constant__ int jout0_D;
__constant__ int joutb_D;
__constant__ int kout0_D;
__constant__ int koutc_D;
__constant__ double rk_D;
__constant__ double CPsi_m_D;
__constant__ double CPsi_e_D;
__constant__ int ie_tot1D_D;
__constant__ int mu0_D;

__device__ __forceinline__
int idx3D(int i, int j, int k, int Nx, int Ny) {
    return i + j * Nx + k * Nx * Ny;
}
__device__ __forceinline__
void calc_CE_CH(int n, double dt, double f1,
    cuDoubleComplex& CE,
    cuDoubleComplex& CH)
{


    double w_e = 2.0 * pi * f1 * (double)n * dt;
    double re_e = dt * cos(w_e);
    double im_e = -dt * sin(w_e);
    CE = make_cuDoubleComplex(re_e, im_e);

    double w_h = 2.0 * pi * f1 * ((double)n - 0.5) * dt;
    double re_h = dt * cos(w_h);
    double im_h = -dt * sin(w_h);
    CH = make_cuDoubleComplex(re_h, im_h);
}
__global__
void update_hx_pml_kernel(
    double* __restrict__ bx,
    double* __restrict__ hx,
    const double* __restrict__ ez,
    const double* __restrict__ ey,
    const double* __restrict__ D1hx,
    const double* __restrict__ D2hx,
    const double* __restrict__ D3hx,
    const double* __restrict__ D4hx,
    const double* __restrict__ D5hx,
    const double* __restrict__ D6hx,
    const int* __restrict__ U_i,
    const int* __restrict__ U_j,
    const int* __restrict__ U_k,
    int U_count,
    int ih_tot, int je_tot, int ke_tot,
    int jh_tot, int kh_tot)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= U_count) return;

    int i = U_i[n];
    int j = U_j[n];
    int k = U_k[n];

    // bx / hx 索引：尺寸 ih_tot * je_tot * ke_tot
    int idx = i * je_tot * ke_tot + j * ke_tot + k;

    // ez 索引：ih_tot * jh_tot * ke_tot
    int idx_ez_jp1 = i * jh_tot * ke_tot + (j + 1) * ke_tot + k;
    int idx_ez_j = i * jh_tot * ke_tot + j * ke_tot + k;

    // ey 索引：ih_tot * je_tot * kh_tot
    int idx_ey_kp1 = i * je_tot * kh_tot + j * kh_tot + (k + 1);
    int idx_ey_k = i * je_tot * kh_tot + j * kh_tot + k;

    double old_bx = bx[idx];

    double curl = (ez[idx_ez_jp1] - ez[idx_ez_j]) - (ey[idx_ey_kp1] - ey[idx_ey_k]);

    double bx_new = D1hx[j] * bx[idx] - D2hx[j] * curl;
    bx[idx] = bx_new;

    hx[idx] = D3hx[k] * hx[idx] +
        D4hx[k] * (D5hx[i] * bx_new - D6hx[i] * old_bx);
}

__global__
void update_hx_vacuum_kernel(
    double* __restrict__ hx,
    const double* __restrict__ ez,
    const double* __restrict__ ey,
    const double* __restrict__ muvm,
    const double* __restrict__ sigmvm,
    const int* __restrict__ obj_yb,
    const int* __restrict__ V_i,
    const int* __restrict__ V_j,
    const int* __restrict__ V_k,
    int V_count,
    int ih_tot, int ie_tot,
    int je_tot, int ke_tot,
    int jh_tot, int kh_tot,
    double dt, double mu0, double dl)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= V_count) return;

    int i = V_i[n];
    int j = V_j[n];
    int k = V_k[n];

    // hx 索引
    int idx_hx = i * je_tot * ke_tot + j * ke_tot + k;

    // obj_yb 索引
    int idx_obj1 = (i - 1) * je_tot * ke_tot + j * ke_tot + k;
    int idx_obj2 = i * je_tot * ke_tot + j * ke_tot + k;

    double muav = (muvm[obj_yb[idx_obj1] - 1] +
        muvm[obj_yb[idx_obj2] - 1]) * 0.5;
    double sigmav = (sigmvm[obj_yb[idx_obj1] - 1] +
        sigmvm[obj_yb[idx_obj2] - 1]) * 0.5;

    double haf = dt * sigmav / (2.0 * muav * mu0);
    double CP_V = (1.0 - haf) / (1.0 + haf);
    double CQ_V = dt / (muav * mu0) / (1.0 + haf) / dl;

    // ez 索引： ih_tot * jh_tot * ke_tot
    int idx_ez_jp1 = i * jh_tot * ke_tot + (j + 1) * ke_tot + k;
    int idx_ez_j = i * jh_tot * ke_tot + j * ke_tot + k;

    // ey 索引： ih_tot * je_tot * kh_tot
    int idx_ey_kp1 = i * je_tot * kh_tot + j * kh_tot + (k + 1);
    int idx_ey_k = i * je_tot * kh_tot + j * kh_tot + k;

    double curl = (ez[idx_ez_jp1] - ez[idx_ez_j]) -
        (ey[idx_ey_kp1] - ey[idx_ey_k]);

    hx[idx_hx] = CP_V * hx[idx_hx] - CQ_V * curl;

}

__global__
void update_hx_metal_kernel(
    double* __restrict__ hx,
    const double* __restrict__ ez,
    const double* __restrict__ ey,
    const double* __restrict__ muvm,
    const double* __restrict__ sigmvm,
    const int* __restrict__ obj_yb,
    const int* __restrict__ M_i,
    const int* __restrict__ M_j,
    const int* __restrict__ M_k,
    int M_count,
    int ih_tot, int ie_tot,      // ie_tot 只用于 obj_yb 维度说明，可按需要删掉
    int je_tot, int ke_tot,
    int jh_tot, int kh_tot,
    double dt, double mu0, double dl)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= M_count) return;

    int i = M_i[n];
    int j = M_j[n];
    int k = M_k[n];

    // hx 索引： ih_tot * je_tot * ke_tot
    int idx_hx = i * je_tot * ke_tot + j * ke_tot + k;

    // obj_yb 索引，维度： ie_tot * je_tot * ke_tot
    int idx_obj1 = (i - 1) * je_tot * ke_tot + j * ke_tot + k;
    int idx_obj2 = i * je_tot * ke_tot + j * ke_tot + k;

    double muav = (muvm[obj_yb[idx_obj1] - 1] +
        muvm[obj_yb[idx_obj2] - 1]) * 0.5;
    double sigmav = (sigmvm[obj_yb[idx_obj1] - 1] +
        sigmvm[obj_yb[idx_obj2] - 1]) * 0.5;

    double haf = dt * sigmav / (2.0 * muav * mu0);
    double CP_M = (1.0 - haf) / (1.0 + haf);
    double CQ_M = dt / (muav * mu0) / (1.0 + haf) / dl;

    // ez 索引： ih_tot * jh_tot * ke_tot
    int idx_ez_jp1 = i * jh_tot * ke_tot + (j + 1) * ke_tot + k;
    int idx_ez_j = i * jh_tot * ke_tot + j * ke_tot + k;

    // ey 索引： ih_tot * je_tot * kh_tot
    int idx_ey_kp1 = i * je_tot * kh_tot + j * kh_tot + (k + 1);
    int idx_ey_k = i * je_tot * kh_tot + j * kh_tot + k;

    double curl = (ez[idx_ez_jp1] - ez[idx_ez_j]) -
        (ey[idx_ey_kp1] - ey[idx_ey_k]);

    hx[idx_hx] = CP_M * hx[idx_hx] - CQ_M * curl;
}


__global__
void update_hy_pml_kernel(
    double* __restrict__ by,
    double* __restrict__ hy,
    const double* __restrict__ ex,
    const double* __restrict__ ez,
    const double* __restrict__ D1hy,
    const double* __restrict__ D2hy,
    const double* __restrict__ D3hy,
    const double* __restrict__ D4hy,
    const double* __restrict__ D5hy,
    const double* __restrict__ D6hy,
    const int* __restrict__ U_i,
    const int* __restrict__ U_j,
    const int* __restrict__ U_k,
    int U_count,
    int je_tot, int jh_tot, int ke_tot, int kh_tot)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= U_count) return;

    int i = U_i[n];
    int j = U_j[n];
    int k = U_k[n];

    // by / hy / D?hy 索引：尺寸 ie_tot * jh_tot * ke_tot
    int idx = i * jh_tot * ke_tot + j * ke_tot + k;

    // ex 索引：尺寸 ie_tot * jh_tot * kh_tot
    int idx_ex_kp1 = i * jh_tot * kh_tot + j * kh_tot + (k + 1);
    int idx_ex_k = i * jh_tot * kh_tot + j * kh_tot + k;

    // ez 索引：尺寸 ih_tot * jh_tot * ke_tot
    int idx_ez_ip1 = (i + 1) * jh_tot * ke_tot + j * ke_tot + k;
    int idx_ez_i = i * jh_tot * ke_tot + j * ke_tot + k;

    // 相当于 bstore_hy[n]
    double old_by = by[idx];

    double curl = (ex[idx_ex_kp1] - ex[idx_ex_k]) -
        (ez[idx_ez_ip1] - ez[idx_ez_i]);

    // by 更新（第一个 for）
    double by_new = D1hy[k] * by[idx] - D2hy[k] * curl;
    by[idx] = by_new;

    // hy 更新（第二个 for）
    hy[idx] = D3hy[i] * hy[idx] +
        D4hy[i] * (D5hy[j] * by_new - D6hy[j] * old_by);
}

__global__
void update_hy_vacuum_kernel(
    double* __restrict__ hy,
    const double* __restrict__ ex,
    const double* __restrict__ ez,
    const double* __restrict__ muvm,
    const double* __restrict__ sigmvm,
    const int* __restrict__ obj_yb,
    const int* __restrict__ V_i,
    const int* __restrict__ V_j,
    const int* __restrict__ V_k,
    int V_count,
    int je_tot, int jh_tot, int ke_tot, int kh_tot,
    double dt, double mu0, double dl)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= V_count) return;

    int i = V_i[n];
    int j = V_j[n];
    int k = V_k[n];

    // hy 索引：ie_tot * jh_tot * ke_tot
    int idx_hy = i * jh_tot * ke_tot + j * ke_tot + k;

    // obj_yb 索引（注意 j-1 的偏移），维度：ie_tot * je_tot * ke_tot
    int idx_obj1 = i * je_tot * ke_tot + (j - 1) * ke_tot + k;
    int idx_obj2 = i * je_tot * ke_tot + j * ke_tot + k;

    double muav = (muvm[obj_yb[idx_obj1] - 1] +
        muvm[obj_yb[idx_obj2] - 1]) * 0.5;
    double sigmav = (sigmvm[obj_yb[idx_obj1] - 1] +
        sigmvm[obj_yb[idx_obj2] - 1]) * 0.5;

    double haf = dt * sigmav / (2.0 * muav * mu0);
    double CP_V = (1.0 - haf) / (1.0 + haf);
    double CQ_V = dt / (muav * mu0) / (1.0 + haf) / dl;

    // ex 索引：ie_tot * jh_tot * kh_tot
    int idx_ex_kp1 = i * jh_tot * kh_tot + j * kh_tot + (k + 1);
    int idx_ex_k = i * jh_tot * kh_tot + j * kh_tot + k;

    // ez 索引：ih_tot * jh_tot * ke_tot
    int idx_ez_ip1 = (i + 1) * jh_tot * ke_tot + j * ke_tot + k;
    int idx_ez_i = i * jh_tot * ke_tot + j * ke_tot + k;

    double curl = (ex[idx_ex_kp1] - ex[idx_ex_k]) -
        (ez[idx_ez_ip1] - ez[idx_ez_i]);

    hy[idx_hy] = CP_V * hy[idx_hy] - CQ_V * curl;
}
__global__
void update_hy_metal_kernel(
    double* __restrict__ hy,
    const double* __restrict__ ex,
    const double* __restrict__ ez,
    const double* __restrict__ muvm,
    const double* __restrict__ sigmvm,
    const int* __restrict__ obj_yb,
    const int* __restrict__ M_i,
    const int* __restrict__ M_j,
    const int* __restrict__ M_k,
    int M_count,
    int je_tot, int jh_tot, int ke_tot, int kh_tot,
    double dt, double mu0, double dl)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= M_count) return;

    int i = M_i[n];
    int j = M_j[n];
    int k = M_k[n];

    // hy 索引：ie_tot * jh_tot * ke_tot
    int idx_hy = i * jh_tot * ke_tot + j * ke_tot + k;

    // obj_yb 索引：ie_tot * je_tot * ke_tot
    int idx_obj1 = i * je_tot * ke_tot + (j - 1) * ke_tot + k;
    int idx_obj2 = i * je_tot * ke_tot + j * ke_tot + k;

    double muav = (muvm[obj_yb[idx_obj1] - 1] +
        muvm[obj_yb[idx_obj2] - 1]) * 0.5;
    double sigmav = (sigmvm[obj_yb[idx_obj1] - 1] +
        sigmvm[obj_yb[idx_obj2] - 1]) * 0.5;

    double haf = dt * sigmav / (2.0 * muav * mu0);
    double CP_M = (1.0 - haf) / (1.0 + haf);
    double CQ_M = dt / (muav * mu0) / (1.0 + haf) / dl;

    // ex 索引：ie_tot * jh_tot * kh_tot
    int idx_ex_kp1 = i * jh_tot * kh_tot + j * kh_tot + (k + 1);
    int idx_ex_k = i * jh_tot * kh_tot + j * kh_tot + k;

    // ez 索引：ih_tot * jh_tot * ke_tot
    int idx_ez_ip1 = (i + 1) * jh_tot * ke_tot + j * ke_tot + k;
    int idx_ez_i = i * jh_tot * ke_tot + j * ke_tot + k;

    double curl = (ex[idx_ex_kp1] - ex[idx_ex_k]) -
        (ez[idx_ez_ip1] - ez[idx_ez_i]);

    hy[idx_hy] = CP_M * hy[idx_hy] - CQ_M * curl;
}

__global__
void update_hz_pml_kernel(
    double* __restrict__ bz,
    double* __restrict__ hz,
    const double* __restrict__ ey,
    const double* __restrict__ ex,
    const double* __restrict__ D1hz,
    const double* __restrict__ D2hz,
    const double* __restrict__ D3hz,
    const double* __restrict__ D4hz,
    const double* __restrict__ D5hz,
    const double* __restrict__ D6hz,
    const int* __restrict__ U_i,
    const int* __restrict__ U_j,
    const int* __restrict__ U_k,
    int U_count,
    int je_tot, int jh_tot, int ke_tot, int kh_tot)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= U_count) return;

    int i = U_i[n];
    int j = U_j[n];
    int k = U_k[n];

    // bz / hz / D?hz 索引：ie_tot * je_tot * kh_tot
    int idx = i * je_tot * kh_tot + j * kh_tot + k;

    // ey 索引：ih_tot * je_tot * kh_tot
    int idx_ey_ip1 = (i + 1) * je_tot * kh_tot + j * kh_tot + k;
    int idx_ey_i = i * je_tot * kh_tot + j * kh_tot + k;

    // ex 索引：ie_tot * jh_tot * kh_tot
    int idx_ex_jp1 = i * jh_tot * kh_tot + (j + 1) * kh_tot + k;
    int idx_ex_j = i * jh_tot * kh_tot + j * kh_tot + k;

    // 相当于 bstore_hz[n]
    double old_bz = bz[idx];

    double curl = (ey[idx_ey_ip1] - ey[idx_ey_i]) -
        (ex[idx_ex_jp1] - ex[idx_ex_j]);

    // 第一个 for：更新 bz
    double bz_new = D1hz[i] * bz[idx] - D2hz[i] * curl;
    bz[idx] = bz_new;

    // 第二个 for：更新 hz
    hz[idx] = D3hz[j] * hz[idx] +
        D4hz[j] * (D5hz[k] * bz_new - D6hz[k] * old_bz);
}
__global__
void update_hz_vacuum_kernel(
    double* __restrict__ hz,
    const double* __restrict__ ey,
    const double* __restrict__ ex,
    const double* __restrict__ muvm,
    const double* __restrict__ sigmvm,
    const int* __restrict__ obj_yb,
    const int* __restrict__ V_i,
    const int* __restrict__ V_j,
    const int* __restrict__ V_k,
    int V_count,
    int je_tot, int jh_tot, int ke_tot, int kh_tot,
    double dt, double mu0, double dl)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= V_count) return;

    int i = V_i[n];
    int j = V_j[n];
    int k = V_k[n];

    // hz 索引：ie_tot * je_tot * kh_tot
    int idx_hz = i * je_tot * kh_tot + j * kh_tot + k;

    // obj_yb 索引：ie_tot * je_tot * ke_tot（k方向有偏移）
    int idx_obj1 = i * je_tot * ke_tot + j * ke_tot + (k - 1);
    int idx_obj2 = i * je_tot * ke_tot + j * ke_tot + k;

    double muav = (muvm[obj_yb[idx_obj1] - 1] +
        muvm[obj_yb[idx_obj2] - 1]) * 0.5;
    double sigmav = (sigmvm[obj_yb[idx_obj1] - 1] +
        sigmvm[obj_yb[idx_obj2] - 1]) * 0.5;

    double haf = dt * sigmav / (2.0 * muav * mu0);
    double CP_V = (1.0 - haf) / (1.0 + haf);
    double CQ_V = dt / (muav * mu0) / (1.0 + haf) / dl;

    // ey 索引：ih_tot * je_tot * kh_tot
    int idx_ey_ip1 = (i + 1) * je_tot * kh_tot + j * kh_tot + k;
    int idx_ey_i = i * je_tot * kh_tot + j * kh_tot + k;

    // ex 索引：ie_tot * jh_tot * kh_tot
    int idx_ex_jp1 = i * jh_tot * kh_tot + (j + 1) * kh_tot + k;
    int idx_ex_j = i * jh_tot * kh_tot + j * kh_tot + k;

    double curl = (ey[idx_ey_ip1] - ey[idx_ey_i]) -
        (ex[idx_ex_jp1] - ex[idx_ex_j]);

    hz[idx_hz] = CP_V * hz[idx_hz] - CQ_V * curl;
    //hz[idx_hz] = hz[idx_hz] +1;
}
__global__
void update_hz_metal_kernel(
    double* __restrict__ hz,
    const double* __restrict__ ey,
    const double* __restrict__ ex,
    const double* __restrict__ muvm,
    const double* __restrict__ sigmvm,
    const int* __restrict__ obj_yb,
    const int* __restrict__ M_i,
    const int* __restrict__ M_j,
    const int* __restrict__ M_k,
    int M_count,
    int je_tot, int jh_tot, int ke_tot, int kh_tot,
    double dt, double mu0, double dl)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= M_count) return;

    int i = M_i[n];
    int j = M_j[n];
    int k = M_k[n];

    // hz 索引：ie_tot * je_tot * kh_tot
    int idx_hz = i * je_tot * kh_tot + j * kh_tot + k;

    // obj_yb 索引：ie_tot * je_tot * ke_tot
    int idx_obj1 = i * je_tot * ke_tot + j * ke_tot + (k - 1);
    int idx_obj2 = i * je_tot * ke_tot + j * ke_tot + k;

    double muav = (muvm[obj_yb[idx_obj1] - 1] +
        muvm[obj_yb[idx_obj2] - 1]) * 0.5;
    double sigmav = (sigmvm[obj_yb[idx_obj1] - 1] +
        sigmvm[obj_yb[idx_obj2] - 1]) * 0.5;

    double haf = dt * sigmav / (2.0 * muav * mu0);
    double CP_M = (1.0 - haf) / (1.0 + haf);
    double CQ_M = dt / (muav * mu0) / (1.0 + haf) / dl;

    // ey 索引：ih_tot * je_tot * kh_tot
    int idx_ey_ip1 = (i + 1) * je_tot * kh_tot + j * kh_tot + k;
    int idx_ey_i = i * je_tot * kh_tot + j * kh_tot + k;

    // ex 索引：ie_tot * jh_tot * kh_tot
    int idx_ex_jp1 = i * jh_tot * kh_tot + (j + 1) * kh_tot + k;
    int idx_ex_j = i * jh_tot * kh_tot + j * kh_tot + k;

    double curl = (ey[idx_ey_ip1] - ey[idx_ey_i]) -
        (ex[idx_ex_jp1] - ex[idx_ex_j]);

    hz[idx_hz] = CP_M * hz[idx_hz] - CQ_M * curl;
}
__device__ __forceinline__
int d2_idx(int j, int k, int nz) {
    return j * nz + k;
}

// Shared across the oblique auxiliary lines and all three 2-D components.
struct D2Current { double decay, drive; };
__device__ D2Current d2_z_current[563];

struct d2_cpml_pack {
    int n_yn;
    int n_yp;
    int n_zn;
    int n_zp;
    const double* kex_yn;
    const double* kex_yp;
    const double* kex_zn;
    const double* kex_zp;
    const double* kmx_yn;
    const double* kmx_yp;
    const double* kmx_zn;
    const double* kmx_zp;
    const double* aex_yn;
    const double* aex_yp;
    const double* aex_zn;
    const double* aex_zp;
    const double* bex_yn;
    const double* bex_yp;
    const double* bex_zn;
    const double* bex_zp;
    const double* amx_yn;
    const double* amx_yp;
    const double* amx_zn;
    const double* amx_zp;
    const double* bmx_yn;
    const double* bmx_yp;
    const double* bmx_zn;
    const double* bmx_zp;
    double* Psi_exy_yn;
    double* Psi_exy_yp;
    double* Psi_exz_zn;
    double* Psi_exz_zp;
    double* Psi_eyz_zn;
    double* Psi_eyz_zp;
    double* Psi_ezy_yn;
    double* Psi_ezy_yp;
    double* Psi_hzy_yn;
    double* Psi_hzy_yp;
    double* Psi_hyz_zn;
    double* Psi_hyz_zp;
    double* Psi_hxz_zn;
    double* Psi_hxz_zp;
    double* Psi_hxy_yn;
    double* Psi_hxy_yp;
};

__device__ __forceinline__
void d2_cpml_add(double& field, double* psi, int psi_idx,
    const double* kappa, const double* a, const double* b, int cpml_idx,
    double base_c, double cpsi, double diff)
{
    const double new_psi = b[cpml_idx] * psi[psi_idx] + a[cpml_idx] * diff;
    psi[psi_idx] = new_psi;
    field += (base_c / kappa[cpml_idx] - base_c) * diff + cpsi * new_psi;
}

__device__ __forceinline__
double d2_waveform_value(int t, int PWflag, double d2_dt, double d2_f0,
    double d2_fmax, double d2_source_amp, double time_delay)
{
    const double time = (static_cast<double>(t) + 1.0) * d2_dt - time_delay;
    if (time <= 0.0) {
        return 0.0;
    }
    if (PWflag == 1) {
        const double T0 = 0.5 / d2_f0;
        double v = sin(2.0 * pi * d2_f0 * time);
        if (time < T0) {
            v *= 0.5 * (1.0 - cos(pi * time / T0));
        }
        return d2_source_amp * v;
    }

    const double tau = 1.0 / (2.0 * d2_fmax);
    const double t0 = 4.5 * tau;
    const double x = (time - t0) / tau;
    return d2_source_amp * exp(-(x * x));
}

struct d2_aux_param {
    int ny;
    int nz;
    int nyp1;
    int nzp1;
    int tf_js;
    int tf_je;
    int tf_ke;
    int k_source;
    int plasma_js;
    int plasma_je;
    int plasma_ks;
    int plasma_ke;
    int aux_line_cells;
    int aux_cpml_cells;
    int aux_source_center;
    double theta;
    double dy;
    double dz;
    double Cexhy;
    double Cexhz;
    double Ceyhx;
    double Cezhx;
    double Chxey;
    double Chxez;
    double Chyex;
    double Chzex;
    double Cexhy_p;
    double Cexhz_p;
    double Ceyhx_p;
    double Cezhx_p;
    double Chxey_p;
    double Chxez_p;
    double Chyex_p;
    double Chzex_p;
    double Cexjx_p;
    double Ceyjy_p;
    double Cezjz;
    double Chxkx_p;
    double Chxfx_p;
    double Mur_Cex;
};

struct d2_aux_pack {
    double* Ex_cl_in;
    double* J_cl_in;
    double* Ex_cl_out;
    double* J_cl_out;
    double* Ex_cr_in;
    double* J_cr_in;
    double* Ex_cr_out;
    double* J_cr_out;
    double* Ex_cl;
    double* Hz_cl;
    double* Ex_cr;
    double* Hz_cr;
    double* Hy_cl_in;
    double* Hy_cl_out;
    double* Hy_cr_in;
    double* Hy_cr_out;
    double* Ex_ct_in;
    double* Ex_ct_out;
    double* Ex_ct;
    double* Hy_ct;
    double* Hz_ct_in;
    double* Hz_ct_out;
    double* Ex_auxiliary;
    double* Hy_auxiliary;

    double* Ey_cr_out;
    double* Jy_cr_out;
    double* Ey_cr_in;
    double* Jy_cr_in;
    double* Ey_cl_out;
    double* Jy_cl_out;
    double* Ey_cl_in;
    double* Jy_cl_in;
    double* Hx_cr_out;
    double* Hx_cr_in;
    double* Ez_cr;
    double* Jz_cr;
    double* Hx_cr;
    double* Hx_cl_out;
    double* Hx_cl_in;
    double* Ez_cl;
    double* Jz_cl;
    double* Hx_cl;
    double* fai_cr_out;
    double* kai_cr_out;
    double* xit_cr_out;
    double* fai_cr_in;
    double* kai_cr_in;
    double* xit_cr_in;
    double* fai_cl_out;
    double* kai_cl_out;
    double* xit_cl_out;
    double* fai_cl_in;
    double* kai_cl_in;
    double* xit_cl_in;
    double* kai_cr_in_store;
    double* kai_cl_in_store;
    double* kai_cr_out_store;
    double* kai_cl_out_store;
    double* Ez_ct_out;
    double* Ez_ct_in;
    double* Hx_ct_out;
    double* Hx_ct_in;
    double* Hx_ct;
    double* Ey_ct;
    double* Ey_auxiliary;
    double* Hx_auxiliary;

    double* Psi_hyx_zn_cl_in;
    double* Psi_exy_zn_cl_in;
    double* Psi_hyx_zn_cl_out;
    double* Psi_exy_zn_cl_out;
    double* Psi_hyx_zn_cr_in;
    double* Psi_exy_zn_cr_in;
    double* Psi_hyx_zn_cr_out;
    double* Psi_exy_zn_cr_out;
    double* Psi_exy_zp_cl_in;
    double* Psi_exy_zp_cl_out;
    double* Psi_exy_zp_cr_in;
    double* Psi_exy_zp_cr_out;
    double* Psi_hyx_zp_cl_in;
    double* Psi_hyx_zp_cl_out;
    double* Psi_hyx_zp_cr_in;
    double* Psi_hyx_zp_cr_out;
    double* Psi_exz_yn_ct_in;
    double* Psi_exz_yn_ct_out;
    double* Psi_hzx_yn_ct_in;
    double* Psi_hzx_yn_ct_out;
    double* Psi_exz_yp_ct_in;
    double* Psi_exz_yp_ct_out;
    double* Psi_hzx_yp_ct_in;
    double* Psi_hzx_yp_ct_out;
    double* Psi_eyz_zn_cr_in;
    double* Psi_eyz_zn_cl_in;
    double* Psi_eyz_zn_cr_out;
    double* Psi_eyz_zn_cl_out;
    double* Psi_hxz_zn_cr_in;
    double* Psi_hxz_zn_cl_in;
    double* Psi_hxz_zn_cr_out;
    double* Psi_hxz_zn_cl_out;
    double* Psi_eyz_zp_cr_in;
    double* Psi_eyz_zp_cl_in;
    double* Psi_eyz_zp_cr_out;
    double* Psi_eyz_zp_cl_out;
    double* Psi_hxz_zp_cr_in;
    double* Psi_hxz_zp_cl_in;
    double* Psi_hxz_zp_cr_out;
    double* Psi_hxz_zp_cl_out;
    double* Mur_le_store_in;
    double* Mur_re_store_in;
    double* Mur_le_store_out;
    double* Mur_re_store_out;
    double* Psi_exy_zn_a;
    double* Psi_exy_zp_a;
    double* Psi_hyx_zn_a;
    double* Psi_hyx_zp_a;
    double* Psi_eyz_zn_a;
    double* Psi_eyz_zp_a;
    double* Psi_hxz_zn_a;
    double* Psi_hxz_zp_a;
};

__device__ __forceinline__
void d2_cpml_direct(double& field, double* psi, int p,
    const double* kappa, const double* a, const double* b,
    double c_base, double cpsi, double diff)
{
    const double new_psi = b[p] * psi[p] + a[p] * diff;
    psi[p] = new_psi;
    field += (c_base / kappa[p]) * diff + cpsi * new_psi;
}

__device__ __forceinline__
double d2_linterp_mat(const double* f, int len, double mat_pos)
{
    int p = static_cast<int>(floor(mat_pos));
    double w = mat_pos - static_cast<double>(p);
    int i0 = p - 1;
    int i1 = i0 + 1;
    if (i0 < 0) i0 = 0;
    if (i1 < 0) i1 = 0;
    if (i0 >= len) i0 = len - 1;
    if (i1 >= len) i1 = len - 1;
    return (1.0 - w) * f[i0] + w * f[i1];
}

__global__ void d2_aux_before_e_kernel(d2_aux_pack a, d2_cpml_pack cpml, d2_aux_param c)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    const int aux_right = c.aux_line_cells - c.aux_cpml_cells;
    const double src_center = static_cast<double>(c.aux_source_center + 1);
    const double ct = cos(c.theta);
    const double st = sin(c.theta);
    const double CPsi_exy = c.Cexhy_p * c.dz;
    const double CPsi_exz = c.Cexhz_p * c.dy;
    const double CPsi_eyz_p = c.Ceyhx_p * c.dz;

    for (int j = c.aux_cpml_cells; j < c.aux_line_cells - c.aux_cpml_cells; ++j) {
        a.Hy_auxiliary[j] += c.Chyex * (a.Ex_auxiliary[j + 1] - a.Ex_auxiliary[j]);
        a.Hx_auxiliary[j] += c.Chxey * (a.Ey_auxiliary[j + 1] - a.Ey_auxiliary[j]);
    }
    for (int p = 0; p < c.aux_cpml_cells; ++p) {
        d2_cpml_direct(a.Hy_auxiliary[p], a.Psi_hyx_zn_a, p, cpml.kmx_zn, cpml.amx_zn, cpml.bmx_zn,
            c.Chyex, c.Chyex * c.dz, a.Ex_auxiliary[p + 1] - a.Ex_auxiliary[p]);
        d2_cpml_direct(a.Hx_auxiliary[p], a.Psi_hxz_zn_a, p, cpml.kmx_zn, cpml.amx_zn, cpml.bmx_zn,
            c.Chxey, c.Chxey * c.dz, a.Ey_auxiliary[p + 1] - a.Ey_auxiliary[p]);
    }
    for (int j = aux_right; j < c.aux_line_cells; ++j) {
        const int p = j - aux_right;
        d2_cpml_direct(a.Hy_auxiliary[j], a.Psi_hyx_zp_a, p, cpml.kmx_zp, cpml.amx_zp, cpml.bmx_zp,
            c.Chyex, c.Chyex * c.dz, a.Ex_auxiliary[j + 1] - a.Ex_auxiliary[j]);
        d2_cpml_direct(a.Hx_auxiliary[j], a.Psi_hxz_zp_a, p, cpml.kmx_zp, cpml.amx_zp, cpml.bmx_zp,
            c.Chxey, c.Chxey * c.dz, a.Ey_auxiliary[j + 1] - a.Ey_auxiliary[j]);
    }

    const double Hy_out = ct * d2_linterp_mat(a.Hy_auxiliary, c.aux_line_cells, src_center - 9.5 * ct - 0.5);
    const double Hy_in = ct * d2_linterp_mat(a.Hy_auxiliary, c.aux_line_cells, src_center - 9.5 * ct - st - 0.5);
    const double Hx_out = d2_linterp_mat(a.Hx_auxiliary, c.aux_line_cells, src_center - 0.5 - 9.5 * ct);
    const double Hx_in = d2_linterp_mat(a.Hx_auxiliary, c.aux_line_cells, src_center - 0.5 - st - 9.5 * ct);

    for (int k = 0; k < c.nz; ++k) {
        a.Hz_cr[k] += c.Chzex * (a.Ex_cr_out[k] - a.Ex_cr_in[k]);
        a.Hz_cl[k] += c.Chzex * (a.Ex_cl_in[k] - a.Ex_cl_out[k]);
        a.Hx_cr[k] = a.Hx_cr_out[k];
        a.Hx_cl[k] = a.Hx_cl_out[k];
    }
    for (int j = c.tf_js - 1; j <= c.tf_je; ++j) {
        a.Hy_ct[j] += c.Chyex * (a.Ex_ct_out[j] - a.Ex_ct_in[j]);
    }
    for (int j = 0; j < c.ny; ++j) {
        a.Hx_ct[j] = a.Hx_ct_out[j];
    }

    for (int k = cpml.n_zn + 1; k < c.nz - cpml.n_zp; ++k) {
        a.Ex_cr_in[k] += c.Cexhy_p * (a.Hy_cr_in[k] - a.Hy_cr_in[k - 1]);
        a.Ex_cr_out[k] += c.Cexhy_p * (a.Hy_cr_out[k] - a.Hy_cr_out[k - 1]);
        a.Ex_cl_in[k] += c.Cexhy_p * (a.Hy_cl_in[k] - a.Hy_cl_in[k - 1]);
        a.Ex_cl_out[k] += c.Cexhy_p * (a.Hy_cl_out[k] - a.Hy_cl_out[k - 1]);
        a.Ey_cr_in[k] += c.Ceyhx_p * (a.Hx_cr_in[k] - a.Hx_cr_in[k - 1]);
        a.Ey_cr_out[k] += c.Ceyhx_p * (a.Hx_cr_out[k] - a.Hx_cr_out[k - 1]);
        a.Ey_cl_in[k] += c.Ceyhx_p * (a.Hx_cl_in[k] - a.Hx_cl_in[k - 1]);
        a.Ey_cl_out[k] += c.Ceyhx_p * (a.Hx_cl_out[k] - a.Hx_cl_out[k - 1]);
    }
    a.Ex_cr_in[c.k_source] += c.Cexhy_p * Hy_in;
    a.Ex_cr_out[c.k_source] += c.Cexhy_p * Hy_out;
    a.Ey_cr_in[c.k_source] += c.Ceyhx_p * Hx_in;
    a.Ey_cr_out[c.k_source] += c.Ceyhx_p * Hx_out;

    for (int j = cpml.n_yn + 1; j < c.ny - cpml.n_yp; ++j) {
        a.Ex_ct_in[j] += c.Cexhz_p * (a.Hz_ct_in[j] - a.Hz_ct_in[j - 1]);
        a.Ex_ct_out[j] += c.Cexhz_p * (a.Hz_ct_out[j] - a.Hz_ct_out[j - 1]);
    }
    a.Ex_ct_in[c.tf_je] += c.Cexhz_p * a.Hz_cr[c.tf_ke];
    a.Ex_ct_out[c.tf_je] += c.Cexhz_p * a.Hz_cr[c.tf_ke + 1];
    a.Ex_cl_in[c.tf_ke] += c.Cexhy_p * a.Hy_ct[c.tf_js];
    a.Ex_cl_out[c.tf_ke] += c.Cexhy_p * a.Hy_ct[c.tf_js - 1];

    for (int j = 1; j < c.ny; ++j) {
        a.Ez_ct_in[j] += c.Cezhx_p * (a.Hx_ct_in[j] - a.Hx_ct_in[j - 1]);
        a.Ez_ct_out[j] += c.Cezhx_p * (a.Hx_ct_out[j] - a.Hx_ct_out[j - 1]);
    }
    a.Ez_ct_in[c.tf_je] += c.Cezhx_p * a.Hx_cr_out[c.tf_ke];
    a.Ez_ct_out[c.tf_je] += c.Cezhx_p * a.Hx_cr_out[c.tf_ke + 1];
    a.Ey_cl_in[c.tf_ke + 1] += c.Ceyhx_p * a.Hx_ct_out[c.tf_js];
    a.Ey_cl_out[c.tf_ke + 1] += c.Ceyhx_p * a.Hx_ct_out[c.tf_js - 1];

    for (int k = c.plasma_ks; k <= c.plasma_ke; ++k) {
            const D2Current mat = d2_z_current[k];
        a.J_cl_in[k] = mat.decay * a.J_cl_in[k] + mat.drive * a.Ex_cl_in[k];
        a.Ex_cl_in[k] += c.Cexjx_p * a.J_cl_in[k];
        a.J_cl_out[k] = mat.decay * a.J_cl_out[k] + mat.drive * a.Ex_cl_out[k];
        a.Ex_cl_out[k] += c.Cexjx_p * a.J_cl_out[k];
        a.J_cr_in[k] = mat.decay * a.J_cr_in[k] + mat.drive * a.Ex_cr_in[k];
        a.Ex_cr_in[k] += c.Cexjx_p * a.J_cr_in[k];
        a.J_cr_out[k] = mat.decay * a.J_cr_out[k] + mat.drive * a.Ex_cr_out[k];
        a.Ex_cr_out[k] += c.Cexjx_p * a.J_cr_out[k];

        a.Jy_cr_in[k] = mat.decay * a.Jy_cr_in[k] + mat.drive * a.Ey_cr_in[k];
        a.Ey_cr_in[k] += c.Ceyjy_p * a.Jy_cr_in[k];
        a.Jy_cr_out[k] = mat.decay * a.Jy_cr_out[k] + mat.drive * a.Ey_cr_out[k];
        a.Ey_cr_out[k] += c.Ceyjy_p * a.Jy_cr_out[k];
        a.Jy_cl_in[k] = mat.decay * a.Jy_cl_in[k] + mat.drive * a.Ey_cl_in[k];
        a.Ey_cl_in[k] += c.Ceyjy_p * a.Jy_cl_in[k];
        a.Jy_cl_out[k] = mat.decay * a.Jy_cl_out[k] + mat.drive * a.Ey_cl_out[k];
        a.Ey_cl_out[k] += c.Ceyjy_p * a.Jy_cl_out[k];
    }

    for (int p = 0; p < cpml.n_zn; ++p) {
        const int k = p + 1;
        d2_cpml_direct(a.Ex_cl_in[k], a.Psi_exy_zn_cl_in, p, cpml.kex_zn, cpml.aex_zn, cpml.bex_zn, c.Cexhy_p, CPsi_exy, a.Hy_cl_in[k] - a.Hy_cl_in[k - 1]);
        d2_cpml_direct(a.Ex_cl_out[k], a.Psi_exy_zn_cl_out, p, cpml.kex_zn, cpml.aex_zn, cpml.bex_zn, c.Cexhy_p, CPsi_exy, a.Hy_cl_out[k] - a.Hy_cl_out[k - 1]);
        d2_cpml_direct(a.Ex_cr_in[k], a.Psi_exy_zn_cr_in, p, cpml.kex_zn, cpml.aex_zn, cpml.bex_zn, c.Cexhy_p, CPsi_exy, a.Hy_cr_in[k] - a.Hy_cr_in[k - 1]);
        d2_cpml_direct(a.Ex_cr_out[k], a.Psi_exy_zn_cr_out, p, cpml.kex_zn, cpml.aex_zn, cpml.bex_zn, c.Cexhy_p, CPsi_exy, a.Hy_cr_out[k] - a.Hy_cr_out[k - 1]);
        d2_cpml_direct(a.Ey_cr_in[k], a.Psi_eyz_zn_cr_in, p, cpml.kex_zn, cpml.aex_zn, cpml.bex_zn, c.Ceyhx_p, CPsi_eyz_p, a.Hx_cr_in[k] - a.Hx_cr_in[k - 1]);
        d2_cpml_direct(a.Ey_cr_out[k], a.Psi_eyz_zn_cr_out, p, cpml.kex_zn, cpml.aex_zn, cpml.bex_zn, c.Ceyhx_p, CPsi_eyz_p, a.Hx_cr_out[k] - a.Hx_cr_out[k - 1]);
        d2_cpml_direct(a.Ey_cl_in[k], a.Psi_eyz_zn_cl_in, p, cpml.kex_zn, cpml.aex_zn, cpml.bex_zn, c.Ceyhx_p, CPsi_eyz_p, a.Hx_cl_in[k] - a.Hx_cl_in[k - 1]);
        d2_cpml_direct(a.Ey_cl_out[k], a.Psi_eyz_zn_cl_out, p, cpml.kex_zn, cpml.aex_zn, cpml.bex_zn, c.Ceyhx_p, CPsi_eyz_p, a.Hx_cl_out[k] - a.Hx_cl_out[k - 1]);
    }
    for (int p = 0; p < cpml.n_zp; ++p) {
        const int k = c.nz - cpml.n_zp + p;
        d2_cpml_direct(a.Ex_cl_in[k], a.Psi_exy_zp_cl_in, p, cpml.kex_zp, cpml.aex_zp, cpml.bex_zp, c.Cexhy_p, CPsi_exy, a.Hy_cl_in[k] - a.Hy_cl_in[k - 1]);
        d2_cpml_direct(a.Ex_cl_out[k], a.Psi_exy_zp_cl_out, p, cpml.kex_zp, cpml.aex_zp, cpml.bex_zp, c.Cexhy_p, CPsi_exy, a.Hy_cl_out[k] - a.Hy_cl_out[k - 1]);
        d2_cpml_direct(a.Ex_cr_in[k], a.Psi_exy_zp_cr_in, p, cpml.kex_zp, cpml.aex_zp, cpml.bex_zp, c.Cexhy_p, CPsi_exy, a.Hy_cr_in[k] - a.Hy_cr_in[k - 1]);
        d2_cpml_direct(a.Ex_cr_out[k], a.Psi_exy_zp_cr_out, p, cpml.kex_zp, cpml.aex_zp, cpml.bex_zp, c.Cexhy_p, CPsi_exy, a.Hy_cr_out[k] - a.Hy_cr_out[k - 1]);
        d2_cpml_direct(a.Ey_cr_in[k], a.Psi_eyz_zp_cr_in, p, cpml.kex_zp, cpml.aex_zp, cpml.bex_zp, c.Ceyhx_p, CPsi_eyz_p, a.Hx_cr_in[k] - a.Hx_cr_in[k - 1]);
        d2_cpml_direct(a.Ey_cl_in[k], a.Psi_eyz_zp_cl_in, p, cpml.kex_zp, cpml.aex_zp, cpml.bex_zp, c.Ceyhx_p, CPsi_eyz_p, a.Hx_cl_in[k] - a.Hx_cl_in[k - 1]);
        d2_cpml_direct(a.Ey_cr_out[k], a.Psi_eyz_zp_cr_out, p, cpml.kex_zp, cpml.aex_zp, cpml.bex_zp, c.Ceyhx_p, CPsi_eyz_p, a.Hx_cr_out[k] - a.Hx_cr_out[k - 1]);
        d2_cpml_direct(a.Ey_cl_out[k], a.Psi_eyz_zp_cl_out, p, cpml.kex_zp, cpml.aex_zp, cpml.bex_zp, c.Ceyhx_p, CPsi_eyz_p, a.Hx_cl_out[k] - a.Hx_cl_out[k - 1]);
    }
    for (int p = 0; p < cpml.n_yn; ++p) {
        const int j = p + 1;
        d2_cpml_direct(a.Ex_ct_in[j], a.Psi_exz_yn_ct_in, p, cpml.kex_yn, cpml.aex_yn, cpml.bex_yn, c.Cexhz_p, CPsi_exz, a.Hz_ct_in[j] - a.Hz_ct_in[j - 1]);
        d2_cpml_direct(a.Ex_ct_out[j], a.Psi_exz_yn_ct_out, p, cpml.kex_yn, cpml.aex_yn, cpml.bex_yn, c.Cexhz_p, CPsi_exz, a.Hz_ct_out[j] - a.Hz_ct_out[j - 1]);
    }
    for (int p = 0; p < cpml.n_yp; ++p) {
        const int j = c.ny - cpml.n_yp + p;
        d2_cpml_direct(a.Ex_ct_in[j], a.Psi_exz_yp_ct_in, p, cpml.kex_yp, cpml.aex_yp, cpml.bex_yp, c.Cexhz_p, CPsi_exz, a.Hz_ct_in[j] - a.Hz_ct_in[j - 1]);
        d2_cpml_direct(a.Ex_ct_out[j], a.Psi_exz_yp_ct_out, p, cpml.kex_yp, cpml.aex_yp, cpml.bex_yp, c.Cexhz_p, CPsi_exz, a.Hz_ct_out[j] - a.Hz_ct_out[j - 1]);
    }

    a.Ez_ct_in[0] = a.Mur_le_store_in[0] + c.Mur_Cex * (a.Ez_ct_in[1] - a.Ez_ct_in[0]);
    a.Ez_ct_out[0] = a.Mur_le_store_out[0] + c.Mur_Cex * (a.Ez_ct_out[1] - a.Ez_ct_out[0]);
    a.Ez_ct_in[c.ny] = a.Mur_re_store_in[0] + c.Mur_Cex * (a.Ez_ct_in[c.ny - 1] - a.Ez_ct_in[c.ny]);
    a.Ez_ct_out[c.ny] = a.Mur_re_store_out[0] + c.Mur_Cex * (a.Ez_ct_out[c.ny - 1] - a.Ez_ct_out[c.ny]);
    a.Mur_le_store_in[0] = a.Ez_ct_in[1];
    a.Mur_le_store_out[0] = a.Ez_ct_out[1];
    a.Mur_re_store_in[0] = a.Ez_ct_in[c.ny - 1];
    a.Mur_re_store_out[0] = a.Ez_ct_out[c.ny - 1];
}

__global__ void d2_aux_after_e_kernel(d2_aux_pack a, d2_cpml_pack cpml, d2_aux_param c,
    double* Ex, double* Ey, double* Ez, cuDoubleComplex* einIR,
    int t, int PWflag, double d2_dt, double d2_f0, double d2_fmax, double d2_source_amp)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    const int aux_right = c.aux_line_cells - c.aux_cpml_cells;
    const double src_center = static_cast<double>(c.aux_source_center + 1);
    const double ct = cos(c.theta);
    const double st = sin(c.theta);
    const double CPsi_exy_aux = c.Cexhy * c.dz;
    const double CPsi_eyz_aux = c.Ceyhx * c.dz;
    const double CPsi_hyx = c.Chyex_p * c.dz;
    const double CPsi_hzx = c.Chzex_p * c.dy;
    const double CPsi_hxz_p = c.Chxey_p * c.dz;

    for (int k = 0; k <= c.tf_ke; ++k) {
        Ex[d2_idx(c.tf_je, k, c.nzp1)] += c.Cexhz * a.Hz_cr[k];
        Ex[d2_idx(c.tf_js, k, c.nzp1)] -= c.Cexhz * a.Hz_cl[k];
        Ez[d2_idx(c.tf_je, k, c.nz)] += c.Cezhx * a.Hx_cr[k];
        Ez[d2_idx(c.tf_js, k, c.nz)] -= c.Cezhx * a.Hx_cl[k];
    }
    for (int j = c.tf_js; j <= c.tf_je; ++j) {
        Ex[d2_idx(j, c.tf_ke, c.nzp1)] += c.Cexhy * a.Hy_ct[j];
    }
    for (int j = c.tf_js; j < c.tf_je; ++j) {
        Ey[d2_idx(j, c.tf_ke + 1, c.nzp1)] += c.Ceyhx * a.Hx_ct[j];
    }

    for (int j = c.aux_cpml_cells + 1; j < c.aux_line_cells - c.aux_cpml_cells; ++j) {
        a.Ex_auxiliary[j] += c.Cexhy * (a.Hy_auxiliary[j] - a.Hy_auxiliary[j - 1]);
        a.Ey_auxiliary[j] += c.Ceyhx * (a.Hx_auxiliary[j] - a.Hx_auxiliary[j - 1]);
    }
    for (int p = 0; p < c.aux_cpml_cells; ++p) {
        const int j = p + 1;
        d2_cpml_direct(a.Ex_auxiliary[j], a.Psi_exy_zn_a, p, cpml.kex_zn, cpml.aex_zn, cpml.bex_zn,
            c.Cexhy, CPsi_exy_aux, a.Hy_auxiliary[j] - a.Hy_auxiliary[j - 1]);
        d2_cpml_direct(a.Ey_auxiliary[j], a.Psi_eyz_zn_a, p, cpml.kex_zn, cpml.aex_zn, cpml.bex_zn,
            c.Ceyhx, CPsi_eyz_aux, a.Hx_auxiliary[j] - a.Hx_auxiliary[j - 1]);
    }
    for (int j = aux_right; j < c.aux_line_cells; ++j) {
        const int p = j - aux_right;
        d2_cpml_direct(a.Ex_auxiliary[j], a.Psi_exy_zp_a, p, cpml.kex_zp, cpml.aex_zp, cpml.bex_zp,
            c.Cexhy, CPsi_exy_aux, a.Hy_auxiliary[j] - a.Hy_auxiliary[j - 1]);
        d2_cpml_direct(a.Ey_auxiliary[j], a.Psi_eyz_zp_a, p, cpml.kex_zp, cpml.aex_zp, cpml.bex_zp,
            c.Ceyhx, CPsi_eyz_aux, a.Hx_auxiliary[j] - a.Hx_auxiliary[j - 1]);
    }
    const double src = d2_waveform_value(t, PWflag, d2_dt, d2_f0, d2_fmax, d2_source_amp, 0.0);
    a.Ex_auxiliary[c.aux_source_center] = src;
    a.Ey_auxiliary[c.aux_source_center] = src;
    if (einIR != NULL) {
        cuDoubleComplex CE = make_cuDoubleComplex(
            cos(2.0 * pi * f1_D * (static_cast<double>(t) + 1.0) * dt_D) * dt_D,
            -sin(2.0 * pi * f1_D * (static_cast<double>(t) + 1.0) * dt_D) * dt_D);
        einIR[1] = cuCadd(einIR[1], cuCmul(CE, make_cuDoubleComplex(src, 0.0)));
    }

    const double Ex_out = d2_linterp_mat(a.Ex_auxiliary, c.aux_line_cells + 1, src_center - 10.0 * ct);
    const double Ex_in = d2_linterp_mat(a.Ex_auxiliary, c.aux_line_cells + 1, src_center - 10.0 * ct - st);
    const double Ey_out = ct * d2_linterp_mat(a.Ey_auxiliary, c.aux_line_cells + 1, src_center - 10.0 * ct);
    const double Ey_in = ct * d2_linterp_mat(a.Ey_auxiliary, c.aux_line_cells + 1, src_center - st - 10.0 * ct);

    for (int k = 0; k < c.nz; ++k) {
        a.Ex_cr[k] = a.Ex_cr_in[k];
        a.Ex_cl[k] = a.Ex_cl_in[k];
        a.Ez_cr[k] += c.Cezhx * (a.Hx_cr_out[k] - a.Hx_cr_in[k]);
        a.Ez_cl[k] += c.Cezhx * (a.Hx_cl_in[k] - a.Hx_cl_out[k]);
    }
    for (int j = c.tf_js - 1; j <= c.tf_je; ++j) {
        a.Ex_ct[j] = a.Ex_ct_in[j];
    }
    for (int j = 0; j < c.ny; ++j) {
        a.Ey_ct[j] += c.Ceyhx * (a.Hx_ct_out[j] - a.Hx_ct_in[j]);
    }
    for (int k = c.plasma_ks; k < c.plasma_ke; ++k) {
            const D2Current mat = d2_z_current[k];
        a.Jz_cr[k] = mat.decay * a.Jz_cr[k] + mat.drive * a.Ez_cr[k];
        a.Ez_cr[k] += c.Cezjz * a.Jz_cr[k];
        a.Jz_cl[k] = mat.decay * a.Jz_cl[k] + mat.drive * a.Ez_cl[k];
        a.Ez_cl[k] += c.Cezjz * a.Jz_cl[k];
    }

    for (int k = cpml.n_zn; k < c.nz - cpml.n_zp; ++k) {
        a.Hy_cr_in[k] += c.Chyex_p * (a.Ex_cr_in[k + 1] - a.Ex_cr_in[k]);
        a.Hy_cr_out[k] += c.Chyex_p * (a.Ex_cr_out[k + 1] - a.Ex_cr_out[k]);
        a.Hy_cl_in[k] += c.Chyex_p * (a.Ex_cl_in[k + 1] - a.Ex_cl_in[k]);
        a.Hy_cl_out[k] += c.Chyex_p * (a.Ex_cl_out[k + 1] - a.Ex_cl_out[k]);
    }
    a.Hy_cr_in[c.k_source] += c.Chyex_p * Ex_in;
    a.Hy_cr_out[c.k_source] += c.Chyex_p * Ex_out;
    a.Hy_cl_in[c.tf_ke] += c.Chyex_p * a.Ex_ct[c.tf_js];
    a.Hy_cl_out[c.tf_ke] += c.Chyex_p * a.Ex_ct[c.tf_js - 1];

    for (int j = cpml.n_yn; j < c.ny - cpml.n_yp; ++j) {
        a.Hz_ct_in[j] += c.Chzex_p * (a.Ex_ct_in[j + 1] - a.Ex_ct_in[j]);
        a.Hz_ct_out[j] += c.Chzex_p * (a.Ex_ct_out[j + 1] - a.Ex_ct_out[j]);
    }
    a.Hz_ct_in[c.tf_je] += c.Chzex_p * a.Ex_cr[c.tf_ke];
    a.Hz_ct_out[c.tf_je] += c.Chzex_p * a.Ex_cr[c.tf_ke + 1];

    for (int k = cpml.n_zn; k < c.plasma_ks; ++k) {
        a.Hx_cl_in[k] += c.Chxey_p * (a.Ey_cl_in[k + 1] - a.Ey_cl_in[k]);
        a.Hx_cr_in[k] += c.Chxey_p * (a.Ey_cr_in[k + 1] - a.Ey_cr_in[k]);
        a.Hx_cl_out[k] += c.Chxey_p * (a.Ey_cl_out[k + 1] - a.Ey_cl_out[k]);
        a.Hx_cr_out[k] += c.Chxey_p * (a.Ey_cr_out[k + 1] - a.Ey_cr_out[k]);
    }
    for (int k = c.plasma_ke; k < c.nz - cpml.n_zp; ++k) {
        a.Hx_cl_in[k] += c.Chxey_p * (a.Ey_cl_in[k + 1] - a.Ey_cl_in[k]);
        a.Hx_cr_in[k] += c.Chxey_p * (a.Ey_cr_in[k + 1] - a.Ey_cr_in[k]);
        a.Hx_cl_out[k] += c.Chxey_p * (a.Ey_cl_out[k + 1] - a.Ey_cl_out[k]);
        a.Hx_cr_out[k] += c.Chxey_p * (a.Ey_cr_out[k + 1] - a.Ey_cr_out[k]);
    }
    for (int j = 0; j < c.ny; ++j) {
        a.Hx_ct_in[j] += c.Chxez_p * (a.Ez_ct_in[j + 1] - a.Ez_ct_in[j]);
        a.Hx_ct_out[j] += c.Chxez_p * (a.Ez_ct_out[j + 1] - a.Ez_ct_out[j]);
    }
    for (int k = c.plasma_ks; k < c.plasma_ke; ++k) {
            const D2Current mat = d2_z_current[k];
        a.fai_cr_in[k] = mat.decay * a.fai_cr_in[k] + mat.drive * a.kai_cr_in[k];
        a.fai_cl_in[k] = mat.decay * a.fai_cl_in[k] + mat.drive * a.kai_cl_in[k];
        a.fai_cr_out[k] = mat.decay * a.fai_cr_out[k] + mat.drive * a.kai_cr_out[k];
        a.fai_cl_out[k] = mat.decay * a.fai_cl_out[k] + mat.drive * a.kai_cl_out[k];
        a.xit_cr_in[k] = mat.decay * a.xit_cr_in[k] + mat.drive * a.Hx_cr_in[k];
        a.xit_cl_in[k] = mat.decay * a.xit_cl_in[k] + mat.drive * a.Hx_cl_in[k];
        a.xit_cr_out[k] = mat.decay * a.xit_cr_out[k] + mat.drive * a.Hx_cr_out[k];
        a.xit_cl_out[k] = mat.decay * a.xit_cl_out[k] + mat.drive * a.Hx_cl_out[k];
        a.kai_cr_in_store[k] = a.kai_cr_in[k];
        a.kai_cl_in_store[k] = a.kai_cl_in[k];
        a.kai_cr_out_store[k] = a.kai_cr_out[k];
        a.kai_cl_out_store[k] = a.kai_cl_out[k];
        a.kai_cr_in[k] += c.Chxey * (a.Ey_cr_in[k + 1] - a.Ey_cr_in[k]);
        a.kai_cl_in[k] += c.Chxey * (a.Ey_cl_in[k + 1] - a.Ey_cl_in[k]);
        a.kai_cr_out[k] += c.Chxey * (a.Ey_cr_out[k + 1] - a.Ey_cr_out[k]);
        a.kai_cl_out[k] += c.Chxey * (a.Ey_cl_out[k + 1] - a.Ey_cl_out[k]);
        a.Hx_cr_in[k] += c.Chxkx_p * (a.kai_cr_in[k] - a.kai_cr_in_store[k]) + c.Chxfx_p * (a.fai_cr_in[k] - a.xit_cr_in[k]);
        a.Hx_cl_in[k] += c.Chxkx_p * (a.kai_cl_in[k] - a.kai_cl_in_store[k]) + c.Chxfx_p * (a.fai_cl_in[k] - a.xit_cl_in[k]);
        a.Hx_cr_out[k] += c.Chxkx_p * (a.kai_cr_out[k] - a.kai_cr_out_store[k]) + c.Chxfx_p * (a.fai_cr_out[k] - a.xit_cr_out[k]);
        a.Hx_cl_out[k] += c.Chxkx_p * (a.kai_cl_out[k] - a.kai_cl_out_store[k]) + c.Chxfx_p * (a.fai_cl_out[k] - a.xit_cl_out[k]);
    }
    a.Hx_cr_in[c.k_source] += c.Chxey_p * Ey_in;
    a.Hx_cr_out[c.k_source] += c.Chxey_p * Ey_out;
    a.Hx_cl_in[c.tf_ke + 1] += c.Chxey_p * a.Ey_ct[c.tf_js];
    a.Hx_cl_out[c.tf_ke + 1] += c.Chxey_p * a.Ey_ct[c.tf_js - 1];
    a.Hx_ct_in[c.tf_je] += c.Chxez_p * a.Ez_cr[c.tf_ke];
    a.Hx_ct_out[c.tf_je] += c.Chxez_p * a.Ez_cr[c.tf_ke + 1];

    for (int p = 0; p < cpml.n_zn; ++p) {
        const int k = p;
        d2_cpml_direct(a.Hy_cl_in[k], a.Psi_hyx_zn_cl_in, p, cpml.kmx_zn, cpml.amx_zn, cpml.bmx_zn, c.Chyex_p, CPsi_hyx, a.Ex_cl_in[k + 1] - a.Ex_cl_in[k]);
        d2_cpml_direct(a.Hy_cl_out[k], a.Psi_hyx_zn_cl_out, p, cpml.kmx_zn, cpml.amx_zn, cpml.bmx_zn, c.Chyex_p, CPsi_hyx, a.Ex_cl_out[k + 1] - a.Ex_cl_out[k]);
        d2_cpml_direct(a.Hy_cr_in[k], a.Psi_hyx_zn_cr_in, p, cpml.kmx_zn, cpml.amx_zn, cpml.bmx_zn, c.Chyex_p, CPsi_hyx, a.Ex_cr_in[k + 1] - a.Ex_cr_in[k]);
        d2_cpml_direct(a.Hy_cr_out[k], a.Psi_hyx_zn_cr_out, p, cpml.kmx_zn, cpml.amx_zn, cpml.bmx_zn, c.Chyex_p, CPsi_hyx, a.Ex_cr_out[k + 1] - a.Ex_cr_out[k]);
        d2_cpml_direct(a.Hx_cr_in[k], a.Psi_hxz_zn_cr_in, p, cpml.kmx_zn, cpml.amx_zn, cpml.bmx_zn, c.Chxey_p, CPsi_hxz_p, a.Ey_cr_in[k + 1] - a.Ey_cr_in[k]);
        d2_cpml_direct(a.Hx_cl_in[k], a.Psi_hxz_zn_cl_in, p, cpml.kmx_zn, cpml.amx_zn, cpml.bmx_zn, c.Chxey_p, CPsi_hxz_p, a.Ey_cl_in[k + 1] - a.Ey_cl_in[k]);
        d2_cpml_direct(a.Hx_cr_out[k], a.Psi_hxz_zn_cr_out, p, cpml.kmx_zn, cpml.amx_zn, cpml.bmx_zn, c.Chxey_p, CPsi_hxz_p, a.Ey_cr_out[k + 1] - a.Ey_cr_out[k]);
        d2_cpml_direct(a.Hx_cl_out[k], a.Psi_hxz_zn_cl_out, p, cpml.kmx_zn, cpml.amx_zn, cpml.bmx_zn, c.Chxey_p, CPsi_hxz_p, a.Ey_cl_out[k + 1] - a.Ey_cl_out[k]);
    }
    for (int p = 0; p < cpml.n_zp; ++p) {
        const int k = c.nz - cpml.n_zp + p;
        d2_cpml_direct(a.Hy_cl_in[k], a.Psi_hyx_zp_cl_in, p, cpml.kmx_zp, cpml.amx_zp, cpml.bmx_zp, c.Chyex_p, CPsi_hyx, a.Ex_cl_in[k + 1] - a.Ex_cl_in[k]);
        d2_cpml_direct(a.Hy_cl_out[k], a.Psi_hyx_zp_cl_out, p, cpml.kmx_zp, cpml.amx_zp, cpml.bmx_zp, c.Chyex_p, CPsi_hyx, a.Ex_cl_out[k + 1] - a.Ex_cl_out[k]);
        d2_cpml_direct(a.Hy_cr_in[k], a.Psi_hyx_zp_cr_in, p, cpml.kmx_zp, cpml.amx_zp, cpml.bmx_zp, c.Chyex_p, CPsi_hyx, a.Ex_cr_in[k + 1] - a.Ex_cr_in[k]);
        d2_cpml_direct(a.Hy_cr_out[k], a.Psi_hyx_zp_cr_out, p, cpml.kmx_zp, cpml.amx_zp, cpml.bmx_zp, c.Chyex_p, CPsi_hyx, a.Ex_cr_out[k + 1] - a.Ex_cr_out[k]);
        d2_cpml_direct(a.Hx_cr_in[k], a.Psi_hxz_zp_cr_in, p, cpml.kmx_zp, cpml.amx_zp, cpml.bmx_zp, c.Chxey_p, CPsi_hxz_p, a.Ey_cr_in[k + 1] - a.Ey_cr_in[k]);
        d2_cpml_direct(a.Hx_cl_in[k], a.Psi_hxz_zp_cl_in, p, cpml.kmx_zp, cpml.amx_zp, cpml.bmx_zp, c.Chxey_p, CPsi_hxz_p, a.Ey_cl_in[k + 1] - a.Ey_cl_in[k]);
        d2_cpml_direct(a.Hx_cr_out[k], a.Psi_hxz_zp_cr_out, p, cpml.kmx_zp, cpml.amx_zp, cpml.bmx_zp, c.Chxey_p, CPsi_hxz_p, a.Ey_cr_out[k + 1] - a.Ey_cr_out[k]);
        d2_cpml_direct(a.Hx_cl_out[k], a.Psi_hxz_zp_cl_out, p, cpml.kmx_zp, cpml.amx_zp, cpml.bmx_zp, c.Chxey_p, CPsi_hxz_p, a.Ey_cl_out[k + 1] - a.Ey_cl_out[k]);
    }
    for (int p = 0; p < cpml.n_yn; ++p) {
        const int j = p;
        d2_cpml_direct(a.Hz_ct_in[j], a.Psi_hzx_yn_ct_in, p, cpml.kmx_yn, cpml.amx_yn, cpml.bmx_yn, c.Chzex_p, CPsi_hzx, a.Ex_ct_in[j + 1] - a.Ex_ct_in[j]);
        d2_cpml_direct(a.Hz_ct_out[j], a.Psi_hzx_yn_ct_out, p, cpml.kmx_yn, cpml.amx_yn, cpml.bmx_yn, c.Chzex_p, CPsi_hzx, a.Ex_ct_out[j + 1] - a.Ex_ct_out[j]);
    }
    for (int p = 0; p < cpml.n_yp; ++p) {
        const int j = c.ny - cpml.n_yp + p;
        d2_cpml_direct(a.Hz_ct_in[j], a.Psi_hzx_yp_ct_in, p, cpml.kmx_yp, cpml.amx_yp, cpml.bmx_yp, c.Chzex_p, CPsi_hzx, a.Ex_ct_in[j + 1] - a.Ex_ct_in[j]);
        d2_cpml_direct(a.Hz_ct_out[j], a.Psi_hzx_yp_ct_out, p, cpml.kmx_yp, cpml.amx_yp, cpml.bmx_yp, c.Chzex_p, CPsi_hzx, a.Ex_ct_out[j + 1] - a.Ex_ct_out[j]);
    }
}

__global__ void d2_aux_after_h_kernel(d2_aux_pack a, d2_aux_param c,
    double* Hx, double* Hy, double* Hz)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    for (int k = 0; k <= c.tf_ke; ++k) {
        Hx[d2_idx(c.tf_je, k, c.nz)] += c.Chxez * a.Ez_cr[k];
        Hx[d2_idx(c.tf_js - 1, k, c.nz)] -= c.Chxez * a.Ez_cl[k];
        Hz[d2_idx(c.tf_je, k, c.nzp1)] += c.Chzex * a.Ex_cr[k];
        Hz[d2_idx(c.tf_js - 1, k, c.nzp1)] -= c.Chzex * a.Ex_cl[k];
    }
    for (int j = c.tf_js; j < c.tf_je; ++j) {
        Hx[d2_idx(j, c.tf_ke + 1, c.nz)] += c.Chxey * a.Ey_ct[j];
    }
    for (int j = c.tf_js; j <= c.tf_je; ++j) {
        Hy[d2_idx(j, c.tf_ke, c.nz)] += c.Chyex * a.Ex_ct[j];
    }
}

__device__ __forceinline__
double d2_bilerp(const double* F, int nr, int nc, double row, double col)
{
    if (row < 1.0 || row > static_cast<double>(nr) ||
        col < 1.0 || col > static_cast<double>(nc)) {
        return 0.0;
    }

    const double rf = floor(row);
    const double cf = floor(col);
    int r0 = static_cast<int>(rf) - 1;
    int c0 = static_cast<int>(cf) - 1;
    int r1 = r0 + 1;
    int c1 = c0 + 1;
    if (r1 >= nr) r1 = nr - 1;
    if (c1 >= nc) c1 = nc - 1;

    const double dr = row - rf;
    const double dc = col - cf;
    const double w00 = (1.0 - dr) * (1.0 - dc);
    const double w01 = (1.0 - dr) * dc;
    const double w10 = dr * (1.0 - dc);
    const double w11 = dr * dc;

    return w00 * F[d2_idx(r0, c0, nc)] +
        w01 * F[d2_idx(r0, c1, nc)] +
        w10 * F[d2_idx(r1, c0, nc)] +
        w11 * F[d2_idx(r1, c1, nc)];
}

__device__ __forceinline__
double d2_sample_component(const double* Ex, const double* Ey, const double* Ez,
    const double* Hx, const double* Hy, const double* Hz,
    int d2_ny, int d2_nz, double u, double z, int comp)
{
    switch (comp) {
    case 0:
        return d2_bilerp(Ex, d2_ny + 1, d2_nz + 1, u + 1.0, z + 1.0);
    case 1:
        return d2_bilerp(Ey, d2_ny, d2_nz + 1, u + 0.5, z + 1.0);
    case 2:
        return d2_bilerp(Ez, d2_ny + 1, d2_nz, u + 1.0, z + 0.5);
    case 3:
        return d2_bilerp(Hx, d2_ny, d2_nz, u + 0.5, z + 0.5);
    case 4:
        return d2_bilerp(Hy, d2_ny + 1, d2_nz, u + 1.0, z + 0.5);
    case 5:
        return d2_bilerp(Hz, d2_ny, d2_nz + 1, u + 0.5, z + 1.0);
    default:
        return 0.0;
    }
}

__device__ __forceinline__
void d2_yee_position(int comp, int I, int J, int K, double& xg, double& yg, double& zg)
{
    switch (comp) {
    case 0:
        xg = I - 0.5; yg = J - 1.0; zg = K - 1.0; break;
    case 1:
        xg = I - 1.0; yg = J - 0.5; zg = K - 1.0; break;
    case 2:
        xg = I - 1.0; yg = J - 1.0; zg = K - 0.5; break;
    case 3:
        xg = I - 1.0; yg = J - 0.5; zg = K - 0.5; break;
    case 4:
        xg = I - 0.5; yg = J - 1.0; zg = K - 0.5; break;
    default:
        xg = I - 0.5; yg = J - 0.5; zg = K - 1.0; break;
    }
}

__device__ __forceinline__
int clamp_probe_index(int v, int lo, int hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__
void record_d3_probe_location(double* out, int base,
    const double* Ex, const double* Ey, const double* Ez,
    const double* Hx, const double* Hy, const double* Hz,
    int ie_tot, int je_tot, int ke_tot, int ih_tot, int jh_tot, int kh_tot,
    int d3_i, int d3_j, int d3_k)
{
    const int ie = clamp_probe_index(d3_i, 0, ie_tot - 1);
    const int ih = clamp_probe_index(d3_i, 0, ih_tot - 1);
    const int je = clamp_probe_index(d3_j, 0, je_tot - 1);
    const int jh = clamp_probe_index(d3_j, 0, jh_tot - 1);
    const int ke = clamp_probe_index(d3_k, 0, ke_tot - 1);
    const int kh = clamp_probe_index(d3_k, 0, kh_tot - 1);

    out[base + 0] = Ex[ie * jh_tot * kh_tot + jh * kh_tot + kh];
    out[base + 1] = Ey[ih * je_tot * kh_tot + je * kh_tot + kh];
    out[base + 2] = Ez[ih * jh_tot * ke_tot + jh * ke_tot + ke];
    out[base + 3] = Hx[ih * je_tot * ke_tot + je * ke_tot + ke];
    out[base + 4] = Hy[ie * jh_tot * ke_tot + jh * ke_tot + ke];
    out[base + 5] = Hz[ie * je_tot * kh_tot + je * kh_tot + kh];
}

__global__ void record_matlab_probe_kernel(double* probe, int t,
    const double* d2_Ex, const double* d2_Ey, const double* d2_Ez,
    const double* d2_Hx, const double* d2_Hy, const double* d2_Hz,
    const double* Ex, const double* Ey, const double* Ez,
    const double* Hx, const double* Hy, const double* Hz,
    int d2_ny, int d2_nz,
    int ie_tot, int je_tot, int ke_tot, int ih_tot, int jh_tot, int kh_tot,
    int d3_i, int d3_j, int d3_k_before, int d3_k_after,
    int d3_k_in1, int d3_k_in2, int d3_k1, int d3_k2)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    const int stride = 40;
    double* out = probe + t * stride;

    const int d2_ex_j = 230;
    const int d2_ex_k1 = 120;
    const int d2_ex_k2 = 370;
    const int d2_ez_j = 229;
    const int d2_ez_k1 = 119;
    const int d2_ez_k2 = 369;

    out[0] = d2_Ex[d2_idx(clamp_probe_index(d2_ex_j, 0, d2_ny), clamp_probe_index(d2_ex_k1, 0, d2_nz), d2_nz + 1)];
    out[1] = d2_Ex[d2_idx(clamp_probe_index(d2_ex_j, 0, d2_ny), clamp_probe_index(d2_ex_k2, 0, d2_nz), d2_nz + 1)];
    out[2] = d2_Ez[d2_idx(clamp_probe_index(d2_ez_j, 0, d2_ny), clamp_probe_index(d2_ez_k1, 0, d2_nz - 1), d2_nz)];
    out[3] = d2_Ez[d2_idx(clamp_probe_index(d2_ez_j, 0, d2_ny), clamp_probe_index(d2_ez_k2, 0, d2_nz - 1), d2_nz)];
    out[4] = d2_Ey[d2_idx(clamp_probe_index(d2_ex_j, 0, d2_ny - 1), clamp_probe_index(d2_ex_k1, 0, d2_nz), d2_nz + 1)];
    out[5] = d2_Ey[d2_idx(clamp_probe_index(d2_ex_j, 0, d2_ny - 1), clamp_probe_index(d2_ex_k2, 0, d2_nz), d2_nz + 1)];

    out[6] = d2_Hx[d2_idx(clamp_probe_index(d2_ex_j, 0, d2_ny - 1), clamp_probe_index(d2_ex_k1, 0, d2_nz - 1), d2_nz)];
    out[7] = d2_Hx[d2_idx(clamp_probe_index(d2_ex_j, 0, d2_ny - 1), clamp_probe_index(d2_ex_k2, 0, d2_nz - 1), d2_nz)];
    out[8] = d2_Hz[d2_idx(clamp_probe_index(d2_ez_j, 0, d2_ny - 1), clamp_probe_index(d2_ez_k1, 0, d2_nz), d2_nz + 1)];
    out[9] = d2_Hz[d2_idx(clamp_probe_index(d2_ez_j, 0, d2_ny - 1), clamp_probe_index(d2_ez_k2, 0, d2_nz), d2_nz + 1)];
    out[10] = d2_Hy[d2_idx(clamp_probe_index(d2_ex_j, 0, d2_ny), clamp_probe_index(d2_ex_k1, 0, d2_nz - 1), d2_nz)];
    out[11] = d2_Hy[d2_idx(clamp_probe_index(d2_ex_j, 0, d2_ny), clamp_probe_index(d2_ex_k2, 0, d2_nz - 1), d2_nz)];

    record_d3_probe_location(out, 12, Ex, Ey, Ez, Hx, Hy, Hz,
        ie_tot, je_tot, ke_tot, ih_tot, jh_tot, kh_tot, d3_i, d3_j, d3_k_before);
    record_d3_probe_location(out, 18, Ex, Ey, Ez, Hx, Hy, Hz,
        ie_tot, je_tot, ke_tot, ih_tot, jh_tot, kh_tot, d3_i, d3_j, d3_k_after);
    record_d3_probe_location(out, 24, Ex, Ey, Ez, Hx, Hy, Hz,
        ie_tot, je_tot, ke_tot, ih_tot, jh_tot, kh_tot, d3_i, d3_j, d3_k_in1);
    record_d3_probe_location(out, 30, Ex, Ey, Ez, Hx, Hy, Hz,
        ie_tot, je_tot, ke_tot, ih_tot, jh_tot, kh_tot, d3_i, d3_j, d3_k_in2);

    const int ih = clamp_probe_index(d3_i, 0, ih_tot - 1);
    const int jh = clamp_probe_index(d3_j, 0, jh_tot - 1);
    const int je = clamp_probe_index(d3_j, 0, je_tot - 1);
    const int k1_e = clamp_probe_index(d3_k1, 0, ke_tot - 1);
    const int k2_e = clamp_probe_index(d3_k2, 0, ke_tot - 1);
    const int k1_h = clamp_probe_index(d3_k1, 0, kh_tot - 1);
    const int k2_h = clamp_probe_index(d3_k2, 0, kh_tot - 1);
    out[36] = Ez[ih * jh_tot * ke_tot + jh * ke_tot + k1_e];
    out[37] = Ez[ih * jh_tot * ke_tot + jh * ke_tot + k2_e];
    out[38] = Ey[ih * je_tot * kh_tot + je * kh_tot + k1_h];
    out[39] = Ey[ih * je_tot * kh_tot + je * kh_tot + k2_h];
}

constexpr int D2_TRACE_STAGE_COUNT = 8;
constexpr int D2_TRACE_STRIDE = 28;

__global__ void record_d2_trace_kernel(double* trace, int t, int stage,
    const double* d2_Ex, const double* d2_Ey, const double* d2_Ez,
    const double* d2_Hx, const double* d2_Hy, const double* d2_Hz,
    d2_aux_pack aux, d2_aux_param c, int d2_ny, int d2_nz)
{
    if (blockIdx.x != 0 || threadIdx.x != 0 || trace == NULL) return;

    const int ex_j = 230;
    const int ex_k = 120;
    const int hz_probe_j = 229;
    const int hz_probe_k = 119;
    double* out = trace + (t * D2_TRACE_STAGE_COUNT + stage) * D2_TRACE_STRIDE;

    const int ex_cols = d2_nz + 1;
    const int hy_cols = d2_nz;
    const int hz_cols = d2_nz + 1;

    const int j_ex = clamp_probe_index(ex_j, 0, d2_ny);
    const int k_ex = clamp_probe_index(ex_k, 0, d2_nz);
    const int j_hy = clamp_probe_index(ex_j, 0, d2_ny);
    const int k_hy = clamp_probe_index(ex_k, 0, d2_nz - 1);
    const int j_hz_probe = clamp_probe_index(hz_probe_j, 0, d2_ny - 1);
    const int k_hz_probe = clamp_probe_index(hz_probe_k, 0, d2_nz);
    const int j_hz_for_ex = clamp_probe_index(ex_j, 0, d2_ny - 1);
    const int k_hz_for_ex = clamp_probe_index(ex_k, 0, d2_nz);

    out[0] = d2_Ex[d2_idx(j_ex, k_ex, ex_cols)];
    out[1] = d2_Hy[d2_idx(j_hy, k_hy, hy_cols)];
    out[2] = d2_Hz[d2_idx(j_hz_probe, k_hz_probe, hz_cols)];
    out[3] = d2_Hy[d2_idx(j_hy, k_hy, hy_cols)];
    out[4] = d2_Hy[d2_idx(j_hy, clamp_probe_index(k_hy - 1, 0, d2_nz - 1), hy_cols)];
    out[5] = d2_Hz[d2_idx(j_hz_for_ex, k_hz_for_ex, hz_cols)];
    out[6] = d2_Hz[d2_idx(clamp_probe_index(j_hz_for_ex - 1, 0, d2_ny - 1), k_hz_for_ex, hz_cols)];
    out[7] = d2_Ex[d2_idx(j_ex, clamp_probe_index(k_ex + 1, 0, d2_nz), ex_cols)];
    out[8] = d2_Ex[d2_idx(clamp_probe_index(j_ex + 1, 0, d2_ny), k_ex, ex_cols)];
    out[9] = d2_Ex[d2_idx(clamp_probe_index(j_ex - 1, 0, d2_ny), k_ex, ex_cols)];
    out[10] = d2_Ey[d2_idx(clamp_probe_index(ex_j, 0, d2_ny - 1), k_ex, ex_cols)];
    out[11] = d2_Ez[d2_idx(j_ex, clamp_probe_index(k_ex, 0, d2_nz - 1), d2_nz)];
    out[12] = d2_Hx[d2_idx(clamp_probe_index(ex_j, 0, d2_ny - 1), k_hy, hy_cols)];

    const int k_aux = clamp_probe_index(ex_k, 0, c.nz);
    const int k_aux_h = clamp_probe_index(ex_k, 0, c.nz - 1);
    const int j_aux = clamp_probe_index(ex_j, 0, c.ny);
    out[13] = aux.Ex_cr[k_aux];
    out[14] = aux.Ex_cl[k_aux];
    out[15] = aux.Hz_cr[k_aux];
    out[16] = aux.Hz_cl[k_aux];
    out[17] = aux.Ex_ct[j_aux];
    out[18] = aux.Hy_ct[j_aux];
    out[19] = aux.Ex_cr_in[k_aux];
    out[20] = aux.Ex_cr_out[k_aux];
    out[21] = aux.Hy_cr_in[k_aux_h];
    out[22] = aux.Hy_cr_out[k_aux_h];
    out[23] = aux.Ex_auxiliary[clamp_probe_index(c.aux_source_center, 0, c.aux_line_cells)];
    out[24] = aux.Hy_auxiliary[clamp_probe_index(c.aux_source_center, 0, c.aux_line_cells - 1)];
    out[25] = aux.Ex_cr[clamp_probe_index(c.tf_ke, 0, c.nz)];
    out[26] = aux.Ex_cl[clamp_probe_index(c.tf_ke, 0, c.nz)];
    out[27] = aux.Ex_ct[clamp_probe_index(c.tf_js, 0, c.ny)];
}

__global__ void d2_store_old_e_kernel(const double* Ex, const double* Ey, const double* Ez,
    double* Ex_old, double* Ey_old, double* Ez_old,
    int ex_count, int ey_count, int ez_count)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < ex_count) Ex_old[n] = Ex[n];
    if (n < ey_count) Ey_old[n] = Ey[n];
    if (n < ez_count) Ez_old[n] = Ez[n];
}

__global__ void d2_update_e_kernel(double* Ex, double* Ey, double* Ez,
    double* Jx, double* Jy, double* Jz,
    const double* Hx, const double* Hy, const double* Hz,
    int d2_ny, int d2_nz, int plasma_js0, int plasma_je0,
    int plasma_ks0, int plasma_ke0,
    int cpml_n_yn, int cpml_n_yp, int cpml_n_zn, int cpml_n_zp,
    double Cexhy, double Cexhz, double Ceyhx, double Cezhx,
    double Cexjx, double Ceyjy, double Cezjz)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int ex_cols = d2_nz + 1;
    const int ey_cols = d2_nz + 1;
    const int ez_cols = d2_nz;
    const int hx_cols = d2_nz;
    const int hy_cols = d2_nz;
    const int hz_cols = d2_nz + 1;
    const int ex_count = (d2_ny + 1) * (d2_nz + 1);
    const int ey_count = d2_ny * (d2_nz + 1);
    const int ez_count = (d2_ny + 1) * d2_nz;

    if (n < ex_count) {
        const int j = n / ex_cols;
        const int k = n - j * ex_cols;
        if (j > 0 && j < d2_ny && k > 0 && k < d2_nz) {
            if (j >= plasma_js0 && j <= plasma_je0 && k >= plasma_ks0 && k <= plasma_ke0) {
            const D2Current mat = d2_z_current[k];
                Jx[n] = mat.decay * Jx[n] + mat.drive * Ex[n];
                Ex[n] += Cexjx * Jx[n];
            }
        }

        if (k > 0 && k < d2_nz) {
            const bool z_cpml_column = (k <= cpml_n_zn) || (k >= d2_nz - cpml_n_zp);
            const bool ex_hy_base = z_cpml_column || (j > 0 && j < d2_ny);
            if (ex_hy_base) {
                Ex[n] += Cexhy * (Hy[d2_idx(j, k, hy_cols)] - Hy[d2_idx(j, k - 1, hy_cols)]);
            }
        }

        if (j > 0 && j < d2_ny) {
            const bool y_cpml_row = (j <= cpml_n_yn) || (j >= d2_ny - cpml_n_yp);
            const bool z_plain_column = (k < cpml_n_zn) || (k > cpml_n_zn && k < d2_nz);
            if (y_cpml_row || z_plain_column) {
                Ex[n] += Cexhz * (Hz[d2_idx(j, k, hz_cols)] - Hz[d2_idx(j - 1, k, hz_cols)]);
            }
        }
    }

    if (n < ey_count) {
        const int j = n / ey_cols;
        const int k = n - j * ey_cols;
        if (k > 0 && k < d2_nz) {
            if (j >= plasma_js0 && j < plasma_je0 && k >= plasma_ks0 && k <= plasma_ke0) {
            const D2Current mat = d2_z_current[k];
                Jy[n] = mat.decay * Jy[n] + mat.drive * Ey[n];
                Ey[n] += Ceyjy * Jy[n];
            }
            Ey[n] += Ceyhx * (Hx[d2_idx(j, k, hx_cols)] - Hx[d2_idx(j, k - 1, hx_cols)]);
        }
    }

    if (n < ez_count) {
        const int j = n / ez_cols;
        const int k = n - j * ez_cols;
        if (j > 0 && j < d2_ny) {
            if (j >= plasma_js0 && j <= plasma_je0 && k >= plasma_ks0 && k < plasma_ke0) {
            const D2Current mat = d2_z_current[k];
                Jz[n] = mat.decay * Jz[n] + mat.drive * Ez[n];
                Ez[n] += Cezjz * Jz[n];
            }
            Ez[n] += Cezhx * (Hx[d2_idx(j, k, hx_cols)] - Hx[d2_idx(j - 1, k, hx_cols)]);
        }
    }
}

__global__ void d2_update_h_kernel(double* Hx, double* Hy, double* Hz,
    const double* Ex, const double* Ey, const double* Ez,
    int d2_ny, int d2_nz, double Chxey, double Chxez, double Chyex, double Chzex)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int hx_count = d2_ny * d2_nz;
    const int hy_count = (d2_ny + 1) * d2_nz;
    const int hz_count = d2_ny * (d2_nz + 1);

    if (n < hx_count) {
        const int j = n / d2_nz;
        const int k = n - j * d2_nz;
        Hx[n] += Chxey * (Ey[d2_idx(j, k + 1, d2_nz + 1)] - Ey[d2_idx(j, k, d2_nz + 1)]) +
            Chxez * (Ez[d2_idx(j + 1, k, d2_nz)] - Ez[d2_idx(j, k, d2_nz)]);
    }

    if (n < hy_count) {
        const int j = n / d2_nz;
        const int k = n - j * d2_nz;
        Hy[n] += Chyex * (Ex[d2_idx(j, k + 1, d2_nz + 1)] - Ex[d2_idx(j, k, d2_nz + 1)]);
    }

    if (n < hz_count) {
        const int j = n / (d2_nz + 1);
        const int k = n - j * (d2_nz + 1);
        Hz[n] += Chzex * (Ex[d2_idx(j + 1, k, d2_nz + 1)] - Ex[d2_idx(j, k, d2_nz + 1)]);
    }
}

__global__ void d2_cpml_e_kernel(double* Ex, double* Ey, double* Ez,
    const double* Hx, const double* Hy, const double* Hz,
    d2_cpml_pack cpml, int d2_ny, int d2_nz,
    double Cexhy, double Cexhz, double Ceyhx, double Cezhx,
    double d2_dy, double d2_dz)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int ex_cols = d2_nz + 1;
    const int ey_cols = d2_nz + 1;
    const int ez_cols = d2_nz;
    const int hx_cols = d2_nz;
    const int hy_cols = d2_nz;
    const int hz_cols = d2_nz + 1;
    const int ex_count = (d2_ny + 1) * (d2_nz + 1);
    const int ey_count = d2_ny * (d2_nz + 1);
    const int ez_count = (d2_ny + 1) * d2_nz;

    if (n < ex_count) {
        const int j = n / ex_cols;
        const int k = n - j * ex_cols;
        if (j > 0 && j < d2_ny) {
            const double diff_y = Hz[d2_idx(j, k, hz_cols)] - Hz[d2_idx(j - 1, k, hz_cols)];
            if (j <= cpml.n_yn) {
                const int p = j - 1;
                d2_cpml_add(Ex[n], cpml.Psi_exy_yn, d2_idx(p, k, hz_cols),
                    cpml.kex_yn, cpml.aex_yn, cpml.bex_yn, p, Cexhz, Cexhz * d2_dy, diff_y);
            }
            else if (j >= d2_ny - cpml.n_yp) {
                const int p = j - (d2_ny - cpml.n_yp);
                d2_cpml_add(Ex[n], cpml.Psi_exy_yp, d2_idx(p, k, hz_cols),
                    cpml.kex_yp, cpml.aex_yp, cpml.bex_yp, p, Cexhz, Cexhz * d2_dy, diff_y);
            }
        }

        if (k > 0 && k < d2_nz) {
            const double diff_z = Hy[d2_idx(j, k, hy_cols)] - Hy[d2_idx(j, k - 1, hy_cols)];
            if (k <= cpml.n_zn) {
                const int p = k - 1;
                d2_cpml_add(Ex[n], cpml.Psi_exz_zn, d2_idx(j, p, cpml.n_zn),
                    cpml.kex_zn, cpml.aex_zn, cpml.bex_zn, p, Cexhy, Cexhy * d2_dz, diff_z);
            }
            else if (k >= d2_nz - cpml.n_zp) {
                const int p = k - (d2_nz - cpml.n_zp);
                d2_cpml_add(Ex[n], cpml.Psi_exz_zp, d2_idx(j, p, cpml.n_zp),
                    cpml.kex_zp, cpml.aex_zp, cpml.bex_zp, p, Cexhy, Cexhy * d2_dz, diff_z);
            }
        }
    }

    if (n < ey_count) {
        const int j = n / ey_cols;
        const int k = n - j * ey_cols;
        if (k > 0 && k < d2_nz) {
            const double diff_z = Hx[d2_idx(j, k, hx_cols)] - Hx[d2_idx(j, k - 1, hx_cols)];
            if (k <= cpml.n_zn) {
                const int p = k - 1;
                d2_cpml_add(Ey[n], cpml.Psi_eyz_zn, d2_idx(j, p, cpml.n_zn),
                    cpml.kex_zn, cpml.aex_zn, cpml.bex_zn, p, Ceyhx, Ceyhx * d2_dz, diff_z);
            }
            else if (k >= d2_nz - cpml.n_zp) {
                const int p = k - (d2_nz - cpml.n_zp);
                d2_cpml_add(Ey[n], cpml.Psi_eyz_zp, d2_idx(j, p, cpml.n_zp),
                    cpml.kex_zp, cpml.aex_zp, cpml.bex_zp, p, Ceyhx, Ceyhx * d2_dz, diff_z);
            }
        }
    }

    if (n < ez_count) {
        const int j = n / ez_cols;
        const int k = n - j * ez_cols;
        if (j > 0 && j < d2_ny) {
            const double diff_y = Hx[d2_idx(j, k, hx_cols)] - Hx[d2_idx(j - 1, k, hx_cols)];
            if (j <= cpml.n_yn) {
                const int p = j - 1;
                d2_cpml_add(Ez[n], cpml.Psi_ezy_yn, d2_idx(p, k, ez_cols),
                    cpml.kex_yn, cpml.aex_yn, cpml.bex_yn, p, Cezhx, Cezhx * d2_dy, diff_y);
            }
            else if (j >= d2_ny - cpml.n_yp) {
                const int p = j - (d2_ny - cpml.n_yp);
                d2_cpml_add(Ez[n], cpml.Psi_ezy_yp, d2_idx(p, k, ez_cols),
                    cpml.kex_yp, cpml.aex_yp, cpml.bex_yp, p, Cezhx, Cezhx * d2_dy, diff_y);
            }
        }
    }
}

__global__ void d2_cpml_h_kernel(double* Hx, double* Hy, double* Hz,
    const double* Ex, const double* Ey, const double* Ez,
    d2_cpml_pack cpml, int d2_ny, int d2_nz,
    double Chxey, double Chxez, double Chyex, double Chzex,
    double d2_dy, double d2_dz)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int hx_count = d2_ny * d2_nz;
    const int hy_count = (d2_ny + 1) * d2_nz;
    const int hz_count = d2_ny * (d2_nz + 1);

    if (n < hx_count) {
        const int j = n / d2_nz;
        const int k = n - j * d2_nz;
        const double diff_z = Ey[d2_idx(j, k + 1, d2_nz + 1)] - Ey[d2_idx(j, k, d2_nz + 1)];
        if (k < cpml.n_zn) {
            d2_cpml_add(Hx[n], cpml.Psi_hxz_zn, d2_idx(j, k, cpml.n_zn),
                cpml.kmx_zn, cpml.amx_zn, cpml.bmx_zn, k, Chxey, Chxey * d2_dz, diff_z);
        }
        else if (k >= d2_nz - cpml.n_zp) {
            const int p = k - (d2_nz - cpml.n_zp);
            d2_cpml_add(Hx[n], cpml.Psi_hxz_zp, d2_idx(j, p, cpml.n_zp),
                cpml.kmx_zp, cpml.amx_zp, cpml.bmx_zp, p, Chxey, Chxey * d2_dz, diff_z);
        }

        const double diff_y = Ez[d2_idx(j + 1, k, d2_nz)] - Ez[d2_idx(j, k, d2_nz)];
        if (j < cpml.n_yn) {
            d2_cpml_add(Hx[n], cpml.Psi_hxy_yn, d2_idx(j, k, d2_nz),
                cpml.kmx_yn, cpml.amx_yn, cpml.bmx_yn, j, Chxez, Chxez * d2_dy, diff_y);
        }
        else if (j >= d2_ny - cpml.n_yp) {
            const int p = j - (d2_ny - cpml.n_yp);
            d2_cpml_add(Hx[n], cpml.Psi_hxy_yp, d2_idx(p, k, d2_nz),
                cpml.kmx_yp, cpml.amx_yp, cpml.bmx_yp, p, Chxez, Chxez * d2_dy, diff_y);
        }
    }

    if (n < hy_count) {
        const int j = n / d2_nz;
        const int k = n - j * d2_nz;
        const double diff_z = Ex[d2_idx(j, k + 1, d2_nz + 1)] - Ex[d2_idx(j, k, d2_nz + 1)];
        if (k < cpml.n_zn) {
            d2_cpml_add(Hy[n], cpml.Psi_hyz_zn, d2_idx(j, k, cpml.n_zn),
                cpml.kmx_zn, cpml.amx_zn, cpml.bmx_zn, k, Chyex, Chyex * d2_dz, diff_z);
        }
        else if (k >= d2_nz - cpml.n_zp) {
            const int p = k - (d2_nz - cpml.n_zp);
            d2_cpml_add(Hy[n], cpml.Psi_hyz_zp, d2_idx(j, p, cpml.n_zp),
                cpml.kmx_zp, cpml.amx_zp, cpml.bmx_zp, p, Chyex, Chyex * d2_dz, diff_z);
        }
    }

    if (n < hz_count) {
        const int j = n / (d2_nz + 1);
        const int k = n - j * (d2_nz + 1);
        const double diff_y = Ex[d2_idx(j + 1, k, d2_nz + 1)] - Ex[d2_idx(j, k, d2_nz + 1)];
        if (j < cpml.n_yn) {
            d2_cpml_add(Hz[n], cpml.Psi_hzy_yn, d2_idx(j, k, d2_nz + 1),
                cpml.kmx_yn, cpml.amx_yn, cpml.bmx_yn, j, Chzex, Chzex * d2_dy, diff_y);
        }
        else if (j >= d2_ny - cpml.n_yp) {
            const int p = j - (d2_ny - cpml.n_yp);
            d2_cpml_add(Hz[n], cpml.Psi_hzy_yp, d2_idx(p, k, d2_nz + 1),
                cpml.kmx_yp, cpml.amx_yp, cpml.bmx_yp, p, Chzex, Chzex * d2_dy, diff_y);
        }
    }
}

__global__ void d2_fill_sftf_e_kernel(int kind, double* out,
    const double* Ex_old, const double* Ey_old, const double* Ez_old,
    int d2_ny, int d2_nz, double X0, double Y0, double Z0, double phi,
    double w_tm, double w_te)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int dim1 = 0;
    int dim2 = 0;
    int I = 0;
    int J = 0;
    int K = 0;
    int out_comp = 0;

    switch (kind) {
    case 0: dim1 = jb_D - j0_D;     dim2 = kc_D - k0_D + 1; if (n >= dim1 * dim2) return; I = i0_D + 1;                 J = j0_D + 1 + n / dim2; K = k0_D + 1 + n % dim2; out_comp = 1; break;
    case 1: dim1 = jb_D - j0_D;     dim2 = kc_D - k0_D + 1; if (n >= dim1 * dim2) return; I = ia_D + 1;                 J = j0_D + 1 + n / dim2; K = k0_D + 1 + n % dim2; out_comp = 1; break;
    case 2: dim1 = ia_D - i0_D;     dim2 = kc_D - k0_D + 1; if (n >= dim1 * dim2) return; I = i0_D + 1 + n / dim2;      J = j0_D + 1;            K = k0_D + 1 + n % dim2; out_comp = 0; break;
    case 3: dim1 = ia_D - i0_D;     dim2 = kc_D - k0_D + 1; if (n >= dim1 * dim2) return; I = i0_D + 1 + n / dim2;      J = jb_D + 1;            K = k0_D + 1 + n % dim2; out_comp = 0; break;
    case 4: dim1 = ia_D - i0_D;     dim2 = jb_D - j0_D + 1; if (n >= dim1 * dim2) return; I = i0_D + 1 + n / dim2;      J = j0_D + 1 + n % dim2; K = k0_D + 1;            out_comp = 0; break;
    case 5: dim1 = ia_D - i0_D;     dim2 = jb_D - j0_D + 1; if (n >= dim1 * dim2) return; I = i0_D + 1 + n / dim2;      J = j0_D + 1 + n % dim2; K = kc_D + 1;            out_comp = 0; break;
    case 6: dim1 = ia_D - i0_D + 1; dim2 = jb_D - j0_D;     if (n >= dim1 * dim2) return; I = i0_D + 1 + n / dim2;      J = j0_D + 1 + n % dim2; K = k0_D + 1;            out_comp = 1; break;
    case 7: dim1 = ia_D - i0_D + 1; dim2 = jb_D - j0_D;     if (n >= dim1 * dim2) return; I = i0_D + 1 + n / dim2;      J = j0_D + 1 + n % dim2; K = kc_D + 1;            out_comp = 1; break;
    case 8: dim1 = jb_D - j0_D + 1; dim2 = kc_D - k0_D;     if (n >= dim1 * dim2) return; I = i0_D + 1;                 J = j0_D + 1 + n / dim2; K = k0_D + 1 + n % dim2; out_comp = 2; break;
    case 9: dim1 = jb_D - j0_D + 1; dim2 = kc_D - k0_D;     if (n >= dim1 * dim2) return; I = ia_D + 1;                 J = j0_D + 1 + n / dim2; K = k0_D + 1 + n % dim2; out_comp = 2; break;
    case 10: dim1 = ia_D - i0_D + 1; dim2 = kc_D - k0_D;    if (n >= dim1 * dim2) return; I = i0_D + 1 + n / dim2;      J = j0_D + 1;            K = k0_D + 1 + n % dim2; out_comp = 2; break;
    default: dim1 = ia_D - i0_D + 1; dim2 = kc_D - k0_D;    if (n >= dim1 * dim2) return; I = i0_D + 1 + n / dim2;      J = jb_D + 1;            K = k0_D + 1 + n % dim2; out_comp = 2; break;
    }

    double xg, yg, zg;
    d2_yee_position(out_comp, I, J, K, xg, yg, zg);
    const double cp = cos(phi);
    const double sp = sin(phi);
    const double u = -(xg - X0) * sp + (yg - Y0) * cp;
    const double z = zg - Z0;
    const double Ex_local = w_tm * d2_sample_component(Ex_old, Ey_old, Ez_old, NULL, NULL, NULL, d2_ny, d2_nz, u, z, 0);
    const double Ey_local = w_te * d2_sample_component(Ex_old, Ey_old, Ez_old, NULL, NULL, NULL, d2_ny, d2_nz, u, z, 1);
    const double Ez_local = w_te * d2_sample_component(Ex_old, Ey_old, Ez_old, NULL, NULL, NULL, d2_ny, d2_nz, u, z, 2);

    if (out_comp == 0) out[n] = cp * Ex_local - sp * Ey_local;
    else if (out_comp == 1) out[n] = sp * Ex_local + cp * Ey_local;
    else out[n] = Ez_local;
}

__global__ void d2_fill_sftf_h_kernel(int kind, double* out,
    const double* Hx, const double* Hy, const double* Hz,
    int d2_ny, int d2_nz, double X0, double Y0, double Z0, double phi,
    double w_tm, double w_te, double sign_TE_Hx)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int dim1 = 0;
    int dim2 = 0;
    int I = 0;
    int J = 0;
    int K = 0;
    int out_comp = 3;

    switch (kind) {
    case 0: dim1 = jb_D - j0_D;     dim2 = kc_D - k0_D + 1; if (n >= dim1 * dim2) return; I = i0_D;                     J = j0_D + 1 + n / dim2; K = k0_D + 1 + n % dim2; out_comp = 5; break;
    case 1: dim1 = jb_D - j0_D;     dim2 = kc_D - k0_D + 1; if (n >= dim1 * dim2) return; I = ia_D + 1;                 J = j0_D + 1 + n / dim2; K = k0_D + 1 + n % dim2; out_comp = 5; break;
    case 2: dim1 = ia_D - i0_D;     dim2 = kc_D - k0_D + 1; if (n >= dim1 * dim2) return; I = i0_D + 1 + n / dim2;      J = j0_D;                K = k0_D + 1 + n % dim2; out_comp = 5; break;
    case 3: dim1 = ia_D - i0_D;     dim2 = kc_D - k0_D + 1; if (n >= dim1 * dim2) return; I = i0_D + 1 + n / dim2;      J = jb_D + 1;            K = k0_D + 1 + n % dim2; out_comp = 5; break;
    case 4: dim1 = jb_D - j0_D + 1; dim2 = kc_D - k0_D;     if (n >= dim1 * dim2) return; I = i0_D;                     J = j0_D + 1 + n / dim2; K = k0_D + 1 + n % dim2; out_comp = 4; break;
    case 5: dim1 = jb_D - j0_D + 1; dim2 = kc_D - k0_D;     if (n >= dim1 * dim2) return; I = ia_D + 1;                 J = j0_D + 1 + n / dim2; K = k0_D + 1 + n % dim2; out_comp = 4; break;
    case 6: dim1 = ia_D - i0_D + 1; dim2 = kc_D - k0_D;     if (n >= dim1 * dim2) return; I = i0_D + 1 + n / dim2;      J = j0_D;                K = k0_D + 1 + n % dim2; out_comp = 3; break;
    case 7: dim1 = ia_D - i0_D + 1; dim2 = kc_D - k0_D;     if (n >= dim1 * dim2) return; I = i0_D + 1 + n / dim2;      J = jb_D + 1;            K = k0_D + 1 + n % dim2; out_comp = 3; break;
    case 8: dim1 = ia_D - i0_D;     dim2 = jb_D - j0_D + 1; if (n >= dim1 * dim2) return; I = i0_D + 1 + n / dim2;      J = j0_D + 1 + n % dim2; K = k0_D;                out_comp = 4; break;
    case 9: dim1 = ia_D - i0_D;     dim2 = jb_D - j0_D + 1; if (n >= dim1 * dim2) return; I = i0_D + 1 + n / dim2;      J = j0_D + 1 + n % dim2; K = kc_D + 1;            out_comp = 4; break;
    case 10: dim1 = ia_D - i0_D + 1; dim2 = jb_D - j0_D;    if (n >= dim1 * dim2) return; I = i0_D + 1 + n / dim2;      J = j0_D + 1 + n % dim2; K = k0_D;                out_comp = 3; break;
    default: dim1 = ia_D - i0_D + 1; dim2 = jb_D - j0_D;    if (n >= dim1 * dim2) return; I = i0_D + 1 + n / dim2;      J = j0_D + 1 + n % dim2; K = kc_D + 1;            out_comp = 3; break;
    }

    double xg, yg, zg;
    d2_yee_position(out_comp, I, J, K, xg, yg, zg);
    const double cp = cos(phi);
    const double sp = sin(phi);
    const double u = -(xg - X0) * sp + (yg - Y0) * cp;
    const double z = zg - Z0;
    const double Hx_local = sign_TE_Hx * w_te * d2_sample_component(NULL, NULL, NULL, Hx, Hy, Hz, d2_ny, d2_nz, u, z, 3);
    const double Hy_local = w_tm * d2_sample_component(NULL, NULL, NULL, Hx, Hy, Hz, d2_ny, d2_nz, u, z, 4);
    const double Hz_local = w_tm * d2_sample_component(NULL, NULL, NULL, Hx, Hy, Hz, d2_ny, d2_nz, u, z, 5);

    if (out_comp == 3) out[n] = cp * Hx_local - sp * Hy_local;
    else if (out_comp == 4) out[n] = sp * Hx_local + cp * Hy_local;
    else out[n] = Hz_local;
}

__global__ void kernalSFTF_H_x1(double* Hz, double* eyi0, double* eyia) {

    const int j = j0_D + blockIdx.x;  // y: [j0_D+1 .. jb_D] 
    const int k = k0_D + threadIdx.y;   // z: [k0_D+1 .. kc_D+1]
    int tid = blockIdx.x * blockDim.y + threadIdx.y;


    // 写回 Hz（再做 x 向安全检查）
    const int iL = i0_D - 1;  // x- 面
    const int iR = ia_D;      // x+ 面
    const int pitchXY = hzNz * hzNy;
    Hz[iL * pitchXY + j * hzNz + k] += ch_D * eyi0[tid];
    Hz[iR * pitchXY + j * hzNz + k] -= ch_D * eyia[tid];

}

__global__ void kernalSFTF_H_x2(double* Hy, double* ezi0, double* ezia) {

    const int j = j0_D + blockIdx.x;  // y: [j0_D+1 .. jb_D] 
    const int k = k0_D + threadIdx.y;   // z: [k0_D .. kc_D-1]

    int tid = blockIdx.x * blockDim.y + threadIdx.y;



    const int iL = i0_D - 1;
    const int iR = ia_D;
    Hy[iL * hyNz * hyNy + j * hyNz + k] -= ch_D * ezi0[tid];
    Hy[iR * hyNz * hyNy + j * hyNz + k] += ch_D * ezia[tid];

}

__global__ void kernalSFTF_H_y1(double* Hz, double* exj0, double* exjb) {


    const int i = i0_D + blockIdx.x;
    const int k = k0_D + threadIdx.y;

    int tid = blockIdx.x * blockDim.y + threadIdx.y;


    const int jL = j0_D - 1;
    const int jR = jb_D;
    Hz[i * hzNz * hzNy + jL * hzNz + k] -= ch_D * exj0[tid];
    Hz[i * hzNz * hzNy + jR * hzNz + k] += ch_D * exjb[tid];

}

__global__ void kernalSFTF_H_y2(double* Hx, double* ezj0, double* ezjb) {
    /********************************************************************************************
    ********** ����һά�ƽ�������ͶӰ�Ĺ�ϵ�������ӱ߽��ϸ��㴦��Ӧ�����䲨 ********************
    %��ֱx
    */
    const int i = i0_D + blockIdx.x;   // x: [i0_D .. ia_D-1]
    const int k = k0_D + threadIdx.y; // z: [k0_D .. kc_D]


    int tid = blockIdx.x * blockDim.y + threadIdx.y;


    const int jL = j0_D - 1;
    const int jR = jb_D;
    Hx[i * hxNz * hxNy + jL * hxNz + k] += ch_D * ezj0[tid];
    Hx[i * hxNz * hxNy + jR * hxNz + k] -= ch_D * ezjb[tid];

}

__global__ void kernalSFTF_H_z1(double* Hy, double* exk0, double* exkc) {

    const int j = j0_D + threadIdx.y;     // y: [j0_D .. jb_D-1]
    const int i = i0_D + blockIdx.x;   // x: [i0_D .. ia_D]

    int tid = blockIdx.x * blockDim.y + threadIdx.y;


    const int kL = k0_D - 1;
    const int kR = kc_D;
    Hy[i * hyNz * hyNy + j * hyNz + kL] += ch_D * exk0[tid];
    Hy[i * hyNz * hyNy + j * hyNz + kR] -= ch_D * exkc[tid];

}

__global__ void kernalSFTF_H_z2(double* Hx, double* eyk0, double* eykc) {




    const int i = i0_D + blockIdx.x;
    const int j = j0_D + threadIdx.y;

    int tid = blockIdx.x * blockDim.y + threadIdx.y;


    const int kL = k0_D - 1;
    const int kR = kc_D;

    Hx[i * hxNz * hxNy + j * hxNz + kL] -= ch_D * eyk0[tid];
    Hx[i * hxNz * hxNy + j * hxNz + kR] += ch_D * eykc[tid];

}

__global__
void update_ex_pml_kernel(
    double* __restrict__ dx,
    double* __restrict__ ex,
    const double* __restrict__ hz,
    const double* __restrict__ hy,
    const double* __restrict__ C1ex,
    const double* __restrict__ C2ex,
    const double* __restrict__ C3ex,
    const double* __restrict__ C4ex,
    const double* __restrict__ C5ex,
    const double* __restrict__ C6ex,
    const int* __restrict__ U_i,
    const int* __restrict__ U_j,
    const int* __restrict__ U_k,
    int U_count,
    int je_tot, int jh_tot, int ke_tot, int kh_tot)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= U_count) return;

    int i = U_i[n];
    int j = U_j[n];
    int k = U_k[n];

    // dx / ex 索引：ie_tot * jh_tot * kh_tot
    int idx = i * jh_tot * kh_tot + j * kh_tot + k;

    // hz 索引：ie_tot * je_tot * kh_tot
    int idx_hz_j = i * je_tot * kh_tot + j * kh_tot + k;
    int idx_hz_jm1 = i * je_tot * kh_tot + (j - 1) * kh_tot + k;

    // hy 索引：ie_tot * jh_tot * ke_tot
    int idx_hy_k = i * jh_tot * ke_tot + j * ke_tot + k;
    int idx_hy_km1 = i * jh_tot * ke_tot + j * ke_tot + (k - 1);

    // 相当于 dstore_ex[n]
    double old_dx = dx[idx];

    double curl = (hz[idx_hz_j] - hz[idx_hz_jm1]) -
        (hy[idx_hy_k] - hy[idx_hy_km1]);

    // 第一个 for：更新 dx
    double dx_new = C1ex[j] * dx[idx] + C2ex[j] * curl;
    dx[idx] = dx_new;

    // 第二个 for：更新 ex
    ex[idx] = C3ex[k] * ex[idx] +
        C4ex[k] * (C5ex[i] * dx_new - C6ex[i] * old_dx);
}


__global__
void update_ex_pljerc_kernel(
    double* __restrict__ phx,
    double* __restrict__ ex,
    const double* __restrict__ hz,
    const double* __restrict__ hy,
    const double* __restrict__ CA_Pex,
    const double* __restrict__ CB_Pex,
    const double* __restrict__ CC_Pex,
    const double* __restrict__ PHAex,
    const double* __restrict__ PHBex,
    const double* __restrict__ PHCex,
    const int* __restrict__ P_i,
    const int* __restrict__ P_j,
    const int* __restrict__ P_k,
    int P_count,
    int je_tot, int jh_tot, int ke_tot, int kh_tot)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= P_count) return;

    int i = P_i[n];
    int j = P_j[n];
    int k = P_k[n];

    // ex 索引：ie_tot * jh_tot * kh_tot
    int idx = i * jh_tot * kh_tot + j * kh_tot + k;

    // hz 索引：ie_tot * je_tot * kh_tot
    int idx_hz_j = i * je_tot * kh_tot + j * kh_tot + k;
    int idx_hz_jm1 = i * je_tot * kh_tot + (j - 1) * kh_tot + k;

    // hy 索引：ie_tot * jh_tot * ke_tot
    int idx_hy_k = i * jh_tot * ke_tot + j * ke_tot + k;
    int idx_hy_km1 = i * jh_tot * ke_tot + j * ke_tot + (k - 1);

    // 相当于 estore = ex(P_index_ex)
    double old_ex = ex[idx];
    double old_phx = phx[n];

    // 计算 curl
    double curl = (hz[idx_hz_j] - hz[idx_hz_jm1]) -
        (hy[idx_hy_k] - hy[idx_hy_km1]);

    // 第一个循环：更新 ex (第t+1时刻)
    double ex_new = CA_Pex[n] * old_ex +
        CB_Pex[n] * curl -
        CC_Pex[n] * old_phx; // 使用t时刻的phx(n)
    ex[idx] = ex_new;

    // 第二个循环：更新 phx (计算第t+1时刻phx，用于下一步迭代)
    double phx_new = PHAex[n] * ex_new +
        PHBex[n] * old_ex +
        PHCex[n] * old_phx;
    phx[n] = phx_new;
}

__global__
void update_ex_vacuum_kernel(
    double* __restrict__ ex,
    const double* __restrict__ hz,
    const double* __restrict__ hy,
    const double* __restrict__ epsvm,
    const double* __restrict__ sigvm,
    const int* __restrict__ obj_yb,
    const int* __restrict__ V_i,
    const int* __restrict__ V_j,
    const int* __restrict__ V_k,
    int V_count,
    int je_tot, int jh_tot, int ke_tot, int kh_tot,
    double dt, double eps0, double dl)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= V_count) return;

    int i = V_i[n];
    int j = V_j[n];
    int k = V_k[n];

    // ex 索引：ie_tot * jh_tot * kh_tot
    int idx_ex_val = i * jh_tot * kh_tot + j * kh_tot + k;

    // obj_yb 索引：ie_tot * je_tot * ke_tot
    int idx_obj1 = i * je_tot * ke_tot + (j - 1) * ke_tot + (k - 1);
    int idx_obj2 = i * je_tot * ke_tot + j * ke_tot + (k - 1);
    int idx_obj3 = i * je_tot * ke_tot + (j - 1) * ke_tot + k;
    int idx_obj4 = i * je_tot * ke_tot + j * ke_tot + k;

    double epsav = (epsvm[obj_yb[idx_obj1] - 1] +
        epsvm[obj_yb[idx_obj2] - 1] +
        epsvm[obj_yb[idx_obj3] - 1] +
        epsvm[obj_yb[idx_obj4] - 1]) * 0.25;
    double sigav = (sigvm[obj_yb[idx_obj1] - 1] +
        sigvm[obj_yb[idx_obj2] - 1] +
        sigvm[obj_yb[idx_obj3] - 1] +
        sigvm[obj_yb[idx_obj4] - 1]) * 0.25;

    double eaf = dt * sigav / (2.0 * epsav * eps0);
    double CA_V = (1.0 - eaf) / (1.0 + eaf);
    double CB_V = dt / (epsav * eps0) / (1.0 + eaf) / dl;

    // hz 索引：ie_tot * je_tot * kh_tot
    int idx_hz_j = i * je_tot * kh_tot + j * kh_tot + k;
    int idx_hz_jm1 = i * je_tot * kh_tot + (j - 1) * kh_tot + k;

    // hy 索引：ie_tot * jh_tot * ke_tot
    int idx_hy_k = i * jh_tot * ke_tot + j * ke_tot + k;
    int idx_hy_km1 = i * jh_tot * ke_tot + j * ke_tot + (k - 1);

    double curl = (hz[idx_hz_j] - hz[idx_hz_jm1]) -
        (hy[idx_hy_k] - hy[idx_hy_km1]);

    ex[idx_ex_val] = CA_V * ex[idx_ex_val] + CB_V * curl;
}
__global__
void update_ex_metal_kernel(
    double* __restrict__ ex,
    const double* __restrict__ hz,
    const double* __restrict__ hy,
    const double* __restrict__ epsvm,
    const double* __restrict__ sigvm,
    const int* __restrict__ obj_yb,
    const int* __restrict__ M_i,
    const int* __restrict__ M_j,
    const int* __restrict__ M_k,
    int M_count,
    int je_tot, int jh_tot, int ke_tot, int kh_tot,
    double dt, double eps0, double dl)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= M_count) return;

    int i = M_i[n];
    int j = M_j[n];
    int k = M_k[n];

    // ex 索引：ie_tot * jh_tot * kh_tot
    int idx_ex_val = i * jh_tot * kh_tot + j * kh_tot + k;

    // obj_yb 索引：ie_tot * je_tot * ke_tot
    int idx_obj1 = i * je_tot * ke_tot + (j - 1) * ke_tot + (k - 1);
    int idx_obj2 = i * je_tot * ke_tot + j * ke_tot + (k - 1);
    int idx_obj3 = i * je_tot * ke_tot + (j - 1) * ke_tot + k;
    int idx_obj4 = i * je_tot * ke_tot + j * ke_tot + k;

    double epsav = (epsvm[obj_yb[idx_obj1] - 1] +
        epsvm[obj_yb[idx_obj2] - 1] +
        epsvm[obj_yb[idx_obj3] - 1] +
        epsvm[obj_yb[idx_obj4] - 1]) * 0.25;
    double sigav = (sigvm[obj_yb[idx_obj1] - 1] +
        sigvm[obj_yb[idx_obj2] - 1] +
        sigvm[obj_yb[idx_obj3] - 1] +
        sigvm[obj_yb[idx_obj4] - 1]) * 0.25;

    double eaf = dt * sigav / (2.0 * epsav * eps0);
    double CA_M = (1.0 - eaf) / (1.0 + eaf);
    double CB_M = 0.0;  // 跟你 C++ 一样

    // hz 索引：ie_tot * je_tot * kh_tot
    int idx_hz_j = i * je_tot * kh_tot + j * kh_tot + k;
    int idx_hz_jm1 = i * je_tot * kh_tot + (j - 1) * kh_tot + k;

    // hy 索引：ie_tot * jh_tot * ke_tot
    int idx_hy_k = i * jh_tot * ke_tot + j * ke_tot + k;
    int idx_hy_km1 = i * jh_tot * ke_tot + j * ke_tot + (k - 1);

    double curl = (hz[idx_hz_j] - hz[idx_hz_jm1]) -
        (hy[idx_hy_k] - hy[idx_hy_km1]);

    ex[idx_ex_val] = CA_M * ex[idx_ex_val] + CB_M * curl; // CB_M=0 → 只剩 CA_M*ex
}
__global__
void update_ey_pml_kernel(
    double* __restrict__ dy,
    double* __restrict__ ey,
    const double* __restrict__ hx,
    const double* __restrict__ hz,
    const double* __restrict__ C1ey,
    const double* __restrict__ C2ey,
    const double* __restrict__ C3ey,
    const double* __restrict__ C4ey,
    const double* __restrict__ C5ey,
    const double* __restrict__ C6ey,
    const int* __restrict__ U_i,
    const int* __restrict__ U_j,
    const int* __restrict__ U_k,
    int U_count,
    int je_tot, int ke_tot, int kh_tot)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= U_count) return;

    int i = U_i[n];
    int j = U_j[n];
    int k = U_k[n];

    // dy / ey 索引：ih_tot * je_tot * kh_tot
    int idx = i * je_tot * kh_tot + j * kh_tot + k;

    // hx 索引：ih_tot * je_tot * ke_tot
    int idx_hx_k = i * je_tot * ke_tot + j * ke_tot + k;
    int idx_hx_km1 = i * je_tot * ke_tot + j * ke_tot + (k - 1);

    // hz 索引：ie_tot * je_tot * kh_tot
    int idx_hz_i = i * je_tot * kh_tot + j * kh_tot + k;
    int idx_hz_im1 = (i - 1) * je_tot * kh_tot + j * kh_tot + k;

    // 相当于 dstore_ey[n]
    double old_dy = dy[idx];

    double curl = (hx[idx_hx_k] - hx[idx_hx_km1]) -
        (hz[idx_hz_i] - hz[idx_hz_im1]);

    // 第一个 for：更新 dy
    double dy_new = C1ey[k] * dy[idx] + C2ey[k] * curl;
    dy[idx] = dy_new;

    // 第二个 for：更新 ey
    ey[idx] = C3ey[i] * ey[idx] +
        C4ey[i] * (C5ey[j] * dy_new - C6ey[j] * old_dy);
}
__global__
void update_ey_pljerc_kernel(
    double* __restrict__ phx,
    double* __restrict__ ex,
    const double* __restrict__ hz,
    const double* __restrict__ hy,
    const double* __restrict__ CA_Pex,
    const double* __restrict__ CB_Pex,
    const double* __restrict__ CC_Pex,
    const double* __restrict__ PHAex,
    const double* __restrict__ PHBex,
    const double* __restrict__ PHCex,
    const int* __restrict__ P_i,
    const int* __restrict__ P_j,
    const int* __restrict__ P_k,
    int P_count,
    int je_tot, int ke_tot, int kh_tot)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= P_count) return;

    int i = P_i[n];
    int j = P_j[n];
    int k = P_k[n];

    // ex 索引：ie_tot * jh_tot * kh_tot
    int idx = i * je_tot * kh_tot + j * kh_tot + k;

    // hz 索引：ie_tot * je_tot * kh_tot
    int idx_hz_j = i * je_tot * ke_tot + j * ke_tot + k;
    int idx_hz_jm1 = i * je_tot * ke_tot + j * ke_tot + k - 1;

    // hy 索引：ie_tot * jh_tot * ke_tot
    int idx_hy_k = i * je_tot * kh_tot + j * kh_tot + k;
    int idx_hy_km1 = (i - 1) * je_tot * kh_tot + j * kh_tot + k;

    // 相当于 estore = ex(P_index_ex)
    double old_ex = ex[idx];
    double old_phx = phx[n];

    // 计算 curl
    double curl = (hz[idx_hz_j] - hz[idx_hz_jm1]) -
        (hy[idx_hy_k] - hy[idx_hy_km1]);

    // 第一个循环：更新 ex (第t+1时刻)
    double ex_new = CA_Pex[n] * old_ex +
        CB_Pex[n] * curl -
        CC_Pex[n] * old_phx; // 使用t时刻的phx(n)
    ex[idx] = ex_new;

    // 第二个循环：更新 phx (计算第t+1时刻phx，用于下一步迭代)
    double phx_new = PHAex[n] * ex_new +
        PHBex[n] * old_ex +
        PHCex[n] * old_phx;
    phx[n] = phx_new;
}

//__global__
//void update_ey_pljerc_kernel(
//    double* __restrict__ phy,
//    double* __restrict__ ey,
//    const double* __restrict__ hx,
//    const double* __restrict__ hz,
//    const double* __restrict__ CA_Pey,
//    const double* __restrict__ CB_Pey,
//    const double* __restrict__ CC_Pey,
//    const double* __restrict__ PHAey,
//    const double* __restrict__ PHBey,
//    const double* __restrict__ PHCey,
//    const int* __restrict__ P_i,
//    const int* __restrict__ P_j,
//    const int* __restrict__ P_k,
//    int P_count,
//    int je_tot, int ke_tot, int kh_tot)
//{
//    int n = blockIdx.x * blockDim.x + threadIdx.x;
//    if (n >= P_count) return;
//
//    int i = P_i[n];
//    int j = P_j[n];
//    int k = P_k[n];
//
//    // ey 索引：ih_tot * je_tot * kh_tot
//    int idx_ey = i * je_tot * kh_tot + j * kh_tot + k;
//
//    // hx 索引：ih_tot * je_tot * ke_tot
//    int idx_hx_k = i * je_tot * ke_tot + j * ke_tot + k;
//    int idx_hx_km1 = i * je_tot * ke_tot + j * ke_tot + (k - 1);
//
//    // hz 索引：ie_tot * je_tot * kh_tot
//    int idx_hz_i = i * je_tot * kh_tot + j * kh_tot + k;
//    int idx_hz_im1 = (i - 1) * je_tot * kh_tot + j * kh_tot + k;
//
//    // 相当于 estore = ey(P_index_ey)
//    double old_ey = ey[idx_ey];
//    double old_phy = phy[n];
//
//    // 计算 curl
//    double curl = (hx[idx_hx_k] - hx[idx_hx_km1]) -
//        (hz[idx_hz_i] - hz[idx_hz_im1]);
//
//    // 第一个循环：更新 ey (第t+1时刻)
//    double ey_new = CA_Pey[n] * old_ey +
//        CB_Pey[n] * curl -
//        CC_Pey[n] * old_phy; // 使用t时刻的phy(n)
//    ey[idx_ey] = ey_new;
//
//    // 第二个循环：更新 phy (计算第t+1时刻phy，用于下一步迭代)
//    double phy_new = PHAey[n] * ey_new +
//        PHBey[n] * old_ey +
//        PHCey[n] * old_phy;
//    phy[n] = phy_new;
//}
__global__
void update_ey_vacuum_kernel(
    double* __restrict__ ey,
    const double* __restrict__ hx,
    const double* __restrict__ hz,
    const double* __restrict__ epsvm,
    const double* __restrict__ sigvm,
    const int* __restrict__ obj_yb,
    const int* __restrict__ V_i,
    const int* __restrict__ V_j,
    const int* __restrict__ V_k,
    int V_count,
    int je_tot, int ke_tot, int kh_tot,
    double dt, double eps0, double dl)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= V_count) return;

    int i = V_i[n];
    int j = V_j[n];
    int k = V_k[n];

    // ey 索引：ih_tot * je_tot * kh_tot
    int idx_ey_val = i * je_tot * kh_tot + j * kh_tot + k;

    // obj_yb 索引：ie_tot * je_tot * ke_tot
    int idx_obj1 = (i - 1) * je_tot * ke_tot + j * ke_tot + (k - 1);
    int idx_obj2 = i * je_tot * ke_tot + j * ke_tot + (k - 1);
    int idx_obj3 = (i - 1) * je_tot * ke_tot + j * ke_tot + k;
    int idx_obj4 = i * je_tot * ke_tot + j * ke_tot + k;

    double epsav = (epsvm[obj_yb[idx_obj1] - 1] +
        epsvm[obj_yb[idx_obj2] - 1] +
        epsvm[obj_yb[idx_obj3] - 1] +
        epsvm[obj_yb[idx_obj4] - 1]) * 0.25;
    double sigav = (sigvm[obj_yb[idx_obj1] - 1] +
        sigvm[obj_yb[idx_obj2] - 1] +
        sigvm[obj_yb[idx_obj3] - 1] +
        sigvm[obj_yb[idx_obj4] - 1]) * 0.25;

    double eaf = dt * sigav / (2.0 * epsav * eps0);
    double CA_V = (1.0 - eaf) / (1.0 + eaf);
    double CB_V = dt / (epsav * eps0) / (1.0 + eaf) / dl;

    // hx 索引：ih_tot * je_tot * ke_tot
    int idx_hx_k = i * je_tot * ke_tot + j * ke_tot + k;
    int idx_hx_km1 = i * je_tot * ke_tot + j * ke_tot + (k - 1);

    // hz 索引：ie_tot * je_tot * kh_tot
    int idx_hz_i = i * je_tot * kh_tot + j * kh_tot + k;
    int idx_hz_im1 = (i - 1) * je_tot * kh_tot + j * kh_tot + k;

    double curl = (hx[idx_hx_k] - hx[idx_hx_km1]) -
        (hz[idx_hz_i] - hz[idx_hz_im1]);

    ey[idx_ey_val] = CA_V * ey[idx_ey_val] + CB_V * curl;
}
__global__
void update_ey_metal_kernel(
    double* __restrict__ ey,
    const double* __restrict__ hx,
    const double* __restrict__ hz,
    const double* __restrict__ epsvm,
    const double* __restrict__ sigvm,
    const int* __restrict__ obj_yb,
    const int* __restrict__ M_i,
    const int* __restrict__ M_j,
    const int* __restrict__ M_k,
    int M_count,
    int je_tot, int ke_tot, int kh_tot,
    double dt, double eps0, double dl)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= M_count) return;

    int i = M_i[n];
    int j = M_j[n];
    int k = M_k[n];

    // ey 索引：ih_tot * je_tot * kh_tot
    int idx_ey_val = i * je_tot * kh_tot + j * kh_tot + k;

    // obj_yb 索引：ie_tot * je_tot * ke_tot
    int idx_obj1 = (i - 1) * je_tot * ke_tot + j * ke_tot + (k - 1);
    int idx_obj2 = i * je_tot * ke_tot + j * ke_tot + (k - 1);
    int idx_obj3 = (i - 1) * je_tot * ke_tot + j * ke_tot + k;
    int idx_obj4 = i * je_tot * ke_tot + j * ke_tot + k;

    double epsav = (epsvm[obj_yb[idx_obj1] - 1] +
        epsvm[obj_yb[idx_obj2] - 1] +
        epsvm[obj_yb[idx_obj3] - 1] +
        epsvm[obj_yb[idx_obj4] - 1]) * 0.25;

    // 这里按照你给的 C++ 原样来（前两项没有 -1）：
    double sigav = (sigvm[obj_yb[idx_obj1]] +
        sigvm[obj_yb[idx_obj2]] +
        sigvm[obj_yb[idx_obj3] - 1] +
        sigvm[obj_yb[idx_obj4] - 1]) * 0.25;

    double eaf = dt * sigav / (2.0 * epsav * eps0);
    double CA_M = (1.0 - eaf) / (1.0 + eaf);
    double CB_M = 0.0;  // 和你 CPU 代码一致

    // hx 索引：ih_tot * je_tot * ke_tot
    int idx_hx_k = i * je_tot * ke_tot + j * ke_tot + k;
    int idx_hx_km1 = i * je_tot * ke_tot + j * ke_tot + (k - 1);

    // hz 索引：ie_tot * je_tot * kh_tot
    int idx_hz_i = i * je_tot * kh_tot + j * kh_tot + k;
    int idx_hz_im1 = (i - 1) * je_tot * kh_tot + j * kh_tot + k;

    double curl = (hx[idx_hx_k] - hx[idx_hx_km1]) -
        (hz[idx_hz_i] - hz[idx_hz_im1]);

    ey[idx_ey_val] = CA_M * ey[idx_ey_val] + CB_M * curl; // CB_M=0 → 只剩 CA_M * ey
}
__global__
void update_ez_pml_kernel(
    double* __restrict__ dz,
    double* __restrict__ ez,
    const double* __restrict__ hy,
    const double* __restrict__ hx,
    const double* __restrict__ C1ez,
    const double* __restrict__ C2ez,
    const double* __restrict__ C3ez,
    const double* __restrict__ C4ez,
    const double* __restrict__ C5ez,
    const double* __restrict__ C6ez,
    const int* __restrict__ U_i,
    const int* __restrict__ U_j,
    const int* __restrict__ U_k,
    int U_count,
    int je_tot, int jh_tot, int ke_tot)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= U_count) return;

    int i = U_i[n];
    int j = U_j[n];
    int k = U_k[n];

    // dz / ez 索引：ih_tot * jh_tot * ke_tot
    int idx = i * jh_tot * ke_tot + j * ke_tot + k;

    // hy 索引：ie_tot * jh_tot * ke_tot
    int idx_hy_i = i * jh_tot * ke_tot + j * ke_tot + k;
    int idx_hy_im1 = (i - 1) * jh_tot * ke_tot + j * ke_tot + k;

    // hx 索引：ih_tot * je_tot * ke_tot
    int idx_hx_j = i * je_tot * ke_tot + j * ke_tot + k;
    int idx_hx_jm1 = i * je_tot * ke_tot + (j - 1) * ke_tot + k;

    // 相当于 dstore_ez[n]
    double old_dz = dz[idx];

    double curl = (hy[idx_hy_i] - hy[idx_hy_im1]) -
        (hx[idx_hx_j] - hx[idx_hx_jm1]);

    // 第一个 for：更新 dz
    double dz_new = C1ez[i] * dz[idx] + C2ez[i] * curl;
    dz[idx] = dz_new;

    // 第二个 for：更新 ez
    ez[idx] = C3ez[j] * ez[idx] +
        C4ez[j] * (C5ez[k] * dz_new - C6ez[k] * old_dz);
}

__global__
void update_ez_pljerc_kernel(
    double* __restrict__ phz,
    double* __restrict__ ez,
    const double* __restrict__ hy,
    const double* __restrict__ hx,
    const double* __restrict__ CA_Pez,
    const double* __restrict__ CB_Pez,
    const double* __restrict__ CC_Pez,
    const double* __restrict__ PHAez,
    const double* __restrict__ PHBez,
    const double* __restrict__ PHCez,
    const int* __restrict__ P_i,
    const int* __restrict__ P_j,
    const int* __restrict__ P_k,
    int P_count,
    int je_tot, int jh_tot, int ke_tot)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= P_count) return;

    int i = P_i[n];
    int j = P_j[n];
    int k = P_k[n];

    // ez 索引：ih_tot * jh_tot * ke_tot
    int idx = i * jh_tot * ke_tot + j * ke_tot + k;

    // hy 索引：ie_tot * jh_tot * ke_tot
    int idx_hy_i = i * jh_tot * ke_tot + j * ke_tot + k;
    int idx_hy_im1 = (i - 1) * jh_tot * ke_tot + j * ke_tot + k;

    // hx 索引：ih_tot * je_tot * ke_tot
    int idx_hx_j = i * je_tot * ke_tot + j * ke_tot + k;
    int idx_hx_jm1 = i * je_tot * ke_tot + (j - 1) * ke_tot + k;

    // 相当于 estore = ez(P_index_ez)
    double old_ez = ez[idx];
    double old_phz = phz[n];

    // 计算 curl
    double curl = (hy[idx_hy_i] - hy[idx_hy_im1]) -
        (hx[idx_hx_j] - hx[idx_hx_jm1]);

    // 第一个循环：更新 ez (第t+1时刻)
    double ez_new = CA_Pez[n] * old_ez +
        CB_Pez[n] * curl -
        CC_Pez[n] * old_phz; // 使用t时刻的phz(n)
    ez[idx] = ez_new;

    // 第二个循环：更新 phz (计算第t+1时刻phz，用于下一步迭代)
    double phz_new = PHAez[n] * ez_new +
        PHBez[n] * old_ez +
        PHCez[n] * old_phz;
    phz[n] = phz_new;
}
__global__
void update_ez_vacuum_kernel(
    double* __restrict__ ez,
    const double* __restrict__ hy,
    const double* __restrict__ hx,
    const double* __restrict__ epsvm,
    const double* __restrict__ sigvm,
    const int* __restrict__ obj_yb,
    const int* __restrict__ V_i,
    const int* __restrict__ V_j,
    const int* __restrict__ V_k,
    int V_count,
    int je_tot, int jh_tot, int ke_tot,
    double dt, double eps0, double dl)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= V_count) return;

    int i = V_i[n];
    int j = V_j[n];
    int k = V_k[n];

    // ez 索引：ih_tot * jh_tot * ke_tot
    int idx_ez_val = i * jh_tot * ke_tot + j * ke_tot + k;

    // obj_yb 索引：ie_tot * je_tot * ke_tot
    int idx_obj1 = (i - 1) * je_tot * ke_tot + (j - 1) * ke_tot + k;
    int idx_obj2 = i * je_tot * ke_tot + (j - 1) * ke_tot + k;
    int idx_obj3 = (i - 1) * je_tot * ke_tot + j * ke_tot + k;
    int idx_obj4 = i * je_tot * ke_tot + j * ke_tot + k;

    double epsav = (epsvm[obj_yb[idx_obj1] - 1] +
        epsvm[obj_yb[idx_obj2] - 1] +
        epsvm[obj_yb[idx_obj3] - 1] +
        epsvm[obj_yb[idx_obj4] - 1]) * 0.25;
    double sigav = (sigvm[obj_yb[idx_obj1] - 1] +
        sigvm[obj_yb[idx_obj2] - 1] +
        sigvm[obj_yb[idx_obj3] - 1] +
        sigvm[obj_yb[idx_obj4] - 1]) * 0.25;

    double eaf = dt * sigav / (2.0 * epsav * eps0);
    double CA_V = (1.0 - eaf) / (1.0 + eaf);
    double CB_V = dt / (epsav * eps0) / (1.0 + eaf) / dl;

    // hy 索引：ie_tot * jh_tot * ke_tot
    int idx_hy_i = i * jh_tot * ke_tot + j * ke_tot + k;
    int idx_hy_im1 = (i - 1) * jh_tot * ke_tot + j * ke_tot + k;

    // hx 索引：ih_tot * je_tot * ke_tot
    int idx_hx_j = i * je_tot * ke_tot + j * ke_tot + k;
    int idx_hx_jm1 = i * je_tot * ke_tot + (j - 1) * ke_tot + k;

    double curl = (hy[idx_hy_i] - hy[idx_hy_im1]) -
        (hx[idx_hx_j] - hx[idx_hx_jm1]);
    // ez[16 * jh_tot * ke_tot + 19 * ke_tot + 19] = ez[16 * jh_tot * ke_tot + 19 * ke_tot + 19]+ 1;
    ez[idx_ez_val] = CA_V * ez[idx_ez_val] + CB_V * curl;
    // ez[idx_ez_val] =  ez[idx_ez_val] +1;

}
__global__
void update_ez_metal_kernel(
    double* __restrict__ ez,
    const double* __restrict__ hy,
    const double* __restrict__ hx,
    const double* __restrict__ epsvm,
    const double* __restrict__ sigvm,
    const int* __restrict__ obj_yb,
    const int* __restrict__ M_i,
    const int* __restrict__ M_j,
    const int* __restrict__ M_k,
    int M_count,
    int je_tot, int jh_tot, int ke_tot,
    double dt, double eps0, double dl)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= M_count) return;

    int i = M_i[n];
    int j = M_j[n];
    int k = M_k[n];

    // ez 索引：ih_tot * jh_tot * ke_tot
    int idx_ez_val = i * jh_tot * ke_tot + j * ke_tot + k;

    // obj_yb 索引：ie_tot * je_tot * ke_tot
    int idx_obj1 = (i - 1) * je_tot * ke_tot + (j - 1) * ke_tot + k;
    int idx_obj2 = i * je_tot * ke_tot + (j - 1) * ke_tot + k;
    int idx_obj3 = (i - 1) * je_tot * ke_tot + j * ke_tot + k;
    int idx_obj4 = i * je_tot * ke_tot + j * ke_tot + k;

    double epsav = (epsvm[obj_yb[idx_obj1] - 1] +
        epsvm[obj_yb[idx_obj2] - 1] +
        epsvm[obj_yb[idx_obj3] - 1] +
        epsvm[obj_yb[idx_obj4] - 1]) * 0.25;
    double sigav = (sigvm[obj_yb[idx_obj1] - 1] +
        sigvm[obj_yb[idx_obj2] - 1] +
        sigvm[obj_yb[idx_obj3] - 1] +
        sigvm[obj_yb[idx_obj4] - 1]) * 0.25;

    double eaf = dt * sigav / (2.0 * epsav * eps0);
    double CA_M = (1.0 - eaf) / (1.0 + eaf);
    double CB_M = 0.0;  // 跟你 CPU 代码一致

    // hy 索引：ie_tot * jh_tot * ke_tot
    int idx_hy_i = i * jh_tot * ke_tot + j * ke_tot + k;
    int idx_hy_im1 = (i - 1) * jh_tot * ke_tot + j * ke_tot + k;

    // hx 索引：ih_tot * je_tot * ke_tot
    int idx_hx_j = i * je_tot * ke_tot + j * ke_tot + k;
    int idx_hx_jm1 = i * je_tot * ke_tot + (j - 1) * ke_tot + k;

    double curl = (hy[idx_hy_i] - hy[idx_hy_im1]) -
        (hx[idx_hx_j] - hx[idx_hx_jm1]);

    ez[idx_ez_val] = CA_M * ez[idx_ez_val] + CB_M * curl;  // CB_M = 0 → 只剩 CA_M * ez
}
__global__ void kernalSFTF_E_x1(double* Ey, double* hzi0, double* hzia) {
    //*******************************************************************************************
    const int j = j0_D + blockIdx.x;  // y: [j0_D+1 .. jb_D] 
    const int k = k0_D + threadIdx.y;   // z: [k0_D .. kc_D-1]

    const int iL = i0_D;
    const int iR = ia_D;


    int tid = blockIdx.x * blockDim.y + threadIdx.y;




    Ey[iL * eyNz * eyNy + j * eyNz + k] += ce_D * hzi0[tid];
    Ey[iR * eyNz * eyNy + j * eyNz + k] -= ce_D * hzia[tid];

}

__global__ void kernalSFTF_E_x2(double* Ez, double* hyi0, double* hyia) {


    const int j = j0_D + blockIdx.x;  // y: [j0_D+1 .. jb_D] 
    const int k = k0_D + threadIdx.y;   // z: [k0_D .. kc_D-1]
    int tid = blockIdx.x * blockDim.y + threadIdx.y;

    const int iL = i0_D;
    const int iR = ia_D;

    Ez[iL * ezNz * ezNy + j * ezNz + k] -= ce_D * hyi0[tid];
    Ez[iR * ezNz * ezNy + j * ezNz + k] += ce_D * hyia[tid];



}
__global__ void kernalSFTF_E_y1(double* Ex, double* hzj0, double* hzjb) {
    /********************************************************************************************
    ********** ����һά�ƽ�������ͶӰ�Ĺ�ϵ�������ӱ߽��ϸ��㴦��Ӧ�����䲨 ********************
    %��ֱx
    %�ʷ�����λ��i0_D��ey,hz*/
    const int i = i0_D + blockIdx.x;   // x: [i0_D .. ia_D-1]
    const int k = k0_D + threadIdx.y;   // z: [k0_D .. kc_D]
    const int jL = j0_D;
    const int jR = jb_D;
    int tid = blockIdx.x * blockDim.y + threadIdx.y;
    Ex[i * exNz * exNy + jL * exNz + k] -= ce_D * hzj0[tid];
    Ex[i * exNz * exNy + jR * exNz + k] += ce_D * hzjb[tid];

}

__global__ void kernalSFTF_E_y2(double* Ez, double* hxj0, double* hxjb) {

    const int k = k0_D + threadIdx.y;
    const int i = i0_D + blockIdx.x;

    const int jL = j0_D;
    const int jR = jb_D;
    int tid = blockIdx.x * blockDim.y + threadIdx.y;

    Ez[i * ezNz * ezNy + jL * ezNz + k] += ce_D * hxj0[tid];
    Ez[i * ezNz * ezNy + jR * ezNz + k] -= ce_D * hxjb[tid];



}

__global__ void kernalSFTF_E_z1(double* Ex, double* hyk0, double* hykc) {

    const int i = i0_D + blockIdx.x;
    const int j = j0_D + threadIdx.y;
    int tid = blockIdx.x * blockDim.y + threadIdx.y;


    const int kL = k0_D;
    const int kR = kc_D;
    Ex[i * exNz * exNy + j * exNz + kL] += ce_D * hyk0[tid];
    Ex[i * exNz * exNy + j * exNz + kR] -= ce_D * hykc[tid];

}

__global__ void kernalSFTF_E_z2(double* Ey, double* hxk0, double* hxkc) {

    const int j = j0_D + threadIdx.y;
    const int i = i0_D + blockIdx.x;
    int tid = blockIdx.x * blockDim.y + threadIdx.y;



    const int kL = k0_D;
    const int kR = kc_D;
    Ey[i * eyNz * eyNy + j * eyNz + kL] -= ce_D * hxk0[tid];
    Ey[i * eyNz * eyNy + j * eyNz + kR] += ce_D * hxkc[tid];

}



__global__ void calculate_NFFF_back(const int n, const double dt, const double farfield_fre, double* Ey, double* Ez, double* Hy, double* Hz,
    cuDoubleComplex* cmy_back, cuDoubleComplex* cmz_back, cuDoubleComplex* cjy_back, cuDoubleComplex* cjz_back) {



    int time_steps = n + 1;

    int ia = iout0_D;
    int iy = threadIdx.y; //jout0+1:joutb,
    int iz = blockIdx.x;//kout0+1:koutc+1
    int fideyb = ia * eyNz * eyNy + (jout0_D + iy) * eyNz + (kout0_D + iz);
    int fidhzb1 = ia * hzNz * hzNy + (jout0_D + iy) * hzNz + (kout0_D + iz);
    int fidhzb2 = (ia - 1) * hzNz * hzNy + (jout0_D + iy) * hzNz + (kout0_D + iz);

    int fidezb = ia * ezNz * ezNy + (jout0_D + iz) * ezNz + (kout0_D + iy);
    int fidhyb1 = ia * hyNz * hyNy + (jout0_D + iz) * hyNz + (kout0_D + iy);
    int fidhyb2 = (ia - 1) * hyNz * hyNy + (jout0_D + iz) * hyNz + (kout0_D + iy);



    int tid1 = blockIdx.x * (joutb_D - jout0_D) + threadIdx.y;
    int tid2 = threadIdx.y * (koutc_D - kout0_D + 1) + blockIdx.x;

    double real = cos(2 * pi * farfield_fre * time_steps * dt) * dt;
    double image = -sin(2 * pi * farfield_fre * time_steps * dt) * dt;
    cuDoubleComplex exp_e = make_cuDoubleComplex(real, image);

    //double real = 1;
    //double image = 0;
    //cuDoubleComplex exp_e = make_cuDoubleComplex(real, image);

    real = cos(2 * pi * farfield_fre * (time_steps - 0.5) * dt) * dt;
    image = -sin(2 * pi * farfield_fre * (time_steps - 0.5) * dt) * dt;
    cuDoubleComplex exp_h = make_cuDoubleComplex(real, image);

    cuDoubleComplex cmz_InterVar = make_cuDoubleComplex(Ey[fideyb], 0.0);
    cuDoubleComplex cmy_InterVar = make_cuDoubleComplex(Ez[fidezb], 0.0);
    cuDoubleComplex cjy_InterVar = make_cuDoubleComplex((0.5 * (Hz[fidhzb1] + Hz[fidhzb2])), 0.0);
    cuDoubleComplex cjz_InterVar = make_cuDoubleComplex((0.5 * (Hy[fidhyb1] + Hy[fidhyb2])), 0.0);

    cuDoubleComplex Mulresult = cuCmul(cmy_InterVar, exp_e);
    cmy_back[tid1] = cuCadd(cmy_back[tid1], Mulresult);
    //cmy_back[tid1] = cuCadd(cmy_back[tid1], exp_e);
    Mulresult = cuCmul(cmz_InterVar, exp_e);
    cmz_back[tid2] = cuCadd(cmz_back[tid2], Mulresult);

    Mulresult = cuCmul(cjy_InterVar, exp_h);
    cjy_back[tid2] = cuCadd(cjy_back[tid2], Mulresult);

    Mulresult = cuCmul(cjz_InterVar, exp_h);
    cjz_back[tid1] = cuCadd(cjz_back[tid1], Mulresult);
}





__global__ void calculate_NFFF_front(const int n, const double dt, const double farfield_fre, double* Ey, double* Ez, double* Hy, double* Hz,
    cuDoubleComplex* cmy_front, cuDoubleComplex* cmz_front, cuDoubleComplex* cjy_front, cuDoubleComplex* cjz_front) {

    int time_steps = n + 1;

    int ia = iouta_D;
    int iy = threadIdx.y; //jout0+1:joutb,
    int iz = blockIdx.x;//kout0+1:koutc+1
    int fidey = ia * eyNz * eyNy + (jout0_D + iy) * eyNz + (kout0_D + iz);
    int fidhz1 = ia * hzNz * hzNy + (jout0_D + iy) * hzNz + (kout0_D + iz);
    int fidhz2 = (ia - 1) * hzNz * hzNy + (jout0_D + iy) * hzNz + (kout0_D + iz);

    int fidez = ia * ezNz * ezNy + (jout0_D + iz) * ezNz + (kout0_D + iy);
    int fidhy1 = ia * hyNz * hyNy + (jout0_D + iz) * hyNz + (kout0_D + iy);
    int fidhy2 = (ia - 1) * hyNz * hyNy + (jout0_D + iz) * hyNz + (kout0_D + iy);



    int tid1 = blockIdx.x * (joutb_D - jout0_D) + threadIdx.y;
    int tid2 = threadIdx.y * (koutc_D - kout0_D + 1) + blockIdx.x;




    double real = cos(2 * pi * farfield_fre * time_steps * dt) * dt;
    double image = -sin(2 * pi * farfield_fre * time_steps * dt) * dt;
    cuDoubleComplex exp_e = make_cuDoubleComplex(real, image);

    real = cos(2 * pi * farfield_fre * (time_steps - 0.5) * dt) * dt;
    image = -sin(2 * pi * farfield_fre * (time_steps - 0.5) * dt) * dt;
    cuDoubleComplex exp_h = make_cuDoubleComplex(real, image);


    cuDoubleComplex cmz_InterVar = make_cuDoubleComplex(Ey[fidey], 0);
    cuDoubleComplex cmy_InterVar = make_cuDoubleComplex(Ez[fidez], 0);
    cuDoubleComplex cjy_InterVar = make_cuDoubleComplex((0.5 * (Hz[fidhz2] + Hz[fidhz1])), 0);
    cuDoubleComplex cjz_InterVar = make_cuDoubleComplex((0.5 * (Hy[fidhy2] + Hy[fidhy1])), 0);

    cuDoubleComplex Mulresult = cuCmul(cmy_InterVar, exp_e);
    cmy_front[tid1] = cuCadd(cmy_front[tid1], Mulresult);

    Mulresult = cuCmul(cmz_InterVar, exp_e);
    cmz_front[tid2] = cuCadd(cmz_front[tid2], Mulresult);

    Mulresult = cuCmul(cjy_InterVar, exp_h);
    cjy_front[tid2] = cuCadd(cjy_front[tid2], Mulresult);

    Mulresult = cuCmul(cjz_InterVar, exp_h);
    cjz_front[tid1] = cuCadd(cjz_front[tid1], Mulresult);
}

__global__ void calculate_NFFF_left(const int n, const double dt, const double farfield_fre, double* Ex, double* Ez, double* Hx, double* Hz,
    cuDoubleComplex* cmx_left, cuDoubleComplex* cmz_left, cuDoubleComplex* cjx_left, cuDoubleComplex* cjz_left) {

    int time_steps = n + 1;




    int ix = threadIdx.y;//jout0+1:joutb,
    int iz = blockIdx.x;//kout0+1:koutc+1

    int fidex = (iout0_D + ix) * exNz * exNy + jout0_D * exNz + (kout0_D + iz);
    int fidhz1 = (iout0_D + ix) * hzNz * hzNy + jout0_D * hzNz + (kout0_D + iz);
    int fidhz2 = (iout0_D + ix) * hzNz * hzNy + (jout0_D - 1) * hzNz + (kout0_D + iz);

    int fidez = (iout0_D + iz) * ezNz * ezNy + jout0_D * ezNz + (kout0_D + ix);
    int fidhx1 = (iout0_D + iz) * hxNz * hxNy + jout0_D * hxNz + (kout0_D + ix);
    int fidhx2 = (iout0_D + iz) * hxNz * hxNy + (jout0_D - 1) * hxNz + (kout0_D + ix);


    int tid1 = blockIdx.x * (iouta_D - iout0_D) + threadIdx.y;
    int tid2 = threadIdx.y * (koutc_D - kout0_D + 1) + blockIdx.x;


    double real = cos(2 * pi * farfield_fre * time_steps * dt) * dt;
    double image = -sin(2 * pi * farfield_fre * time_steps * dt) * dt;
    cuDoubleComplex exp_e = make_cuDoubleComplex(real, image);

    real = cos(2 * pi * farfield_fre * (time_steps - 0.5) * dt) * dt;
    image = -sin(2 * pi * farfield_fre * (time_steps - 0.5) * dt) * dt;
    cuDoubleComplex exp_h = make_cuDoubleComplex(real, image);


    cuDoubleComplex cmz_InterVar = make_cuDoubleComplex(Ex[fidex], 0);
    cuDoubleComplex cmx_InterVar = make_cuDoubleComplex(Ez[fidez], 0);
    cuDoubleComplex cjx_InterVar = make_cuDoubleComplex((0.5 * (Hz[fidhz2] + Hz[fidhz1])), 0);
    cuDoubleComplex cjz_InterVar = make_cuDoubleComplex((0.5 * (Hx[fidhx1] + Hx[fidhx2])), 0);

    cuDoubleComplex Mulresult = cuCmul(cmx_InterVar, exp_e);
    cmx_left[tid1] = cuCadd(cmx_left[tid1], Mulresult);

    Mulresult = cuCmul(cmz_InterVar, exp_e);
    cmz_left[tid2] = cuCadd(cmz_left[tid2], Mulresult);

    Mulresult = cuCmul(cjx_InterVar, exp_h);
    cjx_left[tid2] = cuCadd(cjx_left[tid2], Mulresult);

    Mulresult = cuCmul(cjz_InterVar, exp_h);
    cjz_left[tid1] = cuCadd(cjz_left[tid1], Mulresult);
}


__global__ void calculate_NFFF_right(const int n, const double dt, const double farfield_fre, double* Ex, double* Ez, double* Hx, double* Hz,
    cuDoubleComplex* cmx_right, cuDoubleComplex* cmz_right, cuDoubleComplex* cjx_right, cuDoubleComplex* cjz_right) {

    int time_steps = n + 1;




    int ix = threadIdx.y;//jout0+1:joutb,
    int iz = blockIdx.x;//kout0+1:koutc+1

    int fidex = (iout0_D + ix) * exNz * exNy + joutb_D * exNz + (kout0_D + iz);
    int fidhz1 = (iout0_D + ix) * hzNz * hzNy + joutb_D * hzNz + (kout0_D + iz);
    int fidhz2 = (iout0_D + ix) * hzNz * hzNy + (joutb_D - 1) * hzNz + (kout0_D + iz);

    int fidez = (iout0_D + iz) * ezNz * ezNy + joutb_D * ezNz + (kout0_D + ix);
    int fidhx1 = (iout0_D + iz) * hxNz * hxNy + joutb_D * hxNz + (kout0_D + ix);
    int fidhx2 = (iout0_D + iz) * hxNz * hxNy + (joutb_D - 1) * hxNz + (kout0_D + ix);


    int tid1 = blockIdx.x * (iouta_D - iout0_D) + threadIdx.y;
    int tid2 = threadIdx.y * (koutc_D - kout0_D + 1) + blockIdx.x;


    double real = cos(2 * pi * farfield_fre * time_steps * dt) * dt;
    double image = -sin(2 * pi * farfield_fre * time_steps * dt) * dt;
    cuDoubleComplex exp_e = make_cuDoubleComplex(real, image);

    real = cos(2 * pi * farfield_fre * (time_steps - 0.5) * dt) * dt;
    image = -sin(2 * pi * farfield_fre * (time_steps - 0.5) * dt) * dt;
    cuDoubleComplex exp_h = make_cuDoubleComplex(real, image);



    cuDoubleComplex cmz_InterVar = make_cuDoubleComplex(Ex[fidex], 0);
    cuDoubleComplex cmx_InterVar = make_cuDoubleComplex(Ez[fidez], 0);
    cuDoubleComplex cjx_InterVar = make_cuDoubleComplex((0.5 * (Hz[fidhz2] + Hz[fidhz1])), 0);
    cuDoubleComplex cjz_InterVar = make_cuDoubleComplex((0.5 * (Hx[fidhx1] + Hx[fidhx2])), 0);

    cuDoubleComplex Mulresult = cuCmul(cmx_InterVar, exp_e);
    cmx_right[tid1] = cuCadd(cmx_right[tid1], Mulresult);

    Mulresult = cuCmul(cmz_InterVar, exp_e);
    cmz_right[tid2] = cuCadd(cmz_right[tid2], Mulresult);

    Mulresult = cuCmul(cjx_InterVar, exp_h);
    cjx_right[tid2] = cuCadd(cjx_right[tid2], Mulresult);

    Mulresult = cuCmul(cjz_InterVar, exp_h);
    cjz_right[tid1] = cuCadd(cjz_right[tid1], Mulresult);
}


__global__ void calculate_NFFF_lower(const int n, const double dt, const double farfield_fre, double* Ex, double* Ey, double* Hx, double* Hy,
    cuDoubleComplex* cmx_lower, cuDoubleComplex* cmy_lower, cuDoubleComplex* cjx_lower, cuDoubleComplex* cjy_lower) {

    int time_steps = n + 1;




    int ix = threadIdx.y;//jout0+1:joutb,
    int iy = blockIdx.x;

    int fidex = (iout0_D + ix) * exNz * exNy + (jout0_D + iy) * exNz + kout0_D;
    int fidhy1 = (iout0_D + ix) * hyNz * hyNy + (jout0_D + iy) * hyNz + kout0_D;
    int fidhy2 = (iout0_D + ix) * hyNz * hyNy + (jout0_D + iy) * hyNz + (kout0_D - 1);

    int fidey = (iout0_D + iy) * eyNz * eyNy + (jout0_D + ix) * eyNz + kout0_D;
    int fidhx1 = (iout0_D + iy) * hxNz * hxNy + (jout0_D + ix) * hxNz + kout0_D;
    int fidhx2 = (iout0_D + iy) * hxNz * hxNy + (jout0_D + ix) * hxNz + (kout0_D - 1);


    int tid1 = blockIdx.x * (iouta_D - iout0_D) + threadIdx.y;
    int tid2 = threadIdx.y * (koutc_D - kout0_D + 1) + blockIdx.x;

    double real = cos(2 * pi * farfield_fre * time_steps * dt) * dt;
    double image = -sin(2 * pi * farfield_fre * time_steps * dt) * dt;
    cuDoubleComplex exp_e = make_cuDoubleComplex(real, image);

    real = cos(2 * pi * farfield_fre * (time_steps - 0.5) * dt) * dt;
    image = -sin(2 * pi * farfield_fre * (time_steps - 0.5) * dt) * dt;
    cuDoubleComplex exp_h = make_cuDoubleComplex(real, image);


    /*cuDoubleComplex cmx_InterVar = make_cuDoubleComplex((-0.5 * (Ey[fid] + Ey[fidey])), 0);
    cuDoubleComplex cmy_InterVar = make_cuDoubleComplex((0.5 * (Ex[fid] + Ex[fidex])), 0);
    cuDoubleComplex cjx_InterVar = make_cuDoubleComplex((0.25 * (Hy[fid] + Hy[fid_hy1] + Hy[fid_hy2] + Hy[fid_hy3])), 0);
    cuDoubleComplex cjy_InterVar = make_cuDoubleComplex((-0.25 * (Hx[fid] + Hx[fid_hx1] + Hx[fid_hx2] + Hx[fid_hx3])), 0);*/

    cuDoubleComplex cmx_InterVar = make_cuDoubleComplex(Ey[fidey], 0);
    cuDoubleComplex cmy_InterVar = make_cuDoubleComplex(Ex[fidex], 0);
    cuDoubleComplex cjx_InterVar = make_cuDoubleComplex((0.5 * (Hy[fidhy1] + Hy[fidhy2])), 0);
    cuDoubleComplex cjy_InterVar = make_cuDoubleComplex((0.5 * (Hx[fidhx1] + Hx[fidhx2])), 0);

    cuDoubleComplex Mulresult = cuCmul(cmx_InterVar, exp_e);
    cmx_lower[tid1] = cuCadd(cmx_lower[tid1], Mulresult);

    Mulresult = cuCmul(cmy_InterVar, exp_e);
    cmy_lower[tid2] = cuCadd(cmy_lower[tid2], Mulresult);

    Mulresult = cuCmul(cjx_InterVar, exp_h);
    cjx_lower[tid2] = cuCadd(cjx_lower[tid2], Mulresult);

    Mulresult = cuCmul(cjy_InterVar, exp_h);
    cjy_lower[tid1] = cuCadd(cjy_lower[tid1], Mulresult);
}


__global__ void calculate_NFFF_upper(const int n, const double dt, const double farfield_fre, double* Ex, double* Ey, double* Hx, double* Hy,
    cuDoubleComplex* cmx_upper, cuDoubleComplex* cmy_upper, cuDoubleComplex* cjx_upper, cuDoubleComplex* cjy_upper) {

    int time_steps = n + 1;




    int ix = threadIdx.y;//jout0+1:joutb,
    int iy = blockIdx.x;

    int fidex = (iout0_D + ix) * exNz * exNy + (jout0_D + iy) * exNz + koutc_D;
    int fidhy1 = (iout0_D + ix) * hyNz * hyNy + (jout0_D + iy) * hyNz + koutc_D;
    int fidhy2 = (iout0_D + ix) * hyNz * hyNy + (jout0_D + iy) * hyNz + (koutc_D - 1);

    int fidey = (iout0_D + iy) * eyNz * eyNy + (jout0_D + ix) * eyNz + koutc_D;
    int fidhx1 = (iout0_D + iy) * hxNz * hxNy + (jout0_D + ix) * hxNz + koutc_D;
    int fidhx2 = (iout0_D + iy) * hxNz * hxNy + (jout0_D + ix) * hxNz + (koutc_D - 1);


    int tid1 = blockIdx.x * (iouta_D - iout0_D) + threadIdx.y;
    int tid2 = threadIdx.y * (joutb_D - jout0_D + 1) + blockIdx.x;
    double real = cos(2 * pi * farfield_fre * time_steps * dt) * dt;
    double image = -sin(2 * pi * farfield_fre * time_steps * dt) * dt;
    cuDoubleComplex exp_e = make_cuDoubleComplex(real, image);

    real = cos(2 * pi * farfield_fre * (time_steps - 0.5) * dt) * dt;
    image = -sin(2 * pi * farfield_fre * (time_steps - 0.5) * dt) * dt;
    cuDoubleComplex exp_h = make_cuDoubleComplex(real, image);


    /*cuDoubleComplex cmx_InterVar = make_cuDoubleComplex((0.5 * (Ey[fid] + Ey[fidey])), 0);
    cuDoubleComplex cmy_InterVar = make_cuDoubleComplex((-0.5 * (Ex[fid] + Ex[fidex])), 0);
    cuDoubleComplex cjx_InterVar = make_cuDoubleComplex((-0.25 * (Hy[fid] + Hy[fid_hy1] + Hy[fid_hy2] + Hy[fid_hy3])), 0);
    cuDoubleComplex cjy_InterVar = make_cuDoubleComplex((0.25 * (Hx[fid] + Hx[fid_hx1] + Hx[fid_hx2] + Hx[fid_hx3])), 0);*/

    cuDoubleComplex cmx_InterVar = make_cuDoubleComplex(Ey[fidey], 0);
    cuDoubleComplex cmy_InterVar = make_cuDoubleComplex(Ex[fidex], 0);
    cuDoubleComplex cjx_InterVar = make_cuDoubleComplex((0.5 * (Hy[fidhy1] + Hy[fidhy2])), 0);
    cuDoubleComplex cjy_InterVar = make_cuDoubleComplex((0.5 * (Hx[fidhx1] + Hx[fidhx2])), 0);

    cuDoubleComplex Mulresult = cuCmul(cmx_InterVar, exp_e);
    cmx_upper[tid1] = cuCadd(cmx_upper[tid1], Mulresult);

    Mulresult = cuCmul(cmy_InterVar, exp_e);
    cmy_upper[tid2] = cuCadd(cmy_upper[tid2], Mulresult);

    Mulresult = cuCmul(cjx_InterVar, exp_h);
    cjx_upper[tid2] = cuCadd(cjx_upper[tid2], Mulresult);

    Mulresult = cuCmul(cjy_InterVar, exp_h);
    cjy_upper[tid1] = cuCadd(cjy_upper[tid1], Mulresult);
}

__global__ void calculate_JM_back(const double farfield_phi, const double farfield_theta, cuDoubleComplex* fmy_back, cuDoubleComplex* fmz_back,
    cuDoubleComplex* fjy_back, cuDoubleComplex* fjz_back, cuDoubleComplex* cmy_back, cuDoubleComplex* cmz_back, cuDoubleComplex* cjy_back, cuDoubleComplex* cjz_back) {
    int ix = iout0_D;
    int iy = threadIdx.y; //jout0+1:joutb,
    int iz = blockIdx.x;//kout0+1:koutc+1

    int fid1 = blockIdx.x + threadIdx.y * (joutb_D - jout0_D + 1);
    int fid2 = threadIdx.y + blockIdx.x * (joutb_D - jout0_D);

    double stcp = sin(farfield_theta) * cos(farfield_phi);
    double stsp = sin(farfield_phi) * sin(farfield_theta);
    double ct = cos(farfield_theta);

    double center_coordinate_x = 0;
    double center_coordinate_y = 0;
    double center_coordinate_z = 0;


    double rpr = (ix - center_coordinate_x) * dx_D * stcp + (iy - center_coordinate_y) * dx_D * stsp + (iz + 0.5 - center_coordinate_z) * dx_D * ct;
    double exp_jk_rpr_real = cos(rk_D * rpr) * dx_D * dx_D;
    double exp_jk_rpr_imag = sin(rk_D * rpr) * dx_D * dx_D;
    cuDoubleComplex exp_jk_rpr = make_cuDoubleComplex(exp_jk_rpr_real, exp_jk_rpr_imag);

    fmy_back[fid1] = cuCmul(cmy_back[fid1], exp_jk_rpr);
    fjy_back[fid2] = cuCmul(cjy_back[fid2], exp_jk_rpr);

    rpr = (ix - center_coordinate_x) * dx_D * stcp + (iy + 0.5 - center_coordinate_y) * dx_D * stsp + (iz - center_coordinate_z) * dx_D * ct;
    exp_jk_rpr_real = cos(rk_D * rpr) * dx_D * dx_D;
    exp_jk_rpr_imag = sin(rk_D * rpr) * dx_D * dx_D;
    exp_jk_rpr = make_cuDoubleComplex(exp_jk_rpr_real, exp_jk_rpr_imag);

    fjz_back[fid1] = cuCmul(cjz_back[fid1], exp_jk_rpr);
    fmz_back[fid2] = cuCmul(cmz_back[fid2], exp_jk_rpr);

}

__global__ void calculate_JM_front(const double farfield_phi, const double farfield_theta, cuDoubleComplex* fmy_front, cuDoubleComplex* fmz_front,
    cuDoubleComplex* fjy_front, cuDoubleComplex* fjz_front, cuDoubleComplex* cmy_front, cuDoubleComplex* cmz_front, cuDoubleComplex* cjy_front, cuDoubleComplex* cjz_front) {
    int ix = iout0_D;
    int iy = threadIdx.y; //jout0+1:joutb,
    int iz = blockIdx.x;//kout0+1:koutc+1

    int fid1 = blockIdx.x + threadIdx.y * (joutb_D - jout0_D + 1);
    int fid2 = threadIdx.y + blockIdx.x * (joutb_D - jout0_D);
    double stcp = sin(farfield_theta) * cos(farfield_phi);
    double stsp = sin(farfield_phi) * sin(farfield_theta);
    double ct = cos(farfield_theta);

    double center_coordinate_x = 0;
    double center_coordinate_y = 0;
    double center_coordinate_z = 0;

    /*double center_coordinate_x = 0;
    double center_coordinate_y = 0;
    double center_coordinate_z = 0;*/

    /*double rpr = (ix - center_coordinate_x) * dx_D * stcp + (iy + 0.5 - center_coordinate_y) * dx_D * stsp + (iz + 0.5 - center_coordinate_z) * dx_D * ct;
    double exp_jk_rpr_real = cos(rk_D * rpr) * dx_D * dx_D;
    double exp_jk_rpr_imag = sin(rk_D * rpr) * dx_D * dx_D;
    cuDoubleComplex exp_jk_rpr = make_cuDoubleComplex(exp_jk_rpr_real, exp_jk_rpr_imag);

    fmy_front[fid] = cuCmul(cmy_front[fid], exp_jk_rpr);
    fmz_front[fid] = cuCmul(cmz_front[fid], exp_jk_rpr);
    fjy_front[fid] = cuCmul(cjy_front[fid], exp_jk_rpr);
    fjz_front[fid] = cuCmul(cjz_front[fid], exp_jk_rpr);*/

    double rpr = (ix - center_coordinate_x) * dx_D * stcp + (iy - center_coordinate_y) * dx_D * stsp + (iz + 0.5 - center_coordinate_z) * dx_D * ct;
    double exp_jk_rpr_real = cos(rk_D * rpr) * dx_D * dx_D;
    double exp_jk_rpr_imag = sin(rk_D * rpr) * dx_D * dx_D;
    cuDoubleComplex exp_jk_rpr = make_cuDoubleComplex(exp_jk_rpr_real, exp_jk_rpr_imag);

    fmy_front[fid1] = cuCmul(cmy_front[fid1], exp_jk_rpr);
    fjy_front[fid2] = cuCmul(cjy_front[fid2], exp_jk_rpr);

    rpr = (ix - center_coordinate_x) * dx_D * stcp + (iy + 0.5 - center_coordinate_y) * dx_D * stsp + (iz - center_coordinate_z) * dx_D * ct;
    exp_jk_rpr_real = cos(rk_D * rpr) * dx_D * dx_D;
    exp_jk_rpr_imag = sin(rk_D * rpr) * dx_D * dx_D;
    exp_jk_rpr = make_cuDoubleComplex(exp_jk_rpr_real, exp_jk_rpr_imag);

    fjz_front[fid1] = cuCmul(cjz_front[fid1], exp_jk_rpr);
    fmz_front[fid2] = cuCmul(cmz_front[fid2], exp_jk_rpr);

}

__global__ void calculate_JM_left(const double farfield_phi, const double farfield_theta, cuDoubleComplex* fmx_left, cuDoubleComplex* fmz_left,
    cuDoubleComplex* fjx_left, cuDoubleComplex* fjz_left, cuDoubleComplex* cmx_left, cuDoubleComplex* cmz_left, cuDoubleComplex* cjx_left, cuDoubleComplex* cjz_left) {
    int ix = iout0_D;
    int iy = threadIdx.y; //jout0+1:joutb,
    int iz = blockIdx.x;//kout0+1:koutc+1

    int fid1 = blockIdx.x + threadIdx.y * (joutb_D - jout0_D + 1);
    int fid2 = threadIdx.y + blockIdx.x * (joutb_D - jout0_D);
    double stcp = sin(farfield_theta) * cos(farfield_phi);
    double stsp = sin(farfield_phi) * sin(farfield_theta);
    double ct = cos(farfield_theta);

    double center_coordinate_x = 0;
    double center_coordinate_y = 0;
    double center_coordinate_z = 0;

    /*double center_coordinate_x = 0;
    double center_coordinate_y = 0;
    double center_coordinate_z = 0;*/

    /* double rpr = (ix + 0.5 - center_coordinate_x) * dx_D * stcp + (iy - center_coordinate_y) * dx_D * stsp + (iz + 0.5 - center_coordinate_z) * dx_D * ct;
    double exp_jk_rpr_real = cos(rk_D * rpr) * dx_D * dx_D;
    double exp_jk_rpr_imag = sin(rk_D * rpr) * dx_D * dx_D;
    cuDoubleComplex exp_jk_rpr = make_cuDoubleComplex(exp_jk_rpr_real, exp_jk_rpr_imag);

    fmx_left[fid] = cuCmul(cmx_left[fid], exp_jk_rpr);
    fmz_left[fid] = cuCmul(cmz_left[fid], exp_jk_rpr);
    fjx_left[fid] = cuCmul(cjx_left[fid], exp_jk_rpr);
    fjz_left[fid] = cuCmul(cjz_left[fid], exp_jk_rpr);*/

    double rpr = (ix + 0.5 - center_coordinate_x) * dx_D * stcp + (iy - center_coordinate_y) * dx_D * stsp + (iz - center_coordinate_z) * dx_D * ct;
    double exp_jk_rpr_real = cos(rk_D * rpr) * dx_D * dx_D;
    double exp_jk_rpr_imag = sin(rk_D * rpr) * dx_D * dx_D;
    cuDoubleComplex exp_jk_rpr = make_cuDoubleComplex(exp_jk_rpr_real, exp_jk_rpr_imag);

    fmz_left[fid2] = cuCmul(cmz_left[fid2], exp_jk_rpr);
    fjz_left[fid1] = cuCmul(cjz_left[fid1], exp_jk_rpr);


    rpr = (ix - center_coordinate_x) * dx_D * stcp + (iy - center_coordinate_y) * dx_D * stsp + (iz + 0.5 - center_coordinate_z) * dx_D * ct;
    exp_jk_rpr_real = cos(rk_D * rpr) * dx_D * dx_D;
    exp_jk_rpr_imag = sin(rk_D * rpr) * dx_D * dx_D;
    exp_jk_rpr = make_cuDoubleComplex(exp_jk_rpr_real, exp_jk_rpr_imag);
    fmx_left[fid1] = cuCmul(cmx_left[fid1], exp_jk_rpr);
    fjx_left[fid2] = cuCmul(cjx_left[fid2], exp_jk_rpr);

}

__global__ void calculate_JM_right(const double farfield_phi, const double farfield_theta, cuDoubleComplex* fmx_right, cuDoubleComplex* fmz_right,
    cuDoubleComplex* fjx_right, cuDoubleComplex* fjz_right, cuDoubleComplex* cmx_right, cuDoubleComplex* cmz_right, cuDoubleComplex* cjx_right, cuDoubleComplex* cjz_right) {
    int ix = iout0_D;
    int iy = threadIdx.y; //jout0+1:joutb,
    int iz = blockIdx.x;//kout0+1:koutc+1

    int fid1 = blockIdx.x + threadIdx.y * (joutb_D - jout0_D + 1);
    int fid2 = threadIdx.y + blockIdx.x * (joutb_D - jout0_D);
    double stcp = sin(farfield_theta) * cos(farfield_phi);
    double stsp = sin(farfield_phi) * sin(farfield_theta);
    double ct = cos(farfield_theta);

    double center_coordinate_x = 0;
    double center_coordinate_y = 0;
    double center_coordinate_z = 0;

    /*double center_coordinate_x = 0;
    double center_coordinate_y = 0;
    double center_coordinate_z = 0;*/

    /*double rpr = (ix + 0.5 - center_coordinate_x) * dx_D * stcp + (iy - center_coordinate_y) * dx_D * stsp + (iz + 0.5 - center_coordinate_z) * dx_D * ct;
    double exp_jk_rpr_real = cos(rk_D * rpr) * dx_D * dx_D;
    double exp_jk_rpr_imag = sin(rk_D * rpr) * dx_D * dx_D;
    cuDoubleComplex exp_jk_rpr = make_cuDoubleComplex(exp_jk_rpr_real, exp_jk_rpr_imag);

    fmx_right[fid] = cuCmul(cmx_right[fid], exp_jk_rpr);
    fmz_right[fid] = cuCmul(cmz_right[fid], exp_jk_rpr);
    fjx_right[fid] = cuCmul(cjx_right[fid], exp_jk_rpr);
    fjz_right[fid] = cuCmul(cjz_right[fid], exp_jk_rpr);*/

    double rpr = (ix + 0.5 - center_coordinate_x) * dx_D * stcp + (iy - center_coordinate_y) * dx_D * stsp + (iz - center_coordinate_z) * dx_D * ct;
    double exp_jk_rpr_real = cos(rk_D * rpr) * dx_D * dx_D;
    double exp_jk_rpr_imag = sin(rk_D * rpr) * dx_D * dx_D;
    cuDoubleComplex exp_jk_rpr = make_cuDoubleComplex(exp_jk_rpr_real, exp_jk_rpr_imag);


    fmz_right[fid2] = cuCmul(cmz_right[fid2], exp_jk_rpr);
    fjz_right[fid1] = cuCmul(cjz_right[fid1], exp_jk_rpr);


    rpr = (ix - center_coordinate_x) * dx_D * stcp + (iy - center_coordinate_y) * dx_D * stsp + (iz + 0.5 - center_coordinate_z) * dx_D * ct;
    exp_jk_rpr_real = cos(rk_D * rpr) * dx_D * dx_D;
    exp_jk_rpr_imag = sin(rk_D * rpr) * dx_D * dx_D;
    exp_jk_rpr = make_cuDoubleComplex(exp_jk_rpr_real, exp_jk_rpr_imag);
    fmx_right[fid1] = cuCmul(cmx_right[fid1], exp_jk_rpr);
    fjx_right[fid2] = cuCmul(cjx_right[fid2], exp_jk_rpr);

}

__global__ void calculate_JM_lower(const double farfield_phi, const double farfield_theta, cuDoubleComplex* fmx_lower, cuDoubleComplex* fmy_lower,
    cuDoubleComplex* fjx_lower, cuDoubleComplex* fjy_lower, cuDoubleComplex* cmx_lower, cuDoubleComplex* cmy_lower, cuDoubleComplex* cjx_lower, cuDoubleComplex* cjy_lower) {
    int ix = iout0_D;
    int iy = threadIdx.y; //jout0+1:joutb,
    int iz = blockIdx.x;//kout0+1:koutc+1

    int fid1 = blockIdx.x + threadIdx.y * (joutb_D - jout0_D + 1);
    int fid2 = threadIdx.y + blockIdx.x * (joutb_D - jout0_D);

    double stcp = sin(farfield_theta) * cos(farfield_phi);
    double stsp = sin(farfield_phi) * sin(farfield_theta);
    double ct = cos(farfield_theta);

    double center_coordinate_x = 0;
    double center_coordinate_y = 0;
    double center_coordinate_z = 0;

    /*double rpr = (ix + 0.5 - center_coordinate_x) * dx_D * stcp + (iy + 0.5 - center_coordinate_y) * dx_D * stsp + (iz - center_coordinate_z) * dx_D * ct;
    double exp_jk_rpr_real = cos(rk_D * rpr) * dx_D * dx_D;
    double exp_jk_rpr_imag = sin(rk_D * rpr) * dx_D * dx_D;
    cuDoubleComplex exp_jk_rpr = make_cuDoubleComplex(exp_jk_rpr_real, exp_jk_rpr_imag);

    fmx_lower[fid] = cuCmul(cmx_lower[fid], exp_jk_rpr);
    fmy_lower[fid] = cuCmul(cmy_lower[fid], exp_jk_rpr);
    fjx_lower[fid] = cuCmul(cjx_lower[fid], exp_jk_rpr);
    fjy_lower[fid] = cuCmul(cjy_lower[fid], exp_jk_rpr);*/

    /*double center_coordinate_x = 0;
    double center_coordinate_y = 0;
    double center_coordinate_z = 0;*/

    double rpr = (ix + 0.5 - center_coordinate_x) * dx_D * stcp + (iy - center_coordinate_y) * dx_D * stsp + (iz - center_coordinate_z) * dx_D * ct;
    double exp_jk_rpr_real = cos(rk_D * rpr) * dx_D * dx_D;
    double exp_jk_rpr_imag = sin(rk_D * rpr) * dx_D * dx_D;
    cuDoubleComplex exp_jk_rpr = make_cuDoubleComplex(exp_jk_rpr_real, exp_jk_rpr_imag);

    fmy_lower[fid2] = cuCmul(cmy_lower[fid2], exp_jk_rpr);
    fjy_lower[fid1] = cuCmul(cjy_lower[fid1], exp_jk_rpr);

    rpr = (ix - center_coordinate_x) * dx_D * stcp + (iy + 0.5 - center_coordinate_y) * dx_D * stsp + (iz - center_coordinate_z) * dx_D * ct;
    exp_jk_rpr_real = cos(rk_D * rpr) * dx_D * dx_D;
    exp_jk_rpr_imag = sin(rk_D * rpr) * dx_D * dx_D;
    exp_jk_rpr = make_cuDoubleComplex(exp_jk_rpr_real, exp_jk_rpr_imag);

    fmx_lower[fid1] = cuCmul(cmx_lower[fid1], exp_jk_rpr);
    fjx_lower[fid2] = cuCmul(cjx_lower[fid2], exp_jk_rpr);

}

__global__ void calculate_JM_upper(const double farfield_phi, const double farfield_theta, cuDoubleComplex* fmx_upper, cuDoubleComplex* fmy_upper,
    cuDoubleComplex* fjx_upper, cuDoubleComplex* fjy_upper, cuDoubleComplex* cmx_upper, cuDoubleComplex* cmy_upper, cuDoubleComplex* cjx_upper, cuDoubleComplex* cjy_upper) {
    int ix = iout0_D;
    int iy = threadIdx.y; //jout0+1:joutb,
    int iz = blockIdx.x;//kout0+1:koutc+1

    int fid1 = blockIdx.x + threadIdx.y * (joutb_D - jout0_D + 1);
    int fid2 = threadIdx.y + blockIdx.x * (joutb_D - jout0_D);
    double stcp = sin(farfield_theta) * cos(farfield_phi);
    double stsp = sin(farfield_phi) * sin(farfield_theta);
    double ct = cos(farfield_theta);

    double center_coordinate_x = 0;
    double center_coordinate_y = 0;
    double center_coordinate_z = 0;

    /*double center_coordinate_x = 0;
    double center_coordinate_y = 0;
    double center_coordinate_z = 0;*/

    /*double rpr = (ix + 0.5 - center_coordinate_x) * dx_D * stcp + (iy + 0.5 - center_coordinate_y) * dx_D * stsp + (iz - center_coordinate_z) * dx_D * ct;
    double exp_jk_rpr_real = cos(rk_D * rpr) * dx_D * dx_D;
    double exp_jk_rpr_imag = sin(rk_D * rpr) * dx_D * dx_D;
    cuDoubleComplex exp_jk_rpr = make_cuDoubleComplex(exp_jk_rpr_real, exp_jk_rpr_imag);

    fmx_upper[fid] = cuCmul(cmx_upper[fid], exp_jk_rpr);
    fmy_upper[fid] = cuCmul(cmy_upper[fid], exp_jk_rpr);
    fjx_upper[fid] = cuCmul(cjx_upper[fid], exp_jk_rpr);
    fjy_upper[fid] = cuCmul(cjy_upper[fid], exp_jk_rpr);*/

    double rpr = (ix + 0.5 - center_coordinate_x) * dx_D * stcp + (iy - center_coordinate_y) * dx_D * stsp + (iz - center_coordinate_z) * dx_D * ct;
    double exp_jk_rpr_real = cos(rk_D * rpr) * dx_D * dx_D;
    double exp_jk_rpr_imag = sin(rk_D * rpr) * dx_D * dx_D;
    cuDoubleComplex exp_jk_rpr = make_cuDoubleComplex(exp_jk_rpr_real, exp_jk_rpr_imag);

    fmy_upper[fid2] = cuCmul(cmy_upper[fid2], exp_jk_rpr);
    fjy_upper[fid1] = cuCmul(cjy_upper[fid1], exp_jk_rpr);

    rpr = (ix - center_coordinate_x) * dx_D * stcp + (iy + 0.5 - center_coordinate_y) * dx_D * stsp + (iz - center_coordinate_z) * dx_D * ct;
    exp_jk_rpr_real = cos(rk_D * rpr) * dx_D * dx_D;
    exp_jk_rpr_imag = sin(rk_D * rpr) * dx_D * dx_D;
    exp_jk_rpr = make_cuDoubleComplex(exp_jk_rpr_real, exp_jk_rpr_imag);

    fmx_upper[fid1] = cuCmul(cmx_upper[fid1], exp_jk_rpr);
    fjx_upper[fid2] = cuCmul(cjx_upper[fid2], exp_jk_rpr);

}
__global__ void update_hx_plasma_kernel(
    double* __restrict__ hx,
    const double* __restrict__ ey,
    const double* __restrict__ ez,
    const double* __restrict__ muvm,
    const double* __restrict__ sigmvm,
    const int* __restrict__ obj_yb,
    const int* __restrict__ P_i,
    const int* __restrict__ P_j,
    const int* __restrict__ P_k,
    int P_count,
    int je_tot, int jh_tot, int ke_tot, int kh_tot,
    double dt, double mu0, double dl)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;

    if (n >= P_count) return;

    int i = P_i[n];
    int j = P_j[n];
    int k = P_k[n];

    // hx 索引 (通常定义在 Yee 网格边缘)：
    // 假设维度与 je_tot, ke_tot 相关
    int idx_hx = i * je_tot * ke_tot + j * ke_tot + k;

    // obj_yb 索引 (注意这里是 i 方向的平均)
    // MATLAB: obj_yb(Pi-1, ...) 和 obj_yb(Pi, ...)
    // 假设 obj_yb 维度是 je_tot * ke_tot 的步长 (与 reference 保持一致)
    int idx_obj_im1 = (i - 1) * je_tot * ke_tot + j * ke_tot + k;
    int idx_obj_i = i * je_tot * ke_tot + j * ke_tot + k;

    // 获取材质参数并计算平均值
    // 注意：obj_yb 值对应 MATLAB 的 1-based index，所以查表时 -1
    double muav = (muvm[obj_yb[idx_obj_im1] - 1] +
        muvm[obj_yb[idx_obj_i] - 1]) * 0.5;
    double sigmav = (sigmvm[obj_yb[idx_obj_im1] - 1] +
        sigmvm[obj_yb[idx_obj_i] - 1]) * 0.5;

    // 计算系数
    double haf = dt * sigmav / (2.0 * muav * mu0);
    double CP_P = (1.0 - haf) / (1.0 + haf);
    double CQ_P = dt / (muav * mu0) / (1.0 + haf) / dl;

    // ez 索引：ez(i, j+1, k) - ez(i, j, k)
    // Ez 通常位于 (i, j+0.5, k)，步长通常基于 jh_tot * ke_tot
    int idx_ez_jp1 = i * jh_tot * ke_tot + (j + 1) * ke_tot + k;
    int idx_ez_j = i * jh_tot * ke_tot + j * ke_tot + k;

    // ey 索引：ey(i, j, k+1) - ey(i, j, k)
    // Ey 通常位于 (i, j, k+0.5)，步长通常基于 je_tot * kh_tot
    int idx_ey_kp1 = i * je_tot * kh_tot + j * kh_tot + (k + 1);
    int idx_ey_k = i * je_tot * kh_tot + j * kh_tot + k;

    // 计算旋度 (Curl E)
    // MATLAB: (ez(j+1) - ez(j)) - (ey(k+1) - ey(k))
    double curl = (ez[idx_ez_jp1] - ez[idx_ez_j]) -
        (ey[idx_ey_kp1] - ey[idx_ey_k]);
    //  double curl = 1;
      // 更新 Hx
      // MATLAB: hx = CP_P * hx - CQ_P * curl
      //hx[idx_hx] = ey[idx_ey_kp1];
     // hx[idx_hx] = hx[idx_hx] - 0.0013 * curl;
    hx[idx_hx] = CP_P * hx[idx_hx] - CQ_P * curl;
}
