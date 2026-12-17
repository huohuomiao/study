#pragma once
// Z profile slab: 333 Yee cells, 5-cell UPML. Retains the reference
// staggered strides, PLJERC scalar formulas and update order H -> TF/SF -> E.
// The 6 PLJERC coefficients are shared between equal materials.
// 0 = vacuum, 1..150 = profile cells. Ez uses the second coefficient bank.
struct LayerCoefficients { double ca, cb, cc, a, b, c; };
__device__ LayerCoefficients layer_table[301];
inline LayerCoefficients make_layer(double wp, double v, double eps0, double dt, double dl, bool ez) {
    double sigma0 = (eps0 * (1.0 - exp(-v * dt))) / v;
    double sigma1 = sigma0 * exp(-v * dt);
    // Preserve the historical Ez expression (eps0 squared), even in the control.
    double dareta0 = ((ez ? eps0 * eps0 : eps0) * (1.0 - (1.0 + v * dt) * exp(-v * dt))) / (dt * v * v);
    double dareta1 = dareta0 * exp(-v * dt);
    double CA_P1 = 1.0 / (1.0 + dt * (sigma0 - dareta0) * (wp * wp) / 2.0 / eps0);
    double CA_P2 = dt / 2.0 / eps0;
    return {CA_P1 * (1.0 - CA_P2 * dareta0 * (wp * wp)), CA_P1 * CA_P2 * 2.0 / dl,
        CA_P1 * CA_P2, (sigma0 + sigma1 - dareta0 - dareta1) * (wp * wp),
        (dareta0 + dareta1) * (wp * wp), exp(-v*dt)};
}
constexpr int NC=333, NN=334, PAD=5, END_C=NC-PAD, END_N=NN-PAD;
__global__ void slab_h(double* __restrict__ hx, double* __restrict__ hy, double* __restrict__ hz,
        const double* __restrict__ ex,const double* __restrict__ ey,const double* __restrict__ ez,double ch) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x+PAD, j=blockIdx.y*blockDim.y+threadIdx.y+PAD,
        i=blockIdx.z*blockDim.z+threadIdx.z+PAD;
    if(k>=END_N||j>=END_N||i>=END_N) return;
    int x=(i*NN+j)*NN+k, y=(i*NC+j)*NN+k, z=(i*NN+j)*NC+k;
    if(j<END_C && k<END_C) hx[(i*NC+j)*NC+k] -= ch*((ez[z+NC]-ez[z])-(ey[y+1]-ey[y]));
    if(i<END_C && k<END_C) hy[(i*NN+j)*NC+k] -= ch*((ex[x+1]-ex[x])-(ez[z+NN*NC]-ez[z]));
    if(i<END_C && j<END_C) hz[(i*NC+j)*NN+k] -= ch*((ey[y+NC*NN]-ey[y])-(ex[x+NN]-ex[x]));
}
template<bool vacuum, int bank=0>
__device__ __forceinline__ void slab_e_cell(double *e, double *ph, const unsigned char *id, int q,
                                           double curl, double ce) {
    if (vacuum || id[q]==0) { e[q] = e[q]+ce*curl; return; }
    const LayerCoefficients L = layer_table[bank+id[q]];
    double e0=e[q], old=ph[q];
    double next = L.ca*e0+L.cb*curl-L.cc*old;
    e[q]=next;
    ph[q]=L.a*next+L.b*e0+L.c*old;
}
template<bool vacuum>
__global__ void slab_e(double* __restrict__ ex, double* __restrict__ ey, double* __restrict__ ez,
        const double* __restrict__ hx,const double* __restrict__ hy,const double* __restrict__ hz,
        double* px,double* py,double* pz,const unsigned char* tx,const unsigned char* ty,const unsigned char* tz,double ce) {
    const int k=blockIdx.x*blockDim.x+threadIdx.x+PAD, j=blockIdx.y*blockDim.y+threadIdx.y+PAD,
        i=blockIdx.z*blockDim.z+threadIdx.z+PAD;
    if(k>=END_N||j>=END_N||i>=END_N) return;
    int x=(i*NC+j)*NC+k, y=(i*NN+j)*NC+k, z=(i*NC+j)*NN+k;
    if(i<END_C) slab_e_cell<vacuum>(ex,px,tx,(i*NN+j)*NN+k,(hz[z]-hz[z-NN])-(hy[y]-hy[y-1]),ce);
    if(j<END_C) slab_e_cell<vacuum>(ey,py,ty,(i*NC+j)*NN+k,(hx[x]-hx[x-1])-(hz[z]-hz[z-NC*NN]),ce);
    if(k<END_C) slab_e_cell<vacuum,150>(ez,pz,tz,(i*NN+j)*NC+k,(hy[y]-hy[y-NN*NC])-(hx[x]-hx[x-NC]),ce);
}
