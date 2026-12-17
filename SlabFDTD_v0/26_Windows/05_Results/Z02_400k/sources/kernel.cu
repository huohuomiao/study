#ifndef CUDA_CALL
#define CUDA_CALL(x) CHECK_CUDA_ERROR(x)
#endif
#define CHECK_CUDA_ERROR(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                  << " at line " << __LINE__ << std::endl; \
        exit(EXIT_FAILURE); \
    } \
} while (0)
#include <iostream>
#include <cmath>
#include <vector>
#include <fstream>
#include <iomanip>
#include <string>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#endif
#include <assert.h>
#include "cublas_v2.h" 
#include <time.h>
#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <stdio.h>
#include <malloc.h>
#include "device_functions.h"
#include "cufft.h"
#include "cuComplex.h"
#include <complex>
#include <math.h>
#include "func_set.cuh"
using namespace std;
using cd = std::complex<double>;
using SteadyClock = std::chrono::steady_clock;

#ifdef _WIN32
static void configureUtf8Console() {
    DWORD consoleMode = 0;
    const HANDLE stdoutHandle = GetStdHandle(STD_OUTPUT_HANDLE);
    if (stdoutHandle != INVALID_HANDLE_VALUE && GetConsoleMode(stdoutHandle, &consoleMode)) {
        SetConsoleOutputCP(CP_UTF8);
    }

    const HANDLE stdinHandle = GetStdHandle(STD_INPUT_HANDLE);
    if (stdinHandle != INVALID_HANDLE_VALUE && GetConsoleMode(stdinHandle, &consoleMode)) {
        SetConsoleCP(CP_UTF8);
    }
}
#else
static void configureUtf8Console() {}
#endif

// 假设 Cexhy 是 double 类型的一维数组，大小为 exsize
static bool readEnvFlag(const char* name, bool defaultValue = false) {
    const char* raw = std::getenv(name);
    if (raw == nullptr) return defaultValue;
    std::string value(raw);
    for (char& ch : value) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (value.empty()) return defaultValue;
    return !(value == "0" || value == "false" || value == "no" || value == "off");
}

static int readEnvInt(const char* name, int defaultValue) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return defaultValue;
    char* end = nullptr;
    const long value = std::strtol(raw, &end, 10);
    if (end == raw || value <= 0 || value > INT_MAX) return defaultValue;
    return static_cast<int>(value);
}

inline cuDoubleComplex scale(cuDoubleComplex z, double a) {
    z.x *= a;
    z.y *= a;
    return z;
}
#ifndef CEIL_DIV
#define CEIL_DIV(a,b) (((a)+(b)-1)/(b))
#endif
#define IDX_IK_Ni0_Nkp1(i1,k)   ((i1) * Nkp1 + (k))

// 2) down/up: hy_down(i1,j1),hy_up(i1,j1)         i1=1..Ni0, j1=1..Njp1
#define IDX_IJ_Ni0_Njp1(i1,j1)  ((i1) * Njp1 + (j1))

// 3) down/up: hx_down(i1,j1),hx_up(i1,j1)         i1=1..Nip1, j1=1..Nj0
#define IDX_IJ_Nip1_Nj0(i1,j1)  ((i1) * Nj0  + (j1))

// 4) back/front: hz_back(1,j1,k),hz_front(1,j1,k) j1=1..Nj0, k=1..Nkp1
// 展开为 [j1][k]
#define IDX_JK_Nj0_Nkp1(j1,k)   ((j1) * Nkp1 + (k))

// 5) back/front: hy_back(1,j1,k),hy_front(1,j1,k) j1=1..Njp1, k=1..Nk0
#define IDX_JK_Njp1_Nk0(j1,k)   ((j1) * Nk0  + (k))

// 6) 左/右面:   hx_left(i1,1,k),hx_right(i1,1,k)  i1=1..Nip1, k=1..Nk0
#define IDX_IK_Nip1_Nk0(i1,k)   ((i1) * Nk0  + (k))
static double elapsedSeconds(const SteadyClock::time_point& start, const SteadyClock::time_point& end) {
    return std::chrono::duration<double>(end - start).count();
}

static void printDurationLine(const std::string& label, double seconds) {
    const std::ios::fmtflags oldFlags = std::cout.flags();
    const std::streamsize oldPrecision = std::cout.precision();
    std::cout << std::fixed << std::setprecision(6)
        << label << ": " << seconds << " s" << std::endl;
    std::cout.flags(oldFlags);
    std::cout.precision(oldPrecision);
}

static void printGpuMemoryUsage(const std::string& stage) {
    size_t freeBytes = 0;
    size_t totalBytes = 0;
    const cudaError_t err = cudaMemGetInfo(&freeBytes, &totalBytes);
    if (err != cudaSuccess) {
        std::cerr << stage << " GPU memory query failed: " << cudaGetErrorString(err) << std::endl;
        return;
    }

    const size_t usedBytes = totalBytes - freeBytes;
    const double bytesPerMiB = 1024.0 * 1024.0;
    const std::ios::fmtflags oldFlags = std::cout.flags();
    const std::streamsize oldPrecision = std::cout.precision();
    std::cout << std::fixed << std::setprecision(2)
        << stage << " GPU memory: used " << (usedBytes / bytesPerMiB) << " MiB"
        << ", free " << (freeBytes / bytesPerMiB) << " MiB"
        << ", total " << (totalBytes / bytesPerMiB) << " MiB" << std::endl;
    std::cout.flags(oldFlags);
    std::cout.precision(oldPrecision);
}

static bool getFileInfo(const std::string& path, std::int64_t& size, __time64_t& modifiedTime) {
    struct _stat64 info;
    if (_stat64(path.c_str(), &info) != 0) {
        return false;
    }

    size = static_cast<std::int64_t>(info.st_size);
    modifiedTime = info.st_mtime;
    return true;
}

static bool ensureDirectoryExists(const std::string& path) {
#ifdef _WIN32
    const DWORD attrs = GetFileAttributesA(path.c_str());
    if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        return true;
    }
    if (CreateDirectoryA(path.c_str(), nullptr) != 0 || GetLastError() == ERROR_ALREADY_EXISTS) {
        return true;
    }
    std::cerr << "Failed to create output directory: " << path << std::endl;
    return false;
#else
    return true;
#endif
}

static bool loadBinaryDoubleArray(const std::string& path, double* dst, int count) {
    FILE* file = nullptr;
    if (fopen_s(&file, path.c_str(), "rb") != 0 || file == nullptr) {
        std::cerr << "Failed to open binary cache: " << path << std::endl;
        return false;
    }

    std::uint64_t storedCount = 0;
    const size_t expectedCount = static_cast<size_t>(count);
    const bool ok =
        fread(&storedCount, sizeof(storedCount), 1, file) == 1 &&
        storedCount == static_cast<std::uint64_t>(count) &&
        fread(dst, sizeof(double), expectedCount, file) == expectedCount;

    fclose(file);

    if (!ok) {
        std::cerr << "Invalid binary cache contents: " << path << std::endl;
    }
    return ok;
}

static bool saveBinaryDoubleArray(const std::string& path, const double* src, int count) {
    FILE* file = nullptr;
    if (fopen_s(&file, path.c_str(), "wb") != 0 || file == nullptr) {
        return false;
    }

    const std::uint64_t storedCount = static_cast<std::uint64_t>(count);
    const size_t expectedCount = static_cast<size_t>(count);
    const bool ok =
        fwrite(&storedCount, sizeof(storedCount), 1, file) == 1 &&
        fwrite(src, sizeof(double), expectedCount, file) == expectedCount;

    fclose(file);
    return ok;
}

static bool loadTextDoubleArrayFast(const std::string& path, double* dst, int count) {
    std::int64_t fileSize = 0;
    __time64_t modifiedTime = 0;
    if (!getFileInfo(path, fileSize, modifiedTime) || fileSize < 0) {
        std::cerr << "Failed to read text file metadata: " << path << std::endl;
        return false;
    }

    FILE* file = nullptr;
    if (fopen_s(&file, path.c_str(), "rb") != 0 || file == nullptr) {
        std::cerr << "Failed to open text file: " << path << std::endl;
        return false;
    }

    std::vector<char> buffer(static_cast<size_t>(fileSize) + 1, '\0');
    const size_t bytesToRead = static_cast<size_t>(fileSize);
    const size_t bytesRead = bytesToRead > 0 ? fread(buffer.data(), 1, bytesToRead, file) : 0;
    fclose(file);

    if (bytesRead != bytesToRead) {
        std::cerr << "Incomplete text file read: " << path << std::endl;
        return false;
    }

    char* cursor = buffer.data();
    char* const end = buffer.data() + bytesRead;
    int parsedCount = 0;

    while (cursor < end) {
        while (cursor < end && std::isspace(static_cast<unsigned char>(*cursor))) {
            ++cursor;
        }
        if (cursor >= end) {
            break;
        }
        if (parsedCount >= count) {
            std::cerr << "Text file contains more data than expected: " << path << std::endl;
            return false;
        }

        char* next = nullptr;
        dst[parsedCount] = std::strtod(cursor, &next);
        if (next == cursor) {
            std::cerr << "Text file contains unparsable data: " << path << std::endl;
            return false;
        }

        ++parsedCount;
        cursor = next;
    }

    if (parsedCount != count) {
        std::cerr << "Text file data count mismatch: " << path << ", expected " << count
            << ", actual " << parsedCount << std::endl;
        return false;
    }

    return true;
}

static bool loadModelArrayWithCache(const std::string& txtPath, const std::string& binPath,
    double* dst, int count, const std::string& tag) {
    const auto loadStart = SteadyClock::now();
    std::int64_t txtSize = 0;
    __time64_t txtMTime = 0;
    if (!getFileInfo(txtPath, txtSize, txtMTime)) {
        std::cerr << tag << " text model does not exist: " << txtPath << std::endl;
        return false;
    }

    std::int64_t binSize = 0;
    __time64_t binMTime = 0;
    const std::int64_t expectedBinSize = static_cast<std::int64_t>(sizeof(std::uint64_t)) +
        static_cast<std::int64_t>(count) * static_cast<std::int64_t>(sizeof(double));
    const bool hasFreshCache = getFileInfo(binPath, binSize, binMTime) &&
        binSize == expectedBinSize &&
        binMTime >= txtMTime;

    if (hasFreshCache) {
        std::cout << tag << " using binary cache: " << binPath << std::endl;
        if (loadBinaryDoubleArray(binPath, dst, count)) {
            printDurationLine(tag + " load time", elapsedSeconds(loadStart, SteadyClock::now()));
            return true;
        }
        std::cout << tag << " binary cache invalid, rebuilding from text" << std::endl;
    }
    else {
        std::cout << tag << " loading text model: " << txtPath << std::endl;
    }

    if (!loadTextDoubleArrayFast(txtPath, dst, count)) {
        return false;
    }

    if (saveBinaryDoubleArray(binPath, dst, count)) {
        std::cout << tag << " binary cache refreshed: " << binPath << std::endl;
    }
    else {
        std::cerr << tag << " warning: failed to write binary cache: " << binPath << std::endl;
    }

    printDurationLine(tag + " load time", elapsedSeconds(loadStart, SteadyClock::now()));
    return true;
}

#include "slab_step.cuh"
#include "profile.hpp"
// Additional samples at the projected Ex location, alongside the 40 historical channels.
__global__ void aligned_ey(double* out,int t,const double* ey,int nz) {
    for(int side=0;side<2;++side) {
        int k=side==0?120:370;
        double a=ey[d2_idx(228,k,nz+1)], b=ey[d2_idx(229,k,nz+1)];
        out[2*t+side]=-0.5*(a+b);
    }
}
int main(int argc, char** argv) {
    if (argc!=3 || (std::string(argv[1])!="vacuum" && std::string(argv[1])!="plasma")) {
        std::cerr<<"Usage: SlabFDTD.exe vacuum|plasma <steps: 1..500000>\n";return 2;
    }
    const bool vacuum=std::string(argv[1])=="vacuum";
    char* stop=nullptr;
    const long steps=std::strtol(argv[2], &stop, 10);
    if(*stop || steps<1 || steps>500000) return 2;
    Profile profile;
    if(!profile.load("model.csv",vacuum)){
        std::cerr<<"Invalid model.csv. Require cells,Ne_low_m3,Ne_high_m3,power,nu_Hz and 150 total cells.\n";return 2;
    }
    std::cout<<"SLAB_V2 scene="<<argv[1]<<" steps="<<steps<<" segments="<<profile.segments
             <<" max_cell_Ne="<<profile.max_ne<<std::endl;
    CHECK_CUDA_ERROR(cudaSetDevice(0));
    configureUtf8Console();
    const auto totalStart = SteadyClock::now();
    if (!ensureDirectoryExists("Rcs")) {
        return EXIT_FAILURE;
    }
    // 第一部分：参数定义

    // Match tset02.m 2D public parameters. 3D derives shared values from these.
    const double d2_f0 = 1e9;
    const double d2_fmax = 110e9;
    const double d2_WL = 60.0;
    const double d2_Ne0=profile.max_ne;
    const int d2_plasma_k_start_in_tf=101, d2_plasma_k_end_in_tf=101+Profile::width;
    const double d2_theta = 45.0 * pi / 180.0;
    const int d2_PW_flag = 2;
    const double d2_source_amp = 1.0;
    const double d2_courant_factor = 0.3125;

    // model_plasma/8 stores the padded tset02 Model_*_Final arrays for the
    // imported 601^3 model, so the CUDA-side cube is 602^3.
    const int file_n_dx = 602;
    const int file_n_dy = 602;
    const int file_n_dz = 602;
    const int filenum = file_n_dx * file_n_dy * file_n_dz;

    // Compact representation of Model_obj.bin, checked against all 602^3 samples.
    // Zero-based: plasma for i,j in [0,600], k in [150,451]; all other cells vacuum.
    // The reference overwrites the plasma Ne and Ve in kernel.cu:437-456.
    const auto modelLoadStart=SteadyClock::now();
    const auto in_slab=[&](int i,int j,int k) {
        return !vacuum && i<601 && j<601 && k>=150 && k<=451;
    };

    CHECK_CUDA_ERROR(cudaFree(0));
    /*
    printGpuMemoryUsage("CUDA上下文初始化后");

    */
    printGpuMemoryUsage("CUDA context initialized");
    const auto computeStart = SteadyClock::now();




    double f0 = d2_f0;
    double epsr_m = 1;
    double sig_m = 9e30;
    double Trt = 1;
    double Z0 = 0.07;
    double d = 0;
    int PWflag = d2_PW_flag;
    double WL = 0.0;
    int FBflag = 1;
    double coe = 3;

    double c = 2.99792458e8;
    double mu0 = 4.0 * pi * 1.0e-7;
    double eps0 = 1.0 / (c * c * mu0);
    double eta0 = sqrt(mu0 / eps0);
    double mur = 1.0;
    double epsr = 1.0;
    double eta = eta0 * sqrt(mur / epsr);
    double e = -1.6e-19;
    double me = 9.11e-31;
    double coeff = sqrt(e * e / me / eps0);
    const double d2_dz = c / d2_fmax / d2_WL;
    const double d2_dy = d2_dz;
    const double d2_dt = d2_dz / c / 10.0 * d2_courant_factor;


    // 计算复数因子
    std::complex<double> CE, CH;
    // 介质编号
    int Vnum = 1;
    int Mnum = 2;
    int Unum = 3;
    int Pnum = 4;

    double mur_m = 1;
    double sigm_m = 0;
    double epsvm[2] = { 1, epsr_m };
    double sigvm[2] = { 0, sig_m };
    double muvm[2] = { 1, mur_m };
    double sigmvm[2] = { 0, sigm_m };



    double t0 = 2.25 * 1 / (f0);
    double tao = t0 / 0.8;
    double omega0 = 2 * pi * f0;
    double f = f0;
    double f1 = f0;
    double lambda = c / f;
    double dl = d2_dz;
    double dt = d2_dt;
    WL = lambda / dl;
    const double farfield_fre = f0;
    //cout << dl;
    double dsig = d / coe;

    // Keep the imported geometry/material mask, but assign the same three
    // equal-thickness z layers as tset02.m directly in code.
    // A single Z table supplies the whole 3-D material, including Ez.

    const int model_dim = file_n_dx;
    if (file_n_dx != file_n_dy || file_n_dx != file_n_dz || (model_dim % 2) != 0) {
        std::cerr << "Model dimensions must match tset02.m full Model_*_Final cube." << std::endl;
        return EXIT_FAILURE;
    }
    const int real_size = model_dim / 2;
    int u1x_neg = 11;
    int u1x_pos = 13;
    int u1y_neg = 11;
    int u1y_pos = 13;
    int u1z_neg = 11;
    int u1z_pos = 11;
    int u2 = 22;
    int ie = real_size + u2;
    int je = real_size + u2;
    int ke = real_size + u2;

    int upml = 5;
    int i0 = upml + u1x_neg;
    int ia = upml + ie - u1x_pos;
    int j0 = upml + u1y_neg;
    int jb = upml + je - u1y_pos;
    int k0 = upml + u1z_neg;
    int kc = upml + ke - u1z_pos;
    int iout0 = upml + 5;
    int iouta = upml + ie - 5;
    int jout0 = upml + 5;
    int joutb = upml + je - 5;
    int kout0 = upml + 5;
    int koutc = upml + ke - 5;

    const int sftf_x1_count = (jb - j0) * (kc - k0 + 1);
    const int sftf_x2_count = (jb - j0 + 1) * (kc - k0);
    const int sftf_y1_count = (ia - i0) * (kc - k0 + 1);
    const int sftf_y2_count = (ia - i0 + 1) * (kc - k0);
    const int sftf_z1_count = (ia - i0) * (jb - j0 + 1);
    const int sftf_z2_count = (ia - i0 + 1) * (jb - j0);

    const int tmax = static_cast<int>(steps);
    const bool d2_only_enabled = false, d2_trace_enabled = false;
    const int d2_trace_max_steps = readEnvInt("ZHENGFANGXIN_D2_TRACE_MAX", 30000);
    const int d2_trace_steps = d2_trace_enabled
        ? (d2_trace_max_steps < tmax ? d2_trace_max_steps : tmax)
        : 0;
    //cout << "tmax  =  " << tmax;
    const int host_n = 1600;



    double theta = 90;
    double phi = 90;
    double alpha = 0;
    double theta_far = 90;

    theta_far = theta_far * 2 * pi / 360;
    theta = theta * 2 * pi / 360;
    phi = phi * 2 * pi / 360;
    alpha = alpha * 2 * pi / 360;

    int ih = ie + 1;
    int jh = je + 1;
    int kh = ke + 1;
    int ih_bc = upml + 1;
    int jh_bc = upml + 1;
    int kh_bc = upml + 1;
    int ie_tot = ie + 2 * upml;
    int je_tot = je + 2 * upml;
    int ke_tot = ke + 2 * upml;
    int ih_tot = ie_tot + 1;
    int jh_tot = je_tot + 1;
    int kh_tot = ke_tot + 1;


    const int exNx_h = ie_tot, exNy_h = jh_tot, exNz_h = kh_tot;   // Ex  : [NX,   NY+1, NZ+1]
    const int eyNx_h = ih_tot, eyNy_h = je_tot, eyNz_h = kh_tot;   // Ey  : [NX+1, NY,   NZ+1]
    const int ezNx_h = ih_tot, ezNy_h = jh_tot, ezNz_h = ke_tot;     // Ez  : [NX+1, NY+1, NZ  ]

    const int hxNx_h = ih_tot, hxNy_h = je_tot, hxNz_h = ke_tot;     // Hx  : [NX+1, NY,   NZ  ]
    const int hyNx_h = ie_tot, hyNy_h = jh_tot, hyNz_h = ke_tot;     // Hy  : [NX,   NY+1, NZ  ]
    const int hzNx_h = ie_tot, hzNy_h = je_tot, hzNz_h = kh_tot;   // Hz  : [NX,   NY,   NZ+1]


    // 第二部分：分配场量存储数组（使用一维数组）
    // 计算每个场量的总大小
    size_t ex_size = static_cast<size_t>(ie_tot) * jh_tot * kh_tot;
    size_t ey_size = static_cast<size_t>(ih_tot) * je_tot * kh_tot;
    size_t ez_size = static_cast<size_t>(ih_tot) * jh_tot * ke_tot;
    size_t hx_size = static_cast<size_t>(ih_tot) * je_tot * ke_tot;
    size_t hy_size = static_cast<size_t>(ie_tot) * jh_tot * ke_tot;
    size_t hz_size = static_cast<size_t>(ie_tot) * je_tot * kh_tot;

    // 分配内存并初始化为0

    double* bx = NULL;
    double* by = NULL;
    double* bz = NULL;
    CHECK_CUDA_ERROR(cudaMalloc((void**)&bx, (hx_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&by, (hy_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&bz, (hz_size) * sizeof(double)));

    double* dx = NULL;
    double* dy = NULL;
    double* dz = NULL;
    CHECK_CUDA_ERROR(cudaMalloc((void**)&dx, (ex_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&dy, (ey_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&dz, (ez_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(bx, 0, (hx_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(by, 0, (hy_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(bz, 0, (hz_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(dx, 0, (ex_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(dy, 0, (ey_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(dz, 0, (ez_size) * sizeof(double)));

    double* Hx = NULL;
    double* Hy = NULL;
    double* Hz = NULL;
    CHECK_CUDA_ERROR(cudaMalloc((void**)&Hx, (hx_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&Hy, (hy_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&Hz, (hz_size) * sizeof(double)));

    double* Ex = NULL;
    double* Ey = NULL;
    double* Ez = NULL;
    CHECK_CUDA_ERROR(cudaMalloc((void**)&Ex, (ex_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&Ey, (ey_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&Ez, (ez_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(Hx, 0, (hx_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(Hy, 0, (hy_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(Hz, 0, (hz_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(Ex, 0, (ex_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(Ey, 0, (ey_size) * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(Ez, 0, (ez_size) * sizeof(double)));
    /*

    // 第三部分：设置等离子体位置
    int obj_dim1 = 2 * ie_tot + 1;
    */
    const int obj_model_start = ie_tot - real_size;
    auto flat_index = [](int i, int j, int k, int ny, int nz) -> size_t {
        return (static_cast<size_t>(i) * ny + j) * nz + k;
    };
    auto fill_interior = [&flat_index](int* arr, int ny, int nz,
        int i_begin, int i_end, int j_begin, int j_end, int k_begin, int k_end, int value) {
            for (int i = i_begin; i < i_end; ++i) {
                for (int j = j_begin; j < j_end; ++j) {
                    for (int k = k_begin; k < k_end; ++k) {
                        arr[flat_index(i, j, k, ny, nz)] = value;
                    }
                }
            }
    };
    auto fill_cube = [&flat_index](std::vector<double>& arr, int nx, int ny, int nz,
        int start, int end_inclusive, double value) {
            const int i_begin = start > 0 ? start : 0;
            const int j_begin = start > 0 ? start : 0;
            const int k_begin = start > 0 ? start : 0;
            const int i_end = end_inclusive < (nx - 1) ? end_inclusive : (nx - 1);
            const int j_end = end_inclusive < (ny - 1) ? end_inclusive : (ny - 1);
            const int k_end = end_inclusive < (nz - 1) ? end_inclusive : (nz - 1);
            if (i_begin > i_end || j_begin > j_end || k_begin > k_end) {
                return;
            }
            for (int i = i_begin; i <= i_end; ++i) {
                for (int j = j_begin; j <= j_end; ++j) {
                    for (int k = k_begin; k <= k_end; ++k) {
                        arr[flat_index(i, j, k, ny, nz)] = value;
                    }
                }
            }
    };
    auto model_material = [&](int i,int j,int k){return in_slab(i,j,k)?Pnum:Vnum;};
    auto model_wp = [&](int i,int j,int k){return in_slab(i,j,k)?coeff*std::sqrt(profile.ne[Profile::at_material_z(k)]):0.0;};
    auto model_v = [&](int i,int j,int k){return in_slab(i,j,k)?profile.hz[Profile::at_material_z(k)]*2.0*pi:0.0;};
    auto model_coords = [obj_model_start, model_dim](int obj_i_1based, int obj_j_1based, int obj_k_1based,
        int& mi, int& mj, int& mk) {
            mi = obj_i_1based - obj_model_start;
            mj = obj_j_1based - obj_model_start;
            mk = obj_k_1based - obj_model_start;
            return mi >= 0 && mi < model_dim && mj >= 0 && mj < model_dim && mk >= 0 && mk < model_dim;
    };

    std::vector<double> wp_ex1(static_cast<size_t>(ex_size), 1.0);
    std::vector<double> v_ex(static_cast<size_t>(ex_size), 1.0);
    std::vector<double> wp_ey1(static_cast<size_t>(ey_size), 1.0);
    std::vector<double> v_ey(static_cast<size_t>(ey_size), 1.0);
    std::vector<double> wp_ez1(static_cast<size_t>(ez_size), 1.0);
    std::vector<double> v_ez(static_cast<size_t>(ez_size), 1.0);

    const size_t obj_ex_size = static_cast<size_t>(ie_tot) * jh_tot * kh_tot;
    const size_t obj_ey_size = static_cast<size_t>(ih_tot) * je_tot * kh_tot;
    const size_t obj_ez_size = static_cast<size_t>(ih_tot) * jh_tot * ke_tot;
    const size_t obj_hx_size = static_cast<size_t>(ih_tot) * je_tot * ke_tot;
    const size_t obj_hy_size = static_cast<size_t>(ie_tot) * jh_tot * ke_tot;
    const size_t obj_hz_size = static_cast<size_t>(ie_tot) * je_tot * kh_tot;


    int* obj_ex = new int[obj_ex_size];
    int* obj_ey = new int[obj_ey_size];
    int* obj_ez = new int[obj_ez_size];
    int* obj_hx = new int[obj_hx_size];
    int* obj_hy = new int[obj_hy_size];
    int* obj_hz = new int[obj_hz_size];


    std::fill(obj_ex, obj_ex + obj_ex_size, Unum);
    std::fill(obj_ey, obj_ey + obj_ey_size, Unum);
    std::fill(obj_ez, obj_ez + obj_ez_size, Unum);
    std::fill(obj_hx, obj_hx + obj_hx_size, Unum);
    std::fill(obj_hy, obj_hy + obj_hy_size, Unum);
    std::fill(obj_hz, obj_hz + obj_hz_size, Unum);


    fill_interior(obj_ex, jh_tot, kh_tot, upml, ie_tot - upml, upml, jh_tot - upml, upml, kh_tot - upml, Vnum);
    fill_interior(obj_ey, je_tot, kh_tot, upml, ih_tot - upml, upml, je_tot - upml, upml, kh_tot - upml, Vnum);
    fill_interior(obj_ez, jh_tot, ke_tot, upml, ih_tot - upml, upml, jh_tot - upml, upml, ke_tot - upml, Vnum);
    fill_interior(obj_hx, je_tot, ke_tot, upml, ih_tot - upml, upml, je_tot - upml, upml, ke_tot - upml, Vnum);
    fill_interior(obj_hy, jh_tot, ke_tot, upml, ie_tot - upml, upml, jh_tot - upml, upml, ke_tot - upml, Vnum);
    fill_interior(obj_hz, je_tot, kh_tot, upml, ie_tot - upml, upml, je_tot - upml, upml, kh_tot - upml, Vnum);

    const int ic1_val = (ie_tot + 1) - (real_size + 2);
    const int ic2_val = (ie_tot + 1) + (real_size + 2);
    const int sub_start = static_cast<int>(std::llround(ic1_val / 2.0)) - 2;
    const int sub_end = static_cast<int>(std::llround(ic2_val / 2.0));

    fill_cube(wp_ex1, ie_tot, jh_tot, kh_tot, sub_start, sub_end, coeff);
    fill_cube(wp_ey1, ih_tot, je_tot, kh_tot, sub_start, sub_end, coeff);
    fill_cube(wp_ez1, ih_tot, jh_tot, ke_tot, sub_start, sub_end, coeff);

    auto overlay_electric_grid = [&](int* obj_arr, int nx, int ny, int nz,
        std::vector<double>& wp_arr, std::vector<double>& v_arr,
        int obj_i_offset, int obj_j_offset, int obj_k_offset) {
            if (FBflag != 1) {
                return;
            }
            for (int i = 0; i < nx; ++i) {
                const int obj_i = 2 * (i + 1) + obj_i_offset;
                for (int j = 0; j < ny; ++j) {
                    const int obj_j = 2 * (j + 1) + obj_j_offset;
                    for (int k = 0; k < nz; ++k) {
                        const int obj_k = 2 * (k + 1) + obj_k_offset;
                        int mi = 0, mj = 0, mk = 0;
                        if (!model_coords(obj_i, obj_j, obj_k, mi, mj, mk)) {
                            continue;
                        }
                        const size_t dst = flat_index(i, j, k, ny, nz);
                        obj_arr[dst] = model_material(mi, mj, mk);
                        if (i >= sub_start && i <= sub_end &&
                            j >= sub_start && j <= sub_end && k >= sub_start && k <= sub_end) {
                            wp_arr[dst] = model_wp(mi, mj, mk);
                            v_arr[dst] = model_v(mi, mj, mk);
                        }
                    }
                }
            }
    };
    auto overlay_material_grid = [&](int* obj_arr, int nx, int ny, int nz,
        int obj_i_offset, int obj_j_offset, int obj_k_offset) {
            if (FBflag != 1) {
                return;
            }
            for (int i = 0; i < nx; ++i) {
                const int obj_i = 2 * (i + 1) + obj_i_offset;
                for (int j = 0; j < ny; ++j) {
                    const int obj_j = 2 * (j + 1) + obj_j_offset;
                    for (int k = 0; k < nz; ++k) {
                        const int obj_k = 2 * (k + 1) + obj_k_offset;
                        int mi = 0, mj = 0, mk = 0;
                        if (model_coords(obj_i, obj_j, obj_k, mi, mj, mk)) {
                            obj_arr[flat_index(i, j, k, ny, nz)] = model_material(mi, mj, mk);
                        }
                    }
                }
            }
    };

    overlay_electric_grid(obj_ex, ie_tot, jh_tot, kh_tot, wp_ex1, v_ex, 0, -1, -1);
    overlay_electric_grid(obj_ey, ih_tot, je_tot, kh_tot, wp_ey1, v_ey, -1, 0, -1);
    overlay_electric_grid(obj_ez, ih_tot, jh_tot, ke_tot, wp_ez1, v_ez, -1, -1, 0);
    overlay_material_grid(obj_hx, ih_tot, je_tot, ke_tot, -1, 0, 0);
    overlay_material_grid(obj_hy, ie_tot, jh_tot, ke_tot, 0, -1, 0);
    overlay_material_grid(obj_hz, ie_tot, je_tot, kh_tot, 0, 0, -1);


    const int is = static_cast<int>(std::round(ih_tot / 2.0));
    const int js = static_cast<int>(std::round(jh_tot / 2.0));
    const int ks = static_cast<int>(std::round(ke_tot / 2.0));



    // 第五部分：边界置零
    // obj_ex边界置零
    for (int i = 0; i < ie_tot; i++) {
        for (int k = 0; k < kh_tot; k++) {
            // j=0边界
            int idx1 = i * jh_tot * kh_tot + 0 * kh_tot + k;
            obj_ex[idx1] = 0;
            // j=jh_tot-1边界
            int idx2 = i * jh_tot * kh_tot + (jh_tot - 1) * kh_tot + k;
            obj_ex[idx2] = 0;
        }
    }

    for (int i = 0; i < ie_tot; i++) {
        for (int j = 0; j < jh_tot; j++) {
            // k=0边界
            int idx1 = i * jh_tot * kh_tot + j * kh_tot + 0;
            obj_ex[idx1] = 0;
            // k=kh_tot-1边界
            int idx2 = i * jh_tot * kh_tot + j * kh_tot + (kh_tot - 1);
            obj_ex[idx2] = 0;
        }
    }

    for (int j = 0; j < je_tot; j++) {
        for (int k = 0; k < kh_tot; k++) {
            // i=0边界
            int idx1 = 0 * je_tot * kh_tot + j * kh_tot + k;
            obj_ey[idx1] = 0;
            // i=ih_tot-1边界
            int idx2 = (ih_tot - 1) * je_tot * kh_tot + j * kh_tot + k;
            obj_ey[idx2] = 0;
        }
    }

    for (int i = 0; i < ih_tot; i++) {
        for (int j = 0; j < je_tot; j++) {
            // k=0边界
            int idx1 = i * je_tot * kh_tot + j * kh_tot + 0;
            obj_ey[idx1] = 0;
            // k=kh_tot-1边界
            int idx2 = i * je_tot * kh_tot + j * kh_tot + (kh_tot - 1);
            obj_ey[idx2] = 0;
        }
    }

    // obj_ez边界置零
    for (int j = 0; j < jh_tot; j++) {
        for (int k = 0; k < ke_tot; k++) {
            // i=0边界
            int idx1 = 0 * jh_tot * ke_tot + j * ke_tot + k;
            obj_ez[idx1] = 0;
            // i=ih_tot-1边界
            int idx2 = (ih_tot - 1) * jh_tot * ke_tot + j * ke_tot + k;
            obj_ez[idx2] = 0;
        }
    }

    for (int i = 0; i < ih_tot; i++) {
        for (int k = 0; k < ke_tot; k++) {
            // j=0边界
            int idx1 = i * jh_tot * ke_tot + 0 * ke_tot + k;
            obj_ez[idx1] = 0;
            // j=jh_tot-1边界
            int idx2 = i * jh_tot * ke_tot + (jh_tot - 1) * ke_tot + k;
            obj_ez[idx2] = 0;
        }
    }

    // obj_hx边界置零
    for (int j = 0; j < je_tot; j++) {
        for (int k = 0; k < ke_tot; k++) {
            // i=0边界
            int idx1 = 0 * je_tot * ke_tot + j * ke_tot + k;
            obj_hx[idx1] = 0;
            // i=ih_tot-1边界
            int idx2 = (ih_tot - 1) * je_tot * ke_tot + j * ke_tot + k;
            obj_hx[idx2] = 0;
        }
    }

    // obj_hy边界置零
    for (int i = 0; i < ie_tot; i++) {
        for (int k = 0; k < ke_tot; k++) {
            // j=0边界
            int idx1 = i * jh_tot * ke_tot + 0 * ke_tot + k;
            obj_hy[idx1] = 0;
            // j=jh_tot-1边界
            int idx2 = i * jh_tot * ke_tot + (jh_tot - 1) * ke_tot + k;
            obj_hy[idx2] = 0;
        }
    }

    // obj_hz边界置零
    for (int i = 0; i < ie_tot; i++) {
        for (int j = 0; j < je_tot; j++) {
            // k=0边界
            int idx1 = i * je_tot * kh_tot + j * kh_tot + 0;
            obj_hz[idx1] = 0;
            // k=kh_tot-1边界
            int idx2 = i * je_tot * kh_tot + j * kh_tot + (kh_tot - 1);
            obj_hz[idx2] = 0;
        }
    }

    // 第十部分：初始化系数矩阵
// 计算各个系数数组的大小
    size_t C1ex_size = jh_tot;
    size_t C2ex_size = jh_tot;
    size_t C3ex_size = kh_tot;
    size_t C4ex_size = kh_tot;
    size_t C5ex_size = ie_tot;
    size_t C6ex_size = ie_tot;

    size_t C1ey_size = kh_tot;
    size_t C2ey_size = kh_tot;
    size_t C3ey_size = ih_tot;
    size_t C4ey_size = ih_tot;
    size_t C5ey_size = je_tot;
    size_t C6ey_size = je_tot;

    size_t C1ez_size = ih_tot;
    size_t C2ez_size = ih_tot;
    size_t C3ez_size = jh_tot;
    size_t C4ez_size = jh_tot;
    size_t C5ez_size = ke_tot;
    size_t C6ez_size = ke_tot;

    size_t D1hx_size = je_tot;
    size_t D2hx_size = je_tot;
    size_t D3hx_size = ke_tot;
    size_t D4hx_size = ke_tot;
    size_t D5hx_size = ih_tot;
    size_t D6hx_size = ih_tot;

    size_t D1hy_size = ke_tot;
    size_t D2hy_size = ke_tot;
    size_t D3hy_size = ie_tot;
    size_t D4hy_size = ie_tot;
    size_t D5hy_size = jh_tot;
    size_t D6hy_size = jh_tot;

    size_t D1hz_size = ie_tot;
    size_t D2hz_size = ie_tot;
    size_t D3hz_size = je_tot;
    size_t D4hz_size = je_tot;
    size_t D5hz_size = kh_tot;
    size_t D6hz_size = kh_tot;

    // 分配内存并初始化为0
    double* C1ex = new double[C1ex_size]();
    double* C2ex = new double[C2ex_size]();
    double* C3ex = new double[C3ex_size]();
    double* C4ex = new double[C4ex_size]();
    double* C5ex = new double[C5ex_size]();
    double* C6ex = new double[C6ex_size]();

    double* C1ey = new double[C1ey_size]();
    double* C2ey = new double[C2ey_size]();
    double* C3ey = new double[C3ey_size]();
    double* C4ey = new double[C4ey_size]();
    double* C5ey = new double[C5ey_size]();
    double* C6ey = new double[C6ey_size]();

    double* C1ez = new double[C1ez_size]();
    double* C2ez = new double[C2ez_size]();
    double* C3ez = new double[C3ez_size]();
    double* C4ez = new double[C4ez_size]();
    double* C5ez = new double[C5ez_size]();
    double* C6ez = new double[C6ez_size]();

    double* D1hx = new double[D1hx_size]();
    double* D2hx = new double[D2hx_size]();
    double* D3hx = new double[D3hx_size]();
    double* D4hx = new double[D4hx_size]();
    double* D5hx = new double[D5hx_size]();
    double* D6hx = new double[D6hx_size]();

    double* D1hy = new double[D1hy_size]();
    double* D2hy = new double[D2hy_size]();
    double* D3hy = new double[D3hy_size]();
    double* D4hy = new double[D4hy_size]();
    double* D5hy = new double[D5hy_size]();
    double* D6hy = new double[D6hy_size]();

    double* D1hz = new double[D1hz_size]();
    double* D2hz = new double[D2hz_size]();
    double* D3hz = new double[D3hz_size]();
    double* D4hz = new double[D4hz_size]();
    double* D5hz = new double[D5hz_size]();
    double* D6hz = new double[D6hz_size]();

    // 用于upml边界的平面部分(去棱)系数，绝缘介质为真空时 
    double C1 = 1.0;
    double C2 = dt;
    double C3 = 1.0;
    double C4 = 1.0 / 2.0 / epsr / epsr / eps0 / eps0;
    double C5 = 2.0 * epsr * eps0;
    double C6 = 2.0 * epsr * eps0;

    double D1 = 1.0;
    double D2 = dt;
    double D3 = 1.0;
    double D4 = 1.0 / 2.0 / epsr / eps0 / mur / mu0;
    double D5 = 2.0 * epsr * eps0;
    double D6 = 2.0 * epsr * eps0;

    auto fill_range = [](double* arr, int start, int end_exclusive, double value) {
        for (int idx = start; idx < end_exclusive; ++idx) {
            arr[idx] = value;
        }
    };

    fill_range(C1ex, jh_bc - 1, jh_tot - upml, C1);
    fill_range(C2ex, jh_bc - 1, jh_tot - upml, C2 / dl);
    fill_range(C3ex, kh_bc - 1, kh_tot - upml, C3);
    fill_range(C4ex, kh_bc - 1, kh_tot - upml, C4);
    fill_range(C5ex, ih_bc - 1, ie_tot - upml, C5);
    fill_range(C6ex, ih_bc - 1, ie_tot - upml, C6);

    fill_range(C1ey, kh_bc - 1, kh_tot - upml, C1);
    fill_range(C2ey, kh_bc - 1, kh_tot - upml, C2 / dl);
    fill_range(C3ey, ih_bc - 1, ih_tot - upml, C3);
    fill_range(C4ey, ih_bc - 1, ih_tot - upml, C4);
    fill_range(C5ey, jh_bc - 1, je_tot - upml, C5);
    fill_range(C6ey, jh_bc - 1, je_tot - upml, C6);

    fill_range(C1ez, ih_bc - 1, ih_tot - upml, C1);
    fill_range(C2ez, ih_bc - 1, ih_tot - upml, C2 / dl);
    fill_range(C3ez, jh_bc - 1, jh_tot - upml, C3);
    fill_range(C4ez, jh_bc - 1, jh_tot - upml, C4);
    fill_range(C5ez, kh_bc - 1, ke_tot - upml, C5);
    fill_range(C6ez, kh_bc - 1, ke_tot - upml, C6);

    fill_range(D1hx, jh_bc - 1, je_tot - upml, D1);
    fill_range(D2hx, jh_bc - 1, je_tot - upml, D2 / dl);
    fill_range(D3hx, kh_bc - 1, ke_tot - upml, D3);
    fill_range(D4hx, kh_bc - 1, ke_tot - upml, D4);
    fill_range(D5hx, ih_bc - 1, ih_tot - upml, D5);
    fill_range(D6hx, ih_bc - 1, ih_tot - upml, D6);

    fill_range(D1hy, kh_bc - 1, ke_tot - upml, D1);
    fill_range(D2hy, kh_bc - 1, ke_tot - upml, D2 / dl);
    fill_range(D3hy, ih_bc - 1, ie_tot - upml, D3);
    fill_range(D4hy, ih_bc - 1, ie_tot - upml, D4);
    fill_range(D5hy, jh_bc - 1, jh_tot - upml, D5);
    fill_range(D6hy, jh_bc - 1, jh_tot - upml, D6);

    fill_range(D1hz, ih_bc - 1, ie_tot - upml, D1);
    fill_range(D2hz, ih_bc - 1, ie_tot - upml, D2 / dl);
    fill_range(D3hz, jh_bc - 1, je_tot - upml, D3);
    fill_range(D4hz, jh_bc - 1, je_tot - upml, D4);
    fill_range(D5hz, kh_bc - 1, kh_tot - upml, D5);
    fill_range(D6hz, kh_bc - 1, kh_tot - upml, D6);


    // 第十一部分：吸收边界系数计算
    double R0 = exp(-16.0);   // desired reflection error
    int orderm = 4;           // order of the polynomial grading
    double d_bc = upml * dl;
    double sigmax = -log(R0) * (orderm + 1.0) / (2.0 * eta * d_bc);
    double sigfactor = sigmax / (dl * pow(d_bc, orderm) * (orderm + 1.0));
    double kmax = 1.0;
    double kfactor = (kmax - 1.0) / dl / (orderm + 1.0) / pow(d_bc, orderm);

    // 1D-by-axis UPML coefficients, aligned with xiugai2.m
    for (int im = 1; im <= upml; im++) {
        double x1 = (upml - im + 1) * dl;
        double x2 = (upml - im) * dl;
        double sigma = sigfactor * (pow(x1, orderm + 1) - pow(x2, orderm + 1));
        double ki = 1.0 + kfactor * (pow(x1, orderm + 1) - pow(x2, orderm + 1));
        double facm = (2.0 * epsr * eps0 * ki - sigma * dt);
        double facp = (2.0 * epsr * eps0 * ki + sigma * dt);

        C5ex[im - 1] = facp;
        C5ex[ie_tot - im] = facp;
        C6ex[im - 1] = facm;
        C6ex[ie_tot - im] = facm;
        D1hz[im - 1] = facm / facp;
        D1hz[ie_tot - im] = facm / facp;
        D2hz[im - 1] = 2.0 * epsr * eps0 * dt / facp / dl;
        D2hz[ie_tot - im] = 2.0 * epsr * eps0 * dt / facp / dl;
        D3hy[im - 1] = facm / facp;
        D3hy[ie_tot - im] = facm / facp;
        D4hy[im - 1] = 1.0 / facp / mur / mu0;
        D4hy[ie_tot - im] = 1.0 / facp / mur / mu0;

        x1 = (upml - im + 1.5) * dl;
        x2 = (upml - im + 0.5) * dl;
        sigma = sigfactor * (pow(x1, orderm + 1) - pow(x2, orderm + 1));
        ki = 1.0 + kfactor * (pow(x1, orderm + 1) - pow(x2, orderm + 1));
        facm = (2.0 * epsr * eps0 * ki - sigma * dt);
        facp = (2.0 * epsr * eps0 * ki + sigma * dt);

        C1ez[im - 1] = facm / facp;
        C1ez[ih_tot - im] = facm / facp;
        C2ez[im - 1] = 2.0 * epsr * eps0 * dt / facp / dl;
        C2ez[ih_tot - im] = 2.0 * epsr * eps0 * dt / facp / dl;
        C3ey[im - 1] = facm / facp;
        C3ey[ih_tot - im] = facm / facp;
        C4ey[im - 1] = 1.0 / facp / epsr / eps0;
        C4ey[ih_tot - im] = 1.0 / facp / epsr / eps0;
        D5hx[im - 1] = facp;
        D5hx[ih_tot - im] = facp;
        D6hx[im - 1] = facm;
        D6hx[ih_tot - im] = facm;
    }

    C1ez[0] = -1.0;
    C1ez[ih_tot - 1] = -1.0;
    C2ez[0] = 0.0;
    C2ez[ih_tot - 1] = 0.0;
    C3ey[0] = -1.0;
    C3ey[ih_tot - 1] = -1.0;
    C4ey[0] = 0.0;
    C4ey[ih_tot - 1] = 0.0;

    d_bc = upml * dl;
    sigmax = -log(R0) * (orderm + 1.0) / (2.0 * eta * d_bc);
    sigfactor = sigmax / (dl * pow(d_bc, orderm) * (orderm + 1.0));
    kmax = 1.0;
    kfactor = (kmax - 1.0) / dl / (orderm + 1.0) / pow(d_bc, orderm);

    for (int jm = 1; jm <= upml; jm++) {
        double y1 = (upml - jm + 1) * dl;
        double y2 = (upml - jm) * dl;
        double sigma = sigfactor * (pow(y1, orderm + 1) - pow(y2, orderm + 1));
        double ki = 1.0 + kfactor * (pow(y1, orderm + 1) - pow(y2, orderm + 1));
        double facm = (2.0 * epsr * eps0 * ki - sigma * dt);
        double facp = (2.0 * epsr * eps0 * ki + sigma * dt);

        C5ey[jm - 1] = facp;
        C5ey[je_tot - jm] = facp;
        C6ey[jm - 1] = facm;
        C6ey[je_tot - jm] = facm;
        D1hx[jm - 1] = facm / facp;
        D1hx[je_tot - jm] = facm / facp;
        D2hx[jm - 1] = 2.0 * epsr * eps0 * dt / facp / dl;
        D2hx[je_tot - jm] = 2.0 * epsr * eps0 * dt / facp / dl;
        D3hz[jm - 1] = facm / facp;
        D3hz[je_tot - jm] = facm / facp;
        D4hz[jm - 1] = 1.0 / facp / mur / mu0;
        D4hz[je_tot - jm] = 1.0 / facp / mur / mu0;

        y1 = (upml - jm + 1.5) * dl;
        y2 = (upml - jm + 0.5) * dl;
        sigma = sigfactor * (pow(y1, orderm + 1) - pow(y2, orderm + 1));
        ki = 1.0 + kfactor * (pow(y1, orderm + 1) - pow(y2, orderm + 1));
        facm = (2.0 * epsr * eps0 * ki - sigma * dt);
        facp = (2.0 * epsr * eps0 * ki + sigma * dt);

        C1ex[jm - 1] = facm / facp;
        C1ex[jh_tot - jm] = facm / facp;
        C2ex[jm - 1] = 2.0 * epsr * eps0 * dt / facp / dl;
        C2ex[jh_tot - jm] = 2.0 * epsr * eps0 * dt / facp / dl;
        C3ez[jm - 1] = facm / facp;
        C3ez[jh_tot - jm] = facm / facp;
        C4ez[jm - 1] = 1.0 / facp / epsr / eps0;
        C4ez[jh_tot - jm] = 1.0 / facp / epsr / eps0;
        D5hy[jm - 1] = facp;
        D5hy[jh_tot - jm] = facp;
        D6hy[jm - 1] = facm;
        D6hy[jh_tot - jm] = facm;
    }

    C1ex[0] = -1.0;
    C1ex[jh_tot - 1] = -1.0;
    C2ex[0] = 0.0;
    C2ex[jh_tot - 1] = 0.0;
    C3ez[0] = -1.0;
    C3ez[jh_tot - 1] = -1.0;
    C4ez[0] = 0.0;
    C4ez[jh_tot - 1] = 0.0;

    d_bc = upml * dl;
    sigmax = -log(R0) * (orderm + 1.0) / (2.0 * eta * d_bc);
    sigfactor = sigmax / (dl * pow(d_bc, orderm) * (orderm + 1.0));
    kmax = 1.0;
    kfactor = (kmax - 1.0) / dl / (orderm + 1.0) / pow(d_bc, orderm);

    for (int kk = 1; kk <= upml; kk++) {
        double z1 = (upml - kk + 1) * dl;
        double z2 = (upml - kk) * dl;
        double sigma = sigfactor * (pow(z1, orderm + 1) - pow(z2, orderm + 1));
        double ki = 1.0 + kfactor * (pow(z1, orderm + 1) - pow(z2, orderm + 1));
        double facm = (2.0 * epsr * eps0 * ki - sigma * dt);
        double facp = (2.0 * epsr * eps0 * ki + sigma * dt);

        C5ez[kk - 1] = facp;
        C5ez[ke_tot - kk] = facp;
        C6ez[kk - 1] = facm;
        C6ez[ke_tot - kk] = facm;
        D1hy[kk - 1] = facm / facp;
        D1hy[ke_tot - kk] = facm / facp;
        D2hy[kk - 1] = 2.0 * epsr * eps0 * dt / facp / dl;
        D2hy[ke_tot - kk] = 2.0 * epsr * eps0 * dt / facp / dl;
        D3hx[kk - 1] = facm / facp;
        D3hx[ke_tot - kk] = facm / facp;
        D4hx[kk - 1] = 1.0 / facp / mur / mu0;
        D4hx[ke_tot - kk] = 1.0 / facp / mur / mu0;

        z1 = (upml - kk + 1.5) * dl;
        z2 = (upml - kk + 0.5) * dl;
        sigma = sigfactor * (pow(z1, orderm + 1) - pow(z2, orderm + 1));
        ki = 1.0 + kfactor * (pow(z1, orderm + 1) - pow(z2, orderm + 1));
        facm = (2.0 * epsr * eps0 * ki - sigma * dt);
        facp = (2.0 * epsr * eps0 * ki + sigma * dt);

        C1ey[kk - 1] = facm / facp;
        C1ey[kh_tot - kk] = facm / facp;
        C2ey[kk - 1] = 2.0 * epsr * eps0 * dt / facp / dl;
        C2ey[kh_tot - kk] = 2.0 * epsr * eps0 * dt / facp / dl;
        C3ex[kk - 1] = facm / facp;
        C3ex[kh_tot - kk] = facm / facp;
        C4ex[kk - 1] = 1.0 / facp / epsr / eps0;
        C4ex[kh_tot - kk] = 1.0 / facp / epsr / eps0;
        D5hz[kk - 1] = facp;
        D5hz[kh_tot - kk] = facp;
        D6hz[kk - 1] = facm;
        D6hz[kh_tot - kk] = facm;
    }

    C1ey[0] = -1.0;
    C1ey[kh_tot - 1] = -1.0;
    C2ey[0] = 0.0;
    C2ey[kh_tot - 1] = 0.0;
    C3ex[0] = -1.0;
    C3ex[kh_tot - 1] = -1.0;
    C4ex[0] = 0.0;
    C4ex[kh_tot - 1] = 0.0;



    double* d_C1ex; double* d_C2ex; double* d_C3ex; double* d_C4ex; double* d_C5ex; double* d_C6ex;
    double* d_C1ey; double* d_C2ey; double* d_C3ey; double* d_C4ey; double* d_C5ey; double* d_C6ey;
    double* d_C1ez; double* d_C2ez; double* d_C3ez; double* d_C4ez; double* d_C5ez; double* d_C6ez;
    double* d_D1hx; double* d_D2hx; double* d_D3hx; double* d_D4hx; double* d_D5hx; double* d_D6hx;
    double* d_D1hy; double* d_D2hy; double* d_D3hy; double* d_D4hy; double* d_D5hy; double* d_D6hy;
    double* d_D1hz; double* d_D2hz; double* d_D3hz; double* d_D4hz; double* d_D5hz; double* d_D6hz;

    // 分配设备内存并拷贝数据
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_C1ex, C1ex_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_C2ex, C2ex_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_C3ex, C3ex_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_C4ex, C4ex_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_C5ex, C5ex_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_C6ex, C6ex_size * sizeof(double)));

    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_C1ey, C1ey_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_C2ey, C2ey_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_C3ey, C3ey_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_C4ey, C4ey_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_C5ey, C5ey_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_C6ey, C6ey_size * sizeof(double)));

    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_C1ez, C1ez_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_C2ez, C2ez_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_C3ez, C3ez_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_C4ez, C4ez_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_C5ez, C5ez_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_C6ez, C6ez_size * sizeof(double)));

    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_D1hx, D1hx_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_D2hx, D2hx_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_D3hx, D3hx_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_D4hx, D4hx_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_D5hx, D5hx_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_D6hx, D6hx_size * sizeof(double)));

    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_D1hy, D1hy_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_D2hy, D2hy_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_D3hy, D3hy_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_D4hy, D4hy_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_D5hy, D5hy_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_D6hy, D6hy_size * sizeof(double)));

    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_D1hz, D1hz_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_D2hz, D2hz_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_D3hz, D3hz_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_D4hz, D4hz_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_D5hz, D5hz_size * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d_D6hz, D6hz_size * sizeof(double)));

    // ========== 2. 拷贝Host→Device（带错误检查） ==========
    CHECK_CUDA_ERROR(cudaMemcpy(d_C1ex, C1ex, C1ex_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_C2ex, C2ex, C2ex_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_C3ex, C3ex, C3ex_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_C4ex, C4ex, C4ex_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_C5ex, C5ex, C5ex_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_C6ex, C6ex, C6ex_size * sizeof(double), cudaMemcpyHostToDevice));

    CHECK_CUDA_ERROR(cudaMemcpy(d_C1ey, C1ey, C1ey_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_C2ey, C2ey, C2ey_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_C3ey, C3ey, C3ey_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_C4ey, C4ey, C4ey_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_C5ey, C5ey, C5ey_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_C6ey, C6ey, C6ey_size * sizeof(double), cudaMemcpyHostToDevice));

    CHECK_CUDA_ERROR(cudaMemcpy(d_C1ez, C1ez, C1ez_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_C2ez, C2ez, C2ez_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_C3ez, C3ez, C3ez_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_C4ez, C4ez, C4ez_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_C5ez, C5ez, C5ez_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_C6ez, C6ez, C6ez_size * sizeof(double), cudaMemcpyHostToDevice));

    CHECK_CUDA_ERROR(cudaMemcpy(d_D1hx, D1hx, D1hx_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_D2hx, D2hx, D2hx_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_D3hx, D3hx, D3hx_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_D4hx, D4hx, D4hx_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_D5hx, D5hx, D5hx_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_D6hx, D6hx, D6hx_size * sizeof(double), cudaMemcpyHostToDevice));

    CHECK_CUDA_ERROR(cudaMemcpy(d_D1hy, D1hy, D1hy_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_D2hy, D2hy, D2hy_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_D3hy, D3hy, D3hy_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_D4hy, D4hy, D4hy_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_D5hy, D5hy, D5hy_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_D6hy, D6hy, D6hy_size * sizeof(double), cudaMemcpyHostToDevice));

    CHECK_CUDA_ERROR(cudaMemcpy(d_D1hz, D1hz, D1hz_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_D2hz, D2hz, D2hz_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_D3hz, D3hz, D3hz_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_D4hz, D4hz, D4hz_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_D5hz, D5hz, D5hz_size * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_D6hz, D6hz, D6hz_size * sizeof(double), cudaMemcpyHostToDevice));
    /*
    std::cout << "UPML吸收边界系数计算完成！" << std::endl;



    int num1D = (int)(sqrt(ie * ie + je * je + ke * ke) + 0.5);//源起始点位于ie_tot1D的1/3处

    int upml1D = 10;                       //一维FDTD吸收边界长度
    int sl_source = round(upml1D + 0.1 * num1D); //源的位置
    */
    std::cout << "UPML coefficients initialized." << std::endl;


    double ce = dt / eps0 / dl;
    double ch = dt / mu0 / dl;

    const int d2_tf_sf_size_ny = 400;
    const int d2_tf_sf_size_nz = 400;
    const int d2_tf_sf_margin_left_ny = 10;
    const int d2_tf_sf_margin_right_ny = 10;
    const int d2_tf_sf_margin_bottom_nz = 50;
    const int d2_tf_sf_margin_top_nz = 72;
    // Match tset02.m / program3: vacuum z=[-0.15,0], plasma z=[0,0.15],
    // output vacuum z=[0.15,0.372], so plasma maps to TF/SF offsets 101..251.
    const int d2_source_k_offset_from_tf_top = 10;
    const int d2_aux_line_cells = 200;
    const int d2_aux_source_center = 100;
    const int d2_aux_cpml_cells = 10;
    const int d2_airbuf_zn = 10;
    const int d2_upml_zn = 10;
    const int d2_airbuf_zp = 10;
    const int d2_upml_zp = 10;
    const int d2_airbuf_yn = 10;
    const int d2_upml_yn = 10;
    const int d2_airbuf_yp = 10;
    const int d2_upml_yp = 10;
    const int d2_cpml_order = 3;
    const double d2_cpml_sigma_factor = 1.5;
    const double d2_cpml_kappa_max = 7.0;
    const double d2_cpml_alpha_min = 0.0;
    const double d2_cpml_alpha_max = 0.05;
    const int d2_vacuum1_nz = d2_tf_sf_margin_bottom_nz + d2_plasma_k_start_in_tf;
    const int d2_plasma_nz = d2_plasma_k_end_in_tf - d2_plasma_k_start_in_tf;
    const int d2_vacuum2_nz = d2_tf_sf_size_nz - d2_plasma_k_end_in_tf + d2_tf_sf_margin_top_nz;
    const int d2_domain_ny = d2_tf_sf_margin_left_ny + d2_tf_sf_size_ny + d2_tf_sf_margin_right_ny;
    const int d2_main_domain_nz = d2_vacuum1_nz + d2_plasma_nz + d2_vacuum2_nz;
    const int d2_main_domain_ny = d2_domain_ny;
    const int d2_nz = d2_airbuf_zn + d2_upml_zn + d2_main_domain_nz + d2_airbuf_zp + d2_upml_zp;
    const int d2_ny = d2_airbuf_yn + d2_upml_yn + d2_main_domain_ny + d2_airbuf_yp + d2_upml_yp;
    const int d2_nyp1 = d2_ny + 1;
    const int d2_nzp1 = d2_nz + 1;
    const int d2_main_domain_j_offset = d2_airbuf_yn + d2_upml_yn;
    const int d2_main_domain_k_offset = d2_airbuf_zn + d2_upml_zn;
    const int d2_main_domain_js = d2_main_domain_j_offset + 1;
    const int d2_main_domain_je = d2_main_domain_j_offset + d2_main_domain_ny + 1;
    const int d2_tf_sf_boundary_k_bottom = d2_main_domain_k_offset + d2_tf_sf_margin_bottom_nz;
    const int d2_tf_sf_boundary_k_top = d2_tf_sf_boundary_k_bottom + d2_tf_sf_size_nz;
    const int d2_tf_sf_boundary_j_left = d2_main_domain_j_offset + d2_tf_sf_margin_left_ny;
    const int d2_tf_sf_boundary_j_right = d2_tf_sf_boundary_j_left + d2_tf_sf_size_ny;
    const int d2_source_k = d2_tf_sf_boundary_k_top + d2_source_k_offset_from_tf_top;
    const int d2_plasma_layer_js = d2_main_domain_js;
    const int d2_plasma_layer_je = d2_main_domain_je;
    const int d2_plasma_layer_ks = d2_tf_sf_boundary_k_bottom + d2_plasma_k_start_in_tf;
    const int d2_plasma_layer_ke = d2_tf_sf_boundary_k_bottom + d2_plasma_k_end_in_tf;
    if(d2_plasma_layer_ks!=171 || d2_plasma_layer_ke!=321 || d2_nz!=562) return 10;
    std::cout<<"2-D plasma k=171:321, cell-averaged Z table, vacuum="<<vacuum<<std::endl;

    const double d2_Cexhy = -d2_dt / eps0 / d2_dz;
    const double d2_Cexhz = d2_dt / eps0 / d2_dy;
    const double d2_Chyex = -d2_dt / mu0 / d2_dz;
    const double d2_Chzex = d2_dt / mu0 / d2_dy;
    const double d2_Ceyhx = d2_dt / eps0 / d2_dz;
    const double d2_Cezhx = -d2_dt / eps0 / d2_dy;
    const double d2_Chxey = d2_dt / mu0 / d2_dz;
    const double d2_Chxez = -d2_dt / mu0 / d2_dy;
    const double d2_e = 1.602e-19;
    const double d2_m = 9.109e-31;
    const double d2_wp = sqrt(d2_Ne0 * d2_e * d2_e / d2_m / eps0);
    const double d2_Cexjx = -d2_dt / eps0;
    D2Current jc[563]={}, jc_check[563]={};
    for(int k1=d2_plasma_layer_ks;k1<=d2_plasma_layer_ke;++k1){
        int a=Profile::at_d2_z(k1);
        double rate=profile.hz[a]*2.0*pi;
        double scale=vacuum?0.0:profile.ne[a]/profile.max_ne;
        jc[k1-1]={exp(-rate*d2_dt),scale*(eps0*d2_wp*d2_wp*exp(-rate*d2_dt/2.0)*d2_dt)};
    }
    CHECK_CUDA_ERROR(cudaMemcpyToSymbol(d2_z_current,jc,sizeof(jc)));
    CHECK_CUDA_ERROR(cudaMemcpyFromSymbol(jc_check,d2_z_current,sizeof(jc_check)));
    if(std::memcmp(jc,jc_check,sizeof(jc)))return 24;
    std::ofstream d2out("Rcs/d2_z.csv");
    d2out<<"k2,cell,segment,Ne_m3,nu_Hz,decay,drive,Ez_active\n"<<std::setprecision(17);
    for(int k1=d2_plasma_layer_ks;k1<=d2_plasma_layer_ke;++k1){
        int a=Profile::at_d2_z(k1);
        auto J=jc_check[k1-1];
        d2out<<k1<<","<<a+1<<","<<profile.row[a]<<","<<profile.ne[a]<<","<<profile.hz[a]<<","
             <<J.decay<<","<<J.drive<<","<<(!vacuum && k1<d2_plasma_layer_ke)<<"\n";
        if(vacuum && J.drive!=0)return 11;
    }
    d2out.close(); if(!d2out)return 25;
    const double d2_Ceyjy = -d2_dt / eps0;
    const double d2_Cezjz = -d2_dt / eps0;
    const double d2_Cexhy_p = -d2_dt / eps0 / d2_dz / (cos(d2_theta) * cos(d2_theta));
    const double d2_Cexhz_p = d2_dt / eps0 / d2_dy / (sin(d2_theta) * sin(d2_theta));
    const double d2_Chyex_p = -d2_dt / mu0 / d2_dz;
    const double d2_Chzex_p = d2_dt / mu0 / d2_dz;
    const double d2_Chxey_p = d2_dt / mu0 / d2_dz / (cos(d2_theta) * cos(d2_theta));
    const double d2_Chxez_p = -d2_dt / mu0 / d2_dy / (sin(d2_theta) * sin(d2_theta));
    const double d2_Ceyhx_p = d2_dt / eps0 / d2_dz;
    const double d2_Cezhx_p = -d2_dt / eps0 / d2_dy;
    const double d2_Cexjx_p = -d2_dt / eps0 / (cos(d2_theta) * cos(d2_theta));
    const double d2_Ceyjy_p = -d2_dt / eps0;
    const double d2_Chxkx_p = 1.0 / (cos(d2_theta) * cos(d2_theta));
    const double d2_Chxfx_p = d2_dt / (cos(d2_theta) * cos(d2_theta)) / eps0;
    const double d2_Mur_Cex = (c * d2_dt / sin(d2_theta) - d2_dz) / (c * d2_dt / sin(d2_theta) + d2_dz);

    auto d2_build_cpml_profile = [&](int ncells, double sigma_step, double a_step, bool reverse_order,
        std::vector<double>& kappa_ex, std::vector<double>& kappa_mx,
        std::vector<double>& a_ex, std::vector<double>& b_ex,
        std::vector<double>& a_mx, std::vector<double>& b_mx) {
            kappa_ex.resize(ncells);
            kappa_mx.resize(ncells);
            a_ex.resize(ncells);
            b_ex.resize(ncells);
            a_mx.resize(ncells);
            b_mx.resize(ncells);
            const double sigma_max = d2_cpml_sigma_factor * (d2_cpml_order + 1.0) / (150.0 * pi * sigma_step);
            for (int i = 0; i < ncells; ++i) {
                const double order_i = reverse_order ? static_cast<double>(ncells - i) : static_cast<double>(i + 1);
                const double rho_e = (order_i - 0.75) / ncells;
                const double rho_m = (order_i - 0.25) / ncells;
                const double rho_ep = pow(rho_e, d2_cpml_order);
                const double rho_mp = pow(rho_m, d2_cpml_order);
                const double sigma_pex = sigma_max * rho_ep;
                const double sigma_pmx = (mu0 / eps0) * sigma_max * rho_mp;
                kappa_ex[i] = 1.0 + (d2_cpml_kappa_max - 1.0) * rho_ep;
                kappa_mx[i] = 1.0 + (d2_cpml_kappa_max - 1.0) * rho_mp;
                const double alpha_ex = d2_cpml_alpha_min + (d2_cpml_alpha_max - d2_cpml_alpha_min) * (1.0 - rho_e);
                const double alpha_mx = (mu0 / eps0) * (d2_cpml_alpha_min + (d2_cpml_alpha_max - d2_cpml_alpha_min) * (1.0 - rho_m));
                b_ex[i] = exp(-((sigma_pex / kappa_ex[i]) + alpha_ex) * d2_dt / eps0);
                b_mx[i] = exp(-((sigma_pmx / kappa_mx[i]) + alpha_mx) * d2_dt / mu0);
                a_ex[i] = (b_ex[i] - 1.0) * sigma_pex / (a_step * kappa_ex[i] * (sigma_pex + kappa_ex[i] * alpha_ex));
                a_mx[i] = (b_mx[i] - 1.0) * sigma_pmx / (a_step * kappa_mx[i] * (sigma_pmx + kappa_mx[i] * alpha_mx));
            }
        };

    std::vector<double> d2_kex_yn, d2_kmx_yn, d2_aex_yn, d2_bex_yn, d2_amx_yn, d2_bmx_yn;
    std::vector<double> d2_kex_yp, d2_kmx_yp, d2_aex_yp, d2_bex_yp, d2_amx_yp, d2_bmx_yp;
    std::vector<double> d2_kex_zn, d2_kmx_zn, d2_aex_zn, d2_bex_zn, d2_amx_zn, d2_bmx_zn;
    std::vector<double> d2_kex_zp, d2_kmx_zp, d2_aex_zp, d2_bex_zp, d2_amx_zp, d2_bmx_zp;
    d2_build_cpml_profile(d2_upml_yn, d2_dy, d2_dz, true, d2_kex_yn, d2_kmx_yn, d2_aex_yn, d2_bex_yn, d2_amx_yn, d2_bmx_yn);
    d2_build_cpml_profile(d2_upml_yp, d2_dy, d2_dz, false, d2_kex_yp, d2_kmx_yp, d2_aex_yp, d2_bex_yp, d2_amx_yp, d2_bmx_yp);
    d2_build_cpml_profile(d2_upml_zn, d2_dz, d2_dz, true, d2_kex_zn, d2_kmx_zn, d2_aex_zn, d2_bex_zn, d2_amx_zn, d2_bmx_zn);
    d2_build_cpml_profile(d2_upml_zp, d2_dz, d2_dz, false, d2_kex_zp, d2_kmx_zp, d2_aex_zp, d2_bex_zp, d2_amx_zp, d2_bmx_zp);

    d2_cpml_pack d2_cpml = {};
    d2_cpml.n_yn = d2_upml_yn;
    d2_cpml.n_yp = d2_upml_yp;
    d2_cpml.n_zn = d2_upml_zn;
    d2_cpml.n_zp = d2_upml_zp;

    auto d2_alloc_copy = [&](const double** dst, const std::vector<double>& src) {
        double* tmp = NULL;
        CHECK_CUDA_ERROR(cudaMalloc((void**)&tmp, src.size() * sizeof(double)));
        CHECK_CUDA_ERROR(cudaMemcpy(tmp, src.data(), src.size() * sizeof(double), cudaMemcpyHostToDevice));
        *dst = tmp;
        };
    auto d2_alloc_zero = [&](double** dst, size_t count) {
        CHECK_CUDA_ERROR(cudaMalloc((void**)dst, count * sizeof(double)));
        CHECK_CUDA_ERROR(cudaMemset(*dst, 0, count * sizeof(double)));
        };

    d2_alloc_copy(&d2_cpml.kex_yn, d2_kex_yn); d2_alloc_copy(&d2_cpml.kmx_yn, d2_kmx_yn);
    d2_alloc_copy(&d2_cpml.aex_yn, d2_aex_yn); d2_alloc_copy(&d2_cpml.bex_yn, d2_bex_yn);
    d2_alloc_copy(&d2_cpml.amx_yn, d2_amx_yn); d2_alloc_copy(&d2_cpml.bmx_yn, d2_bmx_yn);
    d2_alloc_copy(&d2_cpml.kex_yp, d2_kex_yp); d2_alloc_copy(&d2_cpml.kmx_yp, d2_kmx_yp);
    d2_alloc_copy(&d2_cpml.aex_yp, d2_aex_yp); d2_alloc_copy(&d2_cpml.bex_yp, d2_bex_yp);
    d2_alloc_copy(&d2_cpml.amx_yp, d2_amx_yp); d2_alloc_copy(&d2_cpml.bmx_yp, d2_bmx_yp);
    d2_alloc_copy(&d2_cpml.kex_zn, d2_kex_zn); d2_alloc_copy(&d2_cpml.kmx_zn, d2_kmx_zn);
    d2_alloc_copy(&d2_cpml.aex_zn, d2_aex_zn); d2_alloc_copy(&d2_cpml.bex_zn, d2_bex_zn);
    d2_alloc_copy(&d2_cpml.amx_zn, d2_amx_zn); d2_alloc_copy(&d2_cpml.bmx_zn, d2_bmx_zn);
    d2_alloc_copy(&d2_cpml.kex_zp, d2_kex_zp); d2_alloc_copy(&d2_cpml.kmx_zp, d2_kmx_zp);
    d2_alloc_copy(&d2_cpml.aex_zp, d2_aex_zp); d2_alloc_copy(&d2_cpml.bex_zp, d2_bex_zp);
    d2_alloc_copy(&d2_cpml.amx_zp, d2_amx_zp); d2_alloc_copy(&d2_cpml.bmx_zp, d2_bmx_zp);

    d2_alloc_zero(&d2_cpml.Psi_exy_yn, static_cast<size_t>(d2_upml_yn) * d2_nzp1);
    d2_alloc_zero(&d2_cpml.Psi_exy_yp, static_cast<size_t>(d2_upml_yp) * d2_nzp1);
    d2_alloc_zero(&d2_cpml.Psi_exz_zn, static_cast<size_t>(d2_nyp1) * d2_upml_zn);
    d2_alloc_zero(&d2_cpml.Psi_exz_zp, static_cast<size_t>(d2_nyp1) * d2_upml_zp);
    d2_alloc_zero(&d2_cpml.Psi_eyz_zn, static_cast<size_t>(d2_ny) * d2_upml_zn);
    d2_alloc_zero(&d2_cpml.Psi_eyz_zp, static_cast<size_t>(d2_ny) * d2_upml_zp);
    d2_alloc_zero(&d2_cpml.Psi_ezy_yn, static_cast<size_t>(d2_upml_yn) * d2_nz);
    d2_alloc_zero(&d2_cpml.Psi_ezy_yp, static_cast<size_t>(d2_upml_yp) * d2_nz);
    d2_alloc_zero(&d2_cpml.Psi_hzy_yn, static_cast<size_t>(d2_upml_yn) * d2_nzp1);
    d2_alloc_zero(&d2_cpml.Psi_hzy_yp, static_cast<size_t>(d2_upml_yp) * d2_nzp1);
    d2_alloc_zero(&d2_cpml.Psi_hyz_zn, static_cast<size_t>(d2_nyp1) * d2_upml_zn);
    d2_alloc_zero(&d2_cpml.Psi_hyz_zp, static_cast<size_t>(d2_nyp1) * d2_upml_zp);
    d2_alloc_zero(&d2_cpml.Psi_hxz_zn, static_cast<size_t>(d2_ny) * d2_upml_zn);
    d2_alloc_zero(&d2_cpml.Psi_hxz_zp, static_cast<size_t>(d2_ny) * d2_upml_zp);
    d2_alloc_zero(&d2_cpml.Psi_hxy_yn, static_cast<size_t>(d2_upml_yn) * d2_nz);
    d2_alloc_zero(&d2_cpml.Psi_hxy_yp, static_cast<size_t>(d2_upml_yp) * d2_nz);

    const size_t d2_Ex_count = static_cast<size_t>(d2_nyp1) * d2_nzp1;
    const size_t d2_Ey_count = static_cast<size_t>(d2_ny) * d2_nzp1;
    const size_t d2_Ez_count = static_cast<size_t>(d2_nyp1) * d2_nz;
    const size_t d2_Hx_count = static_cast<size_t>(d2_ny) * d2_nz;
    const size_t d2_Hy_count = static_cast<size_t>(d2_nyp1) * d2_nz;
    const size_t d2_Hz_count = static_cast<size_t>(d2_ny) * d2_nzp1;

    double* d2_Ex = NULL;
    double* d2_Ey = NULL;
    double* d2_Ez = NULL;
    double* d2_Ex_old = NULL;
    double* d2_Ey_old = NULL;
    double* d2_Ez_old = NULL;
    double* d2_Hx = NULL;
    double* d2_Hy = NULL;
    double* d2_Hz = NULL;
    double* d2_Jx = NULL;
    double* d2_Jy = NULL;
    double* d2_Jz = NULL;
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d2_Ex, d2_Ex_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d2_Ey, d2_Ey_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d2_Ez, d2_Ez_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d2_Ex_old, d2_Ex_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d2_Ey_old, d2_Ey_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d2_Ez_old, d2_Ez_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d2_Hx, d2_Hx_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d2_Hy, d2_Hy_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d2_Hz, d2_Hz_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d2_Jx, d2_Ex_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d2_Jy, d2_Ey_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&d2_Jz, d2_Ez_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(d2_Ex, 0, d2_Ex_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(d2_Ey, 0, d2_Ey_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(d2_Ez, 0, d2_Ez_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(d2_Ex_old, 0, d2_Ex_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(d2_Ey_old, 0, d2_Ey_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(d2_Ez_old, 0, d2_Ez_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(d2_Hx, 0, d2_Hx_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(d2_Hy, 0, d2_Hy_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(d2_Hz, 0, d2_Hz_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(d2_Jx, 0, d2_Ex_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(d2_Jy, 0, d2_Ey_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(d2_Jz, 0, d2_Ez_count * sizeof(double)));

    d2_aux_pack d2_aux = {};
    double** d2_aux_nzp1_ptrs[] = {
        &d2_aux.Ex_cl_in, &d2_aux.J_cl_in, &d2_aux.Ex_cl_out, &d2_aux.J_cl_out,
        &d2_aux.Ex_cr_in, &d2_aux.J_cr_in, &d2_aux.Ex_cr_out, &d2_aux.J_cr_out,
        &d2_aux.Ex_cl, &d2_aux.Hz_cl, &d2_aux.Ex_cr, &d2_aux.Hz_cr,
        &d2_aux.Ey_cr_out, &d2_aux.Jy_cr_out, &d2_aux.Ey_cr_in, &d2_aux.Jy_cr_in,
        &d2_aux.Ey_cl_out, &d2_aux.Jy_cl_out, &d2_aux.Ey_cl_in, &d2_aux.Jy_cl_in
    };
    for (int n = 0; n < sizeof(d2_aux_nzp1_ptrs) / sizeof(d2_aux_nzp1_ptrs[0]); ++n) {
        d2_alloc_zero(d2_aux_nzp1_ptrs[n], d2_nzp1);
    }

    double** d2_aux_nz_ptrs[] = {
        &d2_aux.Hy_cl_in, &d2_aux.Hy_cl_out, &d2_aux.Hy_cr_in, &d2_aux.Hy_cr_out,
        &d2_aux.Hx_cr_out, &d2_aux.Hx_cr_in, &d2_aux.Ez_cr, &d2_aux.Jz_cr, &d2_aux.Hx_cr,
        &d2_aux.Hx_cl_out, &d2_aux.Hx_cl_in, &d2_aux.Ez_cl, &d2_aux.Jz_cl, &d2_aux.Hx_cl,
        &d2_aux.fai_cr_out, &d2_aux.kai_cr_out, &d2_aux.xit_cr_out,
        &d2_aux.fai_cr_in, &d2_aux.kai_cr_in, &d2_aux.xit_cr_in,
        &d2_aux.fai_cl_out, &d2_aux.kai_cl_out, &d2_aux.xit_cl_out,
        &d2_aux.fai_cl_in, &d2_aux.kai_cl_in, &d2_aux.xit_cl_in,
        &d2_aux.kai_cr_in_store, &d2_aux.kai_cl_in_store,
        &d2_aux.kai_cr_out_store, &d2_aux.kai_cl_out_store
    };
    for (int n = 0; n < sizeof(d2_aux_nz_ptrs) / sizeof(d2_aux_nz_ptrs[0]); ++n) {
        d2_alloc_zero(d2_aux_nz_ptrs[n], d2_nz);
    }

    double** d2_aux_nyp1_ptrs[] = {
        &d2_aux.Ex_ct_in, &d2_aux.Ex_ct_out, &d2_aux.Ex_ct, &d2_aux.Hy_ct,
        &d2_aux.Ez_ct_out, &d2_aux.Ez_ct_in
    };
    for (int n = 0; n < sizeof(d2_aux_nyp1_ptrs) / sizeof(d2_aux_nyp1_ptrs[0]); ++n) {
        d2_alloc_zero(d2_aux_nyp1_ptrs[n], d2_nyp1);
    }

    double** d2_aux_ny_ptrs[] = {
        &d2_aux.Hz_ct_in, &d2_aux.Hz_ct_out,
        &d2_aux.Hx_ct_out, &d2_aux.Hx_ct_in, &d2_aux.Hx_ct, &d2_aux.Ey_ct
    };
    for (int n = 0; n < sizeof(d2_aux_ny_ptrs) / sizeof(d2_aux_ny_ptrs[0]); ++n) {
        d2_alloc_zero(d2_aux_ny_ptrs[n], d2_ny);
    }

    d2_alloc_zero(&d2_aux.Ex_auxiliary, d2_aux_line_cells + 1);
    d2_alloc_zero(&d2_aux.Hy_auxiliary, d2_aux_line_cells);
    d2_alloc_zero(&d2_aux.Ey_auxiliary, d2_aux_line_cells + 1);
    d2_alloc_zero(&d2_aux.Hx_auxiliary, d2_aux_line_cells);

    double** d2_aux_zn_ptrs[] = {
        &d2_aux.Psi_hyx_zn_cl_in, &d2_aux.Psi_exy_zn_cl_in,
        &d2_aux.Psi_hyx_zn_cl_out, &d2_aux.Psi_exy_zn_cl_out,
        &d2_aux.Psi_hyx_zn_cr_in, &d2_aux.Psi_exy_zn_cr_in,
        &d2_aux.Psi_hyx_zn_cr_out, &d2_aux.Psi_exy_zn_cr_out,
        &d2_aux.Psi_eyz_zn_cr_in, &d2_aux.Psi_eyz_zn_cl_in,
        &d2_aux.Psi_eyz_zn_cr_out, &d2_aux.Psi_eyz_zn_cl_out,
        &d2_aux.Psi_hxz_zn_cr_in, &d2_aux.Psi_hxz_zn_cl_in,
        &d2_aux.Psi_hxz_zn_cr_out, &d2_aux.Psi_hxz_zn_cl_out,
        &d2_aux.Psi_exy_zn_a, &d2_aux.Psi_hyx_zn_a,
        &d2_aux.Psi_eyz_zn_a, &d2_aux.Psi_hxz_zn_a
    };
    for (int n = 0; n < sizeof(d2_aux_zn_ptrs) / sizeof(d2_aux_zn_ptrs[0]); ++n) {
        d2_alloc_zero(d2_aux_zn_ptrs[n], d2_upml_zn);
    }

    double** d2_aux_zp_ptrs[] = {
        &d2_aux.Psi_exy_zp_cl_in, &d2_aux.Psi_exy_zp_cl_out,
        &d2_aux.Psi_exy_zp_cr_in, &d2_aux.Psi_exy_zp_cr_out,
        &d2_aux.Psi_hyx_zp_cl_in, &d2_aux.Psi_hyx_zp_cl_out,
        &d2_aux.Psi_hyx_zp_cr_in, &d2_aux.Psi_hyx_zp_cr_out,
        &d2_aux.Psi_eyz_zp_cr_in, &d2_aux.Psi_eyz_zp_cl_in,
        &d2_aux.Psi_eyz_zp_cr_out, &d2_aux.Psi_eyz_zp_cl_out,
        &d2_aux.Psi_hxz_zp_cr_in, &d2_aux.Psi_hxz_zp_cl_in,
        &d2_aux.Psi_hxz_zp_cr_out, &d2_aux.Psi_hxz_zp_cl_out,
        &d2_aux.Psi_exy_zp_a, &d2_aux.Psi_hyx_zp_a,
        &d2_aux.Psi_eyz_zp_a, &d2_aux.Psi_hxz_zp_a
    };
    for (int n = 0; n < sizeof(d2_aux_zp_ptrs) / sizeof(d2_aux_zp_ptrs[0]); ++n) {
        d2_alloc_zero(d2_aux_zp_ptrs[n], d2_upml_zp);
    }

    double** d2_aux_yn_ptrs[] = {
        &d2_aux.Psi_exz_yn_ct_in, &d2_aux.Psi_exz_yn_ct_out,
        &d2_aux.Psi_hzx_yn_ct_in, &d2_aux.Psi_hzx_yn_ct_out
    };
    for (int n = 0; n < sizeof(d2_aux_yn_ptrs) / sizeof(d2_aux_yn_ptrs[0]); ++n) {
        d2_alloc_zero(d2_aux_yn_ptrs[n], d2_upml_yn);
    }

    double** d2_aux_yp_ptrs[] = {
        &d2_aux.Psi_exz_yp_ct_in, &d2_aux.Psi_exz_yp_ct_out,
        &d2_aux.Psi_hzx_yp_ct_in, &d2_aux.Psi_hzx_yp_ct_out
    };
    for (int n = 0; n < sizeof(d2_aux_yp_ptrs) / sizeof(d2_aux_yp_ptrs[0]); ++n) {
        d2_alloc_zero(d2_aux_yp_ptrs[n], d2_upml_yp);
    }

    d2_alloc_zero(&d2_aux.Mur_le_store_in, 1);
    d2_alloc_zero(&d2_aux.Mur_re_store_in, 1);
    d2_alloc_zero(&d2_aux.Mur_le_store_out, 1);
    d2_alloc_zero(&d2_aux.Mur_re_store_out, 1);

    d2_aux_param d2_aux_cfg = {};
    d2_aux_cfg.ny = d2_ny;
    d2_aux_cfg.nz = d2_nz;
    d2_aux_cfg.nyp1 = d2_nyp1;
    d2_aux_cfg.nzp1 = d2_nzp1;
    d2_aux_cfg.tf_js = d2_tf_sf_boundary_j_left - 1;
    d2_aux_cfg.tf_je = d2_tf_sf_boundary_j_right - 1;
    d2_aux_cfg.tf_ke = d2_tf_sf_boundary_k_top - 1;
    d2_aux_cfg.k_source = d2_source_k - 1;
    d2_aux_cfg.plasma_js = d2_plasma_layer_js - 1;
    d2_aux_cfg.plasma_je = d2_plasma_layer_je - 1;
    d2_aux_cfg.plasma_ks = d2_plasma_layer_ks - 1;
    d2_aux_cfg.plasma_ke = d2_plasma_layer_ke - 1;
    d2_aux_cfg.aux_line_cells = d2_aux_line_cells;
    d2_aux_cfg.aux_cpml_cells = d2_aux_cpml_cells;
    d2_aux_cfg.aux_source_center = d2_aux_source_center - 1;
    d2_aux_cfg.theta = d2_theta;
    d2_aux_cfg.dy = d2_dy;
    d2_aux_cfg.dz = d2_dz;
    d2_aux_cfg.Cexhy = d2_Cexhy;
    d2_aux_cfg.Cexhz = d2_Cexhz;
    d2_aux_cfg.Ceyhx = d2_Ceyhx;
    d2_aux_cfg.Cezhx = d2_Cezhx;
    d2_aux_cfg.Chxey = d2_Chxey;
    d2_aux_cfg.Chxez = d2_Chxez;
    d2_aux_cfg.Chyex = d2_Chyex;
    d2_aux_cfg.Chzex = d2_Chzex;
    d2_aux_cfg.Cexhy_p = d2_Cexhy_p;
    d2_aux_cfg.Cexhz_p = d2_Cexhz_p;
    d2_aux_cfg.Ceyhx_p = d2_Ceyhx_p;
    d2_aux_cfg.Cezhx_p = d2_Cezhx_p;
    d2_aux_cfg.Chxey_p = d2_Chxey_p;
    d2_aux_cfg.Chxez_p = d2_Chxez_p;
    d2_aux_cfg.Chyex_p = d2_Chyex_p;
    d2_aux_cfg.Chzex_p = d2_Chzex_p;
    d2_aux_cfg.Cexjx_p = d2_Cexjx_p;
    d2_aux_cfg.Ceyjy_p = d2_Ceyjy_p;
    d2_aux_cfg.Cezjz = d2_Cezjz;
    d2_aux_cfg.Chxkx_p = d2_Chxkx_p;
    d2_aux_cfg.Chxfx_p = d2_Chxfx_p;
    d2_aux_cfg.Mur_Cex = d2_Mur_Cex;

    int d3_plasma_k_start_for_projection = ke_tot + 1;
    int d3_plasma_k_end_for_projection = 0;
    for (int i = 0; i < ih_tot; ++i) {
        for (int j = 0; j < je_tot; ++j) {
            for (int k = 0; k < kh_tot; ++k) {
                if (v_ey[flat_index(i, j, k, je_tot, kh_tot)] > 10.0) {
                    const int km = k + 1;
                    if (km < d3_plasma_k_start_for_projection) d3_plasma_k_start_for_projection = km;
                    if (km > d3_plasma_k_end_for_projection) d3_plasma_k_end_for_projection = km;
                }
            }
        }
    }
    if (vacuum) {
        if(d3_plasma_k_end_for_projection!=0 || d2_wp!=0.0)return 11;
        // Keep the physical alignment of the absent slab. No material change to vacuum.
        d3_plasma_k_start_for_projection=92;
        d3_plasma_k_end_for_projection=242;
    }
    if(d3_plasma_k_start_for_projection!=92 || d3_plasma_k_end_for_projection!=242) return 12;

    const double d2_projection_center_u = (d2_tf_sf_boundary_j_left + d2_tf_sf_boundary_j_right) / 2.0;
    const double d2_source_j_center0 = d2_projection_center_u - 1.0;
    const double d3_projection_center_x = (i0 + ia) / 2.0;
    const double d3_projection_center_y = (j0 + jb) / 2.0;
    const double X0 = d3_projection_center_x + d2_projection_center_u * sin(phi);
    const double Y0 = d3_projection_center_y - d2_projection_center_u * cos(phi);
    const double d2_plasma_abs_start = d2_tf_sf_boundary_k_bottom + d2_plasma_k_start_in_tf;
    const double d2_plasma_abs_end = d2_tf_sf_boundary_k_bottom + d2_plasma_k_end_in_tf;
    Z0 = d3_plasma_k_end_for_projection - d2_plasma_abs_end;
    if (static_cast<int>(std::llround(d3_plasma_k_start_for_projection - Z0)) !=
        static_cast<int>(d2_plasma_abs_start)) {
        std::cerr << "2D/3D plasma z mismatch: 3D k="
            << d3_plasma_k_start_for_projection << ":" << d3_plasma_k_end_for_projection
            << " maps to 2D k="
            << static_cast<int>(std::llround(d3_plasma_k_start_for_projection - Z0)) << ":"
            << static_cast<int>(std::llround(d3_plasma_k_end_for_projection - Z0))
            << ", expected "
            << static_cast<int>(d2_plasma_abs_start) << ":"
            << static_cast<int>(d2_plasma_abs_end) << std::endl;
        return EXIT_FAILURE;
    }
    std::cout << "2D/3D plasma z alignment: 2D ["
        << static_cast<int>(d2_plasma_abs_start) << ","
        << static_cast<int>(d2_plasma_abs_end) << "] + Z0=" << Z0
        << " -> 3D [" << d3_plasma_k_start_for_projection << ","
        << d3_plasma_k_end_for_projection << "]" << std::endl;
    const double pol_deg = alpha * 360.0 / (2.0 * pi);
    const double w_tm = sin(pol_deg * pi / 180.0);
    const double w_te = cos(pol_deg * pi / 180.0);
    const double sign_TE_Hx = 1.0;
    const int d3_probe_i = 166;
    const int d3_probe_j = 166;
    const int d3_plasma_span = d3_plasma_k_end_for_projection - d3_plasma_k_start_for_projection;
    const int d3_probe_k_before = 41;
    const int d3_probe_k_after = 291;
    const int d3_probe_k_in1 = d3_plasma_k_start_for_projection - 1 + static_cast<int>(std::round(d3_plasma_span / 4.0));
    const int d3_probe_k_in2 = d3_plasma_k_end_for_projection - 1 - static_cast<int>(std::round(d3_plasma_span / 4.0));
    const int d3_probe_k1 = d3_plasma_k_start_for_projection - 1 - 30;
    const int d3_probe_k2 = d3_plasma_k_start_for_projection - 1 - 10;




    double* eyi0 = NULL;
    double* hzi0 = NULL;
    double* eyia = NULL;
    double* hzia = NULL;

    double* ezi0 = NULL;
    double* hyi0 = NULL;
    double* ezia = NULL;
    double* hyia = NULL;

    double* exj0 = NULL;
    double* hzj0 = NULL;
    double* exjb = NULL;
    double* hzjb = NULL;

    double* ezj0 = NULL;
    double* hxj0 = NULL;
    double* ezjb = NULL;
    double* hxjb = NULL;

    double* exk0 = NULL;
    double* hyk0 = NULL;
    double* exkc = NULL;
    double* hykc = NULL;

    double* eyk0 = NULL;
    double* hxk0 = NULL;
    double* eykc = NULL;
    double* hxkc = NULL;

    CHECK_CUDA_ERROR(cudaMalloc((void**)&eyi0, sftf_x1_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&hzi0, sftf_x1_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&eyia, sftf_x1_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&hzia, sftf_x1_count * sizeof(double)));

    CHECK_CUDA_ERROR(cudaMalloc((void**)&ezi0, sftf_x2_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&hyi0, sftf_x2_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&ezia, sftf_x2_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&hyia, sftf_x2_count * sizeof(double)));

    CHECK_CUDA_ERROR(cudaMalloc((void**)&exj0, sftf_y1_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&hzj0, sftf_y1_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&exjb, sftf_y1_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&hzjb, sftf_y1_count * sizeof(double)));

    CHECK_CUDA_ERROR(cudaMalloc((void**)&ezj0, sftf_y2_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&hxj0, sftf_y2_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&ezjb, sftf_y2_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&hxjb, sftf_y2_count * sizeof(double)));

    CHECK_CUDA_ERROR(cudaMalloc((void**)&exk0, sftf_z1_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&hyk0, sftf_z1_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&exkc, sftf_z1_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&hykc, sftf_z1_count * sizeof(double)));

    CHECK_CUDA_ERROR(cudaMalloc((void**)&eyk0, sftf_z2_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&hxk0, sftf_z2_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&eykc, sftf_z2_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc((void**)&hxkc, sftf_z2_count * sizeof(double)));

    CHECK_CUDA_ERROR(cudaMemset(eyi0, 0, sftf_x1_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(hzi0, 0, sftf_x1_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(eyia, 0, sftf_x1_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(hzia, 0, sftf_x1_count * sizeof(double)));

    CHECK_CUDA_ERROR(cudaMemset(ezi0, 0, sftf_x2_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(hyi0, 0, sftf_x2_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(ezia, 0, sftf_x2_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(hyia, 0, sftf_x2_count * sizeof(double)));

    CHECK_CUDA_ERROR(cudaMemset(exj0, 0, sftf_y1_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(hzj0, 0, sftf_y1_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(exjb, 0, sftf_y1_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(hzjb, 0, sftf_y1_count * sizeof(double)));

    CHECK_CUDA_ERROR(cudaMemset(ezj0, 0, sftf_y2_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(hxj0, 0, sftf_y2_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(ezjb, 0, sftf_y2_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(hxjb, 0, sftf_y2_count * sizeof(double)));

    CHECK_CUDA_ERROR(cudaMemset(exk0, 0, sftf_z1_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(hyk0, 0, sftf_z1_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(exkc, 0, sftf_z1_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(hykc, 0, sftf_z1_count * sizeof(double)));

    CHECK_CUDA_ERROR(cudaMemset(eyk0, 0, sftf_z2_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(hxk0, 0, sftf_z2_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(eykc, 0, sftf_z2_count * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMemset(hxkc, 0, sftf_z2_count * sizeof(double)));

    // 第十六部分：提取各种场分量中不同介质类型的节点坐标
// 首先定义存储各种介质类型索引的结构
    struct MaterialIndices {
        std::vector<int> i_idx;  // i坐标
        std::vector<int> j_idx;  // j坐标
        std::vector<int> k_idx;  // k坐标
        int count;  // 节点数量
    };

    if(ie_tot!=NC || jh_tot!=NN || upml!=PAD || ke_tot!=NC || je_tot!=NC) return 13;
    LayerCoefficients table[301]={}, check3[301]={};
    for(int a=0;a<Profile::width;++a) for(int b=0;b<2;++b) {
        if(!vacuum)table[1+a+b*150]=make_layer(coeff*std::sqrt(profile.ne[a]),profile.hz[a]*2.0*pi,eps0,dt,dl,b==1);
    }
    CHECK_CUDA_ERROR(cudaMemcpyToSymbol(layer_table,table,sizeof(table)));
    CHECK_CUDA_ERROR(cudaMemcpyFromSymbol(check3,layer_table,sizeof(check3)));
    if(std::memcmp(table,check3,sizeof(table)))return 26;
    std::ofstream coef("Rcs/slab_cells.csv");
    coef<<"cell,segment,Ne_m3,nu_Hz,Ex_ca,Ex_cb,Ex_cc,Ex_A,Ex_B,Ex_C,Ez_ca,Ez_cb,Ez_cc,Ez_A,Ez_B,Ez_C\n"<<std::setprecision(17);
    for(int a=0;a<Profile::width;++a){
        coef<<a+1<<","<<profile.row[a]<<","<<profile.ne[a]<<","<<profile.hz[a];
        for(int b=0;b<2;++b){
            const auto L=check3[1+a+b*150];
            coef<<","<<L.ca<<","<<L.cb<<","<<L.cc<<","<<L.a<<","<<L.b<<","<<L.c;
        }
        coef<<"\n";
    }
    coef.close(); if(!coef)return 27;
    std::ofstream lineout("Rcs/yee_z.csv");
    lineout<<"component,k_1based,marker,ne_m3,nu_rads,active_xy_points\n"<<std::setprecision(17);
    auto map_grid=[&](const char* name, int* marker, int nx,int ny,int nz,MaterialIndices& U,
        int*& ui,int*& uj,int*& uk,unsigned char*& ids,double*& ph,
        const std::vector<double>* omega, const std::vector<double>* collision) {
        const bool electric=omega!=nullptr;
        const bool longitudinal=electric && name[1]=='z';
        const int oz=longitudinal?0:-1;
        std::vector<unsigned char> tags(electric && !vacuum ? size_t(nx)*ny*nz : 0,0);
        std::vector<int> counts(nz,0);
        int np=0;
        for(int i=0;i<nx;++i) for(int j=0;j<ny;++j) for(int p=0;p<nz;++p) {
            int q=(i*ny+j)*nz+p;
            int m=marker[q];
            bool bulk=(i>=PAD && i<nx-PAD && j>=PAD && j<ny-PAD && p>=PAD && p<nz-PAD);
            if(bulk!=(m==Vnum||m==Pnum) || (m!=0&&m!=Vnum&&m!=Pnum&&m!=Unum)) {
                std::cerr<<"Unexpected mask "<<name<<" "<<i<<","<<j<<","<<p<<std::endl; exit(14);
            }
            if(m==Unum){U.i_idx.push_back(i);U.j_idx.push_back(j);U.k_idx.push_back(p);}
            if(m==Pnum) {
                ++np; ++counts[p];
                if(vacuum) exit(15);
                if(electric) {
                    int a=Profile::at_material_z(2*(p+1)+oz-obj_model_start);
                    double wp=coeff*std::sqrt(profile.ne[a]);
                    if(std::fabs((*omega)[q]/wp-1.0)>1e-12 || (*collision)[q]!=profile.hz[a]*2.0*pi)exit(16);
                    tags[q]=static_cast<unsigned char>(1+a);
                }
            }
        }
        U.count=int(U.i_idx.size());
        size_t sz=U.count*sizeof(int);
        CHECK_CUDA_ERROR(cudaMalloc(&ui,sz)); CHECK_CUDA_ERROR(cudaMalloc(&uj,sz)); CHECK_CUDA_ERROR(cudaMalloc(&uk,sz));
        CHECK_CUDA_ERROR(cudaMemcpy(ui,U.i_idx.data(),sz,cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(uj,U.j_idx.data(),sz,cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(uk,U.k_idx.data(),sz,cudaMemcpyHostToDevice));
        std::cout<<name<<" UPML="<<U.count<<" plasma="<<np<<std::endl;
        if(!electric)return;
        for(int p=0;p<nz;++p) {
            int q=(166*ny+166)*nz+p;
            double wp=(*omega)[q];
            lineout<<name<<","<<p+1<<","<<marker[q]<<","<<(marker[q]==Pnum?(wp/coeff)*(wp/coeff):0.0)
                 <<","<<(marker[q]==Pnum?(*collision)[q]:0.0)<<","<<counts[p]<<"\n";
        }
        if(!vacuum){
            CHECK_CUDA_ERROR(cudaMalloc(&ids,tags.size()));
            CHECK_CUDA_ERROR(cudaMemcpy(ids,tags.data(),tags.size(),cudaMemcpyHostToDevice));
            CHECK_CUDA_ERROR(cudaMalloc(&ph,tags.size()*sizeof(double)));
            CHECK_CUDA_ERROR(cudaMemset(ph,0,tags.size()*sizeof(double)));
        }
    };
    unsigned char *tx=nullptr,*ty=nullptr,*tz=nullptr,*noneId=nullptr;
    double *px=nullptr,*py=nullptr,*pz=nullptr,*nonePh=nullptr;
    MaterialIndices U_ex;
    int *d_Ui_ex,*d_Uj_ex,*d_Uk_ex;
    map_grid("ex",obj_ex,ie_tot,jh_tot,kh_tot,U_ex,d_Ui_ex,d_Uj_ex,d_Uk_ex,tx,px,&wp_ex1,&v_ex);
    MaterialIndices U_ey;
    int *d_Ui_ey,*d_Uj_ey,*d_Uk_ey;
    map_grid("ey",obj_ey,ih_tot,je_tot,kh_tot,U_ey,d_Ui_ey,d_Uj_ey,d_Uk_ey,ty,py,&wp_ey1,&v_ey);
    MaterialIndices U_ez;
    int *d_Ui_ez,*d_Uj_ez,*d_Uk_ez;
    map_grid("ez",obj_ez,ih_tot,jh_tot,ke_tot,U_ez,d_Ui_ez,d_Uj_ez,d_Uk_ez,tz,pz,&wp_ez1,&v_ez);
    MaterialIndices U_hx;
    int *d_Ui_hx,*d_Uj_hx,*d_Uk_hx;
    map_grid("hx",obj_hx,ih_tot,je_tot,ke_tot,U_hx,d_Ui_hx,d_Uj_hx,d_Uk_hx,noneId,nonePh,nullptr,nullptr);
    MaterialIndices U_hy;
    int *d_Ui_hy,*d_Uj_hy,*d_Uk_hy;
    map_grid("hy",obj_hy,ie_tot,jh_tot,ke_tot,U_hy,d_Ui_hy,d_Uj_hy,d_Uk_hy,noneId,nonePh,nullptr,nullptr);
    MaterialIndices U_hz;
    int *d_Ui_hz,*d_Uj_hz,*d_Uk_hz;
    map_grid("hz",obj_hz,ie_tot,je_tot,kh_tot,U_hz,d_Ui_hz,d_Uj_hz,d_Uk_hz,noneId,nonePh,nullptr,nullptr);
    lineout.close();
    if(!lineout) return 17;
    std::ofstream geom("Rcs/geometry.txt");
    geom<<std::setprecision(17)<<"dt "<<dt<<"\ndl "<<dl<<"\nd2_ny "<<d2_ny<<"\nd2_nz "<<d2_nz
        <<"\nZ0 "<<Z0<<"\nX0 "<<X0<<"\nY0 "<<Y0<<"\ni0 "<<i0<<"\nia "<<ia<<"\nj0 "<<j0<<"\njb "<<jb
        <<"\nk0 "<<k0<<"\nkc "<<kc<<"\nupml "<<upml<<"\nie_tot "<<ie_tot<<"\nd2_left "<<d2_tf_sf_boundary_j_left
        <<"\nd2_right "<<d2_tf_sf_boundary_j_right<<"\nd2_bot "<<d2_tf_sf_boundary_k_bottom
        <<"\nd2_top "<<d2_tf_sf_boundary_k_top<<"\nd2_Ne0 "<<d2_Ne0<<"\nd2_wp "<<d2_wp
        <<"\nprofile_cells "<<Profile::width<<"\nd2_source_k "<<d2_source_k<<"\n";
    geom.close(); if(!geom)return 18;
    const dim3 bulkBlock(32,4,2),bulkGrid((END_N-PAD+31)/32,(END_N-PAD+3)/4,(END_N-PAD+1)/2);


    CUDA_CALL(cudaMemcpyToSymbol(i0_D, &i0, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(ia_D, &ia, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(j0_D, &j0, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(jb_D, &jb, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(k0_D, &k0, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(kc_D, &kc, sizeof(int)));
    //  CUDA_CALL(cudaMemcpyToSymbol(ih_tot1D_D, &ih_tot1D, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(ce_D, &ce, sizeof(double)));
    CUDA_CALL(cudaMemcpyToSymbol(ch_D, &ch, sizeof(double)));
    CUDA_CALL(cudaMemcpyToSymbol(hxNx, &hxNx_h, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(hxNy, &hxNy_h, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(hxNz, &hxNz_h, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(hyNx, &hyNx_h, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(hyNy, &hyNy_h, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(hyNz, &hyNz_h, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(hzNx, &hzNx_h, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(hzNy, &hzNy_h, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(hzNz, &hzNz_h, sizeof(int)));

    CUDA_CALL(cudaMemcpyToSymbol(exNx, &exNx_h, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(exNy, &exNy_h, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(exNz, &exNz_h, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(eyNx, &eyNx_h, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(eyNy, &eyNy_h, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(eyNz, &eyNz_h, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(ezNx, &ezNx_h, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(ezNy, &ezNy_h, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(ezNz, &ezNz_h, sizeof(int)));

    CUDA_CALL(cudaMemcpyToSymbol(iout0_D, &iout0, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(iouta_D, &iouta, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(jout0_D, &jout0, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(joutb_D, &joutb, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(kout0_D, &kout0, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(koutc_D, &koutc, sizeof(int)));
    CUDA_CALL(cudaMemcpyToSymbol(f1_D, &f1, sizeof(double)));
    CUDA_CALL(cudaMemcpyToSymbol(dt_D, &dt, sizeof(double)));


    cuDoubleComplex* einIR = NULL;
    CHECK_CUDA_ERROR(cudaMalloc((void**)&einIR, 2 * sizeof(cuDoubleComplex)));
    CHECK_CUDA_ERROR(cudaMemset(einIR, 0, 2 * sizeof(cuDoubleComplex)));

    int threads = 256;
    auto blocksForCount = [threads](int count) {
        return count > 0 ? (count + threads - 1) / threads : 1;
    };
    int d2_max_count = static_cast<int>(d2_Ex_count);
    if (static_cast<int>(d2_Ey_count) > d2_max_count) d2_max_count = static_cast<int>(d2_Ey_count);
    if (static_cast<int>(d2_Ez_count) > d2_max_count) d2_max_count = static_cast<int>(d2_Ez_count);
    if (static_cast<int>(d2_Hx_count) > d2_max_count) d2_max_count = static_cast<int>(d2_Hx_count);
    if (static_cast<int>(d2_Hy_count) > d2_max_count) d2_max_count = static_cast<int>(d2_Hy_count);
    if (static_cast<int>(d2_Hz_count) > d2_max_count) d2_max_count = static_cast<int>(d2_Hz_count);
    dim3 gridD2((d2_max_count + threads - 1) / threads);
    dim3 gridD2Source((d2_tf_sf_boundary_j_right - d2_tf_sf_boundary_j_left + 1 + threads - 1) / threads);

    dim3 gridD2SFTF_x1((sftf_x1_count + threads - 1) / threads);
    dim3 gridD2SFTF_x2((sftf_x2_count + threads - 1) / threads);
    dim3 gridD2SFTF_y1((sftf_y1_count + threads - 1) / threads);
    dim3 gridD2SFTF_y2((sftf_y2_count + threads - 1) / threads);
    dim3 gridD2SFTF_z1((sftf_z1_count + threads - 1) / threads);
    dim3 gridD2SFTF_z2((sftf_z2_count + threads - 1) / threads);

    dim3 blocksexU(blocksForCount(U_ex.count));
    dim3 blockseyU(blocksForCount(U_ey.count));
    dim3 blocksezU(blocksForCount(U_ez.count));
    dim3 blockshxU(blocksForCount(U_hx.count));
    dim3 blockshyU(blocksForCount(U_hy.count));
    dim3 blockshzU(blocksForCount(U_hz.count));

    dim3 blockSFTF_y1(1, kc - k0 + 1);
    dim3 gridSFTF_y1(ia - i0, 1);
    dim3 blockSFTF_z1(1, jb - j0 + 1);
    dim3 gridSFTF_z1(ia - i0, 1);

    dim3 blockSFTF_x1(1, kc - k0 + 1);
    dim3 gridSFTF_x1(jb - j0, 1);
    dim3 blockSFTF_z2(1, jb - j0);
    dim3 gridSFTF_z2(ia - i0 + 1, 1);

    dim3 blockSFTF_x2(1, kc - k0);
    dim3 gridSFTF_x2(jb - j0 + 1, 1);
    dim3 blockSFTF_y2(1, kc - k0);
    dim3 gridSFTF_y2(ia - i0 + 1, 1);



    dim3 blockSFTFH_y2(1, kc - k0);
    dim3 gridSFTFH_y2(ia - i0 + 1, 1);
    dim3 blockSFTFH_z2(1, jb - j0);
    dim3 gridSFTFH_z2(ia - i0 + 1, 1);

    dim3 blockSFTFH_x2(1, kc - k0);
    dim3 gridSFTFH_x2(jb - j0 + 1, 1);
    dim3 blockSFTFH_z1(1, jb - j0 + 1);
    dim3 gridSFTFH_z1(ia - i0, 1);

    dim3 blockSFTFH_x1(1, kc - k0 + 1);
    dim3 gridSFTFH_x1(jb - j0, 1);
    dim3 blockSFTFH_y1(1, kc - k0 + 1);
    dim3 gridSFTFH_y1(ia - i0, 1);





    const int probe_stride = 40;
    double* d_probe = NULL;
    CUDA_CALL(cudaMalloc((void**)&d_probe, static_cast<size_t>(tmax) * probe_stride * sizeof(double)));
    CUDA_CALL(cudaMemset(d_probe, 0, static_cast<size_t>(tmax) * probe_stride * sizeof(double)));

    double* d2_trace = NULL;
    if (d2_trace_steps > 0) {
        const size_t trace_count = static_cast<size_t>(d2_trace_steps) *
            D2_TRACE_STAGE_COUNT * D2_TRACE_STRIDE;
        CUDA_CALL(cudaMalloc((void**)&d2_trace, trace_count * sizeof(double)));
        CUDA_CALL(cudaMemset(d2_trace, 0, trace_count * sizeof(double)));
    }

    auto recordD2Trace = [&](int t, int stage) {
        if (d2_trace_steps <= 0 || t >= d2_trace_steps) return;
        record_d2_trace_kernel << <1, 1 >> > (
            d2_trace, t, stage,
            d2_Ex, d2_Ey, d2_Ez,
            d2_Hx, d2_Hy, d2_Hz,
            d2_aux, d2_aux_cfg, d2_ny, d2_nz);
        CUDA_CALL(cudaGetLastError());
    };

    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    printGpuMemoryUsage("Before stepping");
    double *aligned=nullptr;
    CHECK_CUDA_ERROR(cudaMalloc(&aligned,2*tmax*sizeof(double)));
    std::ofstream raw("Rcs/checkpoints.f64",std::ios::binary);
    std::vector<double> segment(1000*probe_stride);
    int saved=0;
    const auto time0=SteadyClock::now();
    std::cout<<"READY tmax="<<tmax<<std::endl;

    for (int t = 0; t < tmax; t++) {







        d2_store_old_e_kernel << <gridD2, threads >> > (
            d2_Ex, d2_Ey, d2_Ez,
            d2_Ex_old, d2_Ey_old, d2_Ez_old,
            static_cast<int>(d2_Ex_count), static_cast<int>(d2_Ey_count), static_cast<int>(d2_Ez_count));
        CUDA_CALL(cudaGetLastError());
        recordD2Trace(t, 0);

        d2_aux_before_e_kernel << <1, 1 >> > (d2_aux, d2_cpml, d2_aux_cfg);
        CUDA_CALL(cudaGetLastError());
        recordD2Trace(t, 1);

        d2_update_e_kernel << <gridD2, threads >> > (
            d2_Ex, d2_Ey, d2_Ez,
            d2_Jx, d2_Jy, d2_Jz,
            d2_Hx, d2_Hy, d2_Hz,
            d2_ny, d2_nz,
            d2_plasma_layer_js - 1, d2_plasma_layer_je - 1,
            d2_plasma_layer_ks - 1, d2_plasma_layer_ke - 1,
            d2_upml_yn, d2_upml_yp, d2_upml_zn, d2_upml_zp,
            d2_Cexhy, d2_Cexhz, d2_Ceyhx, d2_Cezhx,
            d2_Cexjx, d2_Ceyjy, d2_Cezjz);
        CUDA_CALL(cudaGetLastError());
        recordD2Trace(t, 2);

        d2_cpml_e_kernel << <gridD2, threads >> > (
            d2_Ex, d2_Ey, d2_Ez,
            d2_Hx, d2_Hy, d2_Hz,
            d2_cpml, d2_ny, d2_nz,
            d2_Cexhy, d2_Cexhz, d2_Ceyhx, d2_Cezhx,
            d2_dy, d2_dz);
        CUDA_CALL(cudaGetLastError());
        recordD2Trace(t, 3);

        d2_aux_after_e_kernel << <1, 1 >> > (
            d2_aux, d2_cpml, d2_aux_cfg,
            d2_Ex, d2_Ey, d2_Ez, einIR,
            t, d2_PW_flag, d2_dt, d2_f0, d2_fmax, d2_source_amp);
        CUDA_CALL(cudaGetLastError());
        recordD2Trace(t, 4);

        d2_update_h_kernel << <gridD2, threads >> > (
            d2_Hx, d2_Hy, d2_Hz,
            d2_Ex, d2_Ey, d2_Ez,
            d2_ny, d2_nz,
            d2_Chxey, d2_Chxez, d2_Chyex, d2_Chzex);
        CUDA_CALL(cudaGetLastError());
        recordD2Trace(t, 5);

        d2_cpml_h_kernel << <gridD2, threads >> > (
            d2_Hx, d2_Hy, d2_Hz,
            d2_Ex, d2_Ey, d2_Ez,
            d2_cpml, d2_ny, d2_nz,
            d2_Chxey, d2_Chxez, d2_Chyex, d2_Chzex,
            d2_dy, d2_dz);
        CUDA_CALL(cudaGetLastError());
        recordD2Trace(t, 6);

        d2_aux_after_h_kernel << <1, 1 >> > (d2_aux, d2_aux_cfg, d2_Hx, d2_Hy, d2_Hz);
        CUDA_CALL(cudaGetLastError());
        recordD2Trace(t, 7);

        if (d2_only_enabled) {
            record_matlab_probe_kernel << <1, 1 >> > (
                d_probe, t,
                d2_Ex, d2_Ey, d2_Ez,
                d2_Hx, d2_Hy, d2_Hz,
                Ex, Ey, Ez, Hx, Hy, Hz,
                d2_ny, d2_nz,
                ie_tot, je_tot, ke_tot, ih_tot, jh_tot, kh_tot,
                d3_probe_i, d3_probe_j, d3_probe_k_before, d3_probe_k_after,
                d3_probe_k_in1, d3_probe_k_in2, d3_probe_k1, d3_probe_k2);
            CUDA_CALL(cudaGetLastError());

            if ((t + 1) % 1000 == 0 || (t + 1) == tmax) {
                cout << "Time step " << (t + 1) << "/" << tmax << endl;
            }
            continue;
        }

        d2_fill_sftf_e_kernel << <gridD2SFTF_x1, threads >> > (0, eyi0, d2_Ex_old, d2_Ey_old, d2_Ez_old, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te);
        d2_fill_sftf_e_kernel << <gridD2SFTF_x1, threads >> > (1, eyia, d2_Ex_old, d2_Ey_old, d2_Ez_old, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te);
        d2_fill_sftf_e_kernel << <gridD2SFTF_y1, threads >> > (2, exj0, d2_Ex_old, d2_Ey_old, d2_Ez_old, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te);
        d2_fill_sftf_e_kernel << <gridD2SFTF_y1, threads >> > (3, exjb, d2_Ex_old, d2_Ey_old, d2_Ez_old, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te);
        d2_fill_sftf_e_kernel << <gridD2SFTF_z1, threads >> > (4, exk0, d2_Ex_old, d2_Ey_old, d2_Ez_old, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te);
        d2_fill_sftf_e_kernel << <gridD2SFTF_z1, threads >> > (5, exkc, d2_Ex_old, d2_Ey_old, d2_Ez_old, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te);
        d2_fill_sftf_e_kernel << <gridD2SFTF_z2, threads >> > (6, eyk0, d2_Ex_old, d2_Ey_old, d2_Ez_old, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te);
        d2_fill_sftf_e_kernel << <gridD2SFTF_z2, threads >> > (7, eykc, d2_Ex_old, d2_Ey_old, d2_Ez_old, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te);
        d2_fill_sftf_e_kernel << <gridD2SFTF_x2, threads >> > (8, ezi0, d2_Ex_old, d2_Ey_old, d2_Ez_old, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te);
        d2_fill_sftf_e_kernel << <gridD2SFTF_x2, threads >> > (9, ezia, d2_Ex_old, d2_Ey_old, d2_Ez_old, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te);
        d2_fill_sftf_e_kernel << <gridD2SFTF_y2, threads >> > (10, ezj0, d2_Ex_old, d2_Ey_old, d2_Ez_old, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te);
        d2_fill_sftf_e_kernel << <gridD2SFTF_y2, threads >> > (11, ezjb, d2_Ex_old, d2_Ey_old, d2_Ez_old, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te);

        d2_fill_sftf_h_kernel << <gridD2SFTF_x1, threads >> > (0, hzi0, d2_Hx, d2_Hy, d2_Hz, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te, sign_TE_Hx);
        d2_fill_sftf_h_kernel << <gridD2SFTF_x1, threads >> > (1, hzia, d2_Hx, d2_Hy, d2_Hz, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te, sign_TE_Hx);
        d2_fill_sftf_h_kernel << <gridD2SFTF_y1, threads >> > (2, hzj0, d2_Hx, d2_Hy, d2_Hz, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te, sign_TE_Hx);
        d2_fill_sftf_h_kernel << <gridD2SFTF_y1, threads >> > (3, hzjb, d2_Hx, d2_Hy, d2_Hz, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te, sign_TE_Hx);
        d2_fill_sftf_h_kernel << <gridD2SFTF_x2, threads >> > (4, hyi0, d2_Hx, d2_Hy, d2_Hz, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te, sign_TE_Hx);
        d2_fill_sftf_h_kernel << <gridD2SFTF_x2, threads >> > (5, hyia, d2_Hx, d2_Hy, d2_Hz, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te, sign_TE_Hx);
        d2_fill_sftf_h_kernel << <gridD2SFTF_y2, threads >> > (6, hxj0, d2_Hx, d2_Hy, d2_Hz, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te, sign_TE_Hx);
        d2_fill_sftf_h_kernel << <gridD2SFTF_y2, threads >> > (7, hxjb, d2_Hx, d2_Hy, d2_Hz, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te, sign_TE_Hx);
        d2_fill_sftf_h_kernel << <gridD2SFTF_z1, threads >> > (8, hyk0, d2_Hx, d2_Hy, d2_Hz, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te, sign_TE_Hx);
        d2_fill_sftf_h_kernel << <gridD2SFTF_z1, threads >> > (9, hykc, d2_Hx, d2_Hy, d2_Hz, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te, sign_TE_Hx);
        d2_fill_sftf_h_kernel << <gridD2SFTF_z2, threads >> > (10, hxk0, d2_Hx, d2_Hy, d2_Hz, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te, sign_TE_Hx);
        d2_fill_sftf_h_kernel << <gridD2SFTF_z2, threads >> > (11, hxkc, d2_Hx, d2_Hy, d2_Hz, d2_ny, d2_nz, X0, Y0, Z0, phi, w_tm, w_te, sign_TE_Hx);
        CUDA_CALL(cudaGetLastError());

        // 计算bx, hx
//// 首先计算边界bx
       //
        update_hx_pml_kernel << <blockshxU, threads >> > (
            bx, Hx, Ez, Ey,
            d_D1hx, d_D2hx, d_D3hx, d_D4hx, d_D5hx, d_D6hx,
            d_Ui_hx, d_Uj_hx, d_Uk_hx,
            U_hx.count,
            ih_tot, je_tot, ke_tot, jh_tot, kh_tot);

        update_hy_pml_kernel << <blockshyU, threads >> > (
            by, Hy,
            Ex, Ez,
            d_D1hy, d_D2hy, d_D3hy, d_D4hy, d_D5hy, d_D6hy,
            d_Ui_hy, d_Uj_hy, d_Uk_hy,
            U_hy.count,
            je_tot, jh_tot, ke_tot, kh_tot);

        update_hz_pml_kernel << <blockshzU, threads >> > (
            bz, Hz,
            Ey, Ex,
            d_D1hz, d_D2hz, d_D3hz, d_D4hz, d_D5hz, d_D6hz,
            d_Ui_hz, d_Uj_hz, d_Uk_hz,
            U_hz.count,
            je_tot, jh_tot, ke_tot, kh_tot);
        slab_h<<<bulkGrid,bulkBlock>>>(Hx,Hy,Hz,Ex,Ey,Ez,ch);
        CHECK_CUDA_ERROR(cudaGetLastError());

        kernalSFTF_H_x1 << <gridSFTFH_x1, blockSFTFH_x1, 0 >> > (Hz, eyi0, eyia);
        CUDA_CALL(cudaGetLastError());

        kernalSFTF_H_x2 << <gridSFTFH_x2, blockSFTFH_x2, 0 >> > (Hy, ezi0, ezia);
        CUDA_CALL(cudaGetLastError());

        kernalSFTF_H_y1 << <gridSFTFH_y1, blockSFTFH_y1, 0 >> > (Hz, exj0, exjb);
        CUDA_CALL(cudaGetLastError());

        kernalSFTF_H_y2 << <gridSFTFH_y2, blockSFTFH_y2, 0 >> > (Hx, ezj0, ezjb);
        CUDA_CALL(cudaGetLastError());

        kernalSFTF_H_z1 << <gridSFTFH_z1, blockSFTFH_z1, 0 >> > (Hy, exk0, exkc);
        CUDA_CALL(cudaGetLastError());

        kernalSFTF_H_z2 << <gridSFTFH_z2, blockSFTFH_z2, 0 >> > (Hx, eyk0, eykc);
        CUDA_CALL(cudaGetLastError());












        update_ex_pml_kernel << <blocksexU, threads >> > (
            dx, Ex,
            Hz, Hy,
            d_C1ex, d_C2ex, d_C3ex, d_C4ex, d_C5ex, d_C6ex,
            d_Ui_ex, d_Uj_ex, d_Uk_ex,
            U_ex.count,
            je_tot, jh_tot, ke_tot, kh_tot);

        update_ey_pml_kernel << <blockseyU, threads >> > (
            dy, Ey,
            Hx, Hz,
            d_C1ey, d_C2ey, d_C3ey, d_C4ey, d_C5ey, d_C6ey,
            d_Ui_ey, d_Uj_ey, d_Uk_ey,
            U_ey.count,
            je_tot, ke_tot, kh_tot);

        update_ez_pml_kernel << <blocksezU, threads >> > (
            dz, Ez,
            Hy, Hx,
            d_C1ez, d_C2ez, d_C3ez, d_C4ez, d_C5ez, d_C6ez,
            d_Ui_ez, d_Uj_ez, d_Uk_ez,
            U_ez.count,
            je_tot, jh_tot, ke_tot);
        if (vacuum)
            slab_e<true><<<bulkGrid,bulkBlock>>>(Ex,Ey,Ez,Hx,Hy,Hz,px,py,pz,tx,ty,tz,ce);
        else
            slab_e<false><<<bulkGrid,bulkBlock>>>(Ex,Ey,Ez,Hx,Hy,Hz,px,py,pz,tx,ty,tz,ce);
        CHECK_CUDA_ERROR(cudaGetLastError());
        kernalSFTF_E_x1 << <gridSFTF_x1, blockSFTF_x1, 0 >> > (Ey, hzi0, hzia);
        CUDA_CALL(cudaGetLastError());

        kernalSFTF_E_x2 << <gridSFTF_x2, blockSFTF_x2, 0 >> > (Ez, hyi0, hyia);
        CUDA_CALL(cudaGetLastError());

        kernalSFTF_E_y1 << <gridSFTF_y1, blockSFTF_y1, 0 >> > (Ex, hzj0, hzjb);
        CUDA_CALL(cudaGetLastError());

        kernalSFTF_E_y2 << <gridSFTF_y2, blockSFTF_y2, 0 >> > (Ez, hxj0, hxjb);
        CUDA_CALL(cudaGetLastError());

        kernalSFTF_E_z1 << <gridSFTF_z1, blockSFTF_z1, 0 >> > (Ex, hyk0, hykc);
        CUDA_CALL(cudaGetLastError());

        kernalSFTF_E_z2 << <gridSFTF_z2, blockSFTF_z2, 0 >> > (Ey, hxk0, hxkc);
        CUDA_CALL(cudaGetLastError());



        record_matlab_probe_kernel << <1, 1 >> > (
            d_probe, t,
            d2_Ex, d2_Ey, d2_Ez,
            d2_Hx, d2_Hy, d2_Hz,
            Ex, Ey, Ez, Hx, Hy, Hz,
            d2_ny, d2_nz,
            ie_tot, je_tot, ke_tot, ih_tot, jh_tot, kh_tot,
            d3_probe_i, d3_probe_j, d3_probe_k_before, d3_probe_k_after,
            d3_probe_k_in1, d3_probe_k_in2, d3_probe_k1, d3_probe_k2);
        CUDA_CALL(cudaGetLastError());
        aligned_ey<<<1,1>>>(aligned,t,d2_Ey,d2_nz);
        CUDA_CALL(cudaGetLastError());

        if ((t + 1)%1000==0 || t+1==tmax || t+1==100) {
            size_t n=(t+1-saved)*probe_stride;
            CHECK_CUDA_ERROR(cudaMemcpy(segment.data(),d_probe+saved*probe_stride,n*sizeof(double),cudaMemcpyDeviceToHost));
            for(size_t q=0;q<n;++q) if(!std::isfinite(segment[q])){std::cerr<<"Nonfinite probe at step "<<saved+1+q/probe_stride<<std::endl;return 20;}
            raw.write((const char*)segment.data(),n*sizeof(double));raw.flush(); if(!raw)return 21;
            saved=t+1;
            std::cout<<"Time step "<<saved<<"/"<<tmax<<" elapsed_s="<<elapsedSeconds(time0,SteadyClock::now())<<std::endl;
        }
    }
    raw.close();
    std::vector<double> aligned_cpu(2*tmax);
    CHECK_CUDA_ERROR(cudaMemcpy(aligned_cpu.data(),aligned,2*tmax*sizeof(double),cudaMemcpyDeviceToHost));
    CHECK_CUDA_ERROR(cudaFree(aligned));
    for(double a:aligned_cpu)if(!std::isfinite(a))return 28;
    std::ofstream ao("Rcs/aligned_BA.f64",std::ios::binary);
    ao.write((const char*)aligned_cpu.data(),2*tmax*sizeof(double));ao.close(); if(!ao)return 29;
    printGpuMemoryUsage("After stepping");

    std::vector<double> probe_h(static_cast<size_t>(tmax) * probe_stride);
    CUDA_CALL(cudaMemcpy(probe_h.data(), d_probe,
        static_cast<size_t>(tmax) * probe_stride * sizeof(double), cudaMemcpyDeviceToHost));
    auto clamp_host = [](int v, int lo, int hi) {
        return v < lo ? lo : (v > hi ? hi : v);
    };
    const int d3_probe_i_actual = clamp_host(d3_probe_i, 0, ih_tot - 1);
    const int d3_probe_j_actual = clamp_host(d3_probe_j, 0, je_tot - 1);
    const int d3_probe_k_before_actual = clamp_host(d3_probe_k_before, 0, kh_tot - 1);
    const int d3_probe_k_after_actual = clamp_host(d3_probe_k_after, 0, kh_tot - 1);
    const int d3_probe_k_in1_actual = clamp_host(d3_probe_k_in1, 0, kh_tot - 1);
    const int d3_probe_k_in2_actual = clamp_host(d3_probe_k_in2, 0, kh_tot - 1);
    const int d3_probe_k1_actual = clamp_host(d3_probe_k1, 0, kh_tot - 1);
    const int d3_probe_k2_actual = clamp_host(d3_probe_k2, 0, kh_tot - 1);
    std::ofstream probeFile("Rcs/probe_data.txt");
    if (probeFile.is_open()) {
        probeFile << std::setprecision(20);
        probeFile << "# MATLAB 2D E probes are 1-based: Ex(231,121), Ex(231,371), Ez(230,120), Ez(230,370), Ey(231,121), Ey(231,371)\n";
        probeFile << "# MATLAB 2D H probes are 1-based: Hx(231,121), Hx(231,371), Hz(230,120), Hz(230,370), Hy(231,121), Hy(231,371)\n";
        probeFile << "# 3D probes use MATLAB fullpol_probe locations. zero_based_i_j_k_before_k_after_k_in1_k_in2_k1_k2="
            << d3_probe_i_actual << " " << d3_probe_j_actual << " "
            << d3_probe_k_before_actual << " " << d3_probe_k_after_actual << " "
            << d3_probe_k_in1_actual << " " << d3_probe_k_in2_actual << " "
            << d3_probe_k1_actual << " " << d3_probe_k2_actual << "\n";
        probeFile << "# one_based_i_j_k_before_k_after_k_in1_k_in2_k1_k2="
            << d3_probe_i_actual + 1 << " " << d3_probe_j_actual + 1 << " "
            << d3_probe_k_before_actual + 1 << " " << d3_probe_k_after_actual + 1 << " "
            << d3_probe_k_in1_actual + 1 << " " << d3_probe_k_in2_actual + 1 << " "
            << d3_probe_k1_actual + 1 << " " << d3_probe_k2_actual + 1 << "\n";
        probeFile << "t d2_Ex_231_121 d2_Ex_231_371 d2_Ez_230_120 d2_Ez_230_370 d2_Ey_231_121 d2_Ey_231_371 "
            << "d2_Hx_231_121 d2_Hx_231_371 d2_Hz_230_120 d2_Hz_230_370 d2_Hy_231_121 d2_Hy_231_371 "
            << "d3_before_ex d3_before_ey d3_before_ez d3_before_hx d3_before_hy d3_before_hz "
            << "d3_after_ex d3_after_ey d3_after_ez d3_after_hx d3_after_hy d3_after_hz "
            << "d3_in1_ex d3_in1_ey d3_in1_ez d3_in1_hx d3_in1_hy d3_in1_hz "
            << "d3_in2_ex d3_in2_ey d3_in2_ez d3_in2_hx d3_in2_hy d3_in2_hz "
            << "d3_k1_ez d3_k2_ez d3_k1_ey d3_k2_ey\n";
        for (int t = 0; t < tmax; ++t) {
            probeFile << t + 1;
            const double* row = probe_h.data() + static_cast<size_t>(t) * probe_stride;
            for (int n = 0; n < probe_stride; ++n) {
                probeFile << " " << row[n];
            }
            probeFile << "\n";
        }
        probeFile.close();
        if(!probeFile) return 23;
    } else return 22;
    printDurationLine("Wall time",elapsedSeconds(totalStart,SteadyClock::now()));
    return 0;
}
