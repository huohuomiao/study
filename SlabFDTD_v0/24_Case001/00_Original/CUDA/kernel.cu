#ifndef CUDA_CALL
#define CUDA_CALL(x) {const cudaError_t a=(x); if(a!=cudaSuccess){printf("\nCUDA Error: %s (error_num = %d) \n",cudaGetErrorString(a), a);cudaDeviceReset(); assert(0);}}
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

int main() {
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
    const double d2_Ne0 = 3e19;
    const double d2_plasma_density_scale_2 = 0.1;
    const double d2_plasma_density_scale_3 = 0.01;
    const int d2_plasma_layer_edges_in_tf[4] = { 101, 151, 201, 251 };
    const double d2_v = 2e9 * 2.0 * pi;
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

    double* Ne = NULL;
    Ne = (double*)malloc(filenum * sizeof(double));
    double* Ve = NULL;
    Ve = (double*)malloc(filenum * sizeof(double));
    double* obj0 = NULL;
    obj0 = (double*)malloc(filenum * sizeof(double));
    if (Ne == NULL || Ve == NULL || obj0 == NULL) {
        std::cerr << "Failed to allocate model arrays." << std::endl;
        return EXIT_FAILURE;
    }

    const auto modelLoadStart = SteadyClock::now();
    if (!loadModelArrayWithCache("model_plasma/8/Model_ne.txt", "model_plasma/8/Model_ne.bin",
        Ne, filenum, "Model_ne") ||
        !loadModelArrayWithCache("model_plasma/8/Model_ve.txt", "model_plasma/8/Model_ve.bin",
            Ve, filenum, "Model_ve") ||
        !loadModelArrayWithCache("model_plasma/8/Model_obj.txt", "model_plasma/8/Model_obj.bin",
            obj0, filenum, "Model_obj")) {
        return EXIT_FAILURE;
    }
    printDurationLine("Model loading total time", elapsedSeconds(modelLoadStart, SteadyClock::now()));

    CHECK_CUDA_ERROR(cudaFree(0));
    /*
    printGpuMemoryUsage("CUDA上下文初始化后");

    */
    printGpuMemoryUsage("CUDA context initialized");
    const auto computeStart = SteadyClock::now();




    double f0 = d2_f0;
    double epsr_m = 1;
    double sig_m = 9e30;
    double Ne0 = d2_Ne0;
    double Ne2 = d2_Ne0;
    double v = d2_v;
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
    const int d3_model_plasma_k_start = 150;
    const int d3_model_layer2_k_start = d3_model_plasma_k_start +
        2 * (d2_plasma_layer_edges_in_tf[1] - d2_plasma_layer_edges_in_tf[0]) + 1;
    const int d3_model_layer3_k_start = d3_model_plasma_k_start +
        2 * (d2_plasma_layer_edges_in_tf[2] - d2_plasma_layer_edges_in_tf[0]) + 1;
    const int d3_model_plasma_k_end = 451;
    size_t d3_layer_point_count[3] = { 0, 0, 0 };
    for (int idx = 0; idx < filenum; ++idx) {
        if (static_cast<int>(std::lround(obj0[idx])) == Pnum) {
            const int model_k = idx % file_n_dz;
            const int layer = model_k < d3_model_layer2_k_start ? 0 :
                (model_k < d3_model_layer3_k_start ? 1 : 2);
            const double density_scale = layer == 0 ? 1.0 :
                (layer == 1 ? d2_plasma_density_scale_2 : d2_plasma_density_scale_3);
            Ne[idx] = d2_Ne0 * density_scale;
            Ve[idx] = d2_v;
            ++d3_layer_point_count[layer];
        }
    }
    std::cout << "3D plasma layers (model k, zero-based): "
        << d3_model_plasma_k_start << ":" << d3_model_layer2_k_start - 1 << " Ne=" << d2_Ne0
        << ", " << d3_model_layer2_k_start << ":" << d3_model_layer3_k_start - 1
        << " Ne=" << d2_Ne0 * d2_plasma_density_scale_2
        << ", " << d3_model_layer3_k_start << ":" << d3_model_plasma_k_end
        << " Ne=" << d2_Ne0 * d2_plasma_density_scale_3 << std::endl;
    std::cout << "3D plasma point counts: "
        << d3_layer_point_count[0] << ", "
        << d3_layer_point_count[1] << ", "
        << d3_layer_point_count[2] << std::endl;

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

    const int tmax_default = 100000;
    const int tmax_override = readEnvInt("ZHENGFANGXIN_TMAX_OVERRIDE", tmax_default);
    const int tmax = tmax_override < tmax_default ? tmax_override : tmax_default;
    const bool d2_only_enabled = readEnvFlag("ZHENGFANGXIN_D2_ONLY", false);
    const bool d2_trace_enabled = readEnvFlag("ZHENGFANGXIN_D2_TRACE", false);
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
    cudaMalloc((void**)&bx, (hx_size) * sizeof(double));
    cudaMalloc((void**)&by, (hy_size) * sizeof(double));
    cudaMalloc((void**)&bz, (hz_size) * sizeof(double));

    double* dx = NULL;
    double* dy = NULL;
    double* dz = NULL;
    cudaMalloc((void**)&dx, (ex_size) * sizeof(double));
    cudaMalloc((void**)&dy, (ey_size) * sizeof(double));
    cudaMalloc((void**)&dz, (ez_size) * sizeof(double));
    cudaMemset(bx, 0, (hx_size) * sizeof(double));
    cudaMemset(by, 0, (hy_size) * sizeof(double));
    cudaMemset(bz, 0, (hz_size) * sizeof(double));
    cudaMemset(dx, 0, (ex_size) * sizeof(double));
    cudaMemset(dy, 0, (ey_size) * sizeof(double));
    cudaMemset(dz, 0, (ez_size) * sizeof(double));

    double* Hx = NULL;
    double* Hy = NULL;
    double* Hz = NULL;
    cudaMalloc((void**)&Hx, (hx_size) * sizeof(double));
    cudaMalloc((void**)&Hy, (hy_size) * sizeof(double));
    cudaMalloc((void**)&Hz, (hz_size) * sizeof(double));

    double* Ex = NULL;
    double* Ey = NULL;
    double* Ez = NULL;
    cudaMalloc((void**)&Ex, (ex_size) * sizeof(double));
    cudaMalloc((void**)&Ey, (ey_size) * sizeof(double));
    cudaMalloc((void**)&Ez, (ez_size) * sizeof(double));
    cudaMemset(Hx, 0, (hx_size) * sizeof(double));
    cudaMemset(Hy, 0, (hy_size) * sizeof(double));
    cudaMemset(Hz, 0, (hz_size) * sizeof(double));
    cudaMemset(Ex, 0, (ex_size) * sizeof(double));
    cudaMemset(Ey, 0, (ey_size) * sizeof(double));
    cudaMemset(Ez, 0, (ez_size) * sizeof(double));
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
    auto model_index = [model_dim](int i, int j, int k) -> size_t {
        return (static_cast<size_t>(i) * model_dim + j) * model_dim + k;
    };
    auto model_material = [&](int i, int j, int k) {
        return static_cast<int>(std::lround(obj0[model_index(i, j, k)]));
    };
    auto model_wp = [&](int i, int j, int k) {
        return coeff * std::sqrt(Ne[model_index(i, j, k)]);
    };
    auto model_v = [&](int i, int j, int k) {
        return Ve[model_index(i, j, k)];
    };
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
    const size_t obj_yb_size = static_cast<size_t>(ie_tot) * je_tot * ke_tot;

    int* obj_ex = new int[obj_ex_size];
    int* obj_ey = new int[obj_ey_size];
    int* obj_ez = new int[obj_ez_size];
    int* obj_hx = new int[obj_hx_size];
    int* obj_hy = new int[obj_hy_size];
    int* obj_hz = new int[obj_hz_size];
    int* obj_yb = new int[obj_yb_size];

    std::fill(obj_ex, obj_ex + obj_ex_size, Unum);
    std::fill(obj_ey, obj_ey + obj_ey_size, Unum);
    std::fill(obj_ez, obj_ez + obj_ez_size, Unum);
    std::fill(obj_hx, obj_hx + obj_hx_size, Unum);
    std::fill(obj_hy, obj_hy + obj_hy_size, Unum);
    std::fill(obj_hz, obj_hz + obj_hz_size, Unum);
    std::fill(obj_yb, obj_yb + obj_yb_size, Vnum);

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

    if (FBflag == 1) {
        for (int i = 0; i < ie_tot; ++i) {
            const int obj_i = 2 * (i + 1);
            for (int j = 0; j < je_tot; ++j) {
                const int obj_j = 2 * (j + 1);
                for (int k = 0; k < ke_tot; ++k) {
                    const int obj_k = 2 * (k + 1);
                    int mi = 0, mj = 0, mk = 0;
                    if (!model_coords(obj_i, obj_j, obj_k, mi, mj, mk)) {
                        continue;
                    }
                    int material = model_material(mi, mj, mk);
                    if (material == Unum || material == Pnum) {
                        material = Vnum;
                    }
                    obj_yb[flat_index(i, j, k, je_tot, ke_tot)] = material;
                }
            }
        }
    }

    int* d_obj_yb = NULL;
    cudaMalloc((void**)&d_obj_yb, obj_yb_size * sizeof(int));
    cudaMemcpy(d_obj_yb, obj_yb, obj_yb_size * sizeof(int), cudaMemcpyHostToDevice);

    const int is = static_cast<int>(std::round(ih_tot / 2.0));
    const int js = static_cast<int>(std::round(jh_tot / 2.0));
    const int ks = static_cast<int>(std::round(ke_tot / 2.0));

#if 0
    // Allocate doubled-resolution object grid for material tagging
    int obj_dim1 = 2 * ie_tot + 1;
    int obj_dim2 = 2 * je_tot + 1;
    int obj_dim3 = 2 * ke_tot + 1;
    double obj_size = obj_dim1 * obj_dim2 * obj_dim3;

    double* obj_Ne = new double[obj_size];
    double* obj_v = new double[obj_size];
    // 分配内存并初始化为Unum
    int* obj = new int[obj_size];
    for (int i = 0; i < obj_size; i++) {
        obj[i] = Unum;
        obj_Ne[i] = 1.0;
        obj_v[i] = 1.0;
    }



    // 设置中间区域为Vnum（去除PML层）
    for (int i = 2 * upml; i < obj_dim1 - 2 * upml; i++) {
        for (int j = 2 * upml; j < obj_dim2 - 2 * upml; j++) {
            for (int k = 2 * upml; k < obj_dim3 - 2 * upml; k++) {
                int idx = i * obj_dim2 * obj_dim3 + j * obj_dim3 + k;
                obj[idx] = Vnum;
            }
        }
    }
    // 设置中心区域为Model_grid
    int model_size = 2 * real_size; // Model_grid的大小
    for (int i = 0; i < model_size; i++) {
        for (int j = 0; j < model_size; j++) {
            for (int k = 0; k < model_size; k++) {
                // obj中的索引
                int obj_i = ie_tot - real_size + i - 1;
                int obj_j = ie_tot - real_size + j - 1;  // 注意：这里使用了ie_tot而不是je_tot
                int obj_k = ie_tot - real_size + k - 1;  // 注意：这里使用了ie_tot而不是ke_tot
                int obj_idx = obj_i * obj_dim2 * obj_dim3 + obj_j * obj_dim3 + obj_k;

                // Model_grid中的索引（假设Model_grid按相同方式存储）
                int model_idx = i * model_size * model_size + j * model_size + k;

                obj[obj_idx] = obj0[model_idx];
                obj_Ne[obj_idx] = Ne[model_idx];
                obj_v[obj_idx] = Ve[model_idx];
            }
        }
    }


    int ic1_val = (ie_tot + 1) - (real_size + 2);
    int ic2_val = (ie_tot + 1) + (real_size + 2);
    // 计算obj_wp
// 假设obj_Ne, coeff已定义
    double* obj_wp = new double[obj_size];
    for (int idx = 0; idx < obj_size; ++idx) {
        obj_wp[idx] = coeff * sqrt(obj_Ne[idx]);
    }
    // 这里假设obj_wp已经计算好，存储在相应数组中

    // 初始化数组
    std::vector<double> wp_ex1(ie_tot * jh_tot * kh_tot);
    std::vector<double> v_ex(ie_tot * jh_tot * kh_tot);

    // Ey: ih_tot * je_tot * kh_tot
    std::vector<double> wp_ey1(ih_tot * je_tot * kh_tot);
    std::vector<double> v_ey(ih_tot * je_tot * kh_tot);

    // Ez: ih_tot * jh_tot * ke_tot
    std::vector<double> wp_ez1(ih_tot * jh_tot * ke_tot);
    std::vector<double> v_ez(ih_tot * jh_tot * ke_tot);

    // 初始化为 1.0 (对应 MATLAB: ones(...))
    std::fill(wp_ex1.begin(), wp_ex1.end(), 1.0);
    std::fill(v_ex.begin(), v_ex.end(), 1.0);
    std::fill(wp_ey1.begin(), wp_ey1.end(), 1.0);
    std::fill(v_ey.begin(), v_ey.end(), 1.0);
    std::fill(wp_ez1.begin(), wp_ez1.end(), 1.0);
    std::fill(v_ez.begin(), v_ez.end(), 1.0);
    // cout << 111111 << endl;


    int start_loop = (ic1_val + 1) / 2 - 2;
    int end_loop = (ic2_val + 1) / 2;


    for (int i = start_loop; i <= end_loop; i++) {
        for (int j = start_loop; j <= end_loop; j++) {
            for (int k = start_loop; k <= end_loop; k++) {


                int idx_ex = i * (jh_tot * kh_tot) + j * kh_tot + k;


                int src_ex_i = 2 * i + 1;
                int src_ex_j = 2 * j;
                int src_ex_k = 2 * k;
                int idx_src_ex = src_ex_i * (obj_dim2 * obj_dim3) + src_ex_j * obj_dim3 + src_ex_k;

                // 赋值
                wp_ex1[idx_ex] = obj_wp[idx_src_ex];
                v_ex[idx_ex] = obj_v[idx_src_ex];


                int idx_ey = i * (je_tot * kh_tot) + j * kh_tot + k;

                int src_ey_i = 2 * i;
                int src_ey_j = 2 * j + 1;
                int src_ey_k = 2 * k;
                int idx_src_ey = src_ey_i * (obj_dim2 * obj_dim3) + src_ey_j * obj_dim3 + src_ey_k;

                // 赋值
                wp_ey1[idx_ey] = obj_wp[idx_src_ey];
                v_ey[idx_ey] = obj_v[idx_src_ey];


                int idx_ez = i * (jh_tot * ke_tot) + j * ke_tot + k;

                int src_ez_i = 2 * i;
                int src_ez_j = 2 * j;
                int src_ez_k = 2 * k + 1;
                int idx_src_ez = src_ez_i * (obj_dim2 * obj_dim3) + src_ez_j * obj_dim3 + src_ez_k;

                // 赋值
                wp_ez1[idx_ez] = obj_wp[idx_src_ez];
                v_ez[idx_ez] = obj_v[idx_src_ez];
            }
        }
    }
    int is = static_cast<int>(round(ih_tot / 2.0));
    int js = static_cast<int>(round(jh_tot / 2.0));
    int ks = static_cast<int>(round(ke_tot / 2.0));

    // 第四部分：提取各种场分量的介质编号
    // 分配obj_ex, obj_ey, obj_ez, obj_hx, obj_hy, obj_hz, obj_yb
    size_t obj_ex_size = ie_tot * jh_tot * kh_tot;
    size_t obj_ey_size = ih_tot * je_tot * kh_tot;
    size_t obj_ez_size = ih_tot * jh_tot * ke_tot;
    size_t obj_hx_size = ih_tot * je_tot * ke_tot;
    size_t obj_hy_size = ie_tot * jh_tot * ke_tot;
    size_t obj_hz_size = ie_tot * je_tot * kh_tot;
    size_t obj_yb_size = ie_tot * je_tot * ke_tot;

    int* obj_ex = new int[obj_ex_size]();
    int* obj_ey = new int[obj_ey_size]();
    int* obj_ez = new int[obj_ez_size]();
    int* obj_hx = new int[obj_hx_size]();
    int* obj_hy = new int[obj_hy_size]();
    int* obj_hz = new int[obj_hz_size]();
    int* obj_yb = new int[obj_yb_size]();

    // 提取obj_ex
    // 提取obj_ex
    for (int i1 = 0; i1 < ie_tot; i1++) {
        for (int j1 = 0; j1 < jh_tot; j1++) {
            for (int k1 = 0; k1 < kh_tot; k1++) {
                int i_obj = 2 * i1 + 1;
                int j_obj = 2 * j1;
                int k_obj = 2 * k1;
                int idx_obj = i_obj * obj_dim2 * obj_dim3 + j_obj * obj_dim3 + k_obj;
                int idx_ex = i1 * jh_tot * kh_tot + j1 * kh_tot + k1;
                obj_ex[idx_ex] = obj[idx_obj];
            }
        }
    }

    // 提取obj_ey
    for (int i1 = 0; i1 < ih_tot; i1++) {
        for (int j1 = 0; j1 < je_tot; j1++) {
            for (int k1 = 0; k1 < kh_tot; k1++) {
                int i_obj = 2 * i1;
                int j_obj = 2 * j1 + 1;
                int k_obj = 2 * k1;
                int idx_obj = i_obj * obj_dim2 * obj_dim3 + j_obj * obj_dim3 + k_obj;
                int idx_ey = i1 * je_tot * kh_tot + j1 * kh_tot + k1;
                obj_ey[idx_ey] = obj[idx_obj];
            }
        }
    }

    // 提取obj_ez
    for (int i1 = 0; i1 < ih_tot; i1++) {
        for (int j1 = 0; j1 < jh_tot; j1++) {
            for (int k1 = 0; k1 < ke_tot; k1++) {
                int i_obj = 2 * i1;
                int j_obj = 2 * j1;
                int k_obj = 2 * k1 + 1;
                int idx_obj = i_obj * obj_dim2 * obj_dim3 + j_obj * obj_dim3 + k_obj;
                int idx_ez = i1 * jh_tot * ke_tot + j1 * ke_tot + k1;
                obj_ez[idx_ez] = obj[idx_obj];
            }
        }
    }

    // 提取obj_hx
    for (int i1 = 0; i1 < ih_tot; i1++) {
        for (int j1 = 0; j1 < je_tot; j1++) {
            for (int k1 = 0; k1 < ke_tot; k1++) {
                int i_obj = 2 * i1;
                int j_obj = 2 * j1 + 1;
                int k_obj = 2 * k1 + 1;
                int idx_obj = i_obj * obj_dim2 * obj_dim3 + j_obj * obj_dim3 + k_obj;
                int idx_hx = i1 * je_tot * ke_tot + j1 * ke_tot + k1;
                obj_hx[idx_hx] = obj[idx_obj];
            }
        }
    }

    // 提取obj_hy
    for (int i1 = 0; i1 < ie_tot; i1++) {
        for (int j1 = 0; j1 < jh_tot; j1++) {
            for (int k1 = 0; k1 < ke_tot; k1++) {
                int i_obj = 2 * i1 + 1;
                int j_obj = 2 * j1;
                int k_obj = 2 * k1 + 1;
                int idx_obj = i_obj * obj_dim2 * obj_dim3 + j_obj * obj_dim3 + k_obj;
                int idx_hy = i1 * jh_tot * ke_tot + j1 * ke_tot + k1;
                obj_hy[idx_hy] = obj[idx_obj];
            }
        }
    }

    // 提取obj_hz
    for (int i1 = 0; i1 < ie_tot; i1++) {
        for (int j1 = 0; j1 < je_tot; j1++) {
            for (int k1 = 0; k1 < kh_tot; k1++) {
                int i_obj = 2 * i1 + 1;
                int j_obj = 2 * j1 + 1;
                int k_obj = 2 * k1;
                int idx_obj = i_obj * obj_dim2 * obj_dim3 + j_obj * obj_dim3 + k_obj;
                int idx_hz = i1 * je_tot * kh_tot + j1 * kh_tot + k1;
                obj_hz[idx_hz] = obj[idx_obj];
            }
        }
    }

    // 将obj中的Unum和Pnum替换为Vnum
    for (size_t idx = 0; idx < obj_size; idx++) {
        if (obj[idx] == Unum || obj[idx] == Pnum) {
            obj[idx] = Vnum;
        }
    }

    // 提取obj_yb
    for (int i1 = 0; i1 < ie_tot; i1++) {
        for (int j1 = 0; j1 < je_tot; j1++) {
            for (int k1 = 0; k1 < ke_tot; k1++) {
                int i_obj = 2 * i1 + 1;
                int j_obj = 2 * j1 + 1;
                int k_obj = 2 * k1 + 1;
                int idx_obj = (i_obj)*obj_dim2 * obj_dim3 + (j_obj)*obj_dim3 + (k_obj);
                int idx_yb = (i1)*je_tot * ke_tot + (j1)*ke_tot + (k1);
                obj_yb[idx_yb] = obj[idx_obj];
            }
        }
    }

    int* d_obj_yb = NULL;
    cudaMalloc((void**)&d_obj_yb, (obj_yb_size) * sizeof(int));
    cudaMemcpy(d_obj_yb, obj_yb, (obj_yb_size) * sizeof(int), cudaMemcpyHostToDevice);

    // 清理obj数组
  //  delete[] obj;
#endif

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

#if 0
    // x-varying material properties
    for (int im = 1; im <= upml; im++) {
        // Coefficients for field components in the center of the grid cell
        double x1 = (upml - im + 1) * dl;
        double x2 = (upml - im) * dl;
        double sigma = sigfactor * (pow(x1, orderm + 1) - pow(x2, orderm + 1));
        double ki = 1.0 + kfactor * (pow(x1, orderm + 1) - pow(x2, orderm + 1));
        double facm = (2.0 * epsr * eps0 * ki - sigma * dt);
        double facp = (2.0 * epsr * eps0 * ki + sigma * dt);

        // 设置C5ex在边界处的值
        for (int j = 0; j < jh_tot; j++) {
            for (int k = 0; k < kh_tot; k++) {
                int idx_im = (im - 1) * jh_tot * kh_tot + j * kh_tot + k;
                int idx_ie_tot_im = (ie_tot - im) * jh_tot * kh_tot + j * kh_tot + k;

                C5ex[idx_im] = facp;
                C5ex[idx_ie_tot_im] = facp;
                C6ex[idx_im] = facm;
                C6ex[idx_ie_tot_im] = facm;
            }
        }

        // 设置D1hz在边界处的值
        for (int j = 0; j < je_tot; j++) {
            for (int k = 0; k < kh_tot; k++) {
                int idx_im = (im - 1) * je_tot * kh_tot + j * kh_tot + k;
                int idx_ie_tot_im = (ie_tot - im) * je_tot * kh_tot + j * kh_tot + k;

                D1hz[idx_im] = facm / facp;
                D1hz[idx_ie_tot_im] = facm / facp;
                D2hz[idx_im] = 2.0 * epsr * eps0 * dt / facp / dl;
                D2hz[idx_ie_tot_im] = 2.0 * epsr * eps0 * dt / facp / dl;
            }
        }

        // 设置D3hy在边界处的值
        for (int j = 0; j < jh_tot; j++) {
            for (int k = 0; k < ke_tot; k++) {
                int idx_im = (im - 1) * jh_tot * ke_tot + j * ke_tot + k;
                int idx_ie_tot_im = (ie_tot - im) * jh_tot * ke_tot + j * ke_tot + k;

                D3hy[idx_im] = facm / facp;
                D3hy[idx_ie_tot_im] = facm / facp;
                D4hy[idx_im] = 1.0 / facp / mur / mu0;
                D4hy[idx_ie_tot_im] = 1.0 / facp / mur / mu0;
            }
        }

        // Coefficients for field components on the grid cell boundary
        x1 = (upml - im + 1.5) * dl;
        x2 = (upml - im + 0.5) * dl;
        sigma = sigfactor * (pow(x1, orderm + 1) - pow(x2, orderm + 1));
        ki = 1.0 + kfactor * (pow(x1, orderm + 1) - pow(x2, orderm + 1));
        facm = (2.0 * epsr * eps0 * ki - sigma * dt);
        facp = (2.0 * epsr * eps0 * ki + sigma * dt);

        // 设置C1ez在边界处的值
        for (int j = 0; j < jh_tot; j++) {
            for (int k = 0; k < ke_tot; k++) {
                int idx_im = (im - 1) * jh_tot * ke_tot + j * ke_tot + k;
                int idx_ih_tot_im = (ih_tot - im) * jh_tot * ke_tot + j * ke_tot + k;

                C1ez[idx_im] = facm / facp;
                C1ez[idx_ih_tot_im] = facm / facp;
                C2ez[idx_im] = 2.0 * epsr * eps0 * dt / facp / dl;
                C2ez[idx_ih_tot_im] = 2.0 * epsr * eps0 * dt / facp / dl;
            }
        }

        // 设置C3ey在边界处的值
        for (int j = 0; j < je_tot; j++) {
            for (int k = 0; k < kh_tot; k++) {
                int idx_im = (im - 1) * je_tot * kh_tot + j * kh_tot + k;
                int idx_ih_tot_im = (ih_tot - im) * je_tot * kh_tot + j * kh_tot + k;

                C3ey[idx_im] = facm / facp;
                C3ey[idx_ih_tot_im] = facm / facp;
                C4ey[idx_im] = 1.0 / facp / epsr / eps0;
                C4ey[idx_ih_tot_im] = 1.0 / facp / epsr / eps0;
            }
        }

        // 设置D5hx和D6hx在边界处的值
        for (int j = 0; j < je_tot; j++) {
            for (int k = 0; k < ke_tot; k++) {
                int idx_im = (im - 1) * je_tot * ke_tot + j * ke_tot + k;
                int idx_ih_tot_im = (ih_tot - im) * je_tot * ke_tot + j * ke_tot + k;

                D5hx[idx_im] = facp;
                D5hx[idx_ih_tot_im] = facp;
                D6hx[idx_im] = facm;
                D6hx[idx_ih_tot_im] = facm;
            }
        }
    }

    // PEC walls for C1ez and C3ey
    for (int j = 0; j < jh_tot; j++) {
        for (int k = 0; k < ke_tot; k++) {
            int idx_first = 0 * jh_tot * ke_tot + j * ke_tot + k;
            int idx_last = (ih_tot - 1) * jh_tot * ke_tot + j * ke_tot + k;
            C1ez[idx_first] = -1.0;
            C1ez[idx_last] = -1.0;
            C2ez[idx_first] = 0.0;
            C2ez[idx_last] = 0.0;
        }
    }

    for (int j = 0; j < je_tot; j++) {
        for (int k = 0; k < kh_tot; k++) {
            int idx_first = 0 * je_tot * kh_tot + j * kh_tot + k;
            int idx_last = (ih_tot - 1) * je_tot * kh_tot + j * kh_tot + k;
            C3ey[idx_first] = -1.0;
            C3ey[idx_last] = -1.0;
            C4ey[idx_first] = 0.0;
            C4ey[idx_last] = 0.0;
        }
    }

    // y-varying material properties
    // 由于篇幅限制，y方向和z方向的UPML设置与x方向类似，不再详细列出
    // 主要区别在于循环的维度和索引计算

    // 在完成所有UPML设置后，需要设置PEC walls
    // 例如对于C1ex:
    for (int i = 0; i < ie_tot; i++) {
        for (int k = 0; k < kh_tot; k++) {
            int idx_j1 = i * jh_tot * kh_tot + 0 * kh_tot + k;
            int idx_jh_tot = i * jh_tot * kh_tot + (jh_tot - 1) * kh_tot + k;
            C1ex[idx_j1] = -1.0;
            C1ex[idx_jh_tot] = -1.0;
            C2ex[idx_j1] = 0.0;
            C2ex[idx_jh_tot] = 0.0;
        }
    }

    // 对于C3ez:
    for (int i = 0; i < ih_tot; i++) {
        for (int k = 0; k < ke_tot; k++) {
            int idx_j1 = i * jh_tot * ke_tot + 0 * ke_tot + k;
            int idx_jh_tot = i * jh_tot * ke_tot + (jh_tot - 1) * ke_tot + k;
            C3ez[idx_j1] = -1.0;
            C3ez[idx_jh_tot] = -1.0;
            C4ez[idx_j1] = 0.0;
            C4ez[idx_jh_tot] = 0.0;
        }
    }

    // y-varying material properties
    d_bc = upml * dl;
    sigmax = -log(R0) * (orderm + 1.0) / (2.0 * eta * d_bc);
    sigfactor = sigmax / (dl * pow(d_bc, orderm) * (orderm + 1.0));
    kmax = 1.0;
    kfactor = (kmax - 1.0) / dl / (orderm + 1.0) / pow(d_bc, orderm);

    for (int jm = 1; jm <= upml; jm++) {
        // Coefficients for field components in the center of the grid cell
        double y1 = (upml - jm + 1) * dl;
        double y2 = (upml - jm) * dl;
        double sigma = sigfactor * (pow(y1, orderm + 1) - pow(y2, orderm + 1));
        double ki = 1.0 + kfactor * (pow(y1, orderm + 1) - pow(y2, orderm + 1));
        double facm = (2.0 * epsr * eps0 * ki - sigma * dt);
        double facp = (2.0 * epsr * eps0 * ki + sigma * dt);

        // C5ey(:,jm,:)=facp; 和 C5ey(:,je_tot-jm+1,:)=facp;
        for (int i = 0; i < ih_tot; i++) {
            for (int k = 0; k < kh_tot; k++) {
                // jm位置（注意MATLAB索引从1开始，C++从0开始）
                int idx_jm = i * je_tot * kh_tot + (jm - 1) * kh_tot + k;
                // je_tot-jm+1位置（转换为0-based索引）
                int idx_je_tot_jm = i * je_tot * kh_tot + (je_tot - jm) * kh_tot + k;

                C5ey[idx_jm] = facp;
                C5ey[idx_je_tot_jm] = facp;
                C6ey[idx_jm] = facm;
                C6ey[idx_je_tot_jm] = facm;
            }
        }

        // D1hx(:,jm,:)=facm/facp; 和 D1hx(:,je_tot-jm+1,:)=facm/facp;
        for (int i = 0; i < ih_tot; i++) {
            for (int k = 0; k < ke_tot; k++) {
                int idx_jm = i * je_tot * ke_tot + (jm - 1) * ke_tot + k;
                int idx_je_tot_jm = i * je_tot * ke_tot + (je_tot - jm) * ke_tot + k;

                D1hx[idx_jm] = facm / facp;
                D1hx[idx_je_tot_jm] = facm / facp;
                D2hx[idx_jm] = 2.0 * epsr * eps0 * dt / facp / dl;
                D2hx[idx_je_tot_jm] = 2.0 * epsr * eps0 * dt / facp / dl;
            }
        }

        // D3hz(:,jm,:)=facm/facp; 和 D3hz(:,je_tot-jm+1,:)=facm/facp;
        for (int i = 0; i < ie_tot; i++) {
            for (int k = 0; k < kh_tot; k++) {
                int idx_jm = i * je_tot * kh_tot + (jm - 1) * kh_tot + k;
                int idx_je_tot_jm = i * je_tot * kh_tot + (je_tot - jm) * kh_tot + k;

                D3hz[idx_jm] = facm / facp;
                D3hz[idx_je_tot_jm] = facm / facp;
                D4hz[idx_jm] = 1.0 / facp / mur / mu0;
                D4hz[idx_je_tot_jm] = 1.0 / facp / mur / mu0;
            }
        }

        // Coefficients for field components on the grid cell boundary
        y1 = (upml - jm + 1.5) * dl;
        y2 = (upml - jm + 0.5) * dl;
        sigma = sigfactor * (pow(y1, orderm + 1) - pow(y2, orderm + 1));
        ki = 1.0 + kfactor * (pow(y1, orderm + 1) - pow(y2, orderm + 1));
        facm = (2.0 * epsr * eps0 * ki - sigma * dt);
        facp = (2.0 * epsr * eps0 * ki + sigma * dt);

        // C1ex(:,jm,:)=facm/facp; 和 C1ex(:,jh_tot-jm+1,:)=facm/facp;
        for (int i = 0; i < ie_tot; i++) {
            for (int k = 0; k < kh_tot; k++) {
                int idx_jm = i * jh_tot * kh_tot + (jm - 1) * kh_tot + k;
                int idx_jh_tot_jm = i * jh_tot * kh_tot + (jh_tot - jm) * kh_tot + k;

                C1ex[idx_jm] = facm / facp;
                C1ex[idx_jh_tot_jm] = facm / facp;
                C2ex[idx_jm] = 2.0 * epsr * eps0 * dt / facp / dl;
                C2ex[idx_jh_tot_jm] = 2.0 * epsr * eps0 * dt / facp / dl;
            }
        }

        // C3ez(:,jm,:)=facm/facp; 和 C3ez(:,jh_tot-jm+1,:)=facm/facp;
        for (int i = 0; i < ih_tot; i++) {
            for (int k = 0; k < ke_tot; k++) {
                int idx_jm = i * jh_tot * ke_tot + (jm - 1) * ke_tot + k;
                int idx_jh_tot_jm = i * jh_tot * ke_tot + (jh_tot - jm) * ke_tot + k;

                C3ez[idx_jm] = facm / facp;
                C3ez[idx_jh_tot_jm] = facm / facp;
                C4ez[idx_jm] = 1.0 / facp / epsr / eps0;
                C4ez[idx_jh_tot_jm] = 1.0 / facp / epsr / eps0;
            }
        }

        // D5hy(:,jm,:)=facp; 和 D5hy(:,jh_tot-jm+1,:)=facp;
        for (int i = 0; i < ie_tot; i++) {
            for (int k = 0; k < ke_tot; k++) {
                int idx_jm = i * jh_tot * ke_tot + (jm - 1) * ke_tot + k;
                int idx_jh_tot_jm = i * jh_tot * ke_tot + (jh_tot - jm) * ke_tot + k;

                D5hy[idx_jm] = facp;
                D5hy[idx_jh_tot_jm] = facp;
                D6hy[idx_jm] = facm;
                D6hy[idx_jh_tot_jm] = facm;
            }
        }
    }

    // PEC walls for y direction
    // C1ex(:,1,:)=-1; C1ex(:,jh_tot,:)=-1;
    for (int i = 0; i < ie_tot; i++) {
        for (int k = 0; k < kh_tot; k++) {
            int idx_first = i * jh_tot * kh_tot + 0 * kh_tot + k;
            int idx_last = i * jh_tot * kh_tot + (jh_tot - 1) * kh_tot + k;

            C1ex[idx_first] = -1.0;
            C1ex[idx_last] = -1.0;
            C2ex[idx_first] = 0.0;
            C2ex[idx_last] = 0.0;
        }
    }

    // C3ez(:,1,:)=-1; C3ez(:,jh_tot,:)=-1;
    for (int i = 0; i < ih_tot; i++) {
        for (int k = 0; k < ke_tot; k++) {
            int idx_first = i * jh_tot * ke_tot + 0 * ke_tot + k;
            int idx_last = i * jh_tot * ke_tot + (jh_tot - 1) * ke_tot + k;

            C3ez[idx_first] = -1.0;
            C3ez[idx_last] = -1.0;
            C4ez[idx_first] = 0.0;
            C4ez[idx_last] = 0.0;
        }
    }

    // z-varying material properties
    d_bc = upml * dl;
    sigmax = -log(R0) * (orderm + 1.0) / (2.0 * eta * d_bc);
    sigfactor = sigmax / (dl * pow(d_bc, orderm) * (orderm + 1));
    kmax = 1.0;
    kfactor = (kmax - 1.0) / dl / (orderm + 1.0) / pow(d_bc, orderm);

    for (int kk = 1; kk <= upml; kk++) {  // 使用kk避免与循环变量k冲突
        // Coefficients for field components in the center of the grid cell
        double z1 = (upml - kk + 1) * dl;
        double z2 = (upml - kk) * dl;
        double sigma = sigfactor * (pow(z1, orderm + 1) - pow(z2, orderm + 1));
        double ki = 1.0 + kfactor * (pow(z1, orderm + 1) - pow(z2, orderm + 1));
        double facm = (2.0 * epsr * eps0 * ki - sigma * dt);
        double facp = (2.0 * epsr * eps0 * ki + sigma * dt);

        // C5ez(:,:,k)=facp; 和 C5ez(:,:,ke_tot-k+1)=facp;
        for (int i = 0; i < ih_tot; i++) {
            for (int j = 0; j < jh_tot; j++) {
                int idx_kk = i * jh_tot * ke_tot + j * ke_tot + (kk - 1);
                int idx_ke_tot_kk = i * jh_tot * ke_tot + j * ke_tot + (ke_tot - kk);

                C5ez[idx_kk] = facp;
                C5ez[idx_ke_tot_kk] = facp;
                C6ez[idx_kk] = facm;
                C6ez[idx_ke_tot_kk] = facm;
            }
        }

        // D1hy(:,:,k)=facm/facp; 和 D1hy(:,:,ke_tot-k+1)=facm/facp;
        for (int i = 0; i < ie_tot; i++) {
            for (int j = 0; j < jh_tot; j++) {
                int idx_kk = i * jh_tot * ke_tot + j * ke_tot + (kk - 1);
                int idx_ke_tot_kk = i * jh_tot * ke_tot + j * ke_tot + (ke_tot - kk);

                D1hy[idx_kk] = facm / facp;
                D1hy[idx_ke_tot_kk] = facm / facp;
                D2hy[idx_kk] = 2.0 * epsr * eps0 * dt / facp / dl;
                D2hy[idx_ke_tot_kk] = 2.0 * epsr * eps0 * dt / facp / dl;
            }
        }

        // D3hx(:,:,k)=facm/facp; 和 D3hx(:,:,ke_tot-k+1)=facm/facp;
        for (int i = 0; i < ih_tot; i++) {
            for (int j = 0; j < je_tot; j++) {
                int idx_kk = i * je_tot * ke_tot + j * ke_tot + (kk - 1);
                int idx_ke_tot_kk = i * je_tot * ke_tot + j * ke_tot + (ke_tot - kk);

                D3hx[idx_kk] = facm / facp;
                D3hx[idx_ke_tot_kk] = facm / facp;
                D4hx[idx_kk] = 1.0 / facp / mur / mu0;
                D4hx[idx_ke_tot_kk] = 1.0 / facp / mur / mu0;
            }
        }

        // Coefficients for field components on the grid cell boundary
        z1 = (upml - kk + 1.5) * dl;
        z2 = (upml - kk + 0.5) * dl;
        sigma = sigfactor * (pow(z1, orderm + 1) - pow(z2, orderm + 1));
        ki = 1.0 + kfactor * (pow(z1, orderm + 1) - pow(z2, orderm + 1));
        facm = (2.0 * epsr * eps0 * ki - sigma * dt);
        facp = (2.0 * epsr * eps0 * ki + sigma * dt);

        // C1ey(:,:,k)=facm/facp; 和 C1ey(:,:,kh_tot-k+1)=facm/facp;
        for (int i = 0; i < ih_tot; i++) {
            for (int j = 0; j < je_tot; j++) {
                int idx_kk = i * je_tot * kh_tot + j * kh_tot + (kk - 1);
                int idx_kh_tot_kk = i * je_tot * kh_tot + j * kh_tot + (kh_tot - kk);

                C1ey[idx_kk] = facm / facp;
                C1ey[idx_kh_tot_kk] = facm / facp;
                C2ey[idx_kk] = 2.0 * epsr * eps0 * dt / facp / dl;
                C2ey[idx_kh_tot_kk] = 2.0 * epsr * eps0 * dt / facp / dl;
            }
        }

        // C3ex(:,:,k)=facm/facp; 和 C3ex(:,:,kh_tot-k+1)=facm/facp;
        for (int i = 0; i < ie_tot; i++) {
            for (int j = 0; j < jh_tot; j++) {
                int idx_kk = i * jh_tot * kh_tot + j * kh_tot + (kk - 1);
                int idx_kh_tot_kk = i * jh_tot * kh_tot + j * kh_tot + (kh_tot - kk);

                C3ex[idx_kk] = facm / facp;
                C3ex[idx_kh_tot_kk] = facm / facp;
                C4ex[idx_kk] = 1.0 / facp / epsr / eps0;
                C4ex[idx_kh_tot_kk] = 1.0 / facp / epsr / eps0;
            }
        }

        // D5hz(:,:,k)=facp; 和 D5hz(:,:,kh_tot-k+1)=facp;
        for (int i = 0; i < ie_tot; i++) {
            for (int j = 0; j < je_tot; j++) {
                int idx_kk = i * je_tot * kh_tot + j * kh_tot + (kk - 1);
                int idx_kh_tot_kk = i * je_tot * kh_tot + j * kh_tot + (kh_tot - kk);

                D5hz[idx_kk] = facp;
                D5hz[idx_kh_tot_kk] = facp;
                D6hz[idx_kk] = facm;
                D6hz[idx_kh_tot_kk] = facm;
            }
        }
    }

    // PEC walls for z direction
    // C1ey(:,:,1)=-1; C1ey(:,:,kh_tot)=-1;
    for (int i = 0; i < ih_tot; i++) {
        for (int j = 0; j < je_tot; j++) {
            int idx_first = i * je_tot * kh_tot + j * kh_tot + 0;
            int idx_last = i * je_tot * kh_tot + j * kh_tot + (kh_tot - 1);

            C1ey[idx_first] = -1.0;
            C1ey[idx_last] = -1.0;
            C2ey[idx_first] = 0.0;
            C2ey[idx_last] = 0.0;
        }
    }

    // C3ex(:,:,1)=-1; C3ex(:,:,kh_tot)=-1;
    for (int i = 0; i < ie_tot; i++) {
        for (int j = 0; j < jh_tot; j++) {
            int idx_first = i * jh_tot * kh_tot + j * kh_tot + 0;
            int idx_last = i * jh_tot * kh_tot + j * kh_tot + (kh_tot - 1);

            C3ex[idx_first] = -1.0;
            C3ex[idx_last] = -1.0;
            C4ex[idx_first] = 0.0;
            C4ex[idx_last] = 0.0;
        }
    }
    // 声明设备端指针

#endif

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
#if 0
    int num1D = (int)(sqrt(ie * ie + je * je + ke * ke) + 0.5);
    int upml1D = 10;
    int sl_source = round(upml1D + 0.1 * num1D);
    //sl_source = 30;
    int sla = sl_source + 10; 					//加10是为保险起见，保证不会负值
    int sl;

    //%三维投影距离r=0对应的一维点位置
    if (theta >= 0 && theta <= 90) {
        if (phi >= 0 && phi < 90) {     //%一象限
            sl = sla;
        }
        if (phi >= 90 && phi < 180) {   //%二象限
            sl = sla + ie;
        }
        if (phi >= 180 && phi < 270) {  //%三象限
            sl = sla + round(sqrt(pow(ie, 2) + pow(je, 2)));
        }
        if (phi >= 270 && phi <= 360) { //%四象限
            sl = sla + je;
        }
    }
    else {
        if (phi >= 0 && phi < 90) { //%五象限
            sl = sla + ke;
        }
        if (phi >= 90 && phi < 180) { //%六象限
            sl = sla + round(sqrt(pow(ie, 2) + pow(ke, 2)));
        }
        if (phi >= 180 && phi < 270) { //%七象限
            sl = sla + round(sqrt(pow(ie, 2) + pow(je, 2) + pow(ke, 2)));
        }
        if (phi >= 270 && phi <= 360) { //%八象限
            sl = sla + round(sqrt(pow(je, 2) + pow(ke, 2)));
        }
    }
    //sl = 40;



    const int ie1D = 3 * num1D;
    int ie_tot1D = ie1D + 2 * upml1D;		//% 总网格数
    ie_tot1D = (ie_tot1D - ie_tot1D % 32);
    int ih_tot1D = ie_tot1D + 1;

    //%初始化场量
    double* H_ex1D = NULL;
    double* H_hy1D = NULL;
    double* H_estore1D = NULL;
    double* H_ex0 = NULL;
    double* H_ey0 = NULL;
    double ez0 = 0;
    double* H_hx0 = NULL;
    double* H_hy0 = NULL;
    double hz0 = 0;
    double* H_ex1 = NULL;
    double* H_ey1 = NULL;
    double* H_ez1 = NULL;
    double* H_hx1 = NULL;
    double* H_hy1 = NULL;
    double* H_hz1 = NULL;
    //%系数矩阵
    double* CA1D = NULL;
    double* CB1D = NULL;
    double* CP1D = NULL;
    double* CQ1D = NULL;


    H_ex1D = (double*)malloc(ih_tot1D * sizeof(double));
    H_estore1D = (double*)malloc(ih_tot1D * sizeof(double));
    H_ex0 = (double*)malloc(ih_tot1D * sizeof(double));
    H_ey0 = (double*)malloc(ih_tot1D * sizeof(double));
    H_ex1 = (double*)malloc(ih_tot1D * sizeof(double));
    H_ey1 = (double*)malloc(ih_tot1D * sizeof(double));
    H_ez1 = (double*)malloc(ih_tot1D * sizeof(double));
    CA1D = (double*)malloc(ih_tot1D * sizeof(double));
    CB1D = (double*)malloc(ih_tot1D * sizeof(double));

    H_hy1D = (double*)malloc(ie_tot1D * sizeof(double));
    H_hx0 = (double*)malloc(ie_tot1D * sizeof(double));
    H_hy0 = (double*)malloc(ie_tot1D * sizeof(double));
    H_hx1 = (double*)malloc(ie_tot1D * sizeof(double));
    H_hy1 = (double*)malloc(ie_tot1D * sizeof(double));
    H_hz1 = (double*)malloc(ie_tot1D * sizeof(double));
    CP1D = (double*)malloc(ie_tot1D * sizeof(double));
    CQ1D = (double*)malloc(ie_tot1D * sizeof(double));

    memset(H_ex1D, 0, ih_tot1D * sizeof(double));
    memset(H_estore1D, 0, ih_tot1D * sizeof(double));
    memset(H_ex0, 0, ih_tot1D * sizeof(double));
    memset(H_ey0, 0, ih_tot1D * sizeof(double));
    memset(H_ex1, 0, ih_tot1D * sizeof(double));
    memset(H_ey1, 0, ih_tot1D * sizeof(double));
    memset(H_ez1, 0, ih_tot1D * sizeof(double));

    memset(H_hy1D, 0, ie_tot1D * sizeof(double));
    memset(H_hx0, 0, ie_tot1D * sizeof(double));
    memset(H_hy0, 0, ie_tot1D * sizeof(double));
    memset(H_hx1, 0, ie_tot1D * sizeof(double));
    memset(H_hy1, 0, ie_tot1D * sizeof(double));
    memset(H_hz1, 0, ie_tot1D * sizeof(double));

    //填充真空迭代系数
    double CA0 = 1;
    double CB0 = dt / eps0;
    double CP0 = 1;
    double CQ0 = dt / mu0;
    for (int n = upml1D; n < (ih_tot1D - upml1D); n++) {
        CA1D[n] = CA0;
        CB1D[n] = CB0 / dl;
    }
    for (int n = upml1D; n < (ie_tot1D - upml1D); n++) {
        CP1D[n] = CP0;
        CQ1D[n] = CQ0 / dl;
    }
    //Upml吸收边界系数计算
    int ordem = 4;
    double delbc = upml1D * dl;

    sigmax = -(ordem + 1) * log(R0) / (2 * eta0 * delbc);
    sigfactor = sigmax / (dl * (ordem + 1) * pow(delbc, ordem));
    kmax = 1;
    kfactor = (kmax - 1) / (dl * (ordem + 1) * pow(delbc, ordem));

    double x1;
    double x2;
    double sigma;
    double ki;
    double facm;
    double facp;

    for (int im = 1; im <= upml1D; im++) {
        //% 更新内边界(不含PEC)
        x1 = (upml1D - im + 1) * dl;
        x2 = (upml1D - im) * dl;
        sigma = (pow(x1, ordem + 1) - pow(x2, ordem + 1)) * sigfactor;
        ki = 1 + (pow(x1, ordem + 1) - pow(x2, ordem + 1)) * kfactor;
        facm = 2 * eps0 * ki - dt * sigma;
        facp = 2 * eps0 * ki + dt * sigma;
        CP1D[im - 1] = facm / facp;
        CP1D[ie_tot1D - im] = facm / facp;
        CQ1D[im - 1] = 2 * eps0 * dt / facp / mu0 / dl;
        CQ1D[ie_tot1D - im] = 2 * eps0 * dt / facp / mu0 / dl;
        //% 更新外边界(含PEC--CA1D,CB1D比另外的两组系数多一个)
        x1 = (upml1D - im + 1.5) * dl;
        x2 = (upml1D - im + 0.5) * dl;
        sigma = (pow(x1, ordem + 1) - pow(x2, ordem + 1)) * sigfactor;
        ki = 1 + (pow(x1, ordem + 1) - pow(x2, ordem + 1)) * kfactor;
        facm = 2 * eps0 * ki - dt * sigma;
        facp = 2 * eps0 * ki + dt * sigma;
        CA1D[im - 1] = facm / facp;
        CA1D[ih_tot1D - im] = facm / facp;
        CB1D[im - 1] = 2 * dt / facp / dl;
        CB1D[ih_tot1D - im] = 2 * dt / facp / dl;

    }

    double* ex1D = NULL;
    double* hy1D = NULL;
    double* estore1D = NULL;
    double* ex0 = NULL;
    double* ey0 = NULL;
    double* hx0 = NULL;
    double* hy0 = NULL;
    double* ex1 = NULL;
    double* ey1 = NULL;
    double* ez1 = NULL;
    double* hx1 = NULL;
    double* hy1 = NULL;
    double* hz1 = NULL;

    double* Device_CA1D = NULL;
    double* Device_CB1D = NULL;
    double* Device_CP1D = NULL;
    double* Device_CQ1D = NULL;

    cudaMalloc((void**)&ex1D, (ih_tot1D) * sizeof(double));
    cudaMalloc((void**)&estore1D, (ih_tot1D) * sizeof(double));
    cudaMalloc((void**)&hy1D, (ie_tot1D) * sizeof(double));
    cudaMalloc((void**)&ex0, (ih_tot1D) * sizeof(double));
    cudaMalloc((void**)&ey0, (ih_tot1D) * sizeof(double));

    cudaMalloc((void**)&hx0, (ie_tot1D) * sizeof(double));
    cudaMalloc((void**)&hy0, (ie_tot1D) * sizeof(double));
    cudaMalloc((void**)&ex1, (ih_tot1D) * sizeof(double));
    cudaMalloc((void**)&ey1, (ih_tot1D) * sizeof(double));
    cudaMalloc((void**)&ez1, (ih_tot1D) * sizeof(double));
    cudaMalloc((void**)&hx1, (ie_tot1D) * sizeof(double));
    cudaMalloc((void**)&hy1, (ie_tot1D) * sizeof(double));
    cudaMalloc((void**)&hz1, (ie_tot1D) * sizeof(double));

    cudaMalloc((void**)&Device_CA1D, (ih_tot1D) * sizeof(double));
    cudaMalloc((void**)&Device_CB1D, (ih_tot1D) * sizeof(double));
    cudaMalloc((void**)&Device_CP1D, (ie_tot1D) * sizeof(double));
    cudaMalloc((void**)&Device_CQ1D, (ie_tot1D) * sizeof(double));

    cudaMemcpy(ex1D, H_ex1D, ih_tot1D * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(estore1D, H_estore1D, ih_tot1D * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(hy1D, H_hy1D, ie_tot1D * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(ex0, H_ex0, ih_tot1D * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(ey0, H_ey0, ih_tot1D * sizeof(double), cudaMemcpyHostToDevice);

    cudaMemcpy(hx0, H_hx0, ie_tot1D * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(hy0, H_hy0, ie_tot1D * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(ex1, H_ex1, ih_tot1D * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(ey1, H_ey1, ih_tot1D * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(ez1, H_ez1, ih_tot1D * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(hx1, H_hx1, ie_tot1D * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(hy1, H_hy1, ie_tot1D * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(hz1, H_hz1, ie_tot1D * sizeof(double), cudaMemcpyHostToDevice);

    cudaMemcpy(Device_CA1D, CA1D, ih_tot1D * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(Device_CB1D, CB1D, ih_tot1D * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(Device_CP1D, CP1D, ie_tot1D * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(Device_CQ1D, CQ1D, ie_tot1D * sizeof(double), cudaMemcpyHostToDevice);


    const double stcp = sin(theta) * cos(phi);
    const double stsp = sin(theta) * sin(phi);
    const double ct = cos(theta);
    double ce = dt / eps0 / dl;
    double ch = dt / mu0 / dl;

    double r;
    int p;
    double* mem_ey_i0;
    double* mem_hz_i0;
    double* mem_ey_ia;
    double* mem_hz_ia;

    double* mem_ez_i0;
    double* mem_hy_i0;
    double* mem_ez_ia;
    double* mem_hy_ia;

    double* mem_ex_j0;
    double* mem_hz_j0;
    double* mem_ex_jb;
    double* mem_hz_jb;

    double* mem_ez_j0;
    double* mem_hx_j0;
    double* mem_ez_jb;
    double* mem_hx_jb;

    double* mem_ex_k0;
    double* mem_hy_k0;
    double* mem_ex_kc;
    double* mem_hy_kc;

    double* mem_ey_k0;
    double* mem_hx_k0;
    double* mem_ey_kc;
    double* mem_hx_kc;


    mem_ey_i0 = (double*)malloc((je - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double));
    mem_hz_i0 = (double*)malloc((je - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double));
    mem_ey_ia = (double*)malloc((je - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double));
    mem_hz_ia = (double*)malloc((je - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double));

    mem_ez_i0 = (double*)malloc((je - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double));
    mem_hy_i0 = (double*)malloc((je - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double));
    mem_ez_ia = (double*)malloc((je - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double));
    mem_hy_ia = (double*)malloc((je - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double));

    mem_ex_j0 = (double*)malloc((ie - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double));
    mem_hz_j0 = (double*)malloc((ie - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double));
    mem_ex_jb = (double*)malloc((ie - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double));
    mem_hz_jb = (double*)malloc((ie - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double));

    mem_ez_j0 = (double*)malloc((ie - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double));
    mem_hx_j0 = (double*)malloc((ie - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double));
    mem_ez_jb = (double*)malloc((ie - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double));
    mem_hx_jb = (double*)malloc((ie - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double));

    mem_ex_k0 = (double*)malloc((ie - 2 * u1) * (je - 2 * u1 + 1) * 4 * sizeof(double));
    mem_hy_k0 = (double*)malloc((ie - 2 * u1) * (je - 2 * u1 + 1) * 4 * sizeof(double));
    mem_ex_kc = (double*)malloc((ie - 2 * u1) * (je - 2 * u1 + 1) * 4 * sizeof(double));
    mem_hy_kc = (double*)malloc((ie - 2 * u1) * (je - 2 * u1 + 1) * 4 * sizeof(double));

    mem_ey_k0 = (double*)malloc((ie - 2 * u1 + 1) * (je - 2 * u1) * 4 * sizeof(double));
    mem_hx_k0 = (double*)malloc((ie - 2 * u1 + 1) * (je - 2 * u1) * 4 * sizeof(double));
    mem_ey_kc = (double*)malloc((ie - 2 * u1 + 1) * (je - 2 * u1) * 4 * sizeof(double));
    mem_hx_kc = (double*)malloc((ie - 2 * u1 + 1) * (je - 2 * u1) * 4 * sizeof(double));


    /*%垂直x
    剖分坐标位于i0的ey,hz
    存储矩阵坐标ey(i0+1,j0+1:jb,k0+1:kc+1)--括号内为存储矩阵坐标，计算r时使用的是剖分坐标，
    另外由于网格式是正方体，即dx=dy=dz=dl，所以r的计算公式各坐标没有乘以网格长度
    存储矩阵坐标:ey(i0+1,j0+1:jb,k0+1:kc+1)*/
    /*sl = 29;*/
    //cout << sl << " ";
    ////	cout << CB1D[n]  << " ";
    //cout << endl;
    ////}
    //system("pause");


// 计算mem_ey_i0数组
    int n = 0;
    for (int jm = j0 + 1; jm <= jb; jm++) {
        for (int k = k0 + 1; k <= kc + 1; k++) {
            double r = i0 * stcp + (jm - 0.5) * stsp + (k - 1) * ct;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_ey_i0[base_idx + 0] = p + 1 - r;
            mem_ey_i0[base_idx + 1] = static_cast<double>(p);
            mem_ey_i0[base_idx + 2] = r - p;
            mem_ey_i0[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_hz_i0数组
    n = 0;
    for (int jm = j0 + 1; jm <= jb; jm++) {
        for (int k = k0 + 1; k <= kc + 1; k++) {
            double r = (i0 - 0.5) * stcp + (jm - 0.5) * stsp + (k - 1) * ct - 0.5;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_hz_i0[base_idx + 0] = p + 1 - r;
            mem_hz_i0[base_idx + 1] = static_cast<double>(p);
            mem_hz_i0[base_idx + 2] = r - p;
            mem_hz_i0[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_ey_ia数组
    n = 0;
    for (int jm = j0 + 1; jm <= jb; jm++) {
        for (int k = k0 + 1; k <= kc + 1; k++) {
            double r = ia * stcp + (jm - 0.5) * stsp + (k - 1) * ct;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_ey_ia[base_idx + 0] = p + 1 - r;
            mem_ey_ia[base_idx + 1] = static_cast<double>(p);
            mem_ey_ia[base_idx + 2] = r - p;
            mem_ey_ia[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_hz_ia数组
    n = 0;
    for (int jm = j0 + 1; jm <= jb; jm++) {
        for (int k = k0 + 1; k <= kc + 1; k++) {
            double r = (ia + 0.5) * stcp + (jm - 0.5) * stsp + (k - 1) * ct - 0.5;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_hz_ia[base_idx + 0] = p + 1 - r;
            mem_hz_ia[base_idx + 1] = static_cast<double>(p);
            mem_hz_ia[base_idx + 2] = r - p;
            mem_hz_ia[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_ez_i0数组
    n = 0;
    for (int jm = j0 + 1; jm <= jb + 1; jm++) {
        for (int k = k0 + 1; k <= kc; k++) {
            double r = i0 * stcp + (jm - 1) * stsp + (k - 0.5) * ct;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_ez_i0[base_idx + 0] = p + 1 - r;
            mem_ez_i0[base_idx + 1] = static_cast<double>(p);
            mem_ez_i0[base_idx + 2] = r - p;
            mem_ez_i0[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_hy_i0数组
    n = 0;
    for (int jm = j0 + 1; jm <= jb + 1; jm++) {
        for (int k = k0 + 1; k <= kc; k++) {
            double r = (i0 - 0.5) * stcp + (jm - 1) * stsp + (k - 0.5) * ct - 0.5;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_hy_i0[base_idx + 0] = p + 1 - r;
            mem_hy_i0[base_idx + 1] = static_cast<double>(p);
            mem_hy_i0[base_idx + 2] = r - p;
            mem_hy_i0[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_ez_ia数组
    n = 0;
    for (int jm = j0 + 1; jm <= jb + 1; jm++) {
        for (int k = k0 + 1; k <= kc; k++) {
            double r = ia * stcp + (jm - 1) * stsp + (k - 0.5) * ct;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_ez_ia[base_idx + 0] = p + 1 - r;
            mem_ez_ia[base_idx + 1] = static_cast<double>(p);
            mem_ez_ia[base_idx + 2] = r - p;
            mem_ez_ia[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_hy_ia数组
    n = 0;
    for (int jm = j0 + 1; jm <= jb + 1; jm++) {
        for (int k = k0 + 1; k <= kc; k++) {
            double r = (ia + 0.5) * stcp + (jm - 1) * stsp + (k - 0.5) * ct - 0.5;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_hy_ia[base_idx + 0] = p + 1 - r;
            mem_hy_ia[base_idx + 1] = static_cast<double>(p);
            mem_hy_ia[base_idx + 2] = r - p;
            mem_hy_ia[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_ex_j0数组
    n = 0;
    for (int im = i0 + 1; im <= ia; im++) {
        for (int k = k0 + 1; k <= kc + 1; k++) {
            double r = (im - 0.5) * stcp + j0 * stsp + (k - 1) * ct;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_ex_j0[base_idx + 0] = p + 1 - r;
            mem_ex_j0[base_idx + 1] = static_cast<double>(p);
            mem_ex_j0[base_idx + 2] = r - p;
            mem_ex_j0[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_hz_j0数组
    n = 0;
    for (int im = i0 + 1; im <= ia; im++) {
        for (int k = k0 + 1; k <= kc + 1; k++) {
            double r = (im - 0.5) * stcp + (j0 - 0.5) * stsp + (k - 1) * ct - 0.5;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_hz_j0[base_idx + 0] = p + 1 - r;
            mem_hz_j0[base_idx + 1] = static_cast<double>(p);
            mem_hz_j0[base_idx + 2] = r - p;
            mem_hz_j0[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_ex_jb数组
    n = 0;
    for (int im = i0 + 1; im <= ia; im++) {
        for (int k = k0 + 1; k <= kc + 1; k++) {
            double r = (im - 0.5) * stcp + jb * stsp + (k - 1) * ct;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_ex_jb[base_idx + 0] = p + 1 - r;
            mem_ex_jb[base_idx + 1] = static_cast<double>(p);
            mem_ex_jb[base_idx + 2] = r - p;
            mem_ex_jb[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_hz_jb数组
    n = 0;
    for (int im = i0 + 1; im <= ia; im++) {
        for (int k = k0 + 1; k <= kc + 1; k++) {
            double r = (im - 0.5) * stcp + (jb + 0.5) * stsp + (k - 1) * ct - 0.5;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_hz_jb[base_idx + 0] = p + 1 - r;
            mem_hz_jb[base_idx + 1] = static_cast<double>(p);
            mem_hz_jb[base_idx + 2] = r - p;
            mem_hz_jb[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_ez_j0数组
    n = 0;
    for (int im = i0 + 1; im <= ia + 1; im++) {
        for (int k = k0 + 1; k <= kc; k++) {
            double r = (im - 1) * stcp + j0 * stsp + (k - 0.5) * ct;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_ez_j0[base_idx + 0] = p + 1 - r;
            mem_ez_j0[base_idx + 1] = static_cast<double>(p);
            mem_ez_j0[base_idx + 2] = r - p;
            mem_ez_j0[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_hx_j0数组
    n = 0;
    for (int im = i0 + 1; im <= ia + 1; im++) {
        for (int k = k0 + 1; k <= kc; k++) {
            double r = (im - 1) * stcp + (j0 - 0.5) * stsp + (k - 0.5) * ct - 0.5;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_hx_j0[base_idx + 0] = p + 1 - r;
            mem_hx_j0[base_idx + 1] = static_cast<double>(p);
            mem_hx_j0[base_idx + 2] = r - p;
            mem_hx_j0[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_ez_jb数组
    n = 0;
    for (int im = i0 + 1; im <= ia + 1; im++) {
        for (int k = k0 + 1; k <= kc; k++) {
            double r = (im - 1) * stcp + jb * stsp + (k - 0.5) * ct;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_ez_jb[base_idx + 0] = p + 1 - r;
            mem_ez_jb[base_idx + 1] = static_cast<double>(p);
            mem_ez_jb[base_idx + 2] = r - p;
            mem_ez_jb[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_hx_jb数组
    n = 0;
    for (int im = i0 + 1; im <= ia + 1; im++) {
        for (int k = k0 + 1; k <= kc; k++) {
            double r = (im - 1) * stcp + (jb + 0.5) * stsp + (k - 0.5) * ct - 0.5;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_hx_jb[base_idx + 0] = p + 1 - r;
            mem_hx_jb[base_idx + 1] = static_cast<double>(p);
            mem_hx_jb[base_idx + 2] = r - p;
            mem_hx_jb[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_ex_k0数组
    n = 0;
    for (int im = i0 + 1; im <= ia; im++) {
        for (int jm = j0 + 1; jm <= jb + 1; jm++) {
            double r = (im - 0.5) * stcp + (jm - 1) * stsp + k0 * ct;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_ex_k0[base_idx + 0] = p + 1 - r;
            mem_ex_k0[base_idx + 1] = static_cast<double>(p);
            mem_ex_k0[base_idx + 2] = r - p;
            mem_ex_k0[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_hy_k0数组
    n = 0;
    for (int im = i0 + 1; im <= ia; im++) {
        for (int jm = j0 + 1; jm <= jb + 1; jm++) {
            double r = (im - 0.5) * stcp + (jm - 1) * stsp + (k0 - 0.5) * ct - 0.5;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_hy_k0[base_idx + 0] = p + 1 - r;
            mem_hy_k0[base_idx + 1] = static_cast<double>(p);
            mem_hy_k0[base_idx + 2] = r - p;
            mem_hy_k0[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_ex_kc数组
    n = 0;
    for (int im = i0 + 1; im <= ia; im++) {
        for (int jm = j0 + 1; jm <= jb + 1; jm++) {
            double r = (im - 0.5) * stcp + (jm - 1) * stsp + kc * ct;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_ex_kc[base_idx + 0] = p + 1 - r;
            mem_ex_kc[base_idx + 1] = static_cast<double>(p);
            mem_ex_kc[base_idx + 2] = r - p;
            mem_ex_kc[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_hy_kc数组
    n = 0;
    for (int im = i0 + 1; im <= ia; im++) {
        for (int jm = j0 + 1; jm <= jb + 1; jm++) {
            double r = (im - 0.5) * stcp + (jm - 1) * stsp + (kc + 0.5) * ct - 0.5;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_hy_kc[base_idx + 0] = p + 1 - r;
            mem_hy_kc[base_idx + 1] = static_cast<double>(p);
            mem_hy_kc[base_idx + 2] = r - p;
            mem_hy_kc[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_ey_k0数组
    n = 0;
    for (int im = i0 + 1; im <= ia + 1; im++) {
        for (int jm = j0 + 1; jm <= jb; jm++) {
            double r = (im - 1) * stcp + (jm - 0.5) * stsp + k0 * ct;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_ey_k0[base_idx + 0] = p + 1 - r;
            mem_ey_k0[base_idx + 1] = static_cast<double>(p);
            mem_ey_k0[base_idx + 2] = r - p;
            mem_ey_k0[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_hx_k0数组
    n = 0;
    for (int im = i0 + 1; im <= ia + 1; im++) {
        for (int jm = j0 + 1; jm <= jb; jm++) {
            double r = (im - 1) * stcp + (jm - 0.5) * stsp + (k0 - 0.5) * ct - 0.5;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_hx_k0[base_idx + 0] = p + 1 - r;
            mem_hx_k0[base_idx + 1] = static_cast<double>(p);
            mem_hx_k0[base_idx + 2] = r - p;
            mem_hx_k0[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_ey_kc数组
    n = 0;
    for (int im = i0 + 1; im <= ia + 1; im++) {
        for (int jm = j0 + 1; jm <= jb; jm++) {
            double r = (im - 1) * stcp + (jm - 0.5) * stsp + kc * ct;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_ey_kc[base_idx + 0] = p + 1 - r;
            mem_ey_kc[base_idx + 1] = static_cast<double>(p);
            mem_ey_kc[base_idx + 2] = r - p;
            mem_ey_kc[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    // 计算mem_hx_kc数组
    n = 0;
    for (int im = i0 + 1; im <= ia + 1; im++) {
        for (int jm = j0 + 1; jm <= jb; jm++) {
            double r = (im - 1) * stcp + (jm - 0.5) * stsp + (kc + 0.5) * ct - 0.5;
            int p = static_cast<int>(floor(r)) + sl;
            r = r + sl;

            int base_idx = n * 4;
            mem_hx_kc[base_idx + 0] = p + 1 - r;
            mem_hx_kc[base_idx + 1] = static_cast<double>(p);
            mem_hx_kc[base_idx + 2] = r - p;
            mem_hx_kc[base_idx + 3] = static_cast<double>(p + 1);
            n++;
        }
    }

    double* D_mem_ez_i0 = NULL;
    double* D_mem_ez_ia = NULL;
    double* D_mem_ey_i0 = NULL;
    double* D_mem_ey_ia = NULL;
    double* D_mem_ez_j0 = NULL;
    double* D_mem_ez_jb = NULL;
    double* D_mem_ex_j0 = NULL;
    double* D_mem_ex_jb = NULL;
    double* D_mem_ey_k0 = NULL;
    double* D_mem_ey_kc = NULL;
    double* D_mem_ex_k0 = NULL;
    double* D_mem_ex_kc = NULL;

    double* D_mem_hz_i0 = NULL;
    double* D_mem_hz_ia = NULL;
    double* D_mem_hy_i0 = NULL;
    double* D_mem_hy_ia = NULL;
    double* D_mem_hz_j0 = NULL;
    double* D_mem_hz_jb = NULL;
    double* D_mem_hx_j0 = NULL;
    double* D_mem_hx_jb = NULL;
    double* D_mem_hy_k0 = NULL;
    double* D_mem_hy_kc = NULL;
    double* D_mem_hx_k0 = NULL;
    double* D_mem_hx_kc = NULL;

    cudaMalloc((void**)&D_mem_ey_i0, (je - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double));
    cudaMalloc((void**)&D_mem_hz_i0, (je - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double));
    cudaMalloc((void**)&D_mem_ey_ia, (je - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double));
    cudaMalloc((void**)&D_mem_hz_ia, (je - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double));

    cudaMalloc((void**)&D_mem_ez_i0, (je - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double));
    cudaMalloc((void**)&D_mem_hy_i0, (je - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double));
    cudaMalloc((void**)&D_mem_ez_ia, (je - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double));
    cudaMalloc((void**)&D_mem_hy_ia, (je - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double));

    cudaMalloc((void**)&D_mem_ex_j0, (ie - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double));
    cudaMalloc((void**)&D_mem_hz_j0, (ie - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double));
    cudaMalloc((void**)&D_mem_ex_jb, (ie - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double));
    cudaMalloc((void**)&D_mem_hz_jb, (ie - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double));

    cudaMalloc((void**)&D_mem_ez_j0, (ie - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double));
    cudaMalloc((void**)&D_mem_hx_j0, (ie - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double));
    cudaMalloc((void**)&D_mem_ez_jb, (ie - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double));
    cudaMalloc((void**)&D_mem_hx_jb, (ie - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double));

    cudaMalloc((void**)&D_mem_ex_k0, (ie - 2 * u1) * (je - 2 * u1 + 1) * 4 * sizeof(double));
    cudaMalloc((void**)&D_mem_hy_k0, (ie - 2 * u1) * (je - 2 * u1 + 1) * 4 * sizeof(double));
    cudaMalloc((void**)&D_mem_ex_kc, (ie - 2 * u1) * (je - 2 * u1 + 1) * 4 * sizeof(double));
    cudaMalloc((void**)&D_mem_hy_kc, (ie - 2 * u1) * (je - 2 * u1 + 1) * 4 * sizeof(double));

    cudaMalloc((void**)&D_mem_ey_k0, (ie - 2 * u1 + 1) * (je - 2 * u1) * 4 * sizeof(double));
    cudaMalloc((void**)&D_mem_hx_k0, (ie - 2 * u1 + 1) * (je - 2 * u1) * 4 * sizeof(double));
    cudaMalloc((void**)&D_mem_ey_kc, (ie - 2 * u1 + 1) * (je - 2 * u1) * 4 * sizeof(double));
    cudaMalloc((void**)&D_mem_hx_kc, (ie - 2 * u1 + 1) * (je - 2 * u1) * 4 * sizeof(double));





    cudaMemcpy(D_mem_ey_i0, mem_ey_i0, (je - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(D_mem_hz_i0, mem_hz_i0, (je - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(D_mem_ey_ia, mem_ey_ia, (je - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(D_mem_hz_ia, mem_hz_ia, (je - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double), cudaMemcpyHostToDevice);

    cudaMemcpy(D_mem_ez_i0, mem_ez_i0, (je - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(D_mem_hy_i0, mem_hy_i0, (je - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(D_mem_ez_ia, mem_ez_ia, (je - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(D_mem_hy_ia, mem_hy_ia, (je - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double), cudaMemcpyHostToDevice);

    cudaMemcpy(D_mem_ex_j0, mem_ex_j0, (ie - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(D_mem_hz_j0, mem_hz_j0, (ie - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(D_mem_ex_jb, mem_ex_jb, (ie - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(D_mem_hz_jb, mem_hz_jb, (ie - 2 * u1) * (ke - 2 * u1 + 1) * 4 * sizeof(double), cudaMemcpyHostToDevice);

    cudaMemcpy(D_mem_ez_j0, mem_ez_j0, (ie - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(D_mem_hx_j0, mem_hx_j0, (ie - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(D_mem_ez_jb, mem_ez_jb, (ie - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(D_mem_hx_jb, mem_hx_jb, (ie - 2 * u1 + 1) * (ke - 2 * u1) * 4 * sizeof(double), cudaMemcpyHostToDevice);

    cudaMemcpy(D_mem_ex_k0, mem_ex_k0, (ie - 2 * u1) * (je - 2 * u1 + 1) * 4 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(D_mem_hy_k0, mem_hy_k0, (ie - 2 * u1) * (je - 2 * u1 + 1) * 4 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(D_mem_ex_kc, mem_ex_kc, (ie - 2 * u1) * (je - 2 * u1 + 1) * 4 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(D_mem_hy_kc, mem_hy_kc, (ie - 2 * u1) * (je - 2 * u1 + 1) * 4 * sizeof(double), cudaMemcpyHostToDevice);

    cudaMemcpy(D_mem_ey_k0, mem_ey_k0, (ie - 2 * u1 + 1) * (je - 2 * u1) * 4 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(D_mem_hx_k0, mem_hx_k0, (ie - 2 * u1 + 1) * (je - 2 * u1) * 4 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(D_mem_ey_kc, mem_ey_kc, (ie - 2 * u1 + 1) * (je - 2 * u1) * 4 * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(D_mem_hx_kc, mem_hx_kc, (ie - 2 * u1 + 1) * (je - 2 * u1) * 4 * sizeof(double), cudaMemcpyHostToDevice);
#endif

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
    const int d2_plasma_k_start_in_tf = d2_plasma_layer_edges_in_tf[0];
    const int d2_plasma_layer2_k_start_in_tf = d2_plasma_layer_edges_in_tf[1];
    const int d2_plasma_layer3_k_start_in_tf = d2_plasma_layer_edges_in_tf[2];
    const int d2_plasma_k_end_in_tf = d2_plasma_layer_edges_in_tf[3];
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
    const int d2_plasma_layer2_ks = d2_tf_sf_boundary_k_bottom + d2_plasma_layer2_k_start_in_tf;
    const int d2_plasma_layer3_ks = d2_tf_sf_boundary_k_bottom + d2_plasma_layer3_k_start_in_tf;
    const int d2_plasma_layer_ke = d2_tf_sf_boundary_k_bottom + d2_plasma_k_end_in_tf;
    std::cout << "2D plasma layers (grid k, one-based): "
        << d2_plasma_layer_ks << ":" << d2_plasma_layer2_ks - 1 << " Ne=" << d2_Ne0
        << ", " << d2_plasma_layer2_ks << ":" << d2_plasma_layer3_ks - 1
        << " Ne=" << d2_Ne0 * d2_plasma_density_scale_2
        << ", " << d2_plasma_layer3_ks << ":" << d2_plasma_layer_ke
        << " Ne=" << d2_Ne0 * d2_plasma_density_scale_3 << std::endl;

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
    const double d2_Cjxj = exp(-d2_v * d2_dt);
    const double d2_Cjxex = eps0 * d2_wp * d2_wp * exp(-d2_v * d2_dt / 2.0) * d2_dt;
    const double d2_Ceyjy = -d2_dt / eps0;
    const double d2_Cjyj = d2_Cjxj;
    const double d2_Cjyey = d2_Cjxex;
    const double d2_Cezjz = -d2_dt / eps0;
    const double d2_Cjzj = d2_Cjxj;
    const double d2_Cjzez = d2_Cjxex;
    const double d2_Cexhy_p = -d2_dt / eps0 / d2_dz / (cos(d2_theta) * cos(d2_theta));
    const double d2_Cexhz_p = d2_dt / eps0 / d2_dy / (sin(d2_theta) * sin(d2_theta));
    const double d2_Chyex_p = -d2_dt / mu0 / d2_dz;
    const double d2_Chzex_p = d2_dt / mu0 / d2_dz;
    const double d2_Chxey_p = d2_dt / mu0 / d2_dz / (cos(d2_theta) * cos(d2_theta));
    const double d2_Chxez_p = -d2_dt / mu0 / d2_dy / (sin(d2_theta) * sin(d2_theta));
    const double d2_Ceyhx_p = d2_dt / eps0 / d2_dz;
    const double d2_Cezhx_p = -d2_dt / eps0 / d2_dy;
    const double d2_Cexjx_p = -d2_dt / eps0 / (cos(d2_theta) * cos(d2_theta));
    const double d2_Cjxj_p = d2_Cjxj;
    const double d2_Cjxex_p = d2_Cjxex;
    const double d2_Ceyjy_p = -d2_dt / eps0;
    const double d2_Cjyj_p = d2_Cjxj;
    const double d2_Cjyey_p = d2_Cjxex;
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
    d2_aux_cfg.plasma_layer2_ks = d2_plasma_layer2_ks - 1;
    d2_aux_cfg.plasma_layer3_ks = d2_plasma_layer3_ks - 1;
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
    d2_aux_cfg.Cjxj_p = d2_Cjxj_p;
    d2_aux_cfg.Cjxex_p = d2_Cjxex_p;
    d2_aux_cfg.Ceyjy_p = d2_Ceyjy_p;
    d2_aux_cfg.Cjyj_p = d2_Cjyj_p;
    d2_aux_cfg.Cjyey_p = d2_Cjyey_p;
    d2_aux_cfg.Cezjz = d2_Cezjz;
    d2_aux_cfg.Cjzj = d2_Cjzj;
    d2_aux_cfg.Cjzez = d2_Cjzez;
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
    if (d3_plasma_k_end_for_projection < d3_plasma_k_start_for_projection) {
        d3_plasma_k_start_for_projection = k0;
        d3_plasma_k_end_for_projection = kc;
    }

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

    cudaMalloc((void**)&eyi0, sftf_x1_count * sizeof(double));
    cudaMalloc((void**)&hzi0, sftf_x1_count * sizeof(double));
    cudaMalloc((void**)&eyia, sftf_x1_count * sizeof(double));
    cudaMalloc((void**)&hzia, sftf_x1_count * sizeof(double));

    cudaMalloc((void**)&ezi0, sftf_x2_count * sizeof(double));
    cudaMalloc((void**)&hyi0, sftf_x2_count * sizeof(double));
    cudaMalloc((void**)&ezia, sftf_x2_count * sizeof(double));
    cudaMalloc((void**)&hyia, sftf_x2_count * sizeof(double));

    cudaMalloc((void**)&exj0, sftf_y1_count * sizeof(double));
    cudaMalloc((void**)&hzj0, sftf_y1_count * sizeof(double));
    cudaMalloc((void**)&exjb, sftf_y1_count * sizeof(double));
    cudaMalloc((void**)&hzjb, sftf_y1_count * sizeof(double));

    cudaMalloc((void**)&ezj0, sftf_y2_count * sizeof(double));
    cudaMalloc((void**)&hxj0, sftf_y2_count * sizeof(double));
    cudaMalloc((void**)&ezjb, sftf_y2_count * sizeof(double));
    cudaMalloc((void**)&hxjb, sftf_y2_count * sizeof(double));

    cudaMalloc((void**)&exk0, sftf_z1_count * sizeof(double));
    cudaMalloc((void**)&hyk0, sftf_z1_count * sizeof(double));
    cudaMalloc((void**)&exkc, sftf_z1_count * sizeof(double));
    cudaMalloc((void**)&hykc, sftf_z1_count * sizeof(double));

    cudaMalloc((void**)&eyk0, sftf_z2_count * sizeof(double));
    cudaMalloc((void**)&hxk0, sftf_z2_count * sizeof(double));
    cudaMalloc((void**)&eykc, sftf_z2_count * sizeof(double));
    cudaMalloc((void**)&hxkc, sftf_z2_count * sizeof(double));

    cudaMemset(eyi0, 0, sftf_x1_count * sizeof(double));
    cudaMemset(hzi0, 0, sftf_x1_count * sizeof(double));
    cudaMemset(eyia, 0, sftf_x1_count * sizeof(double));
    cudaMemset(hzia, 0, sftf_x1_count * sizeof(double));

    cudaMemset(ezi0, 0, sftf_x2_count * sizeof(double));
    cudaMemset(hyi0, 0, sftf_x2_count * sizeof(double));
    cudaMemset(ezia, 0, sftf_x2_count * sizeof(double));
    cudaMemset(hyia, 0, sftf_x2_count * sizeof(double));

    cudaMemset(exj0, 0, sftf_y1_count * sizeof(double));
    cudaMemset(hzj0, 0, sftf_y1_count * sizeof(double));
    cudaMemset(exjb, 0, sftf_y1_count * sizeof(double));
    cudaMemset(hzjb, 0, sftf_y1_count * sizeof(double));

    cudaMemset(ezj0, 0, sftf_y2_count * sizeof(double));
    cudaMemset(hxj0, 0, sftf_y2_count * sizeof(double));
    cudaMemset(ezjb, 0, sftf_y2_count * sizeof(double));
    cudaMemset(hxjb, 0, sftf_y2_count * sizeof(double));

    cudaMemset(exk0, 0, sftf_z1_count * sizeof(double));
    cudaMemset(hyk0, 0, sftf_z1_count * sizeof(double));
    cudaMemset(exkc, 0, sftf_z1_count * sizeof(double));
    cudaMemset(hykc, 0, sftf_z1_count * sizeof(double));

    cudaMemset(eyk0, 0, sftf_z2_count * sizeof(double));
    cudaMemset(hxk0, 0, sftf_z2_count * sizeof(double));
    cudaMemset(eykc, 0, sftf_z2_count * sizeof(double));
    cudaMemset(hxkc, 0, sftf_z2_count * sizeof(double));

    // 第十六部分：提取各种场分量中不同介质类型的节点坐标
// 首先定义存储各种介质类型索引的结构
    struct MaterialIndices {
        std::vector<int> i_idx;  // i坐标
        std::vector<int> j_idx;  // j坐标
        std::vector<int> k_idx;  // k坐标
        int count;  // 节点数量
    };

    // 为每个场分量定义不同介质类型的索引
    // ex场分量
    MaterialIndices U_ex, P_ex, V_ex, M_ex;
    MaterialIndices U_ey, P_ey, V_ey, M_ey;
    MaterialIndices U_ez, P_ez, V_ez, M_ez;
    MaterialIndices U_hx, P_hx, V_hx, M_hx;
    MaterialIndices U_hy, P_hy, V_hy, M_hy;
    MaterialIndices U_hz, P_hz, V_hz, M_hz;

    // 提取obj_ex中不同介质类型的节点坐标
    for (int i = 0; i < ie_tot; i++) {
        for (int j = 0; j < jh_tot; j++) {
            for (int k = 0; k < kh_tot; k++) {
                int idx = i * jh_tot * kh_tot + j * kh_tot + k;
                int obj_val = obj_ex[idx];

                if (obj_val == Unum) {
                    U_ex.i_idx.push_back(i);
                    U_ex.j_idx.push_back(j);
                    U_ex.k_idx.push_back(k);
                }
                else if (obj_val == Pnum) {
                    P_ex.i_idx.push_back(i);
                    P_ex.j_idx.push_back(j);
                    P_ex.k_idx.push_back(k);
                }
                else if (obj_val == Vnum) {
                    V_ex.i_idx.push_back(i);
                    V_ex.j_idx.push_back(j);
                    V_ex.k_idx.push_back(k);
                }
                else if (obj_val == Mnum) {
                    M_ex.i_idx.push_back(i);
                    M_ex.j_idx.push_back(j);
                    M_ex.k_idx.push_back(k);
                }
            }
        }
    }
    U_ex.count = U_ex.i_idx.size();
    P_ex.count = P_ex.i_idx.size();
    V_ex.count = V_ex.i_idx.size();
    M_ex.count = M_ex.i_idx.size();




    // 为等离子体节点分配phx数组（初始化为0）
    double* phx = new double[P_ex.count]();

    // 提取obj_ey中不同介质类型的节点坐标
    for (int i = 0; i < ih_tot; i++) {
        for (int j = 0; j < je_tot; j++) {
            for (int k = 0; k < kh_tot; k++) {
                int idx = i * je_tot * kh_tot + j * kh_tot + k;
                int obj_val = obj_ey[idx];

                if (obj_val == Unum) {
                    U_ey.i_idx.push_back(i);
                    U_ey.j_idx.push_back(j);
                    U_ey.k_idx.push_back(k);
                }
                else if (obj_val == Pnum) {
                    P_ey.i_idx.push_back(i);
                    P_ey.j_idx.push_back(j);
                    P_ey.k_idx.push_back(k);
                }
                else if (obj_val == Vnum) {
                    V_ey.i_idx.push_back(i);
                    V_ey.j_idx.push_back(j);
                    V_ey.k_idx.push_back(k);
                }
                else if (obj_val == Mnum) {
                    M_ey.i_idx.push_back(i);
                    M_ey.j_idx.push_back(j);
                    M_ey.k_idx.push_back(k);
                }
            }
        }
    }
    U_ey.count = U_ey.i_idx.size();
    P_ey.count = P_ey.i_idx.size();
    V_ey.count = V_ey.i_idx.size();
    M_ey.count = M_ey.i_idx.size();



    // 为等离子体节点分配phy数组（初始化为0）
    double* phy = new double[P_ey.count]();

    // 提取obj_ez中不同介质类型的节点坐标
    for (int i = 0; i < ih_tot; i++) {
        for (int j = 0; j < jh_tot; j++) {
            for (int k = 0; k < ke_tot; k++) {
                int idx = i * jh_tot * ke_tot + j * ke_tot + k;
                int obj_val = obj_ez[idx];

                if (obj_val == Unum) {
                    U_ez.i_idx.push_back(i);
                    U_ez.j_idx.push_back(j);
                    U_ez.k_idx.push_back(k);
                }
                else if (obj_val == Pnum) {
                    P_ez.i_idx.push_back(i);
                    P_ez.j_idx.push_back(j);
                    P_ez.k_idx.push_back(k);
                }
                else if (obj_val == Vnum) {
                    V_ez.i_idx.push_back(i);
                    V_ez.j_idx.push_back(j);
                    V_ez.k_idx.push_back(k);
                }
                else if (obj_val == Mnum) {
                    M_ez.i_idx.push_back(i);
                    M_ez.j_idx.push_back(j);
                    M_ez.k_idx.push_back(k);
                }
            }
        }
    }
    U_ez.count = U_ez.i_idx.size();
    P_ez.count = P_ez.i_idx.size();
    V_ez.count = V_ez.i_idx.size();
    M_ez.count = M_ez.i_idx.size();




    // 提取obj_hx中不同介质类型的节点坐标
    for (int i = 0; i < ih_tot; i++) {
        for (int j = 0; j < je_tot; j++) {
            for (int k = 0; k < ke_tot; k++) {
                int idx = i * je_tot * ke_tot + j * ke_tot + k;
                int obj_val = obj_hx[idx];

                if (obj_val == Unum) {
                    U_hx.i_idx.push_back(i);
                    U_hx.j_idx.push_back(j);
                    U_hx.k_idx.push_back(k);
                }
                else if (obj_val == Pnum) {
                    P_hx.i_idx.push_back(i);
                    P_hx.j_idx.push_back(j);
                    P_hx.k_idx.push_back(k);
                }
                else if (obj_val == Vnum) {
                    V_hx.i_idx.push_back(i);
                    V_hx.j_idx.push_back(j);
                    V_hx.k_idx.push_back(k);
                }
                else if (obj_val == Mnum) {
                    M_hx.i_idx.push_back(i);
                    M_hx.j_idx.push_back(j);
                    M_hx.k_idx.push_back(k);
                }
            }
        }
    }
    U_hx.count = U_hx.i_idx.size();
    P_hx.count = P_hx.i_idx.size();
    V_hx.count = V_hx.i_idx.size();
    M_hx.count = M_hx.i_idx.size();





    // 提取obj_hy中不同介质类型的节点坐标
    for (int i = 0; i < ie_tot; i++) {
        for (int j = 0; j < jh_tot; j++) {
            for (int k = 0; k < ke_tot; k++) {
                int idx = i * jh_tot * ke_tot + j * ke_tot + k;
                int obj_val = obj_hy[idx];

                if (obj_val == Unum) {
                    U_hy.i_idx.push_back(i);
                    U_hy.j_idx.push_back(j);
                    U_hy.k_idx.push_back(k);
                }
                else if (obj_val == Pnum) {
                    P_hy.i_idx.push_back(i);
                    P_hy.j_idx.push_back(j);
                    P_hy.k_idx.push_back(k);
                }
                else if (obj_val == Vnum) {
                    V_hy.i_idx.push_back(i);
                    V_hy.j_idx.push_back(j);
                    V_hy.k_idx.push_back(k);
                }
                else if (obj_val == Mnum) {
                    M_hy.i_idx.push_back(i);
                    M_hy.j_idx.push_back(j);
                    M_hy.k_idx.push_back(k);
                }
            }
        }
    }
    U_hy.count = U_hy.i_idx.size();
    P_hy.count = P_hy.i_idx.size();
    V_hy.count = V_hy.i_idx.size();
    M_hy.count = M_hy.i_idx.size();

    // 提取obj_hz中不同介质类型的节点坐标
    for (int i = 0; i < ie_tot; i++) {
        for (int j = 0; j < je_tot; j++) {
            for (int k = 0; k < kh_tot; k++) {
                int idx = i * je_tot * kh_tot + j * kh_tot + k;
                int obj_val = obj_hz[idx];

                if (obj_val == Unum) {
                    U_hz.i_idx.push_back(i);
                    U_hz.j_idx.push_back(j);
                    U_hz.k_idx.push_back(k);
                }
                else if (obj_val == Pnum) {
                    P_hz.i_idx.push_back(i);
                    P_hz.j_idx.push_back(j);
                    P_hz.k_idx.push_back(k);
                }
                else if (obj_val == Vnum) {
                    V_hz.i_idx.push_back(i);
                    V_hz.j_idx.push_back(j);
                    V_hz.k_idx.push_back(k);
                }
                else if (obj_val == Mnum) {
                    M_hz.i_idx.push_back(i);
                    M_hz.j_idx.push_back(j);
                    M_hz.k_idx.push_back(k);
                }
            }
        }
    }
    U_hz.count = U_hz.i_idx.size();
    P_hz.count = P_hz.i_idx.size();
    V_hz.count = V_hz.i_idx.size();
    M_hz.count = M_hz.i_idx.size();

    int* d_Ui_ex = nullptr;
    int* d_Uj_ex = nullptr;
    int* d_Uk_ex = nullptr;

    // 分配GPU内存
    size_t U_ex_size = U_ex.i_idx.size() * sizeof(int);
    CHECK_CUDA_ERROR(cudaMalloc(&d_Ui_ex, U_ex_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Uj_ex, U_ex_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Uk_ex, U_ex_size));

    // 复制数据到GPU并添加错误检查
    CHECK_CUDA_ERROR(cudaMemcpy(d_Ui_ex, U_ex.i_idx.data(), U_ex_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Uj_ex, U_ex.j_idx.data(), U_ex_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Uk_ex, U_ex.k_idx.data(), U_ex_size, cudaMemcpyHostToDevice));


    int* d_Vi_ex = nullptr;
    int* d_Vj_ex = nullptr;
    int* d_Vk_ex = nullptr;

    // 分配GPU内存
    size_t V_ex_size = V_ex.i_idx.size() * sizeof(int);
    CHECK_CUDA_ERROR(cudaMalloc(&d_Vi_ex, V_ex_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Vj_ex, V_ex_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Vk_ex, V_ex_size));

    // 复制数据到GPU并添加错误检查
    CHECK_CUDA_ERROR(cudaMemcpy(d_Vi_ex, V_ex.i_idx.data(), V_ex_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Vj_ex, V_ex.j_idx.data(), V_ex_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Vk_ex, V_ex.k_idx.data(), V_ex_size, cudaMemcpyHostToDevice));

    int* d_Mi_ex = nullptr;
    int* d_Mj_ex = nullptr;
    int* d_Mk_ex = nullptr;

    // 分配GPU内存
    size_t M_ex_size = M_ex.i_idx.size() * sizeof(int);
    CHECK_CUDA_ERROR(cudaMalloc(&d_Mi_ex, M_ex_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Mj_ex, M_ex_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Mk_ex, M_ex_size));

    // 复制数据到GPU并添加错误检查
    CHECK_CUDA_ERROR(cudaMemcpy(d_Mi_ex, M_ex.i_idx.data(), M_ex_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Mj_ex, M_ex.j_idx.data(), M_ex_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Mk_ex, M_ex.k_idx.data(), M_ex_size, cudaMemcpyHostToDevice));



    int* d_Ui_ey = nullptr;
    int* d_Uj_ey = nullptr;
    int* d_Uk_ey = nullptr;

    // 分配GPU内存
    size_t U_ey_size = U_ey.i_idx.size() * sizeof(int);
    CHECK_CUDA_ERROR(cudaMalloc(&d_Ui_ey, U_ey_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Uj_ey, U_ey_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Uk_ey, U_ey_size));

    // 复制数据到GPU
    CHECK_CUDA_ERROR(cudaMemcpy(d_Ui_ey, U_ey.i_idx.data(), U_ey_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Uj_ey, U_ey.j_idx.data(), U_ey_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Uk_ey, U_ey.k_idx.data(), U_ey_size, cudaMemcpyHostToDevice));


    int* d_Vi_ey = nullptr;
    int* d_Vj_ey = nullptr;
    int* d_Vk_ey = nullptr;

    // 分配GPU内存
    size_t V_ey_size = V_ey.i_idx.size() * sizeof(int);
    CHECK_CUDA_ERROR(cudaMalloc(&d_Vi_ey, V_ey_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Vj_ey, V_ey_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Vk_ey, V_ey_size));

    // 复制数据到GPU
    CHECK_CUDA_ERROR(cudaMemcpy(d_Vi_ey, V_ey.i_idx.data(), V_ey_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Vj_ey, V_ey.j_idx.data(), V_ey_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Vk_ey, V_ey.k_idx.data(), V_ey_size, cudaMemcpyHostToDevice));

    int* d_Mi_ey = nullptr;
    int* d_Mj_ey = nullptr;
    int* d_Mk_ey = nullptr;

    // 分配GPU内存
    size_t M_ey_size = M_ey.i_idx.size() * sizeof(int);
    CHECK_CUDA_ERROR(cudaMalloc(&d_Mi_ey, M_ey_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Mj_ey, M_ey_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Mk_ey, M_ey_size));

    // 复制数据到GPU
    CHECK_CUDA_ERROR(cudaMemcpy(d_Mi_ey, M_ey.i_idx.data(), M_ey_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Mj_ey, M_ey.j_idx.data(), M_ey_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Mk_ey, M_ey.k_idx.data(), M_ey_size, cudaMemcpyHostToDevice));


    int* d_Ui_ez = nullptr;
    int* d_Uj_ez = nullptr;
    int* d_Uk_ez = nullptr;

    // 分配GPU内存
    size_t U_ez_size = U_ez.i_idx.size() * sizeof(int);
    CHECK_CUDA_ERROR(cudaMalloc(&d_Ui_ez, U_ez_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Uj_ez, U_ez_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Uk_ez, U_ez_size));

    // 复制数据到GPU
    CHECK_CUDA_ERROR(cudaMemcpy(d_Ui_ez, U_ez.i_idx.data(), U_ez_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Uj_ez, U_ez.j_idx.data(), U_ez_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Uk_ez, U_ez.k_idx.data(), U_ez_size, cudaMemcpyHostToDevice));


    int* d_Vi_ez = nullptr;
    int* d_Vj_ez = nullptr;
    int* d_Vk_ez = nullptr;

    // 分配GPU内存
    size_t V_ez_size = V_ez.i_idx.size() * sizeof(int);
    CHECK_CUDA_ERROR(cudaMalloc(&d_Vi_ez, V_ez_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Vj_ez, V_ez_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Vk_ez, V_ez_size));

    // 复制数据到GPU
    CHECK_CUDA_ERROR(cudaMemcpy(d_Vi_ez, V_ez.i_idx.data(), V_ez_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Vj_ez, V_ez.j_idx.data(), V_ez_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Vk_ez, V_ez.k_idx.data(), V_ez_size, cudaMemcpyHostToDevice));

    int* d_Mi_ez = nullptr;
    int* d_Mj_ez = nullptr;
    int* d_Mk_ez = nullptr;

    // 分配GPU内存
    size_t M_ez_size = M_ez.i_idx.size() * sizeof(int);
    CHECK_CUDA_ERROR(cudaMalloc(&d_Mi_ez, M_ez_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Mj_ez, M_ez_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Mk_ez, M_ez_size));

    // 复制数据到GPU
    CHECK_CUDA_ERROR(cudaMemcpy(d_Mi_ez, M_ez.i_idx.data(), M_ez_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Mj_ez, M_ez.j_idx.data(), M_ez_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Mk_ez, M_ez.k_idx.data(), M_ez_size, cudaMemcpyHostToDevice));


    int* d_Ui_hx = nullptr;
    int* d_Uj_hx = nullptr;
    int* d_Uk_hx = nullptr;

    // 分配GPU内存
    size_t U_hx_size = U_hx.i_idx.size() * sizeof(int);
    CHECK_CUDA_ERROR(cudaMalloc(&d_Ui_hx, U_hx_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Uj_hx, U_hx_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Uk_hx, U_hx_size));

    // 复制数据到GPU
    CHECK_CUDA_ERROR(cudaMemcpy(d_Ui_hx, U_hx.i_idx.data(), U_hx_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Uj_hx, U_hx.j_idx.data(), U_hx_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Uk_hx, U_hx.k_idx.data(), U_hx_size, cudaMemcpyHostToDevice));


    int* d_Vi_hx = nullptr;
    int* d_Vj_hx = nullptr;
    int* d_Vk_hx = nullptr;

    // 分配GPU内存
    size_t V_hx_size = V_hx.i_idx.size() * sizeof(int);
    CHECK_CUDA_ERROR(cudaMalloc(&d_Vi_hx, V_hx_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Vj_hx, V_hx_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Vk_hx, V_hx_size));

    // 复制数据到GPU
    CHECK_CUDA_ERROR(cudaMemcpy(d_Vi_hx, V_hx.i_idx.data(), V_hx_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Vj_hx, V_hx.j_idx.data(), V_hx_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Vk_hx, V_hx.k_idx.data(), V_hx_size, cudaMemcpyHostToDevice));

    int* d_Mi_hx = nullptr;
    int* d_Mj_hx = nullptr;
    int* d_Mk_hx = nullptr;

    // 分配GPU内存
    size_t M_hx_size = M_hx.i_idx.size() * sizeof(int);
    CHECK_CUDA_ERROR(cudaMalloc(&d_Mi_hx, M_hx_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Mj_hx, M_hx_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Mk_hx, M_hx_size));

    // 复制数据到GPU
    CHECK_CUDA_ERROR(cudaMemcpy(d_Mi_hx, M_hx.i_idx.data(), M_hx_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Mj_hx, M_hx.j_idx.data(), M_hx_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Mk_hx, M_hx.k_idx.data(), M_hx_size, cudaMemcpyHostToDevice));



    int* d_Ui_hy = nullptr;
    int* d_Uj_hy = nullptr;
    int* d_Uk_hy = nullptr;

    // 分配GPU内存
    size_t U_hy_size = U_hy.i_idx.size() * sizeof(int);
    CHECK_CUDA_ERROR(cudaMalloc(&d_Ui_hy, U_hy_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Uj_hy, U_hy_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Uk_hy, U_hy_size));

    // 复制数据到GPU
    CHECK_CUDA_ERROR(cudaMemcpy(d_Ui_hy, U_hy.i_idx.data(), U_hy_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Uj_hy, U_hy.j_idx.data(), U_hy_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Uk_hy, U_hy.k_idx.data(), U_hy_size, cudaMemcpyHostToDevice));


    int* d_Vi_hy = nullptr;
    int* d_Vj_hy = nullptr;
    int* d_Vk_hy = nullptr;

    // 分配GPU内存
    size_t V_hy_size = V_hy.i_idx.size() * sizeof(int);
    CHECK_CUDA_ERROR(cudaMalloc(&d_Vi_hy, V_hy_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Vj_hy, V_hy_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Vk_hy, V_hy_size));

    // 复制数据到GPU
    CHECK_CUDA_ERROR(cudaMemcpy(d_Vi_hy, V_hy.i_idx.data(), V_hy_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Vj_hy, V_hy.j_idx.data(), V_hy_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Vk_hy, V_hy.k_idx.data(), V_hy_size, cudaMemcpyHostToDevice));

    int* d_Mi_hy = nullptr;
    int* d_Mj_hy = nullptr;
    int* d_Mk_hy = nullptr;

    // 分配GPU内存
    size_t M_hy_size = M_hy.i_idx.size() * sizeof(int);
    CHECK_CUDA_ERROR(cudaMalloc(&d_Mi_hy, M_hy_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Mj_hy, M_hy_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Mk_hy, M_hy_size));

    // 复制数据到GPU
    CHECK_CUDA_ERROR(cudaMemcpy(d_Mi_hy, M_hy.i_idx.data(), M_hy_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Mj_hy, M_hy.j_idx.data(), M_hy_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Mk_hy, M_hy.k_idx.data(), M_hy_size, cudaMemcpyHostToDevice));

    int* d_Ui_hz = nullptr;
    int* d_Uj_hz = nullptr;
    int* d_Uk_hz = nullptr;

    // 分配GPU内存
    size_t U_hz_size = U_hz.i_idx.size() * sizeof(int);
    CHECK_CUDA_ERROR(cudaMalloc(&d_Ui_hz, U_hz_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Uj_hz, U_hz_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Uk_hz, U_hz_size));

    // 复制数据到GPU
    CHECK_CUDA_ERROR(cudaMemcpy(d_Ui_hz, U_hz.i_idx.data(), U_hz_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Uj_hz, U_hz.j_idx.data(), U_hz_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Uk_hz, U_hz.k_idx.data(), U_hz_size, cudaMemcpyHostToDevice));


    int* d_Vi_hz = nullptr;
    int* d_Vj_hz = nullptr;
    int* d_Vk_hz = nullptr;

    // 分配GPU内存
    size_t V_hz_size = V_hz.i_idx.size() * sizeof(int);
    CHECK_CUDA_ERROR(cudaMalloc(&d_Vi_hz, V_hz_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Vj_hz, V_hz_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Vk_hz, V_hz_size));

    // 复制数据到GPU
    CHECK_CUDA_ERROR(cudaMemcpy(d_Vi_hz, V_hz.i_idx.data(), V_hz_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Vj_hz, V_hz.j_idx.data(), V_hz_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Vk_hz, V_hz.k_idx.data(), V_hz_size, cudaMemcpyHostToDevice));

    int* d_Mi_hz = nullptr;
    int* d_Mj_hz = nullptr;
    int* d_Mk_hz = nullptr;

    // 分配GPU内存
    size_t M_hz_size = M_hz.i_idx.size() * sizeof(int);
    CHECK_CUDA_ERROR(cudaMalloc(&d_Mi_hz, M_hz_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Mj_hz, M_hz_size));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Mk_hz, M_hz_size));

    // 复制数据到GPU
    CHECK_CUDA_ERROR(cudaMemcpy(d_Mi_hz, M_hz.i_idx.data(), M_hz_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Mj_hz, M_hz.j_idx.data(), M_hz_size, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_Mk_hz, M_hz.k_idx.data(), M_hz_size, cudaMemcpyHostToDevice));


    // ==========================================
    // 1. Plasma Ex 分量 (P_ex)
    // ==========================================
    P_ex.count = P_ex.i_idx.size();
    size_t P_ex_size = P_ex.count * sizeof(int);
    size_t P_ex_size_double = P_ex.count * sizeof(double);
    // 1. Plasma Ex (P_ex)
    int* d_Pi_ex = nullptr;
    int* d_Pj_ex = nullptr;
    int* d_Pk_ex = nullptr;

    // 2. Plasma Ey (P_ey)
  /*  int* d_Pi_ey = nullptr;
    int* d_Pj_ey = nullptr;
    int* d_Pk_ey = nullptr;*/

    // 3. Plasma Ez (P_ez)
    int* d_Pi_ez = nullptr;
    int* d_Pj_ez = nullptr;
    int* d_Pk_ez = nullptr;

    // 4. Plasma Hx (P_hx)
    int* d_Pi_hx = nullptr;
    int* d_Pj_hx = nullptr;
    int* d_Pk_hx = nullptr;

    // 5. Plasma Hy (P_hy)
    int* d_Pi_hy = nullptr;
    int* d_Pj_hy = nullptr;
    int* d_Pk_hy = nullptr;

    // 6. Plasma Hz (P_hz)
    int* d_Pi_hz = nullptr;
    int* d_Pj_hz = nullptr;
    int* d_Pk_hz = nullptr;

    double* phx_h = nullptr;
    double* phy_h = nullptr;
    double* phz_h = nullptr;

    if (P_ex_size > 0) {
        CHECK_CUDA_ERROR(cudaMalloc(&d_Pi_ex, P_ex_size));
        CHECK_CUDA_ERROR(cudaMalloc(&d_Pj_ex, P_ex_size));
        CHECK_CUDA_ERROR(cudaMalloc(&d_Pk_ex, P_ex_size));
        CHECK_CUDA_ERROR(cudaMalloc(&phx_h, P_ex_size_double));
        CHECK_CUDA_ERROR(cudaMemcpy(d_Pi_ex, P_ex.i_idx.data(), P_ex_size, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_Pj_ex, P_ex.j_idx.data(), P_ex_size, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_Pk_ex, P_ex.k_idx.data(), P_ex_size, cudaMemcpyHostToDevice));
        cudaMemset(phx_h, 0, P_ex_size_double);

    }

    // ==========================================
    // 2. Plasma Ey 分量 (P_ey)
    // ==========================================

    //size_t P_ey_size = P_ey.count * sizeof(int);

    //if (P_ey_size > 0) {
    //    CHECK_CUDA_ERROR(cudaMalloc(&d_Pi_ey, P_ey_size));
    //    CHECK_CUDA_ERROR(cudaMalloc(&d_Pj_ey, P_ey_size));
    //    CHECK_CUDA_ERROR(cudaMalloc(&d_Pk_ey, P_ey_size));
    //    CHECK_CUDA_ERROR(cudaMalloc(&phy_h, P_ey_size));
    //    CHECK_CUDA_ERROR(cudaMemcpy(d_Pi_ey, P_ey.i_idx.data(), P_ey_size, cudaMemcpyHostToDevice));
    //    CHECK_CUDA_ERROR(cudaMemcpy(d_Pj_ey, P_ey.j_idx.data(), P_ey_size, cudaMemcpyHostToDevice));
    //    CHECK_CUDA_ERROR(cudaMemcpy(d_Pk_ey, P_ey.k_idx.data(), P_ey_size, cudaMemcpyHostToDevice));
    //   cudaMemset(phy_h, 0, P_ey_size);
    //
    //}
    int* d_Pi_ey = nullptr;
    int* d_Pj_ey = nullptr;
    int* d_Pk_ey = nullptr;
    double* d_phy = nullptr;
    P_ey.count = P_ey.i_idx.size();
    size_t P_ey_idx_size = P_ey.count * sizeof(int);
    size_t P_ey_data_size = P_ey.count * sizeof(double); // <--- 修正点 1

    if (P_ey.count > 0) {
        CHECK_CUDA_ERROR(cudaMalloc(&d_Pi_ey, P_ey_idx_size));
        CHECK_CUDA_ERROR(cudaMalloc(&d_Pj_ey, P_ey_idx_size));
        CHECK_CUDA_ERROR(cudaMalloc(&d_Pk_ey, P_ey_idx_size));

        // 给 double 数组分配正确的大小
        CHECK_CUDA_ERROR(cudaMalloc(&d_phy, P_ey_data_size));

        CHECK_CUDA_ERROR(cudaMemcpy(d_Pi_ey, P_ey.i_idx.data(), P_ey_idx_size, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_Pj_ey, P_ey.j_idx.data(), P_ey_idx_size, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_Pk_ey, P_ey.k_idx.data(), P_ey_idx_size, cudaMemcpyHostToDevice));

        CHECK_CUDA_ERROR(cudaMemset(d_phy, 0, P_ey_data_size));
    }
    // ==========================================
    // 3. Plasma Ez 分量 (P_ez)
    P_ez.count = P_ez.i_idx.size();
    size_t P_ez_size = P_ez.count * sizeof(int);
    size_t P_ez_data_size = P_ez.count * sizeof(double);
    if (P_ez_size > 0) {
        CHECK_CUDA_ERROR(cudaMalloc(&d_Pi_ez, P_ez_size));
        CHECK_CUDA_ERROR(cudaMalloc(&d_Pj_ez, P_ez_size));
        CHECK_CUDA_ERROR(cudaMalloc(&d_Pk_ez, P_ez_size));
        CHECK_CUDA_ERROR(cudaMalloc(&phz_h, P_ez_data_size));
        CHECK_CUDA_ERROR(cudaMemcpy(d_Pi_ez, P_ez.i_idx.data(), P_ez_size, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_Pj_ez, P_ez.j_idx.data(), P_ez_size, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_Pk_ez, P_ez.k_idx.data(), P_ez_size, cudaMemcpyHostToDevice));

        cudaMemset(phz_h, 0, P_ez_data_size);

    }

    // ==========================================
    // 4. Plasma Hx 分量 (P_hx)
    // ==========================================

    size_t P_hx_size = P_hx.count * sizeof(int);

    if (P_hx_size > 0) {
        CHECK_CUDA_ERROR(cudaMalloc(&d_Pi_hx, P_hx_size));
        CHECK_CUDA_ERROR(cudaMalloc(&d_Pj_hx, P_hx_size));
        CHECK_CUDA_ERROR(cudaMalloc(&d_Pk_hx, P_hx_size));

        CHECK_CUDA_ERROR(cudaMemcpy(d_Pi_hx, P_hx.i_idx.data(), P_hx_size, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_Pj_hx, P_hx.j_idx.data(), P_hx_size, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_Pk_hx, P_hx.k_idx.data(), P_hx_size, cudaMemcpyHostToDevice));
    }

    // ==========================================
    // 5. Plasma Hy 分量 (P_hy)
    // ==========================================

    size_t P_hy_size = P_hy.count * sizeof(int);

    if (P_hy_size > 0) {
        CHECK_CUDA_ERROR(cudaMalloc(&d_Pi_hy, P_hy_size));
        CHECK_CUDA_ERROR(cudaMalloc(&d_Pj_hy, P_hy_size));
        CHECK_CUDA_ERROR(cudaMalloc(&d_Pk_hy, P_hy_size));

        CHECK_CUDA_ERROR(cudaMemcpy(d_Pi_hy, P_hy.i_idx.data(), P_hy_size, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_Pj_hy, P_hy.j_idx.data(), P_hy_size, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_Pk_hy, P_hy.k_idx.data(), P_hy_size, cudaMemcpyHostToDevice));
    }

    // ==========================================
    // 6. Plasma Hz 分量 (P_hz)
    // ==========================================

    size_t P_hz_size = P_hz.count * sizeof(int);

    if (P_hz_size > 0) {
        CHECK_CUDA_ERROR(cudaMalloc(&d_Pi_hz, P_hz_size));
        CHECK_CUDA_ERROR(cudaMalloc(&d_Pj_hz, P_hz_size));
        CHECK_CUDA_ERROR(cudaMalloc(&d_Pk_hz, P_hz_size));

        CHECK_CUDA_ERROR(cudaMemcpy(d_Pi_hz, P_hz.i_idx.data(), P_hz_size, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_Pj_hz, P_hz.j_idx.data(), P_hz_size, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_Pk_hz, P_hz.k_idx.data(), P_hz_size, cudaMemcpyHostToDevice));
    }


    cuDoubleComplex* cmy_back = nullptr;
    cuDoubleComplex* cmz_back = nullptr;
    cuDoubleComplex* cjy_back = nullptr;
    cuDoubleComplex* cjz_back = nullptr;

    cuDoubleComplex* cmy_front = nullptr;
    cuDoubleComplex* cmz_front = nullptr;
    cuDoubleComplex* cjy_front = nullptr;
    cuDoubleComplex* cjz_front = nullptr;

    cuDoubleComplex* cmx_left = nullptr;
    cuDoubleComplex* cmz_left = nullptr;
    cuDoubleComplex* cjx_left = nullptr;
    cuDoubleComplex* cjz_left = nullptr;

    cuDoubleComplex* cmx_right = nullptr;
    cuDoubleComplex* cmz_right = nullptr;
    cuDoubleComplex* cjx_right = nullptr;
    cuDoubleComplex* cjz_right = nullptr;

    cuDoubleComplex* cmx_lower = nullptr;
    cuDoubleComplex* cmy_lower = nullptr;
    cuDoubleComplex* cjx_lower = nullptr;
    cuDoubleComplex* cjy_lower = nullptr;

    cuDoubleComplex* cmx_upper = nullptr;
    cuDoubleComplex* cmy_upper = nullptr;
    cuDoubleComplex* cjx_upper = nullptr;
    cuDoubleComplex* cjy_upper = nullptr;

    cuDoubleComplex* fmy_back = nullptr;
    cuDoubleComplex* fmz_back = nullptr;
    cuDoubleComplex* fjy_back = nullptr;
    cuDoubleComplex* fjz_back = nullptr;

    cuDoubleComplex* fmy_front = nullptr;
    cuDoubleComplex* fmz_front = nullptr;
    cuDoubleComplex* fjy_front = nullptr;
    cuDoubleComplex* fjz_front = nullptr;

    cuDoubleComplex* fmx_left = nullptr;
    cuDoubleComplex* fmz_left = nullptr;
    cuDoubleComplex* fjx_left = nullptr;
    cuDoubleComplex* fjz_left = nullptr;

    cuDoubleComplex* fmx_right = nullptr;
    cuDoubleComplex* fmz_right = nullptr;
    cuDoubleComplex* fjx_right = nullptr;
    cuDoubleComplex* fjz_right = nullptr;

    cuDoubleComplex* fmx_lower = nullptr;
    cuDoubleComplex* fmy_lower = nullptr;
    cuDoubleComplex* fjx_lower = nullptr;
    cuDoubleComplex* fjy_lower = nullptr;

    cuDoubleComplex* fmx_upper = nullptr;
    cuDoubleComplex* fmy_upper = nullptr;
    cuDoubleComplex* fjx_upper = nullptr;
    cuDoubleComplex* fjy_upper = nullptr;


    cudaMalloc((void**)&cmy_back, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&cmz_back, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&cjy_back, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&cjz_back, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMalloc((void**)&cmy_front, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&cmz_front, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&cjy_front, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&cjz_front, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMalloc((void**)&cmx_left, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&cmz_left, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&cjx_left, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&cjz_left, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMalloc((void**)&cmx_right, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&cmz_right, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&cjx_right, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&cjz_right, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMalloc((void**)&cmx_lower, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&cmy_lower, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&cjx_lower, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&cjy_lower, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMalloc((void**)&cmx_upper, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&cmy_upper, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&cjx_upper, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&cjy_upper, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMalloc((void**)&fmy_back, ((joutb - jout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&fmz_back, ((joutb - jout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&fjy_back, ((joutb - jout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&fjz_back, ((joutb - jout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMalloc((void**)&fmy_front, ((joutb - jout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&fmz_front, ((joutb - jout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&fjy_front, ((joutb - jout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&fjz_front, ((joutb - jout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMalloc((void**)&fmx_left, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&fmz_left, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&fjx_left, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&fjz_left, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMalloc((void**)&fmx_right, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&fmz_right, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&fjx_right, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&fjz_right, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMalloc((void**)&fmx_lower, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&fmy_lower, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&fjx_lower, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&fjy_lower, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMalloc((void**)&fmx_upper, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&fmy_upper, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&fjx_upper, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMalloc((void**)&fjy_upper, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));


    cudaMemset(cmy_back, 0, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(cmz_back, 0, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(cjy_back, 0, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(cjz_back, 0, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMemset(cmy_front, 0, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(cmz_front, 0, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(cjy_front, 0, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(cjz_front, 0, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMemset(cmx_left, 0, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(cmz_left, 0, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(cjx_left, 0, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(cjz_left, 0, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMemset(cmx_right, 0, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(cmz_right, 0, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(cjx_right, 0, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(cjz_right, 0, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMemset(cmx_lower, 0, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(cmy_lower, 0, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(cjx_lower, 0, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(cjy_lower, 0, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMemset(cmx_upper, 0, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(cmy_upper, 0, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(cjx_upper, 0, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(cjy_upper, 0, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMemset(fmy_back, 0, ((joutb - jout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(fmz_back, 0, ((joutb - jout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(fjy_back, 0, ((joutb - jout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(fjz_back, 0, ((joutb - jout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMemset(fmy_front, 0, ((joutb - jout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(fmz_front, 0, ((joutb - jout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(fjy_front, 0, ((joutb - jout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(fjz_front, 0, ((joutb - jout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMemset(fmx_left, 0, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(fmz_left, 0, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(fjx_left, 0, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(fjz_left, 0, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMemset(fmx_right, 0, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(fmz_right, 0, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(fjx_right, 0, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(fjz_right, 0, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMemset(fmx_lower, 0, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(fmy_lower, 0, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(fjx_lower, 0, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(fjy_lower, 0, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));

    cudaMemset(fmx_upper, 0, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(fmy_upper, 0, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(fjx_upper, 0, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    cudaMemset(fjy_upper, 0, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));




    std::vector<double> h_CA_Pex(P_ex.count);
    std::vector<double> h_CB_Pex(P_ex.count);
    std::vector<double> h_CC_Pex(P_ex.count);
    std::vector<double> h_PHAex(P_ex.count);
    std::vector<double> h_PHBex(P_ex.count);
    std::vector<double> h_PHCex(P_ex.count);

    for (int n = 0; n < P_ex.count; ++n) {
        // 1. 从 P_ex 结构体中取出当前点的坐标
        int i = P_ex.i_idx[n];
        int j = P_ex.j_idx[n];
        int k = P_ex.k_idx[n];

        // 2. 计算全局线性索引 (Global Linear Index)
        // 注意：必须使用 Ex 网格的维度 (jh_tot, kh_tot)
        int global_idx = i * jh_tot * kh_tot + j * kh_tot + k;

        // 3. 根据全局索引，去大的参数数组中“查表”获取物理参数
        // 对应 MATLAB: v = v_ex(P_index_ex)
        double wp = wp_ex1[global_idx];
        double v = v_ex[global_idx];

        // 4. 计算系数 (公式与之前相同)
        // 理论上 P_ex 列表里的点 wp 应该都 > 0，但保留 v > 0 检查以防除零

        double sigma0 = (eps0 * (1.0 - exp(-v * dt))) / v;
        double sigma1 = sigma0 * exp(-v * dt);

        double dareta0 = (eps0 * (1.0 - (1.0 + v * dt) * exp(-v * dt))) / (dt * v * v);
        double dareta1 = dareta0 * exp(-v * dt);

        double CA_P1 = 1.0 / (1.0 + dt * (sigma0 - dareta0) * (wp * wp) / 2.0 / eps0);
        double CA_P2 = dt / 2.0 / eps0;

        // 存入第 n 个位置 (紧凑存储)
        h_CA_Pex[n] = CA_P1 * (1.0 - CA_P2 * dareta0 * (wp * wp));
        h_CB_Pex[n] = CA_P1 * CA_P2 * 2.0 / dl;
        h_CC_Pex[n] = CA_P1 * CA_P2;

        h_PHAex[n] = (sigma0 + sigma1 - dareta0 - dareta1) * (wp * wp);
        h_PHBex[n] = (dareta0 + dareta1) * (wp * wp);
        h_PHCex[n] = exp(-v * dt);


    }
    //saveVectorToTxt(h_CA_Pex, "h_CA_Pex.txt");
    // ============================================================
    // 2. Ey 分量计算 (基于 P_ey 索引列表)
    // ============================================================

    std::vector<double> h_CA_Pey(P_ey.count), h_CB_Pey(P_ey.count), h_CC_Pey(P_ey.count);
    std::vector<double> h_PHAey(P_ey.count), h_PHBey(P_ey.count), h_PHCey(P_ey.count);

    for (int n = 0; n < P_ey.count; ++n) {
        int i = P_ey.i_idx[n];
        int j = P_ey.j_idx[n];
        int k = P_ey.k_idx[n];

        // 注意维度：Ey 使用 (je_tot, kh_tot)
        int global_idx = i * je_tot * kh_tot + j * kh_tot + k;

        double wp = wp_ey1[global_idx];
        double v = v_ey[global_idx];

        if (v > 1e-6) {
            double sigma0 = (eps0 * (1.0 - exp(-v * dt))) / v;
            double sigma1 = sigma0 * exp(-v * dt);
            double dareta0 = (eps0 * (1.0 - (1.0 + v * dt) * exp(-v * dt))) / (dt * v * v);
            double dareta1 = dareta0 * exp(-v * dt);
            double CA_P1 = 1.0 / (1.0 + dt * (sigma0 - dareta0) * (wp * wp) / 2.0 / eps0);
            double CA_P2 = dt / 2.0 / eps0;

            h_CA_Pey[n] = CA_P1 * (1.0 - CA_P2 * dareta0 * (wp * wp));
            h_CB_Pey[n] = CA_P1 * CA_P2 * 2.0 / dl;
            h_CC_Pey[n] = CA_P1 * CA_P2;
            h_PHAey[n] = (sigma0 + sigma1 - dareta0 - dareta1) * (wp * wp);
            h_PHBey[n] = (dareta0 + dareta1) * (wp * wp);
            h_PHCey[n] = exp(-v * dt);
        }
        else {
            h_CA_Pey[n] = 1.0; h_CB_Pey[n] = 0.0; h_CC_Pey[n] = 0.0;
            h_PHAey[n] = 0.0;  h_PHBey[n] = 0.0;  h_PHCey[n] = 0.0;
        }
    }

    // ============================================================
    // 3. Ez 分量计算 (基于 P_ez 索引列表)
    // ============================================================

    std::vector<double> h_CA_Pez(P_ez.count), h_CB_Pez(P_ez.count), h_CC_Pez(P_ez.count);
    std::vector<double> h_PHAez(P_ez.count), h_PHBez(P_ez.count), h_PHCez(P_ez.count);

    for (int n = 0; n < P_ez.count; ++n) {
        int i = P_ez.i_idx[n];
        int j = P_ez.j_idx[n];
        int k = P_ez.k_idx[n];

        // 注意维度：Ez 使用 (jh_tot, ke_tot)
        int global_idx = i * jh_tot * ke_tot + j * ke_tot + k;

        double wp = wp_ez1[global_idx];
        double v = v_ez[global_idx];

        if (v > 1e-6) {
            double sigma0 = (eps0 * (1.0 - exp(-v * dt))) / v;
            double sigma1 = sigma0 * exp(-v * dt);

            // 注意：MATLAB代码中此处 dareta0 分子是 EPS0^2
            double dareta0 = (eps0 * eps0 * (1.0 - (1.0 + v * dt) * exp(-v * dt))) / (dt * v * v);
            double dareta1 = dareta0 * exp(-v * dt);

            double CA_P1 = 1.0 / (1.0 + dt * (sigma0 - dareta0) * (wp * wp) / 2.0 / eps0);
            double CA_P2 = dt / 2.0 / eps0;

            h_CA_Pez[n] = CA_P1 * (1.0 - CA_P2 * dareta0 * (wp * wp));
            h_CB_Pez[n] = CA_P1 * CA_P2 * 2.0 / dl;
            h_CC_Pez[n] = CA_P1 * CA_P2;
            h_PHAez[n] = (sigma0 + sigma1 - dareta0 - dareta1) * (wp * wp);
            h_PHBez[n] = (dareta0 + dareta1) * (wp * wp);
            h_PHCez[n] = exp(-v * dt);
        }
        else {
            h_CA_Pez[n] = 1.0; h_CB_Pez[n] = 0.0; h_CC_Pez[n] = 0.0;
            h_PHAez[n] = 0.0;  h_PHBez[n] = 0.0;  h_PHCez[n] = 0.0;
        }
    }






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
    cudaMalloc((void**)&einIR, 2 * sizeof(cuDoubleComplex));
    cudaMemset(einIR, 0, 2 * sizeof(cuDoubleComplex));
    double* d_epsvm = nullptr, * d_sigvm = nullptr;
    double* d_muvm = nullptr, * d_sigmvm = nullptr;
    // cout << ce;
    CHECK_CUDA_ERROR(cudaMalloc(&d_epsvm, 2 * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_sigvm, 2 * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_muvm, 2 * sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_sigmvm, 2 * sizeof(double)));

    CHECK_CUDA_ERROR(cudaMemcpy(d_epsvm, epsvm, 2 * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_sigvm, sigvm, 2 * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_muvm, muvm, 2 * sizeof(double), cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_sigmvm, sigmvm, 2 * sizeof(double), cudaMemcpyHostToDevice));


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

    int blocksP_hx = blocksForCount(P_hx.count);

    int blocksP_hy = blocksForCount(P_hy.count);
    int blocksP_hz = blocksForCount(P_hz.count);
    int blocksP_ex = blocksForCount(P_ex.count);
    int blocksP_ey = blocksForCount(P_ey.count);
    int blocksP_ez = blocksForCount(P_ez.count);



    // PML 区域 U_hx
    dim3 blockshxU(blocksForCount(U_hx.count));
    dim3 blockshxM(blocksForCount(M_hx.count));
    dim3 blockshxV(blocksForCount(V_hx.count));

    dim3 blockshyU(blocksForCount(U_hy.count));
    dim3 blockshyM(blocksForCount(M_hy.count));
    dim3 blockshyV(blocksForCount(V_hy.count));

    dim3 blockshzU(blocksForCount(U_hz.count));
    dim3 blockshzM(blocksForCount(M_hz.count));
    dim3 blockshzV(blocksForCount(V_hz.count));
    dim3 blocksexU(blocksForCount(U_ex.count));
    dim3 blocksexM(blocksForCount(M_ex.count));
    dim3 blocksexV(blocksForCount(V_ex.count));

    dim3 blockseyU(blocksForCount(U_ey.count));
    dim3 blockseyM(blocksForCount(M_ey.count));
    dim3 blockseyV(blocksForCount(V_ey.count));

    dim3 blocksezU(blocksForCount(U_ez.count));
    dim3 blocksezM(blocksForCount(M_ez.count));
    dim3 blocksezV(blocksForCount(V_ez.count));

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



    dim3 block_NFFF(1, joutb - jout0);
    dim3 grid_NFFF(koutc - kout0 + 1, 1);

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

#if 0
    double* h_es = new double[tmax]();
    printGpuMemoryUsage("进入主循环前");
    cout << "loop.." << endl;

    for (int t = 1; t < tmax + 1; t++) {

        double es = -cos(omega0 * t * dt) * exp(-4.0 * pi * pow(t * dt - t0, 2) / (tao * tao));

        h_es[t - 1] = es;
        //  cout << cos(2 * pi * f1 * (t)*dt) * dt << endl;;

    }
    double* D_es = nullptr;
    cudaMalloc((void**)&D_es, tmax * sizeof(double));
    cudaMemcpy(D_es, h_es, tmax * sizeof(double), cudaMemcpyHostToDevice);
#endif

    CUDA_CALL(cudaGetLastError());




    // ==========================================
    // 3. Device (GPU) 内存分配
    // 注意：大小现在是 P_ex.count 而不是 ex_size
    // ==========================================

    double* d_CA_Pex, * d_CB_Pex, * d_CC_Pex, * d_PHAex, * d_PHBex, * d_PHCex;
    double* d_CA_Pey, * d_CB_Pey, * d_CC_Pey, * d_PHAey, * d_PHBey, * d_PHCey;
    double* d_CA_Pez, * d_CB_Pez, * d_CC_Pez, * d_PHAez, * d_PHBez, * d_PHCez;

    // --- Ex 分量内存分配 (使用 P_ex.count) ---
    // 为了防止 P_ex.count 为 0 导致 cudaMalloc 失败，可以加一个简单的检查或保证至少分配 1 字节，
    // 但通常如果 count=0，后续逻辑不执行即可。这里假设 count >= 1。
    size_t size_bytes_ex = P_ex.count * sizeof(double);
    if (P_ex.count > 0) {
        cudaMalloc((void**)&d_CA_Pex, size_bytes_ex);
        cudaMalloc((void**)&d_CB_Pex, size_bytes_ex);
        cudaMalloc((void**)&d_CC_Pex, size_bytes_ex);
        cudaMalloc((void**)&d_PHAex, size_bytes_ex);
        cudaMalloc((void**)&d_PHBex, size_bytes_ex);
        cudaMalloc((void**)&d_PHCex, size_bytes_ex);
    }

    // --- Ey 分量内存分配 (使用 P_ey.count) ---
    size_t size_bytes_ey = P_ey.count * sizeof(double);
    if (P_ey.count > 0) {
        cudaMalloc((void**)&d_CA_Pey, size_bytes_ey);
        cudaMalloc((void**)&d_CB_Pey, size_bytes_ey);
        cudaMalloc((void**)&d_CC_Pey, size_bytes_ey);
        cudaMalloc((void**)&d_PHAey, size_bytes_ey);
        cudaMalloc((void**)&d_PHBey, size_bytes_ey);
        cudaMalloc((void**)&d_PHCey, size_bytes_ey);
    }

    // --- Ez 分量内存分配 (使用 P_ez.count) ---
    size_t size_bytes_ez = P_ez.count * sizeof(double);
    if (P_ez.count > 0) {
        cudaMalloc((void**)&d_CA_Pez, size_bytes_ez);
        cudaMalloc((void**)&d_CB_Pez, size_bytes_ez);
        cudaMalloc((void**)&d_CC_Pez, size_bytes_ez);
        cudaMalloc((void**)&d_PHAez, size_bytes_ez);
        cudaMalloc((void**)&d_PHBez, size_bytes_ez);
        cudaMalloc((void**)&d_PHCez, size_bytes_ez);
    }

    // ==========================================
    // 4. 将计算结果拷贝到 CUDA (Host -> Device)
    // ==========================================

    // --- 拷贝 Ex 系数 ---
    if (P_ex.count > 0) {
        cudaMemcpy(d_CA_Pex, h_CA_Pex.data(), size_bytes_ex, cudaMemcpyHostToDevice);
        cudaMemcpy(d_CB_Pex, h_CB_Pex.data(), size_bytes_ex, cudaMemcpyHostToDevice);
        cudaMemcpy(d_CC_Pex, h_CC_Pex.data(), size_bytes_ex, cudaMemcpyHostToDevice);
        cudaMemcpy(d_PHAex, h_PHAex.data(), size_bytes_ex, cudaMemcpyHostToDevice);
        cudaMemcpy(d_PHBex, h_PHBex.data(), size_bytes_ex, cudaMemcpyHostToDevice);
        cudaMemcpy(d_PHCex, h_PHCex.data(), size_bytes_ex, cudaMemcpyHostToDevice);
    }

    // --- 拷贝 Ey 系数 ---
    if (P_ey.count > 0) {
        cudaMemcpy(d_CA_Pey, h_CA_Pey.data(), size_bytes_ey, cudaMemcpyHostToDevice);
        cudaMemcpy(d_CB_Pey, h_CB_Pey.data(), size_bytes_ey, cudaMemcpyHostToDevice);
        cudaMemcpy(d_CC_Pey, h_CC_Pey.data(), size_bytes_ey, cudaMemcpyHostToDevice);
        cudaMemcpy(d_PHAey, h_PHAey.data(), size_bytes_ey, cudaMemcpyHostToDevice);
        cudaMemcpy(d_PHBey, h_PHBey.data(), size_bytes_ey, cudaMemcpyHostToDevice);
        cudaMemcpy(d_PHCey, h_PHCey.data(), size_bytes_ey, cudaMemcpyHostToDevice);
    }

    // --- 拷贝 Ez 系数 ---
    if (P_ez.count > 0) {
        cudaMemcpy(d_CA_Pez, h_CA_Pez.data(), size_bytes_ez, cudaMemcpyHostToDevice);
        cudaMemcpy(d_CB_Pez, h_CB_Pez.data(), size_bytes_ez, cudaMemcpyHostToDevice);
        cudaMemcpy(d_CC_Pez, h_CC_Pez.data(), size_bytes_ez, cudaMemcpyHostToDevice);
        cudaMemcpy(d_PHAez, h_PHAez.data(), size_bytes_ez, cudaMemcpyHostToDevice);
        cudaMemcpy(d_PHBez, h_PHBez.data(), size_bytes_ez, cudaMemcpyHostToDevice);
        cudaMemcpy(d_PHCez, h_PHCez.data(), size_bytes_ez, cudaMemcpyHostToDevice);
    }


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
            d2_plasma_layer_ks - 1, d2_plasma_layer2_ks - 1,
            d2_plasma_layer3_ks - 1, d2_plasma_layer_ke - 1,
            d2_upml_yn, d2_upml_yp, d2_upml_zn, d2_upml_zp,
            d2_Cexhy, d2_Cexhz, d2_Ceyhx, d2_Cezhx,
            d2_Cjxj, d2_Cjxex, d2_Cexjx,
            d2_Cjyj, d2_Cjyey, d2_Ceyjy,
            d2_Cjzj, d2_Cjzez, d2_Cezjz);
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



        //update_hx_plasma_kernel << <blocksP_hx, threads >> > (
        //    Hx, Ez, Ey,        // 电场分量
        //    d_muvm, d_sigmvm,    // 材质查找表
        //    d_obj_yb,            // 材质分布索引
        //    d_Pi_hx, d_Pj_hx, d_Pk_hx, // Hx 等离子体点坐标列表
        //    P_hx.count,          // 等离子体点数量
        //    je_tot, jh_tot, ke_tot, kh_tot, // 网格维度参数
        //    dt, mu0, dl          // 物理常数
        //    );




        //// // 金属区域 M_hx
     // PLMSA
        update_hx_vacuum_kernel << <blocksP_hx, threads >> > (
            Hx, Ez, Ey,
            d_muvm, d_sigmvm, d_obj_yb,
            d_Pi_hx, d_Pj_hx, d_Pk_hx,
            P_hx.count,
            ih_tot, ie_tot, je_tot, ke_tot, jh_tot, kh_tot,
            dt, mu0, dl);

        CUDA_CALL(cudaGetLastError());

        update_hx_vacuum_kernel << <blockshxV, threads >> > (
            Hx, Ez, Ey,
            d_muvm, d_sigmvm, d_obj_yb,
            d_Vi_hx, d_Vj_hx, d_Vk_hx,
            V_hx.count,
            ih_tot, ie_tot, je_tot, ke_tot, jh_tot, kh_tot,
            dt, mu0, dl);

        CUDA_CALL(cudaGetLastError());

        update_hx_metal_kernel << <blockshxM, threads >> > (
            Hx, Ez, Ey,
            d_muvm, d_sigmvm, d_obj_yb,
            d_Mi_hx, d_Mj_hx, d_Mk_hx,
            M_hx.count,
            ih_tot, ie_tot, je_tot, ke_tot, jh_tot, kh_tot,
            dt, mu0, dl);
        //// // ---------- 1) U_hy：PML 区域 ----------
        ////
        update_hy_pml_kernel << <blockshyU, threads >> > (
            by, Hy,
            Ex, Ez,
            d_D1hy, d_D2hy, d_D3hy, d_D4hy, d_D5hy, d_D6hy,
            d_Ui_hy, d_Uj_hy, d_Uk_hy,
            U_hy.count,
            je_tot, jh_tot, ke_tot, kh_tot);


        update_hy_vacuum_kernel << <blocksP_hy, threads >> > (
            Hy,
            Ex, Ez,
            d_muvm, d_sigmvm, d_obj_yb,
            d_Pi_hy, d_Pj_hy, d_Pk_hy,
            P_hy.count,
            je_tot, jh_tot, ke_tot, kh_tot,
            dt, mu0, dl);
        // // ---------- 2) V_hy：Vacuum 区域 ----------
        update_hy_vacuum_kernel << <blockshyV, threads >> > (
            Hy,
            Ex, Ez,
            d_muvm, d_sigmvm, d_obj_yb,
            d_Vi_hy, d_Vj_hy, d_Vk_hy,
            V_hy.count,
            je_tot, jh_tot, ke_tot, kh_tot,
            dt, mu0, dl);

        // // ---------- 3) M_hy：Metal 区域 ----------
        update_hy_metal_kernel << <blockshyM, threads >> > (
            Hy,
            Ex, Ez,
            d_muvm, d_sigmvm, d_obj_yb,
            d_Mi_hy, d_Mj_hy, d_Mk_hy,
            M_hy.count,
            je_tot, jh_tot, ke_tot, kh_tot,
            dt, mu0, dl);

        CUDA_CALL(cudaGetLastError());

        update_hz_pml_kernel << <blockshzU, threads >> > (
            bz, Hz,
            Ey, Ex,
            d_D1hz, d_D2hz, d_D3hz, d_D4hz, d_D5hz, d_D6hz,
            d_Ui_hz, d_Uj_hz, d_Uk_hz,
            U_hz.count,
            je_tot, jh_tot, ke_tot, kh_tot);
        update_hz_vacuum_kernel << <blocksP_hz, threads >> > (
            Hz,
            Ey, Ex,
            d_muvm, d_sigmvm, d_obj_yb,
            d_Pi_hz, d_Pj_hz, d_Pk_hz,
            P_hz.count,
            je_tot, jh_tot, ke_tot, kh_tot,
            dt, mu0, dl);
        //// ---------- 2) V_hz：Vacuum 区域 ----------
        update_hz_vacuum_kernel << <blockshzV, threads >> > (
            Hz,
            Ey, Ex,
            d_muvm, d_sigmvm, d_obj_yb,
            d_Vi_hz, d_Vj_hz, d_Vk_hz,
            V_hz.count,
            je_tot, jh_tot, ke_tot, kh_tot,
            dt, mu0, dl);

        //// ---------- 3) M_hz：Metal 区域 ----------
        update_hz_metal_kernel << <blockshzM, threads >> > (
            Hz,
            Ey, Ex,
            d_muvm, d_sigmvm, d_obj_yb,
            d_Mi_hz, d_Mj_hz, d_Mk_hz,
            M_hz.count,
            je_tot, jh_tot, ke_tot, kh_tot,
            dt, mu0, dl);
        CUDA_CALL(cudaGetLastError());
        //// hz 相关计算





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
        update_ex_pljerc_kernel << <blocksP_ex, threads >> > (
            phx_h, Ex,
            Hz, Hy,
            d_CA_Pex, d_CB_Pex, d_CC_Pex, d_PHAex, d_PHBex, d_PHCex,
            d_Pi_ex, d_Pj_ex, d_Pk_ex,
            P_ex.count,
            je_tot, jh_tot, ke_tot, kh_tot);
        //// ---------- 2) v_ex：vacuum 区域 ----------
        update_ex_vacuum_kernel << <blocksexV, threads >> > (
            Ex,
            Hz, Hy,
            d_epsvm, d_sigvm, d_obj_yb,
            d_Vi_ex, d_Vj_ex, d_Vk_ex,
            V_ex.count,
            je_tot, jh_tot, ke_tot, kh_tot,
            dt, eps0, dl);

        //// ---------- 3) m_ex：metal 区域 ----------
        update_ex_metal_kernel << <blocksexM, threads >> > (
            Ex,
            Hz, Hy,
            d_epsvm, d_sigvm, d_obj_yb,
            d_Mi_ex, d_Mj_ex, d_Mk_ex,
            M_ex.count,
            je_tot, jh_tot, ke_tot, kh_tot,
            dt, eps0, dl);

        //// ey相关计算
        update_ey_pml_kernel << <blockseyU, threads >> > (
            dy, Ey,
            Hx, Hz,
            d_C1ey, d_C2ey, d_C3ey, d_C4ey, d_C5ey, d_C6ey,
            d_Ui_ey, d_Uj_ey, d_Uk_ey,
            U_ey.count,
            je_tot, ke_tot, kh_tot);

        //update_ey_pljerc_kernel << <blocksP_ey, threads >> > (
        //    phy_h, Ey,
        //    Hx, Hz,
        //    d_CA_Pey, d_CB_Pey, d_CC_Pey, d_PHAey, d_PHBey, d_PHCey,
        //    d_Pi_ey, d_Pj_ey, d_Pk_ey,
        //    P_ey.count,
        //    je_tot, ke_tot, kh_tot);
        //CUDA_CALL(cudaGetLastError());
        // 
        // 
        update_ey_pljerc_kernel << <blocksP_ey, threads >> > (
            d_phy, Ey,
            Hx, Hz,
            d_CA_Pey, d_CB_Pey, d_CC_Pey, d_PHAey, d_PHBey, d_PHCey,
            d_Pi_ey, d_Pj_ey, d_Pk_ey,
            P_ey.count,
            je_tot, ke_tot, kh_tot);
        //// ---------- 2) v_ey：vacuum 区域 ----------
        update_ey_vacuum_kernel << <blockseyV, threads >> > (
            Ey,
            Hx, Hz,
            d_epsvm, d_sigvm, d_obj_yb,
            d_Vi_ey, d_Vj_ey, d_Vk_ey,
            V_ey.count,
            je_tot, ke_tot, kh_tot,
            dt, eps0, dl);

        //// ---------- 3) m_ey：metal 区域 ----------
        update_ey_metal_kernel << <blockseyM, threads >> > (
            Ey,
            Hx, Hz,
            d_epsvm, d_sigvm, d_obj_yb,
            d_Mi_ey, d_Mj_ey, d_Mk_ey,
            M_ey.count,
            je_tot, ke_tot, kh_tot,
            dt, eps0, dl);

        //
        update_ez_pml_kernel << <blocksezU, threads >> > (
            dz, Ez,
            Hy, Hx,
            d_C1ez, d_C2ez, d_C3ez, d_C4ez, d_C5ez, d_C6ez,
            d_Ui_ez, d_Uj_ez, d_Uk_ez,
            U_ez.count,
            je_tot, jh_tot, ke_tot);
        CUDA_CALL(cudaGetLastError());


        update_ez_pljerc_kernel << <blocksP_ez, threads >> > (
            phz_h, Ez,
            Hy, Hx,
            d_CA_Pez, d_CB_Pez, d_CC_Pez, d_PHAez, d_PHBez, d_PHCez,
            d_Pi_ez, d_Pj_ez, d_Pk_ez,
            P_ez.count,
            je_tot, jh_tot, ke_tot);
        CUDA_CALL(cudaGetLastError());
        //// ---------- 2) v_ez：vacuum 区域 ----------
        update_ez_vacuum_kernel << <blocksezV, threads >> > (
            Ez,
            Hy, Hx,
            d_epsvm, d_sigvm, d_obj_yb,
            d_Vi_ez, d_Vj_ez, d_Vk_ez,
            V_ez.count,
            je_tot, jh_tot, ke_tot,
            dt, eps0, dl);
        CUDA_CALL(cudaGetLastError());
        //// ---------- 3) m_ez：metal 区域 ----------
        update_ez_metal_kernel << <blocksezM, threads >> > (
            Ez,
            Hy, Hx,
            d_epsvm, d_sigvm, d_obj_yb,
            d_Mi_ez, d_Mj_ez, d_Mk_ez,
            M_ez.count,
            je_tot, jh_tot, ke_tot,
            dt, eps0, dl);

        // 
        // 
        // 
        // 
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



        int  nn = t;
        calculate_NFFF_back << <grid_NFFF, block_NFFF >> > (nn, dt, farfield_fre, Ey, Ez, Hy, Hz, cmy_back, cmz_back, cjy_back, cjz_back);
        CUDA_CALL(cudaGetLastError());

        calculate_NFFF_front << <grid_NFFF, block_NFFF >> > (nn, dt, farfield_fre, Ey, Ez, Hy, Hz, cmy_front, cmz_front, cjy_front, cjz_front);
        CUDA_CALL(cudaGetLastError());

        calculate_NFFF_left << <grid_NFFF, block_NFFF >> > (nn, dt, farfield_fre, Ex, Ez, Hx, Hz, cmx_left, cmz_left, cjx_left, cjz_left);
        CUDA_CALL(cudaGetLastError());

        calculate_NFFF_right << <grid_NFFF, block_NFFF >> > (nn, dt, farfield_fre, Ex, Ez, Hx, Hz, cmx_right, cmz_right, cjx_right, cjz_right);
        CUDA_CALL(cudaGetLastError());

        calculate_NFFF_lower << <grid_NFFF, block_NFFF >> > (nn, dt, farfield_fre, Ex, Ey, Hx, Hy, cmx_lower, cmy_lower, cjx_lower, cjy_lower);
        CUDA_CALL(cudaGetLastError());

        calculate_NFFF_upper << <grid_NFFF, block_NFFF >> > (nn, dt, farfield_fre, Ex, Ey, Hx, Hy, cmx_upper, cmy_upper, cjx_upper, cjy_upper);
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

        if ((t + 1) % 1000 == 0 || (t + 1) == tmax) {
            cout << "Time step " << (t + 1) << "/" << tmax << endl;
        }

    }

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
    }

    if (d2_trace_steps > 0) {
        const size_t trace_count = static_cast<size_t>(d2_trace_steps) *
            D2_TRACE_STAGE_COUNT * D2_TRACE_STRIDE;
        std::vector<double> d2_trace_h(trace_count);
        CUDA_CALL(cudaMemcpy(d2_trace_h.data(), d2_trace,
            trace_count * sizeof(double), cudaMemcpyDeviceToHost));
        const char* d2_trace_stage_names[D2_TRACE_STAGE_COUNT] = {
            "start",
            "after_aux_before_e",
            "after_update_e",
            "after_cpml_e",
            "after_aux_after_e",
            "after_update_h",
            "after_cpml_h",
            "after_aux_after_h"
        };
        std::ofstream traceFile("Rcs/d2_debug_trace_cuda.txt");
        if (traceFile.is_open()) {
            traceFile << std::setprecision(20);
            traceFile << "# CUDA 2D stage trace for first probe neighborhood\n";
            traceFile << "# Enable with ZHENGFANGXIN_D2_TRACE=1; limit rows with ZHENGFANGXIN_D2_TRACE_MAX\n";
            traceFile << "t stage stage_name "
                << "Ex_231_121 Hy_231_121 Hz_230_120 "
                << "Hy_for_Ex_k Hy_for_Ex_km1 Hz_for_Ex_j Hz_for_Ex_jm1 "
                << "Ex_j_kp1 Ex_jp1_k Ex_jm1_k Ey_231_121 Ez_231_121 Hx_231_121 "
                << "aux_Ex_cr_121 aux_Ex_cl_121 aux_Hz_cr_121 aux_Hz_cl_121 "
                << "aux_Ex_ct_231 aux_Hy_ct_231 aux_Ex_cr_in_121 aux_Ex_cr_out_121 "
                << "aux_Hy_cr_in_121 aux_Hy_cr_out_121 aux_Ex_source aux_Hy_source "
                << "aux_Ex_cr_top aux_Ex_cl_top aux_Ex_ct_left\n";
            for (int t = 0; t < d2_trace_steps; ++t) {
                for (int stage = 0; stage < D2_TRACE_STAGE_COUNT; ++stage) {
                    traceFile << t + 1 << " " << stage << " " << d2_trace_stage_names[stage];
                    const double* row = d2_trace_h.data() +
                        (static_cast<size_t>(t) * D2_TRACE_STAGE_COUNT + stage) * D2_TRACE_STRIDE;
                    for (int n = 0; n < D2_TRACE_STRIDE; ++n) {
                        traceFile << " " << row[n];
                    }
                    traceFile << "\n";
                }
            }
        }
    }

    cuDoubleComplex* fmy_back_h = nullptr;
    cuDoubleComplex* fmz_back_h = nullptr;
    cuDoubleComplex* fjy_back_h = nullptr;
    cuDoubleComplex* fjz_back_h = nullptr;

    cuDoubleComplex* fmy_front_h = nullptr;
    cuDoubleComplex* fmz_front_h = nullptr;
    cuDoubleComplex* fjy_front_h = nullptr;
    cuDoubleComplex* fjz_front_h = nullptr;

    cuDoubleComplex* fmx_left_h = nullptr;
    cuDoubleComplex* fmz_left_h = nullptr;
    cuDoubleComplex* fjx_left_h = nullptr;
    cuDoubleComplex* fjz_left_h = nullptr;

    cuDoubleComplex* fmx_right_h = nullptr;
    cuDoubleComplex* fmz_right_h = nullptr;
    cuDoubleComplex* fjx_right_h = nullptr;
    cuDoubleComplex* fjz_right_h = nullptr;

    cuDoubleComplex* fmx_lower_h = nullptr;
    cuDoubleComplex* fmy_lower_h = nullptr;
    cuDoubleComplex* fjx_lower_h = nullptr;
    cuDoubleComplex* fjy_lower_h = nullptr;

    cuDoubleComplex* fmx_upper_h = nullptr;
    cuDoubleComplex* fmy_upper_h = nullptr;
    cuDoubleComplex* fjx_upper_h = nullptr;
    cuDoubleComplex* fjy_upper_h = nullptr;

    fmy_back_h = (cuDoubleComplex*)malloc(((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    fmz_back_h = (cuDoubleComplex*)malloc(((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    fjy_back_h = (cuDoubleComplex*)malloc(((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    fjz_back_h = (cuDoubleComplex*)malloc(((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));

    fmy_front_h = (cuDoubleComplex*)malloc(((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    fmz_front_h = (cuDoubleComplex*)malloc(((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    fjy_front_h = (cuDoubleComplex*)malloc(((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    fjz_front_h = (cuDoubleComplex*)malloc(((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));

    fmx_left_h = (cuDoubleComplex*)malloc(((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    fmz_left_h = (cuDoubleComplex*)malloc(((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    fjx_left_h = (cuDoubleComplex*)malloc(((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    fjz_left_h = (cuDoubleComplex*)malloc(((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));

    fmx_right_h = (cuDoubleComplex*)malloc(((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    fmz_right_h = (cuDoubleComplex*)malloc(((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    fjx_right_h = (cuDoubleComplex*)malloc(((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));
    fjz_right_h = (cuDoubleComplex*)malloc(((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex));

    fmx_lower_h = (cuDoubleComplex*)malloc(((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    fmy_lower_h = (cuDoubleComplex*)malloc(((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    fjx_lower_h = (cuDoubleComplex*)malloc(((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    fjy_lower_h = (cuDoubleComplex*)malloc(((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));

    fmx_upper_h = (cuDoubleComplex*)malloc(((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    fmy_upper_h = (cuDoubleComplex*)malloc(((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    fjx_upper_h = (cuDoubleComplex*)malloc(((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));
    fjy_upper_h = (cuDoubleComplex*)malloc(((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex));



    cuDoubleComplex e_theta[361];
    cuDoubleComplex e_phi[361];
    double rcs2[361] = { 0 };
    cuDoubleComplex einIR_H[2];
    cudaMemcpy(einIR_H, einIR, 2 * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);


    //printf("\n--- check einIR_H values ---\n");
    //for (int i = 0; i < 2; ++i) {
    //    double re = einIR_H[i].x;
    //    double im = einIR_H[i].y;
    //    double mag_sq = re * re + im * im; // 模的平方 (Abs^2)

    //    printf("Index [%d]:\n", i);
    //    printf("  Complex: %1.6e + %1.6ei\n", re, im);
    //    printf("  Abs^2:   %1.6e\n", mag_sq);
    //}
    //printf("----------------------------\n\n");


    double farfield_theta = theta;
    double farfield_phi;
    cudaMemcpy(fmy_back_h, cmy_back, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    cudaMemcpy(fmz_back_h, cmz_back, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    cudaMemcpy(fjy_back_h, cjy_back, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    cudaMemcpy(fjz_back_h, cjz_back, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);

    cudaMemcpy(fmy_front_h, cmy_front, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    cudaMemcpy(fmz_front_h, cmz_front, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    cudaMemcpy(fjy_front_h, cjy_front, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    cudaMemcpy(fjz_front_h, cjz_front, ((koutc - kout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);

    cudaMemcpy(fmx_left_h, cmx_left, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    cudaMemcpy(fmz_left_h, cmz_left, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    cudaMemcpy(fjx_left_h, cjx_left, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    cudaMemcpy(fjz_left_h, cjz_left, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);


    cudaMemcpy(fmx_right_h, cmx_right, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    cudaMemcpy(fmz_right_h, cmz_right, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    cudaMemcpy(fjx_right_h, cjx_right, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    cudaMemcpy(fjz_right_h, cjz_right, ((iouta - iout0) * (koutc - kout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);

    cudaMemcpy(fmx_lower_h, cmx_lower, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    cudaMemcpy(fmy_lower_h, cmy_lower, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    cudaMemcpy(fjx_lower_h, cjx_lower, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    cudaMemcpy(fjy_lower_h, cjy_lower, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);

    cudaMemcpy(fmx_upper_h, cmx_upper, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    cudaMemcpy(fmy_upper_h, cmy_upper, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    cudaMemcpy(fjx_upper_h, cjx_upper, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    cudaMemcpy(fjy_upper_h, cjy_upper, ((iouta - iout0) * (joutb - jout0 + 1)) * sizeof(cuDoubleComplex), cudaMemcpyDeviceToHost);
    double dl2 = dl * dl;
    const double rk = 2 * pi * f0 * sqrt(mu_0 * eps0);
    int m = 0;   // 对应 MATLAB 里的 m

    i0 = iout0;
    ia = iouta;
    j0 = jout0;
    jb = joutb;
    k0 = kout0;
    kc = koutc;
    //%********************************  近 - 远场外推(频域) ***********************************

    for (int phi_far = 0; phi_far < 361; phi_far++) {
        farfield_phi = pi * phi_far / 180;
        // farfield_phi = pi *3610/ 180;

        double stcp = sin(farfield_theta) * cos(farfield_phi);
        double stsp = sin(farfield_phi) * sin(farfield_theta);
        double ct = cos(farfield_theta);

        cuDoubleComplex fx = make_cuDoubleComplex(0.0, 0.0);
        cuDoubleComplex fy = make_cuDoubleComplex(0.0, 0.0);
        cuDoubleComplex fz = make_cuDoubleComplex(0.0, 0.0);
        cuDoubleComplex fmx = make_cuDoubleComplex(0.0, 0.0);
        cuDoubleComplex fmy = make_cuDoubleComplex(0.0, 0.0);
        cuDoubleComplex fmz = make_cuDoubleComplex(0.0, 0.0);
        // 各个维度长度
        const int Ni0 = ia - i0;        // ia-i0
        const int Nip1 = ia - i0 + 1;    // ia-i0+1
        const int Nj0 = jb - j0;        // jb-j0
        const int Njp1 = jb - j0 + 1;    // jb-j0+1
        const int Nk0 = kc - k0;        // kc-k0
        const int Nkp1 = kc - k0 + 1;    // kc-k0+1

        //==================== fx 部分 ====================//
        // 1) j = j0 面 (left) & j = jb 面 (right)，用 hz_left / hz_right
        for (int i1 = 0; i1 < Ni0; ++i1) {        // MATLAB: i1 = 1:Ni0
            double i_coord = (i0 + i1 + 0.5);      // i1+i0-0.5

            for (int k = 0; k < Nkp1; ++k) {      // MATLAB: k = 1:Nkp1
                double k_coord = (k0 + k);        // k+k0-1

                double edgeK = 1.0 - 0.5 * ((k == 0) || (k == Nkp1 - 1));

                int idx = IDX_IK_Ni0_Nkp1(i1, k);

                // left -- j0 面
                double phase = dl * rk * (i_coord * stcp + j0 * stsp + k_coord * ct);
                cuDoubleComplex CT = make_cuDoubleComplex(cos(phase), sin(phase));
                cuDoubleComplex term = cuCmul(fjx_left_h[idx], CT);
                term = scale(term, edgeK);
                fx = cuCsub(fx, term);

                //// right -- jb 面
                phase = dl * rk * (i_coord * stcp + jb * stsp + k_coord * ct);
                CT = make_cuDoubleComplex(cos(phase), sin(phase));
                term = cuCmul(fjx_right_h[idx], CT);
                term = scale(term, edgeK);
                fx = cuCadd(fx, term);
                //  cout << idx<<endl;
                //  cout << edgeK;
                 // if (k = Nkp1 - 1) { cout << endl; }
                /*   printf("fx = (%e, %e i)\n",
                       CT.x,
                       CT.y);*/

                       //printf("fx = (%e, %e i)\n",
                       //    term.x,
                       //    term.y);
                       //cout <<  edgeK << endl;
            }
        }
        /* printf("fx = (%e, %e i)\n",
             fx.x,
             fx.y);*/
             // (b) down/up 面上的 hy_down, hy_up
        for (int i1 = 0; i1 < Ni0; ++i1) {             // 1:Ni0
            double i_coord = (i0 + i1 + 0.5);

            for (int j1 = 0; j1 < Njp1; ++j1) {        // 1:Njp1
                double j_coord = (j0 + j1);            // j1+j0-1
                double edgeJ = 1.0 - 0.5 * ((j1 == 0) || (j1 == Njp1 - 1));
                int idx = IDX_IJ_Ni0_Njp1(i1, j1);

                // down -- k0 面
                double phase = dl * rk * (i_coord * stcp + j_coord * stsp + k0 * ct);
                cuDoubleComplex CT = make_cuDoubleComplex(cos(phase), sin(phase));
                cuDoubleComplex term = cuCmul(fjx_lower_h[idx], CT);
                term = scale(term, edgeJ);
                fx = cuCadd(fx, term);

                // up -- kc 面
                phase = dl * rk * (i_coord * stcp + j_coord * stsp + kc * ct);
                CT = make_cuDoubleComplex(cos(phase), sin(phase));
                term = cuCmul(fjx_upper_h[idx], CT);
                term = scale(term, edgeJ);
                fx = cuCsub(fx, term);
            }
        }

        //==================== 2) fy ====================//
        // (a) down/up 面上的 hx_down, hx_up
        for (int i1 = 0; i1 < Nip1; ++i1) {            // 1:Nip1
            double i_coord = (i0 + i1);               // i1+i0-1

            for (int j1 = 0; j1 < Nj0; ++j1) {        // 1:Nj0
                double j_coord = (j0 + j1 + 0.5);     // j1+j0-0.5
                double edgeI = 1.0 - 0.5 * ((i1 == 0) || (i1 == Nip1 - 1));
                int idx = IDX_IJ_Nip1_Nj0(i1, j1);

                // down -- k0
                double phase = dl * rk * (i_coord * stcp + j_coord * stsp + k0 * ct);
                cuDoubleComplex CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                cuDoubleComplex term = cuCmul(fjy_lower_h[idx], CT);
                term = scale(term, edgeI);
                fy = cuCsub(fy, term);

                // up -- kc
                phase = dl * rk * (i_coord * stcp + j_coord * stsp + kc * ct);
                CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                term = cuCmul(fjy_upper_h[idx], CT);
                term = scale(term, edgeI);
                fy = cuCadd(fy, term);
            }
        }

        // (b) back/front 面上的 hz_back, hz_front
        for (int j1 = 0; j1 < Nj0; ++j1) {             // 1:Nj0
            double j_coord = (j0 + j1 + 0.5);         // j1+j0-0.5

            for (int k = 0; k < Nkp1; ++k) {          // 1:Nkp1
                double k_coord = (k0 + k);           // k+k0-1
                double edgeK = 1.0 - 0.5 * ((k == 0) || (k == Nkp1 - 1));
                int idx = IDX_JK_Nj0_Nkp1(j1, k);

                // back -- i0
                double phase = dl * rk * (i0 * stcp + j_coord * stsp + k_coord * ct);
                cuDoubleComplex CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                cuDoubleComplex term = cuCmul(fjy_back_h[idx], CT);
                term = scale(term, edgeK);
                fy = cuCadd(fy, term);

                // front -- ia
                phase = dl * rk * (ia * stcp + j_coord * stsp + k_coord * ct);
                CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                term = cuCmul(fjy_front_h[idx], CT);
                term = scale(term, edgeK);
                fy = cuCsub(fy, term);
            }
        }

        //==================== 3) fz ====================//
        // (a) back/front 面上的 hy_back, hy_front
        for (int j1 = 0; j1 < Njp1; ++j1) {           // 1:Njp1
            double j_coord = (j0 + j1);              // j1+j0-1

            for (int k = 0; k < Nk0; ++k) {          // 1:Nk0
                double k_coord = (k0 + k + 0.5);     // k+k0-0.5
                double edgeJ = 1.0 - 0.5 * ((j1 == 0) || (j1 == Njp1 - 1));
                int idx = IDX_JK_Njp1_Nk0(j1, k);

                // back -- i0
                double phase = dl * rk * (i0 * stcp + j_coord * stsp + k_coord * ct);
                cuDoubleComplex CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                cuDoubleComplex term = cuCmul(fjz_back_h[idx], CT);
                term = scale(term, edgeJ);
                fz = cuCsub(fz, term);

                // front -- ia
                phase = dl * rk * (ia * stcp + j_coord * stsp + k_coord * ct);
                CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                term = cuCmul(fjz_front_h[idx], CT);
                term = scale(term, edgeJ);
                fz = cuCadd(fz, term);
            }
        }

        // (b) 左/右面上的 hx_left, hx_right
        for (int i1 = 0; i1 < Nip1; ++i1) {           // 1:Nip1
            double i_coord = (i0 + i1);              // i1+i0-1

            for (int k = 0; k < Nk0; ++k) {          // 1:Nk0
                double k_coord = (k0 + k + 0.5);     // k+k0-0.5
                double edgeI = 1.0 - 0.5 * ((i1 == 0) || (i1 == Nip1 - 1));
                int idx = IDX_IK_Nip1_Nk0(i1, k);

                // left -- j0
                double phase = dl * rk * (i_coord * stcp + j0 * stsp + k_coord * ct);
                cuDoubleComplex CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                cuDoubleComplex term = cuCmul(fjz_left_h[idx], CT);
                term = scale(term, edgeI);
                fz = cuCadd(fz, term);

                // right -- jb
                phase = dl * rk * (i_coord * stcp + jb * stsp + k_coord * ct);
                CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                term = cuCmul(fjz_right_h[idx], CT);
                term = scale(term, edgeI);
                fz = cuCsub(fz, term);
            }
        }

        // 乘 dl^2
        fx = scale(fx, dl2);
        fy = scale(fy, dl2);
        fz = scale(fz, dl2);
        for (int i1 = 0; i1 < Nip1; ++i1) {            // 0..Nip1-1
            double i_coord = (i0 + i1);                // 对应 i1+i0-1
            double edgeI = 1.0 - 0.5 * ((i1 == 0) || (i1 == Nip1 - 1));

            for (int k = 0; k < Nk0; ++k) {            // 0..Nk0-1
                double k_coord = (k0 + k + 0.5);       // k+k0-0.5
                int idx = IDX_IK_Nip1_Nk0(i1, k);

                // left -- j0
                double phase = dl * rk * (i_coord * stcp + j0 * stsp + k_coord * ct);
                cuDoubleComplex CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                cuDoubleComplex term = cuCmul(fmx_left_h[idx], CT);
                term = scale(term, edgeI);
                fmx = cuCadd(fmx, term);

                // right -- jb
                phase = dl * rk * (i_coord * stcp + jb * stsp + k_coord * ct);
                CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                term = cuCmul(fmx_right_h[idx], CT);
                term = scale(term, edgeI);
                fmx = cuCsub(fmx, term);
            }
        }

        //---- (b) down/up 面上的 ey_down, ey_up ----
        // MATLAB:
        // for i1=1:ia-i0+1
        //   for j1=1:jb-j0
        //     CT=exp(i*dl*rk*((i1+i0-1)*stcp+(j1+j0-0.5)*stsp+(k0)*ct));
        //     fmx -= edgeI * ey_down(i1,j1)*CT;
        //     CT=exp(i*dl*rk*((i1+i0-1)*stcp+(j1+j0-0.5)*stsp+(kc)*ct));
        //     fmx += edgeI * ey_up(i1,j1)*CT;
        //   end
        // end
        for (int i1 = 0; i1 < Nip1; ++i1) {
            double i_coord = (i0 + i1);                // i1+i0-1
            double edgeI = 1.0 - 0.5 * ((i1 == 0) || (i1 == Nip1 - 1));

            for (int j1 = 0; j1 < Nj0; ++j1) {         // 0..Nj0-1
                double j_coord = (j0 + j1 + 0.5);      // j1+j0-0.5
                int idx = IDX_IJ_Nip1_Nj0(i1, j1);

                // down -- k0
                double phase = dl * rk * (i_coord * stcp + j_coord * stsp + k0 * ct);
                cuDoubleComplex CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                cuDoubleComplex term = cuCmul(fmx_lower_h[idx], CT);
                term = scale(term, edgeI);
                fmx = cuCsub(fmx, term);

                // up -- kc
                phase = dl * rk * (i_coord * stcp + j_coord * stsp + kc * ct);
                CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                term = cuCmul(fmx_upper_h[idx], CT);
                term = scale(term, edgeI);
                fmx = cuCadd(fmx, term);
            }
        }

        //========= 5) 计算 fmy =========//

        //---- (a) down/up 面上的 ex_down, ex_up ----
        // MATLAB:
        // for i1=1:ia-i0
        //   for j1=1:jb-j0+1
        //     CT=exp(i*dl*rk*((i1+i0-0.5)*stcp+(j1+j0-1)*stsp+(k0)*ct));
        //     fmy += edgeJ * ex_down(i1,j1)*CT;
        //     CT=exp(i*dl*rk*((i1+i0-0.5)*stcp+(j1+j0-1)*stsp+(kc)*ct));
        //     fmy -= edgeJ * ex_up(i1,j1)*CT;
        //   end
        // end
        for (int i1 = 0; i1 < Ni0; ++i1) {             // 0..Ni0-1
            double i_coord = (i0 + i1 + 0.5);          // i1+i0-0.5

            for (int j1 = 0; j1 < Njp1; ++j1) {        // 0..Njp1-1
                double j_coord = (j0 + j1);            // j1+j0-1
                double edgeJ = 1.0 - 0.5 * ((j1 == 0) || (j1 == Njp1 - 1));
                int idx = IDX_IJ_Ni0_Njp1(i1, j1);

                // down -- k0
                double phase = dl * rk * (i_coord * stcp + j_coord * stsp + k0 * ct);
                cuDoubleComplex CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                cuDoubleComplex term = cuCmul(fmy_lower_h[idx], CT);
                term = scale(term, edgeJ);
                fmy = cuCadd(fmy, term);

                // up -- kc
                phase = dl * rk * (i_coord * stcp + j_coord * stsp + kc * ct);
                CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                term = cuCmul(fmy_upper_h[idx], CT);
                term = scale(term, edgeJ);
                fmy = cuCsub(fmy, term);
            }
        }

        //---- (b) back/front 面上的 ez_back, ez_front ----
        // MATLAB:
        // for j1=1:jb-j0+1
        //   for k=1:kc-k0
        //     CT=exp(i*dl*rk*((i0)*stcp+(j1+j0-1)*stsp+(k+k0-0.5)*ct));
        //     fmy -= edgeJ * ez_back(1,j1,k)*CT;
        //     CT=exp(i*dl*rk*((ia)*stcp+(j1+j0-1)*stsp+(k+k0-0.5)*ct));
        //     fmy += edgeJ * ez_front(1,j1,k)*CT;
        //   end
        // end
        for (int j1 = 0; j1 < Njp1; ++j1) {            // 0..Njp1-1
            double j_coord = (j0 + j1);                // j1+j0-1
            double edgeJ = 1.0 - 0.5 * ((j1 == 0) || (j1 == Njp1 - 1));

            for (int k = 0; k < Nk0; ++k) {            // 0..Nk0-1
                double k_coord = (k0 + k + 0.5);       // k+k0-0.5
                int idx = IDX_JK_Njp1_Nk0(j1, k);

                // back -- i0
                double phase = dl * rk * (i0 * stcp + j_coord * stsp + k_coord * ct);
                cuDoubleComplex CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                cuDoubleComplex term = cuCmul(fmy_back_h[idx], CT);
                term = scale(term, edgeJ);
                fmy = cuCsub(fmy, term);

                // front -- ia
                phase = dl * rk * (ia * stcp + j_coord * stsp + k_coord * ct);
                CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                term = cuCmul(fmy_front_h[idx], CT);
                term = scale(term, edgeJ);
                fmy = cuCadd(fmy, term);
            }
        }

        //========= 6) 计算 fmz =========//

        //---- (a) back/front 面上的 ey_back, ey_front ----
        // MATLAB:
        // for j1=1:jb-j0
        //   for k=1:kc-k0+1
        //     CT=exp(i*dl*rk*((i0)*stcp+(j1+j0-0.5)*stsp+(k+k0-1)*ct));
        //     fmz += edgeK * ey_back(1,j1,k)*CT;
        //     CT=exp(i*dl*rk*((ia)*stcp+(j1+j0-0.5)*stsp+(k+k0-1)*ct));
        //     fmz -= edgeK * ey_front(1,j1,k)*CT;
        //   end
        // end
        for (int j1 = 0; j1 < Nj0; ++j1) {             // 0..Nj0-1
            double j_coord = (j0 + j1 + 0.5);         // j1+j0-0.5

            for (int k = 0; k < Nkp1; ++k) {          // 0..Nkp1-1
                double k_coord = (k0 + k);           // k+k0-1
                double edgeK = 1.0 - 0.5 * ((k == 0) || (k == Nkp1 - 1));
                int idx = IDX_JK_Nj0_Nkp1(j1, k);

                // back -- i0
                double phase = dl * rk * (i0 * stcp + j_coord * stsp + k_coord * ct);
                cuDoubleComplex CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                cuDoubleComplex term = cuCmul(fmz_back_h[idx], CT);
                term = scale(term, edgeK);
                fmz = cuCadd(fmz, term);

                // front -- ia
                phase = dl * rk * (ia * stcp + j_coord * stsp + k_coord * ct);
                CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                term = cuCmul(fmz_front_h[idx], CT);
                term = scale(term, edgeK);
                fmz = cuCsub(fmz, term);
            }
        }

        //---- (b) 左/右面上的 ex_left, ex_right ----
        // MATLAB:
        // for i1=1:ia-i0
        //   for k=1:kc-k0+1
        //     CT=exp(i*dl*rk*((i1+i0-0.5)*stcp+(j0)*stsp+(k+k0-1)*ct));
        //     fmz -= edgeK * ex_left(i1,1,k)*CT;
        //     CT=exp(i*dl*rk*((i1+i0-0.5)*stcp+(jb)*stsp+(k+k0-1)*ct));
        //     fmz += edgeK * ex_right(i1,1,k)*CT;
        //   end
        // end
        for (int i1 = 0; i1 < Ni0; ++i1) {             // 0..Ni0-1
            double i_coord = (i0 + i1 + 0.5);         // i1+i0-0.5

            for (int k = 0; k < Nkp1; ++k) {          // 0..Nkp1-1
                double k_coord = (k0 + k);           // k+k0-1
                double edgeK = 1.0 - 0.5 * ((k == 0) || (k == Nkp1 - 1));
                int idx = IDX_IK_Ni0_Nkp1(i1, k);

                // left -- j0
                double phase = dl * rk * (i_coord * stcp + j0 * stsp + k_coord * ct);
                cuDoubleComplex CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                cuDoubleComplex term = cuCmul(fmz_left_h[idx], CT);
                term = scale(term, edgeK);
                fmz = cuCsub(fmz, term);

                // right -- jb
                phase = dl * rk * (i_coord * stcp + jb * stsp + k_coord * ct);
                CT = make_cuDoubleComplex(std::cos(phase), std::sin(phase));
                term = cuCmul(fmz_right_h[idx], CT);
                term = scale(term, edgeK);
                fmz = cuCadd(fmz, term);
            }
        }

        // 乘 dl^2
        fmx = scale(fmx, dl2);
        fmy = scale(fmy, dl2);
        fmz = scale(fmz, dl2);

        //========= 7) 计算 e_theta(m), e_phi(m) =========//
        double cth = std::cos(farfield_theta); // 假设 farfield_theta 已定义且为弧度
        double sth = std::sin(farfield_theta);
        double cph = std::cos(farfield_phi);   // 必须用 farfield_phi (弧度)
        double sph = std::sin(farfield_phi);   // 必须用 farfield_phi (弧度)

        // e_theta 计算
        cuDoubleComplex et = make_cuDoubleComplex(0.0, 0.0);
        et = cuCadd(et, scale(fx, eta * cth * cph));
        et = cuCadd(et, scale(fy, eta * cth * sph));
        et = cuCadd(et, scale(fz, -eta * sth));
        et = cuCadd(et, scale(fmx, -sph));
        et = cuCadd(et, scale(fmy, cph));

        // e_phi 计算
        cuDoubleComplex ep = make_cuDoubleComplex(0.0, 0.0);
        ep = cuCadd(ep, scale(fx, eta * sph));
        ep = cuCadd(ep, scale(fy, -eta * cph));
        ep = cuCadd(ep, scale(fmx, cth * cph));
        ep = cuCadd(ep, scale(fmy, cth * sph));
        ep = cuCadd(ep, scale(fmz, -sth));

        // 存入数组
        e_theta[m] = et;
        e_phi[m] = ep;

        // 【修正2 & 添加】打印代码 (Scientific Notation for precision)
        // 使用 printf 格式化输出，%e 对应科学计数法，方便与 MATLAB 对比
        //printf("Index m=%d (phi=%d deg):\n", m, phi_far);
        //printf("  E_theta: %1.5e + %1.5ei\n", et.x, et.y);
        //printf("  E_phi:   %1.5e + %1.5ei\n", ep.x, ep.y);
        //printf("----------------------------------------\n");

        m = m + 1;
    }


    // |einIR|^2
    double ein_real = einIR_H[1].x;
    double ein_imag = einIR_H[1].y;

    // 手动计算模的平方 |z|^2 = real^2 + imag^2
    double ein_abs2 = (ein_real * ein_real) + (ein_imag * ein_imag);
    double factor = 4.0 * pi * std::pow(0.25 * rk / pi, 2.0);

    for (int m = 0; m < 361; ++m) {   // MATLAB m=1:361 -> C++ 0..360
    // 复数模长：abs(z)
        double Et = cuCabs(e_theta[m]);
        double Ep = cuCabs(e_phi[m]);

        // rcs2(m)=4*pi*(0.25*rk/pi)^2*(Et^2+Ep^2)/((abs(einIR)^2));
        double num = factor * (Et * Et + Ep * Ep);
        double val = num / ein_abs2;

        // rcs2(m)=10*log10(rcs2(m));
        rcs2[m] = 10.0 * std::log10(val);
    }



    std::ofstream outFile("Rcs/rcs_data.txt");

    // 检查文件是否成功打开
    if (!outFile.is_open()) {
        /*
        std::cout << "无法打开文件进行写入！" << std::endl;
    }
    else {
        // 设置输出精度：使用科学计数法，保留小数点后 10 位，确保数据不丢失
        outFile << std::scientific << std::setprecision(20);

        std::cout << "正在写入 rcs_data.txt ..." << std::endl;
    }

    // 2. 循环写入
    */
    }
    if (!outFile.is_open()) {
        std::cout << "Failed to open output file." << std::endl;
    }
    if (outFile.is_open()) {
        outFile << std::scientific << std::setprecision(20);
        std::cout << "Writing rcs_data.txt ..." << std::endl;
    }

    for (int n = 0; n < 361; n++) {
        // (可选) 打印到控制台，方便你看进度
        // std::cout << "n: " << n << " " << rcs2[n] << std::endl;

        // 写入到文件
        if (outFile.is_open()) {
            // 格式： 第一列是角度 n， 第二列是 RCS数值
            // 这样方便 MATLAB 直接 load
            outFile << n << " " << rcs2[n] << std::endl;
        }
    }

    // 3. 关闭文件
    if (outFile.is_open()) {
        outFile.close();
        /*
        std::cout << "文件写入完成！" << std::endl;
    }

        */
        std::cout << "Output file written." << std::endl;
    }

    const auto totalEnd = SteadyClock::now();
    printDurationLine("总计算耗时(不含模型读取)", elapsedSeconds(computeStart, totalEnd));
    printDurationLine("总运行耗时", elapsedSeconds(totalStart, totalEnd));

    return 0;
}
