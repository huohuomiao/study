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

// Diagnostic only. Record both the native probe and the bilinear Ey at
// the projected 3-D Ex position, without advancing a second 3D domain.
__global__ void gather_reference(double* result,int t,const double* ey,int ny,int nz) {
    for(int side=0;side<2;side++) {
        const int K=(side==0?42:292);
        double x,y,z;
        d2_yee_position(0,167,167,K,x,y,z);
        const double phi=90.0*2.0*pi/360.0;
        const double u=-(x-395.5)*sin(phi)+(y-165.5)*cos(phi);
        double* row=result+t*8+4*side;
        row[0]=ey[d2_idx(230,K+78,nz+1)];
        row[1]=ey[d2_idx(228,K+78,nz+1)];
        row[2]=ey[d2_idx(229,K+78,nz+1)];
        row[3]=-sin(phi)*d2_sample_component(NULL,ey,NULL,NULL,NULL,NULL,ny,nz,u,z+79.0,1);
    }
}
int main(int argc, char** argv) {
    if (argc!=3 || (std::string(argv[1])!="vacuum" && std::string(argv[1])!="plasma")) {
        std::cerr<<"Usage: TF23D.exe vacuum|plasma <steps: 1..500000>\n"; return 2;
    }
    const bool vacuum=std::string(argv[1])=="vacuum";
    char* stop=nullptr;
    const long steps=std::strtol(argv[2], &stop, 10);
    if(*stop || steps<1 || steps>500000) return 2;
    std::ifstream input("case.in");
    std::string schema, extra;
    double peak=0, nuHz=0;
    if(!(input>>schema>>peak>>nuHz) || schema!="CASE001_V1" || (input>>extra) ||
        !(peak>0 && peak<=1e22 && nuHz>=1e6 && nuHz<=1e13)) {
        std::cerr<<"Invalid case.in. Expected CASE001_V1 peak_Ne collision_Hz\n";return 2;
    }
    std::cout<<"Case001 "<<argv[1]<<" steps="<<steps<<" peak="<<peak<<" nu_Hz="<<nuHz<<std::endl;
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
    const double d2_Ne0 = vacuum ? 0.0 : peak;
    const double d2_plasma_density_scale_2 = 0.1;
    const double d2_plasma_density_scale_3 = 0.01;
    const int d2_plasma_layer_edges_in_tf[4] = { 101, 151, 201, 251 };
    const double d2_v = nuHz * 2.0 * pi;
    const double d2_theta = 45.0 * pi / 180.0;
    const int d2_PW_flag = 2;
    const double d2_source_amp = 1.0;
    const double d2_courant_factor = 0.3125;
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

    const int tmax=static_cast<int>(steps);
    double *sample=nullptr;
    CHECK_CUDA_ERROR(cudaMalloc(&sample,tmax*8*sizeof(double)));
    auto recordD2Trace=[](int,int){};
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


        gather_reference<<<1,1>>>(sample,t,d2_Ey,d2_ny,d2_nz);
        CHECK_CUDA_ERROR(cudaGetLastError());
        if((t+1)%10000==0){
            CHECK_CUDA_ERROR(cudaDeviceSynchronize());
            std::cout<<"D2 step "<<t+1<<"/"<<tmax<<std::endl;
        }
    }
    std::vector<double> v(tmax*8);
    CHECK_CUDA_ERROR(cudaMemcpy(v.data(),sample,v.size()*sizeof(double),cudaMemcpyDeviceToHost));
    std::ofstream out("Rcs/aligned.csv");
    out<<"step,Ey231B,Ey229B,Ey230B,projectedExB,Ey231A,Ey229A,Ey230A,projectedExA\n"<<std::setprecision(17);
    for (int t=0;t<tmax;t++){
        out<<t+1;
        for(int q=0;q<8;q++){if(!std::isfinite(v[8*t+q]))return 21;out<<","<<v[8*t+q];}
        out<<"\n";
    }
    out.close();
    return out?0:22;
}
