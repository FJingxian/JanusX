#ifndef NOMINMAX
#define NOMINMAX
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dirent.h>
#include <dlfcn.h>
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef CUBLASWINAPI
#define CUBLASWINAPI
#endif

namespace {

struct BedGemmParams {
    uint32_t M;
    uint32_t N;
    uint32_t bytes_per_snp;
    uint32_t padded_n;
    uint32_t K;
    uint32_t K_pad;
    uint32_t K_out_stride;
    uint32_t use_row_indices;
    uint32_t n_strips;
    uint32_t strip_rows;
};

struct BedUnpackParams {
    uint32_t M;
    uint32_t N;
    uint32_t bytes_per_snp;
    uint32_t row_stride;
};

struct BedUnpackSliceParams {
    uint32_t M;
    uint32_t cur_N;
    uint32_t bytes_per_snp;
    uint32_t byte_offset;
    uint32_t cur_bytes;
    uint32_t row_stride;
};

struct BedUnpackIndexedParams {
    uint32_t M;
    uint32_t M_pad;
    uint32_t N;
    uint32_t bytes_per_snp;
    uint32_t row_stride;
    uint32_t row_offset;
    uint32_t use_row_indices;
};

struct BedPanelRowSumSqParams {
    uint32_t M;
    uint32_t K;
    uint32_t K_proj;
    uint32_t row_stride;
    uint32_t out_offset;
};

bool fvlmm_gpu_gemm_enabled() {
    static const bool enabled = []() {
        const char* raw = std::getenv("JX_FVLMM_GPU_GEMM");
        if (!raw || raw[0] == '\0') return true;
        return !(raw[0] == '0' || raw[0] == 'f' || raw[0] == 'F' || raw[0] == 'n' || raw[0] == 'N');
    }();
    return enabled;
}

bool large_k_gemm_enabled() {
    static const bool enabled = []() {
        const char* raw = std::getenv("JX_BED2BIT_LARGE_K_GEMM");
        if (!raw || raw[0] == '\0') return true;
        return !(raw[0] == '0' || raw[0] == 'f' || raw[0] == 'F' || raw[0] == 'n' || raw[0] == 'N');
    }();
    return enabled;
}

uint32_t large_k_gemm_threshold() {
    static const uint32_t thr = []() {
        const char* raw = std::getenv("JX_BED2BIT_LARGE_K_THRESHOLD");
        if (!raw || raw[0] == '\0') return 32u;
        char* end = nullptr;
        unsigned long v = std::strtoul(raw, &end, 10);
        if (end == raw || v == 0ul) return 32u;
        return static_cast<uint32_t>(std::min<unsigned long>(v, 1048576ul));
    }();
    return thr;
}

bool fvlmm_cuda_stage_timing_enabled() {
    const char* raw = std::getenv("JX_FVLMM_BED_STAGE_TIMING");
    if (!raw || raw[0] == '\0') return false;
    return !(raw[0] == '0' || raw[0] == 'f' || raw[0] == 'F' || raw[0] == 'n' || raw[0] == 'N');
}

void write_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) return;
    size_t n = std::min(cap - 1, msg.size());
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

bool check_cuda(cudaError_t err, const char* context, char* err_buf, size_t err_cap) {
    if (err == cudaSuccess) return true;
    std::string msg = std::string("CUDA ") + context + ": " + cudaGetErrorString(err);
    write_err(err_buf, err_cap, msg);
    return false;
}

const char* cublas_status_str(cublasStatus_t st) {
    switch (st) {
        case CUBLAS_STATUS_SUCCESS: return "SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED: return "ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE: return "INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH: return "ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR: return "MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR: return "INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED: return "NOT_SUPPORTED";
        default: return "UNKNOWN";
    }
}

bool check_cublas(cublasStatus_t st, const char* context, char* err_buf, size_t err_cap) {
    if (st == CUBLAS_STATUS_SUCCESS) return true;
    std::string msg = std::string("cuBLAS ") + context + ": " + cublas_status_str(st);
    write_err(err_buf, err_cap, msg);
    return false;
}

uint32_t choose_k_tile(uint32_t k) {
    if (k <= 1u) return 1u;
    if (k <= 8u) return 8u;
    if (k <= 16u) return 16u;
    return 32u;
}

uint32_t choose_n_strips(uint32_t m_rows, uint32_t padded_n, uint32_t k_pad) {
    uint32_t strips = 1u;
    if (m_rows >= 8192u) strips = 64u;
    else if (m_rows >= 2048u) strips = 32u;
    else if (m_rows >= 512u) strips = 16u;
    else if (m_rows >= 128u) strips = 8u;
    constexpr uint64_t MAX_PARTIALS_BYTES = 256ull * 1024ull * 1024ull;
    const uint64_t per_strip_bytes =
        static_cast<uint64_t>(padded_n) * static_cast<uint64_t>(std::max(1u, k_pad)) * sizeof(float);
    if (per_strip_bytes > 0u) {
        uint64_t cap = MAX_PARTIALS_BYTES / per_strip_bytes;
        if (cap < 1u) cap = 1u;
        if (static_cast<uint64_t>(strips) > cap) {
            strips = static_cast<uint32_t>(cap);
        }
    }
    return std::max(1u, strips);
}

uint32_t round_up_u32(uint32_t x, uint32_t align) {
    return ((x + align - 1u) / align) * align;
}

uint32_t choose_ztz_max_slab_rows(uint32_t k_pad, uint32_t max_grid_y) {
    constexpr size_t MAX_T_BYTES = 128u * 1024u * 1024u;
    const size_t row_t_bytes = static_cast<size_t>(std::max<uint32_t>(1u, k_pad)) * sizeof(float);
    const size_t mem_rows = (MAX_T_BYTES / std::max<size_t>(row_t_bytes, 4u)) & ~static_cast<size_t>(31u);
    const size_t grid_rows = static_cast<size_t>(std::max<uint32_t>(1u, max_grid_y)) * 32u;
    return static_cast<uint32_t>(std::max<size_t>(32u, std::min(mem_rows, grid_rows)));
}

uint32_t choose_grm_max_slab_rows(size_t panel_row_bytes, uint32_t max_grid_y) {
    constexpr size_t MAX_PANEL_BYTES = 128u * 1024u * 1024u;
    const size_t mem_rows = std::max<size_t>(64u, MAX_PANEL_BYTES / std::max<size_t>(panel_row_bytes, 4u));
    const size_t grid_rows = static_cast<size_t>(std::max<uint32_t>(1u, max_grid_y)) * 4u;
    return static_cast<uint32_t>(std::max<size_t>(4u, std::min(mem_rows, grid_rows)));
}

struct CublasApi {
    using FnCreate = cublasStatus_t(CUBLASWINAPI*)(cublasHandle_t*);
    using FnDestroy = cublasStatus_t(CUBLASWINAPI*)(cublasHandle_t);
    using FnSetStream = cublasStatus_t(CUBLASWINAPI*)(cublasHandle_t, cudaStream_t);
    using FnSgemm = cublasStatus_t(CUBLASWINAPI*)(
        cublasHandle_t, cublasOperation_t, cublasOperation_t,
        int, int, int, const float*,
        const float*, int, const float*, int,
        const float*, float*, int
    );
    using FnSsyrk = cublasStatus_t(CUBLASWINAPI*)(
        cublasHandle_t, cublasFillMode_t, cublasOperation_t,
        int, int, const float*,
        const float*, int,
        const float*, float*, int
    );
    using FnGemmEx = cublasStatus_t(CUBLASWINAPI*)(
        cublasHandle_t, cublasOperation_t, cublasOperation_t,
        int, int, int, const void*,
        const void*, cudaDataType_t, int,
        const void*, cudaDataType_t, int,
        const void*, void*, cudaDataType_t, int,
        cublasComputeType_t, cublasGemmAlgo_t
    );

    bool available = false;
    FnCreate create = nullptr;
    FnDestroy destroy = nullptr;
    FnSetStream set_stream = nullptr;
    FnSgemm sgemm = nullptr;
    FnSsyrk ssyrk = nullptr;
    FnGemmEx gemm_ex = nullptr;
};

const CublasApi& load_cublas_api() {
    static CublasApi api;
    static std::once_flag once;
    std::call_once(once, []() {
        auto append_env_dir_list = [](std::vector<std::string>& dst, const char* var, char sep) {
            if (const char* raw = std::getenv(var); raw && raw[0] != '\0') {
                std::string s(raw);
                size_t start = 0;
                while (start <= s.size()) {
                    size_t pos = s.find(sep, start);
                    std::string item = (pos == std::string::npos) ? s.substr(start) : s.substr(start, pos - start);
                    if (!item.empty()) {
                        dst.push_back(item);
                    }
                    if (pos == std::string::npos) break;
                    start = pos + 1;
                }
            }
        };
#ifdef _WIN32
        const char* candidates[] = {
#ifdef JX_CUDA_CUBLAS_DLL
            JX_CUDA_CUBLAS_DLL,
#endif
            "cublas64_12.dll",
            "cublas64_13.dll",
            "cublas64_11.dll",
        };
        HMODULE mod = nullptr;
        auto try_load_from_dirs = [&](const std::vector<std::string>& dirs) {
            for (const std::string& dir : dirs) {
                for (const char* name : candidates) {
                    std::string full = dir + "\\" + name;
                    mod = LoadLibraryExA(full.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
                    if (mod) return;
                }
            }
        };
        // 1. Highest priority: explicit JX_CUDA_CUBLAS_DIR (e.g. user pin or pip nvidia-cublas-cu12).
        std::vector<std::string> explicit_dirs;
        append_env_dir_list(explicit_dirs, "JX_CUDA_CUBLAS_DIR", ';');
        try_load_from_dirs(explicit_dirs);
        // 2. Default system / process DLL search order.
        if (!mod) {
            for (const char* name : candidates) {
                mod = LoadLibraryExA(name, nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
                if (!mod) {
                    mod = LoadLibraryA(name);
                }
                if (mod) break;
            }
        }
        // 3. Fallback: CUDA Toolkit / Conda environment directories.
        if (!mod) {
            std::vector<std::string> search_dirs;
            const char* env_roots[] = { "CUDA_PATH", "CUDA_HOME", "CUDAToolkit_ROOT" };
            for (const char* var : env_roots) {
                if (const char* val = std::getenv(var); val && val[0] != '\0') {
                    std::string root(val);
                    search_dirs.push_back(root + "\\bin");
                    search_dirs.push_back(root + "\\bin\\x64");
                }
            }
            if (const char* conda = std::getenv("CONDA_PREFIX"); conda && conda[0] != '\0') {
                search_dirs.push_back(std::string(conda) + "\\Library\\bin");
            }
            std::string cuda_base = "C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA";
            if (const char* pf = std::getenv("ProgramFiles"); pf && pf[0] != '\0') {
                cuda_base = std::string(pf) + "\\NVIDIA GPU Computing Toolkit\\CUDA";
            }
            WIN32_FIND_DATAA fd;
            HANDLE hfind = FindFirstFileA((cuda_base + "\\v*").c_str(), &fd);
            if (hfind != INVALID_HANDLE_VALUE) {
                auto parse_ver = [](const std::string& name) -> std::pair<int, int> {
                    int maj = 0, min = 0;
                    const char* p = name.c_str();
                    if (*p == 'v' || *p == 'V') ++p;
                    char* end = nullptr;
                    maj = static_cast<int>(std::strtol(p, &end, 10));
                    if (end && *end == '.') {
                        min = static_cast<int>(std::strtol(end + 1, nullptr, 10));
                    }
                    return { maj, min };
                };
                std::vector<std::pair<std::pair<int, int>, std::string>> ver_dirs;
                do {
                    if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 && fd.cFileName[0] != '.') {
                        std::string fname(fd.cFileName);
                        ver_dirs.push_back({ parse_ver(fname), cuda_base + "\\" + fname });
                    }
                } while (FindNextFileA(hfind, &fd));
                FindClose(hfind);
                std::sort(ver_dirs.rbegin(), ver_dirs.rend());
                for (const auto& kv : ver_dirs) {
                    search_dirs.push_back(kv.second + "\\bin");
                    search_dirs.push_back(kv.second + "\\bin\\x64");
                }
            }
            // Also check JanusX's auto-fetched minimal CUDA redist cache as a final fallback.
            std::string redist_base;
            if (const char* custom_cache = std::getenv("JANUSX_CUDA_CACHE_DIR"); custom_cache && custom_cache[0] != '\0') {
                redist_base = std::string(custom_cache);
            } else if (const char* local_app = std::getenv("LOCALAPPDATA"); local_app && local_app[0] != '\0') {
                redist_base = std::string(local_app) + "\\janusx\\cuda-redist";
            } else if (const char* user_prof = std::getenv("USERPROFILE"); user_prof && user_prof[0] != '\0') {
                redist_base = std::string(user_prof) + "\\.cache\\janusx\\cuda-redist";
            }
            if (!redist_base.empty()) {
                WIN32_FIND_DATAA rfd;
                HANDLE rh = FindFirstFileA((redist_base + "\\*").c_str(), &rfd);
                if (rh != INVALID_HANDLE_VALUE) {
                    std::vector<std::string> cached_dirs;
                    do {
                        if ((rfd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 && rfd.cFileName[0] != '.') {
                            cached_dirs.push_back(redist_base + "\\" + std::string(rfd.cFileName));
                        }
                    } while (FindNextFileA(rh, &rfd));
                    FindClose(rh);
                    std::sort(cached_dirs.rbegin(), cached_dirs.rend());
                    for (const std::string& cd : cached_dirs) {
                        search_dirs.push_back(cd + "\\bin");
                        search_dirs.push_back(cd + "\\bin\\x64");
                    }
                }
            }
            try_load_from_dirs(search_dirs);
        }
        if (!mod) return;
        auto sym = [&](const char* fn) -> void* {
            return reinterpret_cast<void*>(GetProcAddress(mod, fn));
        };
#else
        const char* candidates[] = {
            "libcublas.so.12",
            "libcublas.so.13",
            "libcublas.so.11",
            "libcublas.so",
        };
        const char* lt_candidates[] = {
            "libcublasLt.so.12",
            "libcublasLt.so.13",
            "libcublasLt.so.11",
            "libcublasLt.so",
        };
        void* mod = nullptr;
        auto try_dlopen_from_dirs = [&](const std::vector<std::string>& dirs) {
            for (const std::string& dir : dirs) {
                for (size_t idx = 0; idx < 4; ++idx) {
                    // Pre-load sibling libcublasLt when present so dlopen of
                    // libcublas.so.* succeeds even without LD_LIBRARY_PATH.
                    std::string lt_full = dir + "/" + lt_candidates[idx];
                    (void)dlopen(lt_full.c_str(), RTLD_LAZY | RTLD_GLOBAL);
                    std::string full = dir + "/" + candidates[idx];
                    mod = dlopen(full.c_str(), RTLD_LAZY | RTLD_LOCAL);
                    if (mod) return;
                }
            }
        };
        // 1. Highest priority: explicit JX_CUDA_CUBLAS_DIR (e.g. user pin or pip nvidia-cublas-cu12).
        std::vector<std::string> explicit_dirs;
        append_env_dir_list(explicit_dirs, "JX_CUDA_CUBLAS_DIR", ':');
        try_dlopen_from_dirs(explicit_dirs);
        // 2. Default system / LD_LIBRARY_PATH search order.
        if (!mod) {
            for (const char* name : candidates) {
                mod = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
                if (mod) break;
            }
        }
        // 3. Fallback: CUDA Toolkit / Conda environment directories.
        if (!mod) {
            std::vector<std::string> search_dirs;
            auto append_cuda_root_lib_dirs = [&](const std::string& root) {
                search_dirs.push_back(root + "/lib64");
#if defined(__aarch64__)
                search_dirs.push_back(root + "/targets/sbsa-linux/lib");
                search_dirs.push_back(root + "/targets/x86_64-linux/lib");
#else
                search_dirs.push_back(root + "/targets/x86_64-linux/lib");
                search_dirs.push_back(root + "/targets/sbsa-linux/lib");
#endif
                search_dirs.push_back(root + "/lib");
            };
            const char* env_roots[] = { "CUDA_PATH", "CUDA_HOME", "CUDAToolkit_ROOT" };
            for (const char* var : env_roots) {
                if (const char* val = std::getenv(var); val && val[0] != '\0') {
                    append_cuda_root_lib_dirs(std::string(val));
                }
            }
            if (const char* conda = std::getenv("CONDA_PREFIX"); conda && conda[0] != '\0') {
                append_cuda_root_lib_dirs(std::string(conda));
            }
            append_cuda_root_lib_dirs("/usr/local/cuda");
            // Also check JanusX's auto-fetched minimal CUDA redist cache as a final fallback.
            std::string redist_base;
            if (const char* custom_cache = std::getenv("JANUSX_CUDA_CACHE_DIR"); custom_cache && custom_cache[0] != '\0') {
                redist_base = std::string(custom_cache);
            } else if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && xdg[0] != '\0') {
                redist_base = std::string(xdg) + "/janusx/cuda-redist";
            } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
                redist_base = std::string(home) + "/.cache/janusx/cuda-redist";
            }
            if (!redist_base.empty()) {
                if (DIR* dp = opendir(redist_base.c_str())) {
                    std::vector<std::string> cached_dirs;
                    while (struct dirent* ent = readdir(dp)) {
                        if (ent->d_name[0] == '.') continue;
                        cached_dirs.push_back(redist_base + "/" + std::string(ent->d_name));
                    }
                    closedir(dp);
                    std::sort(cached_dirs.rbegin(), cached_dirs.rend());
                    for (const std::string& cd : cached_dirs) {
                        append_cuda_root_lib_dirs(cd);
                    }
                }
            }
            try_dlopen_from_dirs(search_dirs);
        }
        if (!mod) return;
        auto sym = [&](const char* fn) -> void* {
            return dlsym(mod, fn);
        };
#endif
        api.create = reinterpret_cast<CublasApi::FnCreate>(sym("cublasCreate_v2"));
        api.destroy = reinterpret_cast<CublasApi::FnDestroy>(sym("cublasDestroy_v2"));
        api.set_stream = reinterpret_cast<CublasApi::FnSetStream>(sym("cublasSetStream_v2"));
        api.sgemm = reinterpret_cast<CublasApi::FnSgemm>(sym("cublasSgemm_v2"));
        api.ssyrk = reinterpret_cast<CublasApi::FnSsyrk>(sym("cublasSsyrk_v2"));
        api.gemm_ex = reinterpret_cast<CublasApi::FnGemmEx>(sym("cublasGemmEx"));
        api.available = (api.create && api.destroy && api.set_stream && api.sgemm && api.ssyrk && api.gemm_ex);
    });
    return api;
}

static std::mutex& cuda_device_alloc_mutex(int device_id) {
    static std::mutex map_mu;
    static std::unordered_map<int, std::unique_ptr<std::mutex>> by_dev;
    std::lock_guard<std::mutex> guard(map_mu);
    auto& mu_ptr = by_dev[device_id];
    if (!mu_ptr) {
        mu_ptr = std::make_unique<std::mutex>();
    }
    return *mu_ptr;
}

static bool bind_cuda_device(int device_id, char* err_buf, size_t err_cap) {
    if (device_id < 0) {
        write_err(err_buf, err_cap, "Invalid CUDA device_id");
        return false;
    }
    return check_cuda(cudaSetDevice(device_id), "cudaSetDevice", err_buf, err_cap);
}

inline uint64_t cuda_usable_95pct_bytes(uint64_t avail_bytes) {
    return (avail_bytes / 20u) * 19u + ((avail_bytes % 20u) * 19u) / 20u;
}

bool cuda_check_vram_budget_delta(
    size_t delta_bytes,
    char* err_buf,
    size_t err_cap
) {
    if (delta_bytes == 0u) {
        return true;
    }
    size_t free_mem = 0u;
    size_t total_mem = 0u;
    if (cudaMemGetInfo(&free_mem, &total_mem) != cudaSuccess || total_mem == 0u) {
        write_err(err_buf, err_cap, "Failed to query CUDA VRAM for 95% available memory guard");
        return false;
    }
    const uint64_t usable_free = cuda_usable_95pct_bytes(static_cast<uint64_t>(free_mem));
    if (usable_free == 0u || static_cast<uint64_t>(delta_bytes) > usable_free) {
        write_err(err_buf, err_cap, "CUDA VRAM allocation exceeds 95% available memory ceiling");
        return false;
    }
    return true;
}

bool ensure_device_buffer(
    void*& ptr,
    size_t& cap_bytes,
    size_t need_bytes,
    char* err_buf,
    size_t err_cap
) {
    size_t alloc_bytes = std::max<size_t>(need_bytes, 64u);
    if (ptr != nullptr && cap_bytes >= alloc_bytes) {
        return true;
    }
    int dev_id = -1;
    (void)cudaGetDevice(&dev_id);
    std::lock_guard<std::mutex> alloc_lock(cuda_device_alloc_mutex(dev_id));
    size_t target = std::max(alloc_bytes, cap_bytes + (cap_bytes >> 2));
    size_t delta = target > cap_bytes ? (target - cap_bytes) : 0u;
    if (!cuda_check_vram_budget_delta(delta, err_buf, err_cap)) {
        if (target > alloc_bytes) {
            target = alloc_bytes;
            delta = target > cap_bytes ? (target - cap_bytes) : 0u;
            if (!cuda_check_vram_budget_delta(delta, err_buf, err_cap)) {
                return false;
            }
        } else {
            return false;
        }
    }
    if (ptr != nullptr) {
        cudaError_t free_err = cudaFree(ptr);
        if (!check_cuda(free_err, "cudaFree staging buffer", err_buf, err_cap)) {
            return false;
        }
        ptr = nullptr;
        cap_bytes = 0;
    }
    void* next = nullptr;
    cudaError_t err = cudaMalloc(&next, target);
    if (err != cudaSuccess || next == nullptr) {
        check_cuda(err, "cudaMalloc staging buffer", err_buf, err_cap);
        return false;
    }
    ptr = next;
    cap_bytes = target;
    return true;
}

bool ensure_pinned_host_buffer(
    void*& ptr,
    size_t& cap_bytes,
    size_t need_bytes,
    char* err_buf,
    size_t err_cap
) {
    size_t alloc_bytes = std::max<size_t>(need_bytes, 64u);
    if (ptr != nullptr && cap_bytes >= alloc_bytes) {
        return true;
    }
    size_t grown = std::max(alloc_bytes, cap_bytes + (cap_bytes >> 2));
    if (ptr != nullptr) {
        cudaFreeHost(ptr);
        ptr = nullptr;
        cap_bytes = 0;
    }
    void* next = nullptr;
    cudaError_t err = cudaHostAlloc(&next, grown, cudaHostAllocDefault);
    if (err != cudaSuccess || next == nullptr) {
        check_cuda(err, "cudaHostAlloc pinned buffer", err_buf, err_cap);
        return false;
    }
    ptr = next;
    cap_bytes = grown;
    return true;
}

// =============================================================================
// Device Kernels (Register-fused 2-bit PLINK BED linear algebra)
// =============================================================================

__device__ __forceinline__ float decode_2bit(uint32_t code, float4 lut) {
    const float lo = ((code & 1u) != 0u) ? lut.y : lut.x;
    const float hi = ((code & 1u) != 0u) ? lut.w : lut.z;
    return ((code & 2u) != 0u) ? hi : lo;
}

// 1. K = 1 Forward: t = Z @ v (128 threads = 4 warps, 1 warp per SNP row)
__global__ void bed2bit_gemv_k1(
    const uint8_t* __restrict__ packed,
    const float4* __restrict__ row_luts,
    const float4* __restrict__ v_padded,
    float* __restrict__ t_out,
    BedGemmParams p,
    const uint32_t* __restrict__ row_indices
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= p.M) return;

    const uint32_t src_row = (p.use_row_indices != 0u) ? row_indices[row] : row;
    const float4 lut = row_luts[row];
    const uint8_t* row_ptr = packed + static_cast<uint64_t>(src_row) * static_cast<uint64_t>(p.bytes_per_snp);
    float acc = 0.0f;

    for (uint32_t b = lane; b < p.bytes_per_snp; b += 32u) {
        const uint32_t byte_u8 = static_cast<uint32_t>(row_ptr[b]);
        const float4 q4 = v_padded[b];
        acc = fmaf(decode_2bit(byte_u8 & 3u, lut), q4.x, acc);
        acc = fmaf(decode_2bit((byte_u8 >> 2u) & 3u, lut), q4.y, acc);
        acc = fmaf(decode_2bit((byte_u8 >> 4u) & 3u, lut), q4.z, acc);
        acc = fmaf(decode_2bit((byte_u8 >> 6u) & 3u, lut), q4.w, acc);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0u) {
        t_out[row] = acc;
    }
}

// 2. K = 1 Backward: Y_partials[strip, b] = sum_r Z[r, 4b..4b+3]^T * t[r]
__global__ void bed2bit_zt_k1_strip(
    const uint8_t* __restrict__ packed,
    const float4* __restrict__ row_luts,
    const float* __restrict__ t_in,
    float4* __restrict__ partials,
    BedGemmParams p,
    const uint32_t* __restrict__ row_indices
) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t strip = blockIdx.y;
    if (b >= p.bytes_per_snp || strip >= p.n_strips) return;

    const uint32_t r_start = strip * p.strip_rows;
    const uint32_t r_end = (r_start + p.strip_rows < p.M) ? (r_start + p.strip_rows) : p.M;
    const uint32_t bps = p.bytes_per_snp;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t r = r_start; r < r_end; ++r) {
        const float tr = t_in[r];
        if (tr == 0.0f) continue;
        const uint32_t src_r = (p.use_row_indices != 0u) ? row_indices[r] : r;
        const float4 base_lut = row_luts[r];
        const float4 lut = make_float4(base_lut.x * tr, base_lut.y * tr, base_lut.z * tr, base_lut.w * tr);
        const uint32_t byte_u8 = static_cast<uint32_t>(
            packed[static_cast<uint64_t>(src_r) * static_cast<uint64_t>(bps) + static_cast<uint64_t>(b)]
        );
        acc.x += decode_2bit(byte_u8 & 3u, lut);
        acc.y += decode_2bit((byte_u8 >> 2u) & 3u, lut);
        acc.z += decode_2bit((byte_u8 >> 4u) & 3u, lut);
        acc.w += decode_2bit((byte_u8 >> 6u) & 3u, lut);
    }

    partials[static_cast<uint64_t>(strip) * static_cast<uint64_t>(bps) + static_cast<uint64_t>(b)] = acc;
}

__global__ void bed2bit_reduce_k1(
    const float4* __restrict__ partials,
    float4* __restrict__ y_out,
    BedGemmParams p
) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= p.bytes_per_snp) return;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0u; s < p.n_strips; ++s) {
        const float4 v = partials[static_cast<uint64_t>(s) * static_cast<uint64_t>(p.bytes_per_snp) + static_cast<uint64_t>(b)];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }
    y_out[b] = sum;
}

__global__ void bed2bit_reduce_k1_acc_f64(
    const float4* __restrict__ partials,
    double* __restrict__ y_out_f64,
    BedGemmParams p,
    uint32_t accumulate
) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= p.bytes_per_snp) return;
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0u; s < p.n_strips; ++s) {
        const float4 v = partials[static_cast<uint64_t>(s) * static_cast<uint64_t>(p.bytes_per_snp) + static_cast<uint64_t>(b)];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }
    const uint64_t base = static_cast<uint64_t>(b) * 4u;
    if (accumulate != 0u) {
        y_out_f64[base]      += static_cast<double>(sum.x);
        y_out_f64[base + 1u] += static_cast<double>(sum.y);
        y_out_f64[base + 2u] += static_cast<double>(sum.z);
        y_out_f64[base + 3u] += static_cast<double>(sum.w);
    } else {
        y_out_f64[base]      = static_cast<double>(sum.x);
        y_out_f64[base + 1u] = static_cast<double>(sum.y);
        y_out_f64[base + 2u] = static_cast<double>(sum.z);
        y_out_f64[base + 3u] = static_cast<double>(sum.w);
    }
}

// 3. Shared-memory register-tiled Forward: T = Z @ V
//    Block: 128 threads (4 warps), computes 32 rows x K_TILE cols (K_TILE = 8, 16, 32).
//    Loads 32 consecutive packed BED bytes per row (full 32-byte coalesced warp
//    transactions) into shared sPacked[32][32] and decodes 2-bit codes on the fly.
template <uint32_t K_TILE>
__global__ void bed2bit_gemm_fwd_tile(
    const uint8_t* __restrict__ packed,
    const float4* __restrict__ row_luts,
    const float* __restrict__ v_rm,
    float* __restrict__ t_out,
    BedGemmParams p,
    const uint32_t* __restrict__ row_indices
) {
    constexpr uint32_t COLS_PER_THREAD = K_TILE / 8u;
    const uint32_t m_base = blockIdx.y * 32u;
    const uint32_t k_base = blockIdx.x * K_TILE;
    if (m_base >= p.M || k_base >= p.K_pad) return;

    __shared__ uint32_t sSrcRow[32];
    __shared__ uint8_t sPacked[32][32];
    __shared__ float sV[32][K_TILE + 1];

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5u;   // 0..3
    const uint32_t lane = tid & 31u;  // 0..31
    const uint32_t r0 = tid >> 3u;    // 0..15
    const uint32_t r1 = r0 + 16u;     // 16..31
    const uint32_t c_lane = tid & 7u; // 0..7

    if (tid < 32u) {
        const uint32_t gr = m_base + tid;
        sSrcRow[tid] = (gr < p.M) ? ((p.use_row_indices != 0u) ? row_indices[gr] : gr) : 0u;
    }
    __syncthreads();

    const uint32_t g_r0 = m_base + r0;
    const uint32_t g_r1 = m_base + r1;
    const float4 lut0 = (g_r0 < p.M) ? row_luts[g_r0] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 lut1 = (g_r1 < p.M) ? row_luts[g_r1] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float acc0[COLS_PER_THREAD];
    float acc1[COLS_PER_THREAD];
    #pragma unroll
    for (uint32_t j = 0u; j < COLS_PER_THREAD; ++j) {
        acc0[j] = 0.0f;
        acc1[j] = 0.0f;
    }

    const uint32_t bps = p.bytes_per_snp;
    for (uint32_t b0 = 0u; b0 < bps; b0 += 32u) {
        // 1) Coalesced 32-byte warp loads for 32 rows x 32 bytes (= 128 samples)
        const uint32_t gb_load = b0 + lane;
        #pragma unroll
        for (uint32_t step = 0u; step < 8u; ++step) {
            const uint32_t rr = wid + step * 4u;
            const uint32_t gr = m_base + rr;
            sPacked[rr][lane] = (gr < p.M && gb_load < bps)
                ? packed[static_cast<uint64_t>(sSrcRow[rr]) * static_cast<uint64_t>(bps) + static_cast<uint64_t>(gb_load)]
                : static_cast<uint8_t>(0u);
        }

        // 2) Process 4 sub-tiles of 8 bytes (32 samples) each, decoding directly from sPacked
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            const uint32_t b_sub = b0 + sub * 8u;
            if (b_sub >= bps) break;

            const uint32_t s0 = b_sub * 4u;
            constexpr uint32_t TOTAL_V = 32u * K_TILE;
            for (uint32_t idx = tid; idx < TOTAL_V; idx += 128u) {
                const uint32_t vr = idx / K_TILE;
                const uint32_t vc = idx % K_TILE;
                const uint32_t gs = s0 + vr;
                sV[vr][vc] = (gs < p.padded_n)
                    ? v_rm[static_cast<uint64_t>(gs) * static_cast<uint64_t>(p.K_pad) + static_cast<uint64_t>(k_base + vc)]
                    : 0.0f;
            }

            __syncthreads();

            const uint32_t sub_off = sub * 8u;
            #pragma unroll
            for (uint32_t b = 0u; b < 8u; ++b) {
                const uint32_t byte0 = static_cast<uint32_t>(sPacked[r0][sub_off + b]);
                const uint32_t byte1 = static_cast<uint32_t>(sPacked[r1][sub_off + b]);
                const float a0_0 = decode_2bit(byte0 & 3u, lut0);
                const float a0_1 = decode_2bit((byte0 >> 2u) & 3u, lut0);
                const float a0_2 = decode_2bit((byte0 >> 4u) & 3u, lut0);
                const float a0_3 = decode_2bit((byte0 >> 6u) & 3u, lut0);
                const float a1_0 = decode_2bit(byte1 & 3u, lut1);
                const float a1_1 = decode_2bit((byte1 >> 2u) & 3u, lut1);
                const float a1_2 = decode_2bit((byte1 >> 4u) & 3u, lut1);
                const float a1_3 = decode_2bit((byte1 >> 6u) & 3u, lut1);
                const uint32_t ks = b * 4u;
                #pragma unroll
                for (uint32_t j = 0u; j < COLS_PER_THREAD; ++j) {
                    const uint32_t col = c_lane + j * 8u;
                    const float v0 = sV[ks + 0u][col];
                    const float v1 = sV[ks + 1u][col];
                    const float v2 = sV[ks + 2u][col];
                    const float v3 = sV[ks + 3u][col];
                    acc0[j] = fmaf(a0_0, v0, acc0[j]);
                    acc0[j] = fmaf(a0_1, v1, acc0[j]);
                    acc0[j] = fmaf(a0_2, v2, acc0[j]);
                    acc0[j] = fmaf(a0_3, v3, acc0[j]);
                    acc1[j] = fmaf(a1_0, v0, acc1[j]);
                    acc1[j] = fmaf(a1_1, v1, acc1[j]);
                    acc1[j] = fmaf(a1_2, v2, acc1[j]);
                    acc1[j] = fmaf(a1_3, v3, acc1[j]);
                }
            }

            __syncthreads();
        }
    }

    #pragma unroll
    for (uint32_t j = 0u; j < COLS_PER_THREAD; ++j) {
        const uint32_t gc = k_base + c_lane + j * 8u;
        if (gc < p.K_out_stride) {
            if (g_r0 < p.M) {
                t_out[static_cast<uint64_t>(g_r0) * static_cast<uint64_t>(p.K_out_stride) + static_cast<uint64_t>(gc)] =
                    (gc < p.K) ? acc0[j] : 0.0f;
            }
            if (g_r1 < p.M) {
                t_out[static_cast<uint64_t>(g_r1) * static_cast<uint64_t>(p.K_out_stride) + static_cast<uint64_t>(gc)] =
                    (gc < p.K) ? acc1[j] : 0.0f;
            }
        }
    }
}

// 4. Shared-memory register-tiled Backward: Y_partials[strip, padded_n, K_pad] = Z^T @ T
//    Block: 128 threads (4 warps), handles 32 packed bytes (= 128 samples) per block
//    with full 32-byte coalesced warp loads into sPacked[32][32].
template <uint32_t K_TILE>
__global__ void bed2bit_zt_tile_strip(
    const uint8_t* __restrict__ packed,
    const float4* __restrict__ row_luts,
    const float* __restrict__ t_in,
    float* __restrict__ partials,
    BedGemmParams p,
    const uint32_t* __restrict__ row_indices
) {
    const uint32_t b0 = blockIdx.x * 32u;
    const uint32_t strip = blockIdx.y;
    const uint32_t k_base = blockIdx.z * K_TILE;
    if (b0 >= p.bytes_per_snp || strip >= p.n_strips || k_base >= p.K_pad) return;

    __shared__ uint8_t sPacked[32][32];
    __shared__ float4 sLuts[32];
    __shared__ float sT[32][K_TILE + 1];

    const uint32_t r_start = strip * p.strip_rows;
    const uint32_t r_end = (r_start + p.strip_rows < p.M) ? (r_start + p.strip_rows) : p.M;
    const uint32_t bps = p.bytes_per_snp;

    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t b_local = tid >> 2u;         // 0..31
    const uint32_t shift = (tid & 3u) * 2u;     // 0, 2, 4, 6
    const uint32_t gb_load = b0 + lane;

    float acc[K_TILE];
    #pragma unroll
    for (uint32_t c = 0u; c < K_TILE; ++c) {
        acc[c] = 0.0f;
    }

    for (uint32_t rm = r_start; rm < r_end; rm += 32u) {
        #pragma unroll
        for (uint32_t step = 0u; step < 8u; ++step) {
            const uint32_t rr = wid + step * 4u;
            const uint32_t gr = rm + rr;
            if (gr < r_end && gb_load < bps) {
                const uint32_t src_r = (p.use_row_indices != 0u) ? row_indices[gr] : gr;
                sPacked[rr][lane] = packed[static_cast<uint64_t>(src_r) * static_cast<uint64_t>(bps) + static_cast<uint64_t>(gb_load)];
            } else {
                sPacked[rr][lane] = static_cast<uint8_t>(0u);
            }
        }
        if (tid < 32u) {
            const uint32_t gr = rm + tid;
            sLuts[tid] = (gr < r_end) ? row_luts[gr] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        constexpr uint32_t TOTAL_T = 32u * K_TILE;
        for (uint32_t idx = tid; idx < TOTAL_T; idx += 128u) {
            const uint32_t tr = idx / K_TILE;
            const uint32_t tc = idx % K_TILE;
            const uint32_t gr = rm + tr;
            sT[tr][tc] = (gr < r_end)
                ? t_in[static_cast<uint64_t>(gr) * static_cast<uint64_t>(p.K_pad) + static_cast<uint64_t>(k_base + tc)]
                : 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (uint32_t rs = 0u; rs < 32u; ++rs) {
            const uint32_t byte_u8 = static_cast<uint32_t>(sPacked[rs][b_local]);
            const float a = decode_2bit((byte_u8 >> shift) & 3u, sLuts[rs]);
            #pragma unroll
            for (uint32_t c = 0u; c < K_TILE; ++c) {
                acc[c] = fmaf(a, sT[rs][c], acc[c]);
            }
        }

        __syncthreads();
    }

    const uint32_t gs = b0 * 4u + tid;
    if (gs < p.padded_n) {
        const uint64_t strip_off = static_cast<uint64_t>(strip) * static_cast<uint64_t>(p.padded_n) * static_cast<uint64_t>(p.K_pad);
        const uint64_t row_off = strip_off + static_cast<uint64_t>(gs) * static_cast<uint64_t>(p.K_pad) + static_cast<uint64_t>(k_base);
        #pragma unroll
        for (uint32_t c = 0u; c < K_TILE; ++c) {
            partials[row_off + static_cast<uint64_t>(c)] = acc[c];
        }
    }
}

// 5. Row-major strip reduction: partials[n_strips, padded_n, K_pad] -> y_out[padded_n, K_pad]
__global__ void bed2bit_reduce_rm(
    const float* __restrict__ partials,
    float* __restrict__ y_out,
    BedGemmParams p
) {
    const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= p.K_pad) return;

    const uint64_t stride = static_cast<uint64_t>(p.padded_n) * static_cast<uint64_t>(p.K_pad);
    const uint32_t s_step = gridDim.y * blockDim.y;
    for (uint32_t s = blockIdx.y * blockDim.y + threadIdx.y; s < p.padded_n; s += s_step) {
        float sum = 0.0f;
        const uint64_t offset = static_cast<uint64_t>(s) * static_cast<uint64_t>(p.K_pad) + static_cast<uint64_t>(k);
        for (uint32_t st = 0u; st < p.n_strips; ++st) {
            sum += partials[static_cast<uint64_t>(st) * stride + offset];
        }
        y_out[offset] = sum;
    }
}

__global__ void bed2bit_reduce_rm_acc_f64(
    const float* __restrict__ partials,
    double* __restrict__ y_out_f64,
    BedGemmParams p,
    uint32_t accumulate
) {
    const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= p.K_pad) return;

    const uint64_t stride = static_cast<uint64_t>(p.padded_n) * static_cast<uint64_t>(p.K_pad);
    const uint32_t s_step = gridDim.y * blockDim.y;
    for (uint32_t s = blockIdx.y * blockDim.y + threadIdx.y; s < p.padded_n; s += s_step) {
        float sum = 0.0f;
        const uint64_t offset = static_cast<uint64_t>(s) * static_cast<uint64_t>(p.K_pad) + static_cast<uint64_t>(k);
        for (uint32_t st = 0u; st < p.n_strips; ++st) {
            sum += partials[static_cast<uint64_t>(st) * stride + offset];
        }
        if (accumulate != 0u) {
            y_out_f64[offset] += static_cast<double>(sum);
        } else {
            y_out_f64[offset] = static_cast<double>(sum);
        }
    }
}

// 5b. Exact-K (K=2..8) CUDA ZTZ fast path:
//     - Transpose V[padded_n, K_pad] -> Q_cm[K, padded_n] into existing partials buffer (zero extra VRAM)
//     - 4 rows/warp Fwd reusing Q_cm float4 across 4 rows and decoding each 2-bit byte once across all K
//     - Exact-K coalesced byte-per-thread Adj writing column-major float4 partials[n_strips, K, bytes_per_snp]
//     - Exact-K coalesced float4 strip reduction into row-major Y[padded_n, K_pad]
template <uint32_t K_VAL>
__global__ void bed2bit_transpose_rm_to_cm(
    const float* __restrict__ v_rm,
    float* __restrict__ q_cm,
    uint32_t padded_n,
    uint32_t k_pad
) {
    const uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= padded_n) return;
    const float* src = v_rm + static_cast<uint64_t>(s) * static_cast<uint64_t>(k_pad);
    #pragma unroll
    for (uint32_t c = 0u; c < K_VAL; ++c) {
        q_cm[static_cast<uint64_t>(c) * static_cast<uint64_t>(padded_n) + static_cast<uint64_t>(s)] = src[c];
    }
}

template <uint32_t K_VAL>
__global__ void bed2bit_gemm_fwd_warp4_preloadq(
    const uint8_t* __restrict__ packed,
    const float4* __restrict__ row_luts,
    const float4* __restrict__ q_cm4,
    float* __restrict__ t_out,
    BedGemmParams p,
    const uint32_t* __restrict__ row_indices,
    uint32_t b_start,
    uint32_t b_end,
    uint32_t acc_flag
) {
    __shared__ float4 s_lut[4][4];
    __shared__ const uint8_t* s_row_ptr[4][4];

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row_base = (blockIdx.x * 4u + warp_id) * 4u;
    if (row_base >= p.M) return;

    const uint32_t bps = p.bytes_per_snp;
    const uint64_t bps64 = static_cast<uint64_t>(bps);
    if (lane < 4u) {
        const uint32_t gr = min(row_base + lane, p.M - 1u);
        const uint32_t src_row = (p.use_row_indices != 0u) ? row_indices[gr] : gr;
        s_row_ptr[warp_id][lane] = packed + static_cast<uint64_t>(src_row) * bps64;
        s_lut[warp_id][lane] = row_luts[gr];
    }
    __syncwarp();

    float acc[4][K_VAL];
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        #pragma unroll
        for (uint32_t c = 0u; c < K_VAL; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    uint32_t b_cur = b_start;
    const bool u32_aligned =
        ((reinterpret_cast<uintptr_t>(packed) & 3u) == 0u) &&
        ((bps & 3u) == 0u) &&
        ((b_start & 3u) == 0u);
    if (u32_aligned) {
        const uint32_t b_vec_end = b_start + (((b_end - b_start) >> 7u) << 7u);
        const uint32_t lane_word = lane >> 2u;
        const uint32_t lane_shift = (lane & 3u) << 3u;
        #pragma unroll 1
        for (; b_cur < b_vec_end; b_cur += 128u) {
            const uint32_t w_idx = (b_cur >> 2u) + lane;
            uint32_t w[4];
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                w[r] = reinterpret_cast<const uint32_t*>(s_row_ptr[warp_id][r])[w_idx];
            }
            #pragma unroll 1
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t b = b_cur + (j << 5u) + lane;
                const uint32_t src_lane = (j << 3u) | lane_word;
                float4 q[K_VAL];
                #pragma unroll
                for (uint32_t c = 0u; c < K_VAL; ++c) {
                    q[c] = q_cm4[static_cast<uint64_t>(c) * bps64 + static_cast<uint64_t>(b)];
                }
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint32_t word = __shfl_sync(0xffffffffu, w[r], src_lane);
                    const uint32_t byte_u8 = (word >> lane_shift) & 0xffu;
                    const float4 lut = s_lut[warp_id][r];
                    const float z0 = decode_2bit(byte_u8 & 3u, lut);
                    const float z1 = decode_2bit((byte_u8 >> 2u) & 3u, lut);
                    const float z2 = decode_2bit((byte_u8 >> 4u) & 3u, lut);
                    const float z3 = decode_2bit((byte_u8 >> 6u) & 3u, lut);
                    #pragma unroll
                    for (uint32_t c = 0u; c < K_VAL; ++c) {
                        float a = acc[r][c];
                        a = fmaf(z0, q[c].x, a);
                        a = fmaf(z1, q[c].y, a);
                        a = fmaf(z2, q[c].z, a);
                        a = fmaf(z3, q[c].w, a);
                        acc[r][c] = a;
                    }
                }
            }
        }
    }

    #pragma unroll 1
    for (uint32_t b = b_cur + lane; b < b_end; b += 32u) {
        float4 q[K_VAL];
        #pragma unroll
        for (uint32_t c = 0u; c < K_VAL; ++c) {
            q[c] = q_cm4[static_cast<uint64_t>(c) * bps64 + static_cast<uint64_t>(b)];
        }

        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t byte_u8 = static_cast<uint32_t>(s_row_ptr[warp_id][r][b]);
            const float4 lut = s_lut[warp_id][r];
            const float z0 = decode_2bit(byte_u8 & 3u, lut);
            const float z1 = decode_2bit((byte_u8 >> 2u) & 3u, lut);
            const float z2 = decode_2bit((byte_u8 >> 4u) & 3u, lut);
            const float z3 = decode_2bit((byte_u8 >> 6u) & 3u, lut);
            #pragma unroll
            for (uint32_t c = 0u; c < K_VAL; ++c) {
                float a = acc[r][c];
                a = fmaf(z0, q[c].x, a);
                a = fmaf(z1, q[c].y, a);
                a = fmaf(z2, q[c].z, a);
                a = fmaf(z3, q[c].w, a);
                acc[r][c] = a;
            }
        }
    }

    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        if (row_base + r >= p.M) break;
        #pragma unroll
        for (uint32_t c = 0u; c < K_VAL; ++c) {
            float v = acc[r][c];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, offset);
            }
            if (lane == 0u) {
                const uint64_t out_idx = static_cast<uint64_t>(row_base + r) * static_cast<uint64_t>(p.K_out_stride) + static_cast<uint64_t>(c);
                if (acc_flag != 0u) {
                    t_out[out_idx] += v;
                } else {
                    t_out[out_idx] = v;
                }
            }
        }
    }
}

template <uint32_t K_VAL>
__global__ void bed2bit_gemm_fwd_warp4(
    const uint8_t* __restrict__ packed,
    const float4* __restrict__ row_luts,
    const float4* __restrict__ q_cm4,
    float* __restrict__ t_out,
    BedGemmParams p,
    const uint32_t* __restrict__ row_indices,
    uint32_t b_start,
    uint32_t b_end,
    uint32_t acc_flag
) {
    __shared__ float4 s_lut[4][4];
    __shared__ const uint8_t* s_row_ptr[4][4];

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row_base = (blockIdx.x * 4u + warp_id) * 4u;
    if (row_base >= p.M) return;

    const uint32_t bps = p.bytes_per_snp;
    const uint64_t bps64 = static_cast<uint64_t>(bps);
    if (lane < 4u) {
        const uint32_t gr = min(row_base + lane, p.M - 1u);
        const uint32_t src_row = (p.use_row_indices != 0u) ? row_indices[gr] : gr;
        s_row_ptr[warp_id][lane] = packed + static_cast<uint64_t>(src_row) * bps64;
        s_lut[warp_id][lane] = row_luts[gr];
    }
    __syncwarp();

    float acc[4][K_VAL];
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        #pragma unroll
        for (uint32_t c = 0u; c < K_VAL; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    uint32_t b_cur = b_start;
    const bool u32_aligned =
        ((reinterpret_cast<uintptr_t>(packed) & 3u) == 0u) &&
        ((bps & 3u) == 0u) &&
        ((b_start & 3u) == 0u);
    if (u32_aligned) {
        const uint32_t b_vec_end = b_start + (((b_end - b_start) >> 7u) << 7u);
        const uint32_t lane_word = lane >> 2u;
        const uint32_t lane_shift = (lane & 3u) << 3u;
        #pragma unroll 1
        for (; b_cur < b_vec_end; b_cur += 128u) {
            const uint32_t w_idx = (b_cur >> 2u) + lane;
            uint32_t w[4];
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                w[r] = reinterpret_cast<const uint32_t*>(s_row_ptr[warp_id][r])[w_idx];
            }
            #pragma unroll 1
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t b = b_cur + (j << 5u) + lane;
                const uint32_t src_lane = (j << 3u) | lane_word;
                float4 z[4];
                #pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    const uint32_t word = __shfl_sync(0xffffffffu, w[r], src_lane);
                    const uint32_t byte_u8 = (word >> lane_shift) & 0xffu;
                    const float4 lut = s_lut[warp_id][r];
                    z[r].x = decode_2bit(byte_u8 & 3u, lut);
                    z[r].y = decode_2bit((byte_u8 >> 2u) & 3u, lut);
                    z[r].z = decode_2bit((byte_u8 >> 4u) & 3u, lut);
                    z[r].w = decode_2bit((byte_u8 >> 6u) & 3u, lut);
                }
                #pragma unroll
                for (uint32_t c = 0u; c < K_VAL; ++c) {
                    const float4 q4 = q_cm4[static_cast<uint64_t>(c) * bps64 + static_cast<uint64_t>(b)];
                    #pragma unroll
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        float a = acc[r][c];
                        a = fmaf(z[r].x, q4.x, a);
                        a = fmaf(z[r].y, q4.y, a);
                        a = fmaf(z[r].z, q4.z, a);
                        a = fmaf(z[r].w, q4.w, a);
                        acc[r][c] = a;
                    }
                }
            }
        }
    }

    #pragma unroll 1
    for (uint32_t b = b_cur + lane; b < b_end; b += 32u) {
        float4 z[4];
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t byte_u8 = static_cast<uint32_t>(s_row_ptr[warp_id][r][b]);
            const float4 lut = s_lut[warp_id][r];
            z[r].x = decode_2bit(byte_u8 & 3u, lut);
            z[r].y = decode_2bit((byte_u8 >> 2u) & 3u, lut);
            z[r].z = decode_2bit((byte_u8 >> 4u) & 3u, lut);
            z[r].w = decode_2bit((byte_u8 >> 6u) & 3u, lut);
        }

        #pragma unroll
        for (uint32_t c = 0u; c < K_VAL; ++c) {
            const float4 q4 = q_cm4[static_cast<uint64_t>(c) * bps64 + static_cast<uint64_t>(b)];
            #pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                float a = acc[r][c];
                a = fmaf(z[r].x, q4.x, a);
                a = fmaf(z[r].y, q4.y, a);
                a = fmaf(z[r].z, q4.z, a);
                a = fmaf(z[r].w, q4.w, a);
                acc[r][c] = a;
            }
        }
    }

    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        if (row_base + r >= p.M) break;
        #pragma unroll
        for (uint32_t c = 0u; c < K_VAL; ++c) {
            float v = acc[r][c];
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, offset);
            }
            if (lane == 0u) {
                const uint64_t out_idx = static_cast<uint64_t>(row_base + r) * static_cast<uint64_t>(p.K_out_stride) + static_cast<uint64_t>(c);
                if (acc_flag != 0u) {
                    t_out[out_idx] += v;
                } else {
                    t_out[out_idx] = v;
                }
            }
        }
    }
}

template <uint32_t K_VAL>
__global__ void bed2bit_zt_exact_k_strip_contig(
    const uint8_t* __restrict__ packed,
    const float4* __restrict__ row_luts,
    const float* __restrict__ t_in,
    float4* __restrict__ partials_cm4,
    BedGemmParams p
) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t strip = blockIdx.y;
    if (b >= p.bytes_per_snp || strip >= p.n_strips) return;

    const uint32_t r_start = strip * p.strip_rows;
    const uint32_t r_end = (r_start + p.strip_rows < p.M) ? (r_start + p.strip_rows) : p.M;
    const uint32_t bps = p.bytes_per_snp;
    const uint32_t k_stride = p.K_pad;

    float acc0[K_VAL];
    float acc1[K_VAL];
    float acc2[K_VAL];
    float acc3[K_VAL];
    #pragma unroll
    for (uint32_t c = 0u; c < K_VAL; ++c) {
        acc0[c] = 0.0f;
        acc1[c] = 0.0f;
        acc2[c] = 0.0f;
        acc3[c] = 0.0f;
    }

    const uint64_t bps64 = static_cast<uint64_t>(bps);
    const uint64_t k_stride64 = static_cast<uint64_t>(k_stride);
    uint64_t p_off = static_cast<uint64_t>(r_start) * bps64 + static_cast<uint64_t>(b);
    uint64_t t_off = static_cast<uint64_t>(r_start) * k_stride64;

    #pragma unroll 1
    for (uint32_t r = r_start; r < r_end; ++r) {
        const float4 lut = row_luts[r];
        const uint32_t byte_u8 = static_cast<uint32_t>(packed[p_off]);
        const float z0 = decode_2bit(byte_u8 & 3u, lut);
        const float z1 = decode_2bit((byte_u8 >> 2u) & 3u, lut);
        const float z2 = decode_2bit((byte_u8 >> 4u) & 3u, lut);
        const float z3 = decode_2bit((byte_u8 >> 6u) & 3u, lut);

        const float* t_row = t_in + t_off;
        #pragma unroll
        for (uint32_t c = 0u; c < K_VAL; ++c) {
            const float tc = t_row[c];
            acc0[c] = fmaf(z0, tc, acc0[c]);
            acc1[c] = fmaf(z1, tc, acc1[c]);
            acc2[c] = fmaf(z2, tc, acc2[c]);
            acc3[c] = fmaf(z3, tc, acc3[c]);
        }

        p_off += bps64;
        t_off += k_stride64;
    }

    const uint64_t strip_base = static_cast<uint64_t>(strip) * static_cast<uint64_t>(K_VAL);
    #pragma unroll
    for (uint32_t c = 0u; c < K_VAL; ++c) {
        partials_cm4[(strip_base + static_cast<uint64_t>(c)) * bps64 + static_cast<uint64_t>(b)] =
            make_float4(acc0[c], acc1[c], acc2[c], acc3[c]);
    }
}

template <uint32_t K_VAL>
__global__ void bed2bit_zt_exact_k_strip_indexed(
    const uint8_t* __restrict__ packed,
    const float4* __restrict__ row_luts,
    const float* __restrict__ t_in,
    float4* __restrict__ partials_cm4,
    BedGemmParams p,
    const uint32_t* __restrict__ row_indices
) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t strip = blockIdx.y;
    if (b >= p.bytes_per_snp || strip >= p.n_strips) return;

    const uint32_t r_start = strip * p.strip_rows;
    const uint32_t r_end = (r_start + p.strip_rows < p.M) ? (r_start + p.strip_rows) : p.M;
    const uint32_t bps = p.bytes_per_snp;
    const uint32_t k_stride = p.K_pad;

    float acc0[K_VAL];
    float acc1[K_VAL];
    float acc2[K_VAL];
    float acc3[K_VAL];
    #pragma unroll
    for (uint32_t c = 0u; c < K_VAL; ++c) {
        acc0[c] = 0.0f;
        acc1[c] = 0.0f;
        acc2[c] = 0.0f;
        acc3[c] = 0.0f;
    }

    const uint64_t bps64 = static_cast<uint64_t>(bps);
    const uint64_t k_stride64 = static_cast<uint64_t>(k_stride);
    uint64_t t_off = static_cast<uint64_t>(r_start) * k_stride64;

    #pragma unroll 1
    for (uint32_t r = r_start; r < r_end; ++r) {
        const uint32_t src_r = row_indices[r];
        const float4 lut = row_luts[r];
        const uint32_t byte_u8 = static_cast<uint32_t>(
            packed[static_cast<uint64_t>(src_r) * bps64 + static_cast<uint64_t>(b)]
        );
        const float z0 = decode_2bit(byte_u8 & 3u, lut);
        const float z1 = decode_2bit((byte_u8 >> 2u) & 3u, lut);
        const float z2 = decode_2bit((byte_u8 >> 4u) & 3u, lut);
        const float z3 = decode_2bit((byte_u8 >> 6u) & 3u, lut);

        const float* t_row = t_in + t_off;
        #pragma unroll
        for (uint32_t c = 0u; c < K_VAL; ++c) {
            const float tc = t_row[c];
            acc0[c] = fmaf(z0, tc, acc0[c]);
            acc1[c] = fmaf(z1, tc, acc1[c]);
            acc2[c] = fmaf(z2, tc, acc2[c]);
            acc3[c] = fmaf(z3, tc, acc3[c]);
        }

        t_off += k_stride64;
    }

    const uint64_t strip_base = static_cast<uint64_t>(strip) * static_cast<uint64_t>(K_VAL);
    #pragma unroll
    for (uint32_t c = 0u; c < K_VAL; ++c) {
        partials_cm4[(strip_base + static_cast<uint64_t>(c)) * bps64 + static_cast<uint64_t>(b)] =
            make_float4(acc0[c], acc1[c], acc2[c], acc3[c]);
    }
}

template <uint32_t K_VAL>
__global__ void bed2bit_zt_exact_k_strip(
    const uint8_t* __restrict__ packed,
    const float4* __restrict__ row_luts,
    const float* __restrict__ t_in,
    float4* __restrict__ partials_cm4,
    BedGemmParams p,
    const uint32_t* __restrict__ row_indices
) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t strip = blockIdx.y;
    if (b >= p.bytes_per_snp || strip >= p.n_strips) return;

    const uint32_t r_start = strip * p.strip_rows;
    const uint32_t r_end = (r_start + p.strip_rows < p.M) ? (r_start + p.strip_rows) : p.M;
    const uint32_t bps = p.bytes_per_snp;
    const uint32_t k_stride = p.K_pad;

    float acc0[K_VAL];
    float acc1[K_VAL];
    float acc2[K_VAL];
    float acc3[K_VAL];
    #pragma unroll
    for (uint32_t c = 0u; c < K_VAL; ++c) {
        acc0[c] = 0.0f;
        acc1[c] = 0.0f;
        acc2[c] = 0.0f;
        acc3[c] = 0.0f;
    }

    for (uint32_t r = r_start; r < r_end; ++r) {
        const uint32_t src_r = (p.use_row_indices != 0u) ? row_indices[r] : r;
        const float4 lut = row_luts[r];
        const uint32_t byte_u8 = static_cast<uint32_t>(
            packed[static_cast<uint64_t>(src_r) * static_cast<uint64_t>(bps) + static_cast<uint64_t>(b)]
        );
        const float z0 = decode_2bit(byte_u8 & 3u, lut);
        const float z1 = decode_2bit((byte_u8 >> 2u) & 3u, lut);
        const float z2 = decode_2bit((byte_u8 >> 4u) & 3u, lut);
        const float z3 = decode_2bit((byte_u8 >> 6u) & 3u, lut);

        const float* t_row = t_in + static_cast<uint64_t>(r) * static_cast<uint64_t>(k_stride);
        #pragma unroll
        for (uint32_t c = 0u; c < K_VAL; ++c) {
            const float tc = t_row[c];
            acc0[c] = fmaf(z0, tc, acc0[c]);
            acc1[c] = fmaf(z1, tc, acc1[c]);
            acc2[c] = fmaf(z2, tc, acc2[c]);
            acc3[c] = fmaf(z3, tc, acc3[c]);
        }
    }

    const uint64_t strip_base = static_cast<uint64_t>(strip) * static_cast<uint64_t>(K_VAL);
    #pragma unroll
    for (uint32_t c = 0u; c < K_VAL; ++c) {
        partials_cm4[(strip_base + static_cast<uint64_t>(c)) * static_cast<uint64_t>(bps) + static_cast<uint64_t>(b)] =
            make_float4(acc0[c], acc1[c], acc2[c], acc3[c]);
    }
}

template <uint32_t K_VAL>
__global__ void bed2bit_reduce_cm_acc_f64(
    const float4* __restrict__ partials_cm4,
    double* __restrict__ y_out_f64,
    BedGemmParams p,
    uint32_t accumulate
) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= p.bytes_per_snp) return;

    const uint32_t bps = p.bytes_per_snp;
    const uint32_t k_pad = p.K_pad;
    const uint32_t s_base = b * 4u;

    #pragma unroll
    for (uint32_t c = 0u; c < K_VAL; ++c) {
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t st = 0u; st < p.n_strips; ++st) {
            const float4 v = partials_cm4[
                (static_cast<uint64_t>(st) * static_cast<uint64_t>(K_VAL) + static_cast<uint64_t>(c)) *
                static_cast<uint64_t>(bps) + static_cast<uint64_t>(b)
            ];
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
        const uint64_t o0 = static_cast<uint64_t>(s_base + 0u) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c);
        const uint64_t o1 = static_cast<uint64_t>(s_base + 1u) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c);
        const uint64_t o2 = static_cast<uint64_t>(s_base + 2u) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c);
        const uint64_t o3 = static_cast<uint64_t>(s_base + 3u) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c);
        if (accumulate != 0u) {
            y_out_f64[o0] += static_cast<double>(sum.x);
            y_out_f64[o1] += static_cast<double>(sum.y);
            y_out_f64[o2] += static_cast<double>(sum.z);
            y_out_f64[o3] += static_cast<double>(sum.w);
        } else {
            y_out_f64[o0] = static_cast<double>(sum.x);
            y_out_f64[o1] = static_cast<double>(sum.y);
            y_out_f64[o2] = static_cast<double>(sum.z);
            y_out_f64[o3] = static_cast<double>(sum.w);
        }
    }
    if (accumulate == 0u && k_pad > K_VAL) {
        for (uint32_t c = K_VAL; c < k_pad; ++c) {
            y_out_f64[static_cast<uint64_t>(s_base + 0u) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c)] = 0.0;
            y_out_f64[static_cast<uint64_t>(s_base + 1u) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c)] = 0.0;
            y_out_f64[static_cast<uint64_t>(s_base + 2u) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c)] = 0.0;
            y_out_f64[static_cast<uint64_t>(s_base + 3u) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c)] = 0.0;
        }
    }
}

template <uint32_t K_VAL>
__global__ void bed2bit_reduce_cm(
    const float4* __restrict__ partials_cm4,
    float* __restrict__ y_out,
    BedGemmParams p
) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= p.bytes_per_snp) return;

    const uint32_t bps = p.bytes_per_snp;
    const uint32_t k_pad = p.K_pad;
    const uint32_t s_base = b * 4u;

    #pragma unroll
    for (uint32_t c = 0u; c < K_VAL; ++c) {
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t st = 0u; st < p.n_strips; ++st) {
            const float4 v = partials_cm4[
                (static_cast<uint64_t>(st) * static_cast<uint64_t>(K_VAL) + static_cast<uint64_t>(c)) *
                static_cast<uint64_t>(bps) + static_cast<uint64_t>(b)
            ];
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
        y_out[static_cast<uint64_t>(s_base + 0u) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c)] = sum.x;
        y_out[static_cast<uint64_t>(s_base + 1u) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c)] = sum.y;
        y_out[static_cast<uint64_t>(s_base + 2u) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c)] = sum.z;
        y_out[static_cast<uint64_t>(s_base + 3u) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c)] = sum.w;
    }
    if (k_pad > K_VAL) {
        for (uint32_t c = K_VAL; c < k_pad; ++c) {
            y_out[static_cast<uint64_t>(s_base + 0u) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c)] = 0.0f;
            y_out[static_cast<uint64_t>(s_base + 1u) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c)] = 0.0f;
            y_out[static_cast<uint64_t>(s_base + 2u) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c)] = 0.0f;
            y_out[static_cast<uint64_t>(s_base + 3u) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c)] = 0.0f;
        }
    }
}

__device__ __forceinline__ double pcg_block_reduce_sum_f64(double val, double* smem) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    if (lane == 0u) {
        smem[wid] = val;
    }
    __syncthreads();
    if (wid == 0u) {
        double out = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            out += __shfl_down_sync(0xffffffffu, out, offset);
        }
        if (lane == 0u) {
            smem[0] = out;
        }
    }
    __syncthreads();
    const double res = smem[0];
    __syncthreads();
    return res;
}

// Multi-block PCG vector kernels (grid = (s_blocks, k), block = 256) so small-K
// resident solves (e.g. 5-fold CV) saturate all GPU SMs.
__global__ void bed2bit_pcg_center_p_sum(
    const uint8_t* __restrict__ mask_rm,
    const float* __restrict__ p_rm,
    const uint8_t* __restrict__ active,
    double* __restrict__ sum_p_out,
    uint32_t n,
    uint32_t k_pad
) {
    __shared__ double smem[8];
    const uint32_t c = blockIdx.y;
    if (active[c] == 0u) return;
    const uint32_t stride = gridDim.x * blockDim.x;
    double sum_p = 0.0;
    for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s < n; s += stride) {
        const uint64_t idx = static_cast<uint64_t>(s) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c);
        if (mask_rm[idx] != 0u) {
            sum_p += static_cast<double>(p_rm[idx]);
        }
    }
    const double blk = pcg_block_reduce_sum_f64(sum_p, smem);
    if (threadIdx.x == 0u && blk != 0.0) {
        atomicAdd(&sum_p_out[c], blk);
    }
}

__global__ void bed2bit_pcg_center_p_apply(
    const uint8_t* __restrict__ mask_rm,
    const float* __restrict__ p_rm,
    const double* __restrict__ sum_p_in,
    const double* __restrict__ inv_n,
    const uint8_t* __restrict__ active,
    float* __restrict__ q_rm,
    uint32_t n,
    uint32_t padded_n,
    uint32_t k_pad
) {
    const uint32_t c = blockIdx.y;
    const uint32_t stride = gridDim.x * blockDim.x;
    if (active[c] == 0u) {
        for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s < padded_n; s += stride) {
            q_rm[static_cast<uint64_t>(s) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c)] = 0.0f;
        }
        return;
    }
    const float mean_p = static_cast<float>(sum_p_in[c] * inv_n[c]);
    for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s < padded_n; s += stride) {
        const uint64_t idx = static_cast<uint64_t>(s) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c);
        q_rm[idx] = (s < n && mask_rm[idx] != 0u) ? (p_rm[idx] - mean_p) : 0.0f;
    }
}

__global__ void bed2bit_pcg_step_sum_u(
    const uint8_t* __restrict__ mask_rm,
    const double* __restrict__ y_f64_rm,
    const uint8_t* __restrict__ active,
    double* __restrict__ sum_u_out,
    uint32_t n,
    uint32_t k_pad
) {
    __shared__ double smem[8];
    const uint32_t c = blockIdx.y;
    if (active[c] == 0u) return;
    const uint32_t stride = gridDim.x * blockDim.x;
    double sum_u = 0.0;
    for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s < n; s += stride) {
        const uint64_t idx = static_cast<uint64_t>(s) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c);
        if (mask_rm[idx] != 0u) {
            sum_u += static_cast<double>(static_cast<float>(y_f64_rm[idx]));
        }
    }
    const double blk = pcg_block_reduce_sum_f64(sum_u, smem);
    if (threadIdx.x == 0u && blk != 0.0) {
        atomicAdd(&sum_u_out[c], blk);
    }
}

__global__ void bed2bit_pcg_step_denom(
    const uint8_t* __restrict__ mask_rm,
    const double* __restrict__ y_f64_rm,
    const float* __restrict__ p_rm,
    const float* __restrict__ lambdas,
    const double* __restrict__ sum_u_in,
    const double* __restrict__ inv_n,
    const uint8_t* __restrict__ active,
    double* __restrict__ denom_out,
    uint32_t n,
    uint32_t k_pad
) {
    __shared__ double smem[8];
    const uint32_t c = blockIdx.y;
    if (active[c] == 0u) return;
    const float lam = lambdas[c];
    const float mean_u = static_cast<float>(sum_u_in[c] * inv_n[c]);
    const uint32_t stride = gridDim.x * blockDim.x;
    double denom_acc = 0.0;
    for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s < n; s += stride) {
        const uint64_t idx = static_cast<uint64_t>(s) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c);
        if (mask_rm[idx] != 0u) {
            const float pv = p_rm[idx];
            const float apv = (static_cast<float>(y_f64_rm[idx]) - mean_u) + lam * pv;
            denom_acc += static_cast<double>(pv) * static_cast<double>(apv);
        }
    }
    const double blk = pcg_block_reduce_sum_f64(denom_acc, smem);
    if (threadIdx.x == 0u && blk != 0.0) {
        atomicAdd(&denom_out[c], blk);
    }
}

__global__ void bed2bit_pcg_step_finish_alpha(
    const double* __restrict__ denom_in,
    const double* __restrict__ rz_old,
    uint8_t* __restrict__ active,
    float* __restrict__ step_scalar,
    uint8_t* __restrict__ step_ok,
    uint32_t k,
    double tiny
) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= k) return;
    if (active[c] == 0u) {
        step_ok[c] = 0u;
        return;
    }
    const double denom = denom_in[c];
    if (!isfinite(denom) || denom <= tiny) {
        active[c] = 0u;
        step_ok[c] = 0u;
    } else {
        step_scalar[c] = static_cast<float>(rz_old[c] / denom);
        step_ok[c] = 1u;
    }
}

__global__ void bed2bit_pcg_step_update_xr(
    const uint8_t* __restrict__ mask_rm,
    const double* __restrict__ y_f64_rm,
    const float* __restrict__ p_rm,
    const float* __restrict__ lambdas,
    const double* __restrict__ sum_u_in,
    const double* __restrict__ inv_n,
    const float* __restrict__ alpha_in,
    const uint8_t* __restrict__ step_ok,
    float* __restrict__ x_rm,
    float* __restrict__ r_rm,
    double* __restrict__ rz_new_out,
    uint32_t n,
    uint32_t k_pad
) {
    __shared__ double smem[8];
    const uint32_t c = blockIdx.y;
    if (step_ok[c] == 0u) return;
    const float lam = lambdas[c];
    const float mean_u = static_cast<float>(sum_u_in[c] * inv_n[c]);
    const float alpha = alpha_in[c];
    const uint32_t stride = gridDim.x * blockDim.x;
    double rz_acc = 0.0;
    for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s < n; s += stride) {
        const uint64_t idx = static_cast<uint64_t>(s) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c);
        if (mask_rm[idx] != 0u) {
            const float pv = p_rm[idx];
            const float apv = (static_cast<float>(y_f64_rm[idx]) - mean_u) + lam * pv;
            x_rm[idx] += alpha * pv;
            const float r_new = r_rm[idx] - alpha * apv;
            r_rm[idx] = r_new;
            rz_acc += static_cast<double>(r_new) * static_cast<double>(r_new);
        }
    }
    const double blk = pcg_block_reduce_sum_f64(rz_acc, smem);
    if (threadIdx.x == 0u && blk != 0.0) {
        atomicAdd(&rz_new_out[c], blk);
    }
}

__global__ void bed2bit_pcg_step_finish_beta(
    const double* __restrict__ rz_new_in,
    const double* __restrict__ denom_b,
    double* __restrict__ rz_old,
    double* __restrict__ rel_res_out,
    uint32_t* __restrict__ iters_out,
    uint8_t* __restrict__ active,
    uint8_t* __restrict__ converged,
    float* __restrict__ step_scalar,
    uint8_t* __restrict__ step_ok,
    uint32_t k,
    uint32_t cur_iter,
    double tol,
    double tiny
) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= k || step_ok[c] == 0u) return;
    const double rz_new = rz_new_in[c];
    const double rel_res = fmax(sqrt(rz_new) / denom_b[c], 0.0);
    rel_res_out[c] = rel_res;
    iters_out[c] = cur_iter;
    if (isfinite(rel_res) && rel_res <= tol) {
        converged[c] = 1u;
        active[c] = 0u;
        step_ok[c] = 0u;
    } else if (!isfinite(rz_new) || rz_new <= tiny) {
        active[c] = 0u;
        step_ok[c] = 0u;
    } else {
        const double old_safe = (rz_old[c] > tiny) ? rz_old[c] : tiny;
        step_scalar[c] = static_cast<float>(rz_new / old_safe);
        rz_old[c] = rz_new;
        step_ok[c] = 1u;
    }
}

__global__ void bed2bit_pcg_step_update_p(
    const uint8_t* __restrict__ mask_rm,
    const float* __restrict__ r_rm,
    const float* __restrict__ beta_in,
    const uint8_t* __restrict__ step_ok,
    float* __restrict__ p_rm,
    uint32_t n,
    uint32_t k_pad
) {
    const uint32_t c = blockIdx.y;
    if (step_ok[c] == 0u) return;
    const float beta = beta_in[c];
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s < n; s += stride) {
        const uint64_t idx = static_cast<uint64_t>(s) * static_cast<uint64_t>(k_pad) + static_cast<uint64_t>(c);
        if (mask_rm[idx] != 0u) {
            p_rm[idx] = r_rm[idx] + beta * p_rm[idx];
        }
    }
}

// 6. FvLMM Fused Row Sum-of-Squares:
//    d_partials[m, tile_k] = sum_{c in tile_k} (Z[m, :] @ V[:, c])^2
template <uint32_t K_TILE>
__global__ void bed2bit_fvlmm_row_sumsq_tile(
    const uint8_t* __restrict__ packed,
    const float4* __restrict__ row_luts,
    const float* __restrict__ v_rm,
    float* __restrict__ d_partials,
    BedGemmParams p,
    const uint32_t* __restrict__ row_indices
) {
    constexpr uint32_t COLS_PER_THREAD = K_TILE / 8u;
    const uint32_t m_base = blockIdx.y * 32u;
    const uint32_t k_base = blockIdx.x * K_TILE;
    if (m_base >= p.M || k_base >= p.K_pad) return;

    __shared__ float sZ[32][33];
    __shared__ float sV[32][K_TILE + 1];

    const uint32_t tid = threadIdx.x;
    const uint32_t r0 = tid >> 3u;
    const uint32_t r1 = r0 + 16u;
    const uint32_t c_lane = tid & 7u;

    const uint32_t g_r0 = m_base + r0;
    const uint32_t g_r1 = m_base + r1;
    const uint32_t src_r0 = (g_r0 < p.M) ? ((p.use_row_indices != 0u) ? row_indices[g_r0] : g_r0) : 0u;
    const uint32_t src_r1 = (g_r1 < p.M) ? ((p.use_row_indices != 0u) ? row_indices[g_r1] : g_r1) : 0u;
    const float4 lut0 = (g_r0 < p.M) ? row_luts[g_r0] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 lut1 = (g_r1 < p.M) ? row_luts[g_r1] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    float acc0[COLS_PER_THREAD];
    float acc1[COLS_PER_THREAD];
    #pragma unroll
    for (uint32_t j = 0u; j < COLS_PER_THREAD; ++j) {
        acc0[j] = 0.0f;
        acc1[j] = 0.0f;
    }

    const uint32_t bps = p.bytes_per_snp;
    for (uint32_t b0 = 0u; b0 < bps; b0 += 8u) {
        const uint32_t gb = b0 + c_lane;

        if (g_r0 < p.M && gb < bps) {
            const uint32_t byte_u8 = static_cast<uint32_t>(
                packed[static_cast<uint64_t>(src_r0) * static_cast<uint64_t>(bps) + static_cast<uint64_t>(gb)]
            );
            sZ[r0][c_lane * 4u + 0u] = decode_2bit(byte_u8 & 3u, lut0);
            sZ[r0][c_lane * 4u + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut0);
            sZ[r0][c_lane * 4u + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut0);
            sZ[r0][c_lane * 4u + 3u] = decode_2bit((byte_u8 >> 6u) & 3u, lut0);
        } else {
            sZ[r0][c_lane * 4u + 0u] = 0.0f;
            sZ[r0][c_lane * 4u + 1u] = 0.0f;
            sZ[r0][c_lane * 4u + 2u] = 0.0f;
            sZ[r0][c_lane * 4u + 3u] = 0.0f;
        }
        if (g_r1 < p.M && gb < bps) {
            const uint32_t byte_u8 = static_cast<uint32_t>(
                packed[static_cast<uint64_t>(src_r1) * static_cast<uint64_t>(bps) + static_cast<uint64_t>(gb)]
            );
            sZ[r1][c_lane * 4u + 0u] = decode_2bit(byte_u8 & 3u, lut1);
            sZ[r1][c_lane * 4u + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut1);
            sZ[r1][c_lane * 4u + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut1);
            sZ[r1][c_lane * 4u + 3u] = decode_2bit((byte_u8 >> 6u) & 3u, lut1);
        } else {
            sZ[r1][c_lane * 4u + 0u] = 0.0f;
            sZ[r1][c_lane * 4u + 1u] = 0.0f;
            sZ[r1][c_lane * 4u + 2u] = 0.0f;
            sZ[r1][c_lane * 4u + 3u] = 0.0f;
        }

        const uint32_t s0 = b0 * 4u;
        constexpr uint32_t TOTAL_V = 32u * K_TILE;
        for (uint32_t idx = tid; idx < TOTAL_V; idx += 128u) {
            const uint32_t vr = idx / K_TILE;
            const uint32_t vc = idx % K_TILE;
            const uint32_t gs = s0 + vr;
            sV[vr][vc] = (gs < p.padded_n)
                ? v_rm[static_cast<uint64_t>(gs) * static_cast<uint64_t>(p.K_pad) + static_cast<uint64_t>(k_base + vc)]
                : 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 32u; ++ks) {
            const float a0 = sZ[r0][ks];
            const float a1 = sZ[r1][ks];
            #pragma unroll
            for (uint32_t j = 0u; j < COLS_PER_THREAD; ++j) {
                const float bv = sV[ks][c_lane + j * 8u];
                acc0[j] = fmaf(a0, bv, acc0[j]);
                acc1[j] = fmaf(a1, bv, acc1[j]);
            }
        }

        __syncthreads();
    }

    // Reuse sV to stage the 32 x K_TILE output tile for per-row sum-of-squares reduction.
    #pragma unroll
    for (uint32_t j = 0u; j < COLS_PER_THREAD; ++j) {
        const uint32_t tc = c_lane + j * 8u;
        sV[r0][tc] = acc0[j];
        sV[r1][tc] = acc1[j];
    }
    __syncthreads();

    if (tid < 32u) {
        const uint32_t gr = m_base + tid;
        if (gr < p.M) {
            float sum_sq = 0.0f;
            const uint32_t k_lim = (k_base < p.K)
                ? ((p.K - k_base < K_TILE) ? (p.K - k_base) : K_TILE)
                : 0u;
            for (uint32_t tc = 0u; tc < k_lim; ++tc) {
                const float v = sV[tid][tc];
                sum_sq = fmaf(v, v, sum_sq);
            }
            d_partials[static_cast<uint64_t>(gr) * static_cast<uint64_t>(p.K_out_stride) + static_cast<uint64_t>(blockIdx.x)] = sum_sq;
        }
    }
}

// 7. In-VRAM 2-bit PLINK BED -> dense f32 / f16 panel unpack for cuBLAS GRM SYRK
__global__ void bed2bit_unpack_panel_f32(
    const uint8_t* __restrict__ packed,
    const float4* __restrict__ row_luts,
    float* __restrict__ panel,
    BedUnpackParams p
) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    if (b >= p.bytes_per_snp || row >= p.M) return;

    const uint32_t byte_u8 = static_cast<uint32_t>(
        packed[static_cast<uint64_t>(row) * static_cast<uint64_t>(p.bytes_per_snp) + static_cast<uint64_t>(b)]
    );
    const float4 lut = row_luts[row];
    const uint32_t col = b * 4u;
    const uint64_t dst_base = static_cast<uint64_t>(row) * static_cast<uint64_t>(p.row_stride) + static_cast<uint64_t>(col);
    if (col + 3u < p.N) {
        panel[dst_base]      = decode_2bit(byte_u8 & 3u, lut);
        panel[dst_base + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut);
        panel[dst_base + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut);
        panel[dst_base + 3u] = decode_2bit((byte_u8 >> 6u) & 3u, lut);
    } else {
        if (col < p.N)      panel[dst_base]      = decode_2bit(byte_u8 & 3u, lut);
        if (col + 1u < p.N) panel[dst_base + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut);
        if (col + 2u < p.N) panel[dst_base + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut);
    }
}

__global__ void bed2bit_unpack_panel_slice_f32(
    const uint8_t* __restrict__ packed,
    const float4* __restrict__ row_luts,
    float* __restrict__ panel,
    BedUnpackSliceParams p
) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= p.cur_bytes) return;
    const uint32_t col = b * 4u;
    const uint32_t row_step = gridDim.y * blockDim.y;
    for (uint32_t row = blockIdx.y * blockDim.y + threadIdx.y; row < p.M; row += row_step) {
        const uint32_t byte_u8 = static_cast<uint32_t>(
            packed[static_cast<uint64_t>(row) * static_cast<uint64_t>(p.bytes_per_snp) + static_cast<uint64_t>(p.byte_offset + b)]
        );
        const float4 lut = row_luts[row];
        const uint64_t dst_base = static_cast<uint64_t>(row) * static_cast<uint64_t>(p.row_stride) + static_cast<uint64_t>(col);
        if (col + 3u < p.cur_N) {
            panel[dst_base]      = decode_2bit(byte_u8 & 3u, lut);
            panel[dst_base + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut);
            panel[dst_base + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut);
            panel[dst_base + 3u] = decode_2bit((byte_u8 >> 6u) & 3u, lut);
        } else {
            if (col < p.cur_N)      panel[dst_base]      = decode_2bit(byte_u8 & 3u, lut);
            if (col + 1u < p.cur_N) panel[dst_base + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut);
            if (col + 2u < p.cur_N) panel[dst_base + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut);
        }
    }
}

__global__ void ld_gram_diag_std_f32(
    float* __restrict__ gram,
    float* __restrict__ std_buf,
    uint32_t* __restrict__ bad_flag,
    uint32_t m_rows,
    uint32_t row_stride
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m_rows) return;
    const uint64_t idx = static_cast<uint64_t>(i) * static_cast<uint64_t>(row_stride) + static_cast<uint64_t>(i);
    const float d = gram[idx];
    if (!isfinite(d)) {
        atomicExch(bad_flag, 1u);
        std_buf[i] = 0.0f;
    } else {
        std_buf[i] = sqrtf(fmaxf(d, 0.0f));
    }
    gram[idx] = 1.0f;
}

__global__ void ld_gram_to_r2_sym_f32(
    float* __restrict__ gram,
    const float* __restrict__ std_buf,
    uint32_t m_rows,
    uint32_t row_stride
) {
    if (blockIdx.x > blockIdx.y) return;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m_rows || col >= row) return;
    const uint64_t lo_idx = static_cast<uint64_t>(row) * static_cast<uint64_t>(row_stride) + static_cast<uint64_t>(col);
    const float cov = gram[lo_idx];
    const float den = std_buf[row] * std_buf[col];
    const float corr = (den > 1e-20f) ? (cov / den) : 0.0f;
    float r2 = corr * corr;
    if (!isfinite(r2)) {
        r2 = 0.0f;
    }
    r2 = fminf(fmaxf(r2, 0.0f), 1.0f);
    gram[lo_idx] = r2;
    gram[static_cast<uint64_t>(col) * static_cast<uint64_t>(row_stride) + static_cast<uint64_t>(row)] = r2;
}

__global__ void bed2bit_unpack_panel_indexed_f32(
    const uint8_t* __restrict__ packed,
    const float4* __restrict__ row_luts,
    const uint32_t* __restrict__ row_indices,
    float* __restrict__ panel,
    BedUnpackIndexedParams p
) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    if (b >= p.bytes_per_snp || row >= p.M_pad) return;

    const uint32_t col = b * 4u;
    const uint64_t row_base = static_cast<uint64_t>(row) * static_cast<uint64_t>(p.row_stride);
    const uint64_t dst_base = row_base + static_cast<uint64_t>(col);
    if (row >= p.M) {
        if (b + 1u == p.bytes_per_snp) {
            for (uint32_t c = col; c < p.row_stride; ++c) {
                panel[row_base + static_cast<uint64_t>(c)] = 0.0f;
            }
        } else {
            panel[dst_base]      = 0.0f;
            panel[dst_base + 1u] = 0.0f;
            panel[dst_base + 2u] = 0.0f;
            panel[dst_base + 3u] = 0.0f;
        }
        return;
    }

    const uint32_t g_row = p.row_offset + row;
    const uint32_t src_row = (p.use_row_indices != 0u) ? row_indices[g_row] : g_row;
    const uint32_t byte_u8 = static_cast<uint32_t>(
        packed[static_cast<uint64_t>(src_row) * static_cast<uint64_t>(p.bytes_per_snp) + static_cast<uint64_t>(b)]
    );
    const float4 lut = row_luts[g_row];
    if (col + 3u < p.N) {
        panel[dst_base]      = decode_2bit(byte_u8 & 3u, lut);
        panel[dst_base + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut);
        panel[dst_base + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut);
        panel[dst_base + 3u] = decode_2bit((byte_u8 >> 6u) & 3u, lut);
    } else {
        if (col < p.N)      panel[dst_base]      = decode_2bit(byte_u8 & 3u, lut);
        if (col + 1u < p.N) panel[dst_base + 1u] = decode_2bit((byte_u8 >> 2u) & 3u, lut);
        if (col + 2u < p.N) panel[dst_base + 2u] = decode_2bit((byte_u8 >> 4u) & 3u, lut);
    }
    if (b + 1u == p.bytes_per_snp) {
        for (uint32_t c = p.N; c < p.row_stride; ++c) {
            panel[row_base + static_cast<uint64_t>(c)] = 0.0f;
        }
    }
}

__global__ void fvlmm_merge_rhs_f32(
    const float* __restrict__ rhs_u,
    const float* __restrict__ rhs_p,
    float* __restrict__ dst,
    uint32_t n,
    uint32_t n_pad,
    uint32_t k_u,
    uint32_t k_u_pad,
    uint32_t k_p,
    uint32_t k_p_pad,
    uint32_t k_merged_pad
) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= n_pad || c >= k_merged_pad) return;
    float val = 0.0f;
    if (r < n) {
        if (c < k_u) {
            val = rhs_u[static_cast<uint64_t>(r) * static_cast<uint64_t>(k_u_pad) + static_cast<uint64_t>(c)];
        } else if (c < k_u + k_p) {
            val = rhs_p[static_cast<uint64_t>(r) * static_cast<uint64_t>(k_p_pad) + static_cast<uint64_t>(c - k_u)];
        }
    }
    dst[static_cast<uint64_t>(r) * static_cast<uint64_t>(k_merged_pad) + static_cast<uint64_t>(c)] = val;
}

struct GarfieldBuildLut4Params {
    uint32_t n;
    float inv_scale;
};

__global__ void garfield_build_lut4_i32(
    const float* __restrict__ y_f32,
    int32_t* __restrict__ lut4,
    GarfieldBuildLut4Params p
) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total_nibbles = ((p.n + 63u) >> 6u) << 4u;
    if (gid >= total_nibbles) return;
    const uint32_t base = gid << 2u;
    constexpr float Q_SCALE = 268435456.0f; // 2^28
    const float f0 = (base + 0u < p.n) ? fminf(fmaxf(y_f32[base + 0u] * p.inv_scale, -1.0f), 1.0f) : 0.0f;
    const float f1 = (base + 1u < p.n) ? fminf(fmaxf(y_f32[base + 1u] * p.inv_scale, -1.0f), 1.0f) : 0.0f;
    const float f2 = (base + 2u < p.n) ? fminf(fmaxf(y_f32[base + 2u] * p.inv_scale, -1.0f), 1.0f) : 0.0f;
    const float f3 = (base + 3u < p.n) ? fminf(fmaxf(y_f32[base + 3u] * p.inv_scale, -1.0f), 1.0f) : 0.0f;
    const int32_t q0 = static_cast<int32_t>(rintf(f0 * Q_SCALE));
    const int32_t q1 = static_cast<int32_t>(rintf(f1 * Q_SCALE));
    const int32_t q2 = static_cast<int32_t>(rintf(f2 * Q_SCALE));
    const int32_t q3 = static_cast<int32_t>(rintf(f3 * Q_SCALE));
    const int32_t a[4] = { 0, q0, q1, q0 + q1 };
    const int32_t b[4] = { 0, q2, q3, q2 + q3 };
    const uint32_t out_base = gid << 4u;
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        const int32_t bh = b[hi];
        const uint32_t row_off = out_base + (hi << 2u);
        lut4[row_off + 0u] = a[0] + bh;
        lut4[row_off + 1u] = a[1] + bh;
        lut4[row_off + 2u] = a[2] + bh;
        lut4[row_off + 3u] = a[3] + bh;
    }
}

struct GarfieldMax6BitsetParams {
    uint64_t tail_mask;
    uint32_t m_a;
    uint32_t m_b;
    uint32_t n;
    uint32_t row_words;
    uint32_t needed_words;
    uint32_t min_cell;
    uint32_t include_xor;
    uint32_t same_ab;
    uint32_t has_groups;
    uint32_t filter_mode;
    uint32_t max_out;
    float total_y;
    float scale;
    float inv_scale;
    float min_score;
    uint32_t _pad0;
};

__device__ __forceinline__ int64_t garfield_accum_u32_lut4_sh_cuda(
    uint32_t w32,
    uint32_t base,
    const int32_t* lut_sh
) {
    // Branchless 8-nibble shared-memory lookup (lut_sh[base + k*16 + 0] == 0).
    int64_t acc = static_cast<int64_t>(lut_sh[base +   0u + ( w32         & 0xFu)]);
    acc        += static_cast<int64_t>(lut_sh[base +  16u + ((w32 >>  4u) & 0xFu)]);
    acc        += static_cast<int64_t>(lut_sh[base +  32u + ((w32 >>  8u) & 0xFu)]);
    acc        += static_cast<int64_t>(lut_sh[base +  48u + ((w32 >> 12u) & 0xFu)]);
    acc        += static_cast<int64_t>(lut_sh[base +  64u + ((w32 >> 16u) & 0xFu)]);
    acc        += static_cast<int64_t>(lut_sh[base +  80u + ((w32 >> 20u) & 0xFu)]);
    acc        += static_cast<int64_t>(lut_sh[base +  96u + ((w32 >> 24u) & 0xFu)]);
    acc        += static_cast<int64_t>(lut_sh[base + 112u + ((w32 >> 28u) & 0xFu)]);
    return acc;
}

__device__ __forceinline__ int64_t garfield_accum_u32_lut4_sh_half_cuda(
    uint32_t w32,
    uint32_t base,
    const int32_t* lut_sh
) {
    // Bit-exact equivalent to garfield_accum_u32_lut4_sh_cuda (lut_sh[base + k*16 + 0] == 0),
    // skipping zero 16-bit halves to halve shared-memory LUT lookups on sparse intersections.
    int64_t acc = 0;
    const uint32_t lo16 = w32 & 0xFFFFu;
    if (lo16 != 0u) {
        acc += static_cast<int64_t>(lut_sh[base +   0u + ( lo16         & 0xFu)]);
        acc += static_cast<int64_t>(lut_sh[base +  16u + ((lo16 >>  4u) & 0xFu)]);
        acc += static_cast<int64_t>(lut_sh[base +  32u + ((lo16 >>  8u) & 0xFu)]);
        acc += static_cast<int64_t>(lut_sh[base +  48u + ( lo16 >> 12u        )]);
    }
    const uint32_t hi16 = w32 >> 16u;
    if (hi16 != 0u) {
        acc += static_cast<int64_t>(lut_sh[base +  64u + ( hi16         & 0xFu)]);
        acc += static_cast<int64_t>(lut_sh[base +  80u + ((hi16 >>  4u) & 0xFu)]);
        acc += static_cast<int64_t>(lut_sh[base +  96u + ((hi16 >>  8u) & 0xFu)]);
        acc += static_cast<int64_t>(lut_sh[base + 112u + ( hi16 >> 12u        )]);
    }
    return acc;
}

__device__ __forceinline__ void garfield_max6_scan_words_sh_cuda(
    const uint64_t* __restrict__ bits_a,
    const uint64_t* __restrict__ bits_b,
    const int32_t* __restrict__ lut4,
    const GarfieldMax6BitsetParams& p,
    uint32_t i0,
    uint32_t j0,
    uint32_t m_b_rows,
    uint32_t tx,
    uint32_t ty,
    uint32_t tid,
    bool& active,
    int64_t lower,
    int64_t upper,
    uint32_t* a_sh,
    uint32_t* b_sh,
    int4* lut_sh_v4,
    uint32_t& n11_out,
    int64_t& y11_acc_out
) {
    constexpr uint32_t CHUNK_WORDS = 8u;
    const int32_t* lut_sh = reinterpret_cast<const int32_t*>(lut_sh_v4);
    uint32_t n11 = 0u;
    int64_t y11_acc = 0;

    if (p.min_cell > 0u) {
        for (uint32_t w0 = 0u; w0 < p.needed_words; w0 += CHUNK_WORDS) {
            const uint32_t cw = (p.needed_words - w0 < CHUNK_WORDS) ? (p.needed_words - w0) : CHUNK_WORDS;
            const uint32_t total_elems = cw << 4u;
            if (tid < total_elems) {
                const uint32_t r = tid / cw;
                const uint32_t w = tid - r * cw;
                const uint32_t gw = w0 + w;
                const uint64_t mask = (gw + 1u == p.needed_words) ? p.tail_mask : ~0ull;
                const uint32_t gr_a = i0 + r;
                const uint32_t gr_b = j0 + r;
                const uint64_t va = (gr_a < p.m_a)
                    ? (bits_a[static_cast<uint64_t>(gr_a) * static_cast<uint64_t>(p.row_words) + gw] & mask)
                    : 0ull;
                const uint64_t vb = (gr_b < m_b_rows)
                    ? (bits_b[static_cast<uint64_t>(gr_b) * static_cast<uint64_t>(p.row_words) + gw] & mask)
                    : 0ull;
                const uint32_t u0 = w << 1u;
                a_sh[(u0 << 4u) | r] = static_cast<uint32_t>(va);
                a_sh[((u0 + 1u) << 4u) | r] = static_cast<uint32_t>(va >> 32u);
                b_sh[(u0 << 4u) | r] = static_cast<uint32_t>(vb);
                b_sh[((u0 + 1u) << 4u) | r] = static_cast<uint32_t>(vb >> 32u);
            }
            __syncthreads();
            if (active) {
                const uint32_t cu = cw << 1u;
                for (uint32_t u = 0u; u < cu; ++u) {
                    const uint32_t inter = a_sh[(u << 4u) | ty] & b_sh[(u << 4u) | tx];
                    n11 += static_cast<uint32_t>(__popc(inter));
                }
                const uint32_t processed = (w0 + cw) << 6u;
                const uint32_t rem = (processed < p.n) ? (p.n - processed) : 0u;
                if (static_cast<int64_t>(n11) > upper ||
                    static_cast<int64_t>(n11 + rem) < lower) {
                    active = false;
                }
            }
            __syncthreads();
        }
        if (active && (static_cast<int64_t>(n11) < lower || static_cast<int64_t>(n11) > upper)) {
            active = false;
        }
        if (__syncthreads_or(active ? 1 : 0)) {
            for (uint32_t w0 = 0u; w0 < p.needed_words; w0 += CHUNK_WORDS) {
                const uint32_t cw = (p.needed_words - w0 < CHUNK_WORDS) ? (p.needed_words - w0) : CHUNK_WORDS;
                const uint32_t total_elems = cw << 4u;
                if (tid < total_elems) {
                    const uint32_t r = tid / cw;
                    const uint32_t w = tid - r * cw;
                    const uint32_t gw = w0 + w;
                    const uint64_t mask = (gw + 1u == p.needed_words) ? p.tail_mask : ~0ull;
                    const uint32_t gr_a = i0 + r;
                    const uint32_t gr_b = j0 + r;
                    const uint64_t va = (gr_a < p.m_a)
                        ? (bits_a[static_cast<uint64_t>(gr_a) * static_cast<uint64_t>(p.row_words) + gw] & mask)
                        : 0ull;
                    const uint64_t vb = (gr_b < m_b_rows)
                        ? (bits_b[static_cast<uint64_t>(gr_b) * static_cast<uint64_t>(p.row_words) + gw] & mask)
                        : 0ull;
                    const uint32_t u0 = w << 1u;
                    a_sh[(u0 << 4u) | r] = static_cast<uint32_t>(va);
                    a_sh[((u0 + 1u) << 4u) | r] = static_cast<uint32_t>(va >> 32u);
                    b_sh[(u0 << 4u) | r] = static_cast<uint32_t>(vb);
                    b_sh[((u0 + 1u) << 4u) | r] = static_cast<uint32_t>(vb >> 32u);
                }
                const int4* lut4_src = reinterpret_cast<const int4*>(lut4 + (static_cast<uint64_t>(w0) << 8u));
                const uint32_t n_v4 = cw << 6u;
                for (uint32_t idx = tid; idx < n_v4; idx += 256u) {
                    lut_sh_v4[idx] = lut4_src[idx];
                }
                __syncthreads();
                if (active) {
                    const uint32_t cu = cw << 1u;
                    for (uint32_t u = 0u; u < cu; ++u) {
                        const uint32_t inter = a_sh[(u << 4u) | ty] & b_sh[(u << 4u) | tx];
                        if (inter != 0u) {
                            y11_acc += garfield_accum_u32_lut4_sh_cuda(inter, u << 7u, lut_sh);
                        }
                    }
                }
                __syncthreads();
            }
        }
    } else {
        for (uint32_t w0 = 0u; w0 < p.needed_words; w0 += CHUNK_WORDS) {
            const uint32_t cw = (p.needed_words - w0 < CHUNK_WORDS) ? (p.needed_words - w0) : CHUNK_WORDS;
            const uint32_t total_elems = cw << 4u;
            if (tid < total_elems) {
                const uint32_t r = tid / cw;
                const uint32_t w = tid - r * cw;
                const uint32_t gw = w0 + w;
                const uint64_t mask = (gw + 1u == p.needed_words) ? p.tail_mask : ~0ull;
                const uint32_t gr_a = i0 + r;
                const uint32_t gr_b = j0 + r;
                const uint64_t va = (gr_a < p.m_a)
                    ? (bits_a[static_cast<uint64_t>(gr_a) * static_cast<uint64_t>(p.row_words) + gw] & mask)
                    : 0ull;
                const uint64_t vb = (gr_b < m_b_rows)
                    ? (bits_b[static_cast<uint64_t>(gr_b) * static_cast<uint64_t>(p.row_words) + gw] & mask)
                    : 0ull;
                const uint32_t u0 = w << 1u;
                a_sh[(u0 << 4u) | r] = static_cast<uint32_t>(va);
                a_sh[((u0 + 1u) << 4u) | r] = static_cast<uint32_t>(va >> 32u);
                b_sh[(u0 << 4u) | r] = static_cast<uint32_t>(vb);
                b_sh[((u0 + 1u) << 4u) | r] = static_cast<uint32_t>(vb >> 32u);
            }
            const int4* lut4_src = reinterpret_cast<const int4*>(lut4 + (static_cast<uint64_t>(w0) << 8u));
            const uint32_t n_v4 = cw << 6u;
            for (uint32_t idx = tid; idx < n_v4; idx += 256u) {
                lut_sh_v4[idx] = lut4_src[idx];
            }
            __syncthreads();
            if (active) {
                const uint32_t cu = cw << 1u;
                for (uint32_t u = 0u; u < cu; ++u) {
                    const uint32_t inter = a_sh[(u << 4u) | ty] & b_sh[(u << 4u) | tx];
                    if (inter != 0u) {
                        n11 += static_cast<uint32_t>(__popc(inter));
                        y11_acc += garfield_accum_u32_lut4_sh_cuda(inter, u << 7u, lut_sh);
                    }
                }
            }
            __syncthreads();
        }
    }
    n11_out = n11;
    y11_acc_out = y11_acc;
}

__global__ void garfield_max6_bitset_f32(
    const uint64_t* __restrict__ bits_a,
    const uint64_t* __restrict__ bits_b,
    const int32_t* __restrict__ lut4,
    const uint32_t* __restrict__ n1_a,
    const float* __restrict__ y1_a,
    const uint32_t* __restrict__ n1_b,
    const float* __restrict__ y1_b,
    const uint32_t* __restrict__ groups_a,
    const uint32_t* __restrict__ groups_b,
    float* __restrict__ out_score,
    uint32_t* __restrict__ out_pairs,
    uint32_t* __restrict__ out_meta,
    GarfieldMax6BitsetParams p
) {
    __shared__ uint32_t a_sh[256];
    __shared__ uint32_t b_sh[256];
    __shared__ int4 lut_sh_v4[512];
    __shared__ uint32_t sh_counts[2];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = (ty << 4u) + tx;
    const uint32_t j0 = blockIdx.x << 4u;
    const uint32_t j = j0 + tx;
    const uint32_t num_tiles_y = (p.m_a + 15u) >> 4u;

    for (uint32_t tile_y = blockIdx.y; tile_y < num_tiles_y; tile_y += gridDim.y) {
        const uint32_t i0 = tile_y << 4u;
        const uint32_t i = i0 + ty;
        const bool in_bounds = (i < p.m_a) && (j < p.m_b);

        if (p.same_ab != 0u && i0 >= j0 + 16u) {
            if (p.filter_mode == 0u && in_bounds) {
                out_score[static_cast<uint64_t>(i) * static_cast<uint64_t>(p.m_b) + j] = -1.0f;
            }
            continue;
        }

        bool active = in_bounds;
        if (active && p.same_ab != 0u && i >= j) {
            active = false;
        }
        if (active && p.has_groups != 0u && groups_a[i] == groups_b[j]) {
            active = false;
        }

        uint32_t na = 0u;
        uint32_t nb = 0u;
        int64_t lower = 0;
        int64_t upper = 0;
        if (active) {
            na = n1_a[i];
            nb = n1_b[j];
            if (na > p.n || nb > p.n) {
                active = false;
            } else {
                const int64_t n64 = static_cast<int64_t>(p.n);
                const int64_t na64 = static_cast<int64_t>(na);
                const int64_t nb64 = static_cast<int64_t>(nb);
                const int64_t m64 = static_cast<int64_t>(p.min_cell);
                const int64_t lb_a = na64 + nb64 + m64 - n64;
                lower = (m64 > lb_a) ? m64 : lb_a;
                const int64_t ub_a = na64 - m64;
                const int64_t ub_b = nb64 - m64;
                upper = (ub_a < ub_b) ? ub_a : ub_b;
                if (lower > upper || lower < 0 || upper < 0) {
                    active = false;
                }
            }
        }

        uint32_t n11 = 0u;
        int64_t y11_acc = 0;
        garfield_max6_scan_words_sh_cuda(
            bits_a, bits_b, lut4, p, i0, j0, p.m_b, tx, ty, tid,
            active, lower, upper, a_sh, b_sh, lut_sh_v4, n11, y11_acc
        );

        float out_val = -1.0f;
        if (active) {
            const uint32_t c3 = n11;
            const uint32_t c2 = na - n11;
            const uint32_t c1 = nb - n11;
            const uint32_t c0 = p.n - na - nb + n11;

            constexpr float INV_Q_SCALE = 1.0f / 268435456.0f;
            const float y11_s = static_cast<float>(y11_acc) * INV_Q_SCALE;
            const float ya_s = y1_a[i] * p.inv_scale;
            const float yb_s = y1_b[j] * p.inv_scale;
            const float tot_s = p.total_y * p.inv_scale;
            const float s3 = y11_s;
            const float s2 = ya_s - y11_s;
            const float s1 = yb_s - y11_s;
            const float s0 = tot_s - ya_s - yb_s + y11_s;
            const float n_f = static_cast<float>(p.n);
            float best_s = -1.0f;

            const uint32_t hits[5] = { c3, c1, c2, c0, c1 + c2 };
            const float sums[5] = { s3, s1, s2, s0, s1 + s2 };
            const uint32_t n_logic = (p.include_xor != 0u) ? 5u : 4u;
            for (uint32_t g = 0u; g < n_logic; ++g) {
                const uint32_t nh = hits[g];
                if (nh > 0u && nh < p.n) {
                    const float hf = static_cast<float>(nh);
                    const float mf = static_cast<float>(p.n - nh);
                    const float centered = sums[g] - (hf / n_f) * tot_s;
                    const float sc = (centered * centered) * (n_f / (hf * mf));
                    if (sc > best_s) {
                        best_s = sc;
                    }
                }
            }
            if (best_s >= 0.0f && c0 > 0u && c1 > 0u && c2 > 0u && c3 > 0u) {
                const float contrast = s3 / static_cast<float>(c3)
                                     - s2 / static_cast<float>(c2)
                                     - s1 / static_cast<float>(c1)
                                     + s0 / static_cast<float>(c0);
                const float inv_cnt = 1.0f / static_cast<float>(c0)
                                    + 1.0f / static_cast<float>(c1)
                                    + 1.0f / static_cast<float>(c2)
                                    + 1.0f / static_cast<float>(c3);
                const float dsc = (contrast * contrast) / inv_cnt;
                if (dsc > best_s) {
                    best_s = dsc;
                }
            }

            if (best_s >= 0.0f) {
                if (p.scale == 1.0f) {
                    out_val = best_s;
                } else {
                    const float z_out = sqrtf(best_s) * p.scale;
                    if (z_out > 1.82e19f || !isfinite(z_out)) {
                        out_val = -2.0f;
                    } else {
                        const float sc_out = z_out * z_out;
                        out_val = (sc_out <= 3.402823466e+38f && isfinite(sc_out)) ? sc_out : -2.0f;
                    }
                }
            }
        }

        if (p.filter_mode == 0u) {
            if (in_bounds) {
                const uint64_t out_idx = static_cast<uint64_t>(i) * static_cast<uint64_t>(p.m_b) + j;
                out_score[out_idx] = out_val;
            }
        } else {
            if (tid == 0u) {
                sh_counts[0] = 0u;
                sh_counts[1] = 0u;
            }
            __syncthreads();
            if (in_bounds) {
                if (out_val >= 0.0f) {
                    atomicAdd(&sh_counts[0], 1u);
                    if (out_val >= p.min_score) {
                        const uint32_t slot = atomicAdd(&out_meta[1], 1u);
                        if (slot < p.max_out) {
                            out_pairs[static_cast<uint64_t>(slot) * 2ull + 0ull] = i;
                            out_pairs[static_cast<uint64_t>(slot) * 2ull + 1ull] = j;
                            out_score[slot] = out_val;
                        }
                    }
                } else if (out_val < -1.5f) {
                    atomicAdd(&sh_counts[1], 1u);
                }
            }
            __syncthreads();
            if (tid == 0u) {
                if (sh_counts[0] > 0u) atomicAdd(&out_meta[0], sh_counts[0]);
                if (sh_counts[1] > 0u) atomicAdd(&out_meta[2], sh_counts[1]);
            }
            __syncthreads();
        }
    }
}

struct GarfieldBlockSummary {
    float max1_score;
    float max2_score;
    uint16_t max1_cell;
    uint16_t scored_count;
    uint32_t anomaly;
    uint16_t valid_rows[16];
};
static_assert(sizeof(GarfieldBlockSummary) == 48u, "GarfieldBlockSummary must be 48 bytes");

__device__ __forceinline__ float garfield_score_pair_f32_cuda(
    uint32_t n11,
    int64_t y11_acc,
    uint32_t na,
    uint32_t nb,
    float ya,
    float yb,
    const GarfieldMax6BitsetParams& p
) {
    const uint32_t c3 = n11;
    const uint32_t c2 = na - n11;
    const uint32_t c1 = nb - n11;
    const uint32_t c0 = p.n - na - nb + n11;

    constexpr float INV_Q_SCALE = 1.0f / 268435456.0f;
    const float y11_s = static_cast<float>(y11_acc) * INV_Q_SCALE;
    const float ya_s = ya * p.inv_scale;
    const float yb_s = yb * p.inv_scale;
    const float tot_s = p.total_y * p.inv_scale;
    const float s3 = y11_s;
    const float s2 = ya_s - y11_s;
    const float s1 = yb_s - y11_s;
    const float s0 = tot_s - ya_s - yb_s + y11_s;
    const float n_f = static_cast<float>(p.n);
    float best_s = -1.0f;

    const uint32_t hits[5] = { c3, c1, c2, c0, c1 + c2 };
    const float sums[5] = { s3, s1, s2, s0, s1 + s2 };
    const uint32_t n_logic = (p.include_xor != 0u) ? 5u : 4u;
    for (uint32_t g = 0u; g < n_logic; ++g) {
        const uint32_t nh = hits[g];
        if (nh > 0u && nh < p.n) {
            const float hf = static_cast<float>(nh);
            const float mf = static_cast<float>(p.n - nh);
            const float centered = sums[g] - (hf / n_f) * tot_s;
            const float sc = (centered * centered) * (n_f / (hf * mf));
            if (sc > best_s) {
                best_s = sc;
            }
        }
    }
    if (best_s >= 0.0f && c0 > 0u && c1 > 0u && c2 > 0u && c3 > 0u) {
        const float contrast = s3 / static_cast<float>(c3)
                             - s2 / static_cast<float>(c2)
                             - s1 / static_cast<float>(c1)
                             + s0 / static_cast<float>(c0);
        const float inv_cnt = 1.0f / static_cast<float>(c0)
                            + 1.0f / static_cast<float>(c1)
                            + 1.0f / static_cast<float>(c2)
                            + 1.0f / static_cast<float>(c3);
        const float dsc = (contrast * contrast) / inv_cnt;
        if (dsc > best_s) {
            best_s = dsc;
        }
    }

    if (best_s < 0.0f) {
        return -1.0f;
    }
    if (p.scale == 1.0f) {
        return best_s;
    }
    const float z_out = sqrtf(best_s) * p.scale;
    if (!isfinite(z_out) || z_out > 1.82e19f) {
        return -2.0f;
    }
    const float sc_out = z_out * z_out;
    return (sc_out <= 3.402823466e+38f && isfinite(sc_out)) ? sc_out : -2.0f;
}

__device__ __forceinline__ bool garfield_init_pair_bounds_cuda(
    bool active,
    uint32_t na,
    uint32_t nb,
    uint32_t n,
    uint32_t min_cell,
    uint32_t& lo_out,
    uint32_t& up_out
) {
    lo_out = 0u;
    up_out = 0u;
    if (!active || na > n || nb > n) {
        return false;
    }
    const int64_t n64 = static_cast<int64_t>(n);
    const int64_t na64 = static_cast<int64_t>(na);
    const int64_t nb64 = static_cast<int64_t>(nb);
    const int64_t m64 = static_cast<int64_t>(min_cell);
    const int64_t lb_a = na64 + nb64 + m64 - n64;
    const int64_t lower = (m64 > lb_a) ? m64 : lb_a;
    const int64_t ub_a = na64 - m64;
    const int64_t ub_b = nb64 - m64;
    const int64_t upper = (ub_a < ub_b) ? ub_a : ub_b;
    if (lower > upper || lower < 0 || upper < 0) {
        return false;
    }
    lo_out = static_cast<uint32_t>(lower);
    up_out = static_cast<uint32_t>(upper);
    return true;
}

__global__ void garfield_max6_bitset_blocks_f32(
    const uint64_t* __restrict__ bits,
    const int32_t* __restrict__ lut4,
    const uint32_t* __restrict__ n1,
    const float* __restrict__ y1,
    const uint32_t* __restrict__ block_list,
    float* __restrict__ out_scores,
    GarfieldMax6BitsetParams p
) {
    // 8x8 threadblock (64 threads = 2 warps): 2x2 pair reuse + 4-bit LUT,
    // matching garfield_max6_bitset_blocks_reduce_f32.
    const uint32_t blk = blockIdx.x;
    if (blk >= p.m_b) return;

    const uint32_t bi = block_list[static_cast<uint64_t>(blk) * 2ull + 0ull];
    const uint32_t bj = block_list[static_cast<uint64_t>(blk) * 2ull + 1ull];
    const uint32_t i0 = bi << 4u;
    const uint32_t j0 = bj << 4u;
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = (ty << 3u) | tx;

    const uint32_t r0 = ty << 1u;
    const uint32_t r1 = r0 | 1u;
    const uint32_t c0 = tx << 1u;
    const uint32_t c1 = c0 | 1u;
    const uint32_t gr_i0 = i0 + r0;
    const uint32_t gr_i1 = i0 + r1;
    const uint32_t gr_j0 = j0 + c0;
    const uint32_t gr_j1 = j0 + c1;

    const bool in_i0 = (gr_i0 < p.m_a);
    const bool in_i1 = (gr_i1 < p.m_a);
    const bool in_j0 = (gr_j0 < p.m_a);
    const bool in_j1 = (gr_j1 < p.m_a);

    const uint32_t na0 = in_i0 ? n1[gr_i0] : 0u;
    const uint32_t na1 = in_i1 ? n1[gr_i1] : 0u;
    const uint32_t nb0 = in_j0 ? n1[gr_j0] : 0u;
    const uint32_t nb1 = in_j1 ? n1[gr_j1] : 0u;

    uint32_t lo00, up00, lo01, up01, lo10, up10, lo11, up11;
    bool act00 = garfield_init_pair_bounds_cuda(in_i0 && in_j0 && (gr_i0 < gr_j0), na0, nb0, p.n, p.min_cell, lo00, up00);
    bool act01 = garfield_init_pair_bounds_cuda(in_i0 && in_j1 && (gr_i0 < gr_j1), na0, nb1, p.n, p.min_cell, lo01, up01);
    bool act10 = garfield_init_pair_bounds_cuda(in_i1 && in_j0 && (gr_i1 < gr_j0), na1, nb0, p.n, p.min_cell, lo10, up10);
    bool act11 = garfield_init_pair_bounds_cuda(in_i1 && in_j1 && (gr_i1 < gr_j1), na1, nb1, p.n, p.min_cell, lo11, up11);
    bool any_act = act00 || act01 || act10 || act11;

    __shared__ uint2 a_sh_v2[128];
    __shared__ uint2 b_sh_v2[128];
    __shared__ int4  lut_sh_v4[512];
    uint32_t* a_sh = reinterpret_cast<uint32_t*>(a_sh_v2);
    uint32_t* b_sh = reinterpret_cast<uint32_t*>(b_sh_v2);
    const int32_t* lut_sh = reinterpret_cast<const int32_t*>(lut_sh_v4);

    constexpr uint32_t CHUNK_WORDS = 8u;
    uint32_t n11_00 = 0u, n11_01 = 0u, n11_10 = 0u, n11_11 = 0u;
    int64_t y11_00 = 0, y11_01 = 0, y11_10 = 0, y11_11 = 0;

    if (p.min_cell > 0u) {
        for (uint32_t w0 = 0u; w0 < p.needed_words; w0 += CHUNK_WORDS) {
            const uint32_t cw = (p.needed_words - w0 < CHUNK_WORDS) ? (p.needed_words - w0) : CHUNK_WORDS;
            const uint32_t total_elems = cw << 4u;
            for (uint32_t idx = tid; idx < total_elems; idx += 64u) {
                const uint32_t r = idx / cw;
                const uint32_t w = idx - r * cw;
                const uint32_t gw = w0 + w;
                const uint64_t mask = (gw + 1u == p.needed_words) ? p.tail_mask : ~0ull;
                const uint32_t ga = i0 + r;
                const uint32_t gb = j0 + r;
                const uint64_t va = (ga < p.m_a)
                    ? (bits[static_cast<uint64_t>(ga) * static_cast<uint64_t>(p.row_words) + gw] & mask)
                    : 0ull;
                const uint64_t vb = (gb < p.m_a)
                    ? (bits[static_cast<uint64_t>(gb) * static_cast<uint64_t>(p.row_words) + gw] & mask)
                    : 0ull;
                const uint32_t u0 = w << 1u;
                a_sh[(u0 << 4u) | r] = static_cast<uint32_t>(va);
                a_sh[((u0 + 1u) << 4u) | r] = static_cast<uint32_t>(va >> 32u);
                b_sh[(u0 << 4u) | r] = static_cast<uint32_t>(vb);
                b_sh[((u0 + 1u) << 4u) | r] = static_cast<uint32_t>(vb >> 32u);
            }
            __syncthreads();
            if (any_act) {
                const uint32_t cu = cw << 1u;
                for (uint32_t u = 0u; u < cu; ++u) {
                    const uint2 av = a_sh_v2[(u << 3u) | ty];
                    const uint2 bv = b_sh_v2[(u << 3u) | tx];
                    n11_00 += static_cast<uint32_t>(__popc(av.x & bv.x));
                    n11_01 += static_cast<uint32_t>(__popc(av.x & bv.y));
                    n11_10 += static_cast<uint32_t>(__popc(av.y & bv.x));
                    n11_11 += static_cast<uint32_t>(__popc(av.y & bv.y));
                }
                const uint32_t processed = (w0 + cw) << 6u;
                const uint32_t rem = (processed < p.n) ? (p.n - processed) : 0u;
                if (act00 && (n11_00 > up00 || static_cast<uint64_t>(n11_00) + rem < lo00)) act00 = false;
                if (act01 && (n11_01 > up01 || static_cast<uint64_t>(n11_01) + rem < lo01)) act01 = false;
                if (act10 && (n11_10 > up10 || static_cast<uint64_t>(n11_10) + rem < lo10)) act10 = false;
                if (act11 && (n11_11 > up11 || static_cast<uint64_t>(n11_11) + rem < lo11)) act11 = false;
                any_act = act00 || act01 || act10 || act11;
            }
            __syncthreads();
        }
        if (act00 && (n11_00 < lo00 || n11_00 > up00)) act00 = false;
        if (act01 && (n11_01 < lo01 || n11_01 > up01)) act01 = false;
        if (act10 && (n11_10 < lo10 || n11_10 > up10)) act10 = false;
        if (act11 && (n11_11 < lo11 || n11_11 > up11)) act11 = false;
        any_act = act00 || act01 || act10 || act11;

        if (__syncthreads_or(any_act ? 1 : 0)) {
            for (uint32_t w0 = 0u; w0 < p.needed_words; w0 += CHUNK_WORDS) {
                const uint32_t cw = (p.needed_words - w0 < CHUNK_WORDS) ? (p.needed_words - w0) : CHUNK_WORDS;
                const uint32_t total_elems = cw << 4u;
                for (uint32_t idx = tid; idx < total_elems; idx += 64u) {
                    const uint32_t r = idx / cw;
                    const uint32_t w = idx - r * cw;
                    const uint32_t gw = w0 + w;
                    const uint64_t mask = (gw + 1u == p.needed_words) ? p.tail_mask : ~0ull;
                    const uint32_t ga = i0 + r;
                    const uint32_t gb = j0 + r;
                    const uint64_t va = (ga < p.m_a)
                        ? (bits[static_cast<uint64_t>(ga) * static_cast<uint64_t>(p.row_words) + gw] & mask)
                        : 0ull;
                    const uint64_t vb = (gb < p.m_a)
                        ? (bits[static_cast<uint64_t>(gb) * static_cast<uint64_t>(p.row_words) + gw] & mask)
                        : 0ull;
                    const uint32_t u0 = w << 1u;
                    a_sh[(u0 << 4u) | r] = static_cast<uint32_t>(va);
                    a_sh[((u0 + 1u) << 4u) | r] = static_cast<uint32_t>(va >> 32u);
                    b_sh[(u0 << 4u) | r] = static_cast<uint32_t>(vb);
                    b_sh[((u0 + 1u) << 4u) | r] = static_cast<uint32_t>(vb >> 32u);
                }
                const int4* lut4_src = reinterpret_cast<const int4*>(lut4 + (static_cast<uint64_t>(w0) << 8u));
                const uint32_t n_v4 = cw << 6u;
                for (uint32_t idx = tid; idx < n_v4; idx += 64u) {
                    lut_sh_v4[idx] = lut4_src[idx];
                }
                __syncthreads();
                if (any_act) {
                    const uint32_t cu = cw << 1u;
                    for (uint32_t u = 0u; u < cu; ++u) {
                        const uint2 av = a_sh_v2[(u << 3u) | ty];
                        const uint2 bv = b_sh_v2[(u << 3u) | tx];
                        const uint32_t lut_base = u << 7u;
                        if (act00) {
                            const uint32_t inter = av.x & bv.x;
                            if (inter != 0u) y11_00 += garfield_accum_u32_lut4_sh_cuda(inter, lut_base, lut_sh);
                        }
                        if (act01) {
                            const uint32_t inter = av.x & bv.y;
                            if (inter != 0u) y11_01 += garfield_accum_u32_lut4_sh_cuda(inter, lut_base, lut_sh);
                        }
                        if (act10) {
                            const uint32_t inter = av.y & bv.x;
                            if (inter != 0u) y11_10 += garfield_accum_u32_lut4_sh_cuda(inter, lut_base, lut_sh);
                        }
                        if (act11) {
                            const uint32_t inter = av.y & bv.y;
                            if (inter != 0u) y11_11 += garfield_accum_u32_lut4_sh_cuda(inter, lut_base, lut_sh);
                        }
                    }
                }
                __syncthreads();
            }
        }
    } else {
        for (uint32_t w0 = 0u; w0 < p.needed_words; w0 += CHUNK_WORDS) {
            const uint32_t cw = (p.needed_words - w0 < CHUNK_WORDS) ? (p.needed_words - w0) : CHUNK_WORDS;
            const uint32_t total_elems = cw << 4u;
            for (uint32_t idx = tid; idx < total_elems; idx += 64u) {
                const uint32_t r = idx / cw;
                const uint32_t w = idx - r * cw;
                const uint32_t gw = w0 + w;
                const uint64_t mask = (gw + 1u == p.needed_words) ? p.tail_mask : ~0ull;
                const uint32_t ga = i0 + r;
                const uint32_t gb = j0 + r;
                const uint64_t va = (ga < p.m_a)
                    ? (bits[static_cast<uint64_t>(ga) * static_cast<uint64_t>(p.row_words) + gw] & mask)
                    : 0ull;
                const uint64_t vb = (gb < p.m_a)
                    ? (bits[static_cast<uint64_t>(gb) * static_cast<uint64_t>(p.row_words) + gw] & mask)
                    : 0ull;
                const uint32_t u0 = w << 1u;
                a_sh[(u0 << 4u) | r] = static_cast<uint32_t>(va);
                a_sh[((u0 + 1u) << 4u) | r] = static_cast<uint32_t>(va >> 32u);
                b_sh[(u0 << 4u) | r] = static_cast<uint32_t>(vb);
                b_sh[((u0 + 1u) << 4u) | r] = static_cast<uint32_t>(vb >> 32u);
            }
            const int4* lut4_src = reinterpret_cast<const int4*>(lut4 + (static_cast<uint64_t>(w0) << 8u));
            const uint32_t n_v4 = cw << 6u;
            for (uint32_t idx = tid; idx < n_v4; idx += 64u) {
                lut_sh_v4[idx] = lut4_src[idx];
            }
            __syncthreads();
            if (any_act) {
                const uint32_t cu = cw << 1u;
                for (uint32_t u = 0u; u < cu; ++u) {
                    const uint2 av = a_sh_v2[(u << 3u) | ty];
                    const uint2 bv = b_sh_v2[(u << 3u) | tx];
                    const uint32_t lut_base = u << 7u;
                    if (act00) {
                        const uint32_t inter = av.x & bv.x;
                        n11_00 += static_cast<uint32_t>(__popc(inter));
                        if (inter != 0u) y11_00 += garfield_accum_u32_lut4_sh_cuda(inter, lut_base, lut_sh);
                    }
                    if (act01) {
                        const uint32_t inter = av.x & bv.y;
                        n11_01 += static_cast<uint32_t>(__popc(inter));
                        if (inter != 0u) y11_01 += garfield_accum_u32_lut4_sh_cuda(inter, lut_base, lut_sh);
                    }
                    if (act10) {
                        const uint32_t inter = av.y & bv.x;
                        n11_10 += static_cast<uint32_t>(__popc(inter));
                        if (inter != 0u) y11_10 += garfield_accum_u32_lut4_sh_cuda(inter, lut_base, lut_sh);
                    }
                    if (act11) {
                        const uint32_t inter = av.y & bv.y;
                        n11_11 += static_cast<uint32_t>(__popc(inter));
                        if (inter != 0u) y11_11 += garfield_accum_u32_lut4_sh_cuda(inter, lut_base, lut_sh);
                    }
                }
            }
            __syncthreads();
        }
    }

    const float ya0 = in_i0 ? y1[gr_i0] : 0.0f;
    const float ya1 = in_i1 ? y1[gr_i1] : 0.0f;
    const float yb0 = in_j0 ? y1[gr_j0] : 0.0f;
    const float yb1 = in_j1 ? y1[gr_j1] : 0.0f;
    const uint64_t blk_base = static_cast<uint64_t>(blk) * 256ull;
    out_scores[blk_base + static_cast<uint64_t>(r0) * 16ull + c0] =
        act00 ? garfield_score_pair_f32_cuda(n11_00, y11_00, na0, nb0, ya0, yb0, p) : -1.0f;
    out_scores[blk_base + static_cast<uint64_t>(r0) * 16ull + c1] =
        act01 ? garfield_score_pair_f32_cuda(n11_01, y11_01, na0, nb1, ya0, yb1, p) : -1.0f;
    out_scores[blk_base + static_cast<uint64_t>(r1) * 16ull + c0] =
        act10 ? garfield_score_pair_f32_cuda(n11_10, y11_10, na1, nb0, ya1, yb0, p) : -1.0f;
    out_scores[blk_base + static_cast<uint64_t>(r1) * 16ull + c1] =
        act11 ? garfield_score_pair_f32_cuda(n11_11, y11_11, na1, nb1, ya1, yb1, p) : -1.0f;
}

__device__ __forceinline__ void garfield_merge_cell_top2_cuda(
    float val,
    uint16_t cell_id,
    float& m1,
    float& m2,
    uint16_t& c1,
    uint8_t& anom,
    bool& is_valid_out
) {
    const bool valid = isfinite(val) && (val >= 0.0f);
    is_valid_out = valid;
    if (valid) {
        if (val > m1) {
            m2 = m1;
            m1 = val;
            c1 = cell_id;
        } else if (val == m1) {
            m2 = m1;
            if (cell_id < c1) {
                c1 = cell_id;
            }
        } else if (val > m2) {
            m2 = val;
        }
    } else if (val != -1.0f) {
        anom = static_cast<uint8_t>(1u);
    }
}

__global__ void garfield_max6_bitset_blocks_reduce_f32(
    const uint64_t* __restrict__ bits,
    const int32_t* __restrict__ lut4,
    const uint32_t* __restrict__ n1,
    const float* __restrict__ y1,
    const uint32_t* __restrict__ block_list,
    GarfieldBlockSummary* __restrict__ out_summaries,
    GarfieldMax6BitsetParams p
) {
    // 8x8 threadblock (64 threads = 2 warps): 2x2 pair reuse + 4-bit LUT.
    // Total shared memory = 0.5 KB (a_sh) + 0.5 KB (b_sh) + 4.0 KB (lut_sh/reduce) = 5.0 KB,
    // maximizing resident threadblock occupancy while scanning 4 u64 words (256 samples) per chunk.
    const uint32_t blk = blockIdx.x;
    if (blk >= p.m_b) return;

    const uint32_t bi = block_list[static_cast<uint64_t>(blk) * 2ull + 0ull];
    const uint32_t bj = block_list[static_cast<uint64_t>(blk) * 2ull + 1ull];
    const uint32_t i0 = bi << 4u;
    const uint32_t j0 = bj << 4u;
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t tid = (ty << 3u) | tx;

    const uint32_t r0 = ty << 1u;
    const uint32_t r1 = r0 | 1u;
    const uint32_t c0 = tx << 1u;
    const uint32_t c1 = c0 | 1u;
    const uint32_t gr_i0 = i0 + r0;
    const uint32_t gr_i1 = i0 + r1;
    const uint32_t gr_j0 = j0 + c0;
    const uint32_t gr_j1 = j0 + c1;

    const bool in_i0 = (gr_i0 < p.m_a);
    const bool in_i1 = (gr_i1 < p.m_a);
    const bool in_j0 = (gr_j0 < p.m_a);
    const bool in_j1 = (gr_j1 < p.m_a);

    const uint32_t na0 = in_i0 ? n1[gr_i0] : 0u;
    const uint32_t na1 = in_i1 ? n1[gr_i1] : 0u;
    const uint32_t nb0 = in_j0 ? n1[gr_j0] : 0u;
    const uint32_t nb1 = in_j1 ? n1[gr_j1] : 0u;

    uint32_t lo00, up00, lo01, up01, lo10, up10, lo11, up11;
    bool act00 = garfield_init_pair_bounds_cuda(in_i0 && in_j0 && (gr_i0 < gr_j0), na0, nb0, p.n, p.min_cell, lo00, up00);
    bool act01 = garfield_init_pair_bounds_cuda(in_i0 && in_j1 && (gr_i0 < gr_j1), na0, nb1, p.n, p.min_cell, lo01, up01);
    bool act10 = garfield_init_pair_bounds_cuda(in_i1 && in_j0 && (gr_i1 < gr_j0), na1, nb0, p.n, p.min_cell, lo10, up10);
    bool act11 = garfield_init_pair_bounds_cuda(in_i1 && in_j1 && (gr_i1 < gr_j1), na1, nb1, p.n, p.min_cell, lo11, up11);
    bool any_act = act00 || act01 || act10 || act11;

    constexpr uint32_t CHUNK_WORDS = 4u;

    __shared__ uint2 a_sh_v2[64];
    __shared__ uint2 b_sh_v2[64];
    __shared__ int4  lut_sh_v4[256];
    uint32_t* a_sh = reinterpret_cast<uint32_t*>(a_sh_v2);
    uint32_t* b_sh = reinterpret_cast<uint32_t*>(b_sh_v2);
    const int32_t* lut_sh = reinterpret_cast<const int32_t*>(lut_sh_v4);
    uint32_t* red_base = reinterpret_cast<uint32_t*>(lut_sh_v4);

    uint32_t n11_00 = 0u, n11_01 = 0u, n11_10 = 0u, n11_11 = 0u;
    int64_t y11_00 = 0, y11_01 = 0, y11_10 = 0, y11_11 = 0;
    const bool same_block = (bi == bj);

    if (p.min_cell > 0u) {
        // Pass 1: popcount-only min_cell gate in 4-word (256-sample) 32-bit chunks.
        for (uint32_t w0 = 0u; w0 < p.needed_words; w0 += CHUNK_WORDS) {
            const uint32_t cw = (p.needed_words - w0 < CHUNK_WORDS) ? (p.needed_words - w0) : CHUNK_WORDS;
            const uint32_t total_elems = cw << 4u;
            if (tid < total_elems) {
                const uint32_t r = (cw == CHUNK_WORDS) ? (tid >> 2u) : (tid / cw);
                const uint32_t w = (cw == CHUNK_WORDS) ? (tid & 3u) : (tid - r * cw);
                const uint32_t gw = w0 + w;
                const uint64_t mask = (gw + 1u == p.needed_words) ? p.tail_mask : ~0ull;
                const uint32_t ga = i0 + r;
                const uint64_t va = (ga < p.m_a)
                    ? (bits[static_cast<uint64_t>(ga) * static_cast<uint64_t>(p.row_words) + gw] & mask)
                    : 0ull;
                const uint64_t vb = same_block
                    ? va
                    : (((j0 + r) < p.m_a)
                        ? (bits[static_cast<uint64_t>(j0 + r) * static_cast<uint64_t>(p.row_words) + gw] & mask)
                        : 0ull);
                const uint32_t u0 = w << 1u;
                a_sh[(u0 << 4u) | r] = static_cast<uint32_t>(va);
                a_sh[((u0 + 1u) << 4u) | r] = static_cast<uint32_t>(va >> 32u);
                b_sh[(u0 << 4u) | r] = static_cast<uint32_t>(vb);
                b_sh[((u0 + 1u) << 4u) | r] = static_cast<uint32_t>(vb >> 32u);
            }
            __syncthreads();
            if (any_act) {
                const uint32_t cu = cw << 1u;
                for (uint32_t u = 0u; u < cu; ++u) {
                    const uint2 av = a_sh_v2[(u << 3u) | ty];
                    const uint2 bv = b_sh_v2[(u << 3u) | tx];
                    n11_00 += static_cast<uint32_t>(__popc(av.x & bv.x));
                    n11_01 += static_cast<uint32_t>(__popc(av.x & bv.y));
                    n11_10 += static_cast<uint32_t>(__popc(av.y & bv.x));
                    n11_11 += static_cast<uint32_t>(__popc(av.y & bv.y));
                }
                const uint32_t processed = (w0 + cw) << 6u;
                const uint32_t rem = (processed < p.n) ? (p.n - processed) : 0u;
                if (act00 && (n11_00 > up00 || static_cast<uint64_t>(n11_00) + rem < lo00)) act00 = false;
                if (act01 && (n11_01 > up01 || static_cast<uint64_t>(n11_01) + rem < lo01)) act01 = false;
                if (act10 && (n11_10 > up10 || static_cast<uint64_t>(n11_10) + rem < lo10)) act10 = false;
                if (act11 && (n11_11 > up11 || static_cast<uint64_t>(n11_11) + rem < lo11)) act11 = false;
                any_act = act00 || act01 || act10 || act11;
            }
            __syncthreads();
        }
        if (act00 && (n11_00 < lo00 || n11_00 > up00)) act00 = false;
        if (act01 && (n11_01 < lo01 || n11_01 > up01)) act01 = false;
        if (act10 && (n11_10 < lo10 || n11_10 > up10)) act10 = false;
        if (act11 && (n11_11 < lo11 || n11_11 > up11)) act11 = false;
        any_act = act00 || act01 || act10 || act11;

        if (__syncthreads_or(any_act ? 1 : 0)) {
            for (uint32_t w0 = 0u; w0 < p.needed_words; w0 += CHUNK_WORDS) {
                const uint32_t cw = (p.needed_words - w0 < CHUNK_WORDS) ? (p.needed_words - w0) : CHUNK_WORDS;
                const uint32_t total_elems = cw << 4u;
                if (tid < total_elems) {
                    const uint32_t r = (cw == CHUNK_WORDS) ? (tid >> 2u) : (tid / cw);
                    const uint32_t w = (cw == CHUNK_WORDS) ? (tid & 3u) : (tid - r * cw);
                    const uint32_t gw = w0 + w;
                    const uint64_t mask = (gw + 1u == p.needed_words) ? p.tail_mask : ~0ull;
                    const uint32_t ga = i0 + r;
                    const uint64_t va = (ga < p.m_a)
                        ? (bits[static_cast<uint64_t>(ga) * static_cast<uint64_t>(p.row_words) + gw] & mask)
                        : 0ull;
                    const uint64_t vb = same_block
                        ? va
                        : (((j0 + r) < p.m_a)
                            ? (bits[static_cast<uint64_t>(j0 + r) * static_cast<uint64_t>(p.row_words) + gw] & mask)
                            : 0ull);
                    const uint32_t u0 = w << 1u;
                    a_sh[(u0 << 4u) | r] = static_cast<uint32_t>(va);
                    a_sh[((u0 + 1u) << 4u) | r] = static_cast<uint32_t>(va >> 32u);
                    b_sh[(u0 << 4u) | r] = static_cast<uint32_t>(vb);
                    b_sh[((u0 + 1u) << 4u) | r] = static_cast<uint32_t>(vb >> 32u);
                }
                const int4* lut4_src = reinterpret_cast<const int4*>(lut4 + (static_cast<uint64_t>(w0) << 8u));
                const uint32_t n_v4 = cw << 6u;
                for (uint32_t idx = tid; idx < n_v4; idx += 64u) {
                    lut_sh_v4[idx] = lut4_src[idx];
                }
                __syncthreads();
                if (any_act) {
                    const uint32_t cu = cw << 1u;
                    for (uint32_t u = 0u; u < cu; ++u) {
                        const uint2 av = a_sh_v2[(u << 3u) | ty];
                        const uint2 bv = b_sh_v2[(u << 3u) | tx];
                        const uint32_t lut_base = u << 7u;
                        if (act00) {
                            const uint32_t inter = av.x & bv.x;
                            if (inter != 0u) y11_00 += garfield_accum_u32_lut4_sh_half_cuda(inter, lut_base, lut_sh);
                        }
                        if (act01) {
                            const uint32_t inter = av.x & bv.y;
                            if (inter != 0u) y11_01 += garfield_accum_u32_lut4_sh_half_cuda(inter, lut_base, lut_sh);
                        }
                        if (act10) {
                            const uint32_t inter = av.y & bv.x;
                            if (inter != 0u) y11_10 += garfield_accum_u32_lut4_sh_half_cuda(inter, lut_base, lut_sh);
                        }
                        if (act11) {
                            const uint32_t inter = av.y & bv.y;
                            if (inter != 0u) y11_11 += garfield_accum_u32_lut4_sh_half_cuda(inter, lut_base, lut_sh);
                        }
                    }
                }
                __syncthreads();
            }
        }
    } else {
        for (uint32_t w0 = 0u; w0 < p.needed_words; w0 += CHUNK_WORDS) {
            const uint32_t cw = (p.needed_words - w0 < CHUNK_WORDS) ? (p.needed_words - w0) : CHUNK_WORDS;
            const uint32_t total_elems = cw << 4u;
            if (tid < total_elems) {
                const uint32_t r = (cw == CHUNK_WORDS) ? (tid >> 2u) : (tid / cw);
                const uint32_t w = (cw == CHUNK_WORDS) ? (tid & 3u) : (tid - r * cw);
                const uint32_t gw = w0 + w;
                const uint64_t mask = (gw + 1u == p.needed_words) ? p.tail_mask : ~0ull;
                const uint32_t ga = i0 + r;
                const uint64_t va = (ga < p.m_a)
                    ? (bits[static_cast<uint64_t>(ga) * static_cast<uint64_t>(p.row_words) + gw] & mask)
                    : 0ull;
                const uint64_t vb = same_block
                    ? va
                    : (((j0 + r) < p.m_a)
                        ? (bits[static_cast<uint64_t>(j0 + r) * static_cast<uint64_t>(p.row_words) + gw] & mask)
                        : 0ull);
                const uint32_t u0 = w << 1u;
                a_sh[(u0 << 4u) | r] = static_cast<uint32_t>(va);
                a_sh[((u0 + 1u) << 4u) | r] = static_cast<uint32_t>(va >> 32u);
                b_sh[(u0 << 4u) | r] = static_cast<uint32_t>(vb);
                b_sh[((u0 + 1u) << 4u) | r] = static_cast<uint32_t>(vb >> 32u);
            }
            const int4* lut4_src = reinterpret_cast<const int4*>(lut4 + (static_cast<uint64_t>(w0) << 8u));
            const uint32_t n_v4 = cw << 6u;
            for (uint32_t idx = tid; idx < n_v4; idx += 64u) {
                lut_sh_v4[idx] = lut4_src[idx];
            }
            __syncthreads();
            if (any_act) {
                const uint32_t cu = cw << 1u;
                for (uint32_t u = 0u; u < cu; ++u) {
                    const uint2 av = a_sh_v2[(u << 3u) | ty];
                    const uint2 bv = b_sh_v2[(u << 3u) | tx];
                    const uint32_t lut_base = u << 7u;
                    if (act00) {
                        const uint32_t inter = av.x & bv.x;
                        if (inter != 0u) {
                            n11_00 += static_cast<uint32_t>(__popc(inter));
                            y11_00 += garfield_accum_u32_lut4_sh_half_cuda(inter, lut_base, lut_sh);
                        }
                    }
                    if (act01) {
                        const uint32_t inter = av.x & bv.y;
                        if (inter != 0u) {
                            n11_01 += static_cast<uint32_t>(__popc(inter));
                            y11_01 += garfield_accum_u32_lut4_sh_half_cuda(inter, lut_base, lut_sh);
                        }
                    }
                    if (act10) {
                        const uint32_t inter = av.y & bv.x;
                        if (inter != 0u) {
                            n11_10 += static_cast<uint32_t>(__popc(inter));
                            y11_10 += garfield_accum_u32_lut4_sh_half_cuda(inter, lut_base, lut_sh);
                        }
                    }
                    if (act11) {
                        const uint32_t inter = av.y & bv.y;
                        if (inter != 0u) {
                            n11_11 += static_cast<uint32_t>(__popc(inter));
                            y11_11 += garfield_accum_u32_lut4_sh_half_cuda(inter, lut_base, lut_sh);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    const float ya0 = (act00 || act01) ? y1[gr_i0] : 0.0f;
    const float ya1 = (act10 || act11) ? y1[gr_i1] : 0.0f;
    const float yb0 = (act00 || act10) ? y1[gr_j0] : 0.0f;
    const float yb1 = (act01 || act11) ? y1[gr_j1] : 0.0f;

    const float v00 = act00 ? garfield_score_pair_f32_cuda(n11_00, y11_00, na0, nb0, ya0, yb0, p) : -1.0f;
    const float v01 = act01 ? garfield_score_pair_f32_cuda(n11_01, y11_01, na0, nb1, ya0, yb1, p) : -1.0f;
    const float v10 = act10 ? garfield_score_pair_f32_cuda(n11_10, y11_10, na1, nb0, ya1, yb0, p) : -1.0f;
    const float v11 = act11 ? garfield_score_pair_f32_cuda(n11_11, y11_11, na1, nb1, ya1, yb1, p) : -1.0f;

    float loc_m1 = -1.0f;
    float loc_m2 = -1.0f;
    uint16_t loc_c1 = static_cast<uint16_t>(0xFFFFu);
    uint8_t loc_anom = static_cast<uint8_t>(0u);
    bool ok00 = false, ok01 = false, ok10 = false, ok11 = false;

    garfield_merge_cell_top2_cuda(v00, static_cast<uint16_t>((r0 << 4u) | c0), loc_m1, loc_m2, loc_c1, loc_anom, ok00);
    garfield_merge_cell_top2_cuda(v01, static_cast<uint16_t>((r0 << 4u) | c1), loc_m1, loc_m2, loc_c1, loc_anom, ok01);
    garfield_merge_cell_top2_cuda(v10, static_cast<uint16_t>((r1 << 4u) | c0), loc_m1, loc_m2, loc_c1, loc_anom, ok10);
    garfield_merge_cell_top2_cuda(v11, static_cast<uint16_t>((r1 << 4u) | c1), loc_m1, loc_m2, loc_c1, loc_anom, ok11);

    uint32_t row0_bits = (ok00 ? (1u << c0) : 0u) | (ok01 ? (1u << c1) : 0u);
    uint32_t row1_bits = (ok10 ? (1u << c0) : 0u) | (ok11 ? (1u << c1) : 0u);
    row0_bits |= __shfl_xor_sync(0xffffffffu, row0_bits, 4u);
    row0_bits |= __shfl_xor_sync(0xffffffffu, row0_bits, 2u);
    row0_bits |= __shfl_xor_sync(0xffffffffu, row0_bits, 1u);
    row1_bits |= __shfl_xor_sync(0xffffffffu, row1_bits, 4u);
    row1_bits |= __shfl_xor_sync(0xffffffffu, row1_bits, 2u);
    row1_bits |= __shfl_xor_sync(0xffffffffu, row1_bits, 1u);

    // Reuse lut_sh_v4 (4 KB) for final block reduction (736 B) to keep total shared memory at 5.0 KB.
    float* sh_max1 = reinterpret_cast<float*>(red_base + 0u);
    float* sh_max2 = reinterpret_cast<float*>(red_base + 64u);
    uint16_t* sh_cell1 = reinterpret_cast<uint16_t*>(red_base + 128u);
    uint8_t* sh_anom = reinterpret_cast<uint8_t*>(red_base + 160u);
    uint16_t* sh_vrows = reinterpret_cast<uint16_t*>(red_base + 176u);

    if (tx == 0u) {
        sh_vrows[r0] = static_cast<uint16_t>(row0_bits);
        sh_vrows[r1] = static_cast<uint16_t>(row1_bits);
        out_summaries[blk].valid_rows[r0] = static_cast<uint16_t>(row0_bits);
        out_summaries[blk].valid_rows[r1] = static_cast<uint16_t>(row1_bits);
    }
    sh_max1[tid] = loc_m1;
    sh_max2[tid] = loc_m2;
    sh_cell1[tid] = loc_c1;
    sh_anom[tid] = loc_anom;
    __syncthreads();

    for (uint32_t stride = 32u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const float a1 = sh_max1[tid];
            const float a2 = sh_max2[tid];
            const float b1 = sh_max1[tid + stride];
            const float b2 = sh_max2[tid + stride];
            const uint16_t b1_c = sh_cell1[tid + stride];
            if (b1 > a1) {
                sh_max2[tid] = (a1 > b2) ? a1 : b2;
                sh_max1[tid] = b1;
                sh_cell1[tid] = b1_c;
            } else if (b1 == a1 && a1 >= 0.0f) {
                sh_max2[tid] = a1;
                if (b1_c < sh_cell1[tid]) {
                    sh_cell1[tid] = b1_c;
                }
            } else {
                sh_max2[tid] = (b1 > a2) ? b1 : a2;
            }
            sh_anom[tid] |= sh_anom[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t cnt = 0u;
        for (uint32_t r = 0u; r < 16u; ++r) {
            cnt += static_cast<uint32_t>(__popc(static_cast<unsigned int>(sh_vrows[r])));
        }
        out_summaries[blk].max1_score = sh_max1[0];
        out_summaries[blk].max2_score = sh_max2[0];
        out_summaries[blk].max1_cell = sh_cell1[0];
        out_summaries[blk].scored_count = static_cast<uint16_t>(cnt);
        out_summaries[blk].anomaly = static_cast<uint32_t>(sh_anom[0]);
    }
}

__global__ void bed2bit_panel_row_sumsq_f64(
    const float* __restrict__ panel,
    double* __restrict__ out_d,
    float* __restrict__ out_proj,
    BedPanelRowSumSqParams p
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= p.M) return;

    const float* row_ptr = panel + static_cast<uint64_t>(row) * static_cast<uint64_t>(p.row_stride);
    float acc_f = 0.0f;
    for (uint32_t c = lane; c < p.K; c += 32u) {
        const float v = row_ptr[c];
        acc_f = fmaf(v, v, acc_f);
    }
    double acc = static_cast<double>(acc_f);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0u) {
        out_d[p.out_offset + row] = acc;
    }
    if (p.K_proj > 0u && out_proj != nullptr) {
        float* proj_dst = out_proj + static_cast<uint64_t>(p.out_offset + row) * static_cast<uint64_t>(p.K_proj);
        for (uint32_t c = lane; c < p.K_proj; c += 32u) {
            proj_dst[c] = row_ptr[p.K + c];
        }
    }
}

__global__ void bed2bit_unpack_panel_f16(
    const uint8_t* __restrict__ packed,
    const float4* __restrict__ row_luts,
    __half* __restrict__ panel,
    BedUnpackParams p
) {
    const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    if (b >= p.bytes_per_snp || row >= p.M) return;

    const uint32_t byte_u8 = static_cast<uint32_t>(
        packed[static_cast<uint64_t>(row) * static_cast<uint64_t>(p.bytes_per_snp) + static_cast<uint64_t>(b)]
    );
    const float4 lut = row_luts[row];
    const uint32_t col = b * 4u;
    const uint64_t dst_base = static_cast<uint64_t>(row) * static_cast<uint64_t>(p.row_stride) + static_cast<uint64_t>(col);
    if (col + 3u < p.N) {
        panel[dst_base]      = __float2half(decode_2bit(byte_u8 & 3u, lut));
        panel[dst_base + 1u] = __float2half(decode_2bit((byte_u8 >> 2u) & 3u, lut));
        panel[dst_base + 2u] = __float2half(decode_2bit((byte_u8 >> 4u) & 3u, lut));
        panel[dst_base + 3u] = __float2half(decode_2bit((byte_u8 >> 6u) & 3u, lut));
    } else {
        if (col < p.N)      panel[dst_base]      = __float2half(decode_2bit(byte_u8 & 3u, lut));
        if (col + 1u < p.N) panel[dst_base + 1u] = __float2half(decode_2bit((byte_u8 >> 2u) & 3u, lut));
        if (col + 2u < p.N) panel[dst_base + 2u] = __float2half(decode_2bit((byte_u8 >> 4u) & 3u, lut));
    }
}

// 8. Resident 2-bit Matrix Sum-of-Squares (exact f64 per-row Lagrange / raw SS)
__global__ void bed2bit_resident_ss_kernel(
    const uint8_t* __restrict__ packed,
    const float4* __restrict__ row_luts,
    const uint4* __restrict__ sample_mult,
    double* __restrict__ partials,
    uint32_t m_rows,
    uint32_t bytes_per_snp,
    uint32_t use_row_indices,
    uint32_t centered,
    uint32_t total_warps,
    const uint32_t* __restrict__ row_indices
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_global = blockIdx.x * 4u + warp_id;
    double acc = 0.0;

    for (uint32_t row = warp_global; row < m_rows; row += total_warps) {
        const uint32_t src_row = (use_row_indices != 0u) ? row_indices[row] : row;
        const uint8_t* row_ptr = packed + static_cast<uint64_t>(src_row) * static_cast<uint64_t>(bytes_per_snp);
        uint32_t c0 = 0u;
        uint32_t c1 = 0u;
        uint32_t c2 = 0u;
        uint32_t c3 = 0u;

        for (uint32_t b = lane; b < bytes_per_snp; b += 32u) {
            const uint32_t byte_u8 = static_cast<uint32_t>(row_ptr[b]);
            const uint4 m4 = sample_mult[b];
            const uint32_t k0 = byte_u8 & 3u;
            const uint32_t k1 = (byte_u8 >> 2u) & 3u;
            const uint32_t k2 = (byte_u8 >> 4u) & 3u;
            const uint32_t k3 = (byte_u8 >> 6u) & 3u;
            c0 += (k0 == 0u ? m4.x : 0u) + (k1 == 0u ? m4.y : 0u)
                + (k2 == 0u ? m4.z : 0u) + (k3 == 0u ? m4.w : 0u);
            c1 += (k0 == 1u ? m4.x : 0u) + (k1 == 1u ? m4.y : 0u)
                + (k2 == 1u ? m4.z : 0u) + (k3 == 1u ? m4.w : 0u);
            c2 += (k0 == 2u ? m4.x : 0u) + (k1 == 2u ? m4.y : 0u)
                + (k2 == 2u ? m4.z : 0u) + (k3 == 2u ? m4.w : 0u);
            c3 += (k0 == 3u ? m4.x : 0u) + (k1 == 3u ? m4.y : 0u)
                + (k2 == 3u ? m4.z : 0u) + (k3 == 3u ? m4.w : 0u);
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            c0 += __shfl_down_sync(0xffffffffu, c0, offset);
            c1 += __shfl_down_sync(0xffffffffu, c1, offset);
            c2 += __shfl_down_sync(0xffffffffu, c2, offset);
            c3 += __shfl_down_sync(0xffffffffu, c3, offset);
        }

        if (lane == 0u) {
            const float4 lut = row_luts[row];
            const double v0 = static_cast<double>(lut.x);
            const double v1 = static_cast<double>(lut.y);
            const double v2 = static_cast<double>(lut.z);
            const double v3 = static_cast<double>(lut.w);
            const double f0 = static_cast<double>(c0);
            const double f1 = static_cast<double>(c1);
            const double f2 = static_cast<double>(c2);
            const double f3 = static_cast<double>(c3);
            if (centered != 0u) {
                const double n_tot = f0 + f1 + f2 + f3;
                if (n_tot > 0.0) {
                    const double d01 = v0 - v1;
                    const double d02 = v0 - v2;
                    const double d03 = v0 - v3;
                    const double d12 = v1 - v2;
                    const double d13 = v1 - v3;
                    const double d23 = v2 - v3;
                    const double inv_n = 1.0 / n_tot;
                    acc += (f0 * inv_n) * (f1 * d01 * d01 + f2 * d02 * d02 + f3 * d03 * d03)
                         + (f1 * inv_n) * (f2 * d12 * d12 + f3 * d13 * d13)
                         + (f2 * inv_n) * (f3 * d23 * d23);
                }
            } else {
                acc += f0 * v0 * v0 + f1 * v1 * v1 + f2 * v2 * v2 + f3 * v3 * v3;
            }
        }
    }

    if (lane == 0u && warp_global < total_warps) {
        partials[warp_global] = acc;
    }
}

__global__ void bed2bit_resident_ss_batch_bin_kernel(
    const uint8_t* __restrict__ packed,
    const float4* __restrict__ row_luts,
    const uint32_t* __restrict__ mask_and_ntot,
    double* __restrict__ partials,
    uint32_t m_rows,
    uint32_t bytes_per_snp,
    uint32_t use_row_indices,
    uint32_t centered,
    uint32_t total_warps,
    uint32_t k_cols,
    uint32_t n_words,
    const uint32_t* __restrict__ row_indices
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_global = blockIdx.x * 4u + warp_id;
    const uint32_t* col_n_tot = mask_and_ntot + static_cast<uint64_t>(k_cols) * static_cast<uint64_t>(n_words);
    const bool aligned4 = ((bytes_per_snp & 3u) == 0u);

    for (uint32_t k_base = 0u; k_base < k_cols; k_base += 8u) {
        const uint32_t cur_k = (k_cols - k_base < 8u) ? (k_cols - k_base) : 8u;
        double acc[8];
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) acc[t] = 0.0;

        for (uint32_t row = warp_global; row < m_rows; row += total_warps) {
            const uint32_t src_row = (use_row_indices != 0u) ? row_indices[row] : row;
            const uint8_t* row_ptr = packed + static_cast<uint64_t>(src_row) * static_cast<uint64_t>(bytes_per_snp);
            uint32_t c0[8], c2[8], c3[8];
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                c0[t] = 0u; c2[t] = 0u; c3[t] = 0u;
            }

            for (uint32_t w = lane; w < n_words; w += 32u) {
                uint32_t word;
                if (aligned4) {
                    word = reinterpret_cast<const uint32_t*>(row_ptr)[w];
                } else {
                    const uint32_t b0 = w * 4u;
                    word = static_cast<uint32_t>(row_ptr[b0]);
                    if (b0 + 1u < bytes_per_snp) word |= static_cast<uint32_t>(row_ptr[b0 + 1u]) << 8u;
                    if (b0 + 2u < bytes_per_snp) word |= static_cast<uint32_t>(row_ptr[b0 + 2u]) << 16u;
                    if (b0 + 3u < bytes_per_snp) word |= static_cast<uint32_t>(row_ptr[b0 + 3u]) << 24u;
                }
                const uint32_t even = word & 0x55555555u;
                const uint32_t odd  = (word >> 1u) & 0x55555555u;
                const uint32_t is0  = (~even) & (~odd) & 0x55555555u;
                const uint32_t is2  = (~even) & odd;
                const uint32_t is3  = even & odd;

                for (uint32_t t = 0u; t < cur_k; ++t) {
                    const uint32_t m = mask_and_ntot[static_cast<uint64_t>(k_base + t) * static_cast<uint64_t>(n_words) + w];
                    c0[t] += static_cast<uint32_t>(__popc(is0 & m));
                    c2[t] += static_cast<uint32_t>(__popc(is2 & m));
                    c3[t] += static_cast<uint32_t>(__popc(is3 & m));
                }
            }

            for (uint32_t t = 0u; t < cur_k; ++t) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    c0[t] += __shfl_down_sync(0xffffffffu, c0[t], offset);
                    c2[t] += __shfl_down_sync(0xffffffffu, c2[t], offset);
                    c3[t] += __shfl_down_sync(0xffffffffu, c3[t], offset);
                }
            }

            if (lane == 0u) {
                const float4 lut = row_luts[row];
                const double v0 = static_cast<double>(lut.x);
                const double v1 = static_cast<double>(lut.y);
                const double v2 = static_cast<double>(lut.z);
                const double v3 = static_cast<double>(lut.w);
                if (centered != 0u) {
                    const double d01 = v0 - v1; const double d01_sq = d01 * d01;
                    const double d02 = v0 - v2; const double d02_sq = d02 * d02;
                    const double d03 = v0 - v3; const double d03_sq = d03 * d03;
                    const double d12 = v1 - v2; const double d12_sq = d12 * d12;
                    const double d13 = v1 - v3; const double d13_sq = d13 * d13;
                    const double d23 = v2 - v3; const double d23_sq = d23 * d23;
                    for (uint32_t t = 0u; t < cur_k; ++t) {
                        const uint32_t n_col = col_n_tot[k_base + t];
                        if (n_col > 0u) {
                            const uint32_t c1_val = n_col - (c0[t] + c2[t] + c3[t]);
                            const double f0 = static_cast<double>(c0[t]);
                            const double f1 = static_cast<double>(c1_val);
                            const double f2 = static_cast<double>(c2[t]);
                            const double f3 = static_cast<double>(c3[t]);
                            const double inv_n = 1.0 / static_cast<double>(n_col);
                            acc[t] += (f0 * inv_n) * (f1 * d01_sq + f2 * d02_sq + f3 * d03_sq)
                                    + (f1 * inv_n) * (f2 * d12_sq + f3 * d13_sq)
                                    + (f2 * inv_n) * (f3 * d23_sq);
                        }
                    }
                } else {
                    const double v0_sq = v0 * v0;
                    const double v1_sq = v1 * v1;
                    const double v2_sq = v2 * v2;
                    const double v3_sq = v3 * v3;
                    for (uint32_t t = 0u; t < cur_k; ++t) {
                        const uint32_t n_col = col_n_tot[k_base + t];
                        if (n_col > 0u) {
                            const uint32_t c1_val = n_col - (c0[t] + c2[t] + c3[t]);
                            acc[t] += static_cast<double>(c0[t]) * v0_sq
                                    + static_cast<double>(c1_val) * v1_sq
                                    + static_cast<double>(c2[t]) * v2_sq
                                    + static_cast<double>(c3[t]) * v3_sq;
                        }
                    }
                }
            }
        }

        if (lane == 0u && warp_global < total_warps) {
            for (uint32_t t = 0u; t < cur_k; ++t) {
                partials[static_cast<uint64_t>(warp_global) * static_cast<uint64_t>(k_cols) + (k_base + t)] = acc[t];
            }
        }
    }
}

__global__ void bed2bit_resident_ss_batch_kernel(
    const uint8_t* __restrict__ packed,
    const float4* __restrict__ row_luts,
    const uint4* __restrict__ sample_mults,
    double* __restrict__ partials,
    uint32_t m_rows,
    uint32_t bytes_per_snp,
    uint32_t use_row_indices,
    uint32_t centered,
    uint32_t total_warps,
    uint32_t k_cols,
    const uint32_t* __restrict__ row_indices
) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_global = blockIdx.x * 4u + warp_id;

    for (uint32_t k_base = 0u; k_base < k_cols; k_base += 8u) {
        const uint32_t cur_k = (k_cols - k_base < 8u) ? (k_cols - k_base) : 8u;
        double acc[8];
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) acc[t] = 0.0;

        for (uint32_t row = warp_global; row < m_rows; row += total_warps) {
            const uint32_t src_row = (use_row_indices != 0u) ? row_indices[row] : row;
            const uint8_t* row_ptr = packed + static_cast<uint64_t>(src_row) * static_cast<uint64_t>(bytes_per_snp);
            uint32_t c0[8], c1[8], c2[8], c3[8];
            #pragma unroll
            for (uint32_t t = 0u; t < 8u; ++t) {
                c0[t] = 0u; c1[t] = 0u; c2[t] = 0u; c3[t] = 0u;
            }

            for (uint32_t b = lane; b < bytes_per_snp; b += 32u) {
                const uint32_t byte_u8 = static_cast<uint32_t>(row_ptr[b]);
                const uint32_t k0 = byte_u8 & 3u;
                const uint32_t k1 = (byte_u8 >> 2u) & 3u;
                const uint32_t k2 = (byte_u8 >> 4u) & 3u;
                const uint32_t k3 = (byte_u8 >> 6u) & 3u;
                for (uint32_t t = 0u; t < cur_k; ++t) {
                    const uint4 m4 = sample_mults[static_cast<uint64_t>(k_base + t) * static_cast<uint64_t>(bytes_per_snp) + b];
                    c0[t] += (k0 == 0u ? m4.x : 0u) + (k1 == 0u ? m4.y : 0u)
                           + (k2 == 0u ? m4.z : 0u) + (k3 == 0u ? m4.w : 0u);
                    c1[t] += (k0 == 1u ? m4.x : 0u) + (k1 == 1u ? m4.y : 0u)
                           + (k2 == 1u ? m4.z : 0u) + (k3 == 1u ? m4.w : 0u);
                    c2[t] += (k0 == 2u ? m4.x : 0u) + (k1 == 2u ? m4.y : 0u)
                           + (k2 == 2u ? m4.z : 0u) + (k3 == 2u ? m4.w : 0u);
                    c3[t] += (k0 == 3u ? m4.x : 0u) + (k1 == 3u ? m4.y : 0u)
                           + (k2 == 3u ? m4.z : 0u) + (k3 == 3u ? m4.w : 0u);
                }
            }

            for (uint32_t t = 0u; t < cur_k; ++t) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    c0[t] += __shfl_down_sync(0xffffffffu, c0[t], offset);
                    c1[t] += __shfl_down_sync(0xffffffffu, c1[t], offset);
                    c2[t] += __shfl_down_sync(0xffffffffu, c2[t], offset);
                    c3[t] += __shfl_down_sync(0xffffffffu, c3[t], offset);
                }
            }

            if (lane == 0u) {
                const float4 lut = row_luts[row];
                const double v0 = static_cast<double>(lut.x);
                const double v1 = static_cast<double>(lut.y);
                const double v2 = static_cast<double>(lut.z);
                const double v3 = static_cast<double>(lut.w);
                if (centered != 0u) {
                    const double d01 = v0 - v1; const double d01_sq = d01 * d01;
                    const double d02 = v0 - v2; const double d02_sq = d02 * d02;
                    const double d03 = v0 - v3; const double d03_sq = d03 * d03;
                    const double d12 = v1 - v2; const double d12_sq = d12 * d12;
                    const double d13 = v1 - v3; const double d13_sq = d13 * d13;
                    const double d23 = v2 - v3; const double d23_sq = d23 * d23;
                    for (uint32_t t = 0u; t < cur_k; ++t) {
                        const double f0 = static_cast<double>(c0[t]);
                        const double f1 = static_cast<double>(c1[t]);
                        const double f2 = static_cast<double>(c2[t]);
                        const double f3 = static_cast<double>(c3[t]);
                        const double n_tot = f0 + f1 + f2 + f3;
                        if (n_tot > 0.0) {
                            const double inv_n = 1.0 / n_tot;
                            acc[t] += (f0 * inv_n) * (f1 * d01_sq + f2 * d02_sq + f3 * d03_sq)
                                    + (f1 * inv_n) * (f2 * d12_sq + f3 * d13_sq)
                                    + (f2 * inv_n) * (f3 * d23_sq);
                        }
                    }
                } else {
                    const double v0_sq = v0 * v0;
                    const double v1_sq = v1 * v1;
                    const double v2_sq = v2 * v2;
                    const double v3_sq = v3 * v3;
                    for (uint32_t t = 0u; t < cur_k; ++t) {
                        acc[t] += static_cast<double>(c0[t]) * v0_sq
                                + static_cast<double>(c1[t]) * v1_sq
                                + static_cast<double>(c2[t]) * v2_sq
                                + static_cast<double>(c3[t]) * v3_sq;
                    }
                }
            }
        }

        if (lane == 0u && warp_global < total_warps) {
            for (uint32_t t = 0u; t < cur_k; ++t) {
                partials[static_cast<uint64_t>(warp_global) * static_cast<uint64_t>(k_cols) + (k_base + t)] = acc[t];
            }
        }
    }
}

void launch_fwd_tile(
    uint32_t k_tile,
    dim3 grid,
    cudaStream_t stream,
    const uint8_t* packed,
    const float4* row_luts,
    const float* v_rm,
    float* t_out,
    const BedGemmParams& params,
    const uint32_t* row_indices
) {
    if (k_tile == 8u) {
        bed2bit_gemm_fwd_tile<8u><<<grid, 128, 0, stream>>>(packed, row_luts, v_rm, t_out, params, row_indices);
    } else if (k_tile == 16u) {
        bed2bit_gemm_fwd_tile<16u><<<grid, 128, 0, stream>>>(packed, row_luts, v_rm, t_out, params, row_indices);
    } else {
        bed2bit_gemm_fwd_tile<32u><<<grid, 128, 0, stream>>>(packed, row_luts, v_rm, t_out, params, row_indices);
    }
}

void launch_zt_tile(
    uint32_t k_tile,
    dim3 grid,
    cudaStream_t stream,
    const uint8_t* packed,
    const float4* row_luts,
    const float* t_in,
    float* partials,
    const BedGemmParams& params,
    const uint32_t* row_indices
) {
    if (k_tile == 8u) {
        bed2bit_zt_tile_strip<8u><<<grid, 128, 0, stream>>>(packed, row_luts, t_in, partials, params, row_indices);
    } else if (k_tile == 16u) {
        bed2bit_zt_tile_strip<16u><<<grid, 128, 0, stream>>>(packed, row_luts, t_in, partials, params, row_indices);
    } else {
        bed2bit_zt_tile_strip<32u><<<grid, 128, 0, stream>>>(packed, row_luts, t_in, partials, params, row_indices);
    }
}

bool cuda_exact_k_ztz_env_enabled() {
    static const bool enabled = []() {
        const char* raw = std::getenv("JX_CUDA_EXACT_K_ZTZ");
        if (!raw || raw[0] == '\0') return true;
        return !(raw[0] == '0' || raw[0] == 'f' || raw[0] == 'F' || raw[0] == 'n' || raw[0] == 'N');
    }();
    return enabled;
}

bool use_cuda_exact_k_fwd(uint32_t k) {
    return k >= 2u && k <= 8u && cuda_exact_k_ztz_env_enabled();
}

bool use_cuda_exact_k_adj(uint32_t k) {
    return k >= 2u && k <= 7u && cuda_exact_k_ztz_env_enabled();
}

constexpr uint32_t kCudaFwdL2TileBytes = 16384u; // 65,536 samples -> Q_cm slice <= 1.25 MiB (K=5) / 2.0 MiB (K=8)

template <uint32_t K_VAL>
void launch_fwd_exact_k_cm_preloadq_impl(
    cudaStream_t stream,
    const uint8_t* packed,
    const float4* row_luts,
    const float4* q_cm4,
    float* t_out,
    const BedGemmParams& params,
    const uint32_t* row_indices
) {
    const uint32_t fwd_blocks = (params.M + 15u) / 16u;
    for (uint32_t b_start = 0u; b_start < params.bytes_per_snp; b_start += kCudaFwdL2TileBytes) {
        const uint32_t b_end = std::min(b_start + kCudaFwdL2TileBytes, params.bytes_per_snp);
        const uint32_t acc_flag = (b_start > 0u) ? 1u : 0u;
        bed2bit_gemm_fwd_warp4_preloadq<K_VAL><<<fwd_blocks, 128, 0, stream>>>(
            packed, row_luts, q_cm4, t_out, params, row_indices,
            b_start, b_end, acc_flag
        );
    }
}

template <uint32_t K_VAL>
void launch_fwd_exact_k_cm_lowreg_impl(
    cudaStream_t stream,
    const uint8_t* packed,
    const float4* row_luts,
    const float4* q_cm4,
    float* t_out,
    const BedGemmParams& params,
    const uint32_t* row_indices
) {
    const uint32_t fwd_blocks = (params.M + 15u) / 16u;
    for (uint32_t b_start = 0u; b_start < params.bytes_per_snp; b_start += kCudaFwdL2TileBytes) {
        const uint32_t b_end = std::min(b_start + kCudaFwdL2TileBytes, params.bytes_per_snp);
        const uint32_t acc_flag = (b_start > 0u) ? 1u : 0u;
        bed2bit_gemm_fwd_warp4<K_VAL><<<fwd_blocks, 128, 0, stream>>>(
            packed, row_luts, q_cm4, t_out, params, row_indices,
            b_start, b_end, acc_flag
        );
    }
}

void launch_fwd_exact_k_cm(
    uint32_t k,
    cudaStream_t stream,
    const uint8_t* packed,
    const float4* row_luts,
    const float4* q_cm4,
    float* t_out,
    const BedGemmParams& params,
    const uint32_t* row_indices
) {
    switch (k) {
        case 2u: launch_fwd_exact_k_cm_preloadq_impl<2u>(stream, packed, row_luts, q_cm4, t_out, params, row_indices); break;
        case 3u: launch_fwd_exact_k_cm_preloadq_impl<3u>(stream, packed, row_luts, q_cm4, t_out, params, row_indices); break;
        case 4u: launch_fwd_exact_k_cm_preloadq_impl<4u>(stream, packed, row_luts, q_cm4, t_out, params, row_indices); break;
        case 5u: launch_fwd_exact_k_cm_preloadq_impl<5u>(stream, packed, row_luts, q_cm4, t_out, params, row_indices); break;
        case 6u: launch_fwd_exact_k_cm_lowreg_impl<6u>(stream, packed, row_luts, q_cm4, t_out, params, row_indices); break;
        case 7u: launch_fwd_exact_k_cm_lowreg_impl<7u>(stream, packed, row_luts, q_cm4, t_out, params, row_indices); break;
        case 8u: launch_fwd_exact_k_cm_lowreg_impl<8u>(stream, packed, row_luts, q_cm4, t_out, params, row_indices); break;
        default: break;
    }
}

template <uint32_t K_VAL>
void launch_fwd_exact_k_preloadq_impl(
    cudaStream_t stream,
    const uint8_t* packed,
    const float4* row_luts,
    const float* v_rm,
    float* t_out,
    void* partials,
    const BedGemmParams& params,
    const uint32_t* row_indices
) {
    float* q_cm = static_cast<float*>(partials);
    const uint32_t tr_blocks = (params.padded_n + 255u) / 256u;
    bed2bit_transpose_rm_to_cm<K_VAL><<<tr_blocks, 256, 0, stream>>>(
        v_rm, q_cm, params.padded_n, params.K_pad
    );
    launch_fwd_exact_k_cm_preloadq_impl<K_VAL>(
        stream, packed, row_luts, reinterpret_cast<const float4*>(q_cm), t_out, params, row_indices
    );
}

template <uint32_t K_VAL>
void launch_fwd_exact_k_lowreg_impl(
    cudaStream_t stream,
    const uint8_t* packed,
    const float4* row_luts,
    const float* v_rm,
    float* t_out,
    void* partials,
    const BedGemmParams& params,
    const uint32_t* row_indices
) {
    float* q_cm = static_cast<float*>(partials);
    const uint32_t tr_blocks = (params.padded_n + 255u) / 256u;
    bed2bit_transpose_rm_to_cm<K_VAL><<<tr_blocks, 256, 0, stream>>>(
        v_rm, q_cm, params.padded_n, params.K_pad
    );
    launch_fwd_exact_k_cm_lowreg_impl<K_VAL>(
        stream, packed, row_luts, reinterpret_cast<const float4*>(q_cm), t_out, params, row_indices
    );
}

void launch_fwd_exact_k(
    uint32_t k,
    cudaStream_t stream,
    const uint8_t* packed,
    const float4* row_luts,
    const float* v_rm,
    float* t_out,
    void* partials,
    const BedGemmParams& params,
    const uint32_t* row_indices
) {
    switch (k) {
        case 2u: launch_fwd_exact_k_preloadq_impl<2u>(stream, packed, row_luts, v_rm, t_out, partials, params, row_indices); break;
        case 3u: launch_fwd_exact_k_preloadq_impl<3u>(stream, packed, row_luts, v_rm, t_out, partials, params, row_indices); break;
        case 4u: launch_fwd_exact_k_preloadq_impl<4u>(stream, packed, row_luts, v_rm, t_out, partials, params, row_indices); break;
        case 5u: launch_fwd_exact_k_preloadq_impl<5u>(stream, packed, row_luts, v_rm, t_out, partials, params, row_indices); break;
        case 6u: launch_fwd_exact_k_lowreg_impl<6u>(stream, packed, row_luts, v_rm, t_out, partials, params, row_indices); break;
        case 7u: launch_fwd_exact_k_lowreg_impl<7u>(stream, packed, row_luts, v_rm, t_out, partials, params, row_indices); break;
        case 8u: launch_fwd_exact_k_lowreg_impl<8u>(stream, packed, row_luts, v_rm, t_out, partials, params, row_indices); break;
        default: break;
    }
}

template <uint32_t K_VAL, bool USE_CONTIG_OPT>
struct ZtExactKContigLauncher {
    static void launch(
        dim3 grid_zt,
        cudaStream_t stream,
        const uint8_t* packed,
        const float4* row_luts,
        const float* t_in,
        float4* partials,
        const BedGemmParams& params,
        const uint32_t* row_indices
    ) {
        bed2bit_zt_exact_k_strip<K_VAL><<<grid_zt, 128, 0, stream>>>(
            packed, row_luts, t_in, partials, params, row_indices
        );
    }
};

template <uint32_t K_VAL>
struct ZtExactKContigLauncher<K_VAL, true> {
    static void launch(
        dim3 grid_zt,
        cudaStream_t stream,
        const uint8_t* packed,
        const float4* row_luts,
        const float* t_in,
        float4* partials,
        const BedGemmParams& params,
        const uint32_t* /*row_indices*/
    ) {
        bed2bit_zt_exact_k_strip_contig<K_VAL><<<grid_zt, 128, 0, stream>>>(
            packed, row_luts, t_in, partials, params
        );
    }
};

template <uint32_t K_VAL, bool USE_INDEXED_OPT>
struct ZtExactKIndexedLauncher {
    static void launch(
        dim3 grid_zt,
        cudaStream_t stream,
        const uint8_t* packed,
        const float4* row_luts,
        const float* t_in,
        float4* partials,
        const BedGemmParams& params,
        const uint32_t* row_indices
    ) {
        bed2bit_zt_exact_k_strip<K_VAL><<<grid_zt, 128, 0, stream>>>(
            packed, row_luts, t_in, partials, params, row_indices
        );
    }
};

template <uint32_t K_VAL>
struct ZtExactKIndexedLauncher<K_VAL, true> {
    static void launch(
        dim3 grid_zt,
        cudaStream_t stream,
        const uint8_t* packed,
        const float4* row_luts,
        const float* t_in,
        float4* partials,
        const BedGemmParams& params,
        const uint32_t* row_indices
    ) {
        bed2bit_zt_exact_k_strip_indexed<K_VAL><<<grid_zt, 128, 0, stream>>>(
            packed, row_luts, t_in, partials, params, row_indices
        );
    }
};

template <uint32_t K_VAL, bool USE_CONTIG_OPT, bool USE_INDEXED_OPT>
void launch_adj_exact_k_acc_f64_impl(
    cudaStream_t stream,
    const uint8_t* packed,
    const float4* row_luts,
    const float* t_in,
    void* partials,
    double* y_out_f64,
    const BedGemmParams& params,
    const uint32_t* row_indices,
    uint32_t acc_flag
) {
    dim3 grid_zt((params.bytes_per_snp + 127u) / 128u, params.n_strips, 1u);
    if (params.use_row_indices == 0u) {
        ZtExactKContigLauncher<K_VAL, USE_CONTIG_OPT>::launch(
            grid_zt, stream, packed, row_luts, t_in, static_cast<float4*>(partials), params, row_indices
        );
    } else {
        ZtExactKIndexedLauncher<K_VAL, USE_INDEXED_OPT>::launch(
            grid_zt, stream, packed, row_luts, t_in, static_cast<float4*>(partials), params, row_indices
        );
    }
    const uint32_t red_blocks = (params.bytes_per_snp + 127u) / 128u;
    bed2bit_reduce_cm_acc_f64<K_VAL><<<red_blocks, 128, 0, stream>>>(
        static_cast<const float4*>(partials), y_out_f64, params, acc_flag
    );
}

void launch_adj_exact_k_acc_f64(
    uint32_t k,
    cudaStream_t stream,
    const uint8_t* packed,
    const float4* row_luts,
    const float* t_in,
    void* partials,
    double* y_out_f64,
    const BedGemmParams& params,
    const uint32_t* row_indices,
    uint32_t acc_flag
) {
    switch (k) {
        case 2u: launch_adj_exact_k_acc_f64_impl<2u, true,  true >(stream, packed, row_luts, t_in, partials, y_out_f64, params, row_indices, acc_flag); break;
        case 3u: launch_adj_exact_k_acc_f64_impl<3u, true,  false>(stream, packed, row_luts, t_in, partials, y_out_f64, params, row_indices, acc_flag); break;
        case 4u: launch_adj_exact_k_acc_f64_impl<4u, true,  true >(stream, packed, row_luts, t_in, partials, y_out_f64, params, row_indices, acc_flag); break;
        case 5u: launch_adj_exact_k_acc_f64_impl<5u, true,  true >(stream, packed, row_luts, t_in, partials, y_out_f64, params, row_indices, acc_flag); break;
        case 6u: launch_adj_exact_k_acc_f64_impl<6u, false, false>(stream, packed, row_luts, t_in, partials, y_out_f64, params, row_indices, acc_flag); break;
        case 7u: launch_adj_exact_k_acc_f64_impl<7u, false, true >(stream, packed, row_luts, t_in, partials, y_out_f64, params, row_indices, acc_flag); break;
        default: break;
    }
}

template <uint32_t K_VAL, bool USE_CONTIG_OPT, bool USE_INDEXED_OPT>
void launch_adj_exact_k_impl(
    cudaStream_t stream,
    const uint8_t* packed,
    const float4* row_luts,
    const float* t_in,
    void* partials,
    float* y_out,
    const BedGemmParams& params,
    const uint32_t* row_indices
) {
    dim3 grid_zt((params.bytes_per_snp + 127u) / 128u, params.n_strips, 1u);
    if (params.use_row_indices == 0u) {
        ZtExactKContigLauncher<K_VAL, USE_CONTIG_OPT>::launch(
            grid_zt, stream, packed, row_luts, t_in, static_cast<float4*>(partials), params, row_indices
        );
    } else {
        ZtExactKIndexedLauncher<K_VAL, USE_INDEXED_OPT>::launch(
            grid_zt, stream, packed, row_luts, t_in, static_cast<float4*>(partials), params, row_indices
        );
    }
    const uint32_t red_blocks = (params.bytes_per_snp + 127u) / 128u;
    bed2bit_reduce_cm<K_VAL><<<red_blocks, 128, 0, stream>>>(
        static_cast<const float4*>(partials), y_out, params
    );
}

void launch_adj_exact_k(
    uint32_t k,
    cudaStream_t stream,
    const uint8_t* packed,
    const float4* row_luts,
    const float* t_in,
    void* partials,
    float* y_out,
    const BedGemmParams& params,
    const uint32_t* row_indices
) {
    switch (k) {
        case 2u: launch_adj_exact_k_impl<2u, true,  true >(stream, packed, row_luts, t_in, partials, y_out, params, row_indices); break;
        case 3u: launch_adj_exact_k_impl<3u, true,  false>(stream, packed, row_luts, t_in, partials, y_out, params, row_indices); break;
        case 4u: launch_adj_exact_k_impl<4u, true,  true >(stream, packed, row_luts, t_in, partials, y_out, params, row_indices); break;
        case 5u: launch_adj_exact_k_impl<5u, true,  true >(stream, packed, row_luts, t_in, partials, y_out, params, row_indices); break;
        case 6u: launch_adj_exact_k_impl<6u, false, false>(stream, packed, row_luts, t_in, partials, y_out, params, row_indices); break;
        case 7u: launch_adj_exact_k_impl<7u, false, true >(stream, packed, row_luts, t_in, partials, y_out, params, row_indices); break;
        default: break;
    }
}

void launch_sumsq_tile(
    uint32_t k_tile,
    dim3 grid,
    cudaStream_t stream,
    const uint8_t* packed,
    const float4* row_luts,
    const float* v_rm,
    float* d_partials,
    const BedGemmParams& params,
    const uint32_t* row_indices
) {
    if (k_tile == 8u) {
        bed2bit_fvlmm_row_sumsq_tile<8u><<<grid, 128, 0, stream>>>(packed, row_luts, v_rm, d_partials, params, row_indices);
    } else if (k_tile == 16u) {
        bed2bit_fvlmm_row_sumsq_tile<16u><<<grid, 128, 0, stream>>>(packed, row_luts, v_rm, d_partials, params, row_indices);
    } else {
        bed2bit_fvlmm_row_sumsq_tile<32u><<<grid, 128, 0, stream>>>(packed, row_luts, v_rm, d_partials, params, row_indices);
    }
}

static void sim_shared_buffer_step(
    size_t& cur_cap,
    size_t need_bytes,
    uint64_t& max_transient
) {
    const size_t alloc_bytes = std::max<size_t>(need_bytes, 64u);
    if (cur_cap < alloc_bytes) {
        const size_t grown = std::max(alloc_bytes, cur_cap + (cur_cap >> 2));
        if (cur_cap > 0u) {
            max_transient = std::max<uint64_t>(max_transient, static_cast<uint64_t>(cur_cap));
        }
        cur_cap = grown;
    }
}

} // namespace

// =============================================================================
// Context & Handle Structs
// =============================================================================

struct FvlmmMergedRhsCache {
    void* buf = nullptr;
    size_t cap = 0;
    uint64_t rhs_u_ver = 0;
    uint64_t rhs_p_ver = 0;
    uint32_t n = 0;
    uint32_t n_pad = 0;
    uint32_t k_u = 0;
    uint32_t k_p = 0;
    uint32_t k_merged_pad = 0;
};

struct ImpEmTrackDesc {
    uint64_t words_offset;
    uint64_t ckpt_offset;
    uint64_t scratch_offset;
    uint32_t state_count;
    uint32_t state_major;
};

__device__ __forceinline__ bool imp_cuda_read_mm(
    const uint64_t* __restrict__ packed_mismatches,
    const ImpEmTrackDesc& desc,
    uint32_t marker,
    uint32_t state,
    uint32_t marker_count
) {
    const uint64_t flat_idx = (desc.state_major != 0u)
        ? (static_cast<uint64_t>(state) * static_cast<uint64_t>(marker_count) + static_cast<uint64_t>(marker))
        : (static_cast<uint64_t>(marker) * static_cast<uint64_t>(desc.state_count) + static_cast<uint64_t>(state));
    const uint64_t word = packed_mismatches[desc.words_offset + (flat_idx >> 6)];
    return ((word >> (flat_idx & 63ull)) & 1ull) != 0ull;
}

template <uint32_t BLOCK_THREADS>
__device__ __forceinline__ float imp_cuda_block_reduce_sum_f32(float val, float4* smem4) {
    if (BLOCK_THREADS == 32u) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_xor_sync(0xffffffffu, val, offset);
        }
        return val;
    }
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    if (lane == 0u) {
        smem4[wid].x = val;
    }
    __syncthreads();
    float res = smem4[0].x + smem4[1].x;
    if (BLOCK_THREADS == 128u) {
        res = (res + smem4[2].x) + smem4[3].x;
    }
    __syncthreads();
    return res;
}

template <uint32_t BLOCK_THREADS>
__device__ __forceinline__ float4 imp_cuda_block_reduce_sum_f32x4(float4 val, float4* smem4) {
    if (BLOCK_THREADS == 32u) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val.x += __shfl_xor_sync(0xffffffffu, val.x, offset);
            val.y += __shfl_xor_sync(0xffffffffu, val.y, offset);
            val.z += __shfl_xor_sync(0xffffffffu, val.z, offset);
            val.w += __shfl_xor_sync(0xffffffffu, val.w, offset);
        }
        return val;
    }
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val.x += __shfl_down_sync(0xffffffffu, val.x, offset);
        val.y += __shfl_down_sync(0xffffffffu, val.y, offset);
        val.z += __shfl_down_sync(0xffffffffu, val.z, offset);
        val.w += __shfl_down_sync(0xffffffffu, val.w, offset);
    }
    if (lane == 0u) {
        smem4[wid] = val;
    }
    __syncthreads();
    const float4 w0 = smem4[0];
    const float4 w1 = smem4[1];
    float4 res = make_float4(w0.x + w1.x, w0.y + w1.y, w0.z + w1.z, w0.w + w1.w);
    if (BLOCK_THREADS == 128u) {
        const float4 w2 = smem4[2];
        const float4 w3 = smem4[3];
        res = make_float4(
            (res.x + w2.x) + w3.x,
            (res.y + w2.y) + w3.y,
            (res.z + w2.z) + w3.z,
            (res.w + w2.w) + w3.w
        );
    }
    __syncthreads();
    return res;
}

template <uint32_t BLOCK_THREADS, uint32_t MAX_K>
__global__ void imp_em_hmm_batch_f32_kernel(
    const uint64_t* __restrict__ packed_mismatches,
    const ImpEmTrackDesc* __restrict__ tracks,
    const float* __restrict__ recomb_prob,
    const float* __restrict__ genetic_dist_cm,
    float* __restrict__ ckpt_fwd,
    float* __restrict__ ckpt_sum,
    float* __restrict__ scratch_fwd,
    double* __restrict__ out_stats_f64,
    uint32_t track_count,
    uint32_t marker_count,
    uint32_t n_blocks,
    float error_prob,
    float match_prob
) {
    const uint32_t track_id = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (track_id >= track_count) return;
    const ImpEmTrackDesc desc = tracks[track_id];
    const uint32_t S = desc.state_count;
    const uint32_t M = marker_count;
    if (S < 2u || S > MAX_K * BLOCK_THREADS || M == 0u) return;

    __shared__ float scratch_sum[(BLOCK_THREADS == 32u) ? 1u : 128u];
    __shared__ float4 red_buf4[(BLOCK_THREADS == 32u) ? 1u : 4u];

    const float inv_s = 1.0f / static_cast<float>(S);
    const float h_factor = static_cast<float>(S) / static_cast<float>(S - 1u);

    float f[MAX_K];
    #pragma unroll
    for (uint32_t k = 0u; k < MAX_K; ++k) {
        const uint32_t s = tid + k * BLOCK_THREADS;
        if (s >= S) break;
        f[k] = inv_s;
    }
    float prev_sum = 1.0f;

    // Pass 1: Forward sweep saving 128-marker checkpoints.
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const uint32_t start = b * 128u;
        const uint32_t len = (M - start < 128u) ? (M - start) : 128u;
        const uint64_t ckpt_base = desc.ckpt_offset + static_cast<uint64_t>(b) * static_cast<uint64_t>(S);
        #pragma unroll
        for (uint32_t k = 0u; k < MAX_K; ++k) {
            const uint32_t s = tid + k * BLOCK_THREADS;
            if (s >= S) break;
            ckpt_fwd[ckpt_base + static_cast<uint64_t>(s)] = f[k];
        }
        if (tid == 0u) {
            ckpt_sum[static_cast<uint64_t>(track_id) * static_cast<uint64_t>(n_blocks) + static_cast<uint64_t>(b)] = prev_sum;
        }
        if (b + 1u < n_blocks) {
            for (uint32_t local = 0u; local < len; ++local) {
                const uint32_t m = start + local;
                const float ps = recomb_prob[m];
                const float shift = ps * inv_s;
                const float scale = (1.0f - ps) / prev_sum;
                float f_sum = 0.0f;
                #pragma unroll
                for (uint32_t k = 0u; k < MAX_K; ++k) {
                    const uint32_t s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    const bool mm = imp_cuda_read_mm(packed_mismatches, desc, m, s, M);
                    const float em = mm ? error_prob : match_prob;
                    const float nf = em * (scale * f[k] + shift);
                    f[k] = nf;
                    f_sum += nf;
                }
                prev_sum = imp_cuda_block_reduce_sum_f32<BLOCK_THREADS>(f_sum, red_buf4);
            }
        }
    }
    // For BLOCK_THREADS == 32, only lane 0 writes/reads ckpt_sum and each lane reads its own ckpt_fwd.
    if (BLOCK_THREADS > 32u) {
        __syncthreads();
    }

    // Pass 2: Reverse blockwise forward-to-scratch + fused backward & statistics.
    float bwd[MAX_K];
    #pragma unroll
    for (uint32_t k = 0u; k < MAX_K; ++k) {
        const uint32_t s = tid + k * BLOCK_THREADS;
        if (s >= S) break;
        bwd[k] = 1.0f;
    }
    double mismatch_acc = 0.0;
    double switch_dist_acc = 0.0;
    double switch_prob_acc = 0.0;
    float s_sum0 = 0.0f;
    float s_sum1 = 0.0f;
    float s_sum2 = 0.0f;
    float s_sum3 = 0.0f;

    for (int b = static_cast<int>(n_blocks) - 1; b >= 0; --b) {
        const uint32_t ub = static_cast<uint32_t>(b);
        const uint32_t start = ub * 128u;
        const uint32_t len = (M - start < 128u) ? (M - start) : 128u;
        const uint64_t ckpt_base = desc.ckpt_offset + static_cast<uint64_t>(ub) * static_cast<uint64_t>(S);
        #pragma unroll
        for (uint32_t k = 0u; k < MAX_K; ++k) {
            const uint32_t s = tid + k * BLOCK_THREADS;
            if (s >= S) break;
            f[k] = ckpt_fwd[ckpt_base + static_cast<uint64_t>(s)];
        }
        if (BLOCK_THREADS == 32u) {
            const float v = (tid == 0u)
                ? ckpt_sum[static_cast<uint64_t>(track_id) * static_cast<uint64_t>(n_blocks) + static_cast<uint64_t>(ub)]
                : 0.0f;
            prev_sum = __shfl_sync(0xffffffffu, v, 0);
        } else {
            prev_sum = ckpt_sum[static_cast<uint64_t>(track_id) * static_cast<uint64_t>(n_blocks) + static_cast<uint64_t>(ub)];
        }

        // 2a: Recompute block forward states into scratch_fwd / scratch_sum.
        for (uint32_t local = 0u; local < len; ++local) {
            const uint64_t sc_base = desc.scratch_offset + static_cast<uint64_t>(local) * static_cast<uint64_t>(S);
            #pragma unroll
            for (uint32_t k = 0u; k < MAX_K; ++k) {
                const uint32_t s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                scratch_fwd[sc_base + static_cast<uint64_t>(s)] = f[k];
            }
            if (BLOCK_THREADS == 32u) {
                if ((local & 31u) == tid) {
                    const uint32_t q = local >> 5;
                    if (q == 0u) s_sum0 = prev_sum;
                    else if (q == 1u) s_sum1 = prev_sum;
                    else if (q == 2u) s_sum2 = prev_sum;
                    else s_sum3 = prev_sum;
                }
            } else if (tid == 0u) {
                scratch_sum[local] = prev_sum;
            }
            if (local + 1u < len) {
                const uint32_t m = start + local;
                const float ps = recomb_prob[m];
                const float shift = ps * inv_s;
                const float scale = (1.0f - ps) / prev_sum;
                float f_sum = 0.0f;
                #pragma unroll
                for (uint32_t k = 0u; k < MAX_K; ++k) {
                    const uint32_t s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    const bool mm = imp_cuda_read_mm(packed_mismatches, desc, m, s, M);
                    const float em = mm ? error_prob : match_prob;
                    const float nf = em * (scale * f[k] + shift);
                    f[k] = nf;
                    f_sum += nf;
                }
                prev_sum = imp_cuda_block_reduce_sum_f32<BLOCK_THREADS>(f_sum, red_buf4);
            }
        }
        if (BLOCK_THREADS > 32u) {
            __syncthreads();
        }

        // 2b: Backward sweep + fused EM moment statistics.
        for (int l = static_cast<int>(len) - 1; l >= 0; --l) {
            const uint32_t ul = static_cast<uint32_t>(l);
            const uint32_t m = start + ul;
            const float ps = recomb_prob[m];
            const float shift = ps * inv_s;
            float old_sum;
            if (BLOCK_THREADS == 32u) {
                const uint32_t q = ul >> 5;
                const float lane_val = (q == 0u) ? s_sum0 : (q == 1u) ? s_sum1 : (q == 2u) ? s_sum2 : s_sum3;
                old_sum = __shfl_sync(0xffffffffu, lane_val, static_cast<int>(ul & 31u));
            } else {
                old_sum = scratch_sum[ul];
            }
            const float inv_old_sum = 1.0f / old_sum;
            const float scale = (1.0f - ps) * inv_old_sum;
            const uint64_t sc_base = desc.scratch_offset + static_cast<uint64_t>(ul) * static_cast<uint64_t>(S);

            float sw_sum = 0.0f;
            float s_sum = 0.0f;
            float d_sum = 0.0f;
            float b_sum = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < MAX_K; ++k) {
                const uint32_t s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                const float old_f = scratch_fwd[sc_base + static_cast<uint64_t>(s)];
                const bool mm = imp_cuda_read_mm(packed_mismatches, desc, m, s, M);
                const float em = mm ? error_prob : match_prob;
                const float bw = bwd[k];
                const float bwd_em = bw * em;
                const float new_f = em * (scale * old_f + shift);
                const float prob = new_f * bw;
                const float ratio = old_f * inv_old_sum;
                const float one_minus_ratio = (ratio < 1.0f) ? (1.0f - ratio) : 0.0f;
                const float sw_num = bwd_em * shift * one_minus_ratio;
                bwd[k] = bwd_em;
                sw_sum += sw_num;
                s_sum += prob;
                if (mm) d_sum += prob;
                b_sum += bwd_em;
            }
            const float4 totals = imp_cuda_block_reduce_sum_f32x4<BLOCK_THREADS>(
                make_float4(sw_sum, s_sum, d_sum, b_sum),
                red_buf4
            );
            if (tid == 0u) {
                const float mismatch_prob = totals.z / totals.y;
                const float switch_prob = h_factor * (totals.x / totals.y);
                mismatch_acc += static_cast<double>(mismatch_prob);
                if (switch_prob > 0.0f) {
                    switch_dist_acc += static_cast<double>(genetic_dist_cm[m]);
                    switch_prob_acc += static_cast<double>(switch_prob);
                }
            }
            if (m > 0u) {
                const float b_scale = (1.0f - ps) / totals.w;
                #pragma unroll
                for (uint32_t k = 0u; k < MAX_K; ++k) {
                    const uint32_t s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    bwd[k] = b_scale * bwd[k] + shift;
                }
            }
        }
        // Ensure all threads finish reading scratch_sum before next block overwrites it.
        if (BLOCK_THREADS > 32u) {
            __syncthreads();
        }
    }

    if (tid == 0u) {
        out_stats_f64[static_cast<uint64_t>(track_id) * 3ull + 0ull] = mismatch_acc;
        out_stats_f64[static_cast<uint64_t>(track_id) * 3ull + 1ull] = switch_dist_acc;
        out_stats_f64[static_cast<uint64_t>(track_id) * 3ull + 2ull] = switch_prob_acc;
    }
}

// Overlap-Tile parallel EM-HMM kernel (TILE_CORE=256, dynamic TILE_HALO, SUB_LEN=32)
// with non-negative switch numerator (Option C: eliminates 1 - J/P cancellation).
template <uint32_t BLOCK_THREADS, uint32_t MAX_K>
__global__ void imp_em_hmm_tiled_batch_f32_kernel(
    const uint64_t* __restrict__ packed_mismatches,
    const ImpEmTrackDesc* __restrict__ tracks,
    const float* __restrict__ recomb_prob,
    const float* __restrict__ genetic_dist_cm,
    float* __restrict__ ckpt_fwd,
    float* __restrict__ ckpt_sum,
    float* __restrict__ scratch_fwd,
    double* __restrict__ out_tile_stats_f64,
    uint32_t track_count,
    uint32_t marker_count,
    uint32_t n_tiles,
    uint32_t tile_halo,
    float error_prob,
    float match_prob
) {
    const uint32_t track_id = blockIdx.x;
    const uint32_t tile_id = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (track_id >= track_count || tile_id >= n_tiles) return;
    const ImpEmTrackDesc desc = tracks[track_id];
    const uint32_t S = desc.state_count;
    const uint32_t M = marker_count;
    if (S < 2u || S > MAX_K * BLOCK_THREADS || M == 0u) return;

    const uint32_t core_start = tile_id * 256u;
    if (core_start >= M) return;
    const uint32_t core_end = (M < core_start + 256u) ? M : (core_start + 256u);
    const uint32_t core_len = core_end - core_start;
    const uint32_t halo_left_start = (core_start > tile_halo) ? (core_start - tile_halo) : 0u;
    const uint32_t halo_right_end = (M < core_end + tile_halo) ? M : (core_end + tile_halo);
    const uint32_t n_sub = (core_len + 31u) / 32u;

    const uint64_t tile_ckpt_base = desc.ckpt_offset + static_cast<uint64_t>(tile_id) * 8ull * static_cast<uint64_t>(S);
    const uint64_t tile_scratch_base = desc.scratch_offset + static_cast<uint64_t>(tile_id) * 32ull * static_cast<uint64_t>(S);
    const uint64_t tile_sum_base = (static_cast<uint64_t>(track_id) * static_cast<uint64_t>(n_tiles) + static_cast<uint64_t>(tile_id)) * 8ull;

    __shared__ float scratch_sum[(BLOCK_THREADS == 32u) ? 1u : 32u];
    __shared__ float4 red_buf4[(BLOCK_THREADS == 32u) ? 1u : 4u];

    const float inv_s = 1.0f / static_cast<float>(S);
    const float h_factor = static_cast<float>(S) / static_cast<float>(S - 1u);

    float f[MAX_K];
    #pragma unroll
    for (uint32_t k = 0u; k < MAX_K; ++k) {
        const uint32_t s = tid + k * BLOCK_THREADS;
        if (s >= S) break;
        f[k] = inv_s;
    }
    float prev_sum = 1.0f;

    // 1. Left halo forward warmup.
    for (uint32_t m = halo_left_start; m < core_start; ++m) {
        const float ps = recomb_prob[m];
        const float shift = ps * inv_s;
        const float scale = (1.0f - ps) / prev_sum;
        float f_sum = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < MAX_K; ++k) {
            const uint32_t s = tid + k * BLOCK_THREADS;
            if (s >= S) break;
            const bool mm = imp_cuda_read_mm(packed_mismatches, desc, m, s, M);
            const float em = mm ? error_prob : match_prob;
            const float nf = em * (scale * f[k] + shift);
            f[k] = nf;
            f_sum += nf;
        }
        prev_sum = imp_cuda_block_reduce_sum_f32<BLOCK_THREADS>(f_sum, red_buf4);
    }

    // 2. Core forward sweep saving <= 8 sub-block checkpoints (SUB_LEN = 32).
    for (uint32_t sub = 0u; sub < n_sub; ++sub) {
        const uint32_t sub_start = core_start + sub * 32u;
        const uint32_t sub_len = (core_end - sub_start < 32u) ? (core_end - sub_start) : 32u;
        const uint64_t ckpt_base = tile_ckpt_base + static_cast<uint64_t>(sub) * static_cast<uint64_t>(S);
        #pragma unroll
        for (uint32_t k = 0u; k < MAX_K; ++k) {
            const uint32_t s = tid + k * BLOCK_THREADS;
            if (s >= S) break;
            ckpt_fwd[ckpt_base + static_cast<uint64_t>(s)] = f[k];
        }
        if (tid == 0u) {
            ckpt_sum[tile_sum_base + static_cast<uint64_t>(sub)] = prev_sum;
        }
        if (sub + 1u < n_sub) {
            for (uint32_t local = 0u; local < sub_len; ++local) {
                const uint32_t m = sub_start + local;
                const float ps = recomb_prob[m];
                const float shift = ps * inv_s;
                const float scale = (1.0f - ps) / prev_sum;
                float f_sum = 0.0f;
                #pragma unroll
                for (uint32_t k = 0u; k < MAX_K; ++k) {
                    const uint32_t s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    const bool mm = imp_cuda_read_mm(packed_mismatches, desc, m, s, M);
                    const float em = mm ? error_prob : match_prob;
                    const float nf = em * (scale * f[k] + shift);
                    f[k] = nf;
                    f_sum += nf;
                }
                prev_sum = imp_cuda_block_reduce_sum_f32<BLOCK_THREADS>(f_sum, red_buf4);
            }
        }
    }
    if (BLOCK_THREADS > 32u) {
        __syncthreads();
    }

    // 3. Right halo backward warmup.
    float bwd[MAX_K];
    #pragma unroll
    for (uint32_t k = 0u; k < MAX_K; ++k) {
        const uint32_t s = tid + k * BLOCK_THREADS;
        if (s >= S) break;
        bwd[k] = 1.0f;
    }
    if (core_end < halo_right_end) {
        for (int m_i = static_cast<int>(halo_right_end) - 1; m_i >= static_cast<int>(core_end); --m_i) {
            const uint32_t m = static_cast<uint32_t>(m_i);
            const float ps = recomb_prob[m];
            const float shift = ps * inv_s;
            float b_sum = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < MAX_K; ++k) {
                const uint32_t s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                const bool mm = imp_cuda_read_mm(packed_mismatches, desc, m, s, M);
                const float em = mm ? error_prob : match_prob;
                const float bwd_em = bwd[k] * em;
                bwd[k] = bwd_em;
                b_sum += bwd_em;
            }
            const float total_bwd = imp_cuda_block_reduce_sum_f32<BLOCK_THREADS>(b_sum, red_buf4);
            const float b_scale = (1.0f - ps) / total_bwd;
            #pragma unroll
            for (uint32_t k = 0u; k < MAX_K; ++k) {
                const uint32_t s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                bwd[k] = b_scale * bwd[k] + shift;
            }
        }
    }

    // 4. Reverse sub-block forward-to-scratch + fused backward & Option-C statistics.
    double mismatch_acc = 0.0;
    double switch_dist_acc = 0.0;
    double switch_prob_acc = 0.0;
    float s_sum0 = 0.0f;

    for (int sub_i = static_cast<int>(n_sub) - 1; sub_i >= 0; --sub_i) {
        const uint32_t sub = static_cast<uint32_t>(sub_i);
        const uint32_t sub_start = core_start + sub * 32u;
        const uint32_t sub_len = (core_end - sub_start < 32u) ? (core_end - sub_start) : 32u;
        const uint64_t ckpt_base = tile_ckpt_base + static_cast<uint64_t>(sub) * static_cast<uint64_t>(S);
        #pragma unroll
        for (uint32_t k = 0u; k < MAX_K; ++k) {
            const uint32_t s = tid + k * BLOCK_THREADS;
            if (s >= S) break;
            f[k] = ckpt_fwd[ckpt_base + static_cast<uint64_t>(s)];
        }
        if (BLOCK_THREADS == 32u) {
            const float v = (tid == 0u)
                ? ckpt_sum[tile_sum_base + static_cast<uint64_t>(sub)]
                : 0.0f;
            prev_sum = __shfl_sync(0xffffffffu, v, 0);
        } else {
            prev_sum = ckpt_sum[tile_sum_base + static_cast<uint64_t>(sub)];
        }

        for (uint32_t local = 0u; local < sub_len; ++local) {
            const uint64_t sc_base = tile_scratch_base + static_cast<uint64_t>(local) * static_cast<uint64_t>(S);
            #pragma unroll
            for (uint32_t k = 0u; k < MAX_K; ++k) {
                const uint32_t s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                scratch_fwd[sc_base + static_cast<uint64_t>(s)] = f[k];
            }
            if (BLOCK_THREADS == 32u) {
                if (local == tid) {
                    s_sum0 = prev_sum;
                }
            } else if (tid == 0u) {
                scratch_sum[local] = prev_sum;
            }
            if (local + 1u < sub_len) {
                const uint32_t m = sub_start + local;
                const float ps = recomb_prob[m];
                const float shift = ps * inv_s;
                const float scale = (1.0f - ps) / prev_sum;
                float f_sum = 0.0f;
                #pragma unroll
                for (uint32_t k = 0u; k < MAX_K; ++k) {
                    const uint32_t s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    const bool mm = imp_cuda_read_mm(packed_mismatches, desc, m, s, M);
                    const float em = mm ? error_prob : match_prob;
                    const float nf = em * (scale * f[k] + shift);
                    f[k] = nf;
                    f_sum += nf;
                }
                prev_sum = imp_cuda_block_reduce_sum_f32<BLOCK_THREADS>(f_sum, red_buf4);
            }
        }
        if (BLOCK_THREADS > 32u) {
            __syncthreads();
        }

        for (int l = static_cast<int>(sub_len) - 1; l >= 0; --l) {
            const uint32_t ul = static_cast<uint32_t>(l);
            const uint32_t m = sub_start + ul;
            const float ps = recomb_prob[m];
            const float shift = ps * inv_s;
            const float old_sum = (BLOCK_THREADS == 32u)
                ? __shfl_sync(0xffffffffu, s_sum0, static_cast<int>(ul))
                : scratch_sum[ul];
            const float inv_old_sum = 1.0f / old_sum;
            const float scale = (1.0f - ps) * inv_old_sum;
            const uint64_t sc_base = tile_scratch_base + static_cast<uint64_t>(ul) * static_cast<uint64_t>(S);

            float sw_sum = 0.0f;
            float s_sum = 0.0f;
            float d_sum = 0.0f;
            float b_sum = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < MAX_K; ++k) {
                const uint32_t s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                const float old_f = scratch_fwd[sc_base + static_cast<uint64_t>(s)];
                const bool mm = imp_cuda_read_mm(packed_mismatches, desc, m, s, M);
                const float em = mm ? error_prob : match_prob;
                const float bw = bwd[k];
                const float bwd_em = bw * em;
                const float new_f = em * (scale * old_f + shift);
                const float prob = new_f * bw;
                const float ratio = old_f * inv_old_sum;
                const float one_minus_ratio = (ratio < 1.0f) ? (1.0f - ratio) : 0.0f;
                const float sw_num = bwd_em * shift * one_minus_ratio;
                bwd[k] = bwd_em;
                sw_sum += sw_num;
                s_sum += prob;
                if (mm) d_sum += prob;
                b_sum += bwd_em;
            }
            const float4 totals = imp_cuda_block_reduce_sum_f32x4<BLOCK_THREADS>(
                make_float4(sw_sum, s_sum, d_sum, b_sum),
                red_buf4
            );
            if (tid == 0u) {
                const float mismatch_prob = totals.z / totals.y;
                const float switch_prob = h_factor * (totals.x / totals.y);
                mismatch_acc += static_cast<double>(mismatch_prob);
                if (switch_prob > 0.0f) {
                    switch_dist_acc += static_cast<double>(genetic_dist_cm[m]);
                    switch_prob_acc += static_cast<double>(switch_prob);
                }
            }
            if (m > core_start) {
                const float b_scale = (1.0f - ps) / totals.w;
                #pragma unroll
                for (uint32_t k = 0u; k < MAX_K; ++k) {
                    const uint32_t s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    bwd[k] = b_scale * bwd[k] + shift;
                }
            }
        }
        if (BLOCK_THREADS > 32u) {
            __syncthreads();
        }
    }

    if (tid == 0u) {
        const uint64_t out_base = (static_cast<uint64_t>(track_id) * static_cast<uint64_t>(n_tiles) + static_cast<uint64_t>(tile_id)) * 3ull;
        out_tile_stats_f64[out_base + 0ull] = mismatch_acc;
        out_tile_stats_f64[out_base + 1ull] = switch_dist_acc;
        out_tile_stats_f64[out_base + 2ull] = switch_prob_acc;
    }
}

struct ImpPhaseBaumSampleDesc {
    uint64_t cluster_offset;
    uint64_t panel_chunk_offset;
    uint64_t target_chunk_offset;
    uint64_t beta_cache_offset;
    uint64_t out_event_offset;
    uint32_t cluster_count;
    uint32_t state_count;
    uint32_t event_count;
    uint32_t n_chunks;
    uint32_t flags;
    uint32_t _pad0;
};

struct ImpPhaseBaumClusterDesc {
    float switch_prob;
    float match_prob;
    float mismatch_prob;
    uint32_t marker_start;
    uint32_t marker_end;
    uint32_t event_slot;
    uint32_t kind;
    uint32_t _pad0;
};

struct ImpPhaseBaumEventOut {
    float v0;
    float v1;
    float v2;
    float v3;
    uint32_t swap_flag;
    uint32_t _pad0;
};

__device__ __forceinline__ float imp_cuda_pb_reduce_sum_f32(float v, float* red_buf) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    if (lane == 0u) {
        red_buf[warp] = v;
    }
    __syncthreads();
    float total = 0.0f;
    for (uint32_t w = 0u; w < 4u; ++w) {
        total += red_buf[w];
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ float2 imp_cuda_pb_reduce_sum_f32x2(float2 v, float2* red_buf) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        v.x += __shfl_down_sync(0xFFFFFFFFu, v.x, offset);
        v.y += __shfl_down_sync(0xFFFFFFFFu, v.y, offset);
    }
    if (lane == 0u) {
        red_buf[warp] = v;
    }
    __syncthreads();
    float2 total = make_float2(0.0f, 0.0f);
    for (uint32_t w = 0u; w < 4u; ++w) {
        total.x += red_buf[w].x;
        total.y += red_buf[w].y;
    }
    __syncthreads();
    return total;
}

template <uint32_t NUM_WARPS>
struct ImpCudaPbReduce4 {
    __device__ __forceinline__ static float4 sum(float4 v) {
        __shared__ float4 red_buf[NUM_WARPS];
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v.x += __shfl_down_sync(0xFFFFFFFFu, v.x, offset);
            v.y += __shfl_down_sync(0xFFFFFFFFu, v.y, offset);
            v.z += __shfl_down_sync(0xFFFFFFFFu, v.z, offset);
            v.w += __shfl_down_sync(0xFFFFFFFFu, v.w, offset);
        }
        if (lane == 0u) {
            red_buf[warp] = v;
        }
        __syncthreads();
        float4 total = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (uint32_t w = 0u; w < NUM_WARPS; ++w) {
            total.x += red_buf[w].x;
            total.y += red_buf[w].y;
            total.z += red_buf[w].z;
            total.w += red_buf[w].w;
        }
        __syncthreads();
        return total;
    }
};

template <>
struct ImpCudaPbReduce4<1u> {
    __device__ __forceinline__ static float4 sum(float4 v) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v.x += __shfl_xor_sync(0xFFFFFFFFu, v.x, offset);
            v.y += __shfl_xor_sync(0xFFFFFFFFu, v.y, offset);
            v.z += __shfl_xor_sync(0xFFFFFFFFu, v.z, offset);
            v.w += __shfl_xor_sync(0xFFFFFFFFu, v.w, offset);
        }
        return v;
    }
};

__device__ __forceinline__ bool imp_cuda_pb_hom_mismatch(
    const uint64_t* __restrict__ panel_chunks,
    const uint64_t* __restrict__ target_chunks,
    uint64_t panel_base,
    uint64_t target0_base,
    uint32_t S,
    uint32_t s,
    uint32_t start,
    uint32_t end
) {
    const uint32_t first_ch = start >> 6;
    const uint32_t last_ch = (end - 1u) >> 6;
    for (uint32_t ch = first_ch; ch <= last_ch; ++ch) {
        const uint32_t lo = (ch == first_ch) ? (start & 63u) : 0u;
        const uint32_t hi = (ch == last_ch) ? (((end - 1u) & 63u) + 1u) : 64u;
        const uint32_t cnt = hi - lo;
        const uint64_t mask = (cnt == 64u) ? ~0ull : (((1ull << cnt) - 1ull) << lo);
        const uint64_t d = panel_chunks[panel_base + static_cast<uint64_t>(ch) * static_cast<uint64_t>(S) + static_cast<uint64_t>(s)];
        const uint64_t t0 = target_chunks[target0_base + static_cast<uint64_t>(ch)];
        if (((d ^ t0) & mask) != 0ull) {
            return true;
        }
    }
    return false;
}

// Lightweight 1-track PhaseBaum (Homozygous + Missing) with direct 1-bit panel bitmap.
__global__ void imp_phase_baum_single_track_f32_kernel(
    const ImpPhaseBaumSampleDesc* __restrict__ samples,
    const ImpPhaseBaumClusterDesc* __restrict__ clusters,
    const uint64_t* __restrict__ panel_chunks,
    const uint64_t* __restrict__ target_chunks,
    const uint32_t* __restrict__ sample_indices,
    float* __restrict__ beta_cache,
    ImpPhaseBaumEventOut* __restrict__ out_events,
    uint32_t count,
    uint32_t index_offset
) {
    const uint32_t gid = blockIdx.x;
    if (gid >= count) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t sample_idx = sample_indices[index_offset + gid];
    const ImpPhaseBaumSampleDesc desc = samples[sample_idx];
    const uint32_t S = desc.state_count;
    const uint32_t C = desc.cluster_count;
    if (S < 2u || S > 1024u || C == 0u) return;
    const float inv_s = 1.0f / static_cast<float>(S);

    __shared__ float red_buf1[4];
    __shared__ float2 red_buf2[4];

    float b0[8];
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint32_t s = tid + k * 128u;
        if (s >= S) break;
        b0[k] = inv_s;
    }

    // 1. Exact single-track Backward pass.
    for (int ci = static_cast<int>(C) - 1; ci >= 0; --ci) {
        const uint32_t c = static_cast<uint32_t>(ci);
        const ImpPhaseBaumClusterDesc cl = clusters[desc.cluster_offset + static_cast<uint64_t>(c)];
        if (cl.event_slot != 0xFFFFFFFFu) {
            const uint64_t dst = desc.beta_cache_offset + static_cast<uint64_t>(cl.event_slot) * static_cast<uint64_t>(S);
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t s = tid + k * 128u;
                if (s >= S) break;
                beta_cache[dst + static_cast<uint64_t>(s)] = b0[k];
            }
        }
        if (c > 0u) {
            const float ps = cl.switch_prob;
            const float shift = ps * inv_s;
            const float match_p = cl.match_prob;
            const float mismatch_p = cl.mismatch_prob;
            float s0 = 0.0f;
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t s = tid + k * 128u;
                if (s >= S) break;
                float em = match_p;
                if (cl.kind == 0u) {
                    bool mm = imp_cuda_pb_hom_mismatch(
                        panel_chunks, target_chunks, desc.panel_chunk_offset,
                        desc.target_chunk_offset, S, s, cl.marker_start, cl.marker_end);
                    em = mm ? mismatch_p : match_p;
                }
                b0[k] *= em;
                s0 += b0[k];
            }
            const float sum0 = imp_cuda_pb_reduce_sum_f32(s0, red_buf1);
            const float sc0 = (1.0f - ps) / sum0;
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t s = tid + k * 128u;
                if (s >= S) break;
                b0[k] = sc0 * b0[k] + shift;
            }
        }
    }
    __syncthreads();

    // 2. Exact single-track Forward pass (reuse b0 registers as a0).
    for (uint32_t k = 0u; k < 8u; ++k) {
        uint32_t s = tid + k * 128u;
        if (s >= S) break;
        b0[k] = inv_s;
    }
    float fsum0 = 1.0f;
    for (uint32_t c = 0u; c < C; ++c) {
        const ImpPhaseBaumClusterDesc cl = clusters[desc.cluster_offset + static_cast<uint64_t>(c)];
        const float ps = cl.switch_prob;
        const float shift = ps * inv_s;
        const float match_p = cl.match_prob;
        const float mismatch_p = cl.mismatch_prob;
        const float sc0 = (1.0f - ps) / fsum0;
        float s0 = 0.0f;
        for (uint32_t k = 0u; k < 8u; ++k) {
            uint32_t s = tid + k * 128u;
            if (s >= S) break;
            float em = match_p;
            if (cl.kind == 0u) {
                bool mm = imp_cuda_pb_hom_mismatch(
                    panel_chunks, target_chunks, desc.panel_chunk_offset,
                    desc.target_chunk_offset, S, s, cl.marker_start, cl.marker_end);
                em = mm ? mismatch_p : match_p;
            }
            float v = em * (sc0 * b0[k] + shift);
            b0[k] = v;
            s0 += v;
        }
        fsum0 = imp_cuda_pb_reduce_sum_f32(s0, red_buf1);

        if (cl.kind == 4u && cl.event_slot != 0xFFFFFFFFu) {
            const uint64_t b_base = desc.beta_cache_offset + static_cast<uint64_t>(cl.event_slot) * static_cast<uint64_t>(S);
            const uint32_t ch = cl.marker_start >> 6;
            const uint32_t bit = cl.marker_start & 63u;
            const uint64_t row_base = desc.panel_chunk_offset + static_cast<uint64_t>(ch) * static_cast<uint64_t>(S);
            float p0 = 0.0f, p1 = 0.0f;
            for (uint32_t k = 0u; k < 8u; ++k) {
                uint32_t s = tid + k * 128u;
                if (s >= S) break;
                float m0 = b0[k] * beta_cache[b_base + static_cast<uint64_t>(s)];
                if (m0 > 0.0f && isfinite(m0)) {
                    uint32_t da = static_cast<uint32_t>((panel_chunks[row_base + static_cast<uint64_t>(s)] >> bit) & 1ull);
                    if (da == 0u) p0 += m0;
                    else p1 += m0;
                }
            }
            const float2 tot = imp_cuda_pb_reduce_sum_f32x2(make_float2(p0, p1), red_buf2);
            if (tid == 0u) {
                ImpPhaseBaumEventOut ev;
                ev.v0 = tot.x;
                ev.v1 = tot.y;
                ev.v2 = tot.x;
                ev.v3 = tot.y;
                ev.swap_flag = 0u;
                ev._pad0 = 0u;
                out_events[desc.out_event_offset + static_cast<uint64_t>(cl.event_slot)] = ev;
            }
        }
    }
}

// Exact 3-track event-coded PhaseBaum with direct 1-bit panel bitmap and (BLOCK_THREADS, MAX_K) specialization.
template <uint32_t BLOCK_THREADS, uint32_t MAX_K>
__global__ void imp_phase_baum_three_track_f32_kernel(
    const ImpPhaseBaumSampleDesc* __restrict__ samples,
    const ImpPhaseBaumClusterDesc* __restrict__ clusters,
    const uint64_t* __restrict__ panel_chunks,
    const uint64_t* __restrict__ target_chunks,
    const uint32_t* __restrict__ sample_indices,
    float* __restrict__ beta_cache,
    ImpPhaseBaumEventOut* __restrict__ out_events,
    uint32_t count,
    uint32_t index_offset
) {
    const uint32_t gid = blockIdx.x;
    if (gid >= count) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t sample_idx = sample_indices[index_offset + gid];
    const ImpPhaseBaumSampleDesc desc = samples[sample_idx];
    const uint32_t S = desc.state_count;
    const uint32_t C = desc.cluster_count;
    if (S < 2u || S > MAX_K * BLOCK_THREADS || C == 0u) return;
    const float inv_s = 1.0f / static_cast<float>(S);
    const uint64_t target0_base = desc.target_chunk_offset;
    const uint64_t target1_base = desc.target_chunk_offset + static_cast<uint64_t>(desc.n_chunks);

    float b0[MAX_K];
    float b1[MAX_K];
    float b2[MAX_K];
    for (uint32_t k = 0u; k < MAX_K; ++k) {
        uint32_t s = tid + k * BLOCK_THREADS;
        if (s >= S) break;
        b0[k] = inv_s;
        b1[k] = inv_s;
        b2[k] = inv_s;
    }

    // 1. Exact 3-track Backward pass (in-place b0/b1/b2, zero ev0/ev1/ev2 register bloat).
    for (int ci = static_cast<int>(C) - 1; ci >= 0; --ci) {
        const uint32_t c = static_cast<uint32_t>(ci);
        const ImpPhaseBaumClusterDesc cl = clusters[desc.cluster_offset + static_cast<uint64_t>(c)];
        const uint32_t kind = cl.kind;
        const bool is_unphased = (kind == 2u);
        const bool next_is_unphased =
            (c + 1u < C) && (clusters[desc.cluster_offset + static_cast<uint64_t>(c + 1u)].kind == 2u);
        const float ps = cl.switch_prob;
        const float shift = ps * inv_s;
        const float match_p = cl.match_prob;
        const float mismatch_p = cl.mismatch_prob;

        if (is_unphased) {
            const uint32_t ch = cl.marker_start >> 6;
            const uint32_t bit = cl.marker_start & 63u;
            const uint64_t row_base = desc.panel_chunk_offset + static_cast<uint64_t>(ch) * static_cast<uint64_t>(S);
            const uint32_t a0_t = static_cast<uint32_t>((target_chunks[target0_base + static_cast<uint64_t>(ch)] >> bit) & 1ull);
            const uint32_t a1_t = static_cast<uint32_t>((target_chunks[target1_base + static_cast<uint64_t>(ch)] >> bit) & 1ull);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
            for (uint32_t k = 0u; k < MAX_K; ++k) {
                uint32_t s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                float in0 = b0[k];
                float in1 = next_is_unphased ? in0 : b1[k];
                float in2 = next_is_unphased ? in0 : b2[k];
                uint32_t da = static_cast<uint32_t>((panel_chunks[row_base + static_cast<uint64_t>(s)] >> bit) & 1ull);
                float em1 = (da == a0_t) ? match_p : mismatch_p;
                float em2 = (da == a1_t) ? match_p : mismatch_p;
                b0[k] = in0 * match_p;
                b1[k] = in1 * em1;
                b2[k] = in2 * em2;
                s0 += b0[k];
                s1 += b1[k];
                s2 += b2[k];
            }
            const float4 sums = ImpCudaPbReduce4<BLOCK_THREADS / 32u>::sum(make_float4(s0, s1, s2, 0.0f));
            const float sc0 = (1.0f - ps) / sums.x;
            const float sc1 = (1.0f - ps) / sums.y;
            const float sc2 = (1.0f - ps) / sums.z;
            const uint64_t dst = desc.beta_cache_offset + static_cast<uint64_t>(cl.event_slot) * 2ull * static_cast<uint64_t>(S);
            for (uint32_t k = 0u; k < MAX_K; ++k) {
                uint32_t s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                b0[k] = sc0 * b0[k] + shift;
                b1[k] = sc1 * b1[k] + shift;
                b2[k] = sc2 * b2[k] + shift;
                if (cl.event_slot != 0xFFFFFFFFu) {
                    beta_cache[dst + static_cast<uint64_t>(s)] = b1[k];
                    beta_cache[dst + static_cast<uint64_t>(S) + static_cast<uint64_t>(s)] = b2[k];
                }
            }
        } else {
            if (cl.event_slot != 0xFFFFFFFFu) {
                const uint64_t dst = desc.beta_cache_offset + static_cast<uint64_t>(cl.event_slot) * 2ull * static_cast<uint64_t>(S);
                for (uint32_t k = 0u; k < MAX_K; ++k) {
                    uint32_t s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    beta_cache[dst + static_cast<uint64_t>(s)] = b1[k];
                    beta_cache[dst + static_cast<uint64_t>(S) + static_cast<uint64_t>(s)] = b2[k];
                }
            }
            if (next_is_unphased) {
                for (uint32_t k = 0u; k < MAX_K; ++k) {
                    uint32_t s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    b1[k] = b0[k];
                    b2[k] = b0[k];
                }
            }
            if (c > 0u) {
                const uint32_t ch = cl.marker_start >> 6;
                const uint32_t bit = cl.marker_start & 63u;
                const uint64_t row_base = desc.panel_chunk_offset + static_cast<uint64_t>(ch) * static_cast<uint64_t>(S);
                const uint32_t a0_t = (kind == 1u) ? static_cast<uint32_t>((target_chunks[target0_base + static_cast<uint64_t>(ch)] >> bit) & 1ull) : 0u;
                const uint32_t a1_t = (kind == 1u) ? static_cast<uint32_t>((target_chunks[target1_base + static_cast<uint64_t>(ch)] >> bit) & 1ull) : 0u;
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                for (uint32_t k = 0u; k < MAX_K; ++k) {
                    uint32_t s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    float em0 = match_p;
                    float em1 = match_p;
                    float em2 = match_p;
                    if (kind == 0u) {
                        bool mm = imp_cuda_pb_hom_mismatch(
                            panel_chunks, target_chunks, desc.panel_chunk_offset,
                            target0_base, S, s, cl.marker_start, cl.marker_end);
                        float em = mm ? mismatch_p : match_p;
                        em0 = em;
                        em1 = em;
                        em2 = em;
                    } else if (kind == 1u) {
                        uint32_t da = static_cast<uint32_t>((panel_chunks[row_base + static_cast<uint64_t>(s)] >> bit) & 1ull);
                        em1 = (da == a0_t) ? match_p : mismatch_p;
                        em2 = (da == a1_t) ? match_p : mismatch_p;
                    }
                    b0[k] *= em0;
                    b1[k] *= em1;
                    b2[k] *= em2;
                    s0 += b0[k];
                    s1 += b1[k];
                    s2 += b2[k];
                }
                const float4 sums = ImpCudaPbReduce4<BLOCK_THREADS / 32u>::sum(make_float4(s0, s1, s2, 0.0f));
                const float sc0 = (1.0f - ps) / sums.x;
                const float sc1 = (1.0f - ps) / sums.y;
                const float sc2 = (1.0f - ps) / sums.z;
                for (uint32_t k = 0u; k < MAX_K; ++k) {
                    uint32_t s = tid + k * BLOCK_THREADS;
                    if (s >= S) break;
                    b0[k] = sc0 * b0[k] + shift;
                    b1[k] = sc1 * b1[k] + shift;
                    b2[k] = sc2 * b2[k] + shift;
                }
            }
        }
    }
    if (BLOCK_THREADS > 32u) {
        __syncthreads();
    }

    // 2. Exact 3-track Forward pass (reuse b0/b1/b2 registers as a0/a1/a2).
    for (uint32_t k = 0u; k < MAX_K; ++k) {
        uint32_t s = tid + k * BLOCK_THREADS;
        if (s >= S) break;
        b0[k] = inv_s;
        b1[k] = inv_s;
        b2[k] = inv_s;
    }
    float fsum0 = 1.0f;
    float fsum1 = 1.0f;
    float fsum2 = 1.0f;
    bool swap_haps = false;

    for (uint32_t c = 0u; c < C; ++c) {
        const ImpPhaseBaumClusterDesc cl = clusters[desc.cluster_offset + static_cast<uint64_t>(c)];
        const uint32_t kind = cl.kind;
        const float ps = cl.switch_prob;
        const float shift = ps * inv_s;
        const float match_p = cl.match_prob;
        const float mismatch_p = cl.mismatch_prob;

        if (kind == 2u && cl.event_slot != 0xFFFFFFFFu) {
            const uint64_t b_base = desc.beta_cache_offset + static_cast<uint64_t>(cl.event_slot) * 2ull * static_cast<uint64_t>(S);
            float f0b0 = 0.0f, f0b1 = 0.0f, f1b0 = 0.0f, f1b1 = 0.0f;
            for (uint32_t k = 0u; k < MAX_K; ++k) {
                uint32_t s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                float bt0 = beta_cache[b_base + static_cast<uint64_t>(s)];
                float bt1 = beta_cache[b_base + static_cast<uint64_t>(S) + static_cast<uint64_t>(s)];
                f0b0 += b1[k] * bt0;
                f0b1 += b1[k] * bt1;
                f1b0 += b2[k] * bt0;
                f1b1 += b2[k] * bt1;
            }
            const float4 dots = ImpCudaPbReduce4<BLOCK_THREADS / 32u>::sum(make_float4(f0b0, f0b1, f1b0, f1b1));
            const float no_swap = dots.x * dots.w;
            const float swap_val = dots.y * dots.z;
            swap_haps = (swap_val > no_swap);
            if (tid == 0u) {
                ImpPhaseBaumEventOut ev;
                ev.v0 = no_swap;
                ev.v1 = swap_val;
                ev.v2 = 0.0f;
                ev.v3 = 0.0f;
                ev.swap_flag = swap_haps ? 1u : 0u;
                ev._pad0 = 0u;
                out_events[desc.out_event_offset + static_cast<uint64_t>(cl.event_slot)] = ev;
            }
            for (uint32_t k = 0u; k < MAX_K; ++k) {
                uint32_t s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                b1[k] = b0[k];
                b2[k] = b0[k];
            }
            fsum1 = fsum0;
            fsum2 = fsum0;
        }

        const float sc0 = (1.0f - ps) / fsum0;
        const float sc1 = (1.0f - ps) / fsum1;
        const float sc2 = (1.0f - ps) / fsum2;
        const uint32_t ch = cl.marker_start >> 6;
        const uint32_t bit = cl.marker_start & 63u;
        const uint64_t row_base = desc.panel_chunk_offset + static_cast<uint64_t>(ch) * static_cast<uint64_t>(S);
        const uint32_t raw_a0 = (kind == 1u || kind == 2u) ? static_cast<uint32_t>((target_chunks[target0_base + static_cast<uint64_t>(ch)] >> bit) & 1ull) : 0u;
        const uint32_t raw_a1 = (kind == 1u || kind == 2u) ? static_cast<uint32_t>((target_chunks[target1_base + static_cast<uint64_t>(ch)] >> bit) & 1ull) : 0u;
        const uint32_t a0_t = swap_haps ? raw_a1 : raw_a0;
        const uint32_t a1_t = swap_haps ? raw_a0 : raw_a1;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
        for (uint32_t k = 0u; k < MAX_K; ++k) {
            uint32_t s = tid + k * BLOCK_THREADS;
            if (s >= S) break;
            float em0 = match_p;
            float em1 = match_p;
            float em2 = match_p;
            if (kind == 0u) {
                bool mm = imp_cuda_pb_hom_mismatch(
                    panel_chunks, target_chunks, desc.panel_chunk_offset,
                    target0_base, S, s, cl.marker_start, cl.marker_end);
                float em = mm ? mismatch_p : match_p;
                em0 = em;
                em1 = em;
                em2 = em;
            } else if (kind == 1u || kind == 2u) {
                uint32_t da = static_cast<uint32_t>((panel_chunks[row_base + static_cast<uint64_t>(s)] >> bit) & 1ull);
                em1 = (da == a0_t) ? match_p : mismatch_p;
                em2 = (da == a1_t) ? match_p : mismatch_p;
            }
            b0[k] = em0 * (sc0 * b0[k] + shift);
            b1[k] = em1 * (sc1 * b1[k] + shift);
            b2[k] = em2 * (sc2 * b2[k] + shift);
            s0 += b0[k];
            s1 += b1[k];
            s2 += b2[k];
        }
        const float4 sums = ImpCudaPbReduce4<BLOCK_THREADS / 32u>::sum(make_float4(s0, s1, s2, 0.0f));
        fsum0 = sums.x;
        fsum1 = sums.y;
        fsum2 = sums.z;

        if ((kind == 3u || kind == 4u) && cl.event_slot != 0xFFFFFFFFu) {
            const uint64_t b_base = desc.beta_cache_offset + static_cast<uint64_t>(cl.event_slot) * 2ull * static_cast<uint64_t>(S);
            float p0_0 = 0.0f, p0_1 = 0.0f, p1_0 = 0.0f, p1_1 = 0.0f;
            for (uint32_t k = 0u; k < MAX_K; ++k) {
                uint32_t s = tid + k * BLOCK_THREADS;
                if (s >= S) break;
                float bt0 = beta_cache[b_base + static_cast<uint64_t>(s)];
                float bt1 = beta_cache[b_base + static_cast<uint64_t>(S) + static_cast<uint64_t>(s)];
                float b_for_0 = swap_haps ? bt1 : bt0;
                float b_for_1 = swap_haps ? bt0 : bt1;
                float m0 = b1[k] * b_for_0;
                float m1 = b2[k] * b_for_1;
                uint32_t da = static_cast<uint32_t>((panel_chunks[row_base + static_cast<uint64_t>(s)] >> bit) & 1ull);
                if (da == 0u) {
                    if (m0 > 0.0f && isfinite(m0)) p0_0 += m0;
                    if (m1 > 0.0f && isfinite(m1)) p1_0 += m1;
                } else {
                    if (m0 > 0.0f && isfinite(m0)) p0_1 += m0;
                    if (m1 > 0.0f && isfinite(m1)) p1_1 += m1;
                }
            }
            const float4 probs = ImpCudaPbReduce4<BLOCK_THREADS / 32u>::sum(make_float4(p0_0, p0_1, p1_0, p1_1));
            if (tid == 0u) {
                ImpPhaseBaumEventOut ev;
                ev.v0 = probs.x;
                ev.v1 = probs.y;
                ev.v2 = probs.z;
                ev.v3 = probs.w;
                ev.swap_flag = swap_haps ? 1u : 0u;
                ev._pad0 = 0u;
                out_events[desc.out_event_offset + static_cast<uint64_t>(cl.event_slot)] = ev;
            }
        }
    }
}

struct ImpImputeClusterDesc {
    uint32_t first_union_marker;
    uint32_t last_union_marker;
    float switch_prob;
    float match_prob;
    float mismatch_prob;
    uint32_t member_offset;
    uint32_t member_count;
    uint32_t _pad0;
};

struct ImpImputeDonorSeg {
    uint32_t end_marker;
    uint32_t donor_haplotype;
};

struct ImpImputeHapDesc {
    uint64_t seg_state_offset;
    uint64_t query_code_offset;
    uint64_t out_post_offset;
    uint32_t state_count;
    uint32_t _pad0;
};

__device__ __forceinline__ float imp_cuda_imp_reduce_sum_f32(float v, float* red_buf) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    if (lane == 0u) {
        red_buf[warp] = v;
    }
    __syncthreads();
    float total = 0.0f;
    for (uint32_t w = 0u; w < 8u; ++w) {
        total += red_buf[w];
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ float2 imp_cuda_imp_reduce_sum_f32x2(float2 v, float2* red_buf) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        v.x += __shfl_down_sync(0xFFFFFFFFu, v.x, offset);
        v.y += __shfl_down_sync(0xFFFFFFFFu, v.y, offset);
    }
    if (lane == 0u) {
        red_buf[warp] = v;
    }
    __syncthreads();
    float2 total = make_float2(0.0f, 0.0f);
    for (uint32_t w = 0u; w < 8u; ++w) {
        total.x += red_buf[w].x;
        total.y += red_buf[w].y;
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ ImpImputeDonorSeg imp_cuda_imp_lookup_seg(
    const ImpImputeDonorSeg* __restrict__ donor_segs,
    uint32_t sb,
    uint32_t se,
    uint32_t marker
) {
    uint32_t lo = sb;
    uint32_t hi = se;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (donor_segs[mid].end_marker <= marker) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo >= se) lo = se - 1u;
    return donor_segs[lo];
}

__device__ __forceinline__ bool imp_cuda_imp_eval_mismatch(
    const ImpImputeClusterDesc& cl,
    uint32_t c,
    uint32_t q_bits,
    uint32_t q_known,
    const uint32_t* __restrict__ cluster_codes,
    const uint32_t* __restrict__ cluster_members,
    const uint64_t* __restrict__ ref_bits,
    const ImpImputeDonorSeg* __restrict__ donor_segs,
    uint32_t n_ref_haps,
    uint32_t ref_words,
    uint32_t& cur,
    uint32_t seg_end_idx
) {
    if (q_known == 0u) {
        return false;
    }
    while (cur + 1u < seg_end_idx && donor_segs[cur].end_marker <= cl.first_union_marker) {
        cur += 1u;
    }
    const ImpImputeDonorSeg seg = donor_segs[cur];
    if (seg.end_marker > cl.last_union_marker) {
        const uint32_t d_code = cluster_codes[static_cast<uint64_t>(c) * static_cast<uint64_t>(n_ref_haps) + static_cast<uint64_t>(seg.donor_haplotype)];
        const uint32_t d_bits = d_code & 0xFFFFu;
        const uint32_t d_known = d_code >> 16;
        return ((d_bits ^ q_bits) & d_known & q_known) != 0u;
    }
    uint32_t t_cur = cur;
    for (uint32_t mi = 0u; mi < cl.member_count; ++mi) {
        if (((q_known >> mi) & 1u) == 0u) continue;
        const uint32_t um = cluster_members[cl.member_offset + mi];
        while (t_cur + 1u < seg_end_idx && donor_segs[t_cur].end_marker <= um) {
            t_cur += 1u;
        }
        const uint32_t donor = donor_segs[t_cur].donor_haplotype;
        const uint32_t d_allele = static_cast<uint32_t>((ref_bits[static_cast<uint64_t>(um) * static_cast<uint64_t>(ref_words) + static_cast<uint64_t>(donor >> 6)] >> (donor & 63u)) & 1ull);
        const uint32_t q_allele = (q_bits >> mi) & 1u;
        if (d_allele != q_allele) {
            return true;
        }
    }
    return false;
}

__device__ __forceinline__ void imp_cuda_imp_project_range(
    uint32_t tid,
    uint32_t range_start,
    uint32_t range_end,
    bool use_interp,
    uint32_t n_act,
    const ImpImputeHapDesc& desc,
    const uint16_t* sh_act_state,
    const float* sh_act_wl,
    const float* sh_act_wr,
    uint32_t* sh_act_donor,
    uint32_t* sh_min_seg_end,
    const uint32_t* __restrict__ seg_state_offsets,
    const ImpImputeDonorSeg* __restrict__ donor_segs,
    const uint64_t* __restrict__ ref_bits,
    const uint32_t* __restrict__ union_to_out,
    const float* __restrict__ union_alpha,
    float* __restrict__ out_posteriors,
    uint32_t ref_words
) {
    if (range_start >= range_end || n_act == 0u) {
        return;
    }
    if (tid == 0u) {
        *sh_min_seg_end = 0xFFFFFFFFu;
    }
    __syncthreads();
    uint32_t local_min = 0xFFFFFFFFu;
    for (uint32_t a = tid; a < n_act; a += 256u) {
        const uint32_t s = static_cast<uint32_t>(sh_act_state[a]);
        const uint32_t sb = seg_state_offsets[desc.seg_state_offset + static_cast<uint64_t>(s)];
        const uint32_t se = seg_state_offsets[desc.seg_state_offset + static_cast<uint64_t>(s) + 1ull];
        const ImpImputeDonorSeg seg = imp_cuda_imp_lookup_seg(donor_segs, sb, se, range_start);
        sh_act_donor[a] = seg.donor_haplotype;
        if (seg.end_marker < local_min) {
            local_min = seg.end_marker;
        }
    }
    atomicMin(sh_min_seg_end, local_min);
    __syncthreads();
    const uint32_t fast_end = *sh_min_seg_end;

    for (uint32_t m = range_start + tid; m < range_end; m += 256u) {
        const uint32_t out_idx = union_to_out[m];
        if (out_idx == 0xFFFFFFFFu) {
            continue;
        }
        const uint64_t row_base = static_cast<uint64_t>(m) * static_cast<uint64_t>(ref_words);
        const float alpha = use_interp ? union_alpha[m] : 0.0f;
        const float one_m_alpha = 1.0f - alpha;
        float tot_w = 0.0f;
        float alt_w = 0.0f;
        if (m < fast_end) {
            for (uint32_t a = 0u; a < n_act; ++a) {
                const float w = use_interp ? (one_m_alpha * sh_act_wl[a] + alpha * sh_act_wr[a]) : sh_act_wl[a];
                tot_w += w;
                const uint32_t d = sh_act_donor[a];
                if ((ref_bits[row_base + static_cast<uint64_t>(d >> 6)] >> (d & 63u)) & 1ull) {
                    alt_w += w;
                }
            }
        } else {
            for (uint32_t a = 0u; a < n_act; ++a) {
                const float w = use_interp ? (one_m_alpha * sh_act_wl[a] + alpha * sh_act_wr[a]) : sh_act_wl[a];
                tot_w += w;
                const uint32_t s = static_cast<uint32_t>(sh_act_state[a]);
                const uint32_t sb = seg_state_offsets[desc.seg_state_offset + static_cast<uint64_t>(s)];
                const uint32_t se = seg_state_offsets[desc.seg_state_offset + static_cast<uint64_t>(s) + 1ull];
                const uint32_t d = imp_cuda_imp_lookup_seg(donor_segs, sb, se, m).donor_haplotype;
                if ((ref_bits[row_base + static_cast<uint64_t>(d >> 6)] >> (d & 63u)) & 1ull) {
                    alt_w += w;
                }
            }
        }
        float p = (tot_w > 1.17549435e-38f) ? fminf(fmaxf(alt_w / tot_w, 0.0f), 1.0f) : 0.0f;
        out_posteriors[desc.out_post_offset + static_cast<uint64_t>(out_idx)] = p;
    }
    __syncthreads();
}

// Phase B3: Fused Cluster-Code + Checkpointed Forward-Backward + Beagle Active-State Pruning +
// 1-Bit Linear Interpolation Projection kernel (256 threads/block, S <= 2048, CKPT_STRIDE = 16).
__global__ void imp_impute_fused_f32_kernel(
    const ImpImputeHapDesc* __restrict__ haps,
    const ImpImputeClusterDesc* __restrict__ clusters,
    const uint32_t* __restrict__ cluster_codes,
    const uint32_t* __restrict__ cluster_members,
    const uint64_t* __restrict__ ref_bits,
    const uint32_t* __restrict__ union_to_out,
    const float* __restrict__ union_alpha,
    const uint32_t* __restrict__ seg_state_offsets,
    const ImpImputeDonorSeg* __restrict__ donor_segs,
    const uint32_t* __restrict__ query_codes,
    float* __restrict__ ckpt_fwd,
    float* __restrict__ tile_fwd,
    float* __restrict__ out_posteriors,
    uint32_t n_clusters,
    uint32_t n_union_markers,
    uint32_t n_ref_haps,
    uint32_t ref_words,
    uint32_t n_ckpts,
    uint32_t max_states
) {
    const uint32_t hap_idx = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const ImpImputeHapDesc desc = haps[hap_idx];
    const uint32_t S = desc.state_count;
    if (S == 0u || S > 2048u || n_clusters == 0u) return;

    __shared__ float red_buf1[8];
    __shared__ float2 red_buf2[8];
    __shared__ float sh_act_wl[2048];
    __shared__ float sh_act_wr[2048];
    __shared__ uint32_t sh_act_donor[2048];
    __shared__ uint16_t sh_act_state[2048];
    __shared__ uint32_t sh_n_act;
    __shared__ uint32_t sh_min_seg_end;

    const float inv_S = 1.0f / static_cast<float>(S);
    const float state_threshold = fminf(0.005f, 0.9999f * inv_S);
    const uint64_t ckpt_base = static_cast<uint64_t>(hap_idx) * static_cast<uint64_t>(n_ckpts) * static_cast<uint64_t>(max_states);
    const uint64_t tile_base = static_cast<uint64_t>(hap_idx) * 16ull * static_cast<uint64_t>(max_states);

    float fwd[8];
    uint32_t seg_cur[8];
    uint32_t seg_end_arr[8];
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t s = tid + k * 256u;
        if (s < S) {
            fwd[k] = inv_S;
            seg_cur[k] = seg_state_offsets[desc.seg_state_offset + static_cast<uint64_t>(s)];
            seg_end_arr[k] = seg_state_offsets[desc.seg_state_offset + static_cast<uint64_t>(s) + 1ull];
        } else {
            fwd[k] = 0.0f;
            seg_cur[k] = 0u;
            seg_end_arr[k] = 0u;
        }
    }

    // Pass 1: Forward sweep saving checkpoints every 16 clusters.
    float prev_sum = 1.0f;
    for (uint32_t c = 0u; c < n_clusters; ++c) {
        if ((c & 15u) == 0u) {
            const uint64_t cb = ckpt_base + static_cast<uint64_t>(c >> 4) * static_cast<uint64_t>(max_states);
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t s = tid + k * 256u;
                if (s >= S) break;
                ckpt_fwd[cb + static_cast<uint64_t>(s)] = fwd[k];
            }
        }
        const ImpImputeClusterDesc cl = clusters[c];
        const uint32_t q_code = query_codes[desc.query_code_offset + static_cast<uint64_t>(c)];
        const uint32_t q_bits = q_code & 0xFFFFu;
        const uint32_t q_known = q_code >> 16;
        const float sw = (c == 0u || S <= 1u) ? 0.0f : cl.switch_prob;
        const float sc = 1.0f - sw;
        const float shift = sw * prev_sum * inv_S;
        float fsum_local = 0.0f;
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t s = tid + k * 256u;
            if (s >= S) break;
            float em = 1.0f;
            if (q_known != 0u) {
                const bool mm = imp_cuda_imp_eval_mismatch(
                    cl, c, q_bits, q_known, cluster_codes, cluster_members, ref_bits,
                    donor_segs, n_ref_haps, ref_words, seg_cur[k], seg_end_arr[k]);
                em = mm ? cl.mismatch_prob : cl.match_prob;
            }
            const float v = em * (sc * fwd[k] + shift);
            fwd[k] = v;
            fsum_local += v;
        }
        const float fsum = imp_cuda_imp_reduce_sum_f32(fsum_local, red_buf1);
        if (fsum > 1.17549435e-38f) {
            const float inv_f = 1.0f / fsum;
            for (uint32_t k = 0u; k < 8u; ++k) {
                if (tid + k * 256u >= S) break;
                fwd[k] *= inv_f;
            }
            prev_sum = 1.0f;
        } else {
            for (uint32_t k = 0u; k < 8u; ++k) {
                if (tid + k * 256u >= S) break;
                fwd[k] = inv_S;
            }
            prev_sum = 1.0f;
        }
    }

    // Pass 2: Checkpointed Backward sweep + fused active-state pruning + 1-bit linear projection.
    float bwd[8];
    float right_post[8];
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t s = tid + k * 256u;
        bwd[k] = (s < S) ? 1.0f : 0.0f;
        right_post[k] = 0.0f;
    }
    bool has_right = false;
    uint32_t right_first_union_marker = n_union_markers;

    for (int32_t b = static_cast<int32_t>(n_ckpts) - 1; b >= 0; --b) {
        const uint32_t c_start = static_cast<uint32_t>(b) << 4;
        const uint32_t block_len = min(16u, n_clusters - c_start);
        const uint64_t cb = ckpt_base + static_cast<uint64_t>(b) * static_cast<uint64_t>(max_states);
        const uint32_t first_block_marker = clusters[c_start].first_union_marker;

        // Re-initialize forward state and segment cursors at checkpoint `b`.
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t s = tid + k * 256u;
            if (s >= S) break;
            fwd[k] = ckpt_fwd[cb + static_cast<uint64_t>(s)];
            const uint32_t sb = seg_state_offsets[desc.seg_state_offset + static_cast<uint64_t>(s)];
            const uint32_t se = seg_end_arr[k];
            uint32_t lo = sb, hi = se;
            while (lo < hi) {
                uint32_t mid = lo + ((hi - lo) >> 1);
                if (donor_segs[mid].end_marker <= first_block_marker) lo = mid + 1u;
                else hi = mid;
            }
            seg_cur[k] = (lo < se) ? lo : (se - 1u);
        }

        // Recompute <= 16 forward steps into L2-resident tile_fwd and per-thread local_mm[16].
        uint8_t local_mm[16];
        float psum_tile = 1.0f;
        for (uint32_t lc = 0u; lc < block_len; ++lc) {
            const uint32_t c = c_start + lc;
            const ImpImputeClusterDesc cl = clusters[c];
            const uint32_t q_code = query_codes[desc.query_code_offset + static_cast<uint64_t>(c)];
            const uint32_t q_bits = q_code & 0xFFFFu;
            const uint32_t q_known = q_code >> 16;
            const float sw = (c == 0u || S <= 1u) ? 0.0f : cl.switch_prob;
            const float sc = 1.0f - sw;
            const float shift = sw * psum_tile * inv_S;
            uint8_t mm_mask = 0u;
            float fsum_local = 0.0f;
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t s = tid + k * 256u;
                if (s >= S) break;
                float em = 1.0f;
                if (q_known != 0u) {
                    const bool mm = imp_cuda_imp_eval_mismatch(
                        cl, c, q_bits, q_known, cluster_codes, cluster_members, ref_bits,
                        donor_segs, n_ref_haps, ref_words, seg_cur[k], seg_end_arr[k]);
                    if (mm) mm_mask |= static_cast<uint8_t>(1u << k);
                    em = mm ? cl.mismatch_prob : cl.match_prob;
                }
                const float v = em * (sc * fwd[k] + shift);
                fwd[k] = v;
                fsum_local += v;
            }
            local_mm[lc] = mm_mask;
            const float fsum = imp_cuda_imp_reduce_sum_f32(fsum_local, red_buf1);
            const uint64_t tb = tile_base + static_cast<uint64_t>(lc) * static_cast<uint64_t>(max_states);
            if (fsum > 1.17549435e-38f) {
                const float inv_f = 1.0f / fsum;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t s = tid + k * 256u;
                    if (s >= S) break;
                    fwd[k] *= inv_f;
                    tile_fwd[tb + static_cast<uint64_t>(s)] = fwd[k];
                }
            } else {
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t s = tid + k * 256u;
                    if (s >= S) break;
                    fwd[k] = inv_S;
                    tile_fwd[tb + static_cast<uint64_t>(s)] = inv_S;
                }
            }
            psum_tile = 1.0f;
        }

        // Sweep backward across the <= 16 clusters in this block.
        for (int32_t lc = static_cast<int32_t>(block_len) - 1; lc >= 0; --lc) {
            const uint32_t c = c_start + static_cast<uint32_t>(lc);
            const ImpImputeClusterDesc cl = clusters[c];
            const uint32_t q_code = query_codes[desc.query_code_offset + static_cast<uint64_t>(c)];
            const uint32_t q_known = q_code >> 16;
            const uint64_t tb = tile_base + static_cast<uint64_t>(lc) * static_cast<uint64_t>(max_states);
            const uint8_t mm_mask = local_mm[lc];

            float post_local[8];
            float psum_local = 0.0f;
            float ebsum_local = 0.0f;
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t s = tid + k * 256u;
                if (s >= S) {
                    post_local[k] = 0.0f;
                    break;
                }
                const float f_val = tile_fwd[tb + static_cast<uint64_t>(s)];
                const float b_val = bwd[k];
                const float mass = f_val * b_val;
                post_local[k] = mass;
                psum_local += mass;
                if (c > 0u) {
                    const float em = (q_known == 0u) ? 1.0f : (((mm_mask >> k) & 1u) ? cl.mismatch_prob : cl.match_prob);
                    ebsum_local += em * b_val;
                }
            }
            const float2 sums = imp_cuda_imp_reduce_sum_f32x2(make_float2(psum_local, ebsum_local), red_buf2);
            const float inv_post = (sums.x > 1.17549435e-38f) ? (1.0f / sums.x) : 1.0f;

            if (tid == 0u) {
                sh_n_act = 0u;
            }
            __syncthreads();

            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t s = tid + k * 256u;
                if (s >= S) break;
                const float p = post_local[k] * inv_post;
                post_local[k] = p;
                const float rp = has_right ? right_post[k] : 0.0f;
                if (p > state_threshold || (has_right && rp > state_threshold)) {
                    const uint32_t idx = atomicAdd(&sh_n_act, 1u);
                    if (idx < 2048u) {
                        sh_act_state[idx] = static_cast<uint16_t>(s);
                        sh_act_wl[idx] = p;
                        sh_act_wr[idx] = rp;
                    }
                }
            }
            __syncthreads();
            const uint32_t n_act = min(sh_n_act, 2048u);

            // Project rightmost endpoint (c == n_clusters - 1).
            if (!has_right && cl.last_union_marker + 1u < n_union_markers) {
                imp_cuda_imp_project_range(
                    tid, cl.last_union_marker + 1u, n_union_markers, false, n_act, desc,
                    sh_act_state, sh_act_wl, sh_act_wr, sh_act_donor, &sh_min_seg_end,
                    seg_state_offsets, donor_segs, ref_bits, union_to_out, union_alpha,
                    out_posteriors, ref_words);
            }
            // Project inter-cluster gap (last_union_marker + 1 .. right_first_union_marker).
            if (has_right && cl.last_union_marker + 1u < right_first_union_marker) {
                imp_cuda_imp_project_range(
                    tid, cl.last_union_marker + 1u, right_first_union_marker, true, n_act, desc,
                    sh_act_state, sh_act_wl, sh_act_wr, sh_act_donor, &sh_min_seg_end,
                    seg_state_offsets, donor_segs, ref_bits, union_to_out, union_alpha,
                    out_posteriors, ref_words);
            }
            // Project internal markers inside [first_union_marker ..= last_union_marker].
            imp_cuda_imp_project_range(
                tid, cl.first_union_marker, cl.last_union_marker + 1u, false, n_act, desc,
                sh_act_state, sh_act_wl, sh_act_wr, sh_act_donor, &sh_min_seg_end,
                seg_state_offsets, donor_segs, ref_bits, union_to_out, union_alpha,
                out_posteriors, ref_words);
            // Project leftmost endpoint (c == 0).
            if (c == 0u && cl.first_union_marker > 0u) {
                imp_cuda_imp_project_range(
                    tid, 0u, cl.first_union_marker, false, n_act, desc,
                    sh_act_state, sh_act_wl, sh_act_wr, sh_act_donor, &sh_min_seg_end,
                    seg_state_offsets, donor_segs, ref_bits, union_to_out, union_alpha,
                    out_posteriors, ref_words);
            }

            // Save right_post and advance backward vector to c - 1.
            for (uint32_t k = 0u; k < 8u; ++k) {
                if (tid + k * 256u >= S) break;
                right_post[k] = post_local[k];
            }
            has_right = true;
            right_first_union_marker = cl.first_union_marker;

            if (c > 0u) {
                const float sw = (S <= 1u) ? 0.0f : cl.switch_prob;
                const float sc = 1.0f - sw;
                const float uniform = sw * sums.y * inv_S;
                float bsum_local = 0.0f;
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t s = tid + k * 256u;
                    if (s >= S) break;
                    const float em = (q_known == 0u) ? 1.0f : (((mm_mask >> k) & 1u) ? cl.mismatch_prob : cl.match_prob);
                    const float bv = sc * em * bwd[k] + uniform;
                    bwd[k] = bv;
                    bsum_local += bv;
                }
                const float bsum = imp_cuda_imp_reduce_sum_f32(bsum_local, red_buf1);
                if (bsum > 1.17549435e-38f) {
                    const float inv_b = 1.0f / bsum;
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        if (tid + k * 256u >= S) break;
                        bwd[k] *= inv_b;
                    }
                } else {
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        if (tid + k * 256u >= S) break;
                        bwd[k] = inv_S;
                    }
                }
            }
        }
    }
}

struct JxCudaBed2BitCtx {
    int device_id = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    std::string device_name;
    uint64_t max_working_set_bytes = 0;
    uint32_t max_grid_y = 65535u;
    uint32_t sm_count = 1u;

    mutable std::mutex staging_mu;
    bool stream_dirty = false;
    void* buf_packed = nullptr;
    size_t cap_packed = 0;
    void* buf_luts = nullptr;
    size_t cap_luts = 0;
    void* buf_row_idx = nullptr;
    size_t cap_row_idx = 0;
    void* buf_out = nullptr;
    size_t cap_out = 0;
    void* buf_v = nullptr;
    size_t cap_v = 0;
    void* buf_t = nullptr;
    size_t cap_t = 0;
    void* buf_partials = nullptr;
    size_t cap_partials = 0;
    void* buf_y = nullptr;
    size_t cap_y = 0;
    void* buf_y_f64 = nullptr;
    size_t cap_y_f64 = 0;
    void* buf_grm_panel = nullptr;
    size_t cap_grm_panel = 0;
    void* buf_grm_out = nullptr;
    size_t cap_grm_out = 0;
    void* buf_fvlmm_panel_z = nullptr;
    size_t cap_fvlmm_panel_z = 0;
    void* buf_fvlmm_y_rot = nullptr;
    size_t cap_fvlmm_y_rot = 0;
    FvlmmMergedRhsCache fvlmm_merged_rhs;
    void* buf_imp_em_packed = nullptr;
    size_t cap_imp_em_packed = 0;
    void* buf_imp_em_tracks = nullptr;
    size_t cap_imp_em_tracks = 0;
    void* buf_imp_em_recomb = nullptr;
    size_t cap_imp_em_recomb = 0;
    void* buf_imp_em_dist = nullptr;
    size_t cap_imp_em_dist = 0;
    void* buf_imp_em_ckpt_fwd = nullptr;
    size_t cap_imp_em_ckpt_fwd = 0;
    void* buf_imp_em_ckpt_sum = nullptr;
    size_t cap_imp_em_ckpt_sum = 0;
    void* buf_imp_em_scratch_fwd = nullptr;
    size_t cap_imp_em_scratch_fwd = 0;
    void* buf_imp_em_out = nullptr;
    size_t cap_imp_em_out = 0;
    void* buf_imp_pb_samples = nullptr;
    size_t cap_imp_pb_samples = 0;
    void* buf_imp_pb_clusters = nullptr;
    size_t cap_imp_pb_clusters = 0;
    void* buf_imp_pb_panel_chunks = nullptr;
    size_t cap_imp_pb_panel_chunks = 0;
    void* buf_imp_pb_target_chunks = nullptr;
    size_t cap_imp_pb_target_chunks = 0;
    void* buf_imp_pb_indices = nullptr;
    size_t cap_imp_pb_indices = 0;
    void* buf_imp_pb_beta = nullptr;
    size_t cap_imp_pb_beta = 0;
    void* buf_imp_pb_out = nullptr;
    size_t cap_imp_pb_out = 0;
    void* pin_imp_pb_h2d = nullptr;
    size_t cap_pin_imp_pb_h2d = 0;
    void* pin_imp_pb_out = nullptr;
    size_t cap_pin_imp_pb_out = 0;

    // Window-resident and batch buffers for Phase B3 fused GPU imputation.
    bool imp_imp_window_valid = false;
    uint32_t imp_imp_n_clusters = 0;
    uint32_t imp_imp_n_union_markers = 0;
    uint32_t imp_imp_n_ref_haps = 0;
    uint32_t imp_imp_ref_words = 0;
    uint32_t imp_imp_n_out_markers = 0;
    void* buf_imp_imp_clusters = nullptr;
    size_t cap_imp_imp_clusters = 0;
    void* buf_imp_imp_cluster_codes = nullptr;
    size_t cap_imp_imp_cluster_codes = 0;
    void* buf_imp_imp_cluster_members = nullptr;
    size_t cap_imp_imp_cluster_members = 0;
    void* buf_imp_imp_ref_bits = nullptr;
    size_t cap_imp_imp_ref_bits = 0;
    void* buf_imp_imp_union_to_out = nullptr;
    size_t cap_imp_imp_union_to_out = 0;
    void* buf_imp_imp_union_alpha = nullptr;
    size_t cap_imp_imp_union_alpha = 0;
    void* buf_imp_imp_haps = nullptr;
    size_t cap_imp_imp_haps = 0;
    void* buf_imp_imp_seg_offsets = nullptr;
    size_t cap_imp_imp_seg_offsets = 0;
    void* buf_imp_imp_donor_segs = nullptr;
    size_t cap_imp_imp_donor_segs = 0;
    void* buf_imp_imp_query_codes = nullptr;
    size_t cap_imp_imp_query_codes = 0;
    void* buf_imp_imp_ckpt_fwd = nullptr;
    size_t cap_imp_imp_ckpt_fwd = 0;
    void* buf_imp_imp_tile_fwd = nullptr;
    size_t cap_imp_imp_tile_fwd = 0;
    void* buf_imp_imp_out = nullptr;
    size_t cap_imp_imp_out = 0;

    // One-shot Reduce -> Refine device cache metadata for max6 bitset blocks.
    bool max6_cache_valid = false;
    const uint64_t* max6_cache_bits_ptr = nullptr;
    const uint32_t* max6_cache_n1_ptr = nullptr;
    const float* max6_cache_y1_ptr = nullptr;
    const float* max6_cache_y_ptr = nullptr;
    uint32_t max6_cache_m_rows = 0u;
    uint32_t max6_cache_row_words = 0u;
    uint32_t max6_cache_n = 0u;
    float max6_cache_scale = 0.0f;
    float max6_cache_total_y = 0.0f;
    uint64_t max6_cache_fingerprint = 0ull;
    size_t max6_cache_cap_packed = 0u;
    size_t max6_cache_cap_luts = 0u;
    size_t max6_cache_cap_grm_panel = 0u;

    // Reusable host staging vectors to avoid per-call allocations.
    std::vector<float> host_v;
    std::vector<float> host_t;
    std::vector<float> host_y;
    std::vector<double> host_y_f64;
    std::vector<float> host_d_partials;
    std::vector<float> host_grm;

    uint64_t retained_staging_bytes_locked() const {
        return static_cast<uint64_t>(cap_packed)
            + static_cast<uint64_t>(cap_luts)
            + static_cast<uint64_t>(cap_row_idx)
            + static_cast<uint64_t>(cap_out)
            + static_cast<uint64_t>(cap_v)
            + static_cast<uint64_t>(cap_t)
            + static_cast<uint64_t>(cap_partials)
            + static_cast<uint64_t>(cap_y)
            + static_cast<uint64_t>(cap_y_f64)
            + static_cast<uint64_t>(cap_grm_panel)
            + static_cast<uint64_t>(cap_grm_out)
            + static_cast<uint64_t>(cap_fvlmm_panel_z)
            + static_cast<uint64_t>(cap_fvlmm_y_rot)
            + static_cast<uint64_t>(fvlmm_merged_rhs.cap)
            + static_cast<uint64_t>(cap_imp_em_packed)
            + static_cast<uint64_t>(cap_imp_em_tracks)
            + static_cast<uint64_t>(cap_imp_em_recomb)
            + static_cast<uint64_t>(cap_imp_em_dist)
            + static_cast<uint64_t>(cap_imp_em_ckpt_fwd)
            + static_cast<uint64_t>(cap_imp_em_ckpt_sum)
            + static_cast<uint64_t>(cap_imp_em_scratch_fwd)
            + static_cast<uint64_t>(cap_imp_em_out);
    }

    bool drain_if_dirty_locked(char* err_buf, size_t err_cap) {
        if (!stream_dirty) return true;
        if (!check_cuda(cudaStreamSynchronize(stream), "sync dirty ctx stream", err_buf, err_cap)) {
            return false;
        }
        stream_dirty = false;
        return true;
    }
};

struct JxCudaRhsColStrip {
    uint32_t col_start = 0;
    uint32_t col_len = 0;
    uint32_t row_start = 0; // aligned down to multiple of 8 for Tensor Core alignment
    uint32_t row_len = 0;
};

struct JxCudaRhsMatrix {
    void* buf = nullptr;
    void* buf_cm = nullptr; // Pre-transposed [k, padded_n] for zero-transpose Exact-K Fwd (k = 2..8)
    uint64_t version_id = 0;
    uint32_t n = 0;
    uint32_t padded_n = 0;
    uint32_t k = 0;
    uint32_t k_tile = 1;
    uint32_t k_pad = 1;
    std::vector<JxCudaRhsColStrip> gemm_strips;
};

struct JxCudaPackedMatrix {
    void* buf_packed = nullptr;
    void* buf_luts = nullptr;
    void* buf_row_idx = nullptr;
    uint32_t m_rows = 0;
    uint32_t n = 0;
    uint32_t bytes_per_snp = 0;
    uint32_t padded_n = 0;
    uint32_t use_row_indices = 0;
};

struct JxCudaFvlmmAsyncSlot {
    int device_id = -1;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    void* buf_packed = nullptr;
    size_t cap_packed = 0;
    void* buf_luts = nullptr;
    size_t cap_luts = 0;
    void* buf_row_idx = nullptr;
    size_t cap_row_idx = 0;
    void* buf_d_partials = nullptr;
    size_t cap_d_partials = 0;
    void* buf_proj_out = nullptr;
    size_t cap_proj_out = 0;
    void* buf_panel_z = nullptr;
    size_t cap_panel_z = 0;
    void* buf_y_rot = nullptr;
    size_t cap_y_rot = 0;
    FvlmmMergedRhsCache merged_rhs;
    // Page-locked (pinned) host buffers so H2D/D2H cudaMemcpyAsync is genuinely non-blocking.
    void* host_packed = nullptr;
    size_t cap_host_packed = 0;
    void* host_luts = nullptr;
    size_t cap_host_luts = 0;
    void* host_row_idx = nullptr;
    size_t cap_host_row_idx = 0;
    void* host_d_partials = nullptr;
    size_t cap_host_d_partials = 0;
    void* host_proj_out = nullptr;
    size_t cap_host_proj_out = 0;
    bool in_flight = false;
    bool stream_dirty = false;
    bool used_gemm_path = false;
    bool timing_recorded = false;
    bool timing_has_gemm_events = false;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_h2d = nullptr;
    cudaEvent_t ev_unpack = nullptr;
    cudaEvent_t ev_sgemm = nullptr;
    cudaEvent_t ev_sumsq = nullptr;
    cudaEvent_t ev_end = nullptr;
    uint32_t m_rows = 0;
    uint32_t n_k_tiles = 0;
    uint32_t proj_k = 0;
};

struct JxCudaFvlmmAsync {
    JxCudaFvlmmAsyncSlot slots[2];
    double timing_h2d_ms = 0.0;
    double timing_unpack_ms = 0.0;
    double timing_sgemm_ms = 0.0;
    double timing_sumsq_ms = 0.0;
    double timing_proj_d2h_ms = 0.0;
    double timing_total_ms = 0.0;
    uint64_t timing_chunks = 0;
};

struct JxCudaGrmAccum {
    JxCudaBed2BitCtx* ctx = nullptr;
    uint32_t n = 0;
    uint32_t bytes_per_snp = 0;
    uint32_t max_chunk_rows = 0;
    uint32_t slab_rows_cap = 0;
    uint32_t flush_every = 16;
    uint32_t chunks_in_gpu = 0;
    uint32_t n_tiles = 1;
    uint32_t tile_n = 0;
    bool use_fp16 = false;
    uint32_t panel_row_stride = 0;
    size_t grm_row_stride = 0;
    size_t grm_bytes = 0;
    void* buf_packed = nullptr;
    void* buf_luts = nullptr;
    void* buf_panel = nullptr;
    void* buf_grm_out = nullptr;
    std::vector<float> host_grm;
};

static bool query_live_vram(
    const JxCudaBed2BitCtx* ctx,
    uint64_t& out_free,
    uint64_t& out_total
) {
    if (!ctx || ctx->device_id < 0) return false;
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev != ctx->device_id) {
        if (cudaSetDevice(ctx->device_id) != cudaSuccess) {
            return false;
        }
    }
    size_t free_mem = 0u;
    size_t total_mem = 0u;
    if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess && total_mem > 0u) {
        out_free = static_cast<uint64_t>(free_mem);
        out_total = static_cast<uint64_t>(total_mem);
        return true;
    }
    return false;
}

static bool grm_f32_fits_cuda_budget(
    const JxCudaBed2BitCtx* ctx,
    uint32_t n,
    size_t* out_grm_row_stride,
    size_t* out_grm_bytes
) {
    if (!ctx || !ctx->cublas || n == 0u) return false;
    const size_t grm_row_stride = static_cast<size_t>(round_up_u32(n, 16u));
    const uint64_t grm_bytes_u64 =
        static_cast<uint64_t>(grm_row_stride) * static_cast<uint64_t>(n) * sizeof(float);
    uint64_t free_mem = 0u;
    uint64_t total_mem = 0u;
    const uint64_t avail_bytes = query_live_vram(ctx, free_mem, total_mem)
        ? free_mem
        : ctx->max_working_set_bytes;
    const uint64_t max_grm_budget = (avail_bytes > 0u)
        ? std::min<uint64_t>(avail_bytes / 2u, 2048ull * 1024ull * 1024ull)
        : 0u;
    if (grm_bytes_u64 > max_grm_budget) {
        return false;
    }
    if (out_grm_row_stride) *out_grm_row_stride = grm_row_stride;
    if (out_grm_bytes) *out_grm_bytes = static_cast<size_t>(grm_bytes_u64);
    return true;
}

static int enqueue_ztz_slabs_to_f64(
    cudaStream_t stream,
    uint32_t max_grid_y,
    const uint8_t* buf_packed,
    const float4* buf_luts,
    const uint32_t* buf_row_idx,
    uint32_t use_row_indices,
    uint32_t bytes_per_snp,
    uint32_t m_rows,
    uint32_t n,
    uint32_t k,
    uint32_t k_tile,
    uint32_t k_pad,
    uint32_t slab_rows_cap,
    const float* d_v,
    float* d_t,
    void* d_partials,
    double* d_y_f64,
    char* err_buf,
    size_t err_cap
) {
    const uint32_t padded_n = bytes_per_snp * 4u;
    for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += slab_rows_cap) {
        const uint32_t cur_m = std::min(slab_rows_cap, m_rows - slab_start);
        const uint32_t n_strips = choose_n_strips(cur_m, padded_n, k_pad);
        const uint32_t strip_rows = (cur_m + n_strips - 1u) / n_strips;
        const uint32_t acc_flag = (slab_start > 0u) ? 1u : 0u;

        const uint8_t* slab_packed = (use_row_indices == 0u)
            ? (buf_packed + static_cast<uint64_t>(slab_start) * static_cast<uint64_t>(bytes_per_snp))
            : buf_packed;
        const float4* slab_luts = buf_luts + static_cast<uint64_t>(slab_start);
        const uint32_t* slab_ridx = (use_row_indices != 0u)
            ? (buf_row_idx + static_cast<uint64_t>(slab_start))
            : buf_row_idx;

        BedGemmParams params{};
        params.M = cur_m;
        params.N = n;
        params.bytes_per_snp = bytes_per_snp;
        params.padded_n = padded_n;
        params.K = k;
        params.K_pad = k_pad;
        params.K_out_stride = k_pad;
        params.use_row_indices = use_row_indices;
        params.n_strips = n_strips;
        params.strip_rows = strip_rows;

        if (k_tile == 1u) {
            const uint32_t n_blocks_fwd = (cur_m + 3u) / 4u;
            bed2bit_gemv_k1<<<n_blocks_fwd, 128, 0, stream>>>(
                slab_packed, slab_luts, reinterpret_cast<const float4*>(d_v),
                d_t, params, slab_ridx
            );
            dim3 grid_zt((bytes_per_snp + 63u) / 64u, n_strips, 1u);
            bed2bit_zt_k1_strip<<<grid_zt, 64, 0, stream>>>(
                slab_packed, slab_luts, d_t,
                static_cast<float4*>(d_partials), params, slab_ridx
            );
            bed2bit_reduce_k1_acc_f64<<<(bytes_per_snp + 63u) / 64u, 64, 0, stream>>>(
                static_cast<const float4*>(d_partials),
                d_y_f64, params, acc_flag
            );
        } else {
            if (use_cuda_exact_k_fwd(k)) {
                launch_fwd_exact_k(
                    k, stream,
                    slab_packed, slab_luts, d_v,
                    d_t, d_partials,
                    params, slab_ridx
                );
            } else {
                dim3 grid_fwd(k_pad / k_tile, (cur_m + 31u) / 32u, 1u);
                launch_fwd_tile(
                    k_tile, grid_fwd, stream,
                    slab_packed, slab_luts, d_v,
                    d_t, params, slab_ridx
                );
            }
            if (use_cuda_exact_k_adj(k)) {
                launch_adj_exact_k_acc_f64(
                    k, stream,
                    slab_packed, slab_luts, d_t,
                    d_partials, d_y_f64,
                    params, slab_ridx, acc_flag
                );
            } else {
                dim3 grid_zt((bytes_per_snp + 31u) / 32u, n_strips, k_pad / k_tile);
                launch_zt_tile(
                    k_tile, grid_zt, stream,
                    slab_packed, slab_luts, d_t,
                    static_cast<float*>(d_partials), params, slab_ridx
                );
                const uint32_t tg_x = std::min<uint32_t>(k_pad, 32u);
                const uint32_t tg_y = 8u;
                const uint32_t red_grid_y = std::max<uint32_t>(
                    1u, std::min<uint32_t>((padded_n + tg_y - 1u) / tg_y, max_grid_y)
                );
                dim3 grid_red((k_pad + tg_x - 1u) / tg_x, red_grid_y, 1u);
                dim3 block_red(tg_x, tg_y, 1u);
                bed2bit_reduce_rm_acc_f64<<<grid_red, block_red, 0, stream>>>(
                    static_cast<const float*>(d_partials),
                    d_y_f64, params, acc_flag
                );
            }
        }
    }
    if (!check_cuda(cudaGetLastError(), "ztz slab kernel launch", err_buf, err_cap)) {
        return -7;
    }
    return 0;
}

static int run_ztz_on_buffers(
    JxCudaBed2BitCtx* ctx,
    const uint8_t* buf_packed,
    const float4* buf_luts,
    const uint32_t* buf_row_idx,
    uint32_t use_row_indices,
    uint32_t bytes_per_snp,
    uint32_t m_rows,
    uint32_t n,
    const float* v_rm,
    uint32_t k,
    double* out_y_f64,
    uint32_t accumulate_into_out,
    char* err_buf,
    size_t err_cap
) {
    const uint32_t padded_n = bytes_per_snp * 4u;
    const uint32_t k_tile = choose_k_tile(k);
    const uint32_t k_pad = (k_tile == 1u) ? 1u : round_up_u32(k, k_tile);

    const uint32_t max_slab_rows = choose_ztz_max_slab_rows(k_pad, ctx->max_grid_y);
    const uint32_t slab_rows_cap = std::min(m_rows, max_slab_rows);

    const size_t v_elems = static_cast<size_t>(padded_n) * static_cast<size_t>(k_pad);
    const size_t v_bytes = v_elems * sizeof(float);
    const size_t t_bytes = static_cast<size_t>(slab_rows_cap) * static_cast<size_t>(k_pad) * sizeof(float);
    const uint32_t max_strips = choose_n_strips(slab_rows_cap, padded_n, k_pad);
    const uint32_t partials_k = use_cuda_exact_k_adj(k) ? k : k_pad;
    const size_t partials_bytes = (k_tile == 1u)
        ? static_cast<size_t>(max_strips) * static_cast<size_t>(bytes_per_snp) * 4u * sizeof(float)
        : static_cast<size_t>(max_strips) * static_cast<size_t>(padded_n) * static_cast<size_t>(partials_k) * sizeof(float);
    const size_t y_f64_bytes = v_elems * sizeof(double);

    if (!ensure_device_buffer(ctx->buf_v, ctx->cap_v, v_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_t, ctx->cap_t, t_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_partials, ctx->cap_partials, partials_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_y_f64, ctx->cap_y_f64, y_f64_bytes, err_buf, err_cap)) {
        return -4;
    }

    ctx->host_v.assign(v_elems, 0.0f);
    if (k == k_pad) {
        std::memcpy(ctx->host_v.data(), v_rm, static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(float));
    } else {
        for (uint32_t row = 0u; row < n; ++row) {
            std::memcpy(
                ctx->host_v.data() + static_cast<size_t>(row) * static_cast<size_t>(k_pad),
                v_rm + static_cast<size_t>(row) * static_cast<size_t>(k),
                static_cast<size_t>(k) * sizeof(float)
            );
        }
    }
    if (!check_cuda(
            cudaMemcpyAsync(ctx->buf_v, ctx->host_v.data(), v_bytes, cudaMemcpyHostToDevice, ctx->stream),
            "H2D V in ztz", err_buf, err_cap)) {
        return -5;
    }

    int rc = enqueue_ztz_slabs_to_f64(
        ctx->stream,
        ctx->max_grid_y,
        buf_packed,
        buf_luts,
        buf_row_idx,
        use_row_indices,
        bytes_per_snp,
        m_rows,
        n,
        k,
        k_tile,
        k_pad,
        slab_rows_cap,
        static_cast<const float*>(ctx->buf_v),
        static_cast<float*>(ctx->buf_t),
        ctx->buf_partials,
        static_cast<double*>(ctx->buf_y_f64),
        err_buf,
        err_cap
    );
    if (rc != 0) {
        return rc;
    }

    ctx->host_y_f64.resize(v_elems);
    if (!check_cuda(
            cudaMemcpyAsync(ctx->host_y_f64.data(), ctx->buf_y_f64, y_f64_bytes, cudaMemcpyDeviceToHost, ctx->stream),
            "D2H Y_f64 in ztz", err_buf, err_cap) ||
        !check_cuda(cudaStreamSynchronize(ctx->stream), "sync ztz", err_buf, err_cap)) {
        return -7;
    }

    const double* y_src = ctx->host_y_f64.data();
    const size_t out_elems = static_cast<size_t>(n) * static_cast<size_t>(k);
    if (accumulate_into_out == 0u) {
        if (k == k_pad) {
            std::memcpy(out_y_f64, y_src, out_elems * sizeof(double));
        } else {
            for (uint32_t row = 0u; row < n; ++row) {
                std::memcpy(
                    out_y_f64 + static_cast<size_t>(row) * static_cast<size_t>(k),
                    y_src + static_cast<size_t>(row) * static_cast<size_t>(k_pad),
                    static_cast<size_t>(k) * sizeof(double)
                );
            }
        }
    } else {
        if (k == k_pad) {
            for (size_t i = 0; i < out_elems; ++i) {
                out_y_f64[i] += y_src[i];
            }
        } else {
            for (uint32_t row = 0u; row < n; ++row) {
                const double* src_row = y_src + static_cast<size_t>(row) * static_cast<size_t>(k_pad);
                double* dst_row = out_y_f64 + static_cast<size_t>(row) * static_cast<size_t>(k);
                for (uint32_t col = 0u; col < k; ++col) {
                    dst_row[col] += src_row[col];
                }
            }
        }
    }
    return 0;
}

static int run_gemm_adj_on_buffers(
    JxCudaBed2BitCtx* ctx,
    const uint8_t* buf_packed,
    const float4* buf_luts,
    const uint32_t* buf_row_idx,
    uint32_t use_row_indices,
    uint32_t base_row_start,
    uint32_t bytes_per_snp,
    uint32_t m_rows,
    uint32_t n,
    const float* t_rm,
    uint32_t k,
    double* out_y_f64,
    uint32_t accumulate_into_out,
    char* err_buf,
    size_t err_cap
) {
    const uint32_t padded_n = bytes_per_snp * 4u;
    const uint32_t k_tile = choose_k_tile(k);
    const uint32_t k_pad = (k_tile == 1u) ? 1u : round_up_u32(k, k_tile);

    const uint32_t max_slab_rows = choose_ztz_max_slab_rows(k_pad, ctx->max_grid_y);
    const uint32_t slab_rows_cap = std::min(m_rows, max_slab_rows);

    const size_t t_bytes = static_cast<size_t>(slab_rows_cap) * static_cast<size_t>(k_pad) * sizeof(float);
    const uint32_t max_strips = choose_n_strips(slab_rows_cap, padded_n, k_pad);
    const uint32_t partials_k = use_cuda_exact_k_adj(k) ? k : k_pad;
    const size_t partials_bytes = (k_tile == 1u)
        ? static_cast<size_t>(max_strips) * static_cast<size_t>(bytes_per_snp) * 4u * sizeof(float)
        : static_cast<size_t>(max_strips) * static_cast<size_t>(padded_n) * static_cast<size_t>(partials_k) * sizeof(float);
    const size_t y_elems = static_cast<size_t>(padded_n) * static_cast<size_t>(k_pad);
    const size_t y_bytes = y_elems * sizeof(float);

    if (!ensure_device_buffer(ctx->buf_t, ctx->cap_t, t_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_partials, ctx->cap_partials, partials_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_y, ctx->cap_y, y_bytes, err_buf, err_cap)) {
        return -4;
    }

    ctx->host_y.resize(y_elems);
    const size_t out_elems = static_cast<size_t>(n) * static_cast<size_t>(k);
    std::vector<double> chunk_acc(out_elems, 0.0);

    for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += slab_rows_cap) {
        const uint32_t cur_m = std::min(slab_rows_cap, m_rows - slab_start);
        const uint32_t n_strips = choose_n_strips(cur_m, padded_n, k_pad);
        const uint32_t strip_rows = (cur_m + n_strips - 1u) / n_strips;

        const size_t cur_t_elems = static_cast<size_t>(cur_m) * static_cast<size_t>(k_pad);
        const size_t cur_t_bytes = cur_t_elems * sizeof(float);
        const float* t_src = t_rm + static_cast<size_t>(slab_start) * static_cast<size_t>(k);
        if (k == k_pad) {
            if (!check_cuda(
                    cudaMemcpyAsync(ctx->buf_t, t_src, cur_t_bytes, cudaMemcpyHostToDevice, ctx->stream),
                    "H2D T in gemm_adj", err_buf, err_cap)) {
                return -5;
            }
        } else {
            ctx->host_t.assign(cur_t_elems, 0.0f);
            for (uint32_t r = 0u; r < cur_m; ++r) {
                std::memcpy(
                    ctx->host_t.data() + static_cast<size_t>(r) * static_cast<size_t>(k_pad),
                    t_src + static_cast<size_t>(r) * static_cast<size_t>(k),
                    static_cast<size_t>(k) * sizeof(float)
                );
            }
            if (!check_cuda(
                    cudaMemcpyAsync(ctx->buf_t, ctx->host_t.data(), cur_t_bytes, cudaMemcpyHostToDevice, ctx->stream),
                    "H2D padded T in gemm_adj", err_buf, err_cap)) {
                return -5;
            }
        }

        const uint32_t abs_row_start = base_row_start + slab_start;
        const uint8_t* slab_packed = (use_row_indices == 0u)
            ? (buf_packed + static_cast<uint64_t>(abs_row_start) * static_cast<uint64_t>(bytes_per_snp))
            : buf_packed;
        const float4* slab_luts = buf_luts + static_cast<uint64_t>(abs_row_start);
        const uint32_t* slab_ridx = (use_row_indices != 0u)
            ? (buf_row_idx + static_cast<uint64_t>(abs_row_start))
            : buf_row_idx;

        BedGemmParams params{};
        params.M = cur_m;
        params.N = n;
        params.bytes_per_snp = bytes_per_snp;
        params.padded_n = padded_n;
        params.K = k;
        params.K_pad = k_pad;
        params.K_out_stride = k_pad;
        params.use_row_indices = use_row_indices;
        params.n_strips = n_strips;
        params.strip_rows = strip_rows;

        if (k_tile == 1u) {
            dim3 grid_zt((bytes_per_snp + 63u) / 64u, n_strips, 1u);
            bed2bit_zt_k1_strip<<<grid_zt, 64, 0, ctx->stream>>>(
                slab_packed, slab_luts, static_cast<const float*>(ctx->buf_t),
                static_cast<float4*>(ctx->buf_partials), params, slab_ridx
            );
            bed2bit_reduce_k1<<<(bytes_per_snp + 63u) / 64u, 64, 0, ctx->stream>>>(
                static_cast<const float4*>(ctx->buf_partials),
                static_cast<float4*>(ctx->buf_y), params
            );
        } else if (use_cuda_exact_k_adj(k)) {
            launch_adj_exact_k(
                k, ctx->stream,
                slab_packed, slab_luts, static_cast<const float*>(ctx->buf_t),
                ctx->buf_partials, static_cast<float*>(ctx->buf_y),
                params, slab_ridx
            );
        } else {
            dim3 grid_zt((bytes_per_snp + 31u) / 32u, n_strips, k_pad / k_tile);
            launch_zt_tile(
                k_tile, grid_zt, ctx->stream,
                slab_packed, slab_luts, static_cast<const float*>(ctx->buf_t),
                static_cast<float*>(ctx->buf_partials), params, slab_ridx
            );
            const uint32_t tg_x = std::min<uint32_t>(k_pad, 32u);
            const uint32_t tg_y = 8u;
            const uint32_t red_grid_y = std::max<uint32_t>(
                1u, std::min<uint32_t>((padded_n + tg_y - 1u) / tg_y, ctx->max_grid_y)
            );
            dim3 grid_red((k_pad + tg_x - 1u) / tg_x, red_grid_y, 1u);
            dim3 block_red(tg_x, tg_y, 1u);
            bed2bit_reduce_rm<<<grid_red, block_red, 0, ctx->stream>>>(
                static_cast<const float*>(ctx->buf_partials),
                static_cast<float*>(ctx->buf_y), params
            );
        }

        if (!check_cuda(cudaGetLastError(), "gemm_adj kernel launch", err_buf, err_cap) ||
            !check_cuda(
                cudaMemcpyAsync(ctx->host_y.data(), ctx->buf_y, y_bytes, cudaMemcpyDeviceToHost, ctx->stream),
                "D2H Y in gemm_adj", err_buf, err_cap) ||
            !check_cuda(cudaStreamSynchronize(ctx->stream), "sync gemm_adj", err_buf, err_cap)) {
            return -7;
        }

        const float* y_src = ctx->host_y.data();
        for (uint32_t row = 0u; row < n; ++row) {
            const float* src_row = y_src + static_cast<size_t>(row) * static_cast<size_t>(k_pad);
            double* dst_row = chunk_acc.data() + static_cast<size_t>(row) * static_cast<size_t>(k);
            for (uint32_t col = 0u; col < k; ++col) {
                dst_row[col] += static_cast<double>(src_row[col]);
            }
        }
    }

    if (accumulate_into_out == 0u) {
        std::memcpy(out_y_f64, chunk_acc.data(), out_elems * sizeof(double));
    } else {
        for (size_t i = 0; i < out_elems; ++i) {
            out_y_f64[i] += chunk_acc[i];
        }
    }
    return 0;
}

static bool grm_accum_flush_lower_triangle(
    JxCudaGrmAccum* acc,
    double* out_grm_f64,
    char* err_buf,
    size_t err_cap
) {
    if (!check_cuda(
            cudaMemcpyAsync(
                acc->host_grm.data(), acc->buf_grm_out, acc->grm_bytes,
                cudaMemcpyDeviceToHost, acc->ctx->stream
            ),
            "D2H GRM flush", err_buf, err_cap) ||
        !check_cuda(cudaStreamSynchronize(acc->ctx->stream), "sync GRM flush", err_buf, err_cap)) {
        return false;
    }
    const float* grm_src = acc->host_grm.data();
    const size_t n = static_cast<size_t>(acc->n);
    const size_t stride = acc->grm_row_stride;
    for (size_t i = 0; i < n; ++i) {
        const float* src_row = grm_src + i * stride;
        double* dst_row = out_grm_f64 + i * n;
        for (size_t j = 0; j <= i; ++j) {
            dst_row[j] += static_cast<double>(src_row[j]);
        }
    }
    return true;
}

// =============================================================================
// C ABI Exports
// =============================================================================

extern "C" {

uint32_t jx_cuda_bed2bit_device_count(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return 0u;
    }
    return static_cast<uint32_t>(count);
}

int jx_cuda_bed2bit_device_info(
    uint32_t idx,
    char* name_buf,
    size_t name_cap,
    uint64_t* out_free_bytes,
    uint64_t* out_total_bytes
) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0 || idx >= static_cast<uint32_t>(count)) {
        return -1;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, static_cast<int>(idx)) != cudaSuccess) {
        return -2;
    }
    if (name_buf && name_cap > 0) {
        std::string name(prop.name);
        size_t n = std::min(name_cap - 1, name.size());
        std::memcpy(name_buf, name.data(), n);
        name_buf[n] = '\0';
    }
    uint64_t total_b = static_cast<uint64_t>(prop.totalGlobalMem);
    uint64_t free_b = total_b;
    int prev_dev = -1;
    const bool had_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (cudaSetDevice(static_cast<int>(idx)) == cudaSuccess) {
        size_t f_mem = 0u;
        size_t t_mem = 0u;
        if (cudaMemGetInfo(&f_mem, &t_mem) == cudaSuccess && t_mem > 0u) {
            free_b = static_cast<uint64_t>(f_mem);
            total_b = static_cast<uint64_t>(t_mem);
        }
        if (had_prev && prev_dev >= 0 && prev_dev != static_cast<int>(idx)) {
            (void)cudaSetDevice(prev_dev);
        }
    }
    if (out_free_bytes) *out_free_bytes = free_b;
    if (out_total_bytes) *out_total_bytes = total_b;
    return 0;
}

JxCudaBed2BitCtx* jx_cuda_bed2bit_create(char* err_buf, size_t err_cap) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        if (err != cudaSuccess) {
            int drv_ver = 0;
            int rt_ver = 0;
            (void)cudaDriverGetVersion(&drv_ver);
            (void)cudaRuntimeGetVersion(&rt_ver);
            auto fmt_ver = [](int v) -> std::string {
                if (v <= 0) return "none";
                return std::to_string(v / 1000) + "." + std::to_string((v % 1000) / 10);
            };
            const char* err_name = cudaGetErrorName(err);
            const char* err_str = cudaGetErrorString(err);
            std::string msg = std::string("cudaGetDeviceCount failed (")
                + (err_name ? err_name : "unknown") + " / " + std::to_string(static_cast<int>(err))
                + "): " + (err_str ? err_str : "unknown CUDA error")
                + " [driver=" + fmt_ver(drv_ver) + ", runtime=" + fmt_ver(rt_ver) + "]";
            write_err(err_buf, err_cap, msg);
        } else {
            write_err(err_buf, err_cap, "No CUDA GPU device available");
        }
        return nullptr;
    }
    int dev = 0;
    const char* raw_id = std::getenv("JX_CUDA_DEVICE_ID");
    if (!raw_id || raw_id[0] == '\0') {
        raw_id = std::getenv("JX_GPU_DEVICE_ID");
    }
    if (raw_id && raw_id[0] != '\0') {
        char* endp = nullptr;
        long req = std::strtol(raw_id, &endp, 10);
        if (endp == raw_id || req < 0 || req >= count) {
            write_err(
                err_buf, err_cap,
                std::string("Requested CUDA device index ") + raw_id + " out of range (available="
                    + std::to_string(count) + ")"
            );
            return nullptr;
        }
        dev = static_cast<int>(req);
    }
    if (!check_cuda(cudaSetDevice(dev), "cudaSetDevice", err_buf, err_cap)) {
        return nullptr;
    }
    cudaDeviceProp prop{};
    if (!check_cuda(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties", err_buf, err_cap)) {
        return nullptr;
    }

    auto* ctx = new JxCudaBed2BitCtx();
    ctx->device_id = dev;
    ctx->device_name = prop.name;
    ctx->max_grid_y = (prop.maxGridSize[1] > 0) ? static_cast<uint32_t>(prop.maxGridSize[1]) : 65535u;
    ctx->sm_count = (prop.multiProcessorCount > 0) ? static_cast<uint32_t>(prop.multiProcessorCount) : 1u;

    size_t free_mem = 0;
    size_t total_mem = 0;
    if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess && free_mem > 0) {
        ctx->max_working_set_bytes = static_cast<uint64_t>(free_mem);
    } else {
        ctx->max_working_set_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
    }

    if (!check_cuda(cudaStreamCreate(&ctx->stream), "cudaStreamCreate", err_buf, err_cap)) {
        delete ctx;
        return nullptr;
    }
    const CublasApi& cublas = load_cublas_api();
    if (cublas.available) {
        cublasHandle_t handle = nullptr;
        if (cublas.create(&handle) == CUBLAS_STATUS_SUCCESS &&
            cublas.set_stream(handle, ctx->stream) == CUBLAS_STATUS_SUCCESS) {
            ctx->cublas = handle;
        } else if (handle) {
            cublas.destroy(handle);
        }
    }
    return ctx;
}

void jx_cuda_bed2bit_destroy(JxCudaBed2BitCtx* ctx) {
    if (!ctx) return;
    bool dev_ok = true;
    if (ctx->device_id >= 0) {
        dev_ok = (cudaSetDevice(ctx->device_id) == cudaSuccess);
    }
    if (ctx->stream) {
        if (!dev_ok || cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
            // Stream could not be confirmed drained; skip freeing device/host
            // staging buffers, cuBLAS handle, and stream to avoid DMA UAF.
            return;
        }
    }
    if (ctx->buf_packed) cudaFree(ctx->buf_packed);
    if (ctx->buf_luts) cudaFree(ctx->buf_luts);
    if (ctx->buf_row_idx) cudaFree(ctx->buf_row_idx);
    if (ctx->buf_out) cudaFree(ctx->buf_out);
    if (ctx->buf_v) cudaFree(ctx->buf_v);
    if (ctx->buf_t) cudaFree(ctx->buf_t);
    if (ctx->buf_partials) cudaFree(ctx->buf_partials);
    if (ctx->buf_y) cudaFree(ctx->buf_y);
    if (ctx->buf_y_f64) cudaFree(ctx->buf_y_f64);
    if (ctx->buf_grm_panel) cudaFree(ctx->buf_grm_panel);
    if (ctx->buf_grm_out) cudaFree(ctx->buf_grm_out);
    if (ctx->buf_fvlmm_panel_z) cudaFree(ctx->buf_fvlmm_panel_z);
    if (ctx->buf_fvlmm_y_rot) cudaFree(ctx->buf_fvlmm_y_rot);
    if (ctx->fvlmm_merged_rhs.buf) cudaFree(ctx->fvlmm_merged_rhs.buf);
    if (ctx->buf_imp_em_packed) cudaFree(ctx->buf_imp_em_packed);
    if (ctx->buf_imp_em_tracks) cudaFree(ctx->buf_imp_em_tracks);
    if (ctx->buf_imp_em_recomb) cudaFree(ctx->buf_imp_em_recomb);
    if (ctx->buf_imp_em_dist) cudaFree(ctx->buf_imp_em_dist);
    if (ctx->buf_imp_em_ckpt_fwd) cudaFree(ctx->buf_imp_em_ckpt_fwd);
    if (ctx->buf_imp_em_ckpt_sum) cudaFree(ctx->buf_imp_em_ckpt_sum);
    if (ctx->buf_imp_em_scratch_fwd) cudaFree(ctx->buf_imp_em_scratch_fwd);
    if (ctx->buf_imp_em_out) cudaFree(ctx->buf_imp_em_out);
    if (ctx->buf_imp_pb_samples) cudaFree(ctx->buf_imp_pb_samples);
    if (ctx->buf_imp_pb_clusters) cudaFree(ctx->buf_imp_pb_clusters);
    if (ctx->buf_imp_pb_panel_chunks) cudaFree(ctx->buf_imp_pb_panel_chunks);
    if (ctx->buf_imp_pb_target_chunks) cudaFree(ctx->buf_imp_pb_target_chunks);
    if (ctx->buf_imp_pb_indices) cudaFree(ctx->buf_imp_pb_indices);
    if (ctx->buf_imp_pb_beta) cudaFree(ctx->buf_imp_pb_beta);
    if (ctx->buf_imp_pb_out) cudaFree(ctx->buf_imp_pb_out);
    if (ctx->pin_imp_pb_h2d) cudaFreeHost(ctx->pin_imp_pb_h2d);
    if (ctx->pin_imp_pb_out) cudaFreeHost(ctx->pin_imp_pb_out);
    if (ctx->buf_imp_imp_clusters) cudaFree(ctx->buf_imp_imp_clusters);
    if (ctx->buf_imp_imp_cluster_codes) cudaFree(ctx->buf_imp_imp_cluster_codes);
    if (ctx->buf_imp_imp_cluster_members) cudaFree(ctx->buf_imp_imp_cluster_members);
    if (ctx->buf_imp_imp_ref_bits) cudaFree(ctx->buf_imp_imp_ref_bits);
    if (ctx->buf_imp_imp_union_to_out) cudaFree(ctx->buf_imp_imp_union_to_out);
    if (ctx->buf_imp_imp_union_alpha) cudaFree(ctx->buf_imp_imp_union_alpha);
    if (ctx->buf_imp_imp_haps) cudaFree(ctx->buf_imp_imp_haps);
    if (ctx->buf_imp_imp_seg_offsets) cudaFree(ctx->buf_imp_imp_seg_offsets);
    if (ctx->buf_imp_imp_donor_segs) cudaFree(ctx->buf_imp_imp_donor_segs);
    if (ctx->buf_imp_imp_query_codes) cudaFree(ctx->buf_imp_imp_query_codes);
    if (ctx->buf_imp_imp_ckpt_fwd) cudaFree(ctx->buf_imp_imp_ckpt_fwd);
    if (ctx->buf_imp_imp_tile_fwd) cudaFree(ctx->buf_imp_imp_tile_fwd);
    if (ctx->buf_imp_imp_out) cudaFree(ctx->buf_imp_imp_out);
    if (ctx->cublas) {
        const CublasApi& cublas = load_cublas_api();
        if (cublas.destroy) cublas.destroy(ctx->cublas);
    }
    if (ctx->stream) cudaStreamDestroy(ctx->stream);
    delete ctx;
}

int jx_cuda_bed2bit_device_name(const JxCudaBed2BitCtx* ctx, char* out_buf, size_t out_cap) {
    if (!ctx || !out_buf || out_cap == 0) return -1;
    size_t n = std::min(out_cap - 1, ctx->device_name.size());
    std::memcpy(out_buf, ctx->device_name.data(), n);
    out_buf[n] = '\0';
    return static_cast<int>(n);
}

uint64_t jx_cuda_bed2bit_max_working_set_bytes(const JxCudaBed2BitCtx* ctx) {
    if (!ctx) return 0u;
    uint64_t retained = 0u;
    {
        std::lock_guard<std::mutex> lock(ctx->staging_mu);
        retained = ctx->retained_staging_bytes_locked();
    }
    uint64_t free_mem = 0u;
    uint64_t total_mem = 0u;
    if (!query_live_vram(ctx, free_mem, total_mem) || total_mem == 0u) {
        return 0u;
    }
    // 95% of currently available VRAM shared with cuda_check_vram_budget_delta:
    // new allocations may use at most floor(free_mem * 95%).
    const uint64_t new_headroom = cuda_usable_95pct_bytes(free_mem);
    const uint64_t usable = (retained > UINT64_MAX - new_headroom)
        ? UINT64_MAX
        : (retained + new_headroom);
    return std::min<uint64_t>(usable, total_mem);
}

uint64_t jx_cuda_bed2bit_current_staging_bytes(JxCudaBed2BitCtx* ctx) {
    if (!ctx) return 0u;
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    return ctx->retained_staging_bytes_locked();
}

void jx_cuda_bed2bit_rsvd_scratch_peaks(
    JxCudaBed2BitCtx* ctx,
    uint32_t init_rows,
    uint32_t ztz_rows,
    uint32_t n,
    uint32_t k,
    uint32_t include_streaming_staging,
    uint64_t* out_init_peak,
    uint64_t* out_ztz_peak
) {
    if (out_init_peak) *out_init_peak = 0u;
    if (out_ztz_peak) *out_ztz_peak = 0u;
    if (!ctx || n == 0u || k == 0u) return;

    const uint32_t bps = (n + 3u) / 4u;
    const uint32_t padded_n = bps * 4u;
    const uint32_t k_tile = choose_k_tile(k);
    const uint32_t k_pad = (k_tile == 1u) ? 1u : round_up_u32(k, k_tile);

    const uint32_t max_slab_rows = choose_ztz_max_slab_rows(k_pad, ctx->max_grid_y);
    const size_t v_bytes = static_cast<size_t>(padded_n) * static_cast<size_t>(k_pad) * sizeof(float);
    const size_t y_bytes = v_bytes;
    const size_t y_f64_bytes = static_cast<size_t>(padded_n) * static_cast<size_t>(k_pad) * sizeof(double);

    auto slab_t_and_partials = [&](uint32_t rows, size_t& t_bytes, size_t& partials_bytes) {
        const uint32_t slab_cap = std::min(rows, max_slab_rows);
        t_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(k_pad) * sizeof(float);
        const uint32_t max_strips = choose_n_strips(slab_cap, padded_n, k_pad);
        const uint32_t partials_k = use_cuda_exact_k_adj(k) ? k : k_pad;
        partials_bytes = (k_tile == 1u)
            ? static_cast<size_t>(max_strips) * static_cast<size_t>(bps) * 4u * sizeof(float)
            : static_cast<size_t>(max_strips) * static_cast<size_t>(padded_n) * static_cast<size_t>(partials_k) * sizeof(float);
    };

    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    const uint64_t fixed_other = static_cast<uint64_t>(ctx->cap_out)
        + static_cast<uint64_t>(ctx->cap_grm_panel)
        + static_cast<uint64_t>(ctx->cap_grm_out);
    size_t cap_packed = ctx->cap_packed;
    size_t cap_luts = ctx->cap_luts;
    size_t cap_row_idx = ctx->cap_row_idx;
    size_t cap_v = ctx->cap_v;
    size_t cap_t = ctx->cap_t;
    size_t cap_partials = ctx->cap_partials;
    size_t cap_y = ctx->cap_y;
    size_t cap_y_f64 = ctx->cap_y_f64;

    auto sum_caps = [&]() -> uint64_t {
        return fixed_other
            + static_cast<uint64_t>(cap_packed)
            + static_cast<uint64_t>(cap_luts)
            + static_cast<uint64_t>(cap_row_idx)
            + static_cast<uint64_t>(cap_v)
            + static_cast<uint64_t>(cap_t)
            + static_cast<uint64_t>(cap_partials)
            + static_cast<uint64_t>(cap_y)
            + static_cast<uint64_t>(cap_y_f64);
    };

    uint64_t init_peak = sum_caps();
    if (init_rows > 0u) {
        uint64_t transient1 = 0u;
        if (include_streaming_staging != 0u) {
            sim_shared_buffer_step(cap_packed, static_cast<size_t>(init_rows) * static_cast<size_t>(bps), transient1);
            sim_shared_buffer_step(cap_luts, static_cast<size_t>(init_rows) * 4u * sizeof(float), transient1);
            sim_shared_buffer_step(cap_row_idx, 64u, transient1);
        }
        size_t t1 = 0u, p1 = 0u;
        slab_t_and_partials(init_rows, t1, p1);
        sim_shared_buffer_step(cap_t, t1, transient1);
        sim_shared_buffer_step(cap_partials, p1, transient1);
        sim_shared_buffer_step(cap_y, y_bytes, transient1);
        init_peak = sum_caps() + transient1;
    }

    uint64_t ztz_peak = sum_caps();
    if (ztz_rows > 0u) {
        uint64_t transient2 = 0u;
        if (include_streaming_staging != 0u) {
            sim_shared_buffer_step(cap_packed, static_cast<size_t>(ztz_rows) * static_cast<size_t>(bps), transient2);
            sim_shared_buffer_step(cap_luts, static_cast<size_t>(ztz_rows) * 4u * sizeof(float), transient2);
            sim_shared_buffer_step(cap_row_idx, 64u, transient2);
        }
        size_t t2 = 0u, p2 = 0u;
        slab_t_and_partials(ztz_rows, t2, p2);
        sim_shared_buffer_step(cap_v, v_bytes, transient2);
        sim_shared_buffer_step(cap_t, t2, transient2);
        sim_shared_buffer_step(cap_partials, p2, transient2);
        sim_shared_buffer_step(cap_y_f64, y_f64_bytes, transient2);
        ztz_peak = sum_caps() + transient2;
    }

    if (out_init_peak) *out_init_peak = init_peak;
    if (out_ztz_peak) *out_ztz_peak = ztz_peak;
}

JxCudaRhsMatrix* jx_cuda_bed2bit_prepare_rhs(
    JxCudaBed2BitCtx* ctx,
    const float* rhs_data,
    uint32_t n,
    uint32_t k,
    uint32_t rhs_is_transposed,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !rhs_data || n == 0u || k == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to prepare_rhs");
        return nullptr;
    }
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) {
        return nullptr;
    }
    const uint32_t bps = (n + 3u) / 4u;
    const uint32_t padded_n = bps * 4u;
    const uint32_t k_tile = choose_k_tile(k);
    const uint32_t k_pad = (k_tile == 1u) ? 1u : round_up_u32(k, k_tile);

    const size_t total_elems = static_cast<size_t>(padded_n) * static_cast<size_t>(k_pad);
    const size_t total_bytes = total_elems * sizeof(float);
    std::vector<float> host_buf(total_elems, 0.0f);

    if (rhs_is_transposed != 0u) {
        for (uint32_t col = 0u; col < k; ++col) {
            const float* src_row = rhs_data + static_cast<size_t>(col) * static_cast<size_t>(n);
            for (uint32_t row = 0u; row < n; ++row) {
                host_buf[static_cast<size_t>(row) * static_cast<size_t>(k_pad) + col] = src_row[row];
            }
        }
    } else {
        for (uint32_t row = 0u; row < n; ++row) {
            std::memcpy(
                host_buf.data() + static_cast<size_t>(row) * static_cast<size_t>(k_pad),
                rhs_data + static_cast<size_t>(row) * static_cast<size_t>(k),
                static_cast<size_t>(k) * sizeof(float)
            );
        }
    }

    const size_t rhs_alloc_bytes = std::max<size_t>(total_bytes, 64u);
    void* d_buf = nullptr;
    {
        std::lock_guard<std::mutex> alloc_lock(cuda_device_alloc_mutex(ctx->device_id));
        if (!cuda_check_vram_budget_delta(rhs_alloc_bytes, err_buf, err_cap)) {
            return nullptr;
        }
        if (!check_cuda(cudaMalloc(&d_buf, rhs_alloc_bytes), "cudaMalloc RHS", err_buf, err_cap)) {
            return nullptr;
        }
    }
    if (!check_cuda(cudaMemcpy(d_buf, host_buf.data(), total_bytes, cudaMemcpyHostToDevice), "H2D RHS", err_buf, err_cap)) {
        cudaFree(d_buf);
        return nullptr;
    }

    void* d_buf_cm = nullptr;
    if (k >= 2u && k <= 8u) {
        const size_t cm_elems = static_cast<size_t>(k) * static_cast<size_t>(padded_n);
        const size_t cm_bytes = cm_elems * sizeof(float);
        const size_t cm_alloc_bytes = std::max<size_t>(cm_bytes, 64u);
        std::vector<float> host_cm(cm_elems, 0.0f);
        if (rhs_is_transposed != 0u) {
            for (uint32_t col = 0u; col < k; ++col) {
                std::memcpy(
                    host_cm.data() + static_cast<size_t>(col) * static_cast<size_t>(padded_n),
                    rhs_data + static_cast<size_t>(col) * static_cast<size_t>(n),
                    static_cast<size_t>(n) * sizeof(float)
                );
            }
        } else {
            for (uint32_t row = 0u; row < n; ++row) {
                const float* src_row = rhs_data + static_cast<size_t>(row) * static_cast<size_t>(k);
                for (uint32_t col = 0u; col < k; ++col) {
                    host_cm[static_cast<size_t>(col) * static_cast<size_t>(padded_n) + row] = src_row[col];
                }
            }
        }
        bool cm_ok = false;
        {
            std::lock_guard<std::mutex> alloc_lock(cuda_device_alloc_mutex(ctx->device_id));
            if (cuda_check_vram_budget_delta(cm_alloc_bytes, nullptr, 0u) &&
                cudaMalloc(&d_buf_cm, cm_alloc_bytes) == cudaSuccess) {
                cm_ok = true;
            }
        }
        if (cm_ok) {
            if (cudaMemcpy(d_buf_cm, host_cm.data(), cm_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFree(d_buf_cm);
                d_buf_cm = nullptr;
                (void)cudaGetLastError();
            }
        } else {
            d_buf_cm = nullptr;
            (void)cudaGetLastError();
        }
    }

    static std::atomic<uint64_t> next_rhs_version{1u};
    auto* mat = new JxCudaRhsMatrix();
    mat->buf = d_buf;
    mat->buf_cm = d_buf_cm;
    mat->version_id = next_rhs_version.fetch_add(1u, std::memory_order_relaxed);
    mat->n = n;
    mat->padded_n = padded_n;
    mat->k = k;
    mat->k_tile = k_tile;
    mat->k_pad = k_pad;

    // Detect triangular / banded sparsity along columns so cuBLAS GEMM can
    // skip zero upper-triangle (and trailing zero) rows per column strip.
    if (n >= 128u && k >= 128u) {
        std::vector<uint32_t> col_min(k, n);
        std::vector<uint32_t> col_max(k, 0u);
        for (uint32_t row = 0u; row < n; ++row) {
            const float* rptr = host_buf.data() + static_cast<size_t>(row) * static_cast<size_t>(k_pad);
            for (uint32_t col = 0u; col < k; ++col) {
                if (rptr[col] != 0.0f) {
                    if (col_min[col] == n) {
                        col_min[col] = row;
                    }
                    col_max[col] = row + 1u;
                }
            }
        }
        const uint32_t strip_cols = round_up_u32(std::max<uint32_t>(64u, (k + 15u) / 16u), 32u);
        std::vector<JxCudaRhsColStrip> strips;
        strips.reserve((k + strip_cols - 1u) / strip_cols);
        uint64_t strip_work = 0u;
        bool has_empty_strip = false;
        for (uint32_t c0 = 0u; c0 < k; c0 += strip_cols) {
            const uint32_t clen = std::min(strip_cols, k - c0);
            uint32_t r_min = n;
            uint32_t r_max = 0u;
            for (uint32_t c = c0; c < c0 + clen; ++c) {
                if (col_min[c] < r_min) r_min = col_min[c];
                if (col_max[c] > r_max) r_max = col_max[c];
            }
            if (r_min >= r_max) {
                has_empty_strip = true;
                break;
            }
            const uint32_t r_start = r_min & ~7u;
            const uint32_t r_len = r_max - r_start;
            strips.push_back(JxCudaRhsColStrip{c0, clen, r_start, r_len});
            strip_work += static_cast<uint64_t>(clen) * static_cast<uint64_t>(r_len);
        }
        const uint64_t full_work = static_cast<uint64_t>(n) * static_cast<uint64_t>(k);
        if (!has_empty_strip && strips.size() > 1u && strip_work * 100u <= full_work * 80u) {
            mat->gemm_strips = std::move(strips);
        }
    }
    return mat;
}

void jx_cuda_bed2bit_destroy_rhs(JxCudaRhsMatrix* rhs) {
    if (!rhs) return;
    if (rhs->buf) cudaFree(rhs->buf);
    if (rhs->buf_cm) cudaFree(rhs->buf_cm);
    delete rhs;
}

JxCudaPackedMatrix* jx_cuda_bed2bit_create_packed_matrix(
    JxCudaBed2BitCtx* ctx,
    const uint8_t* packed,
    size_t packed_bytes,
    uint32_t bytes_per_snp,
    const uint32_t* row_indices,
    const float* lut4,
    uint32_t m_rows,
    uint32_t n,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !packed || !lut4 || m_rows == 0u || n == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to create_packed_matrix");
        return nullptr;
    }
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) {
        return nullptr;
    }
    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        write_err(err_buf, err_cap, "bytes_per_snp mismatch in create_packed_matrix");
        return nullptr;
    }

    const size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
    const size_t ridx_bytes = row_indices
        ? static_cast<size_t>(m_rows) * sizeof(uint32_t)
        : 64u;

    const size_t total_dev_alloc = std::max<size_t>(packed_bytes, 64u)
        + std::max<size_t>(luts_bytes, 64u)
        + std::max<size_t>(ridx_bytes, 64u);
    void* d_packed = nullptr;
    void* d_luts = nullptr;
    void* d_ridx = nullptr;
    {
        std::lock_guard<std::mutex> alloc_lock(cuda_device_alloc_mutex(ctx->device_id));
        if (!cuda_check_vram_budget_delta(total_dev_alloc, err_buf, err_cap)) {
            return nullptr;
        }
        if (!check_cuda(cudaMalloc(&d_packed, std::max<size_t>(packed_bytes, 64u)), "cudaMalloc packed", err_buf, err_cap) ||
            !check_cuda(cudaMalloc(&d_luts, std::max<size_t>(luts_bytes, 64u)), "cudaMalloc luts", err_buf, err_cap) ||
            !check_cuda(cudaMalloc(&d_ridx, std::max<size_t>(ridx_bytes, 64u)), "cudaMalloc row_idx", err_buf, err_cap)) {
            if (d_packed) cudaFree(d_packed);
            if (d_luts) cudaFree(d_luts);
            if (d_ridx) cudaFree(d_ridx);
            return nullptr;
        }
    }

    if (!check_cuda(cudaMemcpy(d_packed, packed, packed_bytes, cudaMemcpyHostToDevice), "H2D packed", err_buf, err_cap) ||
        !check_cuda(cudaMemcpy(d_luts, lut4, luts_bytes, cudaMemcpyHostToDevice), "H2D luts", err_buf, err_cap) ||
        (row_indices && !check_cuda(
            cudaMemcpy(d_ridx, row_indices, static_cast<size_t>(m_rows) * sizeof(uint32_t), cudaMemcpyHostToDevice),
            "H2D row_idx", err_buf, err_cap))) {
        cudaFree(d_packed);
        cudaFree(d_luts);
        cudaFree(d_ridx);
        return nullptr;
    }

    auto* mat = new JxCudaPackedMatrix();
    mat->buf_packed = d_packed;
    mat->buf_luts = d_luts;
    mat->buf_row_idx = d_ridx;
    mat->m_rows = m_rows;
    mat->n = n;
    mat->bytes_per_snp = bytes_per_snp;
    mat->padded_n = bytes_per_snp * 4u;
    mat->use_row_indices = row_indices ? 1u : 0u;
    return mat;
}

JxCudaPackedMatrix* jx_cuda_bed2bit_create_packed_matrix_uninit(
    JxCudaBed2BitCtx* ctx,
    uint32_t bytes_per_snp,
    const float* lut4,
    uint32_t m_rows,
    uint32_t n,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || m_rows == 0u || n == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to create_packed_matrix_uninit");
        return nullptr;
    }
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) {
        return nullptr;
    }
    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        write_err(err_buf, err_cap, "bytes_per_snp mismatch in create_packed_matrix_uninit");
        return nullptr;
    }

    const size_t packed_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(bytes_per_snp);
    const size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);

    const size_t total_dev_alloc = std::max<size_t>(packed_bytes, 64u)
        + std::max<size_t>(luts_bytes, 64u)
        + 64u;
    void* d_packed = nullptr;
    void* d_luts = nullptr;
    void* d_ridx = nullptr;
    {
        std::lock_guard<std::mutex> alloc_lock(cuda_device_alloc_mutex(ctx->device_id));
        if (!cuda_check_vram_budget_delta(total_dev_alloc, err_buf, err_cap)) {
            return nullptr;
        }
        if (!check_cuda(cudaMalloc(&d_packed, std::max<size_t>(packed_bytes, 64u)), "cudaMalloc packed uninit", err_buf, err_cap) ||
            !check_cuda(cudaMalloc(&d_luts, std::max<size_t>(luts_bytes, 64u)), "cudaMalloc luts uninit", err_buf, err_cap) ||
            !check_cuda(cudaMalloc(&d_ridx, 64u), "cudaMalloc dummy row_idx", err_buf, err_cap)) {
            if (d_packed) cudaFree(d_packed);
            if (d_luts) cudaFree(d_luts);
            if (d_ridx) cudaFree(d_ridx);
            return nullptr;
        }
    }

    if (lut4 != nullptr) {
        if (!check_cuda(cudaMemcpy(d_luts, lut4, luts_bytes, cudaMemcpyHostToDevice), "H2D luts uninit", err_buf, err_cap)) {
            cudaFree(d_packed);
            cudaFree(d_luts);
            cudaFree(d_ridx);
            return nullptr;
        }
    }

    auto* mat = new JxCudaPackedMatrix();
    mat->buf_packed = d_packed;
    mat->buf_luts = d_luts;
    mat->buf_row_idx = d_ridx;
    mat->m_rows = m_rows;
    mat->n = n;
    mat->bytes_per_snp = bytes_per_snp;
    mat->padded_n = bytes_per_snp * 4u;
    mat->use_row_indices = 0u;
    return mat;
}

int jx_cuda_bed2bit_packed_matrix_write_rows(
    JxCudaPackedMatrix* mat,
    uint32_t row_start,
    uint32_t row_count,
    const uint8_t* src_packed,
    size_t src_bytes,
    char* err_buf,
    size_t err_cap
) {
    if (!mat || !src_packed) {
        write_err(err_buf, err_cap, "invalid arguments to packed_matrix_write_rows");
        return -1;
    }
    if (row_count == 0u) return 0;
    if (static_cast<uint64_t>(row_start) + static_cast<uint64_t>(row_count) > static_cast<uint64_t>(mat->m_rows)) {
        write_err(err_buf, err_cap, "row range out of bounds in packed_matrix_write_rows");
        return -2;
    }
    const size_t copy_bytes = static_cast<size_t>(row_count) * static_cast<size_t>(mat->bytes_per_snp);
    if (src_bytes < copy_bytes) {
        write_err(err_buf, err_cap, "src_packed smaller than row_count * bytes_per_snp");
        return -3;
    }
    uint8_t* dst = static_cast<uint8_t*>(mat->buf_packed) + static_cast<size_t>(row_start) * static_cast<size_t>(mat->bytes_per_snp);
    if (!check_cuda(cudaMemcpy(dst, src_packed, copy_bytes, cudaMemcpyHostToDevice), "H2D write_rows", err_buf, err_cap)) {
        return -4;
    }
    return 0;
}

int jx_cuda_bed2bit_packed_matrix_write_luts(
    JxCudaPackedMatrix* mat,
    uint32_t row_start,
    uint32_t row_count,
    const float* src_lut4,
    size_t src_floats,
    char* err_buf,
    size_t err_cap
) {
    if (!mat || !src_lut4) {
        write_err(err_buf, err_cap, "invalid arguments to packed_matrix_write_luts");
        return -1;
    }
    if (row_count == 0u) return 0;
    if (static_cast<uint64_t>(row_start) + static_cast<uint64_t>(row_count) > static_cast<uint64_t>(mat->m_rows)) {
        write_err(err_buf, err_cap, "row range out of bounds in packed_matrix_write_luts");
        return -2;
    }
    const size_t need_floats = static_cast<size_t>(row_count) * 4u;
    if (src_floats < need_floats) {
        write_err(err_buf, err_cap, "src_lut4 smaller than row_count * 4");
        return -3;
    }
    float* dst = static_cast<float*>(mat->buf_luts) + static_cast<size_t>(row_start) * 4u;
    if (!check_cuda(cudaMemcpy(dst, src_lut4, need_floats * sizeof(float), cudaMemcpyHostToDevice), "H2D write_luts", err_buf, err_cap)) {
        return -4;
    }
    return 0;
}

void jx_cuda_bed2bit_destroy_packed_matrix(JxCudaPackedMatrix* mat) {
    if (!mat) return;
    if (mat->buf_packed) cudaFree(mat->buf_packed);
    if (mat->buf_luts) cudaFree(mat->buf_luts);
    if (mat->buf_row_idx) cudaFree(mat->buf_row_idx);
    delete mat;
}

int jx_cuda_bed2bit_resident_ss_batch(
    JxCudaBed2BitCtx* ctx,
    const JxCudaPackedMatrix* mat,
    const uint32_t* sample_mults_rm,
    uint32_t padded_n,
    uint32_t k,
    uint32_t centered,
    double* out_sum_ss_f64,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !mat || !sample_mults_rm || !out_sum_ss_f64 || k == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to cuda resident_ss_batch");
        return -1;
    }
    if (mat->m_rows == 0u || mat->n == 0u) {
        for (uint32_t c = 0u; c < k; ++c) out_sum_ss_f64[c] = 0.0;
        return 0;
    }
    if (padded_n != mat->padded_n) {
        write_err(err_buf, err_cap, "padded_n mismatch in cuda resident_ss_batch");
        return -2;
    }
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) return -2;
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!ctx->drain_if_dirty_locked(err_buf, err_cap)) return -7;

    bool all_binary = true;
    for (uint32_t c = 0u; c < k && all_binary; ++c) {
        const uint32_t* src_col = sample_mults_rm + static_cast<size_t>(c) * static_cast<size_t>(padded_n);
        for (uint32_t s = 0u; s < mat->n; ++s) {
            if (src_col[s] > 1u) {
                all_binary = false;
                break;
            }
        }
    }

    const uint32_t n_blocks = std::min<uint32_t>((mat->m_rows + 3u) / 4u, 2048u);
    const uint32_t total_warps = n_blocks * 4u;
    const uint32_t n_words = (mat->bytes_per_snp + 3u) / 4u;
    const size_t partials_elems = static_cast<size_t>(total_warps) * static_cast<size_t>(k);
    const size_t partials_bytes = partials_elems * sizeof(double);

    if (all_binary) {
        const size_t mask_elems = static_cast<size_t>(k) * static_cast<size_t>(n_words) + static_cast<size_t>(k);
        const size_t mask_bytes = mask_elems * sizeof(uint32_t);
        if (!ensure_device_buffer(ctx->buf_v, ctx->cap_v, mask_bytes, err_buf, err_cap) ||
            !ensure_device_buffer(ctx->buf_out, ctx->cap_out, partials_bytes, err_buf, err_cap)) {
            return -4;
        }
        std::vector<uint32_t> host_mask(mask_elems, 0u);
        uint32_t* n_tot_dst = host_mask.data() + static_cast<size_t>(k) * static_cast<size_t>(n_words);
        for (uint32_t c = 0u; c < k; ++c) {
            const uint32_t* src_col = sample_mults_rm + static_cast<size_t>(c) * static_cast<size_t>(padded_n);
            uint32_t* col_mask = host_mask.data() + static_cast<size_t>(c) * static_cast<size_t>(n_words);
            uint32_t n_col = 0u;
            for (uint32_t s = 0u; s < mat->n; ++s) {
                if (src_col[s] != 0u) {
                    col_mask[s >> 4] |= (1u << ((s & 15u) * 2u));
                    ++n_col;
                }
            }
            n_tot_dst[c] = n_col;
        }
        if (!check_cuda(
                cudaMemcpyAsync(ctx->buf_v, host_mask.data(), mask_bytes, cudaMemcpyHostToDevice, ctx->stream),
                "H2D mask_and_ntot in resident_ss_batch", err_buf, err_cap)) {
            return -5;
        }
        bed2bit_resident_ss_batch_bin_kernel<<<n_blocks, 128, 0, ctx->stream>>>(
            static_cast<const uint8_t*>(mat->buf_packed),
            static_cast<const float4*>(mat->buf_luts),
            static_cast<const uint32_t*>(ctx->buf_v),
            static_cast<double*>(ctx->buf_out),
            mat->m_rows,
            mat->bytes_per_snp,
            mat->use_row_indices,
            centered ? 1u : 0u,
            total_warps,
            k,
            n_words,
            static_cast<const uint32_t*>(mat->buf_row_idx)
        );
    } else {
        const size_t mult_elems = static_cast<size_t>(k) * static_cast<size_t>(padded_n);
        const size_t mult_bytes = mult_elems * sizeof(uint32_t);
        if (!ensure_device_buffer(ctx->buf_v, ctx->cap_v, mult_bytes, err_buf, err_cap) ||
            !ensure_device_buffer(ctx->buf_out, ctx->cap_out, partials_bytes, err_buf, err_cap)) {
            return -4;
        }
        std::vector<uint32_t> host_mult(mult_elems, 0u);
        for (uint32_t c = 0u; c < k; ++c) {
            uint32_t* dst_col = host_mult.data() + static_cast<size_t>(c) * static_cast<size_t>(padded_n);
            const uint32_t* src_col = sample_mults_rm + static_cast<size_t>(c) * static_cast<size_t>(padded_n);
            std::memcpy(dst_col, src_col, static_cast<size_t>(mat->n) * sizeof(uint32_t));
        }
        if (!check_cuda(
                cudaMemcpyAsync(ctx->buf_v, host_mult.data(), mult_bytes, cudaMemcpyHostToDevice, ctx->stream),
                "H2D sample_mults in resident_ss_batch", err_buf, err_cap)) {
            return -5;
        }
        bed2bit_resident_ss_batch_kernel<<<n_blocks, 128, 0, ctx->stream>>>(
            static_cast<const uint8_t*>(mat->buf_packed),
            static_cast<const float4*>(mat->buf_luts),
            static_cast<const uint4*>(ctx->buf_v),
            static_cast<double*>(ctx->buf_out),
            mat->m_rows,
            mat->bytes_per_snp,
            mat->use_row_indices,
            centered ? 1u : 0u,
            total_warps,
            k,
            static_cast<const uint32_t*>(mat->buf_row_idx)
        );
    }

    std::vector<double> host_partials(partials_elems, 0.0);
    if (!check_cuda(cudaGetLastError(), "resident_ss_batch kernel launch", err_buf, err_cap) ||
        !check_cuda(
            cudaMemcpyAsync(host_partials.data(), ctx->buf_out, partials_bytes, cudaMemcpyDeviceToHost, ctx->stream),
            "D2H partials in resident_ss_batch", err_buf, err_cap) ||
        !check_cuda(cudaStreamSynchronize(ctx->stream), "sync resident_ss_batch", err_buf, err_cap)) {
        return -7;
    }

    for (uint32_t c = 0u; c < k; ++c) {
        out_sum_ss_f64[c] = 0.0;
    }
    for (uint32_t i = 0u; i < total_warps; ++i) {
        const double* row = host_partials.data() + static_cast<size_t>(i) * static_cast<size_t>(k);
        for (uint32_t c = 0u; c < k; ++c) {
            out_sum_ss_f64[c] += row[c];
        }
    }
    return 0;
}

int jx_cuda_bed2bit_resident_ss(
    JxCudaBed2BitCtx* ctx,
    const JxCudaPackedMatrix* mat,
    const uint32_t* sample_mult,
    uint32_t padded_n,
    uint32_t centered,
    double* out_sum_ss_f64,
    char* err_buf,
    size_t err_cap
) {
    return jx_cuda_bed2bit_resident_ss_batch(
        ctx, mat, sample_mult, padded_n, 1u, centered, out_sum_ss_f64, err_buf, err_cap
    );
}

int jx_cuda_bed2bit_ztz_resident(
    JxCudaBed2BitCtx* ctx,
    const JxCudaPackedMatrix* mat,
    const float* v_rm,
    uint32_t k,
    double* out_y_f64,
    uint32_t accumulate_into_out,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !mat || !v_rm || !out_y_f64 || k == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to ztz_resident");
        return -1;
    }
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) return -2;
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!ctx->drain_if_dirty_locked(err_buf, err_cap)) return -7;
    return run_ztz_on_buffers(
        ctx,
        static_cast<const uint8_t*>(mat->buf_packed),
        static_cast<const float4*>(mat->buf_luts),
        static_cast<const uint32_t*>(mat->buf_row_idx),
        mat->use_row_indices,
        mat->bytes_per_snp,
        mat->m_rows,
        mat->n,
        v_rm,
        k,
        out_y_f64,
        accumulate_into_out,
        err_buf,
        err_cap
    );
}

int jx_cuda_bed2bit_ztz_chunk(
    JxCudaBed2BitCtx* ctx,
    const uint8_t* packed,
    size_t packed_bytes,
    uint32_t bytes_per_snp,
    const uint32_t* row_indices,
    const float* lut4,
    uint32_t m_rows,
    uint32_t n,
    const float* v_rm,
    uint32_t k,
    double* out_y_f64,
    uint32_t accumulate_into_out,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !packed || !lut4 || !v_rm || !out_y_f64 || m_rows == 0u || n == 0u || k == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to ztz_chunk");
        return -1;
    }
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) return -2;
    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        write_err(err_buf, err_cap, "bytes_per_snp mismatch in ztz_chunk");
        return -3;
    }

    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!ctx->drain_if_dirty_locked(err_buf, err_cap)) return -7;

    const size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
    const size_t row_idx_bytes = row_indices ? static_cast<size_t>(m_rows) * sizeof(uint32_t) : 64u;
    ctx->max6_cache_valid = false;
    if (!ensure_device_buffer(ctx->buf_packed, ctx->cap_packed, packed_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_luts, ctx->cap_luts, luts_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_row_idx, ctx->cap_row_idx, row_idx_bytes, err_buf, err_cap)) {
        return -4;
    }

    if (!check_cuda(cudaMemcpyAsync(ctx->buf_packed, packed, packed_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D packed ztz", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_luts, lut4, luts_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D luts ztz", err_buf, err_cap) ||
        (row_indices && !check_cuda(
            cudaMemcpyAsync(ctx->buf_row_idx, row_indices, static_cast<size_t>(m_rows) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream),
            "H2D row_idx ztz", err_buf, err_cap))) {
        return -5;
    }

    return run_ztz_on_buffers(
        ctx,
        static_cast<const uint8_t*>(ctx->buf_packed),
        static_cast<const float4*>(ctx->buf_luts),
        static_cast<const uint32_t*>(ctx->buf_row_idx),
        row_indices ? 1u : 0u,
        bytes_per_snp,
        m_rows,
        n,
        v_rm,
        k,
        out_y_f64,
        accumulate_into_out,
        err_buf,
        err_cap
    );
}

static int run_cuda_gemm_fwd_on_buffers(
    JxCudaBed2BitCtx* ctx,
    const uint8_t* d_packed,
    const float4* d_luts,
    const uint32_t* d_row_idx,
    uint32_t use_row_indices,
    uint32_t bytes_per_snp,
    uint32_t m_rows,
    uint32_t n,
    const JxCudaRhsMatrix* rhs,
    float* out_y,
    const char* tag,
    char* err_buf,
    size_t err_cap
) {
    const size_t out_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(rhs->k) * sizeof(float);
    auto fail_drain = [&](int rc) -> int {
        if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
            ctx->stream_dirty = true;
        }
        return rc;
    };
    bool used_cublas = false;

    if (large_k_gemm_enabled() && rhs->k > large_k_gemm_threshold() && m_rows >= 4u && n >= 4u && ctx->cublas != nullptr) {
        const CublasApi& cublas = load_cublas_api();
        if (cublas.available) {
            const uint32_t z_stride = round_up_u32(n, 16u);
            const size_t z_row_bytes = static_cast<size_t>(z_stride) * sizeof(float);
            uint64_t free_mem = 0u;
            uint64_t total_mem = 0u;
            const uint64_t avail_bytes = query_live_vram(ctx, free_mem, total_mem)
                ? free_mem
                : ctx->max_working_set_bytes;
            const size_t max_scratch = (avail_bytes > 0u)
                ? std::min<size_t>(64ull * 1024ull * 1024ull, static_cast<size_t>(avail_bytes / 4u))
                : (64ull * 1024ull * 1024ull);
            const size_t grid_m_cap = std::max<size_t>(1u, static_cast<size_t>(ctx->max_grid_y) * 4u);
            uint32_t sub_m_cap = static_cast<uint32_t>(std::min<size_t>(
                std::min<size_t>(static_cast<size_t>(m_rows), grid_m_cap),
                std::max<size_t>(1u, max_scratch / std::max<size_t>(z_row_bytes, 1u))
            ));
            if (sub_m_cap >= 1u) {
                const size_t panel_bytes = static_cast<size_t>(sub_m_cap) * z_row_bytes;
                if (ensure_device_buffer(ctx->buf_fvlmm_panel_z, ctx->cap_fvlmm_panel_z, panel_bytes, err_buf, err_cap)) {
                    used_cublas = true;
                    const float alpha = 1.0f;
                    const float beta = 0.0f;
                    for (uint32_t row_off = 0u; row_off < m_rows; row_off += sub_m_cap) {
                        const uint32_t cur_m = std::min(sub_m_cap, m_rows - row_off);
                        BedUnpackIndexedParams up{};
                        up.M = cur_m;
                        up.M_pad = cur_m;
                        up.N = n;
                        up.bytes_per_snp = bytes_per_snp;
                        up.row_stride = z_stride;
                        up.row_offset = row_off;
                        up.use_row_indices = use_row_indices;
                        dim3 block_up(64u, 4u, 1u);
                        dim3 grid_up((bytes_per_snp + 63u) / 64u, (cur_m + 3u) / 4u, 1u);
                        bed2bit_unpack_panel_indexed_f32<<<grid_up, block_up, 0, ctx->stream>>>(
                            d_packed,
                            d_luts,
                            d_row_idx,
                            static_cast<float*>(ctx->buf_fvlmm_panel_z),
                            up
                        );
                        if (!check_cuda(cudaGetLastError(), "gemm_fwd unpack_indexed launch", err_buf, err_cap)) {
                            return fail_drain(-7);
                        }
                        if (!check_cublas(
                                cublas.sgemm(
                                    ctx->cublas,
                                    CUBLAS_OP_N,
                                    CUBLAS_OP_N,
                                    static_cast<int>(rhs->k),
                                    static_cast<int>(cur_m),
                                    static_cast<int>(n),
                                    &alpha,
                                    static_cast<const float*>(rhs->buf),
                                    static_cast<int>(rhs->k_pad),
                                    static_cast<const float*>(ctx->buf_fvlmm_panel_z),
                                    static_cast<int>(z_stride),
                                    &beta,
                                    static_cast<float*>(ctx->buf_out) + static_cast<size_t>(row_off) * static_cast<size_t>(rhs->k),
                                    static_cast<int>(rhs->k)
                                ),
                                "cublasSgemm gemm_fwd",
                                err_buf,
                                err_cap
                            )) {
                            return fail_drain(-7);
                        }
                    }
                } else if (err_buf && err_cap > 0u) {
                    err_buf[0] = '\0';
                }
            }
        }
    }

    if (!used_cublas) {
        BedGemmParams params{};
        params.M = m_rows;
        params.N = n;
        params.bytes_per_snp = bytes_per_snp;
        params.padded_n = rhs->padded_n;
        params.K = rhs->k;
        params.K_pad = rhs->k_pad;
        params.K_out_stride = rhs->k;
        params.use_row_indices = use_row_indices;
        params.n_strips = 1u;
        params.strip_rows = m_rows;

        if (rhs->k_tile == 1u) {
            bed2bit_gemv_k1<<<(m_rows + 3u) / 4u, 128, 0, ctx->stream>>>(
                d_packed,
                d_luts,
                static_cast<const float4*>(rhs->buf),
                static_cast<float*>(ctx->buf_out),
                params,
                d_row_idx
            );
        } else if (use_cuda_exact_k_fwd(rhs->k) && rhs->buf_cm != nullptr) {
            launch_fwd_exact_k_cm(
                rhs->k, ctx->stream,
                d_packed,
                d_luts,
                static_cast<const float4*>(rhs->buf_cm),
                static_cast<float*>(ctx->buf_out),
                params,
                d_row_idx
            );
        } else {
            dim3 grid(rhs->k_pad / rhs->k_tile, (m_rows + 31u) / 32u, 1u);
            launch_fwd_tile(
                rhs->k_tile, grid, ctx->stream,
                d_packed,
                d_luts,
                static_cast<const float*>(rhs->buf),
                static_cast<float*>(ctx->buf_out),
                params,
                d_row_idx
            );
        }
        if (!check_cuda(cudaGetLastError(), tag, err_buf, err_cap)) {
            return fail_drain(-7);
        }
    }

    if (!check_cuda(cudaMemcpyAsync(out_y, ctx->buf_out, out_bytes, cudaMemcpyDeviceToHost, ctx->stream), "D2H out fwd", err_buf, err_cap) ||
        !check_cuda(cudaStreamSynchronize(ctx->stream), "sync gemm_fwd", err_buf, err_cap)) {
        return fail_drain(-7);
    }
    return 0;
}

int jx_cuda_bed2bit_gemm_fwd(
    JxCudaBed2BitCtx* ctx,
    const uint8_t* packed,
    size_t packed_bytes,
    uint32_t bytes_per_snp,
    const uint32_t* row_indices,
    const float* lut4,
    uint32_t m_rows,
    uint32_t n,
    const JxCudaRhsMatrix* rhs,
    float* out_y,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !packed || !lut4 || !rhs || !out_y || m_rows == 0u || n == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to gemm_fwd");
        return -1;
    }
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) return -2;
    if (rhs->n != n) {
        write_err(err_buf, err_cap, "RHS sample dimension mismatch");
        return -2;
    }
    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        write_err(err_buf, err_cap, "bytes_per_snp mismatch");
        return -3;
    }

    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!ctx->drain_if_dirty_locked(err_buf, err_cap)) return -7;

    const size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
    const size_t row_idx_bytes = row_indices ? static_cast<size_t>(m_rows) * sizeof(uint32_t) : 64u;
    const size_t out_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(rhs->k) * sizeof(float);

    ctx->max6_cache_valid = false;
    if (!ensure_device_buffer(ctx->buf_packed, ctx->cap_packed, packed_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_luts, ctx->cap_luts, luts_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_row_idx, ctx->cap_row_idx, row_idx_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_out, ctx->cap_out, out_bytes, err_buf, err_cap)) {
        return -4;
    }

    if (!check_cuda(cudaMemcpyAsync(ctx->buf_packed, packed, packed_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D packed fwd", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_luts, lut4, luts_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D luts fwd", err_buf, err_cap) ||
        (row_indices && !check_cuda(
            cudaMemcpyAsync(ctx->buf_row_idx, row_indices, static_cast<size_t>(m_rows) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream),
            "H2D row_idx fwd", err_buf, err_cap))) {
        return -5;
    }

    return run_cuda_gemm_fwd_on_buffers(
        ctx,
        static_cast<const uint8_t*>(ctx->buf_packed),
        static_cast<const float4*>(ctx->buf_luts),
        static_cast<const uint32_t*>(ctx->buf_row_idx),
        row_indices ? 1u : 0u,
        bytes_per_snp,
        m_rows,
        n,
        rhs,
        out_y,
        "gemm_fwd kernel launch",
        err_buf,
        err_cap
    );
}

int jx_cuda_bed2bit_gemm_fwd_resident_slice(
    JxCudaBed2BitCtx* ctx,
    const JxCudaPackedMatrix* mat,
    uint32_t row_start,
    uint32_t row_count,
    const JxCudaRhsMatrix* rhs,
    float* out_y,
    size_t out_y_len,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !mat || !rhs || !out_y) {
        write_err(err_buf, err_cap, "invalid arguments to gemm_fwd_resident_slice");
        return -1;
    }
    if (row_count == 0u) return 0;
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) return -2;
    if (rhs->n != mat->n) {
        write_err(err_buf, err_cap, "RHS sample dimension mismatch in gemm_fwd_resident_slice");
        return -2;
    }
    if (static_cast<uint64_t>(row_start) + static_cast<uint64_t>(row_count) > static_cast<uint64_t>(mat->m_rows)) {
        write_err(err_buf, err_cap, "row range out of bounds in gemm_fwd_resident_slice");
        return -2;
    }
    const size_t need_elems = static_cast<size_t>(row_count) * static_cast<size_t>(rhs->k);
    if (out_y_len < need_elems) {
        write_err(err_buf, err_cap, "out_y buffer smaller than row_count * rhs->k");
        return -3;
    }

    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!ctx->drain_if_dirty_locked(err_buf, err_cap)) return -7;

    const size_t out_bytes = need_elems * sizeof(float);
    if (!ensure_device_buffer(ctx->buf_out, ctx->cap_out, out_bytes, err_buf, err_cap)) {
        return -4;
    }

    const uint8_t* slab_packed = (mat->use_row_indices == 0u)
        ? (static_cast<const uint8_t*>(mat->buf_packed) + static_cast<uint64_t>(row_start) * static_cast<uint64_t>(mat->bytes_per_snp))
        : static_cast<const uint8_t*>(mat->buf_packed);
    const float4* slab_luts = static_cast<const float4*>(mat->buf_luts) + static_cast<uint64_t>(row_start);
    const uint32_t* slab_ridx = (mat->use_row_indices != 0u)
        ? (static_cast<const uint32_t*>(mat->buf_row_idx) + static_cast<uint64_t>(row_start))
        : static_cast<const uint32_t*>(mat->buf_row_idx);

    return run_cuda_gemm_fwd_on_buffers(
        ctx,
        slab_packed,
        slab_luts,
        slab_ridx,
        mat->use_row_indices,
        mat->bytes_per_snp,
        row_count,
        mat->n,
        rhs,
        out_y,
        "gemm_fwd_resident_slice launch",
        err_buf,
        err_cap
    );
}

struct FvlmmGemmScratchPlan {
    uint32_t z_stride = 0;
    uint32_t y_stride = 0;
    uint32_t sub_m_cap = 0;
    size_t panel_z_bytes = 0;
    size_t y_rot_bytes = 0;
};

static FvlmmGemmScratchPlan plan_fvlmm_gemm_scratch(
    const JxCudaBed2BitCtx* ctx,
    uint32_t m_rows,
    uint32_t n,
    uint32_t k_merged
) {
    FvlmmGemmScratchPlan plan{};
    plan.z_stride = round_up_u32(n, 16u);
    plan.y_stride = round_up_u32(k_merged, 16u);
    const size_t per_row_bytes =
        (static_cast<size_t>(plan.z_stride) + static_cast<size_t>(plan.y_stride)) * sizeof(float);
    constexpr size_t MAX_FVLMM_SCRATCH_BYTES = 128u * 1024u * 1024u;
    const size_t mem_rows =
        (MAX_FVLMM_SCRATCH_BYTES / std::max<size_t>(per_row_bytes, 8u)) & ~static_cast<size_t>(31u);
    const size_t grid_rows =
        (static_cast<size_t>(std::max<uint32_t>(1u, ctx->max_grid_y)) * 4u) & ~static_cast<size_t>(7u);
    uint32_t sub_m_cap = static_cast<uint32_t>(std::max<size_t>(64u, std::min(mem_rows, grid_rows)));
    plan.sub_m_cap = std::min(sub_m_cap, m_rows);
    const uint32_t sub_m_alloc = round_up_u32(plan.sub_m_cap, 8u);
    plan.panel_z_bytes =
        static_cast<size_t>(sub_m_alloc) * static_cast<size_t>(plan.z_stride) * sizeof(float);
    plan.y_rot_bytes =
        static_cast<size_t>(sub_m_alloc) * static_cast<size_t>(plan.y_stride) * sizeof(float);
    return plan;
}

static bool ensure_fvlmm_merged_rhs_on_stream(
    FvlmmMergedRhsCache& cache,
    cudaStream_t stream,
    const JxCudaRhsMatrix* rhs_u_sqrtw,
    const JxCudaRhsMatrix* rhs_proj,
    uint32_t n_pad,
    uint32_t k_merged_pad,
    char* err_buf,
    size_t err_cap
) {
    if (cache.buf != nullptr && cache.rhs_u_ver == rhs_u_sqrtw->version_id &&
        cache.rhs_p_ver == rhs_proj->version_id && cache.n == rhs_u_sqrtw->n &&
        cache.n_pad == n_pad && cache.k_u == rhs_u_sqrtw->k &&
        cache.k_p == rhs_proj->k && cache.k_merged_pad == k_merged_pad) {
        return true;
    }
    const size_t need_bytes =
        static_cast<size_t>(n_pad) * static_cast<size_t>(k_merged_pad) * sizeof(float);
    if (!ensure_device_buffer(cache.buf, cache.cap, need_bytes, err_buf, err_cap)) {
        return false;
    }
    dim3 block(32u, 8u, 1u);
    dim3 grid((k_merged_pad + 31u) / 32u, (n_pad + 7u) / 8u, 1u);
    fvlmm_merge_rhs_f32<<<grid, block, 0, stream>>>(
        static_cast<const float*>(rhs_u_sqrtw->buf),
        static_cast<const float*>(rhs_proj->buf),
        static_cast<float*>(cache.buf),
        rhs_u_sqrtw->n,
        n_pad,
        rhs_u_sqrtw->k,
        rhs_u_sqrtw->k_pad,
        rhs_proj->k,
        rhs_proj->k_pad,
        k_merged_pad
    );
    if (!check_cuda(cudaGetLastError(), "fvlmm_merge_rhs_f32 launch", err_buf, err_cap)) {
        return false;
    }
    cache.rhs_u_ver = rhs_u_sqrtw->version_id;
    cache.rhs_p_ver = rhs_proj->version_id;
    cache.n = rhs_u_sqrtw->n;
    cache.n_pad = n_pad;
    cache.k_u = rhs_u_sqrtw->k;
    cache.k_p = rhs_proj->k;
    cache.k_merged_pad = k_merged_pad;
    return true;
}

static int launch_fvlmm_cublas_gemm_on_stream(
    cudaStream_t stream,
    cublasHandle_t cublas_handle,
    const uint8_t* buf_packed,
    const float4* buf_luts,
    const uint32_t* buf_row_idx,
    double* buf_d_out,
    float* buf_proj_out,
    float* buf_panel_z,
    float* buf_y_rot,
    const float* buf_rhs_merged,
    const FvlmmGemmScratchPlan& plan,
    uint32_t use_row_indices,
    uint32_t bytes_per_snp,
    uint32_t m_rows,
    uint32_t n,
    uint32_t k_rot,
    uint32_t k_proj,
    const std::vector<JxCudaRhsColStrip>* rhs_strips,
    char* err_buf,
    size_t err_cap,
    cudaEvent_t ev_unpack = nullptr,
    cudaEvent_t ev_sgemm = nullptr,
    cudaEvent_t ev_sumsq = nullptr
) {
    const CublasApi& cublas = load_cublas_api();
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const bool record_single_panel = (plan.sub_m_cap >= m_rows);
    const bool use_strips = (rhs_strips != nullptr && !rhs_strips->empty());
    for (uint32_t row_off = 0u; row_off < m_rows; row_off += plan.sub_m_cap) {
        const uint32_t cur_m = std::min(plan.sub_m_cap, m_rows - row_off);
        const uint32_t cur_m_aligned = round_up_u32(cur_m, 8u);

        BedUnpackIndexedParams up{};
        up.M = cur_m;
        up.M_pad = cur_m_aligned;
        up.N = n;
        up.bytes_per_snp = bytes_per_snp;
        up.row_stride = plan.z_stride;
        up.row_offset = row_off;
        up.use_row_indices = use_row_indices;
        dim3 block_up(64u, 4u, 1u);
        dim3 grid_up((bytes_per_snp + 63u) / 64u, (cur_m_aligned + 3u) / 4u, 1u);
        bed2bit_unpack_panel_indexed_f32<<<grid_up, block_up, 0, stream>>>(
            buf_packed, buf_luts, buf_row_idx, buf_panel_z, up
        );
        if (!check_cuda(cudaGetLastError(), "fvlmm unpack_indexed launch", err_buf, err_cap)) {
            return -6;
        }
        if (record_single_panel && ev_unpack != nullptr) {
            (void)cudaEventRecord(ev_unpack, stream);
        }

        // Row-major Y_merged[cur_m_aligned, y_stride] = panel_Z[cur_m_aligned, z_stride] @ rhs_merged[z_stride, y_stride]
        // Viewed in col-major: Y_cm[y_stride, cur_m_aligned] = rhs_cm[y_stride, z_stride] @ panel_Z_cm[z_stride, cur_m_aligned]
        if (use_strips) {
            for (const JxCudaRhsColStrip& st : *rhs_strips) {
                const uint32_t r_len_aligned =
                    std::min(round_up_u32(st.row_len, 8u), plan.z_stride - st.row_start);
                const float* a_ptr =
                    buf_rhs_merged + static_cast<size_t>(st.row_start) * static_cast<size_t>(plan.y_stride) + st.col_start;
                const float* b_ptr = buf_panel_z + st.row_start;
                float* c_ptr = buf_y_rot + st.col_start;
                if (!check_cublas(
                        cublas.sgemm(
                            cublas_handle,
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            static_cast<int>(st.col_len),
                            static_cast<int>(cur_m_aligned),
                            static_cast<int>(r_len_aligned),
                            &alpha,
                            a_ptr,
                            static_cast<int>(plan.y_stride),
                            b_ptr,
                            static_cast<int>(plan.z_stride),
                            &beta,
                            c_ptr,
                            static_cast<int>(plan.y_stride)
                        ),
                        "cublasSgemm FvLMM strip", err_buf, err_cap)) {
                    return -6;
                }
            }
            if (k_proj > 0u) {
                if (!check_cublas(
                        cublas.sgemm(
                            cublas_handle,
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            static_cast<int>(k_proj),
                            static_cast<int>(cur_m_aligned),
                            static_cast<int>(plan.z_stride),
                            &alpha,
                            buf_rhs_merged + k_rot,
                            static_cast<int>(plan.y_stride),
                            buf_panel_z,
                            static_cast<int>(plan.z_stride),
                            &beta,
                            buf_y_rot + k_rot,
                            static_cast<int>(plan.y_stride)
                        ),
                        "cublasSgemm FvLMM proj", err_buf, err_cap)) {
                    return -6;
                }
            }
        } else {
            if (!check_cublas(
                    cublas.sgemm(
                        cublas_handle,
                        CUBLAS_OP_N,
                        CUBLAS_OP_N,
                        static_cast<int>(plan.y_stride),
                        static_cast<int>(cur_m_aligned),
                        static_cast<int>(plan.z_stride),
                        &alpha,
                        buf_rhs_merged,
                        static_cast<int>(plan.y_stride),
                        buf_panel_z,
                        static_cast<int>(plan.z_stride),
                        &beta,
                        buf_y_rot,
                        static_cast<int>(plan.y_stride)
                    ),
                    "cublasSgemm FvLMM", err_buf, err_cap)) {
                return -6;
            }
        }
        if (record_single_panel && ev_sgemm != nullptr) {
            (void)cudaEventRecord(ev_sgemm, stream);
        }

        BedPanelRowSumSqParams ss{};
        ss.M = cur_m;
        ss.K = k_rot;
        ss.K_proj = k_proj;
        ss.row_stride = plan.y_stride;
        ss.out_offset = row_off;
        bed2bit_panel_row_sumsq_f64<<<(cur_m + 3u) / 4u, 128, 0, stream>>>(
            buf_y_rot, buf_d_out, buf_proj_out, ss
        );
        if (!check_cuda(cudaGetLastError(), "fvlmm panel_row_sumsq launch", err_buf, err_cap)) {
            return -6;
        }
        if (record_single_panel && ev_sumsq != nullptr) {
            (void)cudaEventRecord(ev_sumsq, stream);
        }
    }
    return 0;
}

int jx_cuda_bed2bit_fvlmm_fused_stats(
    JxCudaBed2BitCtx* ctx,
    const uint8_t* packed,
    size_t packed_bytes,
    uint32_t bytes_per_snp,
    const uint32_t* row_indices,
    const float* lut4,
    uint32_t m_rows,
    uint32_t n,
    const JxCudaRhsMatrix* rhs_u_sqrtw,
    const JxCudaRhsMatrix* rhs_proj,
    double* out_d_f64,
    float* out_proj_f32,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !packed || !lut4 || !rhs_u_sqrtw || !rhs_proj || !out_d_f64 || !out_proj_f32 ||
        m_rows == 0u || n == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to fvlmm_fused_stats");
        return -1;
    }
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) return -2;
    if (rhs_u_sqrtw->n != n || rhs_proj->n != n || rhs_u_sqrtw->k_tile == 1u) {
        write_err(err_buf, err_cap, "RHS dimension mismatch in fvlmm_fused_stats");
        return -2;
    }
    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        write_err(err_buf, err_cap, "bytes_per_snp mismatch in fvlmm_fused_stats");
        return -3;
    }

    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!ctx->drain_if_dirty_locked(err_buf, err_cap)) {
        return -7;
    }

    const CublasApi& cublas = load_cublas_api();
    const bool use_gemm =
        fvlmm_gpu_gemm_enabled() && cublas.available && (ctx->cublas != nullptr) && (rhs_u_sqrtw->k >= 32u);

    const uint32_t n_k_tiles = use_gemm ? 1u : (rhs_u_sqrtw->k_pad / rhs_u_sqrtw->k_tile);
    const size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
    const size_t row_idx_bytes = row_indices ? static_cast<size_t>(m_rows) * sizeof(uint32_t) : 64u;
    const size_t d_partials_elems = static_cast<size_t>(m_rows) * static_cast<size_t>(n_k_tiles);
    const size_t d_out_bytes = use_gemm
        ? (static_cast<size_t>(m_rows) * sizeof(double))
        : (d_partials_elems * sizeof(float));
    const size_t proj_out_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(rhs_proj->k) * sizeof(float);

    FvlmmGemmScratchPlan gemm_plan{};
    if (use_gemm) {
        gemm_plan = plan_fvlmm_gemm_scratch(ctx, m_rows, n, rhs_u_sqrtw->k + rhs_proj->k);
    }

    ctx->max6_cache_valid = false;
    if (!ensure_device_buffer(ctx->buf_packed, ctx->cap_packed, packed_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_luts, ctx->cap_luts, luts_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_row_idx, ctx->cap_row_idx, row_idx_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_out, ctx->cap_out, d_out_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_t, ctx->cap_t, proj_out_bytes, err_buf, err_cap) ||
        (use_gemm &&
         (!ensure_device_buffer(ctx->buf_fvlmm_panel_z, ctx->cap_fvlmm_panel_z, gemm_plan.panel_z_bytes, err_buf, err_cap) ||
          !ensure_device_buffer(ctx->buf_fvlmm_y_rot, ctx->cap_fvlmm_y_rot, gemm_plan.y_rot_bytes, err_buf, err_cap)))) {
        return -4;
    }

    auto fail_drain = [&](int rc) -> int {
        cudaError_t sync_err = cudaStreamSynchronize(ctx->stream);
        if (sync_err == cudaSuccess) {
            ctx->stream_dirty = false;
        } else {
            ctx->stream_dirty = true;
            if (err_buf && err_cap > 0 && err_buf[0] == '\0') {
                check_cuda(sync_err, "drain ctx stream on fvlmm error", err_buf, err_cap);
            }
        }
        return rc;
    };

    if (use_gemm &&
        !ensure_fvlmm_merged_rhs_on_stream(
            ctx->fvlmm_merged_rhs, ctx->stream, rhs_u_sqrtw, rhs_proj,
            gemm_plan.z_stride, gemm_plan.y_stride, err_buf, err_cap)) {
        return fail_drain(-4);
    }

    if (!check_cuda(cudaMemcpyAsync(ctx->buf_packed, packed, packed_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D packed fvlmm", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_luts, lut4, luts_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D luts fvlmm", err_buf, err_cap) ||
        (row_indices && !check_cuda(
            cudaMemcpyAsync(ctx->buf_row_idx, row_indices, static_cast<size_t>(m_rows) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream),
            "H2D row_idx fvlmm", err_buf, err_cap))) {
        return fail_drain(-5);
    }

    const uint32_t use_ridx = row_indices ? 1u : 0u;
    if (use_gemm) {
        int rc = launch_fvlmm_cublas_gemm_on_stream(
            ctx->stream,
            ctx->cublas,
            static_cast<const uint8_t*>(ctx->buf_packed),
            static_cast<const float4*>(ctx->buf_luts),
            static_cast<const uint32_t*>(ctx->buf_row_idx),
            static_cast<double*>(ctx->buf_out),
            static_cast<float*>(ctx->buf_t),
            static_cast<float*>(ctx->buf_fvlmm_panel_z),
            static_cast<float*>(ctx->buf_fvlmm_y_rot),
            static_cast<const float*>(ctx->fvlmm_merged_rhs.buf),
            gemm_plan,
            use_ridx,
            bytes_per_snp,
            m_rows,
            n,
            rhs_u_sqrtw->k,
            rhs_proj->k,
            &rhs_u_sqrtw->gemm_strips,
            err_buf,
            err_cap
        );
        if (rc != 0) {
            return fail_drain(rc);
        }
    } else {
        BedGemmParams p_sumsq{};
        p_sumsq.M = m_rows;
        p_sumsq.N = n;
        p_sumsq.bytes_per_snp = bytes_per_snp;
        p_sumsq.padded_n = rhs_u_sqrtw->padded_n;
        p_sumsq.K = rhs_u_sqrtw->k;
        p_sumsq.K_pad = rhs_u_sqrtw->k_pad;
        p_sumsq.K_out_stride = n_k_tiles;
        p_sumsq.use_row_indices = use_ridx;
        p_sumsq.n_strips = 1u;
        p_sumsq.strip_rows = m_rows;

        dim3 grid_sumsq(n_k_tiles, (m_rows + 31u) / 32u, 1u);
        launch_sumsq_tile(
            rhs_u_sqrtw->k_tile, grid_sumsq, ctx->stream,
            static_cast<const uint8_t*>(ctx->buf_packed),
            static_cast<const float4*>(ctx->buf_luts),
            static_cast<const float*>(rhs_u_sqrtw->buf),
            static_cast<float*>(ctx->buf_out),
            p_sumsq,
            static_cast<const uint32_t*>(ctx->buf_row_idx)
        );

        BedGemmParams p_proj{};
        p_proj.M = m_rows;
        p_proj.N = n;
        p_proj.bytes_per_snp = bytes_per_snp;
        p_proj.padded_n = rhs_proj->padded_n;
        p_proj.K = rhs_proj->k;
        p_proj.K_pad = rhs_proj->k_pad;
        p_proj.K_out_stride = rhs_proj->k;
        p_proj.use_row_indices = use_ridx;
        p_proj.n_strips = 1u;
        p_proj.strip_rows = m_rows;

        if (rhs_proj->k_tile == 1u) {
            bed2bit_gemv_k1<<<(m_rows + 3u) / 4u, 128, 0, ctx->stream>>>(
                static_cast<const uint8_t*>(ctx->buf_packed),
                static_cast<const float4*>(ctx->buf_luts),
                static_cast<const float4*>(rhs_proj->buf),
                static_cast<float*>(ctx->buf_t),
                p_proj,
                static_cast<const uint32_t*>(ctx->buf_row_idx)
            );
        } else if (use_cuda_exact_k_fwd(rhs_proj->k) && rhs_proj->buf_cm != nullptr) {
            launch_fwd_exact_k_cm(
                rhs_proj->k, ctx->stream,
                static_cast<const uint8_t*>(ctx->buf_packed),
                static_cast<const float4*>(ctx->buf_luts),
                static_cast<const float4*>(rhs_proj->buf_cm),
                static_cast<float*>(ctx->buf_t),
                p_proj,
                static_cast<const uint32_t*>(ctx->buf_row_idx)
            );
        } else {
            dim3 grid_proj(rhs_proj->k_pad / rhs_proj->k_tile, (m_rows + 31u) / 32u, 1u);
            launch_fwd_tile(
                rhs_proj->k_tile, grid_proj, ctx->stream,
                static_cast<const uint8_t*>(ctx->buf_packed),
                static_cast<const float4*>(ctx->buf_luts),
                static_cast<const float*>(rhs_proj->buf),
                static_cast<float*>(ctx->buf_t),
                p_proj,
                static_cast<const uint32_t*>(ctx->buf_row_idx)
            );
        }
    }

    if (use_gemm) {
        if (!check_cuda(cudaGetLastError(), "fvlmm_fused_stats launch", err_buf, err_cap) ||
            !check_cuda(cudaMemcpyAsync(out_d_f64, ctx->buf_out, d_out_bytes, cudaMemcpyDeviceToHost, ctx->stream), "D2H d_f64", err_buf, err_cap) ||
            !check_cuda(cudaMemcpyAsync(out_proj_f32, ctx->buf_t, proj_out_bytes, cudaMemcpyDeviceToHost, ctx->stream), "D2H proj_out", err_buf, err_cap)) {
            return fail_drain(-7);
        }
        if (!check_cuda(cudaStreamSynchronize(ctx->stream), "sync fvlmm_fused_stats", err_buf, err_cap)) {
            ctx->stream_dirty = true;
            return -7;
        }
    } else {
        ctx->host_d_partials.resize(d_partials_elems);
        if (!check_cuda(cudaGetLastError(), "fvlmm_fused_stats launch", err_buf, err_cap) ||
            !check_cuda(cudaMemcpyAsync(ctx->host_d_partials.data(), ctx->buf_out, d_out_bytes, cudaMemcpyDeviceToHost, ctx->stream), "D2H d_partials", err_buf, err_cap) ||
            !check_cuda(cudaMemcpyAsync(out_proj_f32, ctx->buf_t, proj_out_bytes, cudaMemcpyDeviceToHost, ctx->stream), "D2H proj_out", err_buf, err_cap)) {
            return fail_drain(-7);
        }
        if (!check_cuda(cudaStreamSynchronize(ctx->stream), "sync fvlmm_fused_stats", err_buf, err_cap)) {
            ctx->stream_dirty = true;
            return -7;
        }

        const float* p_src = ctx->host_d_partials.data();
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const float* row = p_src + static_cast<size_t>(r) * static_cast<size_t>(n_k_tiles);
            double acc = 0.0;
            for (uint32_t t = 0u; t < n_k_tiles; ++t) {
                acc += static_cast<double>(row[t]);
            }
            out_d_f64[r] = acc;
        }
    }
    return 0;
}

JxCudaFvlmmAsync* jx_cuda_bed2bit_fvlmm_async_create(void) {
    // Defer cudaStreamCreate until submit binds ctx->device_id so streams are
    // always created on the target GPU.
    return new JxCudaFvlmmAsync();
}

void jx_cuda_bed2bit_fvlmm_async_destroy(JxCudaFvlmmAsync* st) {
    if (!st) return;
    const CublasApi& cublas = load_cublas_api();
    for (int i = 0; i < 2; ++i) {
        JxCudaFvlmmAsyncSlot& slot = st->slots[i];
        bool dev_ok = true;
        if (slot.device_id >= 0) {
            dev_ok = (cudaSetDevice(slot.device_id) == cudaSuccess);
        }
        if (slot.stream) {
            if (!dev_ok || cudaStreamSynchronize(slot.stream) != cudaSuccess) {
                // Stream could not be confirmed drained; skip freeing this slot's
                // device/pinned buffers, cuBLAS handle, and stream to avoid DMA UAF.
                continue;
            }
        }
        if (slot.cublas && cublas.destroy) {
            cublas.destroy(slot.cublas);
            slot.cublas = nullptr;
        }
        if (slot.ev_start) { cudaEventDestroy(slot.ev_start); slot.ev_start = nullptr; }
        if (slot.ev_h2d) { cudaEventDestroy(slot.ev_h2d); slot.ev_h2d = nullptr; }
        if (slot.ev_unpack) { cudaEventDestroy(slot.ev_unpack); slot.ev_unpack = nullptr; }
        if (slot.ev_sgemm) { cudaEventDestroy(slot.ev_sgemm); slot.ev_sgemm = nullptr; }
        if (slot.ev_sumsq) { cudaEventDestroy(slot.ev_sumsq); slot.ev_sumsq = nullptr; }
        if (slot.ev_end) { cudaEventDestroy(slot.ev_end); slot.ev_end = nullptr; }
        if (slot.stream) {
            cudaStreamDestroy(slot.stream);
            slot.stream = nullptr;
        }
        if (slot.buf_packed) cudaFree(slot.buf_packed);
        if (slot.buf_luts) cudaFree(slot.buf_luts);
        if (slot.buf_row_idx) cudaFree(slot.buf_row_idx);
        if (slot.buf_d_partials) cudaFree(slot.buf_d_partials);
        if (slot.buf_proj_out) cudaFree(slot.buf_proj_out);
        if (slot.buf_panel_z) cudaFree(slot.buf_panel_z);
        if (slot.buf_y_rot) cudaFree(slot.buf_y_rot);
        if (slot.merged_rhs.buf) cudaFree(slot.merged_rhs.buf);
        if (slot.host_packed) cudaFreeHost(slot.host_packed);
        if (slot.host_luts) cudaFreeHost(slot.host_luts);
        if (slot.host_row_idx) cudaFreeHost(slot.host_row_idx);
        if (slot.host_d_partials) cudaFreeHost(slot.host_d_partials);
        if (slot.host_proj_out) cudaFreeHost(slot.host_proj_out);
    }
    if (st->timing_chunks > 0u) {
        const double total_s = st->timing_total_ms * 1e-3;
        auto pct = [&](double ms) -> double {
            return (st->timing_total_ms > 0.0) ? (ms * 100.0 / st->timing_total_ms) : 0.0;
        };
        std::fprintf(
            stderr,
            "FvLMM CUDA events: h2d=%.3fs (%.1f%%), unpack=%.3fs (%.1f%%), sgemm=%.3fs (%.1f%%), sumsq=%.3fs (%.1f%%), proj_d2h=%.3fs (%.1f%%), total=%.3fs, chunks=%llu\n",
            st->timing_h2d_ms * 1e-3,
            pct(st->timing_h2d_ms),
            st->timing_unpack_ms * 1e-3,
            pct(st->timing_unpack_ms),
            st->timing_sgemm_ms * 1e-3,
            pct(st->timing_sgemm_ms),
            st->timing_sumsq_ms * 1e-3,
            pct(st->timing_sumsq_ms),
            st->timing_proj_d2h_ms * 1e-3,
            pct(st->timing_proj_d2h_ms),
            total_s,
            static_cast<unsigned long long>(st->timing_chunks)
        );
    }
    delete st;
}

int jx_cuda_bed2bit_fvlmm_async_submit(
    JxCudaBed2BitCtx* ctx,
    JxCudaFvlmmAsync* st,
    uint32_t slot_idx,
    const uint8_t* packed,
    size_t packed_bytes,
    uint32_t bytes_per_snp,
    const uint32_t* row_indices,
    const float* lut4,
    uint32_t m_rows,
    uint32_t n,
    const JxCudaRhsMatrix* rhs_u_sqrtw,
    const JxCudaRhsMatrix* rhs_proj,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !st || !packed || !lut4 || !rhs_u_sqrtw || !rhs_proj || m_rows == 0u || n == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to fvlmm_async_submit");
        return -1;
    }
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) return -2;
    if (rhs_u_sqrtw->n != n || rhs_proj->n != n || rhs_u_sqrtw->k_tile == 1u) {
        write_err(err_buf, err_cap, "RHS dimension mismatch in fvlmm_async_submit");
        return -2;
    }
    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        write_err(err_buf, err_cap, "bytes_per_snp mismatch in fvlmm_async_submit");
        return -3;
    }

    const CublasApi& cublas = load_cublas_api();
    JxCudaFvlmmAsyncSlot& slot = st->slots[slot_idx & 1u];
    if (slot.stream == nullptr) {
        if (!check_cuda(cudaStreamCreate(&slot.stream), "cudaStreamCreate fvlmm async", err_buf, err_cap)) {
            return -4;
        }
        slot.device_id = ctx->device_id;
        if (cublas.available) {
            cublasHandle_t handle = nullptr;
            if (cublas.create(&handle) == CUBLAS_STATUS_SUCCESS &&
                cublas.set_stream(handle, slot.stream) == CUBLAS_STATUS_SUCCESS) {
                slot.cublas = handle;
            } else if (handle) {
                cublas.destroy(handle);
            }
        }
    } else if (slot.device_id != ctx->device_id) {
        write_err(err_buf, err_cap, "FvLMM async slot bound to a different CUDA device");
        return -2;
    }
    if (slot.in_flight || slot.stream_dirty) {
        if (!check_cuda(cudaStreamSynchronize(slot.stream), "sync fvlmm_async_submit", err_buf, err_cap)) {
            return -7;
        }
        slot.in_flight = false;
        slot.stream_dirty = false;
    }

    const bool use_gemm =
        fvlmm_gpu_gemm_enabled() && cublas.available && (slot.cublas != nullptr) && (rhs_u_sqrtw->k >= 32u);

    const uint32_t n_k_tiles = use_gemm ? 1u : (rhs_u_sqrtw->k_pad / rhs_u_sqrtw->k_tile);
    const size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
    const size_t row_idx_bytes = row_indices ? static_cast<size_t>(m_rows) * sizeof(uint32_t) : 64u;
    const size_t d_partials_elems = static_cast<size_t>(m_rows) * static_cast<size_t>(n_k_tiles);
    const size_t d_out_bytes = use_gemm
        ? (static_cast<size_t>(m_rows) * sizeof(double))
        : (d_partials_elems * sizeof(float));
    const size_t proj_out_elems = static_cast<size_t>(m_rows) * static_cast<size_t>(rhs_proj->k);
    const size_t proj_out_bytes = proj_out_elems * sizeof(float);

    FvlmmGemmScratchPlan gemm_plan{};
    if (use_gemm) {
        gemm_plan = plan_fvlmm_gemm_scratch(ctx, m_rows, n, rhs_u_sqrtw->k + rhs_proj->k);
    }

    if (!ensure_device_buffer(slot.buf_packed, slot.cap_packed, packed_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(slot.buf_luts, slot.cap_luts, luts_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(slot.buf_row_idx, slot.cap_row_idx, row_idx_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(slot.buf_d_partials, slot.cap_d_partials, d_out_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(slot.buf_proj_out, slot.cap_proj_out, proj_out_bytes, err_buf, err_cap) ||
        (use_gemm &&
         (!ensure_device_buffer(slot.buf_panel_z, slot.cap_panel_z, gemm_plan.panel_z_bytes, err_buf, err_cap) ||
          !ensure_device_buffer(slot.buf_y_rot, slot.cap_y_rot, gemm_plan.y_rot_bytes, err_buf, err_cap))) ||
        !ensure_pinned_host_buffer(slot.host_luts, slot.cap_host_luts, luts_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(slot.host_d_partials, slot.cap_host_d_partials, d_out_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(slot.host_proj_out, slot.cap_host_proj_out, proj_out_bytes, err_buf, err_cap)) {
        return -4;
    }

    constexpr size_t MAX_PINNED_PACKED_BYTES = 64u * 1024u * 1024u;
    const void* packed_h2d_src = packed;
    if (packed_bytes <= MAX_PINNED_PACKED_BYTES &&
        ensure_pinned_host_buffer(slot.host_packed, slot.cap_host_packed, packed_bytes, err_buf, err_cap)) {
        std::memcpy(slot.host_packed, packed, packed_bytes);
        packed_h2d_src = slot.host_packed;
    }
    std::memcpy(slot.host_luts, lut4, luts_bytes);
    const void* ridx_h2d_src = nullptr;
    if (row_indices) {
        const size_t copy_ridx = static_cast<size_t>(m_rows) * sizeof(uint32_t);
        if (!ensure_pinned_host_buffer(slot.host_row_idx, slot.cap_host_row_idx, copy_ridx, err_buf, err_cap)) {
            return -4;
        }
        std::memcpy(slot.host_row_idx, row_indices, copy_ridx);
        ridx_h2d_src = slot.host_row_idx;
    }

    auto fail_drain = [&](int rc) -> int {
        cudaError_t sync_err = cudaStreamSynchronize(slot.stream);
        if (sync_err == cudaSuccess) {
            slot.in_flight = false;
            slot.stream_dirty = false;
        } else {
            slot.in_flight = false;
            slot.stream_dirty = true;
            if (err_buf && err_cap > 0 && err_buf[0] == '\0') {
                check_cuda(sync_err, "drain fvlmm_async_submit stream", err_buf, err_cap);
            }
        }
        return rc;
    };

    if (use_gemm &&
        !ensure_fvlmm_merged_rhs_on_stream(
            slot.merged_rhs, slot.stream, rhs_u_sqrtw, rhs_proj,
            gemm_plan.z_stride, gemm_plan.y_stride, err_buf, err_cap)) {
        return fail_drain(-4);
    }

    const bool want_timing = fvlmm_cuda_stage_timing_enabled();
    bool timing_ready = false;
    if (want_timing) {
        if (!slot.ev_start) (void)cudaEventCreate(&slot.ev_start);
        if (!slot.ev_h2d) (void)cudaEventCreate(&slot.ev_h2d);
        if (!slot.ev_unpack) (void)cudaEventCreate(&slot.ev_unpack);
        if (!slot.ev_sgemm) (void)cudaEventCreate(&slot.ev_sgemm);
        if (!slot.ev_sumsq) (void)cudaEventCreate(&slot.ev_sumsq);
        if (!slot.ev_end) (void)cudaEventCreate(&slot.ev_end);
        timing_ready = (slot.ev_start && slot.ev_h2d && slot.ev_unpack &&
                        slot.ev_sgemm && slot.ev_sumsq && slot.ev_end);
    }
    if (timing_ready) {
        (void)cudaEventRecord(slot.ev_start, slot.stream);
    }

    if (!check_cuda(cudaMemcpyAsync(slot.buf_packed, packed_h2d_src, packed_bytes, cudaMemcpyHostToDevice, slot.stream), "H2D packed async", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(slot.buf_luts, slot.host_luts, luts_bytes, cudaMemcpyHostToDevice, slot.stream), "H2D luts async", err_buf, err_cap) ||
        (ridx_h2d_src && !check_cuda(
            cudaMemcpyAsync(slot.buf_row_idx, ridx_h2d_src, static_cast<size_t>(m_rows) * sizeof(uint32_t), cudaMemcpyHostToDevice, slot.stream),
            "H2D row_idx async", err_buf, err_cap))) {
        return fail_drain(-5);
    }
    if (timing_ready) {
        (void)cudaEventRecord(slot.ev_h2d, slot.stream);
    }

    const uint32_t use_ridx = row_indices ? 1u : 0u;
    bool recorded_gemm_events = false;
    if (use_gemm) {
        recorded_gemm_events = timing_ready && (gemm_plan.sub_m_cap >= m_rows);
        int rc = launch_fvlmm_cublas_gemm_on_stream(
            slot.stream,
            slot.cublas,
            static_cast<const uint8_t*>(slot.buf_packed),
            static_cast<const float4*>(slot.buf_luts),
            static_cast<const uint32_t*>(slot.buf_row_idx),
            static_cast<double*>(slot.buf_d_partials),
            static_cast<float*>(slot.buf_proj_out),
            static_cast<float*>(slot.buf_panel_z),
            static_cast<float*>(slot.buf_y_rot),
            static_cast<const float*>(slot.merged_rhs.buf),
            gemm_plan,
            use_ridx,
            bytes_per_snp,
            m_rows,
            n,
            rhs_u_sqrtw->k,
            rhs_proj->k,
            &rhs_u_sqrtw->gemm_strips,
            err_buf,
            err_cap,
            recorded_gemm_events ? slot.ev_unpack : nullptr,
            recorded_gemm_events ? slot.ev_sgemm : nullptr,
            recorded_gemm_events ? slot.ev_sumsq : nullptr
        );
        if (rc != 0) {
            return fail_drain(rc);
        }
    } else {
        BedGemmParams p_sumsq{};
        p_sumsq.M = m_rows;
        p_sumsq.N = n;
        p_sumsq.bytes_per_snp = bytes_per_snp;
        p_sumsq.padded_n = rhs_u_sqrtw->padded_n;
        p_sumsq.K = rhs_u_sqrtw->k;
        p_sumsq.K_pad = rhs_u_sqrtw->k_pad;
        p_sumsq.K_out_stride = n_k_tiles;
        p_sumsq.use_row_indices = use_ridx;
        p_sumsq.n_strips = 1u;
        p_sumsq.strip_rows = m_rows;

        dim3 grid_sumsq(n_k_tiles, (m_rows + 31u) / 32u, 1u);
        launch_sumsq_tile(
            rhs_u_sqrtw->k_tile, grid_sumsq, slot.stream,
            static_cast<const uint8_t*>(slot.buf_packed),
            static_cast<const float4*>(slot.buf_luts),
            static_cast<const float*>(rhs_u_sqrtw->buf),
            static_cast<float*>(slot.buf_d_partials),
            p_sumsq,
            static_cast<const uint32_t*>(slot.buf_row_idx)
        );

        BedGemmParams p_proj{};
        p_proj.M = m_rows;
        p_proj.N = n;
        p_proj.bytes_per_snp = bytes_per_snp;
        p_proj.padded_n = rhs_proj->padded_n;
        p_proj.K = rhs_proj->k;
        p_proj.K_pad = rhs_proj->k_pad;
        p_proj.K_out_stride = rhs_proj->k;
        p_proj.use_row_indices = use_ridx;
        p_proj.n_strips = 1u;
        p_proj.strip_rows = m_rows;

        if (rhs_proj->k_tile == 1u) {
            bed2bit_gemv_k1<<<(m_rows + 3u) / 4u, 128, 0, slot.stream>>>(
                static_cast<const uint8_t*>(slot.buf_packed),
                static_cast<const float4*>(slot.buf_luts),
                static_cast<const float4*>(rhs_proj->buf),
                static_cast<float*>(slot.buf_proj_out),
                p_proj,
                static_cast<const uint32_t*>(slot.buf_row_idx)
            );
        } else if (use_cuda_exact_k_fwd(rhs_proj->k) && rhs_proj->buf_cm != nullptr) {
            launch_fwd_exact_k_cm(
                rhs_proj->k, slot.stream,
                static_cast<const uint8_t*>(slot.buf_packed),
                static_cast<const float4*>(slot.buf_luts),
                static_cast<const float4*>(rhs_proj->buf_cm),
                static_cast<float*>(slot.buf_proj_out),
                p_proj,
                static_cast<const uint32_t*>(slot.buf_row_idx)
            );
        } else {
            dim3 grid_proj(rhs_proj->k_pad / rhs_proj->k_tile, (m_rows + 31u) / 32u, 1u);
            launch_fwd_tile(
                rhs_proj->k_tile, grid_proj, slot.stream,
                static_cast<const uint8_t*>(slot.buf_packed),
                static_cast<const float4*>(slot.buf_luts),
                static_cast<const float*>(rhs_proj->buf),
                static_cast<float*>(slot.buf_proj_out),
                p_proj,
                static_cast<const uint32_t*>(slot.buf_row_idx)
            );
        }
    }

    if (!check_cuda(cudaGetLastError(), "fvlmm_async_submit launch", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(slot.host_d_partials, slot.buf_d_partials, d_out_bytes, cudaMemcpyDeviceToHost, slot.stream), "D2H d_partials async", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(slot.host_proj_out, slot.buf_proj_out, proj_out_bytes, cudaMemcpyDeviceToHost, slot.stream), "D2H proj_out async", err_buf, err_cap)) {
        return fail_drain(-7);
    }
    if (timing_ready) {
        (void)cudaEventRecord(slot.ev_end, slot.stream);
    }

    slot.in_flight = true;
    slot.stream_dirty = false;
    slot.used_gemm_path = use_gemm;
    slot.timing_recorded = timing_ready;
    slot.timing_has_gemm_events = recorded_gemm_events;
    slot.m_rows = m_rows;
    slot.n_k_tiles = n_k_tiles;
    slot.proj_k = rhs_proj->k;
    return 0;
}

int jx_cuda_bed2bit_fvlmm_async_wait(
    JxCudaFvlmmAsync* st,
    uint32_t slot_idx,
    double* out_d_f64,
    size_t out_d_len,
    float* out_proj_f32,
    size_t out_proj_len,
    char* err_buf,
    size_t err_cap
) {
    if (!st || !out_d_f64 || !out_proj_f32) {
        write_err(err_buf, err_cap, "invalid arguments to fvlmm_async_wait");
        return -1;
    }
    JxCudaFvlmmAsyncSlot& slot = st->slots[slot_idx & 1u];
    if (!slot.in_flight) {
        write_err(err_buf, err_cap, "no in-flight stream work in slot");
        return -2;
    }
    if (slot.device_id >= 0 && !bind_cuda_device(slot.device_id, err_buf, err_cap)) {
        return -2;
    }
    if (!check_cuda(cudaStreamSynchronize(slot.stream), "sync fvlmm_async_wait", err_buf, err_cap)) {
        slot.stream_dirty = true;
        return -7;
    }
    slot.in_flight = false;
    slot.stream_dirty = false;
    if (slot.timing_recorded) {
        float ms_h2d = 0.0f;
        float ms_total = 0.0f;
        if (cudaEventElapsedTime(&ms_h2d, slot.ev_start, slot.ev_h2d) == cudaSuccess &&
            cudaEventElapsedTime(&ms_total, slot.ev_start, slot.ev_end) == cudaSuccess) {
            st->timing_h2d_ms += static_cast<double>(ms_h2d);
            st->timing_total_ms += static_cast<double>(ms_total);
            if (slot.timing_has_gemm_events) {
                float ms_unpack = 0.0f;
                float ms_sgemm = 0.0f;
                float ms_sumsq = 0.0f;
                float ms_proj_d2h = 0.0f;
                if (cudaEventElapsedTime(&ms_unpack, slot.ev_h2d, slot.ev_unpack) == cudaSuccess &&
                    cudaEventElapsedTime(&ms_sgemm, slot.ev_unpack, slot.ev_sgemm) == cudaSuccess &&
                    cudaEventElapsedTime(&ms_sumsq, slot.ev_sgemm, slot.ev_sumsq) == cudaSuccess &&
                    cudaEventElapsedTime(&ms_proj_d2h, slot.ev_sumsq, slot.ev_end) == cudaSuccess) {
                    st->timing_unpack_ms += static_cast<double>(ms_unpack);
                    st->timing_sgemm_ms += static_cast<double>(ms_sgemm);
                    st->timing_sumsq_ms += static_cast<double>(ms_sumsq);
                    st->timing_proj_d2h_ms += static_cast<double>(ms_proj_d2h);
                }
            }
            st->timing_chunks += 1u;
        }
        slot.timing_recorded = false;
        slot.timing_has_gemm_events = false;
    }

    const uint32_t m_rows = slot.m_rows;
    const uint32_t n_k_tiles = slot.n_k_tiles;
    const size_t need_d = static_cast<size_t>(m_rows);
    const size_t need_proj = static_cast<size_t>(m_rows) * static_cast<size_t>(slot.proj_k);
    if (out_d_len < need_d || out_proj_len < need_proj) {
        write_err(err_buf, err_cap, "fvlmm_async_wait output buffer smaller than slot dimensions");
        return -3;
    }

    if (slot.used_gemm_path) {
        std::memcpy(out_d_f64, slot.host_d_partials, need_d * sizeof(double));
    } else {
        const float* p_src = static_cast<const float*>(slot.host_d_partials);
        for (uint32_t r = 0u; r < m_rows; ++r) {
            const float* row = p_src + static_cast<size_t>(r) * static_cast<size_t>(n_k_tiles);
            double acc = 0.0;
            for (uint32_t t = 0u; t < n_k_tiles; ++t) {
                acc += static_cast<double>(row[t]);
            }
            out_d_f64[r] = acc;
        }
    }
    std::memcpy(out_proj_f32, slot.host_proj_out, need_proj * sizeof(float));
    return 0;
}

int jx_cuda_bed2bit_grm_can_hold(const JxCudaBed2BitCtx* ctx, uint32_t n) {
    return grm_f32_fits_cuda_budget(ctx, n, nullptr, nullptr) ? 1 : 0;
}

int jx_cuda_bed2bit_grm_syrk_chunk(
    JxCudaBed2BitCtx* ctx,
    const uint8_t* packed_ptr,
    size_t packed_len,
    uint32_t bytes_per_snp,
    const float* lut4_ptr,
    uint32_t m_rows,
    uint32_t n,
    double* out_grm_f64,
    size_t out_grm_len,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !packed_ptr || !lut4_ptr || !out_grm_f64) {
        write_err(err_buf, err_cap, "Null argument to jx_cuda_bed2bit_grm_syrk_chunk");
        return -1;
    }
    if (m_rows == 0u || n == 0u || bytes_per_snp == 0u) return 0;
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) return -2;

    const size_t need_packed = static_cast<size_t>(m_rows) * static_cast<size_t>(bytes_per_snp);
    const size_t need_out = static_cast<size_t>(n) * static_cast<size_t>(n);
    if (packed_len < need_packed || out_grm_len < need_out) {
        write_err(err_buf, err_cap, "Buffer length too small in jx_cuda_bed2bit_grm_syrk_chunk");
        return -2;
    }

    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!ctx->drain_if_dirty_locked(err_buf, err_cap)) return -7;

    size_t grm_row_stride = 0u;
    size_t grm_bytes = 0u;
    if (!grm_f32_fits_cuda_budget(ctx, n, &grm_row_stride, &grm_bytes)) {
        write_err(err_buf, err_cap, "GRM f32 matrix exceeds CUDA working-set budget");
        return -4;
    }
    const uint32_t panel_row_stride = round_up_u32(n, 16u);
    const size_t panel_row_bytes = static_cast<size_t>(panel_row_stride) * sizeof(float);

    const uint32_t max_slab_rows = choose_grm_max_slab_rows(panel_row_bytes, ctx->max_grid_y);
    const uint32_t slab_rows_cap = std::min(max_slab_rows, m_rows);

    const size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
    const size_t panel_bytes = static_cast<size_t>(slab_rows_cap) * panel_row_bytes;
    ctx->max6_cache_valid = false;
    if (!ensure_device_buffer(ctx->buf_packed, ctx->cap_packed, need_packed, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_luts, ctx->cap_luts, luts_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_grm_panel, ctx->cap_grm_panel, panel_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_grm_out, ctx->cap_grm_out, grm_bytes, err_buf, err_cap)) {
        return -5;
    }

    if (!check_cuda(cudaMemcpyAsync(ctx->buf_packed, packed_ptr, need_packed, cudaMemcpyHostToDevice, ctx->stream), "H2D packed grm", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_luts, lut4_ptr, luts_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D luts grm", err_buf, err_cap)) {
        return -6;
    }

    const float alpha = 1.0f;
    for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += slab_rows_cap) {
        const uint32_t cur_m = std::min(slab_rows_cap, m_rows - slab_start);
        const float beta = (slab_start == 0u) ? 0.0f : 1.0f;
        const uint8_t* slab_packed =
            static_cast<const uint8_t*>(ctx->buf_packed) + static_cast<uint64_t>(slab_start) * static_cast<uint64_t>(bytes_per_snp);
        const float4* slab_luts = static_cast<const float4*>(ctx->buf_luts) + static_cast<uint64_t>(slab_start);

        BedUnpackParams up{};
        up.M = cur_m;
        up.N = n;
        up.bytes_per_snp = bytes_per_snp;
        up.row_stride = panel_row_stride;
        dim3 block_up(64u, 4u, 1u);
        dim3 grid_up((bytes_per_snp + 63u) / 64u, (cur_m + 3u) / 4u, 1u);
        bed2bit_unpack_panel_f32<<<grid_up, block_up, 0, ctx->stream>>>(
            slab_packed, slab_luts, static_cast<float*>(ctx->buf_grm_panel), up
        );
        if (!check_cuda(cudaGetLastError(), "grm unpack_f32 launch", err_buf, err_cap)) {
            return -8;
        }

        // Row-major Z(cur_m, n) viewed as col-major Z_cm(n, cur_m): G = Z_cm * Z_cm^T.
        const CublasApi& cublas = load_cublas_api();
        if (!cublas.available || !ctx->cublas || !check_cublas(
                cublas.sgemm(
                    ctx->cublas,
                    CUBLAS_OP_N,
                    CUBLAS_OP_T,
                    static_cast<int>(n),
                    static_cast<int>(n),
                    static_cast<int>(cur_m),
                    &alpha,
                    static_cast<const float*>(ctx->buf_grm_panel),
                    static_cast<int>(panel_row_stride),
                    static_cast<const float*>(ctx->buf_grm_panel),
                    static_cast<int>(panel_row_stride),
                    &beta,
                    static_cast<float*>(ctx->buf_grm_out),
                    static_cast<int>(grm_row_stride)
                ),
                "cublasSgemm GRM", err_buf, err_cap)) {
            return -9;
        }
    }

    ctx->host_grm.resize(grm_bytes / sizeof(float));
    if (!check_cuda(cudaMemcpyAsync(ctx->host_grm.data(), ctx->buf_grm_out, grm_bytes, cudaMemcpyDeviceToHost, ctx->stream), "D2H grm", err_buf, err_cap) ||
        !check_cuda(cudaStreamSynchronize(ctx->stream), "sync grm", err_buf, err_cap)) {
        return -10;
    }

    const float* grm_src = ctx->host_grm.data();
    for (uint32_t i = 0u; i < n; ++i) {
        const float* src_row = grm_src + static_cast<size_t>(i) * grm_row_stride;
        double* dst_row = out_grm_f64 + static_cast<size_t>(i) * static_cast<size_t>(n);
        for (uint32_t j = 0u; j < n; ++j) {
            dst_row[j] += static_cast<double>(src_row[j]);
        }
    }
    return 0;
}

JxCudaGrmAccum* jx_cuda_bed2bit_grm_accum_create(
    JxCudaBed2BitCtx* ctx,
    uint32_t n,
    uint32_t max_chunk_rows,
    uint32_t bytes_per_snp,
    uint32_t use_fp16,
    uint32_t flush_every,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || n == 0u || max_chunk_rows == 0u || bytes_per_snp == 0u) {
        write_err(err_buf, err_cap, "Invalid arguments to jx_cuda_bed2bit_grm_accum_create");
        return nullptr;
    }
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) {
        return nullptr;
    }
    size_t grm_row_stride = 0u;
    size_t grm_bytes = 0u;
    if (!grm_f32_fits_cuda_budget(ctx, n, &grm_row_stride, &grm_bytes)) {
        write_err(err_buf, err_cap, "GRM f32 matrix exceeds CUDA working-set budget");
        return nullptr;
    }

    const bool fp16 = (use_fp16 != 0u);
    const size_t panel_elem_bytes = fp16 ? sizeof(__half) : sizeof(float);
    const uint32_t panel_row_stride = round_up_u32(n, 16u);
    const size_t panel_row_bytes = static_cast<size_t>(panel_row_stride) * panel_elem_bytes;

    const uint32_t max_slab_rows = choose_grm_max_slab_rows(panel_row_bytes, ctx->max_grid_y);
    const uint32_t slab_rows_cap = std::min(max_slab_rows, max_chunk_rows);

    const size_t packed_bytes = static_cast<size_t>(max_chunk_rows) * static_cast<size_t>(bytes_per_snp);
    const size_t luts_bytes = static_cast<size_t>(max_chunk_rows) * 4u * sizeof(float);
    const size_t panel_bytes = static_cast<size_t>(slab_rows_cap) * panel_row_bytes;
    const size_t total_dev_alloc = std::max<size_t>(packed_bytes, 64u)
        + std::max<size_t>(luts_bytes, 64u)
        + std::max<size_t>(panel_bytes, 64u)
        + std::max<size_t>(grm_bytes, 64u);
    void* d_packed = nullptr;
    void* d_luts = nullptr;
    void* d_panel = nullptr;
    void* d_grm_out = nullptr;
    {
        std::lock_guard<std::mutex> alloc_lock(cuda_device_alloc_mutex(ctx->device_id));
        if (!cuda_check_vram_budget_delta(total_dev_alloc, err_buf, err_cap)) {
            return nullptr;
        }
        if (!check_cuda(cudaMalloc(&d_packed, std::max<size_t>(packed_bytes, 64u)), "cudaMalloc grm_accum packed", err_buf, err_cap) ||
            !check_cuda(cudaMalloc(&d_luts, std::max<size_t>(luts_bytes, 64u)), "cudaMalloc grm_accum luts", err_buf, err_cap) ||
            !check_cuda(cudaMalloc(&d_panel, std::max<size_t>(panel_bytes, 64u)), "cudaMalloc grm_accum panel", err_buf, err_cap) ||
            !check_cuda(cudaMalloc(&d_grm_out, std::max<size_t>(grm_bytes, 64u)), "cudaMalloc grm_accum out", err_buf, err_cap)) {
            if (d_packed) cudaFree(d_packed);
            if (d_luts) cudaFree(d_luts);
            if (d_panel) cudaFree(d_panel);
            if (d_grm_out) cudaFree(d_grm_out);
            return nullptr;
        }
    }

    auto* acc = new JxCudaGrmAccum();
    acc->ctx = ctx;
    acc->n = n;
    acc->bytes_per_snp = bytes_per_snp;
    acc->max_chunk_rows = max_chunk_rows;
    acc->slab_rows_cap = slab_rows_cap;
    acc->flush_every = std::max<uint32_t>(1u, flush_every);
    acc->chunks_in_gpu = 0u;
    acc->use_fp16 = fp16;
    acc->panel_row_stride = panel_row_stride;
    acc->grm_row_stride = grm_row_stride;
    acc->grm_bytes = grm_bytes;
    acc->buf_packed = d_packed;
    acc->buf_luts = d_luts;
    acc->buf_panel = d_panel;
    acc->buf_grm_out = d_grm_out;
    acc->host_grm.resize(grm_bytes / sizeof(float));

    if (n >= 512u) {
        const uint32_t target_tiles = 4u;
        const uint32_t tile_n = round_up_u32((n + target_tiles - 1u) / target_tiles, 16u);
        acc->tile_n = tile_n;
        acc->n_tiles = (n + tile_n - 1u) / tile_n;
    } else {
        acc->tile_n = n;
        acc->n_tiles = 1u;
    }
    return acc;
}

void jx_cuda_bed2bit_grm_accum_destroy(JxCudaGrmAccum* acc) {
    if (!acc) return;
    if (acc->ctx && acc->ctx->stream) {
        bool dev_ok = true;
        if (acc->ctx->device_id >= 0) {
            dev_ok = (cudaSetDevice(acc->ctx->device_id) == cudaSuccess);
        }
        if (!dev_ok || cudaStreamSynchronize(acc->ctx->stream) != cudaSuccess) {
            // Stream could not be confirmed drained; skip freeing buffers to avoid DMA UAF.
            return;
        }
    }
    if (acc->buf_packed) cudaFree(acc->buf_packed);
    if (acc->buf_luts) cudaFree(acc->buf_luts);
    if (acc->buf_panel) cudaFree(acc->buf_panel);
    if (acc->buf_grm_out) cudaFree(acc->buf_grm_out);
    delete acc;
}

int jx_cuda_bed2bit_grm_accum_push(
    JxCudaGrmAccum* acc,
    const uint8_t* packed_ptr,
    size_t packed_len,
    const float* lut4_ptr,
    uint32_t m_rows,
    double* out_grm_f64,
    size_t out_grm_len,
    char* err_buf,
    size_t err_cap
) {
    if (!acc || !packed_ptr || !lut4_ptr || !out_grm_f64) {
        write_err(err_buf, err_cap, "Null argument to jx_cuda_bed2bit_grm_accum_push");
        return -1;
    }
    if (m_rows == 0u) return 0;
    if (!bind_cuda_device(acc->ctx->device_id, err_buf, err_cap)) return -2;
    if (m_rows > acc->max_chunk_rows) {
        write_err(err_buf, err_cap, "m_rows exceeds max_chunk_rows in grm_accum_push");
        return -2;
    }
    const size_t need_packed = static_cast<size_t>(m_rows) * static_cast<size_t>(acc->bytes_per_snp);
    const size_t need_out = static_cast<size_t>(acc->n) * static_cast<size_t>(acc->n);
    if (packed_len < need_packed || out_grm_len < need_out) {
        write_err(err_buf, err_cap, "Buffer length too small in grm_accum_push");
        return -3;
    }

    std::lock_guard<std::mutex> lock(acc->ctx->staging_mu);
    if (!acc->ctx->drain_if_dirty_locked(err_buf, err_cap)) return -8;

    const size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
    if (!check_cuda(cudaMemcpyAsync(acc->buf_packed, packed_ptr, need_packed, cudaMemcpyHostToDevice, acc->ctx->stream), "H2D packed grm_accum", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(acc->buf_luts, lut4_ptr, luts_bytes, cudaMemcpyHostToDevice, acc->ctx->stream), "H2D luts grm_accum", err_buf, err_cap)) {
        return -4;
    }

    const float alpha = 1.0f;
    for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += acc->slab_rows_cap) {
        const uint32_t cur_m = std::min(acc->slab_rows_cap, m_rows - slab_start);
        const float beta = ((acc->chunks_in_gpu > 0u) || (slab_start > 0u)) ? 1.0f : 0.0f;
        const uint8_t* slab_packed =
            static_cast<const uint8_t*>(acc->buf_packed) + static_cast<uint64_t>(slab_start) * static_cast<uint64_t>(acc->bytes_per_snp);
        const float4* slab_luts = static_cast<const float4*>(acc->buf_luts) + static_cast<uint64_t>(slab_start);

        BedUnpackParams up{};
        up.M = cur_m;
        up.N = acc->n;
        up.bytes_per_snp = acc->bytes_per_snp;
        up.row_stride = acc->panel_row_stride;
        dim3 block_up(64u, 4u, 1u);
        dim3 grid_up((acc->bytes_per_snp + 63u) / 64u, (cur_m + 3u) / 4u, 1u);
        if (acc->use_fp16) {
            bed2bit_unpack_panel_f16<<<grid_up, block_up, 0, acc->ctx->stream>>>(
                slab_packed, slab_luts, static_cast<__half*>(acc->buf_panel), up
            );
        } else {
            bed2bit_unpack_panel_f32<<<grid_up, block_up, 0, acc->ctx->stream>>>(
                slab_packed, slab_luts, static_cast<float*>(acc->buf_panel), up
            );
        }
        if (!check_cuda(cudaGetLastError(), "grm_accum unpack launch", err_buf, err_cap)) {
            return -5;
        }

        const CublasApi& cublas = load_cublas_api();
        if (!cublas.available || !acc->ctx->cublas) {
            write_err(err_buf, err_cap, "cuBLAS runtime library is unavailable");
            return -7;
        }
        if (!acc->use_fp16) {
            // Native SYRK: CUBLAS_FILL_MODE_UPPER in col-major fills lower triangle in row-major.
            if (!check_cublas(
                    cublas.ssyrk(
                        acc->ctx->cublas,
                        CUBLAS_FILL_MODE_UPPER,
                        CUBLAS_OP_N,
                        static_cast<int>(acc->n),
                        static_cast<int>(cur_m),
                        &alpha,
                        static_cast<const float*>(acc->buf_panel),
                        static_cast<int>(acc->panel_row_stride),
                        &beta,
                        static_cast<float*>(acc->buf_grm_out),
                        static_cast<int>(acc->grm_row_stride)
                    ),
                    "cublasSsyrk GRM accum", err_buf, err_cap)) {
                return -7;
            }
        } else {
            // FP16 panel -> FP32 Tensor Core accumulation over lower-triangle tiles.
            const __half* panel_h = static_cast<const __half*>(acc->buf_panel);
            float* grm_f = static_cast<float*>(acc->buf_grm_out);
            for (uint32_t ti = 0u; ti < acc->n_tiles; ++ti) {
                const uint32_t row_start = ti * acc->tile_n;
                const uint32_t ti_n = std::min(acc->tile_n, acc->n - row_start);
                for (uint32_t tj = 0u; tj <= ti; ++tj) {
                    const uint32_t col_start = tj * acc->tile_n;
                    const uint32_t tj_n = std::min(acc->tile_n, acc->n - col_start);
                    // In col-major: C_tile(tj_n, ti_n) = Z_cm[col_start.., :] * Z_cm[row_start.., :]^T
                    const __half* a_ptr = panel_h + static_cast<size_t>(col_start);
                    const __half* b_ptr = panel_h + static_cast<size_t>(row_start);
                    float* c_ptr = grm_f + static_cast<size_t>(row_start) * acc->grm_row_stride + static_cast<size_t>(col_start);
                    if (!check_cublas(
                            cublas.gemm_ex(
                                acc->ctx->cublas,
                                CUBLAS_OP_N,
                                CUBLAS_OP_T,
                                static_cast<int>(tj_n),
                                static_cast<int>(ti_n),
                                static_cast<int>(cur_m),
                                &alpha,
                                a_ptr,
                                CUDA_R_16F,
                                static_cast<int>(acc->panel_row_stride),
                                b_ptr,
                                CUDA_R_16F,
                                static_cast<int>(acc->panel_row_stride),
                                &beta,
                                c_ptr,
                                CUDA_R_32F,
                                static_cast<int>(acc->grm_row_stride),
                                CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT_TENSOR_OP
                            ),
                            "cublasGemmEx FP16 GRM tile", err_buf, err_cap)) {
                        return -7;
                    }
                }
            }
        }
    }

    if (!check_cuda(cudaStreamSynchronize(acc->ctx->stream), "sync grm_accum_push", err_buf, err_cap)) {
        return -8;
    }

    acc->chunks_in_gpu += 1u;
    if (acc->chunks_in_gpu >= acc->flush_every) {
        if (!grm_accum_flush_lower_triangle(acc, out_grm_f64, err_buf, err_cap)) {
            return -9;
        }
        acc->chunks_in_gpu = 0u;
    }
    return 0;
}

int jx_cuda_bed2bit_grm_accum_finish(
    JxCudaGrmAccum* acc,
    double* out_grm_f64,
    size_t out_grm_len,
    char* err_buf,
    size_t err_cap
) {
    if (!acc || !out_grm_f64) {
        write_err(err_buf, err_cap, "Null argument to jx_cuda_bed2bit_grm_accum_finish");
        return -1;
    }
    if (!bind_cuda_device(acc->ctx->device_id, err_buf, err_cap)) return -2;
    const size_t need_out = static_cast<size_t>(acc->n) * static_cast<size_t>(acc->n);
    if (out_grm_len < need_out) {
        write_err(err_buf, err_cap, "out_grm_f64 buffer too small in grm_accum_finish");
        return -2;
    }
    if (acc->chunks_in_gpu > 0u) {
        std::lock_guard<std::mutex> lock(acc->ctx->staging_mu);
        if (!acc->ctx->drain_if_dirty_locked(err_buf, err_cap)) {
            return -3;
        }
        if (!grm_accum_flush_lower_triangle(acc, out_grm_f64, err_buf, err_cap)) {
            return -3;
        }
        acc->chunks_in_gpu = 0u;
    }
    return 0;
}

int jx_cuda_bed2bit_gemm_adj_resident_slice(
    JxCudaBed2BitCtx* ctx,
    const JxCudaPackedMatrix* mat,
    uint32_t row_start,
    uint32_t row_count,
    const float* t_rm,
    size_t t_len,
    uint32_t k,
    double* out_y_f64,
    size_t out_y_len,
    uint32_t accumulate_into_out,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !mat || !t_rm || !out_y_f64) {
        write_err(err_buf, err_cap, "Null argument to jx_cuda_bed2bit_gemm_adj_resident_slice");
        return -1;
    }
    if (row_count == 0u || k == 0u) return 0;
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) return -2;
    if (static_cast<uint64_t>(row_start) + static_cast<uint64_t>(row_count) > static_cast<uint64_t>(mat->m_rows)) {
        write_err(err_buf, err_cap, "row range out of bounds in gemm_adj_resident_slice");
        return -2;
    }
    const size_t need_t = static_cast<size_t>(row_count) * static_cast<size_t>(k);
    const size_t need_y = static_cast<size_t>(mat->n) * static_cast<size_t>(k);
    if (t_len < need_t || out_y_len < need_y) {
        write_err(err_buf, err_cap, "Buffer too small in gemm_adj_resident_slice");
        return -3;
    }
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!ctx->drain_if_dirty_locked(err_buf, err_cap)) return -7;
    return run_gemm_adj_on_buffers(
        ctx,
        static_cast<const uint8_t*>(mat->buf_packed),
        static_cast<const float4*>(mat->buf_luts),
        static_cast<const uint32_t*>(mat->buf_row_idx),
        mat->use_row_indices,
        row_start,
        mat->bytes_per_snp,
        row_count,
        mat->n,
        t_rm,
        k,
        out_y_f64,
        accumulate_into_out,
        err_buf,
        err_cap
    );
}

int jx_cuda_bed2bit_gemm_adj_chunk(
    JxCudaBed2BitCtx* ctx,
    const uint8_t* packed_ptr,
    size_t packed_len,
    uint32_t bytes_per_snp,
    const uint32_t* row_indices_u32,
    const float* lut4_ptr,
    uint32_t m_rows,
    uint32_t n,
    const float* t_rm,
    size_t t_len,
    uint32_t k,
    double* out_y_f64,
    size_t out_y_len,
    uint32_t accumulate_into_out,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !packed_ptr || !lut4_ptr || !t_rm || !out_y_f64) {
        write_err(err_buf, err_cap, "Null argument to jx_cuda_bed2bit_gemm_adj_chunk");
        return -1;
    }
    if (m_rows == 0u || n == 0u || k == 0u || bytes_per_snp == 0u) return 0;
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) return -2;

    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        write_err(err_buf, err_cap, "bytes_per_snp mismatch in gemm_adj_chunk");
        return -3;
    }
    if (!row_indices_u32) {
        const uint64_t need_packed_u64 =
            static_cast<uint64_t>(m_rows) * static_cast<uint64_t>(bytes_per_snp);
        if (static_cast<uint64_t>(packed_len) < need_packed_u64) {
            write_err(err_buf, err_cap, "packed_len too small in gemm_adj_chunk");
            return -2;
        }
    } else {
        const size_t total_rows = packed_len / static_cast<size_t>(bytes_per_snp);
        for (uint32_t i = 0u; i < m_rows; ++i) {
            if (static_cast<size_t>(row_indices_u32[i]) >= total_rows) {
                write_err(err_buf, err_cap, "row_indices_u32 out of bounds in gemm_adj_chunk");
                return -2;
            }
        }
    }
    const size_t need_t = static_cast<size_t>(m_rows) * static_cast<size_t>(k);
    const size_t need_y = static_cast<size_t>(n) * static_cast<size_t>(k);
    if (t_len < need_t || out_y_len < need_y) {
        write_err(err_buf, err_cap, "Buffer too small in gemm_adj_chunk");
        return -2;
    }

    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!ctx->drain_if_dirty_locked(err_buf, err_cap)) return -7;

    const size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
    const size_t ridx_bytes = row_indices_u32
        ? static_cast<size_t>(m_rows) * sizeof(uint32_t)
        : 64u;
    ctx->max6_cache_valid = false;
    if (!ensure_device_buffer(ctx->buf_packed, ctx->cap_packed, packed_len, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_luts, ctx->cap_luts, luts_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_row_idx, ctx->cap_row_idx, ridx_bytes, err_buf, err_cap)) {
        return -4;
    }
    if (!check_cuda(cudaMemcpyAsync(ctx->buf_packed, packed_ptr, packed_len, cudaMemcpyHostToDevice, ctx->stream), "H2D packed gemm_adj", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_luts, lut4_ptr, luts_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D luts gemm_adj", err_buf, err_cap) ||
        (row_indices_u32 && !check_cuda(
            cudaMemcpyAsync(ctx->buf_row_idx, row_indices_u32, static_cast<size_t>(m_rows) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream),
            "H2D row_idx gemm_adj", err_buf, err_cap))) {
        return -5;
    }

    return run_gemm_adj_on_buffers(
        ctx,
        static_cast<const uint8_t*>(ctx->buf_packed),
        static_cast<const float4*>(ctx->buf_luts),
        static_cast<const uint32_t*>(ctx->buf_row_idx),
        row_indices_u32 ? 1u : 0u,
        0u,
        bytes_per_snp,
        m_rows,
        n,
        t_rm,
        k,
        out_y_f64,
        accumulate_into_out,
        err_buf,
        err_cap
    );
}

typedef int (*JxPcgProgressCallback)(
    void* user_data,
    uint32_t iters_now,
    double max_rel_res,
    uint32_t all_done
);

int jx_cuda_bed2bit_pcg_resident_batch(
    JxCudaBed2BitCtx* ctx,
    const JxCudaPackedMatrix* mat,
    const uint8_t* mask_rm,
    const float* b_rm,
    const float* lambdas,
    const uint32_t* n_train_arr,
    uint32_t k,
    uint32_t max_iter,
    double tol,
    double tiny,
    uint32_t step_iters,
    JxPcgProgressCallback progress_cb,
    void* progress_user,
    float* out_x_rm,
    uint32_t* out_iters,
    uint8_t* out_converged,
    double* out_rel_res,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !mat || !mask_rm || !b_rm || !lambdas || !n_train_arr ||
        !out_x_rm || !out_iters || !out_converged || !out_rel_res ||
        k == 0u || mat->m_rows == 0u || mat->n == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to pcg_resident_batch");
        return -1;
    }
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) return -2;
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!ctx->drain_if_dirty_locked(err_buf, err_cap)) return -7;

    const uint32_t n = mat->n;
    const uint32_t padded_n = mat->padded_n;
    const uint32_t k_tile = choose_k_tile(k);
    const uint32_t k_pad = (k_tile == 1u) ? 1u : round_up_u32(k, k_tile);
    const uint32_t max_slab_rows = choose_ztz_max_slab_rows(k_pad, ctx->max_grid_y);
    const uint32_t slab_rows_cap = std::min(mat->m_rows, max_slab_rows);

    const size_t mat_elems = static_cast<size_t>(padded_n) * static_cast<size_t>(k_pad);
    const size_t mask_bytes = mat_elems * sizeof(uint8_t);
    const size_t vec_bytes = mat_elems * sizeof(float);
    const size_t y_f64_bytes = mat_elems * sizeof(double);
    const size_t t_bytes = static_cast<size_t>(slab_rows_cap) * static_cast<size_t>(k_pad) * sizeof(float);
    const uint32_t max_strips = choose_n_strips(slab_rows_cap, padded_n, k_pad);
    const uint32_t partials_k = use_cuda_exact_k_adj(k) ? k : k_pad;
    const size_t partials_bytes = (k_tile == 1u)
        ? static_cast<size_t>(max_strips) * static_cast<size_t>(mat->bytes_per_snp) * 4u * sizeof(float)
        : static_cast<size_t>(max_strips) * static_cast<size_t>(padded_n) * static_cast<size_t>(partials_k) * sizeof(float);

    // Prepare initial host state matching Rust pcg_solve_into step-for-step.
    std::vector<uint8_t> h_mask(mat_elems, 0u);
    std::vector<float> h_b(mat_elems, 0.0f);
    std::vector<float> h_lambdas(k_pad, 0.0f);
    std::vector<double> h_inv_n(k_pad, 0.0);
    std::vector<double> h_denom_b(k_pad, 1e-12);
    std::vector<double> h_rz_old(k_pad, 0.0);
    std::vector<double> h_rel_res(k_pad, 0.0);
    std::vector<uint32_t> h_iters(k_pad, 0u);
    std::vector<uint8_t> h_active(k_pad, 0u);
    std::vector<uint8_t> h_converged(k_pad, 0u);

    for (uint32_t s = 0u; s < n; ++s) {
        const size_t src_off = static_cast<size_t>(s) * static_cast<size_t>(k);
        const size_t dst_off = static_cast<size_t>(s) * static_cast<size_t>(k_pad);
        for (uint32_t c = 0u; c < k; ++c) {
            const uint8_t m_bit = (mask_rm[src_off + c] != 0u) ? 1u : 0u;
            h_mask[dst_off + c] = m_bit;
            h_b[dst_off + c] = m_bit ? b_rm[src_off + c] : 0.0f;
        }
    }

    uint32_t any_active = 0u;
    double init_max_res = 0.0;
    for (uint32_t c = 0u; c < k; ++c) {
        const uint32_t n_c = n_train_arr[c];
        h_lambdas[c] = lambdas[c];
        h_inv_n[c] = (n_c > 0u) ? (1.0 / static_cast<double>(n_c)) : 0.0;
        double b2 = 0.0;
        for (uint32_t s = 0u; s < n; ++s) {
            const size_t idx = static_cast<size_t>(s) * static_cast<size_t>(k_pad) + c;
            if (h_mask[idx] != 0u) {
                const double bv = static_cast<double>(h_b[idx]);
                b2 += bv * bv;
            }
        }
        const double bnorm = std::sqrt(b2);
        if (!std::isfinite(bnorm)) {
            write_err(err_buf, err_cap, "PCG invalid RHS norm");
            return -3;
        }
        const double denom_b = (bnorm > 1e-12) ? bnorm : 1e-12;
        const double rel_res = std::max(bnorm / denom_b, 0.0);
        h_denom_b[c] = denom_b;
        h_rz_old[c] = b2;
        h_rel_res[c] = rel_res;
        if (rel_res > init_max_res) init_max_res = rel_res;
        if (n_c == 0u || max_iter == 0u) {
            h_converged[c] = (n_c == 0u) ? 1u : 0u;
            h_active[c] = 0u;
        } else if (std::isfinite(rel_res) && rel_res <= tol) {
            h_converged[c] = 1u;
            h_active[c] = 0u;
        } else {
            h_active[c] = 1u;
            any_active = 1u;
        }
    }

    if (progress_cb != nullptr) {
        if (progress_cb(progress_user, 0u, init_max_res, any_active == 0u ? 1u : 0u) != 0) {
            write_err(err_buf, err_cap, "PCG cancelled by progress callback");
            return -8;
        }
    }
    if (any_active == 0u) {
        std::memset(out_x_rm, 0, static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(float));
        for (uint32_t c = 0u; c < k; ++c) {
            out_iters[c] = 0u;
            out_converged[c] = h_converged[c];
            out_rel_res[c] = h_rel_res[c];
        }
        return 0;
    }

    // Allocate reusable staging buffers and local PCG device buffers before any stream work.
    if (!ensure_device_buffer(ctx->buf_v, ctx->cap_v, vec_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_t, ctx->cap_t, t_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_partials, ctx->cap_partials, partials_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_y_f64, ctx->cap_y_f64, y_f64_bytes, err_buf, err_cap)) {
        return -4;
    }

    void* d_mask = nullptr;
    void* d_x = nullptr;
    void* d_r = nullptr;
    void* d_p = nullptr;
    void* d_lambdas = nullptr;
    void* d_inv_n = nullptr;
    void* d_denom_b = nullptr;
    void* d_rz_old = nullptr;
    void* d_rel_res = nullptr;
    void* d_iters = nullptr;
    void* d_active = nullptr;
    void* d_converged = nullptr;
    void* d_pcg_accum = nullptr;
    void* d_step_scalar = nullptr;
    void* d_step_ok = nullptr;

    auto free_local_bufs = [&]() {
        if (d_mask) { cudaFree(d_mask); d_mask = nullptr; }
        if (d_x) { cudaFree(d_x); d_x = nullptr; }
        if (d_r) { cudaFree(d_r); d_r = nullptr; }
        if (d_p) { cudaFree(d_p); d_p = nullptr; }
        if (d_lambdas) { cudaFree(d_lambdas); d_lambdas = nullptr; }
        if (d_inv_n) { cudaFree(d_inv_n); d_inv_n = nullptr; }
        if (d_denom_b) { cudaFree(d_denom_b); d_denom_b = nullptr; }
        if (d_rz_old) { cudaFree(d_rz_old); d_rz_old = nullptr; }
        if (d_rel_res) { cudaFree(d_rel_res); d_rel_res = nullptr; }
        if (d_iters) { cudaFree(d_iters); d_iters = nullptr; }
        if (d_active) { cudaFree(d_active); d_active = nullptr; }
        if (d_converged) { cudaFree(d_converged); d_converged = nullptr; }
        if (d_pcg_accum) { cudaFree(d_pcg_accum); d_pcg_accum = nullptr; }
        if (d_step_scalar) { cudaFree(d_step_scalar); d_step_scalar = nullptr; }
        if (d_step_ok) { cudaFree(d_step_ok); d_step_ok = nullptr; }
    };

    const size_t k_f32_bytes = static_cast<size_t>(k_pad) * sizeof(float);
    const size_t k_f64_bytes = static_cast<size_t>(k_pad) * sizeof(double);
    const size_t k_u32_bytes = static_cast<size_t>(k_pad) * sizeof(uint32_t);
    const size_t k_u8_bytes = static_cast<size_t>(k_pad) * sizeof(uint8_t);
    const size_t pcg_accum_bytes = static_cast<size_t>(4u) * k_f64_bytes;

    if (!check_cuda(cudaMalloc(&d_mask, mask_bytes), "cudaMalloc pcg mask", err_buf, err_cap) ||
        !check_cuda(cudaMalloc(&d_x, vec_bytes), "cudaMalloc pcg x", err_buf, err_cap) ||
        !check_cuda(cudaMalloc(&d_r, vec_bytes), "cudaMalloc pcg r", err_buf, err_cap) ||
        !check_cuda(cudaMalloc(&d_p, vec_bytes), "cudaMalloc pcg p", err_buf, err_cap) ||
        !check_cuda(cudaMalloc(&d_lambdas, k_f32_bytes), "cudaMalloc pcg lambdas", err_buf, err_cap) ||
        !check_cuda(cudaMalloc(&d_inv_n, k_f64_bytes), "cudaMalloc pcg inv_n", err_buf, err_cap) ||
        !check_cuda(cudaMalloc(&d_denom_b, k_f64_bytes), "cudaMalloc pcg denom_b", err_buf, err_cap) ||
        !check_cuda(cudaMalloc(&d_rz_old, k_f64_bytes), "cudaMalloc pcg rz_old", err_buf, err_cap) ||
        !check_cuda(cudaMalloc(&d_rel_res, k_f64_bytes), "cudaMalloc pcg rel_res", err_buf, err_cap) ||
        !check_cuda(cudaMalloc(&d_iters, k_u32_bytes), "cudaMalloc pcg iters", err_buf, err_cap) ||
        !check_cuda(cudaMalloc(&d_active, k_u8_bytes), "cudaMalloc pcg active", err_buf, err_cap) ||
        !check_cuda(cudaMalloc(&d_converged, k_u8_bytes), "cudaMalloc pcg converged", err_buf, err_cap) ||
        !check_cuda(cudaMalloc(&d_pcg_accum, pcg_accum_bytes), "cudaMalloc pcg accum", err_buf, err_cap) ||
        !check_cuda(cudaMalloc(&d_step_scalar, k_f32_bytes), "cudaMalloc pcg step_scalar", err_buf, err_cap) ||
        !check_cuda(cudaMalloc(&d_step_ok, k_u8_bytes), "cudaMalloc pcg step_ok", err_buf, err_cap)) {
        free_local_bufs();
        return -4;
    }

    auto fail_drain = [&](int rc) -> int {
        cudaError_t sync_err = cudaStreamSynchronize(ctx->stream);
        if (sync_err == cudaSuccess) {
            ctx->stream_dirty = false;
            free_local_bufs();
        } else {
            ctx->stream_dirty = true;
            if (err_buf && err_cap > 0 && err_buf[0] == '\0') {
                check_cuda(sync_err, "drain pcg_resident_batch stream", err_buf, err_cap);
            }
        }
        return rc;
    };

    if (!check_cuda(cudaMemcpyAsync(d_mask, h_mask.data(), mask_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D pcg mask", err_buf, err_cap) ||
        !check_cuda(cudaMemsetAsync(d_x, 0, vec_bytes, ctx->stream), "memset pcg x", err_buf, err_cap) ||
        !check_cuda(cudaMemsetAsync(ctx->buf_v, 0, vec_bytes, ctx->stream), "memset pcg q", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(d_r, h_b.data(), vec_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D pcg r", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(d_p, h_b.data(), vec_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D pcg p", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(d_lambdas, h_lambdas.data(), k_f32_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D pcg lambdas", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(d_inv_n, h_inv_n.data(), k_f64_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D pcg inv_n", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(d_denom_b, h_denom_b.data(), k_f64_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D pcg denom_b", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(d_rz_old, h_rz_old.data(), k_f64_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D pcg rz_old", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(d_rel_res, h_rel_res.data(), k_f64_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D pcg rel_res", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(d_iters, h_iters.data(), k_u32_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D pcg iters", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(d_active, h_active.data(), k_u8_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D pcg active", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(d_converged, h_converged.data(), k_u8_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D pcg converged", err_buf, err_cap)) {
        return fail_drain(-5);
    }

    const uint32_t pcg_s_blocks = std::max<uint32_t>(1u, std::min<uint32_t>(64u, (padded_n + 255u) / 256u));
    const dim3 pcg_vec_grid(pcg_s_blocks, k, 1u);
    const uint32_t pcg_k_blocks = (k + 31u) / 32u;
    double* d_sum_p = static_cast<double*>(d_pcg_accum);
    double* d_sum_u = d_sum_p + k_pad;
    double* d_denom = d_sum_u + k_pad;
    double* d_rz_new = d_denom + k_pad;

    const uint32_t chunk_steps = std::max<uint32_t>(1u, step_iters);
    uint32_t it = 0u;
    while (it < max_iter) {
        const uint32_t run_steps = std::min<uint32_t>(chunk_steps, max_iter - it);
        for (uint32_t s = 0u; s < run_steps; ++s) {
            const uint32_t cur_iter = it + s + 1u;
            if (!check_cuda(cudaMemsetAsync(d_pcg_accum, 0, pcg_accum_bytes, ctx->stream), "memset pcg accum", err_buf, err_cap)) {
                return fail_drain(-5);
            }
            bed2bit_pcg_center_p_sum<<<pcg_vec_grid, 256, 0, ctx->stream>>>(
                static_cast<const uint8_t*>(d_mask),
                static_cast<const float*>(d_p),
                static_cast<const uint8_t*>(d_active),
                d_sum_p,
                n,
                k_pad
            );
            bed2bit_pcg_center_p_apply<<<pcg_vec_grid, 256, 0, ctx->stream>>>(
                static_cast<const uint8_t*>(d_mask),
                static_cast<const float*>(d_p),
                d_sum_p,
                static_cast<const double*>(d_inv_n),
                static_cast<const uint8_t*>(d_active),
                static_cast<float*>(ctx->buf_v),
                n,
                padded_n,
                k_pad
            );
            int ztz_rc = enqueue_ztz_slabs_to_f64(
                ctx->stream,
                ctx->max_grid_y,
                static_cast<const uint8_t*>(mat->buf_packed),
                static_cast<const float4*>(mat->buf_luts),
                static_cast<const uint32_t*>(mat->buf_row_idx),
                mat->use_row_indices,
                mat->bytes_per_snp,
                mat->m_rows,
                n,
                k,
                k_tile,
                k_pad,
                slab_rows_cap,
                static_cast<const float*>(ctx->buf_v),
                static_cast<float*>(ctx->buf_t),
                ctx->buf_partials,
                static_cast<double*>(ctx->buf_y_f64),
                err_buf,
                err_cap
            );
            if (ztz_rc != 0) {
                return fail_drain(ztz_rc);
            }
            bed2bit_pcg_step_sum_u<<<pcg_vec_grid, 256, 0, ctx->stream>>>(
                static_cast<const uint8_t*>(d_mask),
                static_cast<const double*>(ctx->buf_y_f64),
                static_cast<const uint8_t*>(d_active),
                d_sum_u,
                n,
                k_pad
            );
            bed2bit_pcg_step_denom<<<pcg_vec_grid, 256, 0, ctx->stream>>>(
                static_cast<const uint8_t*>(d_mask),
                static_cast<const double*>(ctx->buf_y_f64),
                static_cast<const float*>(d_p),
                static_cast<const float*>(d_lambdas),
                d_sum_u,
                static_cast<const double*>(d_inv_n),
                static_cast<const uint8_t*>(d_active),
                d_denom,
                n,
                k_pad
            );
            bed2bit_pcg_step_finish_alpha<<<pcg_k_blocks, 32, 0, ctx->stream>>>(
                d_denom,
                static_cast<const double*>(d_rz_old),
                static_cast<uint8_t*>(d_active),
                static_cast<float*>(d_step_scalar),
                static_cast<uint8_t*>(d_step_ok),
                k,
                tiny
            );
            bed2bit_pcg_step_update_xr<<<pcg_vec_grid, 256, 0, ctx->stream>>>(
                static_cast<const uint8_t*>(d_mask),
                static_cast<const double*>(ctx->buf_y_f64),
                static_cast<const float*>(d_p),
                static_cast<const float*>(d_lambdas),
                d_sum_u,
                static_cast<const double*>(d_inv_n),
                static_cast<const float*>(d_step_scalar),
                static_cast<const uint8_t*>(d_step_ok),
                static_cast<float*>(d_x),
                static_cast<float*>(d_r),
                d_rz_new,
                n,
                k_pad
            );
            bed2bit_pcg_step_finish_beta<<<pcg_k_blocks, 32, 0, ctx->stream>>>(
                d_rz_new,
                static_cast<const double*>(d_denom_b),
                static_cast<double*>(d_rz_old),
                static_cast<double*>(d_rel_res),
                static_cast<uint32_t*>(d_iters),
                static_cast<uint8_t*>(d_active),
                static_cast<uint8_t*>(d_converged),
                static_cast<float*>(d_step_scalar),
                static_cast<uint8_t*>(d_step_ok),
                k,
                cur_iter,
                tol,
                tiny
            );
            bed2bit_pcg_step_update_p<<<pcg_vec_grid, 256, 0, ctx->stream>>>(
                static_cast<const uint8_t*>(d_mask),
                static_cast<const float*>(d_r),
                static_cast<const float*>(d_step_scalar),
                static_cast<const uint8_t*>(d_step_ok),
                static_cast<float*>(d_p),
                n,
                k_pad
            );
        }
        it += run_steps;
        if (!check_cuda(cudaGetLastError(), "pcg_resident_batch step launch", err_buf, err_cap) ||
            !check_cuda(cudaMemcpyAsync(h_active.data(), d_active, static_cast<size_t>(k) * sizeof(uint8_t), cudaMemcpyDeviceToHost, ctx->stream), "D2H pcg active", err_buf, err_cap) ||
            !check_cuda(cudaMemcpyAsync(h_rel_res.data(), d_rel_res, static_cast<size_t>(k) * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream), "D2H pcg rel_res", err_buf, err_cap) ||
            !check_cuda(cudaMemcpyAsync(h_iters.data(), d_iters, static_cast<size_t>(k) * sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx->stream), "D2H pcg iters", err_buf, err_cap) ||
            !check_cuda(cudaStreamSynchronize(ctx->stream), "sync pcg_resident_batch step", err_buf, err_cap)) {
            return fail_drain(-7);
        }

        uint32_t still_active = 0u;
        double cur_max_res = 0.0;
        uint32_t max_reported_iter = 0u;
        for (uint32_t c = 0u; c < k; ++c) {
            if (h_iters[c] > max_reported_iter) {
                max_reported_iter = h_iters[c];
            }
            if (h_active[c] != 0u) {
                still_active = 1u;
                if (h_rel_res[c] > cur_max_res) cur_max_res = h_rel_res[c];
            }
        }
        if (still_active == 0u) {
            for (uint32_t c = 0u; c < k; ++c) {
                if (h_rel_res[c] > cur_max_res) cur_max_res = h_rel_res[c];
            }
        }
        const uint32_t cb_iter = (still_active == 0u) ? max_reported_iter : it;
        if (progress_cb != nullptr) {
            if (progress_cb(progress_user, cb_iter, cur_max_res, still_active == 0u ? 1u : 0u) != 0) {
                write_err(err_buf, err_cap, "PCG cancelled by progress callback");
                free_local_bufs();
                return -8;
            }
        }
        if (still_active == 0u) {
            break;
        }
    }

    ctx->host_y.resize(mat_elems);
    if (!check_cuda(cudaMemcpyAsync(ctx->host_y.data(), d_x, vec_bytes, cudaMemcpyDeviceToHost, ctx->stream), "D2H pcg x", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(out_iters, d_iters, static_cast<size_t>(k) * sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx->stream), "D2H pcg iters", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(out_converged, d_converged, static_cast<size_t>(k) * sizeof(uint8_t), cudaMemcpyDeviceToHost, ctx->stream), "D2H pcg converged", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(out_rel_res, d_rel_res, static_cast<size_t>(k) * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream), "D2H pcg rel_res final", err_buf, err_cap) ||
        !check_cuda(cudaStreamSynchronize(ctx->stream), "sync pcg_resident_batch final", err_buf, err_cap)) {
        return fail_drain(-7);
    }
    free_local_bufs();

    if (k == k_pad) {
        std::memcpy(out_x_rm, ctx->host_y.data(), static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(float));
    } else {
        for (uint32_t s = 0u; s < n; ++s) {
            std::memcpy(
                out_x_rm + static_cast<size_t>(s) * static_cast<size_t>(k),
                ctx->host_y.data() + static_cast<size_t>(s) * static_cast<size_t>(k_pad),
                static_cast<size_t>(k) * sizeof(float)
            );
        }
    }
    return 0;
}

int jx_cuda_bed2bit_ld_syrk_f32(
    JxCudaBed2BitCtx* ctx,
    const uint8_t* packed_ptr,
    size_t packed_len,
    uint32_t bytes_per_snp,
    const float* lut4_ptr,
    uint32_t m_rows,
    uint32_t n,
    float* out_gram_f32,
    size_t out_gram_len,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !packed_ptr || !lut4_ptr || !out_gram_f32) {
        write_err(err_buf, err_cap, "Null argument to jx_cuda_bed2bit_ld_syrk_f32");
        return -1;
    }
    if (m_rows == 0u || n == 0u || bytes_per_snp == 0u) return 0;
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) return -2;

    const uint32_t expected_bps = (n / 4u) + ((n & 3u) != 0u);
    if (bytes_per_snp != expected_bps) {
        write_err(err_buf, err_cap, "bytes_per_snp mismatch in jx_cuda_bed2bit_ld_syrk_f32");
        return -2;
    }
    const size_t need_packed = static_cast<size_t>(m_rows) * static_cast<size_t>(bytes_per_snp);
    const size_t need_out = static_cast<size_t>(m_rows) * static_cast<size_t>(m_rows);
    if (packed_len < need_packed || out_gram_len < need_out) {
        write_err(err_buf, err_cap, "Buffer length too small in jx_cuda_bed2bit_ld_syrk_f32");
        return -2;
    }

    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!ctx->drain_if_dirty_locked(err_buf, err_cap)) return -7;

    size_t gram_row_stride = 0u;
    size_t gram_bytes = 0u;
    if (!grm_f32_fits_cuda_budget(ctx, m_rows, &gram_row_stride, &gram_bytes)) {
        write_err(err_buf, err_cap, "LD Gram f32 matrix exceeds CUDA working-set budget");
        return -4;
    }
    const CublasApi& cublas = load_cublas_api();
    if (!cublas.available || !ctx->cublas) {
        write_err(err_buf, err_cap, "cuBLAS runtime library is unavailable for LD SYRK");
        return -4;
    }

    // Slab along the sample dimension (in bytes = 4 samples) to cap panel <= 128 MiB.
    constexpr size_t MAX_PANEL_BYTES = 128u * 1024u * 1024u;
    const size_t max_cols = std::max<size_t>(
        64u,
        (MAX_PANEL_BYTES / std::max<size_t>(static_cast<size_t>(m_rows) * sizeof(float), 4u)) & ~static_cast<size_t>(3u)
    );
    const uint32_t slab_bytes_cap = static_cast<uint32_t>(
        std::min<size_t>(bytes_per_snp, std::max<size_t>(1u, max_cols / 4u))
    );
    const uint32_t max_cur_n = std::min(n, slab_bytes_cap * 4u);
    const uint32_t max_panel_row_stride = round_up_u32(max_cur_n, 16u);
    const size_t panel_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(max_panel_row_stride) * sizeof(float);
    const size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);

    ctx->max6_cache_valid = false;
    if (!ensure_device_buffer(ctx->buf_packed, ctx->cap_packed, need_packed, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_luts, ctx->cap_luts, luts_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_grm_panel, ctx->cap_grm_panel, panel_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_grm_out, ctx->cap_grm_out, gram_bytes, err_buf, err_cap)) {
        return -5;
    }

    auto fail_drain = [&](int rc) -> int {
        cudaError_t sync_err = cudaStreamSynchronize(ctx->stream);
        if (sync_err == cudaSuccess) {
            ctx->stream_dirty = false;
        } else {
            ctx->stream_dirty = true;
        }
        return rc;
    };

    if (!check_cuda(cudaMemcpyAsync(ctx->buf_packed, packed_ptr, need_packed, cudaMemcpyHostToDevice, ctx->stream), "H2D packed ld_syrk", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_luts, lut4_ptr, luts_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D luts ld_syrk", err_buf, err_cap)) {
        return fail_drain(-6);
    }

    const float alpha = 1.0f;
    const uint32_t grid_y = std::max<uint32_t>(1u, std::min<uint32_t>((m_rows + 3u) / 4u, ctx->max_grid_y));
    for (uint32_t byte_off = 0u; byte_off < bytes_per_snp; byte_off += slab_bytes_cap) {
        const uint32_t cur_bytes = std::min(slab_bytes_cap, bytes_per_snp - byte_off);
        const uint32_t s_start = byte_off * 4u;
        const uint32_t cur_n = std::min(cur_bytes * 4u, n - s_start);
        const uint32_t cur_panel_row_stride = round_up_u32(cur_n, 16u);
        const float beta = (byte_off == 0u) ? 0.0f : 1.0f;

        BedUnpackSliceParams up{};
        up.M = m_rows;
        up.cur_N = cur_n;
        up.bytes_per_snp = bytes_per_snp;
        up.byte_offset = byte_off;
        up.cur_bytes = cur_bytes;
        up.row_stride = cur_panel_row_stride;
        dim3 block_up(64u, 4u, 1u);
        dim3 grid_up((cur_bytes + 63u) / 64u, grid_y, 1u);
        bed2bit_unpack_panel_slice_f32<<<grid_up, block_up, 0, ctx->stream>>>(
            static_cast<const uint8_t*>(ctx->buf_packed),
            static_cast<const float4*>(ctx->buf_luts),
            static_cast<float*>(ctx->buf_grm_panel),
            up
        );
        if (!check_cuda(cudaGetLastError(), "ld_syrk unpack_slice launch", err_buf, err_cap)) {
            return fail_drain(-8);
        }

        // Row-major X(m_rows, cur_n) viewed as col-major A(cur_n, m_rows) with lda = cur_panel_row_stride.
        // CUBLAS_FILL_MODE_UPPER + CUBLAS_OP_T computes A^T * A = X * X^T into lower triangle in row-major.
        if (!check_cublas(
                cublas.ssyrk(
                    ctx->cublas,
                    CUBLAS_FILL_MODE_UPPER,
                    CUBLAS_OP_T,
                    static_cast<int>(m_rows),
                    static_cast<int>(cur_n),
                    &alpha,
                    static_cast<const float*>(ctx->buf_grm_panel),
                    static_cast<int>(cur_panel_row_stride),
                    &beta,
                    static_cast<float*>(ctx->buf_grm_out),
                    static_cast<int>(gram_row_stride)
                ),
                "cublasSsyrk LD", err_buf, err_cap)) {
            return fail_drain(-9);
        }
    }

    // Normalize lower-triangle Gram -> symmetric r^2 in-place on GPU.
    // Reuse ctx->buf_luts (4 * m_rows floats >= (m_rows + 1) floats) for std_buf + bad_flag.
    float* dev_std = static_cast<float*>(ctx->buf_luts);
    uint32_t* dev_bad_flag = reinterpret_cast<uint32_t*>(dev_std + static_cast<size_t>(m_rows));
    if (!check_cuda(cudaMemsetAsync(dev_bad_flag, 0, sizeof(uint32_t), ctx->stream), "memset ld bad_flag", err_buf, err_cap)) {
        return fail_drain(-10);
    }
    ld_gram_diag_std_f32<<<(m_rows + 255u) / 256u, 256u, 0, ctx->stream>>>(
        static_cast<float*>(ctx->buf_grm_out),
        dev_std,
        dev_bad_flag,
        m_rows,
        static_cast<uint32_t>(gram_row_stride)
    );
    if (!check_cuda(cudaGetLastError(), "ld_gram_diag_std_f32 launch", err_buf, err_cap)) {
        return fail_drain(-10);
    }
    dim3 block_norm(16u, 16u, 1u);
    dim3 grid_norm((m_rows + 15u) / 16u, (m_rows + 15u) / 16u, 1u);
    ld_gram_to_r2_sym_f32<<<grid_norm, block_norm, 0, ctx->stream>>>(
        static_cast<float*>(ctx->buf_grm_out),
        dev_std,
        m_rows,
        static_cast<uint32_t>(gram_row_stride)
    );
    if (!check_cuda(cudaGetLastError(), "ld_gram_to_r2_sym_f32 launch", err_buf, err_cap)) {
        return fail_drain(-10);
    }

    uint32_t host_bad_flag = 0u;
    if (!check_cuda(cudaMemcpyAsync(&host_bad_flag, dev_bad_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx->stream), "D2H ld bad_flag", err_buf, err_cap)) {
        return fail_drain(-10);
    }

    // Direct D2H into caller-owned out_gram_f32 (eliminates 400 MB ctx->host_grm double-copy).
    if (gram_row_stride == static_cast<size_t>(m_rows)) {
        if (!check_cuda(cudaMemcpyAsync(out_gram_f32, ctx->buf_grm_out, need_out * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream), "D2H ld_syrk", err_buf, err_cap)) {
            return fail_drain(-10);
        }
    } else {
        const size_t row_bytes_out = static_cast<size_t>(m_rows) * sizeof(float);
        const size_t src_pitch = gram_row_stride * sizeof(float);
        if (!check_cuda(cudaMemcpy2DAsync(out_gram_f32, row_bytes_out, ctx->buf_grm_out, src_pitch, row_bytes_out, static_cast<size_t>(m_rows), cudaMemcpyDeviceToHost, ctx->stream), "D2H 2D ld_syrk", err_buf, err_cap)) {
            return fail_drain(-10);
        }
    }
    if (!check_cuda(cudaStreamSynchronize(ctx->stream), "sync ld_syrk", err_buf, err_cap)) {
        return fail_drain(-10);
    }
    if (host_bad_flag != 0u) {
        write_err(err_buf, err_cap, "Non-finite LD Gram diagonal from CUDA backend");
        return -11;
    }
    return 1;
}

static inline size_t align_up_16_cuda(size_t v) {
    return (v + 15u) & ~size_t(15u);
}

static int cuda_max6_pair_tile_impl(
    JxCudaBed2BitCtx* ctx,
    const uint64_t* bits_a,
    const uint32_t* n1_a,
    const float* y1_a,
    const uint32_t* groups_a,
    uint32_t m_a,
    const uint64_t* bits_b,
    const uint32_t* n1_b,
    const float* y1_b,
    const uint32_t* groups_b,
    uint32_t m_b,
    uint32_t row_words,
    const float* y_f32,
    uint32_t n,
    float total_y,
    uint32_t min_cell,
    uint32_t include_xor,
    uint32_t same_ab,
    bool filter_mode,
    float min_score,
    uint32_t* out_pairs_ij,
    float* out_scores_f32,
    size_t out_scores_len,
    uint64_t* out_meta,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !bits_a || !n1_a || !y1_a || !y_f32 || !out_scores_f32 ||
        m_a == 0u || m_b == 0u || n == 0u || row_words == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to jx_cuda_bed2bit_max6_pair_tile_f32");
        return -1;
    }
    if (filter_mode && (!out_pairs_ij || !out_meta || out_scores_len == 0u ||
                        !std::isfinite(min_score) || min_score < 0.0f)) {
        write_err(err_buf, err_cap, "invalid filter arguments to max6_pair_tile_filter_f32");
        return -1;
    }
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) return -2;
    if (same_ab != 0u) {
        if (m_a != m_b) {
            write_err(err_buf, err_cap, "same_ab requires m_a == m_b");
            return -1;
        }
        bits_b = bits_a;
        n1_b = n1_a;
        y1_b = y1_a;
        groups_b = groups_a;
    } else if (!bits_b || !n1_b || !y1_b) {
        write_err(err_buf, err_cap, "null B arguments to max6_pair_tile_f32");
        return -1;
    }
    const uint32_t needed_words = (n + 63u) / 64u;
    if (row_words < needed_words) {
        write_err(err_buf, err_cap, "row_words too small in max6_pair_tile_f32");
        return -2;
    }
    const size_t need_out = static_cast<size_t>(m_a) * static_cast<size_t>(m_b);
    if (!filter_mode && out_scores_len < need_out) {
        write_err(err_buf, err_cap, "out_scores_f32 too small in max6_pair_tile_f32");
        return -3;
    }
    if (!std::isfinite(total_y)) {
        write_err(err_buf, err_cap, "non-finite total_y in max6_pair_tile_f32");
        return -2;
    }
    float y_max = 0.0f;
    for (uint32_t s = 0u; s < n; ++s) {
        const float v = std::fabs(y_f32[s]);
        if (!std::isfinite(v)) {
            write_err(err_buf, err_cap, "non-finite y_f32 in max6_pair_tile_f32");
            return -2;
        }
        if (v > y_max) y_max = v;
    }
    for (uint32_t r = 0u; r < m_a; ++r) {
        if (!std::isfinite(y1_a[r])) {
            write_err(err_buf, err_cap, "non-finite y1_a in max6_pair_tile_f32");
            return -2;
        }
    }
    if (same_ab == 0u) {
        for (uint32_t r = 0u; r < m_b; ++r) {
            if (!std::isfinite(y1_b[r])) {
                write_err(err_buf, err_cap, "non-finite y1_b in max6_pair_tile_f32");
                return -2;
            }
        }
    }
    const float scale = (y_max > 0.0f) ? y_max : 1.0f;
    const float inv_scale = 1.0f / scale;
    if (!std::isfinite(inv_scale)) {
        write_err(err_buf, err_cap, "residual scale underflow in max6_pair_tile_f32");
        return -2;
    }
    const bool has_groups = (groups_a != nullptr && groups_b != nullptr);

    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!ctx->drain_if_dirty_locked(err_buf, err_cap)) return -7;
    auto fail_drain = [&](int rc) -> int {
        if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
            ctx->stream_dirty = true;
        }
        return rc;
    };

    const size_t bits_a_bytes = static_cast<size_t>(m_a) * static_cast<size_t>(row_words) * sizeof(uint64_t);
    const size_t bits_b_off = align_up_16_cuda(bits_a_bytes);
    const size_t bits_b_bytes = (same_ab != 0u)
        ? 0u
        : (static_cast<size_t>(m_b) * static_cast<size_t>(row_words) * sizeof(uint64_t));
    const size_t packed_total = bits_b_off + bits_b_bytes;

    const size_t off_y = 0u;
    const size_t off_n1_a = align_up_16_cuda(off_y + static_cast<size_t>(n) * sizeof(float));
    const size_t off_y1_a = align_up_16_cuda(off_n1_a + static_cast<size_t>(m_a) * sizeof(uint32_t));
    const size_t off_n1_b = align_up_16_cuda(off_y1_a + static_cast<size_t>(m_a) * sizeof(float));
    const size_t off_y1_b = align_up_16_cuda(off_n1_b + static_cast<size_t>(m_b) * sizeof(uint32_t));
    const size_t off_grp_a = align_up_16_cuda(off_y1_b + static_cast<size_t>(m_b) * sizeof(float));
    const size_t off_grp_b = has_groups
        ? align_up_16_cuda(off_grp_a + static_cast<size_t>(m_a) * sizeof(uint32_t))
        : off_grp_a;
    const size_t meta_total = has_groups
        ? (off_grp_b + static_cast<size_t>(m_b) * sizeof(uint32_t))
        : (off_grp_a + 16u);

    const uint32_t n_nibbles = needed_words * 16u;
    const size_t lut4_bytes = static_cast<size_t>(needed_words) * 256u * sizeof(int32_t);
    const uint32_t max_out_u32 = filter_mode
        ? static_cast<uint32_t>(std::min<size_t>(out_scores_len, UINT32_MAX))
        : 0u;
    const size_t off_out_scores = filter_mode ? 16u : 0u;
    const size_t off_out_pairs = filter_mode
        ? align_up_16_cuda(off_out_scores + static_cast<size_t>(max_out_u32) * sizeof(float))
        : 0u;
    const size_t out_bytes = filter_mode
        ? (off_out_pairs + static_cast<size_t>(max_out_u32) * 2u * sizeof(uint32_t))
        : (need_out * sizeof(float));

    ctx->max6_cache_valid = false;
    if (!ensure_device_buffer(ctx->buf_packed, ctx->cap_packed, packed_total, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_luts, ctx->cap_luts, meta_total, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_grm_panel, ctx->cap_grm_panel, lut4_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_out, ctx->cap_out, out_bytes, err_buf, err_cap)) {
        return -4;
    }

    uint8_t* d_bits = static_cast<uint8_t*>(ctx->buf_packed);
    uint8_t* d_meta = static_cast<uint8_t*>(ctx->buf_luts);
    uint8_t* d_out = static_cast<uint8_t*>(ctx->buf_out);
    if (!check_cuda(cudaMemcpyAsync(d_bits, bits_a, bits_a_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D bits_a max6", err_buf, err_cap) ||
        (same_ab == 0u && !check_cuda(cudaMemcpyAsync(d_bits + bits_b_off, bits_b, bits_b_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D bits_b max6", err_buf, err_cap)) ||
        !check_cuda(cudaMemcpyAsync(d_meta + off_y, y_f32, static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, ctx->stream), "H2D y max6", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(d_meta + off_n1_a, n1_a, static_cast<size_t>(m_a) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream), "H2D n1_a max6", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(d_meta + off_y1_a, y1_a, static_cast<size_t>(m_a) * sizeof(float), cudaMemcpyHostToDevice, ctx->stream), "H2D y1_a max6", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(d_meta + off_n1_b, n1_b, static_cast<size_t>(m_b) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream), "H2D n1_b max6", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(d_meta + off_y1_b, y1_b, static_cast<size_t>(m_b) * sizeof(float), cudaMemcpyHostToDevice, ctx->stream), "H2D y1_b max6", err_buf, err_cap) ||
        (has_groups && !check_cuda(cudaMemcpyAsync(d_meta + off_grp_a, groups_a, static_cast<size_t>(m_a) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream), "H2D grp_a max6", err_buf, err_cap)) ||
        (has_groups && !check_cuda(cudaMemcpyAsync(d_meta + off_grp_b, groups_b, static_cast<size_t>(m_b) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream), "H2D grp_b max6", err_buf, err_cap)) ||
        (filter_mode && !check_cuda(cudaMemsetAsync(d_out, 0, 16u, ctx->stream), "memset max6 filter meta", err_buf, err_cap))) {
        return fail_drain(-5);
    }

    int32_t* d_lut4 = static_cast<int32_t*>(ctx->buf_grm_panel);
    GarfieldBuildLut4Params lp{n, inv_scale};
    garfield_build_lut4_i32<<<(n_nibbles + 63u) / 64u, 64u, 0, ctx->stream>>>(
        reinterpret_cast<const float*>(d_meta + off_y),
        d_lut4,
        lp
    );
    if (!check_cuda(cudaGetLastError(), "garfield_build_lut4_i32", err_buf, err_cap)) {
        return fail_drain(-6);
    }

    const uint64_t tmask = ((n & 63u) == 0u) ? ~0ull : ((1ull << (n & 63u)) - 1ull);
    GarfieldMax6BitsetParams bp{
        tmask, m_a, m_b, n, row_words, needed_words, min_cell, include_xor,
        same_ab, has_groups ? 1u : 0u, filter_mode ? 1u : 0u, max_out_u32,
        total_y, scale, inv_scale, min_score, 0u
    };
    dim3 sc_block(16u, 16u, 1u);
    uint32_t sc_gy = std::min(ctx->max_grid_y, (m_a + 15u) / 16u);
    dim3 sc_grid((m_b + 15u) / 16u, std::max(1u, sc_gy), 1u);
    garfield_max6_bitset_f32<<<sc_grid, sc_block, 0, ctx->stream>>>(
        reinterpret_cast<const uint64_t*>(d_bits),
        reinterpret_cast<const uint64_t*>(d_bits + (same_ab != 0u ? 0u : bits_b_off)),
        d_lut4,
        reinterpret_cast<const uint32_t*>(d_meta + off_n1_a),
        reinterpret_cast<const float*>(d_meta + off_y1_a),
        reinterpret_cast<const uint32_t*>(d_meta + off_n1_b),
        reinterpret_cast<const float*>(d_meta + off_y1_b),
        reinterpret_cast<const uint32_t*>(d_meta + off_grp_a),
        reinterpret_cast<const uint32_t*>(d_meta + off_grp_b),
        reinterpret_cast<float*>(d_out + off_out_scores),
        reinterpret_cast<uint32_t*>(d_out + off_out_pairs),
        reinterpret_cast<uint32_t*>(d_out),
        bp
    );
    if (!check_cuda(cudaGetLastError(), "garfield_max6_bitset_f32", err_buf, err_cap)) {
        return fail_drain(-8);
    }
    if (filter_mode) {
        uint32_t host_meta[3] = {0u, 0u, 0u};
        if (!check_cuda(cudaMemcpyAsync(host_meta, d_out, 3u * sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx->stream), "D2H max6 filter meta", err_buf, err_cap) ||
            !check_cuda(cudaStreamSynchronize(ctx->stream), "sync max6 filter meta", err_buf, err_cap)) {
            return fail_drain(-8);
        }
        out_meta[0] = static_cast<uint64_t>(host_meta[0]);
        out_meta[1] = static_cast<uint64_t>(host_meta[1]);
        out_meta[2] = static_cast<uint64_t>(host_meta[2]);
        const uint32_t to_copy = std::min(host_meta[1], max_out_u32);
        if (to_copy > 0u) {
            if (!check_cuda(cudaMemcpyAsync(out_scores_f32, d_out + off_out_scores, static_cast<size_t>(to_copy) * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream), "D2H max6 filter scores", err_buf, err_cap) ||
                !check_cuda(cudaMemcpyAsync(out_pairs_ij, d_out + off_out_pairs, static_cast<size_t>(to_copy) * 2u * sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx->stream), "D2H max6 filter pairs", err_buf, err_cap) ||
                !check_cuda(cudaStreamSynchronize(ctx->stream), "sync max6 filter payload", err_buf, err_cap)) {
                return fail_drain(-8);
            }
        }
    } else {
        if (!check_cuda(cudaMemcpyAsync(out_scores_f32, d_out, out_bytes, cudaMemcpyDeviceToHost, ctx->stream), "D2H max6 scores", err_buf, err_cap) ||
            !check_cuda(cudaStreamSynchronize(ctx->stream), "sync max6_pair_tile", err_buf, err_cap)) {
            return fail_drain(-8);
        }
    }
    return 0;
}

int jx_cuda_bed2bit_max6_pair_tile_f32(
    JxCudaBed2BitCtx* ctx,
    const uint64_t* bits_a,
    const uint32_t* n1_a,
    const float* y1_a,
    const uint32_t* groups_a,
    uint32_t m_a,
    const uint64_t* bits_b,
    const uint32_t* n1_b,
    const float* y1_b,
    const uint32_t* groups_b,
    uint32_t m_b,
    uint32_t row_words,
    const float* y_f32,
    uint32_t n,
    float total_y,
    uint32_t min_cell,
    uint32_t include_xor,
    uint32_t same_ab,
    float* out_scores_f32,
    size_t out_scores_len,
    char* err_buf,
    size_t err_cap
) {
    return cuda_max6_pair_tile_impl(
        ctx, bits_a, n1_a, y1_a, groups_a, m_a, bits_b, n1_b, y1_b, groups_b, m_b,
        row_words, y_f32, n, total_y, min_cell, include_xor, same_ab,
        false, 0.0f, nullptr, out_scores_f32, out_scores_len, nullptr, err_buf, err_cap
    );
}

int jx_cuda_bed2bit_max6_pair_tile_filter_f32(
    JxCudaBed2BitCtx* ctx,
    const uint64_t* bits_a,
    const uint32_t* n1_a,
    const float* y1_a,
    const uint32_t* groups_a,
    uint32_t m_a,
    const uint64_t* bits_b,
    const uint32_t* n1_b,
    const float* y1_b,
    const uint32_t* groups_b,
    uint32_t m_b,
    uint32_t row_words,
    const float* y_f32,
    uint32_t n,
    float total_y,
    uint32_t min_cell,
    uint32_t include_xor,
    uint32_t same_ab,
    float min_score,
    uint32_t* out_pairs_ij,
    float* out_scores_f32,
    size_t max_out,
    uint64_t* out_meta,
    char* err_buf,
    size_t err_cap
) {
    return cuda_max6_pair_tile_impl(
        ctx, bits_a, n1_a, y1_a, groups_a, m_a, bits_b, n1_b, y1_b, groups_b, m_b,
        row_words, y_f32, n, total_y, min_cell, include_xor, same_ab,
        true, min_score, out_pairs_ij, out_scores_f32, max_out, out_meta, err_buf, err_cap
    );
}

int jx_cuda_bed2bit_max6_pair_blocks_f32(
    JxCudaBed2BitCtx* ctx,
    const uint64_t* bits,
    const uint32_t* n1,
    const float* y1,
    uint32_t m_rows,
    uint32_t row_words,
    const float* y_f32,
    uint32_t n,
    float total_y,
    uint32_t min_cell,
    uint32_t include_xor,
    const uint32_t* block_list,
    uint32_t num_blocks,
    float* out_scores_f32,
    size_t out_scores_len,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !bits || !n1 || !y1 || !y_f32 || !block_list || !out_scores_f32 ||
        m_rows == 0u || n == 0u || row_words == 0u || num_blocks == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to jx_cuda_bed2bit_max6_pair_blocks_f32");
        return -1;
    }
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) return -2;
    const uint32_t needed_words = (n + 63u) / 64u;
    if (row_words < needed_words) {
        write_err(err_buf, err_cap, "row_words too small in max6_pair_blocks_f32");
        return -2;
    }
    const size_t need_out = static_cast<size_t>(num_blocks) * 256u;
    if (out_scores_len < need_out) {
        write_err(err_buf, err_cap, "out_scores_f32 too small in max6_pair_blocks_f32");
        return -3;
    }
    if (!std::isfinite(total_y)) {
        write_err(err_buf, err_cap, "non-finite total_y in max6_pair_blocks_f32");
        return -2;
    }
    float y_max = 0.0f;
    for (uint32_t s = 0u; s < n; ++s) {
        const float v = std::fabs(y_f32[s]);
        if (!std::isfinite(v)) {
            write_err(err_buf, err_cap, "non-finite y_f32 in max6_pair_blocks_f32");
            return -2;
        }
        if (v > y_max) y_max = v;
    }
    for (uint32_t r = 0u; r < m_rows; ++r) {
        if (!std::isfinite(y1[r])) {
            write_err(err_buf, err_cap, "non-finite y1 in max6_pair_blocks_f32");
            return -2;
        }
    }
    const float scale = (y_max > 0.0f) ? y_max : 1.0f;
    const float inv_scale = 1.0f / scale;
    if (!std::isfinite(inv_scale)) {
        write_err(err_buf, err_cap, "residual scale underflow in max6_pair_blocks_f32");
        return -2;
    }

    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!ctx->drain_if_dirty_locked(err_buf, err_cap)) return -7;
    const auto t_fn0 = std::chrono::steady_clock::now();
    const char* prof_env = std::getenv("JX_GARFIELD_STAGE_PROFILE");
    const bool profile_cuda = (prof_env != nullptr && prof_env[0] == '1' && prof_env[1] == '\0');
    auto fail_drain = [&](int rc) -> int {
        ctx->max6_cache_valid = false;
        if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
            ctx->stream_dirty = true;
        }
        return rc;
    };

    const size_t bits_words = static_cast<size_t>(m_rows) * static_cast<size_t>(row_words);
    const size_t bits_bytes = bits_words * sizeof(uint64_t);
    const size_t off_y = 0u;
    const size_t off_n1 = align_up_16_cuda(off_y + static_cast<size_t>(n) * sizeof(float));
    const size_t off_y1 = align_up_16_cuda(off_n1 + static_cast<size_t>(m_rows) * sizeof(uint32_t));
    const size_t meta_total = align_up_16_cuda(off_y1 + static_cast<size_t>(m_rows) * sizeof(float));
    const size_t blks_bytes = static_cast<size_t>(num_blocks) * 2u * sizeof(uint32_t);

    const uint32_t n_nibbles = needed_words * 16u;
    const size_t lut4_bytes = static_cast<size_t>(needed_words) * 256u * sizeof(int32_t);
    const size_t out_bytes = need_out * sizeof(float);

    auto hash_u64 = [](uint64_t h, uint64_t v) -> uint64_t {
        h ^= v;
        h *= 1099511628211ull;
        return h;
    };
    uint64_t fp = 14695981039346656037ull;
    fp = hash_u64(fp, bits[0]);
    fp = hash_u64(fp, bits[bits_words / 2u]);
    fp = hash_u64(fp, bits[bits_words - 1u]);
    fp = hash_u64(fp, static_cast<uint64_t>(n1[0]) | (static_cast<uint64_t>(n1[m_rows - 1u]) << 32u));
    uint32_t y_first_bits = 0u, y_last_bits = 0u;
    std::memcpy(&y_first_bits, &y_f32[0], sizeof(uint32_t));
    std::memcpy(&y_last_bits, &y_f32[n - 1u], sizeof(uint32_t));
    fp = hash_u64(fp, static_cast<uint64_t>(y_first_bits) | (static_cast<uint64_t>(y_last_bits) << 32u));

    const bool cache_hit = ctx->max6_cache_valid
        && ctx->max6_cache_bits_ptr == bits
        && ctx->max6_cache_n1_ptr == n1
        && ctx->max6_cache_y1_ptr == y1
        && ctx->max6_cache_y_ptr == y_f32
        && ctx->max6_cache_m_rows == m_rows
        && ctx->max6_cache_row_words == row_words
        && ctx->max6_cache_n == n
        && ctx->max6_cache_scale == scale
        && ctx->max6_cache_total_y == total_y
        && ctx->max6_cache_fingerprint == fp
        && ctx->cap_packed == ctx->max6_cache_cap_packed
        && ctx->cap_luts == ctx->max6_cache_cap_luts
        && ctx->cap_grm_panel == ctx->max6_cache_cap_grm_panel
        && ctx->cap_packed >= bits_bytes
        && ctx->cap_luts >= meta_total
        && ctx->cap_grm_panel >= lut4_bytes;

    if (!ensure_device_buffer(ctx->buf_row_idx, ctx->cap_row_idx, blks_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_out, ctx->cap_out, out_bytes, err_buf, err_cap)) {
        ctx->max6_cache_valid = false;
        return -4;
    }
    if (!cache_hit) {
        if (!ensure_device_buffer(ctx->buf_packed, ctx->cap_packed, bits_bytes, err_buf, err_cap) ||
            !ensure_device_buffer(ctx->buf_luts, ctx->cap_luts, meta_total, err_buf, err_cap) ||
            !ensure_device_buffer(ctx->buf_grm_panel, ctx->cap_grm_panel, lut4_bytes, err_buf, err_cap)) {
            ctx->max6_cache_valid = false;
            return -4;
        }
    }

    uint8_t* d_bits = static_cast<uint8_t*>(ctx->buf_packed);
    uint8_t* d_meta = static_cast<uint8_t*>(ctx->buf_luts);
    int32_t* d_lut4 = static_cast<int32_t*>(ctx->buf_grm_panel);
    uint32_t* d_blks = static_cast<uint32_t*>(ctx->buf_row_idx);

    if (!cache_hit) {
        if (!check_cuda(cudaMemcpyAsync(d_bits, bits, bits_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D bits max6_blocks", err_buf, err_cap) ||
            !check_cuda(cudaMemcpyAsync(d_meta + off_y, y_f32, static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, ctx->stream), "H2D y max6_blocks", err_buf, err_cap) ||
            !check_cuda(cudaMemcpyAsync(d_meta + off_n1, n1, static_cast<size_t>(m_rows) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream), "H2D n1 max6_blocks", err_buf, err_cap) ||
            !check_cuda(cudaMemcpyAsync(d_meta + off_y1, y1, static_cast<size_t>(m_rows) * sizeof(float), cudaMemcpyHostToDevice, ctx->stream), "H2D y1 max6_blocks", err_buf, err_cap)) {
            return fail_drain(-5);
        }
        GarfieldBuildLut4Params lp{n, inv_scale};
        garfield_build_lut4_i32<<<(n_nibbles + 63u) / 64u, 64u, 0, ctx->stream>>>(
            reinterpret_cast<const float*>(d_meta + off_y),
            d_lut4,
            lp
        );
        if (!check_cuda(cudaGetLastError(), "garfield_build_lut4_i32 blocks", err_buf, err_cap)) {
            return fail_drain(-6);
        }
    }
    if (!check_cuda(cudaMemcpyAsync(d_blks, block_list, blks_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D blks max6_blocks", err_buf, err_cap)) {
        return fail_drain(-5);
    }
    const auto t_k0 = std::chrono::steady_clock::now();

    const uint64_t tmask = ((n & 63u) == 0u) ? ~0ull : ((1ull << (n & 63u)) - 1ull);
    GarfieldMax6BitsetParams bp{
        tmask, m_rows, num_blocks, n, row_words, needed_words, min_cell, include_xor,
        1u, 0u, 0u, 0u, total_y, scale, inv_scale, 0.0f, 0u
    };
    dim3 sc_block(8u, 8u, 1u);
    dim3 sc_grid(num_blocks, 1u, 1u);
    garfield_max6_bitset_blocks_f32<<<sc_grid, sc_block, 0, ctx->stream>>>(
        reinterpret_cast<const uint64_t*>(d_bits),
        d_lut4,
        reinterpret_cast<const uint32_t*>(d_meta + off_n1),
        reinterpret_cast<const float*>(d_meta + off_y1),
        d_blks,
        static_cast<float*>(ctx->buf_out),
        bp
    );
    if (!check_cuda(cudaGetLastError(), "garfield_max6_bitset_blocks_f32", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(out_scores_f32, ctx->buf_out, out_bytes, cudaMemcpyDeviceToHost, ctx->stream), "D2H max6_blocks scores", err_buf, err_cap) ||
        !check_cuda(cudaStreamSynchronize(ctx->stream), "sync max6_pair_blocks", err_buf, err_cap)) {
        return fail_drain(-8);
    }
    if (profile_cuda) {
        const auto t_end = std::chrono::steady_clock::now();
        const double h2d_lut_ms = std::chrono::duration<double, std::milli>(t_k0 - t_fn0).count();
        const double kernel_d2h_ms = std::chrono::duration<double, std::milli>(t_end - t_k0).count();
        const double total_ms = std::chrono::duration<double, std::milli>(t_end - t_fn0).count();
        std::fprintf(
            stderr,
            "[MAX6-CUDA-REDUCE] mode=refine cache_hit=%d m=%u n=%u blocks=%u total=%.2fms (h2d_lut=%.2fms kernel_d2h=%.2fms)\n",
            cache_hit ? 1 : 0, m_rows, n, num_blocks, total_ms, h2d_lut_ms, kernel_d2h_ms
        );
    }
    return 0;
}

int jx_cuda_bed2bit_max6_pair_blocks_reduce_f32(
    JxCudaBed2BitCtx* ctx,
    const uint64_t* bits,
    const uint32_t* n1,
    const float* y1,
    uint32_t m_rows,
    uint32_t row_words,
    const float* y_f32,
    uint32_t n,
    float total_y,
    uint32_t min_cell,
    uint32_t include_xor,
    const uint32_t* block_list,
    uint32_t num_blocks,
    GarfieldBlockSummary* out_summaries,
    size_t out_summaries_len,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !bits || !n1 || !y1 || !y_f32 || !block_list || !out_summaries ||
        m_rows == 0u || n == 0u || row_words == 0u || num_blocks == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to jx_cuda_bed2bit_max6_pair_blocks_reduce_f32");
        return -1;
    }
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) return -2;
    const uint32_t needed_words = (n + 63u) / 64u;
    if (row_words < needed_words) {
        write_err(err_buf, err_cap, "row_words too small in max6_pair_blocks_reduce_f32");
        return -2;
    }
    if (out_summaries_len < static_cast<size_t>(num_blocks)) {
        write_err(err_buf, err_cap, "out_summaries too small in max6_pair_blocks_reduce_f32");
        return -3;
    }
    if (!std::isfinite(total_y)) {
        write_err(err_buf, err_cap, "non-finite total_y in max6_pair_blocks_reduce_f32");
        return -2;
    }
    float y_max = 0.0f;
    for (uint32_t s = 0u; s < n; ++s) {
        const float v = std::fabs(y_f32[s]);
        if (!std::isfinite(v)) {
            write_err(err_buf, err_cap, "non-finite y_f32 in max6_pair_blocks_reduce_f32");
            return -2;
        }
        if (v > y_max) y_max = v;
    }
    for (uint32_t r = 0u; r < m_rows; ++r) {
        if (!std::isfinite(y1[r])) {
            write_err(err_buf, err_cap, "non-finite y1 in max6_pair_blocks_reduce_f32");
            return -2;
        }
    }
    const float scale = (y_max > 0.0f) ? y_max : 1.0f;
    const float inv_scale = 1.0f / scale;
    if (!std::isfinite(inv_scale)) {
        write_err(err_buf, err_cap, "residual scale underflow in max6_pair_blocks_reduce_f32");
        return -2;
    }

    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!ctx->drain_if_dirty_locked(err_buf, err_cap)) return -7;
    const auto t_fn0 = std::chrono::steady_clock::now();
    const char* prof_env = std::getenv("JX_GARFIELD_STAGE_PROFILE");
    const bool profile_cuda = (prof_env != nullptr && prof_env[0] == '1' && prof_env[1] == '\0');
    auto fail_drain = [&](int rc) -> int {
        ctx->max6_cache_valid = false;
        if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
            ctx->stream_dirty = true;
        }
        return rc;
    };

    const size_t bits_words = static_cast<size_t>(m_rows) * static_cast<size_t>(row_words);
    const size_t bits_bytes = bits_words * sizeof(uint64_t);
    const size_t off_y = 0u;
    const size_t off_n1 = align_up_16_cuda(off_y + static_cast<size_t>(n) * sizeof(float));
    const size_t off_y1 = align_up_16_cuda(off_n1 + static_cast<size_t>(m_rows) * sizeof(uint32_t));
    const size_t meta_total = align_up_16_cuda(off_y1 + static_cast<size_t>(m_rows) * sizeof(float));
    const size_t blks_bytes = static_cast<size_t>(num_blocks) * 2u * sizeof(uint32_t);

    const uint32_t n_nibbles = needed_words * 16u;
    const size_t lut4_bytes = static_cast<size_t>(needed_words) * 256u * sizeof(int32_t);
    const size_t out_bytes = static_cast<size_t>(num_blocks) * sizeof(GarfieldBlockSummary);

    auto hash_u64 = [](uint64_t h, uint64_t v) -> uint64_t {
        h ^= v;
        h *= 1099511628211ull;
        return h;
    };
    uint64_t fp = 14695981039346656037ull;
    fp = hash_u64(fp, bits[0]);
    fp = hash_u64(fp, bits[bits_words / 2u]);
    fp = hash_u64(fp, bits[bits_words - 1u]);
    fp = hash_u64(fp, static_cast<uint64_t>(n1[0]) | (static_cast<uint64_t>(n1[m_rows - 1u]) << 32u));
    uint32_t y_first_bits = 0u, y_last_bits = 0u;
    std::memcpy(&y_first_bits, &y_f32[0], sizeof(uint32_t));
    std::memcpy(&y_last_bits, &y_f32[n - 1u], sizeof(uint32_t));
    fp = hash_u64(fp, static_cast<uint64_t>(y_first_bits) | (static_cast<uint64_t>(y_last_bits) << 32u));

    const bool cache_hit = ctx->max6_cache_valid
        && ctx->max6_cache_bits_ptr == bits
        && ctx->max6_cache_n1_ptr == n1
        && ctx->max6_cache_y1_ptr == y1
        && ctx->max6_cache_y_ptr == y_f32
        && ctx->max6_cache_m_rows == m_rows
        && ctx->max6_cache_row_words == row_words
        && ctx->max6_cache_n == n
        && ctx->max6_cache_scale == scale
        && ctx->max6_cache_total_y == total_y
        && ctx->max6_cache_fingerprint == fp
        && ctx->cap_packed == ctx->max6_cache_cap_packed
        && ctx->cap_luts == ctx->max6_cache_cap_luts
        && ctx->cap_grm_panel == ctx->max6_cache_cap_grm_panel
        && ctx->cap_packed >= bits_bytes
        && ctx->cap_luts >= meta_total
        && ctx->cap_grm_panel >= lut4_bytes;

    if (!ensure_device_buffer(ctx->buf_row_idx, ctx->cap_row_idx, blks_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_out, ctx->cap_out, out_bytes, err_buf, err_cap)) {
        ctx->max6_cache_valid = false;
        return -4;
    }
    if (!cache_hit) {
        if (!ensure_device_buffer(ctx->buf_packed, ctx->cap_packed, bits_bytes, err_buf, err_cap) ||
            !ensure_device_buffer(ctx->buf_luts, ctx->cap_luts, meta_total, err_buf, err_cap) ||
            !ensure_device_buffer(ctx->buf_grm_panel, ctx->cap_grm_panel, lut4_bytes, err_buf, err_cap)) {
            ctx->max6_cache_valid = false;
            return -4;
        }
    }

    uint8_t* d_bits = static_cast<uint8_t*>(ctx->buf_packed);
    uint8_t* d_meta = static_cast<uint8_t*>(ctx->buf_luts);
    int32_t* d_lut4 = static_cast<int32_t*>(ctx->buf_grm_panel);
    uint32_t* d_blks = static_cast<uint32_t*>(ctx->buf_row_idx);

    if (!cache_hit) {
        if (!check_cuda(cudaMemcpyAsync(d_bits, bits, bits_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D bits max6_blocks_reduce", err_buf, err_cap) ||
            !check_cuda(cudaMemcpyAsync(d_meta + off_y, y_f32, static_cast<size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, ctx->stream), "H2D y max6_blocks_reduce", err_buf, err_cap) ||
            !check_cuda(cudaMemcpyAsync(d_meta + off_n1, n1, static_cast<size_t>(m_rows) * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream), "H2D n1 max6_blocks_reduce", err_buf, err_cap) ||
            !check_cuda(cudaMemcpyAsync(d_meta + off_y1, y1, static_cast<size_t>(m_rows) * sizeof(float), cudaMemcpyHostToDevice, ctx->stream), "H2D y1 max6_blocks_reduce", err_buf, err_cap)) {
            return fail_drain(-5);
        }
        GarfieldBuildLut4Params lp{n, inv_scale};
        garfield_build_lut4_i32<<<(n_nibbles + 63u) / 64u, 64u, 0, ctx->stream>>>(
            reinterpret_cast<const float*>(d_meta + off_y),
            d_lut4,
            lp
        );
        if (!check_cuda(cudaGetLastError(), "garfield_build_lut4_i32 blocks_reduce", err_buf, err_cap)) {
            return fail_drain(-6);
        }
    }
    if (!check_cuda(cudaMemcpyAsync(d_blks, block_list, blks_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D blks max6_blocks_reduce", err_buf, err_cap)) {
        return fail_drain(-5);
    }
    const auto t_k0 = std::chrono::steady_clock::now();

    const uint64_t tmask = ((n & 63u) == 0u) ? ~0ull : ((1ull << (n & 63u)) - 1ull);
    GarfieldMax6BitsetParams bp{
        tmask, m_rows, num_blocks, n, row_words, needed_words, min_cell, include_xor,
        1u, 0u, 0u, 0u, total_y, scale, inv_scale, 0.0f, 0u
    };
    dim3 sc_block(8u, 8u, 1u);
    dim3 sc_grid(num_blocks, 1u, 1u);
    garfield_max6_bitset_blocks_reduce_f32<<<sc_grid, sc_block, 0, ctx->stream>>>(
        reinterpret_cast<const uint64_t*>(d_bits),
        d_lut4,
        reinterpret_cast<const uint32_t*>(d_meta + off_n1),
        reinterpret_cast<const float*>(d_meta + off_y1),
        d_blks,
        static_cast<GarfieldBlockSummary*>(ctx->buf_out),
        bp
    );
    if (!check_cuda(cudaGetLastError(), "garfield_max6_bitset_blocks_reduce_f32", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(out_summaries, ctx->buf_out, out_bytes, cudaMemcpyDeviceToHost, ctx->stream), "D2H max6_blocks_reduce summaries", err_buf, err_cap) ||
        !check_cuda(cudaStreamSynchronize(ctx->stream), "sync max6_pair_blocks_reduce", err_buf, err_cap)) {
        return fail_drain(-8);
    }
    ctx->max6_cache_valid = true;
    ctx->max6_cache_bits_ptr = bits;
    ctx->max6_cache_n1_ptr = n1;
    ctx->max6_cache_y1_ptr = y1;
    ctx->max6_cache_y_ptr = y_f32;
    ctx->max6_cache_m_rows = m_rows;
    ctx->max6_cache_row_words = row_words;
    ctx->max6_cache_n = n;
    ctx->max6_cache_scale = scale;
    ctx->max6_cache_total_y = total_y;
    ctx->max6_cache_fingerprint = fp;
    ctx->max6_cache_cap_packed = ctx->cap_packed;
    ctx->max6_cache_cap_luts = ctx->cap_luts;
    ctx->max6_cache_cap_grm_panel = ctx->cap_grm_panel;
    if (profile_cuda) {
        const auto t_end = std::chrono::steady_clock::now();
        const double h2d_lut_ms = std::chrono::duration<double, std::milli>(t_k0 - t_fn0).count();
        const double kernel_d2h_ms = std::chrono::duration<double, std::milli>(t_end - t_k0).count();
        const double total_ms = std::chrono::duration<double, std::milli>(t_end - t_fn0).count();
        std::fprintf(
            stderr,
            "[MAX6-CUDA-REDUCE] mode=reduce cache_hit=%d m=%u n=%u blocks=%u total=%.2fms (h2d_lut=%.2fms kernel_d2h=%.2fms)\n",
            cache_hit ? 1 : 0, m_rows, n, num_blocks, total_ms, h2d_lut_ms, kernel_d2h_ms
        );
    }
    return 0;
}

} // extern "C"

// =============================================================================
// GARFIELD GRM-INT Dense P_C CUDA Offload
// =============================================================================

namespace {

__device__ __forceinline__ double grm_int_warp_reduce_sum_f64(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ uint32_t grm_int_warp_reduce_sum_u32(uint32_t val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ uint8_t grm_int_fwl_score_device(
    double a00,
    double a11,
    double a01,
    double b0,
    double b1,
    double t0,
    double t1,
    double q,
    double c,
    double interaction_reference,
    double score_scale,
    double* out_chisq
) {
    constexpr double GRM_INT_DENOMINATOR_EPS = 1.0e-12;
    const double qnan = __longlong_as_double(0x7ff8000000000000LL);
    *out_chisq = qnan;
    if (!isfinite(a00) || !isfinite(a11) || !isfinite(a01) ||
        !isfinite(b0) || !isfinite(b1) || !isfinite(t0) || !isfinite(t1) ||
        !isfinite(q) || !isfinite(c) || !isfinite(interaction_reference) ||
        !isfinite(score_scale) || score_scale <= 0.0) {
        return 3u;
    }
    const double metric_scale = fmax(a00, a11);
    if (!(a00 > 0.0 && a11 > 0.0 && isfinite(metric_scale) && metric_scale > 0.0)) {
        return 1u;
    }
    const double d0 = a00 / metric_scale;
    const double d1 = a11 / metric_scale;
    const double off = a01 / metric_scale;
    const double relative_det = d0 * d1 - off * off;
    if (!(isfinite(relative_det) && relative_det > GRM_INT_DENOMINATOR_EPS * d0 * d1)) {
        return 1u;
    }
    const double by0 = b0 / metric_scale;
    const double by1 = b1 / metric_scale;
    const double th0 = t0 / metric_scale;
    const double th1 = t1 / metric_scale;
    const double beta_y0 = (d1 * by0 - off * by1) / relative_det;
    const double beta_y1 = (-off * by0 + d0 * by1) / relative_det;
    const double beta_h0 = (d1 * th0 - off * th1) / relative_det;
    const double beta_h1 = (-off * th0 + d0 * th1) / relative_det;
    const double numerator = c - t0 * beta_y0 - t1 * beta_y1;
    const double denominator = q - t0 * beta_h0 - t1 * beta_h1;
    const double denominator_scale = fmax(
        fmax(fabs(q), fabs(t0 * beta_h0)),
        fmax(fabs(t1 * beta_h1), fabs(interaction_reference))
    );
    if (!isfinite(beta_y0) || !isfinite(beta_y1) ||
        !isfinite(beta_h0) || !isfinite(beta_h1) ||
        !isfinite(numerator) || !isfinite(denominator)) {
        return 3u;
    }
    if (!(isfinite(denominator_scale) && denominator_scale > 0.0 &&
          denominator > GRM_INT_DENOMINATOR_EPS * denominator_scale)) {
        return 2u;
    }
    const double chisq = score_scale * numerator * numerator / denominator;
    if (isfinite(chisq) && chisq >= 0.0) {
        *out_chisq = chisq;
        return 0u;
    }
    return 3u;
}

// Kernel 1: Per-endpoint support, b_e = x_e' py, d_e = x_e' metric_diag
__global__ void grm_int_endpoint_prep_kernel(
    const uint64_t* __restrict__ ep_bits,
    const double* __restrict__ d_py,
    const double* __restrict__ d_metric_diag,
    uint32_t* __restrict__ out_support,
    double* __restrict__ out_b,
    double* __restrict__ out_d,
    uint32_t ep_count,
    uint32_t words,
    uint64_t last_mask
) {
    const uint32_t e = blockIdx.x;
    if (e >= ep_count) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5u;
    const uint64_t* row = ep_bits + static_cast<uint64_t>(e) * static_cast<uint64_t>(words);

    uint32_t loc_sup = 0u;
    double loc_b = 0.0;
    double loc_d = 0.0;
    for (uint32_t w = tid; w < words; w += blockDim.x) {
        const uint64_t valid = (w + 1u == words) ? last_mask : ~0ull;
        unsigned long long bw = static_cast<unsigned long long>(row[w] & valid);
        loc_sup += static_cast<uint32_t>(__popcll(bw));
        const uint32_t base = w << 6u;
        while (bw != 0ull) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(bw)) - 1);
            bw &= (bw - 1ull);
            const uint32_t s = base + bit;
            loc_b += d_py[s];
            loc_d += d_metric_diag[s];
        }
    }

    loc_sup = grm_int_warp_reduce_sum_u32(loc_sup);
    loc_b = grm_int_warp_reduce_sum_f64(loc_b);
    loc_d = grm_int_warp_reduce_sum_f64(loc_d);

    __shared__ uint32_t sh_sup[4];
    __shared__ double sh_b[4];
    __shared__ double sh_d[4];
    if (lane == 0u) {
        sh_sup[wid] = loc_sup;
        sh_b[wid] = loc_b;
        sh_d[wid] = loc_d;
    }
    __syncthreads();
    if (tid == 0u) {
        const uint32_t n_warps = blockDim.x >> 5u;
        uint32_t tot_sup = 0u;
        double tot_b = 0.0;
        double tot_d = 0.0;
        for (uint32_t w = 0u; w < n_warps; ++w) {
            tot_sup += sh_sup[w];
            tot_b += sh_b[w];
            tot_d += sh_d[w];
        }
        out_support[e] = tot_sup;
        out_b[e] = tot_b;
        out_d[e] = tot_d;
    }
}

// Kernel 2: 1-bit sparse Z = X_endpoints @ P_C (FP64, 16 endpoints x 128 cols per block)
__global__ void grm_int_sparse_x_pc_kernel(
    const uint64_t* __restrict__ ep_bits,
    const uint32_t* __restrict__ ep_support,
    const double* __restrict__ d_pc,
    const double* __restrict__ d_z_ones,
    double* __restrict__ out_z,
    uint32_t ep_count,
    uint32_t n,
    uint32_t words,
    uint64_t last_mask
) {
    constexpr uint32_t E_TILE = 16u;
    const uint32_t e_base = blockIdx.y * E_TILE;
    if (e_base >= ep_count) return;
    const uint32_t cur_e = (ep_count - e_base < E_TILE) ? (ep_count - e_base) : E_TILE;
    const uint32_t tid = threadIdx.x;
    const uint32_t col = blockIdx.x * blockDim.x + tid;

    __shared__ uint8_t sh_comp[E_TILE];
    __shared__ uint64_t sh_bits[E_TILE];
    __shared__ uint64_t sh_union;

    if (tid < E_TILE) {
        sh_comp[tid] = (tid < cur_e && ep_support[e_base + tid] > (n >> 1u)) ? 1u : 0u;
    }
    __syncthreads();

    double acc[E_TILE];
    #pragma unroll
    for (uint32_t k = 0u; k < E_TILE; ++k) {
        acc[k] = 0.0;
    }

    for (uint32_t w = 0u; w < words; ++w) {
        if (tid < E_TILE) {
            const uint64_t valid = (w + 1u == words) ? last_mask : ~0ull;
            unsigned long long bw = 0ull;
            if (tid < cur_e) {
                uint64_t raw = ep_bits[static_cast<uint64_t>(e_base + tid) * static_cast<uint64_t>(words) + w];
                if (sh_comp[tid] != 0u) raw = ~raw;
                bw = static_cast<unsigned long long>(raw & valid);
            }
            sh_bits[tid] = static_cast<uint64_t>(bw);
            unsigned long long u = bw;
            u |= __shfl_xor_sync(0x0000ffffu, u, 8);
            u |= __shfl_xor_sync(0x0000ffffu, u, 4);
            u |= __shfl_xor_sync(0x0000ffffu, u, 2);
            u |= __shfl_xor_sync(0x0000ffffu, u, 1);
            if (tid == 0u) {
                sh_union = static_cast<uint64_t>(u);
            }
        }
        __syncthreads();

        unsigned long long u = static_cast<unsigned long long>(sh_union);
        const uint32_t row_base = w << 6u;
        while (u != 0ull) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(u)) - 1);
            u &= (u - 1ull);
            const uint32_t r = row_base + bit;
            const double p_val = (col < n)
                ? d_pc[static_cast<uint64_t>(r) * static_cast<uint64_t>(n) + static_cast<uint64_t>(col)]
                : 0.0;
            const uint64_t bmask = 1ull << bit;
            #pragma unroll
            for (uint32_t k = 0u; k < E_TILE; ++k) {
                if ((sh_bits[k] & bmask) != 0ull) {
                    acc[k] += p_val;
                }
            }
        }
        __syncthreads();
    }

    if (col < n) {
        const double z1_c = d_z_ones[col];
        for (uint32_t k = 0u; k < cur_e; ++k) {
            const double val = (sh_comp[k] != 0u) ? (z1_c - acc[k]) : acc[k];
            out_z[static_cast<uint64_t>(e_base + k) * static_cast<uint64_t>(n) + static_cast<uint64_t>(col)] = val;
        }
    }
}

// Kernel 3: Per-endpoint a_diag_e = x_e' z_e and z_sum_e = 1' z_e
__global__ void grm_int_endpoint_reduce_z_kernel(
    const uint64_t* __restrict__ ep_bits,
    const double* __restrict__ d_ep_z,
    double* __restrict__ out_a_diag,
    double* __restrict__ out_z_sum,
    uint32_t ep_count,
    uint32_t n,
    uint32_t words
) {
    const uint32_t e = blockIdx.x;
    if (e >= ep_count) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5u;
    const uint64_t* row_bits = ep_bits + static_cast<uint64_t>(e) * static_cast<uint64_t>(words);
    const double* z_row = d_ep_z + static_cast<uint64_t>(e) * static_cast<uint64_t>(n);

    double loc_a = 0.0;
    double loc_z = 0.0;
    for (uint32_t s = tid; s < n; s += blockDim.x) {
        const double zs = z_row[s];
        loc_z += zs;
        if (((row_bits[s >> 6u] >> (s & 63u)) & 1ull) != 0ull) {
            loc_a += zs;
        }
    }

    loc_a = grm_int_warp_reduce_sum_f64(loc_a);
    loc_z = grm_int_warp_reduce_sum_f64(loc_z);

    __shared__ double sh_a[4];
    __shared__ double sh_z[4];
    if (lane == 0u) {
        sh_a[wid] = loc_a;
        sh_z[wid] = loc_z;
    }
    __syncthreads();
    if (tid == 0u) {
        const uint32_t n_warps = blockDim.x >> 5u;
        double tot_a = 0.0;
        double tot_z = 0.0;
        for (uint32_t w = 0u; w < n_warps; ++w) {
            tot_a += sh_a[w];
            tot_z += sh_z[w];
        }
        out_a_diag[e] = tot_a;
        out_z_sum[e] = tot_z;
    }
}

// Kernel 4: Warp-per-pair exact min-cell q_cell + FWL interaction score
__global__ void grm_int_score_pairs_warp_kernel(
    const uint64_t* __restrict__ ep_bits,
    const double* __restrict__ d_ep_z,
    const uint32_t* __restrict__ ep_support,
    const double* __restrict__ ep_a_diag,
    const double* __restrict__ ep_b,
    const double* __restrict__ ep_d,
    const double* __restrict__ ep_z_sum,
    const double* __restrict__ d_pc,
    const double* __restrict__ d_py,
    const double* __restrict__ d_metric_diag,
    const double* __restrict__ d_z_ones,
    const uint32_t* __restrict__ pairs_ij,
    double* __restrict__ out_chisq,
    uint8_t* __restrict__ out_status,
    uint32_t n_pairs,
    uint32_t n,
    uint32_t words,
    uint64_t last_mask,
    uint32_t warps_per_block,
    uint32_t warp_sh_stride_bytes,
    double ones_z_ones,
    double py_sum,
    double d_tot,
    double score_scale
) {
    extern __shared__ uint8_t sh_raw[];

    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t pair_idx = blockIdx.x * warps_per_block + warp_id;
    if (pair_idx >= n_pairs) return;

    uint16_t* s_idx = reinterpret_cast<uint16_t*>(
        sh_raw + static_cast<size_t>(warp_id) * static_cast<size_t>(warp_sh_stride_bytes)
    );

    const uint32_t left = pairs_ij[static_cast<uint64_t>(pair_idx) * 2ull + 0ull];
    const uint32_t right = pairs_ij[static_cast<uint64_t>(pair_idx) * 2ull + 1ull];
    const uint64_t* row0 = ep_bits + static_cast<uint64_t>(left) * static_cast<uint64_t>(words);
    const uint64_t* row1 = ep_bits + static_cast<uint64_t>(right) * static_cast<uint64_t>(words);
    const double* z0 = d_ep_z + static_cast<uint64_t>(left) * static_cast<uint64_t>(n);
    const double* z1 = d_ep_z + static_cast<uint64_t>(right) * static_cast<uint64_t>(n);

    const uint32_t s0 = ep_support[left];
    const uint32_t s1 = ep_support[right];

    // 1. Count n11 across words
    uint32_t loc_n11 = 0u;
    for (uint32_t w = lane; w < words; w += 32u) {
        const uint64_t valid = (w + 1u == words) ? last_mask : ~0ull;
        const unsigned long long inter = static_cast<unsigned long long>(row0[w] & row1[w] & valid);
        loc_n11 += static_cast<uint32_t>(__popcll(inter));
    }
    const uint32_t n11 = __shfl_sync(0xffffffffu, grm_int_warp_reduce_sum_u32(loc_n11), 0);

    const uint32_t counts[4] = { n + n11 - s0 - s1, s1 - n11, s0 - n11, n11 };
    uint32_t chosen = 0u;
    for (uint32_t c_idx = 1u; c_idx < 4u; ++c_idx) {
        if (counts[c_idx] < counts[chosen]) {
            chosen = c_idx;
        }
    }

    // 2. Compact S_min sample indices into per-warp shared memory
    uint32_t s_len = 0u;
    for (uint32_t w0 = 0u; w0 < words; w0 += 32u) {
        const uint32_t w = w0 + lane;
        unsigned long long sel = 0ull;
        if (w < words) {
            const uint64_t valid = (w + 1u == words) ? last_mask : ~0ull;
            const uint64_t b0_w = row0[w];
            const uint64_t b1_w = row1[w];
            uint64_t raw = 0ull;
            if (chosen == 0u) raw = ~(b0_w | b1_w);
            else if (chosen == 1u) raw = (~b0_w) & b1_w;
            else if (chosen == 2u) raw = b0_w & (~b1_w);
            else raw = b0_w & b1_w;
            sel = static_cast<unsigned long long>(raw & valid);
        }
        const uint32_t cnt = static_cast<uint32_t>(__popcll(sel));
        uint32_t prefix = cnt;
        #pragma unroll
        for (int delta = 1; delta < 32; delta <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, prefix, delta);
            if (lane >= static_cast<uint32_t>(delta)) {
                prefix += up;
            }
        }
        uint32_t write_pos = s_len + (prefix - cnt);
        const uint32_t chunk_total = __shfl_sync(0xffffffffu, prefix, 31);
        const uint32_t base = w << 6u;
        while (sel != 0ull) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(sel)) - 1);
            sel &= (sel - 1ull);
            s_idx[write_pos++] = static_cast<uint16_t>(base + bit);
        }
        s_len += chunk_total;
    }
    __syncwarp();

    // 3. Exact upper-triangular quadratic form q_cell on S_min (2-row unrolled MLP + __ldg)
    double loc_q_diag = 0.0;
    double loc_q_upper = 0.0;
    uint32_t i = 0u;
    for (; i + 1u < s_len; i += 2u) {
        const uint32_t r0 = static_cast<uint32_t>(s_idx[i]);
        const uint32_t r1 = static_cast<uint32_t>(s_idx[i + 1u]);
        const double* p_row0 = d_pc + static_cast<uint64_t>(r0) * static_cast<uint64_t>(n);
        const double* p_row1 = d_pc + static_cast<uint64_t>(r1) * static_cast<uint64_t>(n);
        if (lane == 0u) {
            loc_q_diag += __ldg(&p_row0[r0]) + __ldg(&p_row1[r1]);
            loc_q_upper += __ldg(&p_row0[r1]);
        }
        for (uint32_t j = i + 2u + lane; j < s_len; j += 32u) {
            const uint32_t col = static_cast<uint32_t>(s_idx[j]);
            loc_q_upper += __ldg(&p_row0[col]) + __ldg(&p_row1[col]);
        }
    }
    if (i < s_len && lane == 0u) {
        const uint32_t r = static_cast<uint32_t>(s_idx[i]);
        loc_q_diag += __ldg(&d_pc[static_cast<uint64_t>(r) * static_cast<uint64_t>(n) + static_cast<uint64_t>(r)]);
    }

    // 4. Pairwise cross-terms a01_lr, a01_rl and 11-cell projections
    const bool comp0 = (s0 > (n >> 1u));
    const bool comp1 = (s1 > (n >> 1u));
    double loc_a01_lr = 0.0;
    double loc_a01_rl = 0.0;
    for (uint32_t w = lane; w < words; w += 32u) {
        const uint64_t valid = (w + 1u == words) ? last_mask : ~0ull;
        const uint32_t base = w << 6u;
        unsigned long long sel0 = static_cast<unsigned long long>((comp0 ? ~row0[w] : row0[w]) & valid);
        while (sel0 != 0ull) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(sel0)) - 1);
            sel0 &= (sel0 - 1ull);
            loc_a01_lr += z1[base + bit];
        }
        unsigned long long sel1 = static_cast<unsigned long long>((comp1 ? ~row1[w] : row1[w]) & valid);
        while (sel1 != 0ull) {
            const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(sel1)) - 1);
            sel1 &= (sel1 - 1ull);
            loc_a01_rl += z0[base + bit];
        }
    }

    double loc_u0 = 0.0;
    double loc_u1 = 0.0;
    double loc_w11 = 0.0;
    double loc_c11 = 0.0;
    double loc_d11 = 0.0;
    if (chosen == 3u) {
        for (uint32_t idx = lane; idx < s_len; idx += 32u) {
            const uint32_t s = static_cast<uint32_t>(s_idx[idx]);
            loc_u0 += z0[s];
            loc_u1 += z1[s];
            loc_w11 += d_z_ones[s];
            loc_c11 += d_py[s];
            loc_d11 += d_metric_diag[s];
        }
    } else {
        for (uint32_t w = lane; w < words; w += 32u) {
            const uint64_t valid = (w + 1u == words) ? last_mask : ~0ull;
            unsigned long long sel = static_cast<unsigned long long>(row0[w] & row1[w] & valid);
            const uint32_t base = w << 6u;
            while (sel != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(sel)) - 1);
                sel &= (sel - 1ull);
                const uint32_t s = base + bit;
                loc_u0 += z0[s];
                loc_u1 += z1[s];
                loc_w11 += d_z_ones[s];
                loc_c11 += d_py[s];
                loc_d11 += d_metric_diag[s];
            }
        }
    }

    const double q_upper = grm_int_warp_reduce_sum_f64(loc_q_upper);
    const double sum_a01_lr = grm_int_warp_reduce_sum_f64(loc_a01_lr);
    const double sum_a01_rl = grm_int_warp_reduce_sum_f64(loc_a01_rl);
    const double u0 = grm_int_warp_reduce_sum_f64(loc_u0);
    const double u1 = grm_int_warp_reduce_sum_f64(loc_u1);
    const double w11_z_ones = grm_int_warp_reduce_sum_f64(loc_w11);
    const double c11 = grm_int_warp_reduce_sum_f64(loc_c11);
    const double d11 = grm_int_warp_reduce_sum_f64(loc_d11);

    if (lane == 0u) {
        const double q_cell = loc_q_diag + 2.0 * q_upper;
        const double m0 = static_cast<double>(s0) / static_cast<double>(n);
        const double m1 = static_cast<double>(s1) / static_cast<double>(n);
        const double a00 = ep_a_diag[left];
        const double a11 = ep_a_diag[right];
        const double b0 = ep_b[left];
        const double b1 = ep_b[right];
        const double d0 = ep_d[left];
        const double d1 = ep_d[right];
        const double z_sum_0 = ep_z_sum[left];
        const double z_sum_1 = ep_z_sum[right];

        const double a01_lr = comp0 ? (z_sum_1 - sum_a01_lr) : sum_a01_lr;
        const double a01_rl = comp1 ? (z_sum_0 - sum_a01_rl) : sum_a01_rl;
        const double a01 = 0.5 * (a01_lr + a01_rl);

        double q_11 = q_cell;
        if (chosen == 0u) {
            q_11 = q_cell - a00 - a11 - 2.0 * a01 + 2.0 * u0 + 2.0 * u1
                 - ones_z_ones + 2.0 * z_sum_0 + 2.0 * z_sum_1 - 2.0 * w11_z_ones;
        } else if (chosen == 1u) {
            q_11 = q_cell - a11 + 2.0 * u1;
        } else if (chosen == 2u) {
            q_11 = q_cell - a00 + 2.0 * u0;
        }

        const double t0 = u0 - m1 * a00 - m0 * a01 + m0 * m1 * z_sum_0;
        const double t1 = u1 - m1 * a01 - m0 * a11 + m0 * m1 * z_sum_1;
        const double q = q_11 - 2.0 * m1 * u0 - 2.0 * m0 * u1
                       + 2.0 * m0 * m1 * w11_z_ones
                       + m1 * m1 * a00
                       + m0 * m0 * a11
                       + 2.0 * m0 * m1 * a01
                       - 2.0 * m0 * m1 * m1 * z_sum_0
                       - 2.0 * m0 * m0 * m1 * z_sum_1
                       + m0 * m0 * m1 * m1 * ones_z_ones;
        const double c = c11 - m1 * b0 - m0 * b1 + m0 * m1 * py_sum;
        const double interaction_reference = (1.0 - 2.0 * m0) * (1.0 - 2.0 * m1) * d11
                                           + m1 * m1 * (1.0 - 2.0 * m0) * d0
                                           + m0 * m0 * (1.0 - 2.0 * m1) * d1
                                           + m0 * m0 * m1 * m1 * d_tot;

        double chisq = 0.0;
        const uint8_t status = grm_int_fwl_score_device(
            a00, a11, a01, b0, b1, t0, t1, q, c,
            interaction_reference, score_scale, &chisq
        );
        out_chisq[pair_idx] = chisq;
        out_status[pair_idx] = status;
    }
}

// 8-slice INT8 Ozaki quantization of P_C (column-scaled, 7 bits/slice = 56 bits -> full FP64 accuracy)
// Stored transposed as d_pc_i8[s * n_pad * n_pad + c * n_pad + r] for CUBLAS_OP_T x CUBLAS_OP_N IMMA.
constexpr uint32_t GRM_INT_OZAKI_SLICES = 8u;

__global__ void grm_int_ozaki_quantize_pc_kernel(
    const double* __restrict__ d_pc,
    int8_t* __restrict__ d_pc_i8,
    double* __restrict__ d_col_scale0,
    uint32_t n,
    uint32_t n_pad
) {
    const uint32_t c = blockIdx.x;
    if (c >= n) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wid = tid >> 5u;

    double loc_max = 0.0;
    for (uint32_t r = tid; r < n; r += blockDim.x) {
        const double v = fabs(d_pc[static_cast<uint64_t>(r) * static_cast<uint64_t>(n) + static_cast<uint64_t>(c)]);
        if (v > loc_max) loc_max = v;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const double other = __shfl_down_sync(0xffffffffu, loc_max, offset);
        if (other > loc_max) loc_max = other;
    }
    __shared__ double sh_max[8];
    __shared__ double sh_delta0;
    if (lane == 0u) {
        sh_max[wid] = loc_max;
    }
    __syncthreads();
    if (tid == 0u) {
        double m = 0.0;
        const uint32_t n_warps = blockDim.x >> 5u;
        for (uint32_t w = 0u; w < n_warps; ++w) {
            if (sh_max[w] > m) m = sh_max[w];
        }
        double d0 = 0.0;
        if (m > 0.0 && isfinite(m)) {
            int exp_c = 0;
            (void)frexp(m, &exp_c);
            d0 = ldexp(1.0, exp_c - 6);
        }
        d_col_scale0[c] = d0;
        sh_delta0 = d0;
    }
    __syncthreads();

    const double delta0 = sh_delta0;
    if (delta0 == 0.0) return;

    const uint64_t slice_stride = static_cast<uint64_t>(n_pad) * static_cast<uint64_t>(n_pad);
    const uint64_t col_off = static_cast<uint64_t>(c) * static_cast<uint64_t>(n_pad);
    constexpr uint32_t kOzakiSlices = 8u;
    for (uint32_t r = tid; r < n; r += blockDim.x) {
        double rem = d_pc[static_cast<uint64_t>(r) * static_cast<uint64_t>(n) + static_cast<uint64_t>(c)];
        double delta = delta0;
        #pragma unroll
        for (uint32_t s = 0u; s < kOzakiSlices; ++s) {
            long long q_ll = llrint(rem / delta);
            if (q_ll > 64LL) q_ll = 64LL;
            else if (q_ll < -64LL) q_ll = -64LL;
            d_pc_i8[static_cast<uint64_t>(s) * slice_stride + col_off + static_cast<uint64_t>(r)] = static_cast<int8_t>(q_ll);
            rem -= static_cast<double>(q_ll) * delta;
            delta *= (1.0 / 128.0);
        }
    }
}

__global__ void grm_int_unpack_bits_to_i8_kernel(
    const uint64_t* __restrict__ ep_bits,
    int8_t* __restrict__ out_x_i8,
    uint32_t m_rows,
    uint32_t m_pad,
    uint32_t n,
    uint32_t n_pad,
    uint32_t words
) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m_pad || col >= n_pad) return;
    int8_t v = 0;
    if (row < m_rows && col < n) {
        const uint64_t w = ep_bits[static_cast<uint64_t>(row) * static_cast<uint64_t>(words) + (col >> 6u)];
        v = static_cast<int8_t>((w >> (col & 63u)) & 1ull);
    }
    out_x_i8[static_cast<uint64_t>(row) * static_cast<uint64_t>(n_pad) + static_cast<uint64_t>(col)] = v;
}

__global__ void grm_int_ozaki_accum_i32_to_f64_kernel(
    const int32_t* __restrict__ z_i32,
    const double* __restrict__ d_col_scale0,
    double* __restrict__ out_z_f64,
    uint32_t m_rows,
    uint32_t n,
    uint32_t n_pad,
    double slice_pow2,
    uint32_t accumulate
) {
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= m_rows || col >= n) return;
    const int32_t q = z_i32[static_cast<uint64_t>(row) * static_cast<uint64_t>(n_pad) + static_cast<uint64_t>(col)];
    const double term = static_cast<double>(q) * (d_col_scale0[col] * slice_pow2);
    const uint64_t dst_idx = static_cast<uint64_t>(row) * static_cast<uint64_t>(n) + static_cast<uint64_t>(col);
    if (accumulate != 0u) {
        out_z_f64[dst_idx] += term;
    } else {
        out_z_f64[dst_idx] = term;
    }
}

__global__ void grm_int_cache_store_misses_kernel(
    const double* __restrict__ miss_z,
    const uint32_t* __restrict__ miss_support,
    const double* __restrict__ miss_a_diag,
    const double* __restrict__ miss_b,
    const double* __restrict__ miss_d,
    const double* __restrict__ miss_z_sum,
    const uint32_t* __restrict__ miss_cache_slot,
    double* __restrict__ cache_z,
    uint32_t* __restrict__ cache_support,
    double* __restrict__ cache_a_diag,
    double* __restrict__ cache_b,
    double* __restrict__ cache_d,
    double* __restrict__ cache_z_sum,
    uint32_t miss_count,
    uint32_t n
) {
    const uint32_t m = blockIdx.y;
    if (m >= miss_count) return;
    const uint32_t dst_slot = miss_cache_slot[m];
    if (dst_slot == 0xffffffffu) return;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < n) {
        cache_z[static_cast<uint64_t>(dst_slot) * static_cast<uint64_t>(n) + static_cast<uint64_t>(col)] =
            miss_z[static_cast<uint64_t>(m) * static_cast<uint64_t>(n) + static_cast<uint64_t>(col)];
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        cache_support[dst_slot] = miss_support[m];
        cache_a_diag[dst_slot] = miss_a_diag[m];
        cache_b[dst_slot] = miss_b[m];
        cache_d[dst_slot] = miss_d[m];
        cache_z_sum[dst_slot] = miss_z_sum[m];
    }
}

__global__ void grm_int_cache_assemble_ep_kernel(
    const uint32_t* __restrict__ ep_src_tag,
    const double* __restrict__ cache_z,
    const uint32_t* __restrict__ cache_support,
    const double* __restrict__ cache_a_diag,
    const double* __restrict__ cache_b,
    const double* __restrict__ cache_d,
    const double* __restrict__ cache_z_sum,
    const double* __restrict__ miss_z,
    const uint32_t* __restrict__ miss_support,
    const double* __restrict__ miss_a_diag,
    const double* __restrict__ miss_b,
    const double* __restrict__ miss_d,
    const double* __restrict__ miss_z_sum,
    double* __restrict__ ep_z,
    uint32_t* __restrict__ ep_support,
    double* __restrict__ ep_a_diag,
    double* __restrict__ ep_b,
    double* __restrict__ ep_d,
    double* __restrict__ ep_z_sum,
    uint32_t ep_count,
    uint32_t n
) {
    const uint32_t e = blockIdx.y;
    if (e >= ep_count) return;
    const uint32_t tag = ep_src_tag[e];
    const bool is_hit = ((tag & 0x80000000u) != 0u);
    const uint32_t src_idx = tag & 0x7fffffffu;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < n) {
        const double* src_z = is_hit
            ? (cache_z + static_cast<uint64_t>(src_idx) * static_cast<uint64_t>(n))
            : (miss_z + static_cast<uint64_t>(src_idx) * static_cast<uint64_t>(n));
        ep_z[static_cast<uint64_t>(e) * static_cast<uint64_t>(n) + static_cast<uint64_t>(col)] = src_z[col];
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        if (is_hit) {
            ep_support[e] = cache_support[src_idx];
            ep_a_diag[e] = cache_a_diag[src_idx];
            ep_b[e] = cache_b[src_idx];
            ep_d[e] = cache_d[src_idx];
            ep_z_sum[e] = cache_z_sum[src_idx];
        } else {
            ep_support[e] = miss_support[src_idx];
            ep_a_diag[e] = miss_a_diag[src_idx];
            ep_b[e] = miss_b[src_idx];
            ep_d[e] = miss_d[src_idx];
            ep_z_sum[e] = miss_z_sum[src_idx];
        }
    }
}

static uint64_t grm_int_hash_bitset(const uint64_t* row, uint32_t words, uint64_t last_mask) {
    uint64_t h = 0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(words);
    for (uint32_t w = 0u; w < words; ++w) {
        uint64_t v = row[w];
        if (w + 1u == words) v &= last_mask;
        v += 0x9e3779b97f4a7c15ull;
        v = (v ^ (v >> 30u)) * 0xbf58476d1ce4e5b9ull;
        v = (v ^ (v >> 27u)) * 0x94d049bb133111ebull;
        v ^= (v >> 31u);
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
    }
    return h;
}

static bool grm_int_bitset_equal(
    const uint64_t* a,
    const uint64_t* b,
    uint32_t words,
    uint64_t last_mask
) {
    for (uint32_t w = 0u; w + 1u < words; ++w) {
        if (a[w] != b[w]) return false;
    }
    return (words == 0u) || (((a[words - 1u] ^ b[words - 1u]) & last_mask) == 0ull);
}

static bool grm_int_env_flag_enabled(const char* name, bool default_val) {
    const char* raw = std::getenv(name);
    if (!raw || raw[0] == '\0') return default_val;
    return !(raw[0] == '0' || raw[0] == 'f' || raw[0] == 'F' || raw[0] == 'n' || raw[0] == 'N');
}

} // namespace

struct JxCudaGrmIntCtx {
    int device_id = 0;
    uint32_t n = 0u;
    uint32_t n_pad = 0u;
    uint32_t words = 0u;
    uint64_t last_mask = ~0ull;
    double ones_z_ones = 0.0;
    double py_sum = 0.0;
    double d_tot = 0.0;

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    std::mutex mu;
    bool stream_dirty = false;
    bool ozaki_ready = false;

    // Trait-resident device buffers
    void* d_pc = nullptr;
    void* d_py = nullptr;
    void* d_metric_diag = nullptr;
    void* d_z_ones = nullptr;

    // Trait-resident 8-slice INT8 Ozaki P_C buffers
    void* d_pc_i8 = nullptr;
    void* d_col_scale0 = nullptr;
    void* d_x_i8 = nullptr;
    size_t cap_x_i8 = 0u;
    void* d_z_i32 = nullptr;
    size_t cap_z_i32 = 0u;

    // Cross-batch GPU-resident exact bitset-keyed endpoint cache
    uint32_t cache_cap = 0u;
    uint32_t cache_epoch = 0u;
    uint32_t cache_evict_rr = 0u;
    void* d_cache_z = nullptr;
    void* d_cache_support = nullptr;
    void* d_cache_a_diag = nullptr;
    void* d_cache_b = nullptr;
    void* d_cache_d = nullptr;
    void* d_cache_z_sum = nullptr;
    std::vector<uint64_t> host_cache_bits;
    std::vector<uint64_t> host_cache_hash;
    std::vector<uint8_t> host_cache_valid;
    std::vector<uint32_t> host_slot_epoch;

    // Miss staging buffers (used when cache is active)
    void* d_miss_bits = nullptr;
    size_t cap_miss_bits = 0u;
    void* d_miss_z = nullptr;
    size_t cap_miss_z = 0u;
    void* d_miss_support = nullptr;
    size_t cap_miss_support = 0u;
    void* d_miss_a_diag = nullptr;
    size_t cap_miss_a_diag = 0u;
    void* d_miss_b = nullptr;
    size_t cap_miss_b = 0u;
    void* d_miss_d = nullptr;
    size_t cap_miss_d = 0u;
    void* d_miss_z_sum = nullptr;
    size_t cap_miss_z_sum = 0u;
    void* d_miss_cache_slot = nullptr;
    size_t cap_miss_cache_slot = 0u;
    void* d_ep_src_tag = nullptr;
    size_t cap_ep_src_tag = 0u;
    std::vector<uint64_t> host_miss_bits;
    std::vector<uint32_t> host_miss_cache_slot;
    std::vector<uint64_t> host_miss_hash;
    std::vector<uint32_t> host_ep_src_tag;

    // Reusable per-batch scratch buffers
    void* d_ep_bits = nullptr;
    size_t cap_ep_bits = 0u;
    void* d_ep_z = nullptr;
    size_t cap_ep_z = 0u;
    void* d_ep_support = nullptr;
    size_t cap_ep_support = 0u;
    void* d_ep_a_diag = nullptr;
    size_t cap_ep_a_diag = 0u;
    void* d_ep_b = nullptr;
    size_t cap_ep_b = 0u;
    void* d_ep_d = nullptr;
    size_t cap_ep_d = 0u;
    void* d_ep_z_sum = nullptr;
    size_t cap_ep_z_sum = 0u;
    void* d_pairs_ij = nullptr;
    size_t cap_pairs_ij = 0u;
    void* d_out_chisq = nullptr;
    size_t cap_out_chisq = 0u;
    void* d_out_status = nullptr;
    size_t cap_out_status = 0u;

    // Optional CUDA events for per-stage profiling when JX_GARFIELD_STAGE_PROFILE=1
    bool prof_enabled = false;
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    cudaEvent_t ev2 = nullptr;
    cudaEvent_t ev3 = nullptr;
    cudaEvent_t ev4 = nullptr;
    uint64_t prof_calls = 0ull;
    uint64_t prof_endpoints = 0ull;
    uint64_t prof_cache_hits = 0ull;
    uint64_t prof_cache_misses = 0ull;
    uint64_t prof_pairs = 0ull;
    double prof_total_ms = 0.0;
    double prof_h2d_prep_ms = 0.0;
    double prof_xpc_ms = 0.0;
    double prof_qpairs_ms = 0.0;
    double prof_d2h_ms = 0.0;
};

static int grm_int_compute_x_pc_locked(
    JxCudaGrmIntCtx* g,
    const uint64_t* d_bits,
    const uint32_t* d_support,
    double* d_out_z,
    uint32_t m_rows,
    char* err_buf,
    size_t err_cap
) {
    if (m_rows == 0u) return 0;
    if (g->ozaki_ready && g->cublas != nullptr && g->d_pc_i8 != nullptr && g->d_col_scale0 != nullptr) {
        const CublasApi& cublas = load_cublas_api();
        if (cublas.available && cublas.gemm_ex != nullptr) {
            const uint32_t m_pad = round_up_u32(m_rows, 16u);
            const uint32_t n_pad = g->n_pad;
            const size_t x_i8_bytes = static_cast<size_t>(m_pad) * static_cast<size_t>(n_pad) * sizeof(int8_t);
            const size_t z_i32_bytes = static_cast<size_t>(m_pad) * static_cast<size_t>(n_pad) * sizeof(int32_t);
            if (ensure_device_buffer(g->d_x_i8, g->cap_x_i8, x_i8_bytes, err_buf, err_cap) &&
                ensure_device_buffer(g->d_z_i32, g->cap_z_i32, z_i32_bytes, err_buf, err_cap)) {
                dim3 block_u(32u, 8u, 1u);
                dim3 grid_u((n_pad + 31u) / 32u, (m_pad + 7u) / 8u, 1u);
                grm_int_unpack_bits_to_i8_kernel<<<grid_u, block_u, 0, g->stream>>>(
                    d_bits,
                    static_cast<int8_t*>(g->d_x_i8),
                    m_rows,
                    m_pad,
                    g->n,
                    n_pad,
                    g->words
                );
                if (!check_cuda(cudaGetLastError(), "grm_int_unpack_bits_to_i8_kernel", err_buf, err_cap)) {
                    return -6;
                }

                const int32_t alpha_i32 = 1;
                const int32_t beta_i32 = 0;
                const uint64_t slice_stride = static_cast<uint64_t>(n_pad) * static_cast<uint64_t>(n_pad);
                const int8_t* pc_i8_base = static_cast<const int8_t*>(g->d_pc_i8);
                dim3 block_acc(32u, 8u, 1u);
                dim3 grid_acc((g->n + 31u) / 32u, (m_rows + 7u) / 8u, 1u);

                bool ozaki_ok = true;
                double slice_pow2 = 1.0;
                for (uint32_t s = 0u; s < GRM_INT_OZAKI_SLICES; ++s) {
                    cublasStatus_t st = cublas.gemm_ex(
                        g->cublas,
                        CUBLAS_OP_T,
                        CUBLAS_OP_N,
                        static_cast<int>(n_pad),
                        static_cast<int>(m_pad),
                        static_cast<int>(n_pad),
                        &alpha_i32,
                        pc_i8_base + static_cast<uint64_t>(s) * slice_stride,
                        CUDA_R_8I,
                        static_cast<int>(n_pad),
                        g->d_x_i8,
                        CUDA_R_8I,
                        static_cast<int>(n_pad),
                        &beta_i32,
                        g->d_z_i32,
                        CUDA_R_32I,
                        static_cast<int>(n_pad),
                        CUBLAS_COMPUTE_32I,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP
                    );
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        st = cublas.gemm_ex(
                            g->cublas,
                            CUBLAS_OP_T,
                            CUBLAS_OP_N,
                            static_cast<int>(n_pad),
                            static_cast<int>(m_pad),
                            static_cast<int>(n_pad),
                            &alpha_i32,
                            pc_i8_base + static_cast<uint64_t>(s) * slice_stride,
                            CUDA_R_8I,
                            static_cast<int>(n_pad),
                            g->d_x_i8,
                            CUDA_R_8I,
                            static_cast<int>(n_pad),
                            &beta_i32,
                            g->d_z_i32,
                            CUDA_R_32I,
                            static_cast<int>(n_pad),
                            CUBLAS_COMPUTE_32I,
                            CUBLAS_GEMM_DEFAULT
                        );
                    }
                    if (st != CUBLAS_STATUS_SUCCESS) {
                        ozaki_ok = false;
                        g->ozaki_ready = false;
                        break;
                    }
                    grm_int_ozaki_accum_i32_to_f64_kernel<<<grid_acc, block_acc, 0, g->stream>>>(
                        static_cast<const int32_t*>(g->d_z_i32),
                        static_cast<const double*>(g->d_col_scale0),
                        d_out_z,
                        m_rows,
                        g->n,
                        n_pad,
                        slice_pow2,
                        (s > 0u) ? 1u : 0u
                    );
                    if (!check_cuda(cudaGetLastError(), "grm_int_ozaki_accum_i32_to_f64_kernel", err_buf, err_cap)) {
                        return -6;
                    }
                    slice_pow2 *= (1.0 / 128.0);
                }
                if (ozaki_ok) {
                    return 0;
                }
            } else if (err_buf && err_cap > 0u) {
                err_buf[0] = '\0';
            }
        }
    }

    // Fallback: 1-bit sparse FP64 kernel
    dim3 grid_xpc((g->n + 127u) / 128u, (m_rows + 15u) / 16u, 1u);
    grm_int_sparse_x_pc_kernel<<<grid_xpc, 128, 0, g->stream>>>(
        d_bits,
        d_support,
        static_cast<const double*>(g->d_pc),
        static_cast<const double*>(g->d_z_ones),
        d_out_z,
        m_rows,
        g->n,
        g->words,
        g->last_mask
    );
    if (!check_cuda(cudaGetLastError(), "grm_int_sparse_x_pc_kernel launch", err_buf, err_cap)) {
        return -6;
    }
    return 0;
}

extern "C" {

JxCudaGrmIntCtx* jx_cuda_bed2bit_grm_int_create(
    JxCudaBed2BitCtx* ctx,
    const double* p_c,
    const double* projected_y,
    const double* metric_diag,
    const double* z_ones,
    uint32_t n,
    double ones_z_ones,
    double py_sum,
    double d_tot,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !p_c || !projected_y || !metric_diag || !z_ones || n == 0u || n > 65535u) {
        write_err(err_buf, err_cap, "Invalid arguments to jx_cuda_bed2bit_grm_int_create");
        return nullptr;
    }
    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) {
        return nullptr;
    }

    const size_t pc_bytes = static_cast<size_t>(n) * static_cast<size_t>(n) * sizeof(double);
    const size_t vec_bytes = static_cast<size_t>(n) * sizeof(double);
    const size_t alloc_pc = std::max<size_t>(pc_bytes, 64u);
    const size_t alloc_vec = std::max<size_t>(vec_bytes, 64u);
    const size_t total_alloc = alloc_pc + alloc_vec * 3u;

    void* d_pc = nullptr;
    void* d_py = nullptr;
    void* d_metric_diag = nullptr;
    void* d_z_ones = nullptr;
    {
        std::lock_guard<std::mutex> alloc_lock(cuda_device_alloc_mutex(ctx->device_id));
        if (!cuda_check_vram_budget_delta(total_alloc, err_buf, err_cap)) {
            return nullptr;
        }
        if (!check_cuda(cudaMalloc(&d_pc, alloc_pc), "cudaMalloc grm_int P_C", err_buf, err_cap) ||
            !check_cuda(cudaMalloc(&d_py, alloc_vec), "cudaMalloc grm_int py", err_buf, err_cap) ||
            !check_cuda(cudaMalloc(&d_metric_diag, alloc_vec), "cudaMalloc grm_int metric_diag", err_buf, err_cap) ||
            !check_cuda(cudaMalloc(&d_z_ones, alloc_vec), "cudaMalloc grm_int z_ones", err_buf, err_cap)) {
            if (d_pc) cudaFree(d_pc);
            if (d_py) cudaFree(d_py);
            if (d_metric_diag) cudaFree(d_metric_diag);
            if (d_z_ones) cudaFree(d_z_ones);
            return nullptr;
        }
    }

    cudaStream_t stream = nullptr;
    if (!check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags grm_int", err_buf, err_cap)) {
        cudaFree(d_pc);
        cudaFree(d_py);
        cudaFree(d_metric_diag);
        cudaFree(d_z_ones);
        return nullptr;
    }

    if (!check_cuda(cudaMemcpyAsync(d_pc, p_c, pc_bytes, cudaMemcpyHostToDevice, stream), "H2D grm_int P_C", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(d_py, projected_y, vec_bytes, cudaMemcpyHostToDevice, stream), "H2D grm_int py", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(d_metric_diag, metric_diag, vec_bytes, cudaMemcpyHostToDevice, stream), "H2D grm_int metric_diag", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(d_z_ones, z_ones, vec_bytes, cudaMemcpyHostToDevice, stream), "H2D grm_int z_ones", err_buf, err_cap) ||
        !check_cuda(cudaStreamSynchronize(stream), "sync grm_int create", err_buf, err_cap)) {
        cudaStreamDestroy(stream);
        cudaFree(d_pc);
        cudaFree(d_py);
        cudaFree(d_metric_diag);
        cudaFree(d_z_ones);
        return nullptr;
    }

    auto* g = new JxCudaGrmIntCtx();
    g->device_id = ctx->device_id;
    g->n = n;
    g->n_pad = round_up_u32(n, 16u);
    g->words = (n + 63u) / 64u;
    const uint32_t rem = n % 64u;
    g->last_mask = (rem == 0u) ? ~0ull : ((1ull << rem) - 1ull);
    g->ones_z_ones = ones_z_ones;
    g->py_sum = py_sum;
    g->d_tot = d_tot;
    g->stream = stream;
    g->d_pc = d_pc;
    g->d_py = d_py;
    g->d_metric_diag = d_metric_diag;
    g->d_z_ones = d_z_ones;

    // Opportunistically initialize dedicated cuBLAS handle + 8-slice INT8 Ozaki P_C.
    const CublasApi& cublas = load_cublas_api();
    if (grm_int_env_flag_enabled("JX_GARFIELD_GRM_INT_OZAKI", true) && cublas.available && cublas.gemm_ex != nullptr) {
        cublasHandle_t h = nullptr;
        if (cublas.create(&h) == CUBLAS_STATUS_SUCCESS && cublas.set_stream(h, stream) == CUBLAS_STATUS_SUCCESS) {
            const size_t pc_i8_bytes = static_cast<size_t>(GRM_INT_OZAKI_SLICES)
                * static_cast<size_t>(g->n_pad) * static_cast<size_t>(g->n_pad) * sizeof(int8_t);
            const size_t alloc_pc_i8 = std::max<size_t>(pc_i8_bytes, 64u);
            const size_t alloc_scale = std::max<size_t>(vec_bytes, 64u);
            void* d_pc_i8 = nullptr;
            void* d_col_scale0 = nullptr;
            char tmp_err[128] = {0};
            bool alloc_ok = false;
            {
                std::lock_guard<std::mutex> alloc_lock(cuda_device_alloc_mutex(ctx->device_id));
                if (cuda_check_vram_budget_delta(alloc_pc_i8 + alloc_scale, tmp_err, sizeof(tmp_err)) &&
                    cudaMalloc(&d_pc_i8, alloc_pc_i8) == cudaSuccess &&
                    cudaMalloc(&d_col_scale0, alloc_scale) == cudaSuccess) {
                    alloc_ok = true;
                }
            }
            if (alloc_ok) {
                if (cudaMemsetAsync(d_pc_i8, 0, pc_i8_bytes, stream) == cudaSuccess) {
                    grm_int_ozaki_quantize_pc_kernel<<<n, 256, 0, stream>>>(
                        static_cast<const double*>(d_pc),
                        static_cast<int8_t*>(d_pc_i8),
                        static_cast<double*>(d_col_scale0),
                        n,
                        g->n_pad
                    );
                    if (cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(stream) == cudaSuccess) {
                        g->cublas = h;
                        g->d_pc_i8 = d_pc_i8;
                        g->d_col_scale0 = d_col_scale0;
                        g->ozaki_ready = true;
                    }
                }
            }
            if (!g->ozaki_ready) {
                if (d_pc_i8) cudaFree(d_pc_i8);
                if (d_col_scale0) cudaFree(d_col_scale0);
                if (cublas.destroy) cublas.destroy(h);
            }
        } else if (h && cublas.destroy) {
            cublas.destroy(h);
        }
    }

    // Opt-in GPU-resident 2-way endpoint Z cache (up to 256 MiB / 12.5% free VRAM).
    // Disabled by default because streaming window scans typically have ~1% cross-batch
    // endpoint reuse; enable via JX_GARFIELD_GRM_INT_CACHE=1 when reuse is high.
    if (grm_int_env_flag_enabled("JX_GARFIELD_GRM_INT_CACHE", false)) {
        size_t free_mem = 0u;
        size_t total_mem = 0u;
        if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess && free_mem > 0u) {
            const size_t max_cache_bytes = std::min<size_t>(256ull * 1024ull * 1024ull, free_mem / 8u);
            const size_t per_slot = static_cast<size_t>(n) * sizeof(double) + sizeof(uint32_t) + 4u * sizeof(double);
            uint32_t chosen_cap = 0u;
            const uint32_t candidates[3] = { 8192u, 4096u, 2048u };
            for (uint32_t cap : candidates) {
                if (static_cast<size_t>(cap) * per_slot <= max_cache_bytes) {
                    chosen_cap = cap;
                    break;
                }
            }
            if (chosen_cap > 0u) {
                const size_t cz_bytes = static_cast<size_t>(chosen_cap) * static_cast<size_t>(n) * sizeof(double);
                const size_t cu32_bytes = static_cast<size_t>(chosen_cap) * sizeof(uint32_t);
                const size_t cf64_bytes = static_cast<size_t>(chosen_cap) * sizeof(double);
                const size_t tot_cache = cz_bytes + cu32_bytes + 4u * cf64_bytes;
                char tmp_err[128] = {0};
                std::lock_guard<std::mutex> alloc_lock(cuda_device_alloc_mutex(ctx->device_id));
                if (cuda_check_vram_budget_delta(tot_cache, tmp_err, sizeof(tmp_err))) {
                    if (cudaMalloc(&g->d_cache_z, cz_bytes) == cudaSuccess &&
                        cudaMalloc(&g->d_cache_support, cu32_bytes) == cudaSuccess &&
                        cudaMalloc(&g->d_cache_a_diag, cf64_bytes) == cudaSuccess &&
                        cudaMalloc(&g->d_cache_b, cf64_bytes) == cudaSuccess &&
                        cudaMalloc(&g->d_cache_d, cf64_bytes) == cudaSuccess &&
                        cudaMalloc(&g->d_cache_z_sum, cf64_bytes) == cudaSuccess) {
                        g->cache_cap = chosen_cap;
                        g->host_cache_bits.assign(static_cast<size_t>(chosen_cap) * static_cast<size_t>(g->words), 0ull);
                        g->host_cache_hash.assign(chosen_cap, 0ull);
                        g->host_cache_valid.assign(chosen_cap, 0u);
                        g->host_slot_epoch.assign(chosen_cap, 0u);
                    } else {
                        if (g->d_cache_z) { cudaFree(g->d_cache_z); g->d_cache_z = nullptr; }
                        if (g->d_cache_support) { cudaFree(g->d_cache_support); g->d_cache_support = nullptr; }
                        if (g->d_cache_a_diag) { cudaFree(g->d_cache_a_diag); g->d_cache_a_diag = nullptr; }
                        if (g->d_cache_b) { cudaFree(g->d_cache_b); g->d_cache_b = nullptr; }
                        if (g->d_cache_d) { cudaFree(g->d_cache_d); g->d_cache_d = nullptr; }
                        if (g->d_cache_z_sum) { cudaFree(g->d_cache_z_sum); g->d_cache_z_sum = nullptr; }
                    }
                }
            }
        }
    }

    const char* prof_env = std::getenv("JX_GARFIELD_STAGE_PROFILE");
    if (prof_env != nullptr && prof_env[0] == '1' && prof_env[1] == '\0') {
        if (cudaEventCreate(&g->ev0) == cudaSuccess &&
            cudaEventCreate(&g->ev1) == cudaSuccess &&
            cudaEventCreate(&g->ev2) == cudaSuccess &&
            cudaEventCreate(&g->ev3) == cudaSuccess &&
            cudaEventCreate(&g->ev4) == cudaSuccess) {
            g->prof_enabled = true;
        }
    }
    return g;
}

void jx_cuda_bed2bit_grm_int_destroy(JxCudaGrmIntCtx* g) {
    if (!g) return;
    bool dev_ok = true;
    if (g->device_id >= 0) {
        dev_ok = (cudaSetDevice(g->device_id) == cudaSuccess);
    }
    if (g->stream) {
        if (!dev_ok || cudaStreamSynchronize(g->stream) != cudaSuccess) {
            return;
        }
    }
    const char* prof_env = std::getenv("JX_GARFIELD_STAGE_PROFILE");
    if (prof_env != nullptr && prof_env[0] == '1' && prof_env[1] == '\0' && g->prof_calls > 0ull) {
        const double hit_pct = (g->prof_endpoints > 0ull)
            ? (100.0 * static_cast<double>(g->prof_cache_hits) / static_cast<double>(g->prof_endpoints))
            : 0.0;
        std::fprintf(
            stderr,
            "[GRM-INT-CUDA] n=%u mode=%s cache_cap=%u batches=%llu endpoints=%llu (hit=%.1f%% misses=%llu) pairs=%llu total=%.3fs (h2d_prep=%.3fs x_pc=%.3fs q_pairs=%.3fs d2h=%.3fs)\n",
            g->n,
            g->ozaki_ready ? "ozaki_i8" : "sparse_f64",
            g->cache_cap,
            static_cast<unsigned long long>(g->prof_calls),
            static_cast<unsigned long long>(g->prof_endpoints),
            hit_pct,
            static_cast<unsigned long long>(g->prof_cache_misses),
            static_cast<unsigned long long>(g->prof_pairs),
            g->prof_total_ms * 1e-3,
            g->prof_h2d_prep_ms * 1e-3,
            g->prof_xpc_ms * 1e-3,
            g->prof_qpairs_ms * 1e-3,
            g->prof_d2h_ms * 1e-3
        );
    }
    if (g->ev0) cudaEventDestroy(g->ev0);
    if (g->ev1) cudaEventDestroy(g->ev1);
    if (g->ev2) cudaEventDestroy(g->ev2);
    if (g->ev3) cudaEventDestroy(g->ev3);
    if (g->ev4) cudaEventDestroy(g->ev4);
    if (g->d_pc) cudaFree(g->d_pc);
    if (g->d_py) cudaFree(g->d_py);
    if (g->d_metric_diag) cudaFree(g->d_metric_diag);
    if (g->d_z_ones) cudaFree(g->d_z_ones);
    if (g->d_pc_i8) cudaFree(g->d_pc_i8);
    if (g->d_col_scale0) cudaFree(g->d_col_scale0);
    if (g->d_x_i8) cudaFree(g->d_x_i8);
    if (g->d_z_i32) cudaFree(g->d_z_i32);
    if (g->d_cache_z) cudaFree(g->d_cache_z);
    if (g->d_cache_support) cudaFree(g->d_cache_support);
    if (g->d_cache_a_diag) cudaFree(g->d_cache_a_diag);
    if (g->d_cache_b) cudaFree(g->d_cache_b);
    if (g->d_cache_d) cudaFree(g->d_cache_d);
    if (g->d_cache_z_sum) cudaFree(g->d_cache_z_sum);
    if (g->d_miss_bits) cudaFree(g->d_miss_bits);
    if (g->d_miss_z) cudaFree(g->d_miss_z);
    if (g->d_miss_support) cudaFree(g->d_miss_support);
    if (g->d_miss_a_diag) cudaFree(g->d_miss_a_diag);
    if (g->d_miss_b) cudaFree(g->d_miss_b);
    if (g->d_miss_d) cudaFree(g->d_miss_d);
    if (g->d_miss_z_sum) cudaFree(g->d_miss_z_sum);
    if (g->d_miss_cache_slot) cudaFree(g->d_miss_cache_slot);
    if (g->d_ep_src_tag) cudaFree(g->d_ep_src_tag);
    if (g->d_ep_bits) cudaFree(g->d_ep_bits);
    if (g->d_ep_z) cudaFree(g->d_ep_z);
    if (g->d_ep_support) cudaFree(g->d_ep_support);
    if (g->d_ep_a_diag) cudaFree(g->d_ep_a_diag);
    if (g->d_ep_b) cudaFree(g->d_ep_b);
    if (g->d_ep_d) cudaFree(g->d_ep_d);
    if (g->d_ep_z_sum) cudaFree(g->d_ep_z_sum);
    if (g->d_pairs_ij) cudaFree(g->d_pairs_ij);
    if (g->d_out_chisq) cudaFree(g->d_out_chisq);
    if (g->d_out_status) cudaFree(g->d_out_status);
    if (g->cublas) {
        const CublasApi& cublas = load_cublas_api();
        if (cublas.destroy) cublas.destroy(g->cublas);
    }
    if (g->stream) cudaStreamDestroy(g->stream);
    delete g;
}

int jx_cuda_bed2bit_grm_int_score_batch(
    JxCudaGrmIntCtx* g,
    const uint64_t* ep_bits,
    uint32_t ep_count,
    const uint32_t* pairs_ij,
    uint32_t n_pairs,
    double score_scale,
    double* out_chisq,
    uint8_t* out_status,
    char* err_buf,
    size_t err_cap
) {
    if (!g || !ep_bits || !pairs_ij || !out_chisq || !out_status) {
        write_err(err_buf, err_cap, "Null argument to jx_cuda_bed2bit_grm_int_score_batch");
        return -1;
    }
    if (n_pairs == 0u) return 0;
    if (ep_count == 0u) {
        write_err(err_buf, err_cap, "ep_count == 0 with n_pairs > 0 in grm_int_score_batch");
        return -2;
    }
    if (!bind_cuda_device(g->device_id, err_buf, err_cap)) {
        return -3;
    }

    std::lock_guard<std::mutex> lock(g->mu);
    if (g->stream_dirty) {
        if (!check_cuda(cudaStreamSynchronize(g->stream), "sync dirty grm_int stream", err_buf, err_cap)) {
            return -7;
        }
        g->stream_dirty = false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    bool cache_store_enqueued = false;
    auto fail_drain = [&](int rc) -> int {
        if (cache_store_enqueued) {
            for (uint32_t dst : g->host_miss_cache_slot) {
                if (dst != 0xffffffffu && dst < g->host_cache_valid.size()) {
                    g->host_cache_valid[dst] = 0u;
                }
            }
        }
        if (cudaStreamSynchronize(g->stream) != cudaSuccess) {
            g->stream_dirty = true;
        }
        return rc;
    };

    const size_t ep_bits_bytes = static_cast<size_t>(ep_count) * static_cast<size_t>(g->words) * sizeof(uint64_t);
    const size_t ep_z_bytes = static_cast<size_t>(ep_count) * static_cast<size_t>(g->n) * sizeof(double);
    const size_t ep_u32_bytes = static_cast<size_t>(ep_count) * sizeof(uint32_t);
    const size_t ep_f64_bytes = static_cast<size_t>(ep_count) * sizeof(double);
    const size_t pairs_bytes = static_cast<size_t>(n_pairs) * 2u * sizeof(uint32_t);
    const size_t chisq_bytes = static_cast<size_t>(n_pairs) * sizeof(double);
    const size_t status_bytes = static_cast<size_t>(n_pairs) * sizeof(uint8_t);

    if (!ensure_device_buffer(g->d_ep_bits, g->cap_ep_bits, ep_bits_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(g->d_ep_z, g->cap_ep_z, ep_z_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(g->d_ep_support, g->cap_ep_support, ep_u32_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(g->d_ep_a_diag, g->cap_ep_a_diag, ep_f64_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(g->d_ep_b, g->cap_ep_b, ep_f64_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(g->d_ep_d, g->cap_ep_d, ep_f64_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(g->d_ep_z_sum, g->cap_ep_z_sum, ep_f64_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(g->d_pairs_ij, g->cap_pairs_ij, pairs_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(g->d_out_chisq, g->cap_out_chisq, chisq_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(g->d_out_status, g->cap_out_status, status_bytes, err_buf, err_cap)) {
        return -4;
    }

    const bool use_cache = (g->cache_cap > 0u);
    uint32_t miss_count = ep_count;
    uint32_t hit_count = 0u;
    if (use_cache) {
        g->cache_epoch += 1u;
        if (g->cache_epoch == 0u) {
            std::fill(g->host_slot_epoch.begin(), g->host_slot_epoch.end(), 0u);
            g->cache_epoch = 1u;
        }
        const uint32_t mask = g->cache_cap - 1u;
        const uint32_t epoch = g->cache_epoch;
        g->host_ep_src_tag.resize(ep_count);
        g->host_miss_bits.clear();
        g->host_miss_cache_slot.clear();
        g->host_miss_hash.clear();

        // Pass 1: Probe all hits first and pin their cache slots with `epoch`
        // so Pass 2 victim selection can never evict a slot hit later in the same batch.
        struct PendingMiss {
            uint32_t e;
            uint32_t s0;
            uint32_t s1;
            uint64_t h;
        };
        std::vector<PendingMiss> pending_misses;
        pending_misses.reserve(ep_count);

        for (uint32_t e = 0u; e < ep_count; ++e) {
            const uint64_t* row = ep_bits + static_cast<size_t>(e) * static_cast<size_t>(g->words);
            const uint64_t h = grm_int_hash_bitset(row, g->words, g->last_mask);
            const uint32_t s0 = static_cast<uint32_t>(h) & mask;
            const uint32_t s1 = static_cast<uint32_t>(h >> 16u) & mask;
            uint32_t hit_slot = 0xffffffffu;
            if (g->host_cache_valid[s0] != 0u && g->host_cache_hash[s0] == h &&
                grm_int_bitset_equal(row, &g->host_cache_bits[static_cast<size_t>(s0) * g->words], g->words, g->last_mask)) {
                hit_slot = s0;
            } else if (s1 != s0 && g->host_cache_valid[s1] != 0u && g->host_cache_hash[s1] == h &&
                grm_int_bitset_equal(row, &g->host_cache_bits[static_cast<size_t>(s1) * g->words], g->words, g->last_mask)) {
                hit_slot = s1;
            }
            if (hit_slot != 0xffffffffu) {
                g->host_slot_epoch[hit_slot] = epoch;
                g->host_ep_src_tag[e] = 0x80000000u | hit_slot;
                hit_count += 1u;
            } else {
                pending_misses.push_back(PendingMiss{ e, s0, s1, h });
            }
        }

        // Pass 2: Assign unique non-pinned victim slots for misses.
        for (const PendingMiss& pm : pending_misses) {
            const uint64_t* row = ep_bits + static_cast<size_t>(pm.e) * static_cast<size_t>(g->words);
            const uint32_t m_idx = static_cast<uint32_t>(g->host_miss_cache_slot.size());
            g->host_ep_src_tag[pm.e] = m_idx;
            const size_t old_sz = g->host_miss_bits.size();
            g->host_miss_bits.resize(old_sz + g->words);
            std::memcpy(&g->host_miss_bits[old_sz], row, static_cast<size_t>(g->words) * sizeof(uint64_t));
            g->host_miss_bits[old_sz + g->words - 1u] &= g->last_mask;

            uint32_t victim = 0xffffffffu;
            if (g->host_slot_epoch[pm.s0] != epoch && g->host_cache_valid[pm.s0] == 0u) {
                victim = pm.s0;
            } else if (g->host_slot_epoch[pm.s1] != epoch && g->host_cache_valid[pm.s1] == 0u) {
                victim = pm.s1;
            } else {
                const uint32_t pref = ((g->cache_evict_rr++ & 1u) != 0u) ? pm.s1 : pm.s0;
                const uint32_t alt = (pref == pm.s0) ? pm.s1 : pm.s0;
                if (g->host_slot_epoch[pref] != epoch) victim = pref;
                else if (g->host_slot_epoch[alt] != epoch) victim = alt;
            }
            if (victim != 0xffffffffu) {
                g->host_slot_epoch[victim] = epoch;
            }
            g->host_miss_cache_slot.push_back(victim);
            g->host_miss_hash.push_back(pm.h);
        }
        miss_count = static_cast<uint32_t>(g->host_miss_cache_slot.size());
    }

    if (g->prof_enabled) (void)cudaEventRecord(g->ev0, g->stream);

    if (!check_cuda(cudaMemcpyAsync(g->d_ep_bits, ep_bits, ep_bits_bytes, cudaMemcpyHostToDevice, g->stream), "H2D grm_int ep_bits", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(g->d_pairs_ij, pairs_ij, pairs_bytes, cudaMemcpyHostToDevice, g->stream), "H2D grm_int pairs_ij", err_buf, err_cap)) {
        return fail_drain(-5);
    }

    if (use_cache) {
        if (!ensure_device_buffer(g->d_ep_src_tag, g->cap_ep_src_tag, ep_u32_bytes, err_buf, err_cap) ||
            !check_cuda(cudaMemcpyAsync(g->d_ep_src_tag, g->host_ep_src_tag.data(), ep_u32_bytes, cudaMemcpyHostToDevice, g->stream), "H2D grm_int ep_src_tag", err_buf, err_cap)) {
            return fail_drain(-5);
        }
        if (miss_count > 0u) {
            const size_t mb_bytes = static_cast<size_t>(miss_count) * static_cast<size_t>(g->words) * sizeof(uint64_t);
            const size_t mz_bytes = static_cast<size_t>(miss_count) * static_cast<size_t>(g->n) * sizeof(double);
            const size_t mu32_bytes = static_cast<size_t>(miss_count) * sizeof(uint32_t);
            const size_t mf64_bytes = static_cast<size_t>(miss_count) * sizeof(double);
            if (!ensure_device_buffer(g->d_miss_bits, g->cap_miss_bits, mb_bytes, err_buf, err_cap) ||
                !ensure_device_buffer(g->d_miss_z, g->cap_miss_z, mz_bytes, err_buf, err_cap) ||
                !ensure_device_buffer(g->d_miss_support, g->cap_miss_support, mu32_bytes, err_buf, err_cap) ||
                !ensure_device_buffer(g->d_miss_a_diag, g->cap_miss_a_diag, mf64_bytes, err_buf, err_cap) ||
                !ensure_device_buffer(g->d_miss_b, g->cap_miss_b, mf64_bytes, err_buf, err_cap) ||
                !ensure_device_buffer(g->d_miss_d, g->cap_miss_d, mf64_bytes, err_buf, err_cap) ||
                !ensure_device_buffer(g->d_miss_z_sum, g->cap_miss_z_sum, mf64_bytes, err_buf, err_cap) ||
                !ensure_device_buffer(g->d_miss_cache_slot, g->cap_miss_cache_slot, mu32_bytes, err_buf, err_cap)) {
                return fail_drain(-4);
            }
            if (!check_cuda(cudaMemcpyAsync(g->d_miss_bits, g->host_miss_bits.data(), mb_bytes, cudaMemcpyHostToDevice, g->stream), "H2D grm_int miss_bits", err_buf, err_cap) ||
                !check_cuda(cudaMemcpyAsync(g->d_miss_cache_slot, g->host_miss_cache_slot.data(), mu32_bytes, cudaMemcpyHostToDevice, g->stream), "H2D grm_int miss_slot", err_buf, err_cap)) {
                return fail_drain(-5);
            }
            grm_int_endpoint_prep_kernel<<<miss_count, 128, 0, g->stream>>>(
                static_cast<const uint64_t*>(g->d_miss_bits),
                static_cast<const double*>(g->d_py),
                static_cast<const double*>(g->d_metric_diag),
                static_cast<uint32_t*>(g->d_miss_support),
                static_cast<double*>(g->d_miss_b),
                static_cast<double*>(g->d_miss_d),
                miss_count,
                g->words,
                g->last_mask
            );
            if (!check_cuda(cudaGetLastError(), "grm_int_endpoint_prep_kernel launch", err_buf, err_cap)) {
                return fail_drain(-6);
            }
        }
        if (g->prof_enabled) (void)cudaEventRecord(g->ev1, g->stream);

        if (miss_count > 0u) {
            int xpc_rc = grm_int_compute_x_pc_locked(
                g,
                static_cast<const uint64_t*>(g->d_miss_bits),
                static_cast<const uint32_t*>(g->d_miss_support),
                static_cast<double*>(g->d_miss_z),
                miss_count,
                err_buf,
                err_cap
            );
            if (xpc_rc != 0) {
                return fail_drain(xpc_rc);
            }
            grm_int_endpoint_reduce_z_kernel<<<miss_count, 128, 0, g->stream>>>(
                static_cast<const uint64_t*>(g->d_miss_bits),
                static_cast<const double*>(g->d_miss_z),
                static_cast<double*>(g->d_miss_a_diag),
                static_cast<double*>(g->d_miss_z_sum),
                miss_count,
                g->n,
                g->words
            );
            if (!check_cuda(cudaGetLastError(), "grm_int_endpoint_reduce_z_kernel launch", err_buf, err_cap)) {
                return fail_drain(-6);
            }
        }
        // Assemble ep_* from cache hits + fresh misses BEFORE writing misses back to d_cache_*.
        dim3 grid_asm((g->n + 255u) / 256u, ep_count, 1u);
        grm_int_cache_assemble_ep_kernel<<<grid_asm, 256, 0, g->stream>>>(
            static_cast<const uint32_t*>(g->d_ep_src_tag),
            static_cast<const double*>(g->d_cache_z),
            static_cast<const uint32_t*>(g->d_cache_support),
            static_cast<const double*>(g->d_cache_a_diag),
            static_cast<const double*>(g->d_cache_b),
            static_cast<const double*>(g->d_cache_d),
            static_cast<const double*>(g->d_cache_z_sum),
            static_cast<const double*>(g->d_miss_z),
            static_cast<const uint32_t*>(g->d_miss_support),
            static_cast<const double*>(g->d_miss_a_diag),
            static_cast<const double*>(g->d_miss_b),
            static_cast<const double*>(g->d_miss_d),
            static_cast<const double*>(g->d_miss_z_sum),
            static_cast<double*>(g->d_ep_z),
            static_cast<uint32_t*>(g->d_ep_support),
            static_cast<double*>(g->d_ep_a_diag),
            static_cast<double*>(g->d_ep_b),
            static_cast<double*>(g->d_ep_d),
            static_cast<double*>(g->d_ep_z_sum),
            ep_count,
            g->n
        );
        if (!check_cuda(cudaGetLastError(), "grm_int_cache_assemble_ep_kernel launch", err_buf, err_cap)) {
            return fail_drain(-6);
        }
        if (miss_count > 0u) {
            dim3 grid_store((g->n + 255u) / 256u, miss_count, 1u);
            grm_int_cache_store_misses_kernel<<<grid_store, 256, 0, g->stream>>>(
                static_cast<const double*>(g->d_miss_z),
                static_cast<const uint32_t*>(g->d_miss_support),
                static_cast<const double*>(g->d_miss_a_diag),
                static_cast<const double*>(g->d_miss_b),
                static_cast<const double*>(g->d_miss_d),
                static_cast<const double*>(g->d_miss_z_sum),
                static_cast<const uint32_t*>(g->d_miss_cache_slot),
                static_cast<double*>(g->d_cache_z),
                static_cast<uint32_t*>(g->d_cache_support),
                static_cast<double*>(g->d_cache_a_diag),
                static_cast<double*>(g->d_cache_b),
                static_cast<double*>(g->d_cache_d),
                static_cast<double*>(g->d_cache_z_sum),
                miss_count,
                g->n
            );
            if (!check_cuda(cudaGetLastError(), "grm_int_cache_store_misses_kernel launch", err_buf, err_cap)) {
                return fail_drain(-6);
            }
            cache_store_enqueued = true;
        }
        if (g->prof_enabled) (void)cudaEventRecord(g->ev2, g->stream);
    } else {
        // Kernel 1: per-endpoint support, b_e, d_e
        grm_int_endpoint_prep_kernel<<<ep_count, 128, 0, g->stream>>>(
            static_cast<const uint64_t*>(g->d_ep_bits),
            static_cast<const double*>(g->d_py),
            static_cast<const double*>(g->d_metric_diag),
            static_cast<uint32_t*>(g->d_ep_support),
            static_cast<double*>(g->d_ep_b),
            static_cast<double*>(g->d_ep_d),
            ep_count,
            g->words,
            g->last_mask
        );
        if (!check_cuda(cudaGetLastError(), "grm_int_endpoint_prep_kernel launch", err_buf, err_cap)) {
            return fail_drain(-6);
        }
        if (g->prof_enabled) (void)cudaEventRecord(g->ev1, g->stream);

        // Kernel 2: Ozaki INT8 Tensor Core GEMM (or 1-bit sparse FP64 fallback) for Z = X_endpoints @ P_C
        int xpc_rc = grm_int_compute_x_pc_locked(
            g,
            static_cast<const uint64_t*>(g->d_ep_bits),
            static_cast<const uint32_t*>(g->d_ep_support),
            static_cast<double*>(g->d_ep_z),
            ep_count,
            err_buf,
            err_cap
        );
        if (xpc_rc != 0) {
            return fail_drain(xpc_rc);
        }

        // Kernel 3: per-endpoint a_diag_e, z_sum_e
        grm_int_endpoint_reduce_z_kernel<<<ep_count, 128, 0, g->stream>>>(
            static_cast<const uint64_t*>(g->d_ep_bits),
            static_cast<const double*>(g->d_ep_z),
            static_cast<double*>(g->d_ep_a_diag),
            static_cast<double*>(g->d_ep_z_sum),
            ep_count,
            g->n,
            g->words
        );
        if (!check_cuda(cudaGetLastError(), "grm_int_endpoint_reduce_z_kernel launch", err_buf, err_cap)) {
            return fail_drain(-6);
        }
        if (g->prof_enabled) (void)cudaEventRecord(g->ev2, g->stream);
    }

    // Kernel 4: warp-per-pair min-cell q_cell + exact FWL score
    const uint32_t max_smin = (g->n / 4u) + 1u;
    const uint32_t warp_sh_stride_bytes = round_up_u32(max_smin * static_cast<uint32_t>(sizeof(uint16_t)), 16u);
    constexpr uint32_t MAX_DYNAMIC_SHMEM = 44u * 1024u;
    uint32_t warps_per_block = 4u;
    if (warp_sh_stride_bytes * 4u > MAX_DYNAMIC_SHMEM) {
        warps_per_block = (warp_sh_stride_bytes * 2u <= MAX_DYNAMIC_SHMEM) ? 2u : 1u;
    }
    const uint32_t threads_per_block = warps_per_block * 32u;
    const size_t shmem_bytes = static_cast<size_t>(warps_per_block) * static_cast<size_t>(warp_sh_stride_bytes);
    const uint32_t n_blocks = (n_pairs + warps_per_block - 1u) / warps_per_block;

    grm_int_score_pairs_warp_kernel<<<n_blocks, threads_per_block, shmem_bytes, g->stream>>>(
        static_cast<const uint64_t*>(g->d_ep_bits),
        static_cast<const double*>(g->d_ep_z),
        static_cast<const uint32_t*>(g->d_ep_support),
        static_cast<const double*>(g->d_ep_a_diag),
        static_cast<const double*>(g->d_ep_b),
        static_cast<const double*>(g->d_ep_d),
        static_cast<const double*>(g->d_ep_z_sum),
        static_cast<const double*>(g->d_pc),
        static_cast<const double*>(g->d_py),
        static_cast<const double*>(g->d_metric_diag),
        static_cast<const double*>(g->d_z_ones),
        static_cast<const uint32_t*>(g->d_pairs_ij),
        static_cast<double*>(g->d_out_chisq),
        static_cast<uint8_t*>(g->d_out_status),
        n_pairs,
        g->n,
        g->words,
        g->last_mask,
        warps_per_block,
        warp_sh_stride_bytes,
        g->ones_z_ones,
        g->py_sum,
        g->d_tot,
        score_scale
    );
    if (!check_cuda(cudaGetLastError(), "grm_int_score_pairs_warp_kernel launch", err_buf, err_cap)) {
        return fail_drain(-6);
    }
    if (g->prof_enabled) (void)cudaEventRecord(g->ev3, g->stream);

    if (!check_cuda(cudaMemcpyAsync(out_chisq, g->d_out_chisq, chisq_bytes, cudaMemcpyDeviceToHost, g->stream), "D2H grm_int chisq", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(out_status, g->d_out_status, status_bytes, cudaMemcpyDeviceToHost, g->stream), "D2H grm_int status", err_buf, err_cap)) {
        return fail_drain(-8);
    }
    if (g->prof_enabled) (void)cudaEventRecord(g->ev4, g->stream);
    if (!check_cuda(cudaStreamSynchronize(g->stream), "sync grm_int score_batch", err_buf, err_cap)) {
        return fail_drain(-8);
    }

    // Commit cache metadata only after device sync confirms d_cache_* stores completed.
    if (use_cache && miss_count > 0u) {
        for (uint32_t m = 0u; m < miss_count; ++m) {
            const uint32_t dst = g->host_miss_cache_slot[m];
            if (dst == 0xffffffffu) continue;
            std::memcpy(
                &g->host_cache_bits[static_cast<size_t>(dst) * g->words],
                &g->host_miss_bits[static_cast<size_t>(m) * g->words],
                static_cast<size_t>(g->words) * sizeof(uint64_t)
            );
            g->host_cache_hash[dst] = g->host_miss_hash[m];
            g->host_cache_valid[dst] = 1u;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    g->prof_calls += 1ull;
    g->prof_endpoints += static_cast<uint64_t>(ep_count);
    g->prof_cache_hits += static_cast<uint64_t>(hit_count);
    g->prof_cache_misses += static_cast<uint64_t>(miss_count);
    g->prof_pairs += static_cast<uint64_t>(n_pairs);
    g->prof_total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (g->prof_enabled) {
        float ms01 = 0.0f, ms12 = 0.0f, ms23 = 0.0f, ms34 = 0.0f;
        if (cudaEventElapsedTime(&ms01, g->ev0, g->ev1) == cudaSuccess &&
            cudaEventElapsedTime(&ms12, g->ev1, g->ev2) == cudaSuccess &&
            cudaEventElapsedTime(&ms23, g->ev2, g->ev3) == cudaSuccess &&
            cudaEventElapsedTime(&ms34, g->ev3, g->ev4) == cudaSuccess) {
            g->prof_h2d_prep_ms += static_cast<double>(ms01);
            g->prof_xpc_ms += static_cast<double>(ms12);
            g->prof_qpairs_ms += static_cast<double>(ms23);
            g->prof_d2h_ms += static_cast<double>(ms34);
        }
    }
    return 0;
}

int jx_cuda_bed2bit_imp_em_hmm_batch(
    JxCudaBed2BitCtx* ctx,
    const uint64_t* packed_mismatches,
    size_t packed_words_len,
    const ImpEmTrackDesc* tracks,
    uint32_t track_count,
    const float* recomb_prob,
    const float* genetic_dist_cm,
    uint32_t marker_count,
    float error_prob,
    float match_prob,
    double* out_stats_f64,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx) {
        write_err(err_buf, err_cap, "Null CUDA context for imp_em_hmm_batch");
        return -1;
    }
    if (track_count == 0u) {
        return 0;
    }
    if (!packed_mismatches || !tracks || !recomb_prob || !genetic_dist_cm || !out_stats_f64 ||
        marker_count == 0u || packed_words_len == 0u) {
        write_err(err_buf, err_cap, "Invalid arguments to cuda imp_em_hmm_batch");
        return -2;
    }
    if (!(error_prob > 0.0f) || !(match_prob > 0.0f)) {
        write_err(err_buf, err_cap, "Non-positive emission probabilities in cuda imp_em_hmm_batch");
        return -2;
    }

    const uint32_t n_blocks = (marker_count + 127u) / 128u;
    const uint32_t block_len = (marker_count < 128u) ? marker_count : 128u;
    uint64_t total_ckpt_floats = 0ull;
    uint64_t total_scratch_floats = 0ull;
    uint32_t max_states = 0u;
    std::vector<ImpEmTrackDesc> staged_tracks(track_count);
    for (uint32_t t = 0u; t < track_count; ++t) {
        const uint32_t s = tracks[t].state_count;
        if (s < 2u || s > 1024u) {
            write_err(err_buf, err_cap, "cuda imp_em_hmm_batch track state_count out of [2, 1024]");
            return -2;
        }
        if (s > max_states) max_states = s;
        const uint64_t bits_needed = static_cast<uint64_t>(s) * static_cast<uint64_t>(marker_count);
        const uint64_t words_needed = (bits_needed + 63ull) >> 6;
        if (tracks[t].words_offset > packed_words_len ||
            words_needed > packed_words_len - tracks[t].words_offset) {
            write_err(err_buf, err_cap, "cuda imp_em_hmm_batch packed_mismatches bounds exceeded");
            return -2;
        }
        staged_tracks[t].words_offset = tracks[t].words_offset;
        staged_tracks[t].ckpt_offset = total_ckpt_floats;
        staged_tracks[t].scratch_offset = total_scratch_floats;
        staged_tracks[t].state_count = s;
        staged_tracks[t].state_major = tracks[t].state_major ? 1u : 0u;
        total_ckpt_floats += static_cast<uint64_t>(n_blocks) * static_cast<uint64_t>(s);
        total_scratch_floats += static_cast<uint64_t>(block_len) * static_cast<uint64_t>(s);
    }

    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) {
        return -3;
    }
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!ctx->drain_if_dirty_locked(err_buf, err_cap)) {
        return -7;
    }

    const size_t packed_bytes = packed_words_len * sizeof(uint64_t);
    const size_t tracks_bytes = static_cast<size_t>(track_count) * sizeof(ImpEmTrackDesc);
    const size_t marker_bytes = static_cast<size_t>(marker_count) * sizeof(float);
    const size_t ckpt_fwd_bytes = static_cast<size_t>(total_ckpt_floats) * sizeof(float);
    const size_t ckpt_sum_bytes =
        static_cast<size_t>(track_count) * static_cast<size_t>(n_blocks) * sizeof(float);
    const size_t scratch_fwd_bytes = static_cast<size_t>(total_scratch_floats) * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(track_count) * 3u * sizeof(double);

    if (!ensure_device_buffer(ctx->buf_imp_em_packed, ctx->cap_imp_em_packed, packed_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_em_tracks, ctx->cap_imp_em_tracks, tracks_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_em_recomb, ctx->cap_imp_em_recomb, marker_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_em_dist, ctx->cap_imp_em_dist, marker_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_em_ckpt_fwd, ctx->cap_imp_em_ckpt_fwd, ckpt_fwd_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_em_ckpt_sum, ctx->cap_imp_em_ckpt_sum, ckpt_sum_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_em_scratch_fwd, ctx->cap_imp_em_scratch_fwd, scratch_fwd_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_em_out, ctx->cap_imp_em_out, out_bytes, err_buf, err_cap)) {
        return -4;
    }

    if (!check_cuda(cudaMemcpyAsync(ctx->buf_imp_em_packed, packed_mismatches, packed_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_em packed", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_imp_em_tracks, staged_tracks.data(), tracks_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_em tracks", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_imp_em_recomb, recomb_prob, marker_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_em recomb", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_imp_em_dist, genetic_dist_cm, marker_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_em dist", err_buf, err_cap)) {
        ctx->stream_dirty = true;
        return -5;
    }

    const auto* d_packed = static_cast<const uint64_t*>(ctx->buf_imp_em_packed);
    const auto* d_tracks = static_cast<const ImpEmTrackDesc*>(ctx->buf_imp_em_tracks);
    const auto* d_recomb = static_cast<const float*>(ctx->buf_imp_em_recomb);
    const auto* d_dist = static_cast<const float*>(ctx->buf_imp_em_dist);
    auto* d_ckpt_fwd = static_cast<float*>(ctx->buf_imp_em_ckpt_fwd);
    auto* d_ckpt_sum = static_cast<float*>(ctx->buf_imp_em_ckpt_sum);
    auto* d_scratch_fwd = static_cast<float*>(ctx->buf_imp_em_scratch_fwd);
    auto* d_out = static_cast<double*>(ctx->buf_imp_em_out);
    uint32_t override_threads = 0u;
    if (const char* env_t = std::getenv("JANUSX_IMP_EM_THREADS")) {
        const int parsed = std::atoi(env_t);
        if (parsed == 32 || parsed == 64 || parsed == 128) {
            override_threads = static_cast<uint32_t>(parsed);
        }
    }
    const uint64_t sm_count = static_cast<uint64_t>((ctx->sm_count > 0u) ? ctx->sm_count : 1u);
    const uint64_t total_blocks = static_cast<uint64_t>(track_count);
    bool use_32 = false;
    bool use_64 = false;
    if (override_threads == 0u) {
        use_64 = (total_blocks >= 4ull * sm_count && max_states <= 320u);
    } else {
        use_32 = (override_threads == 32u && max_states <= 288u);
        use_64 = (override_threads == 64u && max_states <= 320u);
    }
    if (use_32) {
        imp_em_hmm_batch_f32_kernel<32u, 9u><<<track_count, 32, 0, ctx->stream>>>(
            d_packed, d_tracks, d_recomb, d_dist, d_ckpt_fwd, d_ckpt_sum, d_scratch_fwd, d_out,
            track_count, marker_count, n_blocks, error_prob, match_prob
        );
    } else if (use_64) {
        imp_em_hmm_batch_f32_kernel<64u, 5u><<<track_count, 64, 0, ctx->stream>>>(
            d_packed, d_tracks, d_recomb, d_dist, d_ckpt_fwd, d_ckpt_sum, d_scratch_fwd, d_out,
            track_count, marker_count, n_blocks, error_prob, match_prob
        );
    } else if (max_states <= 384u) {
        imp_em_hmm_batch_f32_kernel<128u, 3u><<<track_count, 128, 0, ctx->stream>>>(
            d_packed, d_tracks, d_recomb, d_dist, d_ckpt_fwd, d_ckpt_sum, d_scratch_fwd, d_out,
            track_count, marker_count, n_blocks, error_prob, match_prob
        );
    } else if (max_states <= 512u) {
        imp_em_hmm_batch_f32_kernel<128u, 4u><<<track_count, 128, 0, ctx->stream>>>(
            d_packed, d_tracks, d_recomb, d_dist, d_ckpt_fwd, d_ckpt_sum, d_scratch_fwd, d_out,
            track_count, marker_count, n_blocks, error_prob, match_prob
        );
    } else {
        imp_em_hmm_batch_f32_kernel<128u, 8u><<<track_count, 128, 0, ctx->stream>>>(
            d_packed, d_tracks, d_recomb, d_dist, d_ckpt_fwd, d_ckpt_sum, d_scratch_fwd, d_out,
            track_count, marker_count, n_blocks, error_prob, match_prob
        );
    }
    if (!check_cuda(cudaGetLastError(), "launch imp_em_hmm_batch_f32_kernel", err_buf, err_cap)) {
        ctx->stream_dirty = true;
        return -6;
    }
    if (!check_cuda(cudaMemcpyAsync(out_stats_f64, ctx->buf_imp_em_out, out_bytes, cudaMemcpyDeviceToHost, ctx->stream), "D2H imp_em out", err_buf, err_cap)) {
        ctx->stream_dirty = true;
        return -7;
    }
    if (!check_cuda(cudaStreamSynchronize(ctx->stream), "sync imp_em_hmm_batch", err_buf, err_cap)) {
        ctx->stream_dirty = true;
        return -8;
    }
    return 0;
}

int jx_cuda_bed2bit_imp_em_hmm_tiled_batch(
    JxCudaBed2BitCtx* ctx,
    const uint64_t* packed_mismatches,
    size_t packed_words_len,
    const ImpEmTrackDesc* tracks,
    uint32_t track_count,
    const float* recomb_prob,
    const float* genetic_dist_cm,
    uint32_t marker_count,
    uint32_t tile_halo,
    float error_prob,
    float match_prob,
    double* out_stats_f64,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx) {
        write_err(err_buf, err_cap, "Null CUDA context for imp_em_hmm_tiled_batch");
        return -1;
    }
    if (track_count == 0u) {
        return 0;
    }
    if (!packed_mismatches || !tracks || !recomb_prob || !genetic_dist_cm || !out_stats_f64 ||
        marker_count == 0u || packed_words_len == 0u) {
        write_err(err_buf, err_cap, "Invalid arguments to cuda imp_em_hmm_tiled_batch");
        return -2;
    }
    if (tile_halo > 512u) {
        write_err(err_buf, err_cap, "tile_halo exceeds maximum 512 in cuda imp_em_hmm_tiled_batch");
        return -2;
    }
    if (!(error_prob > 0.0f) || !(match_prob > 0.0f)) {
        write_err(err_buf, err_cap, "Non-positive emission probabilities in cuda imp_em_hmm_tiled_batch");
        return -2;
    }

    const uint32_t n_tiles = (marker_count + 255u) / 256u;
    if (n_tiles > ctx->max_grid_y) {
        write_err(err_buf, err_cap, "cuda imp_em_hmm_tiled_batch n_tiles exceeds max_grid_y");
        return -2;
    }
    uint64_t total_ckpt_floats = 0ull;
    uint64_t total_scratch_floats = 0ull;
    uint32_t max_states = 0u;
    std::vector<ImpEmTrackDesc> staged_tracks(track_count);
    for (uint32_t t = 0u; t < track_count; ++t) {
        const uint32_t s = tracks[t].state_count;
        if (s < 2u || s > 1024u) {
            write_err(err_buf, err_cap, "cuda imp_em_hmm_tiled_batch track state_count out of [2, 1024]");
            return -2;
        }
        if (s > max_states) max_states = s;
        const uint64_t bits_needed = static_cast<uint64_t>(s) * static_cast<uint64_t>(marker_count);
        const uint64_t words_needed = (bits_needed + 63ull) >> 6;
        if (tracks[t].words_offset > packed_words_len ||
            words_needed > packed_words_len - tracks[t].words_offset) {
            write_err(err_buf, err_cap, "cuda imp_em_hmm_tiled_batch packed_mismatches bounds exceeded");
            return -2;
        }
        staged_tracks[t].words_offset = tracks[t].words_offset;
        staged_tracks[t].ckpt_offset = total_ckpt_floats;
        staged_tracks[t].scratch_offset = total_scratch_floats;
        staged_tracks[t].state_count = s;
        staged_tracks[t].state_major = tracks[t].state_major ? 1u : 0u;
        total_ckpt_floats += static_cast<uint64_t>(n_tiles) * 8ull * static_cast<uint64_t>(s);
        total_scratch_floats += static_cast<uint64_t>(n_tiles) * 32ull * static_cast<uint64_t>(s);
    }

    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) {
        return -3;
    }
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!ctx->drain_if_dirty_locked(err_buf, err_cap)) {
        return -7;
    }

    const size_t packed_bytes = packed_words_len * sizeof(uint64_t);
    const size_t tracks_bytes = static_cast<size_t>(track_count) * sizeof(ImpEmTrackDesc);
    const size_t marker_bytes = static_cast<size_t>(marker_count) * sizeof(float);
    const size_t ckpt_fwd_bytes = static_cast<size_t>(total_ckpt_floats) * sizeof(float);
    const size_t ckpt_sum_bytes =
        static_cast<size_t>(track_count) * static_cast<size_t>(n_tiles) * 8u * sizeof(float);
    const size_t scratch_fwd_bytes = static_cast<size_t>(total_scratch_floats) * sizeof(float);
    const size_t out_tile_elems = static_cast<size_t>(track_count) * static_cast<size_t>(n_tiles) * 3u;
    const size_t out_bytes = out_tile_elems * sizeof(double);

    if (!ensure_device_buffer(ctx->buf_imp_em_packed, ctx->cap_imp_em_packed, packed_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_em_tracks, ctx->cap_imp_em_tracks, tracks_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_em_recomb, ctx->cap_imp_em_recomb, marker_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_em_dist, ctx->cap_imp_em_dist, marker_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_em_ckpt_fwd, ctx->cap_imp_em_ckpt_fwd, ckpt_fwd_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_em_ckpt_sum, ctx->cap_imp_em_ckpt_sum, ckpt_sum_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_em_scratch_fwd, ctx->cap_imp_em_scratch_fwd, scratch_fwd_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_em_out, ctx->cap_imp_em_out, out_bytes, err_buf, err_cap)) {
        return -4;
    }

    if (!check_cuda(cudaMemcpyAsync(ctx->buf_imp_em_packed, packed_mismatches, packed_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_em tiled packed", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_imp_em_tracks, staged_tracks.data(), tracks_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_em tiled tracks", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_imp_em_recomb, recomb_prob, marker_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_em tiled recomb", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_imp_em_dist, genetic_dist_cm, marker_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_em tiled dist", err_buf, err_cap)) {
        ctx->stream_dirty = true;
        return -5;
    }

    const dim3 grid(track_count, n_tiles, 1u);
    const auto* d_packed = static_cast<const uint64_t*>(ctx->buf_imp_em_packed);
    const auto* d_tracks = static_cast<const ImpEmTrackDesc*>(ctx->buf_imp_em_tracks);
    const auto* d_recomb = static_cast<const float*>(ctx->buf_imp_em_recomb);
    const auto* d_dist = static_cast<const float*>(ctx->buf_imp_em_dist);
    auto* d_ckpt_fwd = static_cast<float*>(ctx->buf_imp_em_ckpt_fwd);
    auto* d_ckpt_sum = static_cast<float*>(ctx->buf_imp_em_ckpt_sum);
    auto* d_scratch_fwd = static_cast<float*>(ctx->buf_imp_em_scratch_fwd);
    auto* d_out = static_cast<double*>(ctx->buf_imp_em_out);
    uint32_t override_threads = 0u;
    if (const char* env_t = std::getenv("JANUSX_IMP_EM_THREADS")) {
        const int parsed = std::atoi(env_t);
        if (parsed == 32 || parsed == 64 || parsed == 128) {
            override_threads = static_cast<uint32_t>(parsed);
        }
    }
    const uint64_t sm_count = static_cast<uint64_t>((ctx->sm_count > 0u) ? ctx->sm_count : 1u);
    const uint64_t total_blocks = static_cast<uint64_t>(track_count) * static_cast<uint64_t>(n_tiles);
    bool use_32 = false;
    bool use_64 = false;
    if (override_threads == 0u) {
        use_64 = (total_blocks >= 4ull * sm_count && max_states <= 320u);
    } else {
        use_32 = (override_threads == 32u && max_states <= 288u);
        use_64 = (override_threads == 64u && max_states <= 320u);
    }
    if (use_32) {
        imp_em_hmm_tiled_batch_f32_kernel<32u, 9u><<<grid, 32, 0, ctx->stream>>>(
            d_packed, d_tracks, d_recomb, d_dist, d_ckpt_fwd, d_ckpt_sum, d_scratch_fwd, d_out,
            track_count, marker_count, n_tiles, tile_halo, error_prob, match_prob
        );
    } else if (use_64) {
        imp_em_hmm_tiled_batch_f32_kernel<64u, 5u><<<grid, 64, 0, ctx->stream>>>(
            d_packed, d_tracks, d_recomb, d_dist, d_ckpt_fwd, d_ckpt_sum, d_scratch_fwd, d_out,
            track_count, marker_count, n_tiles, tile_halo, error_prob, match_prob
        );
    } else if (max_states <= 384u) {
        imp_em_hmm_tiled_batch_f32_kernel<128u, 3u><<<grid, 128, 0, ctx->stream>>>(
            d_packed, d_tracks, d_recomb, d_dist, d_ckpt_fwd, d_ckpt_sum, d_scratch_fwd, d_out,
            track_count, marker_count, n_tiles, tile_halo, error_prob, match_prob
        );
    } else if (max_states <= 512u) {
        imp_em_hmm_tiled_batch_f32_kernel<128u, 4u><<<grid, 128, 0, ctx->stream>>>(
            d_packed, d_tracks, d_recomb, d_dist, d_ckpt_fwd, d_ckpt_sum, d_scratch_fwd, d_out,
            track_count, marker_count, n_tiles, tile_halo, error_prob, match_prob
        );
    } else {
        imp_em_hmm_tiled_batch_f32_kernel<128u, 8u><<<grid, 128, 0, ctx->stream>>>(
            d_packed, d_tracks, d_recomb, d_dist, d_ckpt_fwd, d_ckpt_sum, d_scratch_fwd, d_out,
            track_count, marker_count, n_tiles, tile_halo, error_prob, match_prob
        );
    }
    if (!check_cuda(cudaGetLastError(), "launch imp_em_hmm_tiled_batch_f32_kernel", err_buf, err_cap)) {
        ctx->stream_dirty = true;
        return -6;
    }
    std::vector<double> host_tile_stats(out_tile_elems);
    if (!check_cuda(cudaMemcpyAsync(host_tile_stats.data(), ctx->buf_imp_em_out, out_bytes, cudaMemcpyDeviceToHost, ctx->stream), "D2H imp_em tiled out", err_buf, err_cap)) {
        ctx->stream_dirty = true;
        return -7;
    }
    if (!check_cuda(cudaStreamSynchronize(ctx->stream), "sync imp_em_hmm_tiled_batch", err_buf, err_cap)) {
        ctx->stream_dirty = true;
        return -8;
    }
    for (uint32_t t = 0u; t < track_count; ++t) {
        double m_sum = 0.0;
        double d_sum = 0.0;
        double s_sum = 0.0;
        for (uint32_t tile = 0u; tile < n_tiles; ++tile) {
            const size_t base = (static_cast<size_t>(t) * static_cast<size_t>(n_tiles) + static_cast<size_t>(tile)) * 3u;
            m_sum += host_tile_stats[base + 0u];
            d_sum += host_tile_stats[base + 1u];
            s_sum += host_tile_stats[base + 2u];
        }
        out_stats_f64[static_cast<size_t>(t) * 3u + 0u] = m_sum;
        out_stats_f64[static_cast<size_t>(t) * 3u + 1u] = d_sum;
        out_stats_f64[static_cast<size_t>(t) * 3u + 2u] = s_sum;
    }
    return 0;
}

static bool ensure_imp_pb_pinned_buffer(
    void*& ptr,
    size_t& cap,
    size_t needed,
    unsigned int flags,
    char* err_buf,
    size_t err_cap
) {
    if (needed <= cap && ptr != nullptr) {
        return true;
    }
    if (ptr != nullptr) {
        cudaFreeHost(ptr);
        ptr = nullptr;
        cap = 0;
    }
    size_t alloc_bytes = std::max<size_t>(needed, 4096u);
    if (!check_cuda(cudaHostAlloc(&ptr, alloc_bytes, flags), "cudaHostAlloc imp_pb", err_buf, err_cap)) {
        return false;
    }
    cap = alloc_bytes;
    return true;
}

int jx_cuda_bed2bit_imp_phase_baum_batch(
    JxCudaBed2BitCtx* ctx,
    const ImpPhaseBaumSampleDesc* samples,
    uint32_t sample_count,
    const ImpPhaseBaumClusterDesc* clusters,
    size_t clusters_len,
    const uint64_t* panel_chunks,
    size_t panel_chunks_len,
    const uint64_t* target_chunks,
    size_t target_chunks_len,
    ImpPhaseBaumEventOut* out_events,
    size_t out_events_len,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx) {
        write_err(err_buf, err_cap, "Null CUDA context for imp_phase_baum_batch");
        return -1;
    }
    if (sample_count == 0u) {
        return 0;
    }
    if (!samples || !clusters || clusters_len == 0u ||
        !panel_chunks || panel_chunks_len == 0u ||
        !target_chunks || target_chunks_len == 0u ||
        (out_events_len > 0u && !out_events)) {
        write_err(err_buf, err_cap, "Invalid arguments to cuda imp_phase_baum_batch");
        return -2;
    }

    std::vector<ImpPhaseBaumSampleDesc> staged_samples(sample_count);
    std::vector<uint32_t> single_indices;
    std::vector<uint32_t> three_indices;
    single_indices.reserve(sample_count);
    three_indices.reserve(sample_count);
    uint64_t total_beta_floats = 0ull;
    uint32_t max_three_states = 0u;
    for (uint32_t i = 0u; i < sample_count; ++i) {
        const ImpPhaseBaumSampleDesc& s = samples[i];
        if (s.state_count < 2u || s.state_count > 1024u || s.cluster_count == 0u || s.n_chunks == 0u) {
            write_err(err_buf, err_cap, "cuda imp_phase_baum_batch sample dimensions invalid");
            return -2;
        }
        const uint64_t panel_words = static_cast<uint64_t>(s.n_chunks) * static_cast<uint64_t>(s.state_count);
        const uint64_t target_words = 2ull * static_cast<uint64_t>(s.n_chunks);
        if (s.cluster_offset > clusters_len || s.cluster_count > clusters_len - s.cluster_offset ||
            s.panel_chunk_offset > panel_chunks_len || panel_words > panel_chunks_len - s.panel_chunk_offset ||
            s.target_chunk_offset > target_chunks_len || target_words > target_chunks_len - s.target_chunk_offset ||
            s.out_event_offset > out_events_len || s.event_count > out_events_len - s.out_event_offset) {
            write_err(err_buf, err_cap, "cuda imp_phase_baum_batch sample bounds exceeded");
            return -2;
        }
        const bool is_single = (s.flags & 1u) != 0u;
        staged_samples[i] = s;
        staged_samples[i].beta_cache_offset = total_beta_floats;
        const uint64_t tracks_per_slot = is_single ? 1ull : 2ull;
        total_beta_floats += static_cast<uint64_t>(s.event_count) * tracks_per_slot * static_cast<uint64_t>(s.state_count);
        if (is_single) {
            single_indices.push_back(i);
        } else {
            three_indices.push_back(i);
            if (s.state_count > max_three_states) {
                max_three_states = s.state_count;
            }
        }
    }
    std::vector<uint32_t> all_indices;
    all_indices.reserve(sample_count);
    all_indices.insert(all_indices.end(), single_indices.begin(), single_indices.end());
    const uint32_t three_offset = static_cast<uint32_t>(all_indices.size());
    all_indices.insert(all_indices.end(), three_indices.begin(), three_indices.end());

    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) {
        return -3;
    }
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!ctx->drain_if_dirty_locked(err_buf, err_cap)) {
        return -7;
    }

    const size_t samples_bytes = static_cast<size_t>(sample_count) * sizeof(ImpPhaseBaumSampleDesc);
    const size_t clusters_bytes = clusters_len * sizeof(ImpPhaseBaumClusterDesc);
    const size_t panel_bytes = panel_chunks_len * sizeof(uint64_t);
    const size_t target_bytes = target_chunks_len * sizeof(uint64_t);
    const size_t indices_bytes = static_cast<size_t>(sample_count) * sizeof(uint32_t);
    const size_t beta_bytes = std::max<size_t>(static_cast<size_t>(total_beta_floats) * sizeof(float), 16u);
    const size_t out_bytes = std::max<size_t>(out_events_len * sizeof(ImpPhaseBaumEventOut), sizeof(ImpPhaseBaumEventOut));

    auto align64 = [](size_t n) -> size_t { return (n + 63u) & ~size_t(63u); };
    const size_t off_samples = 0u;
    const size_t off_clusters = align64(off_samples + samples_bytes);
    const size_t off_panel = align64(off_clusters + clusters_bytes);
    const size_t off_target = align64(off_panel + panel_bytes);
    const size_t off_indices = align64(off_target + target_bytes);
    const size_t total_h2d_bytes = off_indices + indices_bytes;

    if (!ensure_device_buffer(ctx->buf_imp_pb_samples, ctx->cap_imp_pb_samples, samples_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_pb_clusters, ctx->cap_imp_pb_clusters, clusters_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_pb_panel_chunks, ctx->cap_imp_pb_panel_chunks, panel_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_pb_target_chunks, ctx->cap_imp_pb_target_chunks, target_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_pb_indices, ctx->cap_imp_pb_indices, indices_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_pb_beta, ctx->cap_imp_pb_beta, beta_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_pb_out, ctx->cap_imp_pb_out, out_bytes, err_buf, err_cap) ||
        !ensure_imp_pb_pinned_buffer(ctx->pin_imp_pb_h2d, ctx->cap_pin_imp_pb_h2d, total_h2d_bytes, cudaHostAllocWriteCombined, err_buf, err_cap) ||
        !ensure_imp_pb_pinned_buffer(ctx->pin_imp_pb_out, ctx->cap_pin_imp_pb_out, out_bytes, cudaHostAllocDefault, err_buf, err_cap)) {
        return -4;
    }

    uint8_t* pin_base = static_cast<uint8_t*>(ctx->pin_imp_pb_h2d);
    std::memcpy(pin_base + off_samples, staged_samples.data(), samples_bytes);
    std::memcpy(pin_base + off_clusters, clusters, clusters_bytes);
    std::memcpy(pin_base + off_panel, panel_chunks, panel_bytes);
    std::memcpy(pin_base + off_target, target_chunks, target_bytes);
    std::memcpy(pin_base + off_indices, all_indices.data(), indices_bytes);

    if (!check_cuda(cudaMemcpyAsync(ctx->buf_imp_pb_samples, pin_base + off_samples, samples_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_pb samples", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_imp_pb_clusters, pin_base + off_clusters, clusters_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_pb clusters", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_imp_pb_panel_chunks, pin_base + off_panel, panel_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_pb panel", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_imp_pb_target_chunks, pin_base + off_target, target_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_pb target", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_imp_pb_indices, pin_base + off_indices, indices_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_pb indices", err_buf, err_cap)) {
        ctx->stream_dirty = true;
        return -5;
    }

    if (!single_indices.empty()) {
        const uint32_t n_single = static_cast<uint32_t>(single_indices.size());
        imp_phase_baum_single_track_f32_kernel<<<n_single, 128, 0, ctx->stream>>>(
            static_cast<const ImpPhaseBaumSampleDesc*>(ctx->buf_imp_pb_samples),
            static_cast<const ImpPhaseBaumClusterDesc*>(ctx->buf_imp_pb_clusters),
            static_cast<const uint64_t*>(ctx->buf_imp_pb_panel_chunks),
            static_cast<const uint64_t*>(ctx->buf_imp_pb_target_chunks),
            static_cast<const uint32_t*>(ctx->buf_imp_pb_indices),
            static_cast<float*>(ctx->buf_imp_pb_beta),
            static_cast<ImpPhaseBaumEventOut*>(ctx->buf_imp_pb_out),
            n_single,
            0u
        );
        if (!check_cuda(cudaGetLastError(), "launch imp_phase_baum_single_track_f32_kernel", err_buf, err_cap)) {
            ctx->stream_dirty = true;
            return -6;
        }
    }
    if (!three_indices.empty()) {
        const uint32_t n_three = static_cast<uint32_t>(three_indices.size());
        const auto* d_samples = static_cast<const ImpPhaseBaumSampleDesc*>(ctx->buf_imp_pb_samples);
        const auto* d_clusters = static_cast<const ImpPhaseBaumClusterDesc*>(ctx->buf_imp_pb_clusters);
        const auto* d_panel = static_cast<const uint64_t*>(ctx->buf_imp_pb_panel_chunks);
        const auto* d_target = static_cast<const uint64_t*>(ctx->buf_imp_pb_target_chunks);
        const auto* d_indices = static_cast<const uint32_t*>(ctx->buf_imp_pb_indices);
        auto* d_beta = static_cast<float*>(ctx->buf_imp_pb_beta);
        auto* d_out = static_cast<ImpPhaseBaumEventOut*>(ctx->buf_imp_pb_out);
        uint32_t override_threads = 0u;
        if (const char* env_t = std::getenv("JANUSX_IMP_PB_THREADS")) {
            const int parsed = std::atoi(env_t);
            if (parsed == 32 || parsed == 64 || parsed == 128) {
                override_threads = static_cast<uint32_t>(parsed);
            }
        }
        const uint32_t sm_count = (ctx->sm_count > 0u) ? ctx->sm_count : 1u;
        bool use_32 = false;
        bool use_64 = false;
        if (override_threads == 0u) {
            use_32 = (n_three >= 8u * sm_count && max_three_states <= 288u);
            use_64 = (!use_32 && n_three >= 4u * sm_count && max_three_states <= 320u);
        } else {
            use_32 = (override_threads == 32u && max_three_states <= 288u);
            use_64 = (override_threads == 64u && max_three_states <= 320u);
        }
        if (use_32) {
            imp_phase_baum_three_track_f32_kernel<32u, 9u><<<n_three, 32, 0, ctx->stream>>>(
                d_samples, d_clusters, d_panel, d_target, d_indices, d_beta, d_out, n_three, three_offset
            );
        } else if (use_64) {
            imp_phase_baum_three_track_f32_kernel<64u, 5u><<<n_three, 64, 0, ctx->stream>>>(
                d_samples, d_clusters, d_panel, d_target, d_indices, d_beta, d_out, n_three, three_offset
            );
        } else if (max_three_states <= 384u) {
            imp_phase_baum_three_track_f32_kernel<128u, 3u><<<n_three, 128, 0, ctx->stream>>>(
                d_samples, d_clusters, d_panel, d_target, d_indices, d_beta, d_out, n_three, three_offset
            );
        } else if (max_three_states <= 512u) {
            imp_phase_baum_three_track_f32_kernel<128u, 4u><<<n_three, 128, 0, ctx->stream>>>(
                d_samples, d_clusters, d_panel, d_target, d_indices, d_beta, d_out, n_three, three_offset
            );
        } else {
            imp_phase_baum_three_track_f32_kernel<128u, 8u><<<n_three, 128, 0, ctx->stream>>>(
                d_samples, d_clusters, d_panel, d_target, d_indices, d_beta, d_out, n_three, three_offset
            );
        }
        if (!check_cuda(cudaGetLastError(), "launch imp_phase_baum_three_track_f32_kernel", err_buf, err_cap)) {
            ctx->stream_dirty = true;
            return -6;
        }
    }
    if (out_events_len > 0u && !check_cuda(cudaMemcpyAsync(ctx->pin_imp_pb_out, ctx->buf_imp_pb_out, out_events_len * sizeof(ImpPhaseBaumEventOut), cudaMemcpyDeviceToHost, ctx->stream), "D2H imp_pb out", err_buf, err_cap)) {
        ctx->stream_dirty = true;
        return -7;
    }
    if (!check_cuda(cudaStreamSynchronize(ctx->stream), "sync imp_phase_baum_batch", err_buf, err_cap)) {
        ctx->stream_dirty = true;
        return -8;
    }
    if (out_events_len > 0u) {
        std::memcpy(out_events, ctx->pin_imp_pb_out, out_events_len * sizeof(ImpPhaseBaumEventOut));
    }
    return 0;
}

int jx_cuda_bed2bit_imp_impute_upload_window(
    JxCudaBed2BitCtx* ctx,
    const ImpImputeClusterDesc* clusters,
    uint32_t n_clusters,
    const uint32_t* cluster_codes,
    size_t cluster_codes_len,
    const uint32_t* cluster_members,
    size_t cluster_members_len,
    const uint64_t* ref_bits,
    size_t ref_bits_len,
    const uint32_t* union_to_out,
    size_t n_union_markers,
    const float* union_alpha,
    uint32_t n_ref_haps,
    uint32_t n_out_markers,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx) {
        write_err(err_buf, err_cap, "Null CUDA context for imp_impute_upload_window");
        return -1;
    }
    if (!clusters || n_clusters == 0u || !cluster_codes || !ref_bits ||
        !union_to_out || !union_alpha || n_union_markers == 0u ||
        n_ref_haps == 0u || n_out_markers == 0u ||
        (cluster_members_len > 0u && !cluster_members)) {
        write_err(err_buf, err_cap, "Invalid arguments to cuda imp_impute_upload_window");
        return -2;
    }
    const uint32_t ref_words = (n_ref_haps + 63u) / 64u;
    const uint64_t expected_codes = static_cast<uint64_t>(n_clusters) * static_cast<uint64_t>(n_ref_haps);
    const uint64_t expected_ref_bits = static_cast<uint64_t>(n_union_markers) * static_cast<uint64_t>(ref_words);
    if (cluster_codes_len < expected_codes || ref_bits_len < expected_ref_bits) {
        write_err(err_buf, err_cap, "cuda imp_impute_upload_window buffer lengths too small");
        return -2;
    }
    for (uint32_t c = 0u; c < n_clusters; ++c) {
        const ImpImputeClusterDesc& cl = clusters[c];
        if (cl.first_union_marker > cl.last_union_marker ||
            cl.last_union_marker >= n_union_markers ||
            cl.member_count == 0u || cl.member_count > 16u ||
            cl.member_offset > cluster_members_len ||
            cl.member_count > cluster_members_len - cl.member_offset) {
            write_err(err_buf, err_cap, "cuda imp_impute_upload_window cluster bounds invalid");
            return -2;
        }
    }
    for (size_t i = 0u; i < cluster_members_len; ++i) {
        if (cluster_members[i] >= n_union_markers) {
            write_err(err_buf, err_cap, "cuda imp_impute_upload_window cluster_members out of range");
            return -2;
        }
    }
    for (size_t m = 0u; m < n_union_markers; ++m) {
        if (union_to_out[m] != UINT32_MAX && union_to_out[m] >= n_out_markers) {
            write_err(err_buf, err_cap, "cuda imp_impute_upload_window union_to_out out of range");
            return -2;
        }
    }

    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) {
        return -3;
    }
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!ctx->drain_if_dirty_locked(err_buf, err_cap)) {
        return -7;
    }

    const size_t clusters_bytes = static_cast<size_t>(n_clusters) * sizeof(ImpImputeClusterDesc);
    const size_t codes_bytes = cluster_codes_len * sizeof(uint32_t);
    const size_t members_bytes = std::max<size_t>(cluster_members_len * sizeof(uint32_t), sizeof(uint32_t));
    const size_t ref_bytes = ref_bits_len * sizeof(uint64_t);
    const size_t u2o_bytes = n_union_markers * sizeof(uint32_t);
    const size_t alpha_bytes = n_union_markers * sizeof(float);

    if (!ensure_device_buffer(ctx->buf_imp_imp_clusters, ctx->cap_imp_imp_clusters, clusters_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_imp_cluster_codes, ctx->cap_imp_imp_cluster_codes, codes_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_imp_cluster_members, ctx->cap_imp_imp_cluster_members, members_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_imp_ref_bits, ctx->cap_imp_imp_ref_bits, ref_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_imp_union_to_out, ctx->cap_imp_imp_union_to_out, u2o_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_imp_union_alpha, ctx->cap_imp_imp_union_alpha, alpha_bytes, err_buf, err_cap)) {
        ctx->imp_imp_window_valid = false;
        return -4;
    }

    if (!check_cuda(cudaMemcpyAsync(ctx->buf_imp_imp_clusters, clusters, clusters_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_imp clusters", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_imp_imp_cluster_codes, cluster_codes, codes_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_imp cluster_codes", err_buf, err_cap) ||
        (cluster_members_len > 0u && !check_cuda(cudaMemcpyAsync(ctx->buf_imp_imp_cluster_members, cluster_members, cluster_members_len * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx->stream), "H2D imp_imp cluster_members", err_buf, err_cap)) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_imp_imp_ref_bits, ref_bits, ref_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_imp ref_bits", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_imp_imp_union_to_out, union_to_out, u2o_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_imp union_to_out", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_imp_imp_union_alpha, union_alpha, alpha_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_imp union_alpha", err_buf, err_cap)) {
        ctx->imp_imp_window_valid = false;
        ctx->stream_dirty = true;
        return -5;
    }
    if (!check_cuda(cudaStreamSynchronize(ctx->stream), "sync imp_impute_upload_window", err_buf, err_cap)) {
        ctx->imp_imp_window_valid = false;
        ctx->stream_dirty = true;
        return -6;
    }

    ctx->imp_imp_n_clusters = n_clusters;
    ctx->imp_imp_n_union_markers = static_cast<uint32_t>(n_union_markers);
    ctx->imp_imp_n_ref_haps = n_ref_haps;
    ctx->imp_imp_ref_words = ref_words;
    ctx->imp_imp_n_out_markers = n_out_markers;
    ctx->imp_imp_window_valid = true;
    return 0;
}

int jx_cuda_bed2bit_imp_impute_batch(
    JxCudaBed2BitCtx* ctx,
    const ImpImputeHapDesc* haps,
    uint32_t hap_count,
    const uint32_t* seg_state_offsets,
    size_t seg_state_offsets_len,
    const ImpImputeDonorSeg* donor_segs,
    size_t donor_segs_len,
    const uint32_t* query_codes,
    size_t query_codes_len,
    float* out_posteriors,
    size_t out_posteriors_len,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx) {
        write_err(err_buf, err_cap, "Null CUDA context for imp_impute_batch");
        return -1;
    }
    if (hap_count == 0u) {
        return 0;
    }
    if (!haps || !seg_state_offsets || seg_state_offsets_len == 0u ||
        !donor_segs || donor_segs_len == 0u ||
        !query_codes || query_codes_len == 0u ||
        !out_posteriors || out_posteriors_len == 0u) {
        write_err(err_buf, err_cap, "Invalid arguments to cuda imp_impute_batch");
        return -2;
    }

    if (!bind_cuda_device(ctx->device_id, err_buf, err_cap)) {
        return -3;
    }
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!ctx->imp_imp_window_valid) {
        write_err(err_buf, err_cap, "cuda imp_impute_batch called without uploaded window");
        return -2;
    }
    if (!ctx->drain_if_dirty_locked(err_buf, err_cap)) {
        return -7;
    }

    const uint32_t n_clusters = ctx->imp_imp_n_clusters;
    const uint32_t n_out_markers = ctx->imp_imp_n_out_markers;
    uint32_t max_states = 0u;
    for (uint32_t h = 0u; h < hap_count; ++h) {
        const ImpImputeHapDesc& d = haps[h];
        if (d.state_count == 0u || d.state_count > 2048u) {
            write_err(err_buf, err_cap, "cuda imp_impute_batch haplotype state_count invalid");
            return -2;
        }
        const uint64_t seg_off_need = static_cast<uint64_t>(d.state_count) + 1ull;
        if (d.seg_state_offset > seg_state_offsets_len || seg_off_need > seg_state_offsets_len - d.seg_state_offset ||
            d.query_code_offset > query_codes_len || n_clusters > query_codes_len - d.query_code_offset ||
            d.out_post_offset > out_posteriors_len || n_out_markers > out_posteriors_len - d.out_post_offset) {
            write_err(err_buf, err_cap, "cuda imp_impute_batch haplotype bounds exceeded");
            return -2;
        }
        for (uint32_t s = 0u; s < d.state_count; ++s) {
            const uint32_t sb = seg_state_offsets[d.seg_state_offset + s];
            const uint32_t se = seg_state_offsets[d.seg_state_offset + s + 1u];
            if (sb >= se || se > donor_segs_len) {
                write_err(err_buf, err_cap, "cuda imp_impute_batch donor_segs state range invalid");
                return -2;
            }
        }
        if (d.state_count > max_states) {
            max_states = d.state_count;
        }
    }

    const uint32_t ckpt_stride = 16u;
    const uint32_t n_ckpts = (n_clusters + ckpt_stride - 1u) / ckpt_stride;
    const size_t haps_bytes = static_cast<size_t>(hap_count) * sizeof(ImpImputeHapDesc);
    const size_t seg_off_bytes = seg_state_offsets_len * sizeof(uint32_t);
    const size_t segs_bytes = donor_segs_len * sizeof(ImpImputeDonorSeg);
    const size_t qcodes_bytes = query_codes_len * sizeof(uint32_t);
    const size_t ckpt_bytes = static_cast<size_t>(hap_count) * static_cast<size_t>(n_ckpts) * static_cast<size_t>(max_states) * sizeof(float);
    const size_t tile_bytes = static_cast<size_t>(hap_count) * static_cast<size_t>(ckpt_stride) * static_cast<size_t>(max_states) * sizeof(float);
    const size_t out_bytes = out_posteriors_len * sizeof(float);

    if (!ensure_device_buffer(ctx->buf_imp_imp_haps, ctx->cap_imp_imp_haps, haps_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_imp_seg_offsets, ctx->cap_imp_imp_seg_offsets, seg_off_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_imp_donor_segs, ctx->cap_imp_imp_donor_segs, segs_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_imp_query_codes, ctx->cap_imp_imp_query_codes, qcodes_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_imp_ckpt_fwd, ctx->cap_imp_imp_ckpt_fwd, std::max<size_t>(ckpt_bytes, 16u), err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_imp_tile_fwd, ctx->cap_imp_imp_tile_fwd, std::max<size_t>(tile_bytes, 16u), err_buf, err_cap) ||
        !ensure_device_buffer(ctx->buf_imp_imp_out, ctx->cap_imp_imp_out, out_bytes, err_buf, err_cap)) {
        return -4;
    }

    if (!check_cuda(cudaMemcpyAsync(ctx->buf_imp_imp_haps, haps, haps_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_imp haps", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_imp_imp_seg_offsets, seg_state_offsets, seg_off_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_imp seg_offsets", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_imp_imp_donor_segs, donor_segs, segs_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_imp donor_segs", err_buf, err_cap) ||
        !check_cuda(cudaMemcpyAsync(ctx->buf_imp_imp_query_codes, query_codes, qcodes_bytes, cudaMemcpyHostToDevice, ctx->stream), "H2D imp_imp query_codes", err_buf, err_cap)) {
        ctx->stream_dirty = true;
        return -5;
    }

    imp_impute_fused_f32_kernel<<<hap_count, 256u, 0, ctx->stream>>>(
        static_cast<const ImpImputeHapDesc*>(ctx->buf_imp_imp_haps),
        static_cast<const ImpImputeClusterDesc*>(ctx->buf_imp_imp_clusters),
        static_cast<const uint32_t*>(ctx->buf_imp_imp_cluster_codes),
        static_cast<const uint32_t*>(ctx->buf_imp_imp_cluster_members),
        static_cast<const uint64_t*>(ctx->buf_imp_imp_ref_bits),
        static_cast<const uint32_t*>(ctx->buf_imp_imp_union_to_out),
        static_cast<const float*>(ctx->buf_imp_imp_union_alpha),
        static_cast<const uint32_t*>(ctx->buf_imp_imp_seg_offsets),
        static_cast<const ImpImputeDonorSeg*>(ctx->buf_imp_imp_donor_segs),
        static_cast<const uint32_t*>(ctx->buf_imp_imp_query_codes),
        static_cast<float*>(ctx->buf_imp_imp_ckpt_fwd),
        static_cast<float*>(ctx->buf_imp_imp_tile_fwd),
        static_cast<float*>(ctx->buf_imp_imp_out),
        n_clusters,
        ctx->imp_imp_n_union_markers,
        ctx->imp_imp_n_ref_haps,
        ctx->imp_imp_ref_words,
        n_ckpts,
        max_states
    );
    if (!check_cuda(cudaGetLastError(), "launch imp_impute_fused_f32_kernel", err_buf, err_cap)) {
        ctx->stream_dirty = true;
        return -6;
    }
    if (!check_cuda(cudaMemcpyAsync(out_posteriors, ctx->buf_imp_imp_out, out_bytes, cudaMemcpyDeviceToHost, ctx->stream), "D2H imp_imp out", err_buf, err_cap)) {
        ctx->stream_dirty = true;
        return -7;
    }
    if (!check_cuda(cudaStreamSynchronize(ctx->stream), "sync imp_impute_batch", err_buf, err_cap)) {
        ctx->stream_dirty = true;
        return -8;
    }
    return 0;
}

} // extern "C"
