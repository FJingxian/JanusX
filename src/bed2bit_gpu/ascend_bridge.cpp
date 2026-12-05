#ifdef __linux__

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace {

// =============================================================================
// Minimal AscendCL & aclnn C ABI declarations (loaded dynamically via dlopen)
// =============================================================================

using aclError = int32_t;
using aclnnStatus = int32_t;
using aclrtStream = void*;
using aclrtContext = void*;

struct aclTensor;
struct aclScalar;
struct aclIntArray;
struct aclOpExecutor;

constexpr aclError ACL_SUCCESS = 0;
constexpr aclError ACL_ERROR_REPEAT_INITIALIZE = 100002;

enum aclDataType : int32_t {
    ACL_DT_UNDEFINED = -1,
    ACL_FLOAT = 0,
    ACL_FLOAT16 = 1,
    ACL_INT8 = 2,
    ACL_INT32 = 3,
    ACL_UINT8 = 4,
    ACL_INT64 = 9,
    ACL_DOUBLE = 11,
};

enum aclFormat : int32_t {
    ACL_FORMAT_UNDEFINED = -1,
    ACL_FORMAT_ND = 2,
};

enum aclrtMemMallocPolicy : int32_t {
    ACL_MEM_MALLOC_HUGE_FIRST = 0,
    ACL_MEM_MALLOC_HUGE_ONLY = 1,
    ACL_MEM_MALLOC_NORMAL_ONLY = 2,
};

enum aclrtMemcpyKind : int32_t {
    ACL_MEMCPY_HOST_TO_HOST = 0,
    ACL_MEMCPY_HOST_TO_DEVICE = 1,
    ACL_MEMCPY_DEVICE_TO_HOST = 2,
    ACL_MEMCPY_DEVICE_TO_DEVICE = 3,
};

enum aclrtMemAttr : int32_t {
    ACL_DDR_MEM = 0,
    ACL_HBM_MEM = 1,
};

constexpr int8_t CUBE_MATH_KEEP_DTYPE = 0;
constexpr int8_t CUBE_MATH_USE_HF32 = 3;

struct AscendApi {
    using FnAclInit = aclError (*)(const char*);
    using FnGetDeviceCount = aclError (*)(uint32_t*);
    using FnSetDevice = aclError (*)(int32_t);
    using FnResetDevice = aclError (*)(int32_t);
    using FnCreateContext = aclError (*)(aclrtContext*, int32_t);
    using FnSetCurrentContext = aclError (*)(aclrtContext);
    using FnDestroyContext = aclError (*)(aclrtContext);
    using FnGetSocName = const char* (*)();
    using FnGetRecentErrMsg = const char* (*)();
    using FnGetMemInfo = aclError (*)(aclrtMemAttr, size_t*, size_t*);
    using FnCreateStream = aclError (*)(aclrtStream*);
    using FnDestroyStream = aclError (*)(aclrtStream);
    using FnSynchronizeStream = aclError (*)(aclrtStream);
    using FnMalloc = aclError (*)(void**, size_t, aclrtMemMallocPolicy);
    using FnFree = aclError (*)(void*);
    using FnMallocHost = aclError (*)(void**, size_t);
    using FnFreeHost = aclError (*)(void*);
    using FnMemcpy = aclError (*)(void*, size_t, const void*, size_t, aclrtMemcpyKind);
    using FnMemcpyAsync = aclError (*)(void*, size_t, const void*, size_t, aclrtMemcpyKind, aclrtStream);

    using FnCreateTensor = aclTensor* (*)(
        const int64_t*, uint64_t, aclDataType,
        const int64_t*, int64_t, aclFormat,
        const int64_t*, uint64_t, void*
    );
    using FnDestroyTensor = aclError (*)(const aclTensor*);
    using FnCreateScalar = aclScalar* (*)(void*, aclDataType);
    using FnDestroyScalar = aclError (*)(const aclScalar*);
    using FnCreateIntArray = aclIntArray* (*)(const int64_t*, uint64_t);
    using FnDestroyIntArray = aclError (*)(const aclIntArray*);

    using FnMmGetWs = aclnnStatus (*)(
        const aclTensor*, const aclTensor*, aclTensor*,
        int8_t, uint64_t*, aclOpExecutor**
    );
    using FnMmRun = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

    using FnInplaceAddmmGetWs = aclnnStatus (*)(
        aclTensor*, const aclTensor*, const aclTensor*,
        const aclScalar*, const aclScalar*,
        int8_t, uint64_t*, aclOpExecutor**
    );
    using FnInplaceAddmmRun = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

    using FnCastGetWs = aclnnStatus (*)(
        const aclTensor*, aclDataType, aclTensor*,
        uint64_t*, aclOpExecutor**
    );
    using FnCastRun = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

    using FnMulGetWs = aclnnStatus (*)(
        const aclTensor*, const aclTensor*, aclTensor*,
        uint64_t*, aclOpExecutor**
    );
    using FnMulRun = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

    using FnReduceSumGetWs = aclnnStatus (*)(
        const aclTensor*, const aclIntArray*, bool, aclDataType, aclTensor*,
        uint64_t*, aclOpExecutor**
    );
    using FnReduceSumRun = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

    bool available = false;
    bool has_cast = false;
    bool has_fvlmm_ops = false;
    std::string load_error;

    FnAclInit aclInit = nullptr;
    FnGetDeviceCount rtGetDeviceCount = nullptr;
    FnSetDevice rtSetDevice = nullptr;
    FnResetDevice rtResetDevice = nullptr;
    FnCreateContext rtCreateContext = nullptr;
    FnSetCurrentContext rtSetCurrentContext = nullptr;
    FnDestroyContext rtDestroyContext = nullptr;
    FnGetSocName rtGetSocName = nullptr;
    FnGetRecentErrMsg getRecentErrMsg = nullptr;
    FnGetMemInfo rtGetMemInfo = nullptr;
    FnCreateStream rtCreateStream = nullptr;
    FnDestroyStream rtDestroyStream = nullptr;
    FnSynchronizeStream rtSynchronizeStream = nullptr;
    FnMalloc rtMalloc = nullptr;
    FnFree rtFree = nullptr;
    FnMallocHost rtMallocHost = nullptr;
    FnFreeHost rtFreeHost = nullptr;
    FnMemcpy rtMemcpy = nullptr;
    FnMemcpyAsync rtMemcpyAsync = nullptr;

    FnCreateTensor createTensor = nullptr;
    FnDestroyTensor destroyTensor = nullptr;
    FnCreateScalar createScalar = nullptr;
    FnDestroyScalar destroyScalar = nullptr;
    FnCreateIntArray createIntArray = nullptr;
    FnDestroyIntArray destroyIntArray = nullptr;

    FnMmGetWs mmGetWs = nullptr;
    FnMmRun mmRun = nullptr;
    FnInplaceAddmmGetWs inplaceAddmmGetWs = nullptr;
    FnInplaceAddmmRun inplaceAddmmRun = nullptr;
    FnCastGetWs castGetWs = nullptr;
    FnCastRun castRun = nullptr;
    FnMulGetWs mulGetWs = nullptr;
    FnMulRun mulRun = nullptr;
    FnReduceSumGetWs reduceSumGetWs = nullptr;
    FnReduceSumRun reduceSumRun = nullptr;
};

void* dlopen_cann_lib(const char* lib_name, int flags) {
    if (void* h = dlopen(lib_name, flags)) {
        return h;
    }
    std::vector<std::string> prefixes;
    const char* env_vars[] = {
        "ASCEND_TOOLKIT_HOME",
        "ASCEND_HOME_PATH",
        "ASCEND_AICPU_PATH",
    };
    for (const char* var : env_vars) {
        if (const char* val = std::getenv(var); val && val[0] != '\0') {
            prefixes.emplace_back(val);
        }
    }
    prefixes.emplace_back("/usr/local/Ascend/ascend-toolkit/latest");
    prefixes.emplace_back("/usr/local/Ascend/nnrt/latest");

    const char* subdirs[] = {
        "/lib64/",
        "/runtime/lib64/",
        "/acllib/lib64/",
        "/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/",
        "/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/x86_64/",
    };
    for (const std::string& pfx : prefixes) {
        for (const char* sub : subdirs) {
            std::string full = pfx + sub + lib_name;
            if (void* h = dlopen(full.c_str(), flags)) {
                return h;
            }
        }
    }
    return nullptr;
}

const AscendApi& load_ascend_api() {
    static AscendApi api;
    static std::once_flag once;
    std::call_once(once, []() {
        void* h_acl = dlopen_cann_lib("libascendcl.so", RTLD_LAZY | RTLD_GLOBAL);
        if (!h_acl) {
            api.load_error = "libascendcl.so not found (source CANN set_env.sh or check LD_LIBRARY_PATH)";
            return;
        }
        void* h_nnop = dlopen_cann_lib("libnnopbase.so", RTLD_LAZY | RTLD_GLOBAL);
        void* h_opapi = dlopen_cann_lib("libopapi.so", RTLD_LAZY | RTLD_LOCAL);
        if (!h_opapi) {
            api.load_error = "libopapi.so not found (CANN 7.0+ aclnn library required)";
            return;
        }

        auto sym_acl = [&](const char* fn) -> void* { return dlsym(h_acl, fn); };
        auto sym_base = [&](const char* fn) -> void* {
            if (h_nnop) {
                if (void* p = dlsym(h_nnop, fn)) return p;
            }
            return dlsym(h_opapi, fn);
        };
        auto sym_op = [&](const char* fn) -> void* { return dlsym(h_opapi, fn); };

        api.aclInit = reinterpret_cast<AscendApi::FnAclInit>(sym_acl("aclInit"));
        api.rtGetDeviceCount = reinterpret_cast<AscendApi::FnGetDeviceCount>(sym_acl("aclrtGetDeviceCount"));
        api.rtSetDevice = reinterpret_cast<AscendApi::FnSetDevice>(sym_acl("aclrtSetDevice"));
        api.rtResetDevice = reinterpret_cast<AscendApi::FnResetDevice>(sym_acl("aclrtResetDevice"));
        api.rtCreateContext = reinterpret_cast<AscendApi::FnCreateContext>(sym_acl("aclrtCreateContext"));
        api.rtSetCurrentContext = reinterpret_cast<AscendApi::FnSetCurrentContext>(sym_acl("aclrtSetCurrentContext"));
        api.rtDestroyContext = reinterpret_cast<AscendApi::FnDestroyContext>(sym_acl("aclrtDestroyContext"));
        api.rtGetSocName = reinterpret_cast<AscendApi::FnGetSocName>(sym_acl("aclrtGetSocName"));
        api.getRecentErrMsg = reinterpret_cast<AscendApi::FnGetRecentErrMsg>(sym_acl("aclGetRecentErrMsg"));
        api.rtGetMemInfo = reinterpret_cast<AscendApi::FnGetMemInfo>(sym_acl("aclrtGetMemInfo"));
        api.rtCreateStream = reinterpret_cast<AscendApi::FnCreateStream>(sym_acl("aclrtCreateStream"));
        api.rtDestroyStream = reinterpret_cast<AscendApi::FnDestroyStream>(sym_acl("aclrtDestroyStream"));
        api.rtSynchronizeStream = reinterpret_cast<AscendApi::FnSynchronizeStream>(sym_acl("aclrtSynchronizeStream"));
        api.rtMalloc = reinterpret_cast<AscendApi::FnMalloc>(sym_acl("aclrtMalloc"));
        api.rtFree = reinterpret_cast<AscendApi::FnFree>(sym_acl("aclrtFree"));
        api.rtMallocHost = reinterpret_cast<AscendApi::FnMallocHost>(sym_acl("aclrtMallocHost"));
        api.rtFreeHost = reinterpret_cast<AscendApi::FnFreeHost>(sym_acl("aclrtFreeHost"));
        api.rtMemcpy = reinterpret_cast<AscendApi::FnMemcpy>(sym_acl("aclrtMemcpy"));
        api.rtMemcpyAsync = reinterpret_cast<AscendApi::FnMemcpyAsync>(sym_acl("aclrtMemcpyAsync"));

        api.createTensor = reinterpret_cast<AscendApi::FnCreateTensor>(sym_base("aclCreateTensor"));
        api.destroyTensor = reinterpret_cast<AscendApi::FnDestroyTensor>(sym_base("aclDestroyTensor"));
        api.createScalar = reinterpret_cast<AscendApi::FnCreateScalar>(sym_base("aclCreateScalar"));
        api.destroyScalar = reinterpret_cast<AscendApi::FnDestroyScalar>(sym_base("aclDestroyScalar"));
        api.createIntArray = reinterpret_cast<AscendApi::FnCreateIntArray>(sym_base("aclCreateIntArray"));
        api.destroyIntArray = reinterpret_cast<AscendApi::FnDestroyIntArray>(sym_base("aclDestroyIntArray"));

        api.mmGetWs = reinterpret_cast<AscendApi::FnMmGetWs>(sym_op("aclnnMmGetWorkspaceSize"));
        api.mmRun = reinterpret_cast<AscendApi::FnMmRun>(sym_op("aclnnMm"));
        api.inplaceAddmmGetWs = reinterpret_cast<AscendApi::FnInplaceAddmmGetWs>(sym_op("aclnnInplaceAddmmGetWorkspaceSize"));
        api.inplaceAddmmRun = reinterpret_cast<AscendApi::FnInplaceAddmmRun>(sym_op("aclnnInplaceAddmm"));
        api.castGetWs = reinterpret_cast<AscendApi::FnCastGetWs>(sym_op("aclnnCastGetWorkspaceSize"));
        api.castRun = reinterpret_cast<AscendApi::FnCastRun>(sym_op("aclnnCast"));
        api.mulGetWs = reinterpret_cast<AscendApi::FnMulGetWs>(sym_op("aclnnMulGetWorkspaceSize"));
        api.mulRun = reinterpret_cast<AscendApi::FnMulRun>(sym_op("aclnnMul"));
        api.reduceSumGetWs = reinterpret_cast<AscendApi::FnReduceSumGetWs>(sym_op("aclnnReduceSumGetWorkspaceSize"));
        api.reduceSumRun = reinterpret_cast<AscendApi::FnReduceSumRun>(sym_op("aclnnReduceSum"));

        api.available = (
            api.aclInit && api.rtGetDeviceCount && api.rtSetDevice && api.rtResetDevice &&
            api.rtCreateContext && api.rtSetCurrentContext && api.rtDestroyContext &&
            api.rtGetMemInfo && api.rtCreateStream && api.rtDestroyStream &&
            api.rtSynchronizeStream && api.rtMalloc && api.rtFree &&
            api.rtMallocHost && api.rtFreeHost && api.rtMemcpy && api.rtMemcpyAsync &&
            api.createTensor && api.destroyTensor && api.createScalar && api.destroyScalar &&
            api.mmGetWs && api.mmRun && api.inplaceAddmmGetWs && api.inplaceAddmmRun
        );
        api.has_cast = (api.castGetWs && api.castRun);
        api.has_fvlmm_ops = (
            api.mulGetWs && api.mulRun &&
            api.reduceSumGetWs && api.reduceSumRun &&
            api.createIntArray && api.destroyIntArray
        );
        if (!api.available) {
            api.load_error = "Required AscendCL/aclnn symbols missing from CANN runtime libraries";
        }
    });
    return api;
}

void write_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) return;
    size_t n = std::min(cap - 1, msg.size());
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

bool check_acl(aclError err, const char* context, char* err_buf, size_t err_cap) {
    if (err == ACL_SUCCESS) return true;
    const AscendApi& api = load_ascend_api();
    std::string msg = std::string("Ascend ") + context + " failed (code=" + std::to_string(err) + ")";
    if (api.getRecentErrMsg) {
        if (const char* detail = api.getRecentErrMsg(); detail && detail[0] != '\0') {
            msg += ": ";
            msg += detail;
        }
    }
    write_err(err_buf, err_cap, msg);
    return false;
}

int8_t parse_cube_math_type_env() {
    const char* raw = std::getenv("JX_ASCEND_CUBE_MATH_TYPE");
    if (!raw || raw[0] == '\0') {
        return CUBE_MATH_KEEP_DTYPE;
    }
    int v = std::atoi(raw);
    if (v >= 0 && v <= 4) {
        return static_cast<int8_t>(v);
    }
    return CUBE_MATH_KEEP_DTYPE;
}

bool parse_ascend_device_id_env(uint32_t count, int32_t& out_id, char* err_buf, size_t err_cap) {
    const char* raw = std::getenv("JX_ASCEND_DEVICE_ID");
    if (!raw || raw[0] == '\0') {
        raw = std::getenv("JX_GPU_DEVICE_ID");
    }
    if (!raw || raw[0] == '\0') {
        out_id = 0;
        return true;
    }
    char* endp = nullptr;
    long req = std::strtol(raw, &endp, 10);
    if (endp == raw || req < 0 || static_cast<uint64_t>(req) >= static_cast<uint64_t>(count)) {
        write_err(
            err_buf, err_cap,
            std::string("Requested Ascend device index ") + raw + " out of range (available="
                + std::to_string(count) + ")"
        );
        return false;
    }
    out_id = static_cast<int32_t>(req);
    return true;
}

bool ensure_device_buffer(
    const AscendApi& api,
    void*& ptr,
    size_t& cap_bytes,
    size_t need_bytes,
    char* err_buf,
    size_t err_cap
) {
    const size_t alloc_bytes = std::max<size_t>(need_bytes, 64u);
    if (ptr != nullptr && cap_bytes >= alloc_bytes) {
        return true;
    }
    const size_t grown = std::max(alloc_bytes, cap_bytes + (cap_bytes >> 2));
    if (ptr != nullptr) {
        (void)api.rtFree(ptr);
        ptr = nullptr;
        cap_bytes = 0;
    }
    void* next = nullptr;
    aclError err = api.rtMalloc(&next, grown, ACL_MEM_MALLOC_HUGE_FIRST);
    if (err != ACL_SUCCESS || next == nullptr) {
        check_acl(err, "aclrtMalloc", err_buf, err_cap);
        return false;
    }
    ptr = next;
    cap_bytes = grown;
    return true;
}

bool ensure_pinned_host_buffer(
    const AscendApi& api,
    void*& ptr,
    size_t& cap_bytes,
    size_t need_bytes,
    char* err_buf,
    size_t err_cap
) {
    const size_t alloc_bytes = std::max<size_t>(need_bytes, 64u);
    if (ptr != nullptr && cap_bytes >= alloc_bytes) {
        return true;
    }
    const size_t grown = std::max(alloc_bytes, cap_bytes + (cap_bytes >> 2));
    if (ptr != nullptr) {
        (void)api.rtFreeHost(ptr);
        ptr = nullptr;
        cap_bytes = 0;
    }
    void* next = nullptr;
    aclError err = api.rtMallocHost(&next, grown);
    if (err != ACL_SUCCESS || next == nullptr) {
        check_acl(err, "aclrtMallocHost", err_buf, err_cap);
        return false;
    }
    ptr = next;
    cap_bytes = grown;
    return true;
}

// IEEE-754 float32 -> binary16 (round-to-nearest-even) for FP16 LUT pre-conversion.
uint16_t f32_to_f16_bits(float val) {
    uint32_t bits = 0;
    std::memcpy(&bits, &val, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
    }
    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        uint32_t full_mant = mant | 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        uint32_t half_mant = full_mant >> shift;
        uint32_t rem = full_mant & ((1u << shift) - 1u);
        uint32_t half_bit = 1u << (shift - 1u);
        if (rem > half_bit || (rem == half_bit && (half_mant & 1u))) {
            half_mant += 1u;
        }
        return static_cast<uint16_t>(sign | half_mant);
    }
    uint32_t half_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        half_mant += 1u;
        if (half_mant == 0x0400u) {
            half_mant = 0u;
            new_exp += 1;
            if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | half_mant);
}

void unpack_bed2bit_to_f32(
    const uint8_t* packed,
    uint32_t bytes_per_snp,
    const uint32_t* row_indices,
    uint32_t row_start,
    uint32_t m_rows,
    uint32_t n,
    const float* lut4,
    float* dst
) {
    const uint32_t full_bytes = n >> 2;
    const uint32_t rem = n & 3u;
    for (uint32_t r = 0u; r < m_rows; ++r) {
        const uint32_t abs_r = row_start + r;
        const uint32_t src_r = row_indices ? row_indices[abs_r] : abs_r;
        const uint8_t* src_row = packed + static_cast<size_t>(src_r) * static_cast<size_t>(bytes_per_snp);
        const float* lut = lut4 + static_cast<size_t>(abs_r) * 4u;
        float* dst_row = dst + static_cast<size_t>(r) * static_cast<size_t>(n);

        for (uint32_t b = 0u; b < full_bytes; ++b) {
            const uint32_t byte_u8 = src_row[b];
            float* out = dst_row + static_cast<size_t>(b) * 4u;
            out[0] = lut[byte_u8 & 3u];
            out[1] = lut[(byte_u8 >> 2u) & 3u];
            out[2] = lut[(byte_u8 >> 4u) & 3u];
            out[3] = lut[(byte_u8 >> 6u) & 3u];
        }
        if (rem > 0u) {
            const uint32_t byte_u8 = src_row[full_bytes];
            float* out = dst_row + static_cast<size_t>(full_bytes) * 4u;
            for (uint32_t lane = 0u; lane < rem; ++lane) {
                out[lane] = lut[(byte_u8 >> (lane * 2u)) & 3u];
            }
        }
    }
}

void unpack_bed2bit_to_f16(
    const uint8_t* packed,
    uint32_t bytes_per_snp,
    const uint32_t* row_indices,
    uint32_t row_start,
    uint32_t m_rows,
    uint32_t n,
    const float* lut4,
    uint16_t* dst
) {
    const uint32_t full_bytes = n >> 2;
    const uint32_t rem = n & 3u;
    for (uint32_t r = 0u; r < m_rows; ++r) {
        const uint32_t abs_r = row_start + r;
        const uint32_t src_r = row_indices ? row_indices[abs_r] : abs_r;
        const uint8_t* src_row = packed + static_cast<size_t>(src_r) * static_cast<size_t>(bytes_per_snp);
        const float* lut_f = lut4 + static_cast<size_t>(abs_r) * 4u;
        const uint16_t lut[4] = {
            f32_to_f16_bits(lut_f[0]),
            f32_to_f16_bits(lut_f[1]),
            f32_to_f16_bits(lut_f[2]),
            f32_to_f16_bits(lut_f[3]),
        };
        uint16_t* dst_row = dst + static_cast<size_t>(r) * static_cast<size_t>(n);

        for (uint32_t b = 0u; b < full_bytes; ++b) {
            const uint32_t byte_u8 = src_row[b];
            uint16_t* out = dst_row + static_cast<size_t>(b) * 4u;
            out[0] = lut[byte_u8 & 3u];
            out[1] = lut[(byte_u8 >> 2u) & 3u];
            out[2] = lut[(byte_u8 >> 4u) & 3u];
            out[3] = lut[(byte_u8 >> 6u) & 3u];
        }
        if (rem > 0u) {
            const uint32_t byte_u8 = src_row[full_bytes];
            uint16_t* out = dst_row + static_cast<size_t>(full_bytes) * 4u;
            for (uint32_t lane = 0u; lane < rem; ++lane) {
                out[lane] = lut[(byte_u8 >> (lane * 2u)) & 3u];
            }
        }
    }
}

uint32_t choose_panel_slab_rows(uint32_t n, size_t elem_bytes) {
    constexpr size_t MAX_PANEL_BYTES = 128u * 1024u * 1024u;
    const size_t row_bytes = std::max<size_t>(static_cast<size_t>(n) * elem_bytes, 4u);
    const size_t rows = std::max<size_t>(64u, MAX_PANEL_BYTES / row_bytes);
    return static_cast<uint32_t>(std::min<size_t>(rows, 262144u));
}

aclTensor* make_2d_tensor(
    const AscendApi& api,
    void* data,
    int64_t rows,
    int64_t cols,
    aclDataType dtype,
    bool transposed,
    int64_t storage_rows,
    int64_t storage_cols,
    int64_t offset
) {
    const int64_t view_dims[2] = { transposed ? cols : rows, transposed ? rows : cols };
    const int64_t stride[2] = { transposed ? 1 : cols, transposed ? cols : 1 };
    const int64_t storage_dims[2] = { storage_rows, storage_cols };
    return api.createTensor(
        view_dims, 2u, dtype,
        stride, offset, ACL_FORMAT_ND,
        storage_dims, 2u, data
    );
}

aclTensor* make_1d_tensor(
    const AscendApi& api,
    void* data,
    int64_t len,
    aclDataType dtype
) {
    const int64_t dims[1] = { len };
    const int64_t stride[1] = { 1 };
    return api.createTensor(dims, 1u, dtype, stride, 0, ACL_FORMAT_ND, dims, 1u, data);
}

bool run_mm_op(
    const AscendApi& api,
    aclrtStream stream,
    void*& ws_ptr,
    size_t& ws_cap,
    const aclTensor* mat_a,
    const aclTensor* mat_b,
    aclTensor* mat_c,
    bool accumulate,
    int8_t cube_math_type,
    char* err_buf,
    size_t err_cap
) {
    uint64_t ws_size = 0u;
    aclOpExecutor* executor = nullptr;
    if (!accumulate) {
        aclnnStatus st = api.mmGetWs(mat_a, mat_b, mat_c, cube_math_type, &ws_size, &executor);
        if (st != ACL_SUCCESS && cube_math_type == CUBE_MATH_USE_HF32) {
            ws_size = 0u;
            executor = nullptr;
            st = api.mmGetWs(mat_a, mat_b, mat_c, CUBE_MATH_KEEP_DTYPE, &ws_size, &executor);
        }
        if (!check_acl(st, "aclnnMmGetWorkspaceSize", err_buf, err_cap)) {
            return false;
        }
        if (ws_size > 0u && !ensure_device_buffer(api, ws_ptr, ws_cap, static_cast<size_t>(ws_size), err_buf, err_cap)) {
            return false;
        }
        st = api.mmRun(ws_size > 0u ? ws_ptr : nullptr, ws_size, executor, stream);
        return check_acl(st, "aclnnMm", err_buf, err_cap);
    }

    float one = 1.0f;
    aclScalar* s_beta = api.createScalar(&one, ACL_FLOAT);
    aclScalar* s_alpha = api.createScalar(&one, ACL_FLOAT);
    if (!s_beta || !s_alpha) {
        if (s_beta) api.destroyScalar(s_beta);
        if (s_alpha) api.destroyScalar(s_alpha);
        write_err(err_buf, err_cap, "Ascend aclCreateScalar failed");
        return false;
    }
    aclnnStatus st = api.inplaceAddmmGetWs(
        mat_c, mat_a, mat_b, s_beta, s_alpha, cube_math_type, &ws_size, &executor
    );
    if (st != ACL_SUCCESS && cube_math_type == CUBE_MATH_USE_HF32) {
        ws_size = 0u;
        executor = nullptr;
        st = api.inplaceAddmmGetWs(
            mat_c, mat_a, mat_b, s_beta, s_alpha, CUBE_MATH_KEEP_DTYPE, &ws_size, &executor
        );
    }
    bool ok = check_acl(st, "aclnnInplaceAddmmGetWorkspaceSize", err_buf, err_cap);
    if (ok && ws_size > 0u) {
        ok = ensure_device_buffer(api, ws_ptr, ws_cap, static_cast<size_t>(ws_size), err_buf, err_cap);
    }
    if (ok) {
        st = api.inplaceAddmmRun(ws_size > 0u ? ws_ptr : nullptr, ws_size, executor, stream);
        ok = check_acl(st, "aclnnInplaceAddmm", err_buf, err_cap);
    }
    api.destroyScalar(s_beta);
    api.destroyScalar(s_alpha);
    return ok;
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

struct JxAscendBed2BitCtx {
    int32_t device_id = 0;
    aclrtContext acl_ctx = nullptr;
    aclrtStream stream = nullptr;
    std::string device_name;
    uint64_t max_working_set_bytes = 0;
    int8_t cube_math_type = CUBE_MATH_KEEP_DTYPE;

    mutable std::mutex staging_mu;
    void* buf_panel = nullptr;
    size_t cap_panel = 0;
    void* buf_panel_fp16 = nullptr;
    size_t cap_panel_fp16 = 0;
    void* buf_v = nullptr;
    size_t cap_v = 0;
    void* buf_t = nullptr;
    size_t cap_t = 0;
    void* buf_y = nullptr;
    size_t cap_y = 0;
    void* buf_out = nullptr;
    size_t cap_out = 0;
    void* buf_d_vec = nullptr;
    size_t cap_d_vec = 0;
    void* buf_grm_out = nullptr;
    size_t cap_grm_out = 0;
    void* buf_workspace = nullptr;
    size_t cap_workspace = 0;

    // Pinned host staging buffers for fast DMA H2D / D2H.
    void* host_panel = nullptr;
    size_t cap_host_panel = 0;
    void* host_t = nullptr;
    size_t cap_host_t = 0;
    void* host_y = nullptr;
    size_t cap_host_y = 0;
    void* host_d = nullptr;
    size_t cap_host_d = 0;
    void* host_grm = nullptr;
    size_t cap_host_grm = 0;

    uint64_t retained_staging_bytes_locked() const {
        return static_cast<uint64_t>(cap_panel)
            + static_cast<uint64_t>(cap_panel_fp16)
            + static_cast<uint64_t>(cap_v)
            + static_cast<uint64_t>(cap_t)
            + static_cast<uint64_t>(cap_y)
            + static_cast<uint64_t>(cap_out)
            + static_cast<uint64_t>(cap_d_vec)
            + static_cast<uint64_t>(cap_grm_out)
            + static_cast<uint64_t>(cap_workspace);
    }
};

struct JxAscendRhsMatrix {
    JxAscendBed2BitCtx* ctx = nullptr;
    void* buf = nullptr;
    uint32_t n = 0;
    uint32_t k = 0;
};

struct JxAscendPackedMatrix {
    JxAscendBed2BitCtx* ctx = nullptr;
    std::vector<uint8_t> packed;
    std::vector<float> luts;
    std::vector<uint32_t> row_idx;
    uint32_t m_rows = 0;
    uint32_t n = 0;
    uint32_t bytes_per_snp = 0;
    bool use_row_indices = false;
    // Optional NPU-resident unpacked f32 matrix when it fits cleanly in HBM.
    mutable void* buf_dense_f32 = nullptr;
    mutable bool dense_attempted = false;
};

struct JxAscendFvlmmAsyncSlot {
    aclrtStream stream = nullptr;
    void* buf_panel = nullptr;
    size_t cap_panel = 0;
    void* buf_t = nullptr;
    size_t cap_t = 0;
    void* buf_t_sq = nullptr;
    size_t cap_t_sq = 0;
    void* buf_d = nullptr;
    size_t cap_d = 0;
    void* buf_proj = nullptr;
    size_t cap_proj = 0;
    void* buf_ws = nullptr;
    size_t cap_ws = 0;

    void* host_panel = nullptr;
    size_t cap_host_panel = 0;
    void* host_d = nullptr;
    size_t cap_host_d = 0;
    void* host_proj = nullptr;
    size_t cap_host_proj = 0;

    bool in_flight = false;
    uint32_t m_rows = 0;
    uint32_t proj_k = 0;
};

struct JxAscendFvlmmAsync {
    JxAscendBed2BitCtx* ctx = nullptr;
    JxAscendFvlmmAsyncSlot slots[2];
};

struct JxAscendGrmAccum {
    JxAscendBed2BitCtx* ctx = nullptr;
    uint32_t n = 0;
    uint32_t bytes_per_snp = 0;
    uint32_t max_chunk_rows = 0;
    uint32_t slab_rows_cap = 0;
    uint32_t flush_every = 16;
    uint32_t chunks_in_gpu = 0;
    bool use_fp16 = false;
    size_t grm_bytes = 0;
    void* buf_panel = nullptr;
    void* buf_panel_fp16 = nullptr;
    void* buf_grm_out = nullptr;
    void* host_panel = nullptr;
    void* host_grm = nullptr;
};

static bool bind_ctx(const AscendApi& api, const JxAscendBed2BitCtx* ctx, char* err_buf, size_t err_cap) {
    if (!ctx || !ctx->acl_ctx) {
        write_err(err_buf, err_cap, "Null Ascend context");
        return false;
    }
    return check_acl(api.rtSetCurrentContext(ctx->acl_ctx), "aclrtSetCurrentContext", err_buf, err_cap);
}

static bool query_live_hbm(
    const AscendApi& api,
    const JxAscendBed2BitCtx* ctx,
    uint64_t& out_free,
    uint64_t& out_total
) {
    if (!ctx || !ctx->acl_ctx) return false;
    (void)api.rtSetCurrentContext(ctx->acl_ctx);
    size_t free_mem = 0u;
    size_t total_mem = 0u;
    if (api.rtGetMemInfo(ACL_HBM_MEM, &free_mem, &total_mem) == ACL_SUCCESS && total_mem > 0u) {
        out_free = static_cast<uint64_t>(free_mem);
        out_total = static_cast<uint64_t>(total_mem);
        return true;
    }
    if (api.rtGetMemInfo(ACL_DDR_MEM, &free_mem, &total_mem) == ACL_SUCCESS && total_mem > 0u) {
        out_free = static_cast<uint64_t>(free_mem);
        out_total = static_cast<uint64_t>(total_mem);
        return true;
    }
    return false;
}

static bool grm_f32_fits_ascend_budget(
    const AscendApi& api,
    const JxAscendBed2BitCtx* ctx,
    uint32_t n,
    size_t* out_grm_bytes
) {
    if (!ctx || n == 0u) return false;
    const uint64_t grm_bytes_u64 =
        static_cast<uint64_t>(n) * static_cast<uint64_t>(n) * sizeof(float);
    uint64_t free_mem = 0u;
    uint64_t total_mem = 0u;
    const uint64_t avail_bytes = query_live_hbm(api, ctx, free_mem, total_mem)
        ? free_mem
        : ctx->max_working_set_bytes;
    const uint64_t max_grm_budget = (avail_bytes > 0u)
        ? std::min<uint64_t>(avail_bytes / 2u, 4096ull * 1024ull * 1024ull)
        : 0u;
    if (grm_bytes_u64 > max_grm_budget) {
        return false;
    }
    if (out_grm_bytes) *out_grm_bytes = static_cast<size_t>(grm_bytes_u64);
    return true;
}

// Lazily materializes a compact resident matrix into NPU HBM if it fits within
// min(free_hbm / 3, 4 GiB), so repeated PCG/RSVD iterations avoid host unpack & PCIe H2D.
static void maybe_materialize_dense_f32_locked(
    const AscendApi& api,
    JxAscendBed2BitCtx* ctx,
    const JxAscendPackedMatrix* mat
) {
    if (mat->dense_attempted || mat->buf_dense_f32 != nullptr) return;
    mat->dense_attempted = true;

    const uint64_t dense_bytes_u64 =
        static_cast<uint64_t>(mat->m_rows) * static_cast<uint64_t>(mat->n) * sizeof(float);
    constexpr uint64_t MAX_RESIDENT_DENSE_BYTES = 4ull * 1024ull * 1024ull * 1024ull;
    if (dense_bytes_u64 == 0u || dense_bytes_u64 > MAX_RESIDENT_DENSE_BYTES) {
        return;
    }
    uint64_t free_mem = 0u;
    uint64_t total_mem = 0u;
    if (!query_live_hbm(api, ctx, free_mem, total_mem) || dense_bytes_u64 > (free_mem / 3u)) {
        return;
    }

    void* d_dense = nullptr;
    if (api.rtMalloc(&d_dense, static_cast<size_t>(dense_bytes_u64), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        !d_dense) {
        return;
    }

    const uint32_t slab_cap = std::min(mat->m_rows, choose_panel_slab_rows(mat->n, sizeof(float)));
    const size_t slab_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(mat->n) * sizeof(float);
    char tmp_err[256] = {0};
    if (!ensure_pinned_host_buffer(api, ctx->host_panel, ctx->cap_host_panel, slab_bytes, tmp_err, sizeof(tmp_err))) {
        (void)api.rtFree(d_dense);
        return;
    }

    const uint32_t* ridx = mat->use_row_indices ? mat->row_idx.data() : nullptr;
    for (uint32_t s = 0u; s < mat->m_rows; s += slab_cap) {
        const uint32_t cur_m = std::min(slab_cap, mat->m_rows - s);
        const size_t cur_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(mat->n) * sizeof(float);
        unpack_bed2bit_to_f32(
            mat->packed.data(), mat->bytes_per_snp, ridx, s, cur_m, mat->n,
            mat->luts.data(), static_cast<float*>(ctx->host_panel)
        );
        uint8_t* dst_ptr = static_cast<uint8_t*>(d_dense)
            + static_cast<size_t>(s) * static_cast<size_t>(mat->n) * sizeof(float);
        if (api.rtMemcpy(dst_ptr, cur_bytes, ctx->host_panel, cur_bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            (void)api.rtFree(d_dense);
            return;
        }
    }
    mat->buf_dense_f32 = d_dense;
}

static int run_ztz_stream_slabs_locked(
    const AscendApi& api,
    JxAscendBed2BitCtx* ctx,
    const uint8_t* packed,
    const uint32_t* row_indices,
    const float* lut4,
    uint32_t bytes_per_snp,
    uint32_t m_rows,
    uint32_t n,
    const float* v_rm,
    uint32_t k,
    double* out_y_f64,
    uint32_t accumulate_into_out,
    const void* resident_dense_f32,
    char* err_buf,
    size_t err_cap
) {
    const uint32_t slab_cap = std::min(m_rows, choose_panel_slab_rows(n, sizeof(float)));
    const size_t panel_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(n) * sizeof(float);
    const size_t v_bytes = static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(float);
    const size_t t_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(k) * sizeof(float);
    const size_t y_bytes = v_bytes;

    if (!ensure_device_buffer(api, ctx->buf_v, ctx->cap_v, v_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->buf_t, ctx->cap_t, t_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->buf_y, ctx->cap_y, y_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_y, ctx->cap_host_y, y_bytes, err_buf, err_cap)) {
        return -4;
    }
    if (!resident_dense_f32) {
        if (!ensure_device_buffer(api, ctx->buf_panel, ctx->cap_panel, panel_bytes, err_buf, err_cap) ||
            !ensure_pinned_host_buffer(api, ctx->host_panel, ctx->cap_host_panel, panel_bytes, err_buf, err_cap)) {
            return -4;
        }
    }

    if (!check_acl(api.rtMemcpy(ctx->buf_v, v_bytes, v_rm, v_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D V in ztz", err_buf, err_cap)) {
        return -5;
    }

    aclTensor* ten_v = make_2d_tensor(api, ctx->buf_v, n, k, ACL_FLOAT, false, n, k, 0);
    aclTensor* ten_y = make_2d_tensor(api, ctx->buf_y, n, k, ACL_FLOAT, false, n, k, 0);
    if (!ten_v || !ten_y) {
        if (ten_v) api.destroyTensor(ten_v);
        if (ten_y) api.destroyTensor(ten_y);
        write_err(err_buf, err_cap, "Ascend aclCreateTensor failed in ztz");
        return -6;
    }

    int rc = 0;
    for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += slab_cap) {
        const uint32_t cur_m = std::min(slab_cap, m_rows - slab_start);
        const size_t cur_panel_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(n) * sizeof(float);

        aclTensor* ten_z = nullptr;
        aclTensor* ten_zt = nullptr;
        if (resident_dense_f32) {
            const int64_t offset = static_cast<int64_t>(slab_start) * static_cast<int64_t>(n);
            void* base_ptr = const_cast<void*>(resident_dense_f32);
            ten_z = make_2d_tensor(api, base_ptr, cur_m, n, ACL_FLOAT, false, m_rows, n, offset);
            ten_zt = make_2d_tensor(api, base_ptr, cur_m, n, ACL_FLOAT, true, m_rows, n, offset);
        } else {
            unpack_bed2bit_to_f32(
                packed, bytes_per_snp, row_indices, slab_start, cur_m, n,
                lut4, static_cast<float*>(ctx->host_panel)
            );
            if (!check_acl(
                    api.rtMemcpyAsync(ctx->buf_panel, cur_panel_bytes, ctx->host_panel, cur_panel_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream),
                    "H2D panel in ztz", err_buf, err_cap)) {
                rc = -5;
                break;
            }
            ten_z = make_2d_tensor(api, ctx->buf_panel, cur_m, n, ACL_FLOAT, false, cur_m, n, 0);
            ten_zt = make_2d_tensor(api, ctx->buf_panel, cur_m, n, ACL_FLOAT, true, cur_m, n, 0);
        }
        aclTensor* ten_t = make_2d_tensor(api, ctx->buf_t, cur_m, k, ACL_FLOAT, false, cur_m, k, 0);
        if (!ten_z || !ten_zt || !ten_t) {
            if (ten_z) api.destroyTensor(ten_z);
            if (ten_zt) api.destroyTensor(ten_zt);
            if (ten_t) api.destroyTensor(ten_t);
            write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for slab in ztz");
            rc = -6;
            break;
        }

        const bool ok1 = run_mm_op(
            api, ctx->stream, ctx->buf_workspace, ctx->cap_workspace,
            ten_z, ten_v, ten_t, false, ctx->cube_math_type, err_buf, err_cap
        );
        const bool ok2 = ok1 && run_mm_op(
            api, ctx->stream, ctx->buf_workspace, ctx->cap_workspace,
            ten_zt, ten_t, ten_y, slab_start > 0u, ctx->cube_math_type, err_buf, err_cap
        );

        // Sync before next slab overwrites ctx->host_panel.
        const bool ok3 = ok2 && (resident_dense_f32 != nullptr ||
            check_acl(api.rtSynchronizeStream(ctx->stream), "sync slab in ztz", err_buf, err_cap));

        api.destroyTensor(ten_z);
        api.destroyTensor(ten_zt);
        api.destroyTensor(ten_t);
        if (!ok3) {
            rc = -7;
            break;
        }
    }

    api.destroyTensor(ten_v);
    api.destroyTensor(ten_y);
    if (rc != 0) return rc;

    if (!check_acl(
            api.rtMemcpyAsync(ctx->host_y, y_bytes, ctx->buf_y, y_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
            "D2H Y in ztz", err_buf, err_cap) ||
        !check_acl(api.rtSynchronizeStream(ctx->stream), "sync D2H Y in ztz", err_buf, err_cap)) {
        return -8;
    }

    const float* y_src = static_cast<const float*>(ctx->host_y);
    const size_t out_elems = static_cast<size_t>(n) * static_cast<size_t>(k);
    if (accumulate_into_out == 0u) {
        for (size_t i = 0; i < out_elems; ++i) {
            out_y_f64[i] = static_cast<double>(y_src[i]);
        }
    } else {
        for (size_t i = 0; i < out_elems; ++i) {
            out_y_f64[i] += static_cast<double>(y_src[i]);
        }
    }
    return 0;
}

static int run_gemm_adj_slabs_locked(
    const AscendApi& api,
    JxAscendBed2BitCtx* ctx,
    const uint8_t* packed,
    const uint32_t* row_indices,
    const float* lut4,
    uint32_t base_row_start,
    uint32_t bytes_per_snp,
    uint32_t m_rows,
    uint32_t n,
    const float* t_rm,
    uint32_t k,
    double* out_y_f64,
    uint32_t accumulate_into_out,
    const void* resident_dense_f32,
    uint32_t resident_total_rows,
    char* err_buf,
    size_t err_cap
) {
    const uint32_t slab_cap = std::min(m_rows, choose_panel_slab_rows(n, sizeof(float)));
    const size_t panel_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(n) * sizeof(float);
    const size_t t_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(k) * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(float);

    if (!ensure_device_buffer(api, ctx->buf_t, ctx->cap_t, t_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->buf_y, ctx->cap_y, y_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_t, ctx->cap_host_t, t_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_y, ctx->cap_host_y, y_bytes, err_buf, err_cap)) {
        return -4;
    }
    if (!resident_dense_f32) {
        if (!ensure_device_buffer(api, ctx->buf_panel, ctx->cap_panel, panel_bytes, err_buf, err_cap) ||
            !ensure_pinned_host_buffer(api, ctx->host_panel, ctx->cap_host_panel, panel_bytes, err_buf, err_cap)) {
            return -4;
        }
    }

    aclTensor* ten_y = make_2d_tensor(api, ctx->buf_y, n, k, ACL_FLOAT, false, n, k, 0);
    if (!ten_y) {
        write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for Y in gemm_adj");
        return -6;
    }

    int rc = 0;
    for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += slab_cap) {
        const uint32_t cur_m = std::min(slab_cap, m_rows - slab_start);
        const size_t cur_panel_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(n) * sizeof(float);
        const size_t cur_t_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(k) * sizeof(float);

        std::memcpy(ctx->host_t, t_rm + static_cast<size_t>(slab_start) * static_cast<size_t>(k), cur_t_bytes);
        if (!check_acl(
                api.rtMemcpyAsync(ctx->buf_t, cur_t_bytes, ctx->host_t, cur_t_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream),
                "H2D T in gemm_adj", err_buf, err_cap)) {
            rc = -5;
            break;
        }

        aclTensor* ten_zt = nullptr;
        if (resident_dense_f32) {
            const int64_t offset = static_cast<int64_t>(base_row_start + slab_start) * static_cast<int64_t>(n);
            ten_zt = make_2d_tensor(
                api, const_cast<void*>(resident_dense_f32), cur_m, n, ACL_FLOAT, true,
                resident_total_rows, n, offset
            );
        } else {
            unpack_bed2bit_to_f32(
                packed, bytes_per_snp, row_indices, base_row_start + slab_start, cur_m, n,
                lut4, static_cast<float*>(ctx->host_panel)
            );
            if (!check_acl(
                    api.rtMemcpyAsync(ctx->buf_panel, cur_panel_bytes, ctx->host_panel, cur_panel_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream),
                    "H2D panel in gemm_adj", err_buf, err_cap)) {
                rc = -5;
                break;
            }
            ten_zt = make_2d_tensor(api, ctx->buf_panel, cur_m, n, ACL_FLOAT, true, cur_m, n, 0);
        }
        aclTensor* ten_t = make_2d_tensor(api, ctx->buf_t, cur_m, k, ACL_FLOAT, false, cur_m, k, 0);
        if (!ten_zt || !ten_t) {
            if (ten_zt) api.destroyTensor(ten_zt);
            if (ten_t) api.destroyTensor(ten_t);
            write_err(err_buf, err_cap, "Ascend aclCreateTensor failed in gemm_adj");
            rc = -6;
            break;
        }

        const bool ok1 = run_mm_op(
            api, ctx->stream, ctx->buf_workspace, ctx->cap_workspace,
            ten_zt, ten_t, ten_y, slab_start > 0u, ctx->cube_math_type, err_buf, err_cap
        );
        const bool ok2 = ok1 && check_acl(api.rtSynchronizeStream(ctx->stream), "sync slab in gemm_adj", err_buf, err_cap);
        api.destroyTensor(ten_zt);
        api.destroyTensor(ten_t);
        if (!ok2) {
            rc = -7;
            break;
        }
    }

    api.destroyTensor(ten_y);
    if (rc != 0) return rc;

    if (!check_acl(
            api.rtMemcpyAsync(ctx->host_y, y_bytes, ctx->buf_y, y_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
            "D2H Y in gemm_adj", err_buf, err_cap) ||
        !check_acl(api.rtSynchronizeStream(ctx->stream), "sync D2H Y in gemm_adj", err_buf, err_cap)) {
        return -8;
    }

    const float* y_src = static_cast<const float*>(ctx->host_y);
    const size_t out_elems = static_cast<size_t>(n) * static_cast<size_t>(k);
    if (accumulate_into_out == 0u) {
        for (size_t i = 0; i < out_elems; ++i) {
            out_y_f64[i] = static_cast<double>(y_src[i]);
        }
    } else {
        for (size_t i = 0; i < out_elems; ++i) {
            out_y_f64[i] += static_cast<double>(y_src[i]);
        }
    }
    return 0;
}

static bool run_fvlmm_slab_on_stream(
    const AscendApi& api,
    aclrtStream stream,
    int8_t cube_math_type,
    void*& buf_ws,
    size_t& cap_ws,
    void* buf_panel,
    void* buf_t,
    void* buf_t_sq,
    void* buf_d,
    void* buf_proj,
    uint32_t cur_m,
    uint32_t n,
    const JxAscendRhsMatrix* rhs_u_sqrtw,
    const JxAscendRhsMatrix* rhs_proj,
    char* err_buf,
    size_t err_cap
) {
    aclTensor* ten_z = make_2d_tensor(api, buf_panel, cur_m, n, ACL_FLOAT, false, cur_m, n, 0);
    aclTensor* ten_u = make_2d_tensor(api, rhs_u_sqrtw->buf, n, rhs_u_sqrtw->k, ACL_FLOAT, false, n, rhs_u_sqrtw->k, 0);
    aclTensor* ten_t = make_2d_tensor(api, buf_t, cur_m, rhs_u_sqrtw->k, ACL_FLOAT, false, cur_m, rhs_u_sqrtw->k, 0);
    aclTensor* ten_tsq = make_2d_tensor(api, buf_t_sq, cur_m, rhs_u_sqrtw->k, ACL_FLOAT, false, cur_m, rhs_u_sqrtw->k, 0);
    aclTensor* ten_d = make_1d_tensor(api, buf_d, cur_m, ACL_FLOAT);
    aclTensor* ten_rp = make_2d_tensor(api, rhs_proj->buf, n, rhs_proj->k, ACL_FLOAT, false, n, rhs_proj->k, 0);
    aclTensor* ten_p = make_2d_tensor(api, buf_proj, cur_m, rhs_proj->k, ACL_FLOAT, false, cur_m, rhs_proj->k, 0);
    const int64_t dim_val[1] = { 1 };
    aclIntArray* dims = api.createIntArray(dim_val, 1u);

    bool ok = (ten_z && ten_u && ten_t && ten_tsq && ten_d && ten_rp && ten_p && dims);
    if (!ok) {
        write_err(err_buf, err_cap, "Ascend aclCreateTensor/aclCreateIntArray failed in fvlmm");
    }

    // 1. T = Z @ U_sqrtw
    if (ok) {
        ok = run_mm_op(api, stream, buf_ws, cap_ws, ten_z, ten_u, ten_t, false, cube_math_type, err_buf, err_cap);
    }
    // 2. T_sq = T * T
    if (ok) {
        uint64_t ws_size = 0u;
        aclOpExecutor* exec = nullptr;
        aclnnStatus st = api.mulGetWs(ten_t, ten_t, ten_tsq, &ws_size, &exec);
        ok = check_acl(st, "aclnnMulGetWorkspaceSize", err_buf, err_cap);
        if (ok && ws_size > 0u) {
            ok = ensure_device_buffer(api, buf_ws, cap_ws, static_cast<size_t>(ws_size), err_buf, err_cap);
        }
        if (ok) {
            st = api.mulRun(ws_size > 0u ? buf_ws : nullptr, ws_size, exec, stream);
            ok = check_acl(st, "aclnnMul", err_buf, err_cap);
        }
    }
    // 3. d = sum(T_sq, dim=1)
    if (ok) {
        uint64_t ws_size = 0u;
        aclOpExecutor* exec = nullptr;
        aclnnStatus st = api.reduceSumGetWs(ten_tsq, dims, false, ACL_FLOAT, ten_d, &ws_size, &exec);
        ok = check_acl(st, "aclnnReduceSumGetWorkspaceSize", err_buf, err_cap);
        if (ok && ws_size > 0u) {
            ok = ensure_device_buffer(api, buf_ws, cap_ws, static_cast<size_t>(ws_size), err_buf, err_cap);
        }
        if (ok) {
            st = api.reduceSumRun(ws_size > 0u ? buf_ws : nullptr, ws_size, exec, stream);
            ok = check_acl(st, "aclnnReduceSum", err_buf, err_cap);
        }
    }
    // 4. P = Z @ rhs_proj
    if (ok) {
        ok = run_mm_op(api, stream, buf_ws, cap_ws, ten_z, ten_rp, ten_p, false, cube_math_type, err_buf, err_cap);
    }

    if (dims) api.destroyIntArray(dims);
    if (ten_z) api.destroyTensor(ten_z);
    if (ten_u) api.destroyTensor(ten_u);
    if (ten_t) api.destroyTensor(ten_t);
    if (ten_tsq) api.destroyTensor(ten_tsq);
    if (ten_d) api.destroyTensor(ten_d);
    if (ten_rp) api.destroyTensor(ten_rp);
    if (ten_p) api.destroyTensor(ten_p);
    return ok;
}

static bool grm_accum_flush_lower_triangle(
    const AscendApi& api,
    JxAscendGrmAccum* acc,
    double* out_grm_f64,
    char* err_buf,
    size_t err_cap
) {
    if (!check_acl(
            api.rtMemcpyAsync(acc->host_grm, acc->grm_bytes, acc->buf_grm_out, acc->grm_bytes, ACL_MEMCPY_DEVICE_TO_HOST, acc->ctx->stream),
            "D2H GRM flush", err_buf, err_cap) ||
        !check_acl(api.rtSynchronizeStream(acc->ctx->stream), "sync GRM flush", err_buf, err_cap)) {
        return false;
    }
    const float* grm_src = static_cast<const float*>(acc->host_grm);
    const size_t n = static_cast<size_t>(acc->n);
    for (size_t i = 0; i < n; ++i) {
        const float* src_row = grm_src + i * n;
        for (size_t j = 0; j <= i; ++j) {
            if (!std::isfinite(src_row[j])) {
                write_err(
                    err_buf, err_cap,
                    "Ascend GRM produced non-finite value (Inf/NaN) during accumulation"
                );
                return false;
            }
        }
    }
    for (size_t i = 0; i < n; ++i) {
        const float* src_row = grm_src + i * n;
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

uint32_t jx_ascend_bed2bit_device_count(void) {
    const AscendApi& api = load_ascend_api();
    if (!api.available) return 0u;
    aclError init_rc = api.aclInit(nullptr);
    if (init_rc != ACL_SUCCESS && init_rc != ACL_ERROR_REPEAT_INITIALIZE) {
        return 0u;
    }
    uint32_t dev_count = 0u;
    if (api.rtGetDeviceCount(&dev_count) != ACL_SUCCESS) {
        return 0u;
    }
    return dev_count;
}

int jx_ascend_bed2bit_device_info(
    uint32_t idx,
    char* name_buf,
    size_t name_cap,
    uint64_t* out_free_bytes,
    uint64_t* out_total_bytes
) {
    const AscendApi& api = load_ascend_api();
    if (!api.available) return -1;
    aclError init_rc = api.aclInit(nullptr);
    if (init_rc != ACL_SUCCESS && init_rc != ACL_ERROR_REPEAT_INITIALIZE) {
        return -1;
    }
    uint32_t dev_count = 0u;
    if (api.rtGetDeviceCount(&dev_count) != ACL_SUCCESS || idx >= dev_count) {
        return -1;
    }
    uint64_t free_b = 0u;
    uint64_t total_b = 0u;
    int rc = -1;
    try {
        std::thread probe([&]() {
            aclrtContext tmp_ctx = nullptr;
            if (api.rtCreateContext(&tmp_ctx, static_cast<int32_t>(idx)) != ACL_SUCCESS || !tmp_ctx) {
                return;
            }
            if (api.rtSetCurrentContext(tmp_ctx) != ACL_SUCCESS) {
                (void)api.rtDestroyContext(tmp_ctx);
                return;
            }
            const char* name = api.rtGetSocName ? api.rtGetSocName() : nullptr;
            if (!name || !name[0]) name = "Huawei Ascend NPU";
            if (name_buf && name_cap > 0) {
                size_t n = std::min(name_cap - 1, std::strlen(name));
                std::memcpy(name_buf, name, n);
                name_buf[n] = '\0';
            }
            size_t f_mem = 0u;
            size_t t_mem = 0u;
            if (api.rtGetMemInfo(ACL_HBM_MEM, &f_mem, &t_mem) == ACL_SUCCESS && t_mem > 0u) {
                free_b = static_cast<uint64_t>(f_mem);
                total_b = static_cast<uint64_t>(t_mem);
            } else if (api.rtGetMemInfo(ACL_DDR_MEM, &f_mem, &t_mem) == ACL_SUCCESS && t_mem > 0u) {
                free_b = static_cast<uint64_t>(f_mem);
                total_b = static_cast<uint64_t>(t_mem);
            }
            (void)api.rtDestroyContext(tmp_ctx);
            rc = 0;
        });
        probe.join();
    } catch (const std::system_error&) {
        return -1;
    }
    if (out_free_bytes) *out_free_bytes = free_b;
    if (out_total_bytes) *out_total_bytes = total_b;
    return rc;
}

JxAscendBed2BitCtx* jx_ascend_bed2bit_create(char* err_buf, size_t err_cap) {
    const AscendApi& api = load_ascend_api();
    if (!api.available) {
        write_err(err_buf, err_cap, api.load_error.empty() ? "Ascend CANN runtime unavailable" : api.load_error);
        return nullptr;
    }

    aclError init_rc = api.aclInit(nullptr);
    if (init_rc != ACL_SUCCESS && init_rc != ACL_ERROR_REPEAT_INITIALIZE) {
        check_acl(init_rc, "aclInit", err_buf, err_cap);
        return nullptr;
    }

    uint32_t dev_count = 0u;
    if (!check_acl(api.rtGetDeviceCount(&dev_count), "aclrtGetDeviceCount", err_buf, err_cap) || dev_count == 0u) {
        if (dev_count == 0u) {
            write_err(err_buf, err_cap, "No Huawei Ascend NPU device detected");
        }
        return nullptr;
    }

    int32_t dev_id = 0;
    if (!parse_ascend_device_id_env(dev_count, dev_id, err_buf, err_cap)) {
        return nullptr;
    }
    if (!check_acl(api.rtSetDevice(dev_id), "aclrtSetDevice", err_buf, err_cap)) {
        return nullptr;
    }

    auto* ctx = new JxAscendBed2BitCtx();
    ctx->device_id = dev_id;
    ctx->cube_math_type = parse_cube_math_type_env();

    if (!check_acl(api.rtCreateContext(&ctx->acl_ctx, dev_id), "aclrtCreateContext", err_buf, err_cap) ||
        !check_acl(api.rtSetCurrentContext(ctx->acl_ctx), "aclrtSetCurrentContext", err_buf, err_cap) ||
        !check_acl(api.rtCreateStream(&ctx->stream), "aclrtCreateStream", err_buf, err_cap)) {
        if (ctx->stream) api.rtDestroyStream(ctx->stream);
        if (ctx->acl_ctx) api.rtDestroyContext(ctx->acl_ctx);
        api.rtResetDevice(dev_id);
        delete ctx;
        return nullptr;
    }

    if (api.rtGetSocName) {
        if (const char* soc = api.rtGetSocName(); soc && soc[0] != '\0') {
            ctx->device_name = soc;
        }
    }
    if (ctx->device_name.empty()) {
        ctx->device_name = "Huawei Ascend NPU";
    }

    uint64_t free_mem = 0u;
    uint64_t total_mem = 0u;
    if (query_live_hbm(api, ctx, free_mem, total_mem)) {
        ctx->max_working_set_bytes = free_mem;
    }
    return ctx;
}

void jx_ascend_bed2bit_destroy(JxAscendBed2BitCtx* ctx) {
    if (!ctx) return;
    const AscendApi& api = load_ascend_api();
    if (api.available && ctx->acl_ctx) {
        (void)api.rtSetCurrentContext(ctx->acl_ctx);
        if (ctx->stream) (void)api.rtSynchronizeStream(ctx->stream);
        if (ctx->buf_panel) (void)api.rtFree(ctx->buf_panel);
        if (ctx->buf_panel_fp16) (void)api.rtFree(ctx->buf_panel_fp16);
        if (ctx->buf_v) (void)api.rtFree(ctx->buf_v);
        if (ctx->buf_t) (void)api.rtFree(ctx->buf_t);
        if (ctx->buf_y) (void)api.rtFree(ctx->buf_y);
        if (ctx->buf_out) (void)api.rtFree(ctx->buf_out);
        if (ctx->buf_d_vec) (void)api.rtFree(ctx->buf_d_vec);
        if (ctx->buf_grm_out) (void)api.rtFree(ctx->buf_grm_out);
        if (ctx->buf_workspace) (void)api.rtFree(ctx->buf_workspace);
        if (ctx->host_panel) (void)api.rtFreeHost(ctx->host_panel);
        if (ctx->host_t) (void)api.rtFreeHost(ctx->host_t);
        if (ctx->host_y) (void)api.rtFreeHost(ctx->host_y);
        if (ctx->host_d) (void)api.rtFreeHost(ctx->host_d);
        if (ctx->host_grm) (void)api.rtFreeHost(ctx->host_grm);
        if (ctx->stream) (void)api.rtDestroyStream(ctx->stream);
        (void)api.rtDestroyContext(ctx->acl_ctx);
        (void)api.rtResetDevice(ctx->device_id);
    }
    delete ctx;
}

int jx_ascend_bed2bit_device_name(const JxAscendBed2BitCtx* ctx, char* out_buf, size_t out_cap) {
    if (!ctx || !out_buf || out_cap == 0) return -1;
    size_t n = std::min(out_cap - 1, ctx->device_name.size());
    std::memcpy(out_buf, ctx->device_name.data(), n);
    out_buf[n] = '\0';
    return static_cast<int>(n);
}

uint64_t jx_ascend_bed2bit_max_working_set_bytes(const JxAscendBed2BitCtx* ctx) {
    if (!ctx) return 0u;
    const AscendApi& api = load_ascend_api();
    uint64_t retained = 0u;
    {
        std::lock_guard<std::mutex> lock(ctx->staging_mu);
        retained = ctx->retained_staging_bytes_locked();
    }
    uint64_t free_mem = 0u;
    uint64_t total_mem = 0u;
    if (query_live_hbm(api, ctx, free_mem, total_mem)) {
        const uint64_t combined = (free_mem > UINT64_MAX - retained)
            ? UINT64_MAX
            : (free_mem + retained);
        return std::min<uint64_t>(combined, total_mem);
    }
    return ctx->max_working_set_bytes;
}

uint64_t jx_ascend_bed2bit_current_staging_bytes(JxAscendBed2BitCtx* ctx) {
    if (!ctx) return 0u;
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    return ctx->retained_staging_bytes_locked();
}

void jx_ascend_bed2bit_rsvd_scratch_peaks(
    JxAscendBed2BitCtx* ctx,
    uint32_t init_rows,
    uint32_t ztz_rows,
    uint32_t n,
    uint32_t k,
    uint32_t /*include_streaming_staging*/,
    uint64_t* out_init_peak,
    uint64_t* out_ztz_peak
) {
    if (out_init_peak) *out_init_peak = 0u;
    if (out_ztz_peak) *out_ztz_peak = 0u;
    if (!ctx || n == 0u || k == 0u) return;

    const uint32_t max_slab_rows = choose_panel_slab_rows(n, sizeof(float));
    const size_t v_bytes = static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(float);
    const size_t y_bytes = v_bytes;

    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    const uint64_t fixed_other = static_cast<uint64_t>(ctx->cap_panel_fp16)
        + static_cast<uint64_t>(ctx->cap_out)
        + static_cast<uint64_t>(ctx->cap_d_vec)
        + static_cast<uint64_t>(ctx->cap_grm_out)
        + static_cast<uint64_t>(ctx->cap_workspace);
    size_t cap_panel = ctx->cap_panel;
    size_t cap_v = ctx->cap_v;
    size_t cap_t = ctx->cap_t;
    size_t cap_y = ctx->cap_y;

    auto sum_caps = [&]() -> uint64_t {
        return fixed_other
            + static_cast<uint64_t>(cap_panel)
            + static_cast<uint64_t>(cap_v)
            + static_cast<uint64_t>(cap_t)
            + static_cast<uint64_t>(cap_y);
    };

    uint64_t init_peak = sum_caps();
    if (init_rows > 0u) {
        uint64_t tr1 = 0u;
        const uint32_t slab1 = std::min(init_rows, max_slab_rows);
        sim_shared_buffer_step(cap_panel, static_cast<size_t>(slab1) * static_cast<size_t>(n) * sizeof(float), tr1);
        sim_shared_buffer_step(cap_t, static_cast<size_t>(slab1) * static_cast<size_t>(k) * sizeof(float), tr1);
        sim_shared_buffer_step(cap_y, y_bytes, tr1);
        init_peak = sum_caps() + tr1;
    }

    uint64_t ztz_peak = sum_caps();
    if (ztz_rows > 0u) {
        uint64_t tr2 = 0u;
        const uint32_t slab2 = std::min(ztz_rows, max_slab_rows);
        sim_shared_buffer_step(cap_panel, static_cast<size_t>(slab2) * static_cast<size_t>(n) * sizeof(float), tr2);
        sim_shared_buffer_step(cap_v, v_bytes, tr2);
        sim_shared_buffer_step(cap_t, static_cast<size_t>(slab2) * static_cast<size_t>(k) * sizeof(float), tr2);
        sim_shared_buffer_step(cap_y, y_bytes, tr2);
        ztz_peak = sum_caps() + tr2;
    }

    if (out_init_peak) *out_init_peak = init_peak;
    if (out_ztz_peak) *out_ztz_peak = ztz_peak;
}

JxAscendRhsMatrix* jx_ascend_bed2bit_prepare_rhs(
    JxAscendBed2BitCtx* ctx,
    const float* rhs_data,
    uint32_t n,
    uint32_t k,
    uint32_t rhs_is_transposed,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !rhs_data || n == 0u || k == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to ascend prepare_rhs");
        return nullptr;
    }
    const AscendApi& api = load_ascend_api();
    if (!bind_ctx(api, ctx, err_buf, err_cap)) return nullptr;

    const size_t total_elems = static_cast<size_t>(n) * static_cast<size_t>(k);
    const size_t total_bytes = total_elems * sizeof(float);
    std::vector<float> host_buf;
    const float* src_ptr = rhs_data;
    if (rhs_is_transposed != 0u) {
        host_buf.resize(total_elems);
        for (uint32_t col = 0u; col < k; ++col) {
            const float* src_row = rhs_data + static_cast<size_t>(col) * static_cast<size_t>(n);
            for (uint32_t row = 0u; row < n; ++row) {
                host_buf[static_cast<size_t>(row) * static_cast<size_t>(k) + col] = src_row[row];
            }
        }
        src_ptr = host_buf.data();
    }

    void* d_buf = nullptr;
    if (!check_acl(api.rtMalloc(&d_buf, std::max<size_t>(total_bytes, 64u), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc RHS", err_buf, err_cap)) {
        return nullptr;
    }
    if (!check_acl(api.rtMemcpy(d_buf, total_bytes, src_ptr, total_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D RHS", err_buf, err_cap)) {
        (void)api.rtFree(d_buf);
        return nullptr;
    }

    auto* mat = new JxAscendRhsMatrix();
    mat->ctx = ctx;
    mat->buf = d_buf;
    mat->n = n;
    mat->k = k;
    return mat;
}

void jx_ascend_bed2bit_destroy_rhs(JxAscendRhsMatrix* rhs) {
    if (!rhs) return;
    const AscendApi& api = load_ascend_api();
    if (api.available && rhs->buf) {
        if (rhs->ctx && rhs->ctx->acl_ctx) (void)api.rtSetCurrentContext(rhs->ctx->acl_ctx);
        (void)api.rtFree(rhs->buf);
    }
    delete rhs;
}

JxAscendPackedMatrix* jx_ascend_bed2bit_create_packed_matrix(
    JxAscendBed2BitCtx* ctx,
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
        write_err(err_buf, err_cap, "invalid arguments to ascend create_packed_matrix");
        return nullptr;
    }
    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        write_err(err_buf, err_cap, "bytes_per_snp mismatch in ascend create_packed_matrix");
        return nullptr;
    }

    auto* mat = new JxAscendPackedMatrix();
    mat->ctx = ctx;
    mat->m_rows = m_rows;
    mat->n = n;
    mat->bytes_per_snp = bytes_per_snp;
    mat->use_row_indices = (row_indices != nullptr);
    mat->packed.assign(packed, packed + packed_bytes);
    mat->luts.assign(lut4, lut4 + static_cast<size_t>(m_rows) * 4u);
    if (row_indices) {
        mat->row_idx.assign(row_indices, row_indices + m_rows);
    }
    return mat;
}

JxAscendPackedMatrix* jx_ascend_bed2bit_create_packed_matrix_uninit(
    JxAscendBed2BitCtx* ctx,
    uint32_t bytes_per_snp,
    const float* lut4,
    uint32_t m_rows,
    uint32_t n,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || m_rows == 0u || n == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to ascend create_packed_matrix_uninit");
        return nullptr;
    }
    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        write_err(err_buf, err_cap, "bytes_per_snp mismatch in ascend create_packed_matrix_uninit");
        return nullptr;
    }

    auto* mat = new JxAscendPackedMatrix();
    mat->ctx = ctx;
    mat->m_rows = m_rows;
    mat->n = n;
    mat->bytes_per_snp = bytes_per_snp;
    mat->use_row_indices = false;
    mat->packed.resize(static_cast<size_t>(m_rows) * static_cast<size_t>(bytes_per_snp), 0u);
    mat->luts.resize(static_cast<size_t>(m_rows) * 4u, 0.0f);
    if (lut4) {
        std::memcpy(mat->luts.data(), lut4, mat->luts.size() * sizeof(float));
    }
    return mat;
}

int jx_ascend_bed2bit_packed_matrix_write_rows(
    JxAscendPackedMatrix* mat,
    uint32_t row_start,
    uint32_t row_count,
    const uint8_t* src_packed,
    size_t src_bytes,
    char* err_buf,
    size_t err_cap
) {
    if (!mat || !src_packed) {
        write_err(err_buf, err_cap, "invalid arguments to ascend write_rows");
        return -1;
    }
    if (row_count == 0u) return 0;
    if (static_cast<uint64_t>(row_start) + static_cast<uint64_t>(row_count) > static_cast<uint64_t>(mat->m_rows)) {
        write_err(err_buf, err_cap, "row range out of bounds in ascend write_rows");
        return -2;
    }
    const size_t copy_bytes = static_cast<size_t>(row_count) * static_cast<size_t>(mat->bytes_per_snp);
    if (src_bytes < copy_bytes) {
        write_err(err_buf, err_cap, "src_packed too small in ascend write_rows");
        return -3;
    }
    std::memcpy(
        mat->packed.data() + static_cast<size_t>(row_start) * static_cast<size_t>(mat->bytes_per_snp),
        src_packed,
        copy_bytes
    );
    if (mat->buf_dense_f32) {
        const AscendApi& api = load_ascend_api();
        if (mat->ctx && mat->ctx->acl_ctx) (void)api.rtSetCurrentContext(mat->ctx->acl_ctx);
        (void)api.rtFree(mat->buf_dense_f32);
        mat->buf_dense_f32 = nullptr;
    }
    mat->dense_attempted = false;
    return 0;
}

int jx_ascend_bed2bit_packed_matrix_write_luts(
    JxAscendPackedMatrix* mat,
    uint32_t row_start,
    uint32_t row_count,
    const float* src_lut4,
    size_t src_floats,
    char* err_buf,
    size_t err_cap
) {
    if (!mat || !src_lut4) {
        write_err(err_buf, err_cap, "invalid arguments to ascend write_luts");
        return -1;
    }
    if (row_count == 0u) return 0;
    if (static_cast<uint64_t>(row_start) + static_cast<uint64_t>(row_count) > static_cast<uint64_t>(mat->m_rows)) {
        write_err(err_buf, err_cap, "row range out of bounds in ascend write_luts");
        return -2;
    }
    const size_t need_floats = static_cast<size_t>(row_count) * 4u;
    if (src_floats < need_floats) {
        write_err(err_buf, err_cap, "src_lut4 too small in ascend write_luts");
        return -3;
    }
    std::memcpy(
        mat->luts.data() + static_cast<size_t>(row_start) * 4u,
        src_lut4,
        need_floats * sizeof(float)
    );
    if (mat->buf_dense_f32) {
        const AscendApi& api = load_ascend_api();
        if (mat->ctx && mat->ctx->acl_ctx) (void)api.rtSetCurrentContext(mat->ctx->acl_ctx);
        (void)api.rtFree(mat->buf_dense_f32);
        mat->buf_dense_f32 = nullptr;
    }
    mat->dense_attempted = false;
    return 0;
}

void jx_ascend_bed2bit_destroy_packed_matrix(JxAscendPackedMatrix* mat) {
    if (!mat) return;
    if (mat->buf_dense_f32) {
        const AscendApi& api = load_ascend_api();
        if (api.available) {
            if (mat->ctx && mat->ctx->acl_ctx) (void)api.rtSetCurrentContext(mat->ctx->acl_ctx);
            (void)api.rtFree(mat->buf_dense_f32);
        }
        mat->buf_dense_f32 = nullptr;
    }
    delete mat;
}

int jx_ascend_bed2bit_ztz_resident(
    JxAscendBed2BitCtx* ctx,
    const JxAscendPackedMatrix* mat,
    const float* v_rm,
    uint32_t k,
    double* out_y_f64,
    uint32_t accumulate_into_out,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !mat || !v_rm || !out_y_f64 || k == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to ascend ztz_resident");
        return -1;
    }
    const AscendApi& api = load_ascend_api();
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!bind_ctx(api, ctx, err_buf, err_cap)) return -2;

    maybe_materialize_dense_f32_locked(api, ctx, mat);
    return run_ztz_stream_slabs_locked(
        api, ctx,
        mat->packed.data(),
        mat->use_row_indices ? mat->row_idx.data() : nullptr,
        mat->luts.data(),
        mat->bytes_per_snp,
        mat->m_rows,
        mat->n,
        v_rm,
        k,
        out_y_f64,
        accumulate_into_out,
        mat->buf_dense_f32,
        err_buf,
        err_cap
    );
}

int jx_ascend_bed2bit_ztz_chunk(
    JxAscendBed2BitCtx* ctx,
    const uint8_t* packed,
    size_t /*packed_bytes*/,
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
        write_err(err_buf, err_cap, "invalid arguments to ascend ztz_chunk");
        return -1;
    }
    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        write_err(err_buf, err_cap, "bytes_per_snp mismatch in ascend ztz_chunk");
        return -3;
    }
    const AscendApi& api = load_ascend_api();
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!bind_ctx(api, ctx, err_buf, err_cap)) return -2;

    return run_ztz_stream_slabs_locked(
        api, ctx, packed, row_indices, lut4, bytes_per_snp, m_rows, n,
        v_rm, k, out_y_f64, accumulate_into_out, nullptr, err_buf, err_cap
    );
}

int jx_ascend_bed2bit_gemm_fwd(
    JxAscendBed2BitCtx* ctx,
    const uint8_t* packed,
    size_t /*packed_bytes*/,
    uint32_t bytes_per_snp,
    const uint32_t* row_indices,
    const float* lut4,
    uint32_t m_rows,
    uint32_t n,
    const JxAscendRhsMatrix* rhs,
    float* out_y,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !packed || !lut4 || !rhs || !out_y || m_rows == 0u || n == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to ascend gemm_fwd");
        return -1;
    }
    if (rhs->n != n) {
        write_err(err_buf, err_cap, "RHS sample dimension mismatch in ascend gemm_fwd");
        return -2;
    }
    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        write_err(err_buf, err_cap, "bytes_per_snp mismatch in ascend gemm_fwd");
        return -3;
    }
    const AscendApi& api = load_ascend_api();
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!bind_ctx(api, ctx, err_buf, err_cap)) return -2;

    const uint32_t slab_cap = std::min(m_rows, choose_panel_slab_rows(n, sizeof(float)));
    const size_t panel_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(n) * sizeof(float);
    const size_t out_slab_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(rhs->k) * sizeof(float);
    if (!ensure_device_buffer(api, ctx->buf_panel, ctx->cap_panel, panel_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->buf_out, ctx->cap_out, out_slab_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_panel, ctx->cap_host_panel, panel_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_y, ctx->cap_host_y, out_slab_bytes, err_buf, err_cap)) {
        return -4;
    }

    aclTensor* ten_rhs = make_2d_tensor(api, rhs->buf, n, rhs->k, ACL_FLOAT, false, n, rhs->k, 0);
    if (!ten_rhs) {
        write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for RHS in gemm_fwd");
        return -6;
    }

    int rc = 0;
    for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += slab_cap) {
        const uint32_t cur_m = std::min(slab_cap, m_rows - slab_start);
        const size_t cur_panel_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(n) * sizeof(float);
        const size_t cur_out_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(rhs->k) * sizeof(float);

        unpack_bed2bit_to_f32(
            packed, bytes_per_snp, row_indices, slab_start, cur_m, n,
            lut4, static_cast<float*>(ctx->host_panel)
        );
        if (!check_acl(
                api.rtMemcpyAsync(ctx->buf_panel, cur_panel_bytes, ctx->host_panel, cur_panel_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream),
                "H2D panel in gemm_fwd", err_buf, err_cap)) {
            rc = -5;
            break;
        }
        aclTensor* ten_z = make_2d_tensor(api, ctx->buf_panel, cur_m, n, ACL_FLOAT, false, cur_m, n, 0);
        aclTensor* ten_o = make_2d_tensor(api, ctx->buf_out, cur_m, rhs->k, ACL_FLOAT, false, cur_m, rhs->k, 0);
        if (!ten_z || !ten_o) {
            if (ten_z) api.destroyTensor(ten_z);
            if (ten_o) api.destroyTensor(ten_o);
            write_err(err_buf, err_cap, "Ascend aclCreateTensor failed in gemm_fwd");
            rc = -6;
            break;
        }
        const bool ok = run_mm_op(
                api, ctx->stream, ctx->buf_workspace, ctx->cap_workspace,
                ten_z, ten_rhs, ten_o, false, ctx->cube_math_type, err_buf, err_cap)
            && check_acl(
                api.rtMemcpyAsync(ctx->host_y, cur_out_bytes, ctx->buf_out, cur_out_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
                "D2H out in gemm_fwd", err_buf, err_cap)
            && check_acl(api.rtSynchronizeStream(ctx->stream), "sync gemm_fwd", err_buf, err_cap);
        api.destroyTensor(ten_z);
        api.destroyTensor(ten_o);
        if (!ok) {
            rc = -7;
            break;
        }
        std::memcpy(
            out_y + static_cast<size_t>(slab_start) * static_cast<size_t>(rhs->k),
            ctx->host_y,
            cur_out_bytes
        );
    }
    api.destroyTensor(ten_rhs);
    return rc;
}

int jx_ascend_bed2bit_gemm_fwd_resident_slice(
    JxAscendBed2BitCtx* ctx,
    const JxAscendPackedMatrix* mat,
    uint32_t row_start,
    uint32_t row_count,
    const JxAscendRhsMatrix* rhs,
    float* out_y,
    size_t out_y_len,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !mat || !rhs || !out_y) {
        write_err(err_buf, err_cap, "invalid arguments to ascend gemm_fwd_resident_slice");
        return -1;
    }
    if (row_count == 0u) return 0;
    if (rhs->n != mat->n) {
        write_err(err_buf, err_cap, "RHS sample dimension mismatch in ascend gemm_fwd_resident_slice");
        return -2;
    }
    if (static_cast<uint64_t>(row_start) + static_cast<uint64_t>(row_count) > static_cast<uint64_t>(mat->m_rows)) {
        write_err(err_buf, err_cap, "row range out of bounds in ascend gemm_fwd_resident_slice");
        return -2;
    }
    const size_t need_elems = static_cast<size_t>(row_count) * static_cast<size_t>(rhs->k);
    if (out_y_len < need_elems) {
        write_err(err_buf, err_cap, "out_y buffer too small in ascend gemm_fwd_resident_slice");
        return -3;
    }

    const AscendApi& api = load_ascend_api();
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!bind_ctx(api, ctx, err_buf, err_cap)) return -2;

    maybe_materialize_dense_f32_locked(api, ctx, mat);

    const uint32_t slab_cap = std::min(row_count, choose_panel_slab_rows(mat->n, sizeof(float)));
    const size_t panel_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(mat->n) * sizeof(float);
    const size_t out_slab_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(rhs->k) * sizeof(float);
    if (!ensure_device_buffer(api, ctx->buf_out, ctx->cap_out, out_slab_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_y, ctx->cap_host_y, out_slab_bytes, err_buf, err_cap)) {
        return -4;
    }
    if (!mat->buf_dense_f32) {
        if (!ensure_device_buffer(api, ctx->buf_panel, ctx->cap_panel, panel_bytes, err_buf, err_cap) ||
            !ensure_pinned_host_buffer(api, ctx->host_panel, ctx->cap_host_panel, panel_bytes, err_buf, err_cap)) {
            return -4;
        }
    }

    aclTensor* ten_rhs = make_2d_tensor(api, rhs->buf, mat->n, rhs->k, ACL_FLOAT, false, mat->n, rhs->k, 0);
    if (!ten_rhs) {
        write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for RHS in gemm_fwd_resident_slice");
        return -6;
    }

    int rc = 0;
    const uint32_t* ridx = mat->use_row_indices ? mat->row_idx.data() : nullptr;
    for (uint32_t s = 0u; s < row_count; s += slab_cap) {
        const uint32_t cur_m = std::min(slab_cap, row_count - s);
        const size_t cur_panel_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(mat->n) * sizeof(float);
        const size_t cur_out_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(rhs->k) * sizeof(float);

        aclTensor* ten_z = nullptr;
        if (mat->buf_dense_f32) {
            const int64_t offset = static_cast<int64_t>(row_start + s) * static_cast<int64_t>(mat->n);
            ten_z = make_2d_tensor(api, mat->buf_dense_f32, cur_m, mat->n, ACL_FLOAT, false, mat->m_rows, mat->n, offset);
        } else {
            unpack_bed2bit_to_f32(
                mat->packed.data(), mat->bytes_per_snp, ridx, row_start + s, cur_m, mat->n,
                mat->luts.data(), static_cast<float*>(ctx->host_panel)
            );
            if (!check_acl(
                    api.rtMemcpyAsync(ctx->buf_panel, cur_panel_bytes, ctx->host_panel, cur_panel_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream),
                    "H2D panel in gemm_fwd_resident_slice", err_buf, err_cap)) {
                rc = -5;
                break;
            }
            ten_z = make_2d_tensor(api, ctx->buf_panel, cur_m, mat->n, ACL_FLOAT, false, cur_m, mat->n, 0);
        }
        aclTensor* ten_o = make_2d_tensor(api, ctx->buf_out, cur_m, rhs->k, ACL_FLOAT, false, cur_m, rhs->k, 0);
        if (!ten_z || !ten_o) {
            if (ten_z) api.destroyTensor(ten_z);
            if (ten_o) api.destroyTensor(ten_o);
            write_err(err_buf, err_cap, "Ascend aclCreateTensor failed in gemm_fwd_resident_slice");
            rc = -6;
            break;
        }
        const bool ok = run_mm_op(
                api, ctx->stream, ctx->buf_workspace, ctx->cap_workspace,
                ten_z, ten_rhs, ten_o, false, ctx->cube_math_type, err_buf, err_cap)
            && check_acl(
                api.rtMemcpyAsync(ctx->host_y, cur_out_bytes, ctx->buf_out, cur_out_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
                "D2H out in gemm_fwd_resident_slice", err_buf, err_cap)
            && check_acl(api.rtSynchronizeStream(ctx->stream), "sync gemm_fwd_resident_slice", err_buf, err_cap);
        api.destroyTensor(ten_z);
        api.destroyTensor(ten_o);
        if (!ok) {
            rc = -7;
            break;
        }
        std::memcpy(
            out_y + static_cast<size_t>(s) * static_cast<size_t>(rhs->k),
            ctx->host_y,
            cur_out_bytes
        );
    }
    api.destroyTensor(ten_rhs);
    return rc;
}

int jx_ascend_bed2bit_fvlmm_fused_stats(
    JxAscendBed2BitCtx* ctx,
    const uint8_t* packed,
    size_t /*packed_bytes*/,
    uint32_t bytes_per_snp,
    const uint32_t* row_indices,
    const float* lut4,
    uint32_t m_rows,
    uint32_t n,
    const JxAscendRhsMatrix* rhs_u_sqrtw,
    const JxAscendRhsMatrix* rhs_proj,
    double* out_d_f64,
    float* out_proj_f32,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !packed || !lut4 || !rhs_u_sqrtw || !rhs_proj || !out_d_f64 || !out_proj_f32 ||
        m_rows == 0u || n == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to ascend fvlmm_fused_stats");
        return -1;
    }
    if (rhs_u_sqrtw->n != n || rhs_proj->n != n) {
        write_err(err_buf, err_cap, "RHS dimension mismatch in ascend fvlmm_fused_stats");
        return -2;
    }
    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        write_err(err_buf, err_cap, "bytes_per_snp mismatch in ascend fvlmm_fused_stats");
        return -3;
    }
    const AscendApi& api = load_ascend_api();
    if (!api.has_fvlmm_ops) {
        write_err(err_buf, err_cap, "Ascend aclnnMul/aclnnReduceSum unavailable");
        return -3;
    }

    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!bind_ctx(api, ctx, err_buf, err_cap)) return -2;

    const uint32_t slab_cap = std::min(
        m_rows,
        choose_panel_slab_rows(std::max(n, rhs_u_sqrtw->k), sizeof(float))
    );
    const size_t panel_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(n) * sizeof(float);
    const size_t t_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(rhs_u_sqrtw->k) * sizeof(float);
    const size_t d_bytes = static_cast<size_t>(slab_cap) * sizeof(float);
    const size_t proj_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(rhs_proj->k) * sizeof(float);

    if (!ensure_device_buffer(api, ctx->buf_panel, ctx->cap_panel, panel_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->buf_t, ctx->cap_t, t_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->buf_out, ctx->cap_out, t_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->buf_d_vec, ctx->cap_d_vec, d_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->buf_y, ctx->cap_y, proj_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_panel, ctx->cap_host_panel, panel_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_d, ctx->cap_host_d, d_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_y, ctx->cap_host_y, proj_bytes, err_buf, err_cap)) {
        return -4;
    }

    for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += slab_cap) {
        const uint32_t cur_m = std::min(slab_cap, m_rows - slab_start);
        const size_t cur_panel_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(n) * sizeof(float);
        const size_t cur_d_bytes = static_cast<size_t>(cur_m) * sizeof(float);
        const size_t cur_proj_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(rhs_proj->k) * sizeof(float);

        unpack_bed2bit_to_f32(
            packed, bytes_per_snp, row_indices, slab_start, cur_m, n,
            lut4, static_cast<float*>(ctx->host_panel)
        );
        if (!check_acl(
                api.rtMemcpyAsync(ctx->buf_panel, cur_panel_bytes, ctx->host_panel, cur_panel_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream),
                "H2D panel in fvlmm", err_buf, err_cap)) {
            return -5;
        }
        if (!run_fvlmm_slab_on_stream(
                api, ctx->stream, ctx->cube_math_type, ctx->buf_workspace, ctx->cap_workspace,
                ctx->buf_panel, ctx->buf_t, ctx->buf_out, ctx->buf_d_vec, ctx->buf_y,
                cur_m, n, rhs_u_sqrtw, rhs_proj, err_buf, err_cap)) {
            return -7;
        }
        if (!check_acl(
                api.rtMemcpyAsync(ctx->host_d, cur_d_bytes, ctx->buf_d_vec, cur_d_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
                "D2H d in fvlmm", err_buf, err_cap) ||
            !check_acl(
                api.rtMemcpyAsync(ctx->host_y, cur_proj_bytes, ctx->buf_y, cur_proj_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
                "D2H proj in fvlmm", err_buf, err_cap) ||
            !check_acl(api.rtSynchronizeStream(ctx->stream), "sync fvlmm", err_buf, err_cap)) {
            return -8;
        }

        const float* d_src = static_cast<const float*>(ctx->host_d);
        for (uint32_t r = 0u; r < cur_m; ++r) {
            out_d_f64[slab_start + r] = static_cast<double>(d_src[r]);
        }
        std::memcpy(
            out_proj_f32 + static_cast<size_t>(slab_start) * static_cast<size_t>(rhs_proj->k),
            ctx->host_y,
            cur_proj_bytes
        );
    }
    return 0;
}

JxAscendFvlmmAsync* jx_ascend_bed2bit_fvlmm_async_create(void) {
    const AscendApi& api = load_ascend_api();
    if (!api.available || !api.has_fvlmm_ops) return nullptr;
    auto* st = new JxAscendFvlmmAsync();
    // Streams are created lazily on first submit once ctx->acl_ctx is bound.
    return st;
}

void jx_ascend_bed2bit_fvlmm_async_destroy(JxAscendFvlmmAsync* st) {
    if (!st) return;
    const AscendApi& api = load_ascend_api();
    if (api.available && st->ctx && st->ctx->acl_ctx) {
        (void)api.rtSetCurrentContext(st->ctx->acl_ctx);
        for (int i = 0; i < 2; ++i) {
            JxAscendFvlmmAsyncSlot& slot = st->slots[i];
            if (slot.stream) {
                (void)api.rtSynchronizeStream(slot.stream);
                (void)api.rtDestroyStream(slot.stream);
            }
            if (slot.buf_panel) (void)api.rtFree(slot.buf_panel);
            if (slot.buf_t) (void)api.rtFree(slot.buf_t);
            if (slot.buf_t_sq) (void)api.rtFree(slot.buf_t_sq);
            if (slot.buf_d) (void)api.rtFree(slot.buf_d);
            if (slot.buf_proj) (void)api.rtFree(slot.buf_proj);
            if (slot.buf_ws) (void)api.rtFree(slot.buf_ws);
            if (slot.host_panel) (void)api.rtFreeHost(slot.host_panel);
            if (slot.host_d) (void)api.rtFreeHost(slot.host_d);
            if (slot.host_proj) (void)api.rtFreeHost(slot.host_proj);
        }
    }
    delete st;
}

int jx_ascend_bed2bit_fvlmm_async_submit(
    JxAscendBed2BitCtx* ctx,
    JxAscendFvlmmAsync* st,
    uint32_t slot_idx,
    const uint8_t* packed,
    size_t /*packed_bytes*/,
    uint32_t bytes_per_snp,
    const uint32_t* row_indices,
    const float* lut4,
    uint32_t m_rows,
    uint32_t n,
    const JxAscendRhsMatrix* rhs_u_sqrtw,
    const JxAscendRhsMatrix* rhs_proj,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !st || !packed || !lut4 || !rhs_u_sqrtw || !rhs_proj || m_rows == 0u || n == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to ascend fvlmm_async_submit");
        return -1;
    }
    if (rhs_u_sqrtw->n != n || rhs_proj->n != n) {
        write_err(err_buf, err_cap, "RHS dimension mismatch in ascend fvlmm_async_submit");
        return -2;
    }
    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        write_err(err_buf, err_cap, "bytes_per_snp mismatch in ascend fvlmm_async_submit");
        return -3;
    }
    const AscendApi& api = load_ascend_api();
    if (!api.has_fvlmm_ops) {
        write_err(err_buf, err_cap, "Ascend aclnnMul/aclnnReduceSum unavailable");
        return -3;
    }
    if (!bind_ctx(api, ctx, err_buf, err_cap)) return -2;

    st->ctx = ctx;
    JxAscendFvlmmAsyncSlot& slot = st->slots[slot_idx & 1u];
    if (!slot.stream) {
        if (!check_acl(api.rtCreateStream(&slot.stream), "aclrtCreateStream async slot", err_buf, err_cap)) {
            return -4;
        }
    }
    if (slot.in_flight) {
        (void)api.rtSynchronizeStream(slot.stream);
        slot.in_flight = false;
    }

    const size_t panel_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(n) * sizeof(float);
    const size_t t_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(rhs_u_sqrtw->k) * sizeof(float);
    const size_t d_bytes = static_cast<size_t>(m_rows) * sizeof(float);
    const size_t proj_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(rhs_proj->k) * sizeof(float);

    if (!ensure_device_buffer(api, slot.buf_panel, slot.cap_panel, panel_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, slot.buf_t, slot.cap_t, t_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, slot.buf_t_sq, slot.cap_t_sq, t_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, slot.buf_d, slot.cap_d, d_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, slot.buf_proj, slot.cap_proj, proj_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, slot.host_panel, slot.cap_host_panel, panel_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, slot.host_d, slot.cap_host_d, d_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, slot.host_proj, slot.cap_host_proj, proj_bytes, err_buf, err_cap)) {
        return -4;
    }

    unpack_bed2bit_to_f32(
        packed, bytes_per_snp, row_indices, 0u, m_rows, n,
        lut4, static_cast<float*>(slot.host_panel)
    );
    if (!check_acl(
            api.rtMemcpyAsync(slot.buf_panel, panel_bytes, slot.host_panel, panel_bytes, ACL_MEMCPY_HOST_TO_DEVICE, slot.stream),
            "H2D panel async", err_buf, err_cap)) {
        return -5;
    }
    if (!run_fvlmm_slab_on_stream(
            api, slot.stream, ctx->cube_math_type, slot.buf_ws, slot.cap_ws,
            slot.buf_panel, slot.buf_t, slot.buf_t_sq, slot.buf_d, slot.buf_proj,
            m_rows, n, rhs_u_sqrtw, rhs_proj, err_buf, err_cap)) {
        return -7;
    }
    if (!check_acl(
            api.rtMemcpyAsync(slot.host_d, d_bytes, slot.buf_d, d_bytes, ACL_MEMCPY_DEVICE_TO_HOST, slot.stream),
            "D2H d async", err_buf, err_cap) ||
        !check_acl(
            api.rtMemcpyAsync(slot.host_proj, proj_bytes, slot.buf_proj, proj_bytes, ACL_MEMCPY_DEVICE_TO_HOST, slot.stream),
            "D2H proj async", err_buf, err_cap)) {
        return -8;
    }

    slot.in_flight = true;
    slot.m_rows = m_rows;
    slot.proj_k = rhs_proj->k;
    return 0;
}

int jx_ascend_bed2bit_fvlmm_async_wait(
    JxAscendFvlmmAsync* st,
    uint32_t slot_idx,
    double* out_d_f64,
    size_t out_d_len,
    float* out_proj_f32,
    size_t out_proj_len,
    char* err_buf,
    size_t err_cap
) {
    if (!st || !out_d_f64 || !out_proj_f32) {
        write_err(err_buf, err_cap, "invalid arguments to ascend fvlmm_async_wait");
        return -1;
    }
    JxAscendFvlmmAsyncSlot& slot = st->slots[slot_idx & 1u];
    if (!slot.in_flight || !slot.stream) {
        write_err(err_buf, err_cap, "no in-flight Ascend stream work in slot");
        return -2;
    }
    slot.in_flight = false;

    const AscendApi& api = load_ascend_api();
    if (st->ctx && !bind_ctx(api, st->ctx, err_buf, err_cap)) return -2;
    if (!check_acl(api.rtSynchronizeStream(slot.stream), "sync fvlmm_async_wait", err_buf, err_cap)) {
        return -7;
    }

    const uint32_t m_rows = slot.m_rows;
    const size_t need_proj = static_cast<size_t>(m_rows) * static_cast<size_t>(slot.proj_k);
    if (out_d_len < static_cast<size_t>(m_rows) || out_proj_len < need_proj) {
        write_err(err_buf, err_cap, "ascend fvlmm_async_wait output buffer too small");
        return -3;
    }

    const float* d_src = static_cast<const float*>(slot.host_d);
    for (uint32_t r = 0u; r < m_rows; ++r) {
        out_d_f64[r] = static_cast<double>(d_src[r]);
    }
    std::memcpy(out_proj_f32, slot.host_proj, need_proj * sizeof(float));
    return 0;
}

int jx_ascend_bed2bit_grm_can_hold(const JxAscendBed2BitCtx* ctx, uint32_t n) {
    const AscendApi& api = load_ascend_api();
    return grm_f32_fits_ascend_budget(api, ctx, n, nullptr) ? 1 : 0;
}

int jx_ascend_bed2bit_grm_syrk_chunk(
    JxAscendBed2BitCtx* ctx,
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
        write_err(err_buf, err_cap, "Null argument to ascend grm_syrk_chunk");
        return -1;
    }
    if (m_rows == 0u || n == 0u || bytes_per_snp == 0u) return 0;

    const size_t need_packed = static_cast<size_t>(m_rows) * static_cast<size_t>(bytes_per_snp);
    const size_t need_out = static_cast<size_t>(n) * static_cast<size_t>(n);
    if (packed_len < need_packed || out_grm_len < need_out) {
        write_err(err_buf, err_cap, "Buffer length too small in ascend grm_syrk_chunk");
        return -2;
    }

    const AscendApi& api = load_ascend_api();
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!bind_ctx(api, ctx, err_buf, err_cap)) return -2;

    size_t grm_bytes = 0u;
    if (!grm_f32_fits_ascend_budget(api, ctx, n, &grm_bytes)) {
        write_err(err_buf, err_cap, "GRM f32 matrix exceeds Ascend HBM budget");
        return -4;
    }

    const uint32_t slab_cap = std::min(m_rows, choose_panel_slab_rows(n, sizeof(float)));
    const size_t panel_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(n) * sizeof(float);
    if (!ensure_device_buffer(api, ctx->buf_panel, ctx->cap_panel, panel_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->buf_grm_out, ctx->cap_grm_out, grm_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_panel, ctx->cap_host_panel, panel_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_grm, ctx->cap_host_grm, grm_bytes, err_buf, err_cap)) {
        return -5;
    }

    aclTensor* ten_g = make_2d_tensor(api, ctx->buf_grm_out, n, n, ACL_FLOAT, false, n, n, 0);
    if (!ten_g) {
        write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for GRM");
        return -6;
    }

    int rc = 0;
    for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += slab_cap) {
        const uint32_t cur_m = std::min(slab_cap, m_rows - slab_start);
        const size_t cur_panel_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(n) * sizeof(float);

        unpack_bed2bit_to_f32(
            packed_ptr, bytes_per_snp, nullptr, slab_start, cur_m, n,
            lut4_ptr, static_cast<float*>(ctx->host_panel)
        );
        if (!check_acl(
                api.rtMemcpyAsync(ctx->buf_panel, cur_panel_bytes, ctx->host_panel, cur_panel_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream),
                "H2D panel in grm_syrk_chunk", err_buf, err_cap)) {
            rc = -6;
            break;
        }
        aclTensor* ten_z = make_2d_tensor(api, ctx->buf_panel, cur_m, n, ACL_FLOAT, false, cur_m, n, 0);
        aclTensor* ten_zt = make_2d_tensor(api, ctx->buf_panel, cur_m, n, ACL_FLOAT, true, cur_m, n, 0);
        if (!ten_z || !ten_zt) {
            if (ten_z) api.destroyTensor(ten_z);
            if (ten_zt) api.destroyTensor(ten_zt);
            write_err(err_buf, err_cap, "Ascend aclCreateTensor failed in grm_syrk_chunk");
            rc = -7;
            break;
        }
        const bool ok = run_mm_op(
                api, ctx->stream, ctx->buf_workspace, ctx->cap_workspace,
                ten_zt, ten_z, ten_g, slab_start > 0u, ctx->cube_math_type, err_buf, err_cap)
            && check_acl(api.rtSynchronizeStream(ctx->stream), "sync slab in grm_syrk_chunk", err_buf, err_cap);
        api.destroyTensor(ten_z);
        api.destroyTensor(ten_zt);
        if (!ok) {
            rc = -8;
            break;
        }
    }
    api.destroyTensor(ten_g);
    if (rc != 0) return rc;

    if (!check_acl(
            api.rtMemcpyAsync(ctx->host_grm, grm_bytes, ctx->buf_grm_out, grm_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
            "D2H grm", err_buf, err_cap) ||
        !check_acl(api.rtSynchronizeStream(ctx->stream), "sync grm", err_buf, err_cap)) {
        return -10;
    }

    const float* grm_src = static_cast<const float*>(ctx->host_grm);
    for (size_t i = 0; i < need_out; ++i) {
        if (!std::isfinite(grm_src[i])) {
            write_err(err_buf, err_cap, "Ascend grm_syrk_chunk produced non-finite value (Inf/NaN)");
            return -11;
        }
    }
    for (size_t i = 0; i < need_out; ++i) {
        out_grm_f64[i] += static_cast<double>(grm_src[i]);
    }
    return 0;
}

JxAscendGrmAccum* jx_ascend_bed2bit_grm_accum_create(
    JxAscendBed2BitCtx* ctx,
    uint32_t n,
    uint32_t max_chunk_rows,
    uint32_t bytes_per_snp,
    uint32_t use_fp16,
    uint32_t flush_every,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || n == 0u || max_chunk_rows == 0u || bytes_per_snp == 0u) {
        write_err(err_buf, err_cap, "Invalid arguments to ascend grm_accum_create");
        return nullptr;
    }
    const AscendApi& api = load_ascend_api();
    if (!bind_ctx(api, ctx, err_buf, err_cap)) return nullptr;

    size_t grm_bytes = 0u;
    if (!grm_f32_fits_ascend_budget(api, ctx, n, &grm_bytes)) {
        write_err(err_buf, err_cap, "GRM f32 matrix exceeds Ascend HBM budget");
        return nullptr;
    }

    const bool fp16 = (use_fp16 != 0u) && api.has_cast;
    const uint32_t slab_rows_cap = std::min(max_chunk_rows, choose_panel_slab_rows(n, sizeof(float)));
    const size_t panel_f32_bytes = static_cast<size_t>(slab_rows_cap) * static_cast<size_t>(n) * sizeof(float);
    const size_t panel_f16_bytes = static_cast<size_t>(slab_rows_cap) * static_cast<size_t>(n) * sizeof(uint16_t);
    // Allocate host_panel large enough for f32 fallback when a slab has LUT values outside FP16 range.
    const size_t host_panel_bytes = panel_f32_bytes;

    void* d_panel = nullptr;
    void* d_panel_fp16 = nullptr;
    void* d_grm_out = nullptr;
    void* h_panel = nullptr;
    void* h_grm = nullptr;

    bool ok = check_acl(api.rtMalloc(&d_panel, std::max<size_t>(panel_f32_bytes, 64u), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc grm panel", err_buf, err_cap)
        && check_acl(api.rtMalloc(&d_grm_out, std::max<size_t>(grm_bytes, 64u), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc grm out", err_buf, err_cap)
        && check_acl(api.rtMallocHost(&h_panel, std::max<size_t>(host_panel_bytes, 64u)), "aclrtMallocHost grm panel", err_buf, err_cap)
        && check_acl(api.rtMallocHost(&h_grm, std::max<size_t>(grm_bytes, 64u)), "aclrtMallocHost grm out", err_buf, err_cap);
    if (ok && fp16) {
        ok = check_acl(api.rtMalloc(&d_panel_fp16, std::max<size_t>(panel_f16_bytes, 64u), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc grm panel_fp16", err_buf, err_cap);
    }
    if (!ok) {
        if (d_panel) (void)api.rtFree(d_panel);
        if (d_panel_fp16) (void)api.rtFree(d_panel_fp16);
        if (d_grm_out) (void)api.rtFree(d_grm_out);
        if (h_panel) (void)api.rtFreeHost(h_panel);
        if (h_grm) (void)api.rtFreeHost(h_grm);
        return nullptr;
    }

    auto* acc = new JxAscendGrmAccum();
    acc->ctx = ctx;
    acc->n = n;
    acc->bytes_per_snp = bytes_per_snp;
    acc->max_chunk_rows = max_chunk_rows;
    acc->slab_rows_cap = slab_rows_cap;
    acc->flush_every = std::max<uint32_t>(1u, flush_every);
    acc->chunks_in_gpu = 0u;
    acc->use_fp16 = fp16;
    acc->grm_bytes = grm_bytes;
    acc->buf_panel = d_panel;
    acc->buf_panel_fp16 = d_panel_fp16;
    acc->buf_grm_out = d_grm_out;
    acc->host_panel = h_panel;
    acc->host_grm = h_grm;
    return acc;
}

void jx_ascend_bed2bit_grm_accum_destroy(JxAscendGrmAccum* acc) {
    if (!acc) return;
    const AscendApi& api = load_ascend_api();
    if (api.available) {
        if (acc->ctx && acc->ctx->acl_ctx) (void)api.rtSetCurrentContext(acc->ctx->acl_ctx);
        if (acc->buf_panel) (void)api.rtFree(acc->buf_panel);
        if (acc->buf_panel_fp16) (void)api.rtFree(acc->buf_panel_fp16);
        if (acc->buf_grm_out) (void)api.rtFree(acc->buf_grm_out);
        if (acc->host_panel) (void)api.rtFreeHost(acc->host_panel);
        if (acc->host_grm) (void)api.rtFreeHost(acc->host_grm);
    }
    delete acc;
}

int jx_ascend_bed2bit_grm_accum_push(
    JxAscendGrmAccum* acc,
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
        write_err(err_buf, err_cap, "Null argument to ascend grm_accum_push");
        return -1;
    }
    if (m_rows == 0u) return 0;
    if (m_rows > acc->max_chunk_rows) {
        write_err(err_buf, err_cap, "m_rows exceeds max_chunk_rows in ascend grm_accum_push");
        return -2;
    }
    const size_t need_packed = static_cast<size_t>(m_rows) * static_cast<size_t>(acc->bytes_per_snp);
    const size_t need_out = static_cast<size_t>(acc->n) * static_cast<size_t>(acc->n);
    if (packed_len < need_packed || out_grm_len < need_out) {
        write_err(err_buf, err_cap, "Buffer length too small in ascend grm_accum_push");
        return -3;
    }

    const AscendApi& api = load_ascend_api();
    std::lock_guard<std::mutex> lock(acc->ctx->staging_mu);
    if (!bind_ctx(api, acc->ctx, err_buf, err_cap)) return -2;

    aclTensor* ten_g = make_2d_tensor(api, acc->buf_grm_out, acc->n, acc->n, ACL_FLOAT, false, acc->n, acc->n, 0);
    if (!ten_g) {
        write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for GRM accum");
        return -5;
    }

    // Use HF32 (FP32 exponent range ~3.4e38, 10-bit mantissa) instead of USE_FP16 (which
    // overflows to Inf above 65,504 on Ascend 910B when accumulating GRM diagonals).
    const int8_t math_type = acc->use_fp16 ? CUBE_MATH_USE_HF32 : acc->ctx->cube_math_type;
    int rc = 0;
    for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += acc->slab_rows_cap) {
        const uint32_t cur_m = std::min(acc->slab_rows_cap, m_rows - slab_start);
        const bool accumulate = (acc->chunks_in_gpu > 0u) || (slab_start > 0u);
        bool slab_fp16_xfer = acc->use_fp16;
        if (slab_fp16_xfer) {
            const float* slab_luts = lut4_ptr + static_cast<size_t>(slab_start) * 4u;
            const size_t lut_count = static_cast<size_t>(cur_m) * 4u;
            for (size_t i = 0; i < lut_count; ++i) {
                if (!std::isfinite(slab_luts[i]) || std::fabs(slab_luts[i]) > 60000.0f) {
                    slab_fp16_xfer = false;
                    break;
                }
            }
        }

        if (slab_fp16_xfer) {
            const size_t cur_f16_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(acc->n) * sizeof(uint16_t);
            unpack_bed2bit_to_f16(
                packed_ptr, acc->bytes_per_snp, nullptr, slab_start, cur_m, acc->n,
                lut4_ptr, static_cast<uint16_t*>(acc->host_panel)
            );
            if (!check_acl(
                    api.rtMemcpyAsync(acc->buf_panel_fp16, cur_f16_bytes, acc->host_panel, cur_f16_bytes, ACL_MEMCPY_HOST_TO_DEVICE, acc->ctx->stream),
                    "H2D panel_fp16 in grm_accum", err_buf, err_cap)) {
                rc = -5;
                break;
            }
            aclTensor* ten_h = make_2d_tensor(api, acc->buf_panel_fp16, cur_m, acc->n, ACL_FLOAT16, false, cur_m, acc->n, 0);
            aclTensor* ten_f = make_2d_tensor(api, acc->buf_panel, cur_m, acc->n, ACL_FLOAT, false, cur_m, acc->n, 0);
            if (!ten_h || !ten_f) {
                if (ten_h) api.destroyTensor(ten_h);
                if (ten_f) api.destroyTensor(ten_f);
                write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for FP16 cast in grm_accum");
                rc = -6;
                break;
            }
            uint64_t ws_size = 0u;
            aclOpExecutor* exec = nullptr;
            aclnnStatus st = api.castGetWs(ten_h, ACL_FLOAT, ten_f, &ws_size, &exec);
            bool ok_cast = check_acl(st, "aclnnCastGetWorkspaceSize", err_buf, err_cap);
            if (ok_cast && ws_size > 0u) {
                ok_cast = ensure_device_buffer(api, acc->ctx->buf_workspace, acc->ctx->cap_workspace, static_cast<size_t>(ws_size), err_buf, err_cap);
            }
            if (ok_cast) {
                st = api.castRun(ws_size > 0u ? acc->ctx->buf_workspace : nullptr, ws_size, exec, acc->ctx->stream);
                ok_cast = check_acl(st, "aclnnCast", err_buf, err_cap);
            }
            api.destroyTensor(ten_h);
            api.destroyTensor(ten_f);
            if (!ok_cast) {
                rc = -6;
                break;
            }
        } else {
            const size_t cur_f32_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(acc->n) * sizeof(float);
            unpack_bed2bit_to_f32(
                packed_ptr, acc->bytes_per_snp, nullptr, slab_start, cur_m, acc->n,
                lut4_ptr, static_cast<float*>(acc->host_panel)
            );
            if (!check_acl(
                    api.rtMemcpyAsync(acc->buf_panel, cur_f32_bytes, acc->host_panel, cur_f32_bytes, ACL_MEMCPY_HOST_TO_DEVICE, acc->ctx->stream),
                    "H2D panel_f32 in grm_accum", err_buf, err_cap)) {
                rc = -5;
                break;
            }
        }

        aclTensor* ten_z = make_2d_tensor(api, acc->buf_panel, cur_m, acc->n, ACL_FLOAT, false, cur_m, acc->n, 0);
        aclTensor* ten_zt = make_2d_tensor(api, acc->buf_panel, cur_m, acc->n, ACL_FLOAT, true, cur_m, acc->n, 0);
        if (!ten_z || !ten_zt) {
            if (ten_z) api.destroyTensor(ten_z);
            if (ten_zt) api.destroyTensor(ten_zt);
            write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for Z in grm_accum");
            rc = -6;
            break;
        }
        const bool ok = run_mm_op(
                api, acc->ctx->stream, acc->ctx->buf_workspace, acc->ctx->cap_workspace,
                ten_zt, ten_z, ten_g, accumulate, math_type, err_buf, err_cap)
            && check_acl(api.rtSynchronizeStream(acc->ctx->stream), "sync slab in grm_accum", err_buf, err_cap);
        api.destroyTensor(ten_z);
        api.destroyTensor(ten_zt);
        if (!ok) {
            rc = -7;
            break;
        }
    }

    api.destroyTensor(ten_g);
    if (rc != 0) return rc;

    acc->chunks_in_gpu += 1u;
    if (acc->chunks_in_gpu >= acc->flush_every) {
        if (!grm_accum_flush_lower_triangle(api, acc, out_grm_f64, err_buf, err_cap)) {
            return -9;
        }
        acc->chunks_in_gpu = 0u;
    }
    return 0;
}

int jx_ascend_bed2bit_grm_accum_finish(
    JxAscendGrmAccum* acc,
    double* out_grm_f64,
    size_t out_grm_len,
    char* err_buf,
    size_t err_cap
) {
    if (!acc || !out_grm_f64) {
        write_err(err_buf, err_cap, "Null argument to ascend grm_accum_finish");
        return -1;
    }
    const size_t need_out = static_cast<size_t>(acc->n) * static_cast<size_t>(acc->n);
    if (out_grm_len < need_out) {
        write_err(err_buf, err_cap, "out_grm_f64 buffer too small in ascend grm_accum_finish");
        return -2;
    }
    if (acc->chunks_in_gpu > 0u) {
        const AscendApi& api = load_ascend_api();
        std::lock_guard<std::mutex> lock(acc->ctx->staging_mu);
        if (!bind_ctx(api, acc->ctx, err_buf, err_cap)) return -2;
        if (!grm_accum_flush_lower_triangle(api, acc, out_grm_f64, err_buf, err_cap)) {
            return -3;
        }
        acc->chunks_in_gpu = 0u;
    }
    return 0;
}

int jx_ascend_bed2bit_gemm_adj_resident_slice(
    JxAscendBed2BitCtx* ctx,
    const JxAscendPackedMatrix* mat,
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
        write_err(err_buf, err_cap, "Null argument to ascend gemm_adj_resident_slice");
        return -1;
    }
    if (row_count == 0u || k == 0u) return 0;
    if (static_cast<uint64_t>(row_start) + static_cast<uint64_t>(row_count) > static_cast<uint64_t>(mat->m_rows)) {
        write_err(err_buf, err_cap, "row range out of bounds in ascend gemm_adj_resident_slice");
        return -2;
    }
    const size_t need_t = static_cast<size_t>(row_count) * static_cast<size_t>(k);
    const size_t need_y = static_cast<size_t>(mat->n) * static_cast<size_t>(k);
    if (t_len < need_t || out_y_len < need_y) {
        write_err(err_buf, err_cap, "Buffer too small in ascend gemm_adj_resident_slice");
        return -3;
    }

    const AscendApi& api = load_ascend_api();
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!bind_ctx(api, ctx, err_buf, err_cap)) return -2;

    maybe_materialize_dense_f32_locked(api, ctx, mat);
    return run_gemm_adj_slabs_locked(
        api, ctx,
        mat->packed.data(),
        mat->use_row_indices ? mat->row_idx.data() : nullptr,
        mat->luts.data(),
        row_start,
        mat->bytes_per_snp,
        row_count,
        mat->n,
        t_rm,
        k,
        out_y_f64,
        accumulate_into_out,
        mat->buf_dense_f32,
        mat->m_rows,
        err_buf,
        err_cap
    );
}

int jx_ascend_bed2bit_gemm_adj_chunk(
    JxAscendBed2BitCtx* ctx,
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
        write_err(err_buf, err_cap, "Null argument to ascend gemm_adj_chunk");
        return -1;
    }
    if (m_rows == 0u || n == 0u || k == 0u || bytes_per_snp == 0u) return 0;

    const uint32_t expected_bps = (n + 3u) / 4u;
    if (bytes_per_snp != expected_bps) {
        write_err(err_buf, err_cap, "bytes_per_snp mismatch in ascend gemm_adj_chunk");
        return -3;
    }
    if (!row_indices_u32) {
        const uint64_t need_packed_u64 =
            static_cast<uint64_t>(m_rows) * static_cast<uint64_t>(bytes_per_snp);
        if (static_cast<uint64_t>(packed_len) < need_packed_u64) {
            write_err(err_buf, err_cap, "packed_len too small in ascend gemm_adj_chunk");
            return -2;
        }
    } else {
        const size_t total_rows = packed_len / static_cast<size_t>(bytes_per_snp);
        for (uint32_t i = 0u; i < m_rows; ++i) {
            if (static_cast<size_t>(row_indices_u32[i]) >= total_rows) {
                write_err(err_buf, err_cap, "row_indices_u32 out of bounds in ascend gemm_adj_chunk");
                return -2;
            }
        }
    }
    const size_t need_t = static_cast<size_t>(m_rows) * static_cast<size_t>(k);
    const size_t need_y = static_cast<size_t>(n) * static_cast<size_t>(k);
    if (t_len < need_t || out_y_len < need_y) {
        write_err(err_buf, err_cap, "Buffer too small in ascend gemm_adj_chunk");
        return -2;
    }

    const AscendApi& api = load_ascend_api();
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!bind_ctx(api, ctx, err_buf, err_cap)) return -2;

    return run_gemm_adj_slabs_locked(
        api, ctx, packed_ptr, row_indices_u32, lut4_ptr, 0u,
        bytes_per_snp, m_rows, n, t_rm, k, out_y_f64, accumulate_into_out,
        nullptr, 0u, err_buf, err_cap
    );
}

} // extern "C"

#endif // __linux__
