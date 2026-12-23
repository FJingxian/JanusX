#ifdef __linux__

#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdarg>
#include <cstdlib>
#include <cstring>

extern char** environ;
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

// =============================================================================
// Minimal AscendCL & aclnn C ABI declarations (loaded dynamically via dlopen)
// =============================================================================

using aclError = int32_t;
using aclnnStatus = int32_t;
using aclrtStream = void*;
using aclrtContext = void*;
using aclrtEvent = void*;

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
    using FnMemcpy2dAsync = aclError (*)(void*, size_t, const void*, size_t, size_t, size_t, aclrtMemcpyKind, aclrtStream);
    using FnMemsetAsync = aclError (*)(void*, size_t, int32_t, size_t, aclrtStream);
    using FnCreateEvent = aclError (*)(aclrtEvent*);
    using FnDestroyEvent = aclError (*)(aclrtEvent);
    using FnRecordEvent = aclError (*)(aclrtEvent, aclrtStream);
    using FnSynchronizeEvent = aclError (*)(aclrtEvent);
    using FnEventElapsedTime = aclError (*)(float*, aclrtEvent, aclrtEvent);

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

    using FnAddGetWs = aclnnStatus (*)(
        const aclTensor*, const aclTensor*, const aclScalar*, aclTensor*,
        uint64_t*, aclOpExecutor**
    );
    using FnAddRun = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

    using FnReduceSumGetWs = aclnnStatus (*)(
        const aclTensor*, const aclIntArray*, bool, aclDataType, aclTensor*,
        uint64_t*, aclOpExecutor**
    );
    using FnReduceSumRun = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);
    using FnInplaceCopyGetWs = aclnnStatus (*)(
        aclTensor*, const aclTensor*,
        uint64_t*, aclOpExecutor**
    );
    using FnInplaceCopyRun = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);
    using FnUnpackBed2BitF32 = int (*)(
        aclrtStream, const uint8_t*, const float*, const uint32_t*, float*,
        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t
    );
    using FnUnpackBed2BitF16 = int (*)(
        aclrtStream, const uint8_t*, const float*, const uint32_t*, void*,
        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t
    );
    using FnBed2BitGemmFwdF32 = int (*)(
        aclrtStream, const uint8_t*, const float*, const uint32_t*, const float*, float*,
        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t
    );
    using FnBed2BitGemmAdjF32 = int (*)(
        aclrtStream, const uint8_t*, const float*, const uint32_t*, const float*, float*,
        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t
    );
    using FnRepackBed2BitSuperblockU8 = int (*)(
        aclrtStream, const uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t, uint32_t
    );
    using FnBed2BitTiledFwdF32 = int (*)(
        aclrtStream, const uint8_t*, const float*, const float*, float*,
        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t
    );
    using FnBed2BitTiledAdjF32 = int (*)(
        aclrtStream, const uint8_t*, const float*, const float*, float*,
        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t
    );
    using FnMax6BitsetBlocksReduceF32 = int (*)(
        aclrtStream, const uint64_t*, const uint32_t*, const float*, const float*,
        const uint32_t*, void*, uint32_t, uint32_t, uint32_t, float, uint32_t,
        uint32_t, uint32_t, uint32_t
    );
    using FnMax6BitsetBlocksF32 = int (*)(
        aclrtStream, const uint64_t*, const uint32_t*, const float*, const float*,
        const uint32_t*, float*, uint32_t, uint32_t, uint32_t, float, uint32_t,
        uint32_t, uint32_t, uint32_t
    );
    using FnUnpackMax6PanelF32 = int (*)(
        aclrtStream, const uint64_t*, const float*, float*,
        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t
    );
    using FnScoreReduceSuperTileF32 = int (*)(
        aclrtStream, const float*, const uint32_t*, const float*,
        const uint32_t*, const uint32_t*, void*,
        uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, float, uint32_t,
        uint32_t, uint32_t, uint32_t, uint32_t
    );

    bool available = false;
    bool has_cast = false;
    bool has_fvlmm_ops = false;
    bool has_pcg_ops = false;
    bool has_max6_bitset_kernel = false;
    bool has_max6_hetero_kernels = false;
    bool has_inplace_copy = false;
    bool has_unpack_kernel = false;
    bool has_unpack_f16_kernel = false;
    bool has_ztz_fused_kernels = false;
    bool has_ztz_tiled_kernels = false;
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
    FnMemcpy2dAsync rtMemcpy2dAsync = nullptr;
    FnMemsetAsync rtMemsetAsync = nullptr;
    FnCreateEvent rtCreateEvent = nullptr;
    FnDestroyEvent rtDestroyEvent = nullptr;
    FnRecordEvent rtRecordEvent = nullptr;
    FnSynchronizeEvent rtSynchronizeEvent = nullptr;
    FnEventElapsedTime rtEventElapsedTime = nullptr;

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
    FnAddGetWs addGetWs = nullptr;
    FnAddRun addRun = nullptr;
    FnReduceSumGetWs reduceSumGetWs = nullptr;
    FnReduceSumRun reduceSumRun = nullptr;
    FnInplaceCopyGetWs inplaceCopyGetWs = nullptr;
    FnInplaceCopyRun inplaceCopyRun = nullptr;
    FnUnpackBed2BitF32 unpackBed2BitF32 = nullptr;
    FnUnpackBed2BitF16 unpackBed2BitF16 = nullptr;
    FnBed2BitGemmFwdF32 bed2bitGemmFwdF32 = nullptr;
    FnBed2BitGemmAdjF32 bed2bitGemmAdjF32 = nullptr;
    FnRepackBed2BitSuperblockU8 repackBed2BitSuperblockU8 = nullptr;
    FnBed2BitTiledFwdF32 bed2bitTiledFwdF32 = nullptr;
    FnBed2BitTiledAdjF32 bed2bitTiledAdjF32 = nullptr;
    FnMax6BitsetBlocksReduceF32 max6BitsetBlocksReduceF32 = nullptr;
    FnMax6BitsetBlocksF32 max6BitsetBlocksF32 = nullptr;
    FnUnpackMax6PanelF32 unpackMax6PanelF32 = nullptr;
    FnScoreReduceSuperTileF32 scoreReduceSuperTileF32 = nullptr;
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
    prefixes.emplace_back("/usr/local/Ascend/cann");
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        std::string h(home);
        prefixes.emplace_back(h + "/Ascend/ascend-toolkit/latest");
        prefixes.emplace_back(h + "/Ascend/nnrt/latest");
        prefixes.emplace_back(h + "/Ascend/cann");
    }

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

AscendApi& mutable_ascend_api() {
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
        api.rtMemcpy2dAsync = reinterpret_cast<AscendApi::FnMemcpy2dAsync>(sym_acl("aclrtMemcpy2dAsync"));
        api.rtMemsetAsync = reinterpret_cast<AscendApi::FnMemsetAsync>(sym_acl("aclrtMemsetAsync"));
        api.rtCreateEvent = reinterpret_cast<AscendApi::FnCreateEvent>(sym_acl("aclrtCreateEvent"));
        api.rtDestroyEvent = reinterpret_cast<AscendApi::FnDestroyEvent>(sym_acl("aclrtDestroyEvent"));
        api.rtRecordEvent = reinterpret_cast<AscendApi::FnRecordEvent>(sym_acl("aclrtRecordEvent"));
        api.rtSynchronizeEvent = reinterpret_cast<AscendApi::FnSynchronizeEvent>(sym_acl("aclrtSynchronizeEvent"));
        api.rtEventElapsedTime = reinterpret_cast<AscendApi::FnEventElapsedTime>(sym_acl("aclrtEventElapsedTime"));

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
        api.addGetWs = reinterpret_cast<AscendApi::FnAddGetWs>(sym_op("aclnnAddGetWorkspaceSize"));
        api.addRun = reinterpret_cast<AscendApi::FnAddRun>(sym_op("aclnnAdd"));
        api.reduceSumGetWs = reinterpret_cast<AscendApi::FnReduceSumGetWs>(sym_op("aclnnReduceSumGetWorkspaceSize"));
        api.reduceSumRun = reinterpret_cast<AscendApi::FnReduceSumRun>(sym_op("aclnnReduceSum"));
        api.inplaceCopyGetWs = reinterpret_cast<AscendApi::FnInplaceCopyGetWs>(sym_op("aclnnInplaceCopyGetWorkspaceSize"));
        api.inplaceCopyRun = reinterpret_cast<AscendApi::FnInplaceCopyRun>(sym_op("aclnnInplaceCopy"));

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
        api.has_pcg_ops = (api.has_fvlmm_ops && api.addGetWs && api.addRun && api.rtMemsetAsync);
        api.has_inplace_copy = (api.inplaceCopyGetWs && api.inplaceCopyRun);
        if (!api.available) {
            api.load_error = "Required AscendCL/aclnn symbols missing from CANN runtime libraries";
        }
    });
    return api;
}

const AscendApi& load_ascend_api() {
    return mutable_ascend_api();
}

// Defer loading libjx_ascend_bed2bit_ops.so until AFTER aclInit() succeeds.
// AscendC shared libraries contain kernel-registration static constructors
bool ascend_path_is_file(const std::string& p) {
    struct stat st;
    return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool ascend_path_is_dir(const std::string& p) {
    struct stat st;
    return !p.empty() && ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool ascend_mkdir_p(const std::string& dir) {
    if (dir.empty()) {
        return false;
    }
    if (ascend_path_is_dir(dir)) {
        return true;
    }
    std::string cur;
    cur.reserve(dir.size());
    size_t pos = 0;
    if (dir[0] == '/') {
        cur.push_back('/');
        pos = 1;
    }
    while (pos < dir.size()) {
        const size_t next = dir.find('/', pos);
        const std::string part = (next == std::string::npos)
            ? dir.substr(pos)
            : dir.substr(pos, next - pos);
        if (!part.empty()) {
            if (!cur.empty() && cur.back() != '/') {
                cur.push_back('/');
            }
            cur += part;
            if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                if (!ascend_path_is_dir(cur)) {
                    return false;
                }
            }
        }
        if (next == std::string::npos) {
            break;
        }
        pos = next + 1;
    }
    return ascend_path_is_dir(dir);
}

bool ascend_env_is_disabled(const char* name) {
    const char* raw = std::getenv(name);
    if (!raw || raw[0] == '\0') {
        return false;
    }
    return std::strcmp(raw, "0") == 0 ||
           std::strcmp(raw, "false") == 0 || std::strcmp(raw, "FALSE") == 0 ||
           std::strcmp(raw, "no") == 0 || std::strcmp(raw, "NO") == 0 ||
           std::strcmp(raw, "off") == 0 || std::strcmp(raw, "OFF") == 0;
}

std::string ascend_sanitize_token(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (unsigned char c : raw) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('_');
        }
    }
    return out.empty() ? std::string("unknown") : out;
}

uint64_t ascend_fnv1a_update(uint64_t h, const void* data, size_t n) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(bytes[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

bool ascend_fnv1a_file(const std::string& path, uint64_t& h) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        return false;
    }
    char buf[8192];
    while (true) {
        const size_t n = std::fread(buf, 1, sizeof(buf), fp);
        if (n > 0) {
            h = ascend_fnv1a_update(h, buf, n);
        }
        if (n < sizeof(buf)) {
            const bool err = std::ferror(fp) != 0;
            std::fclose(fp);
            if (err) {
                return false;
            }
            const unsigned char sep = 0xff;
            h = ascend_fnv1a_update(h, &sep, 1);
            return true;
        }
    }
}

std::string ascend_find_toolkit_home() {
    std::vector<std::string> cands;
    if (const char* v = std::getenv("ASCEND_TOOLKIT_HOME"); v && v[0] != '\0') {
        cands.emplace_back(v);
    }
    if (const char* v = std::getenv("ASCEND_HOME_PATH"); v && v[0] != '\0') {
        cands.emplace_back(v);
    }
    cands.emplace_back("/usr/local/Ascend/ascend-toolkit/latest");
    cands.emplace_back("/usr/local/Ascend/cann");
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        cands.emplace_back(std::string(home) + "/Ascend/ascend-toolkit/latest");
        cands.emplace_back(std::string(home) + "/Ascend/cann");
    }
    for (const auto& cand : cands) {
        if (!ascend_path_is_dir(cand)) {
            continue;
        }
        const bool has_cmake =
            ascend_path_is_file(cand + "/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake") ||
            ascend_path_is_file(cand + "/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake") ||
            ascend_path_is_file(cand + "/atc/tikcpp/ascendc_kernel_cmake/ascendc.cmake");
        const bool has_compiler =
            ascend_path_is_file(cand + "/compiler/ccec_compiler/bin/bisheng") ||
            ascend_path_is_file(cand + "/compiler/ccec_compiler/bin/ccec");
        if (has_cmake || has_compiler) {
            return cand;
        }
    }
    return {};
}

std::string ascend_cann_cache_tag(const std::string& toolkit_home) {
    if (toolkit_home.empty()) {
        return "cann";
    }
    std::string resolved = toolkit_home;
    char real_buf[PATH_MAX];
    if (::realpath(toolkit_home.c_str(), real_buf) != nullptr) {
        resolved = real_buf;
    }
    while (resolved.size() > 1 && resolved.back() == '/') {
        resolved.pop_back();
    }
    const size_t slash = resolved.find_last_of('/');
    std::string base = (slash != std::string::npos) ? resolved.substr(slash + 1) : resolved;
    base = ascend_sanitize_token(base);
    uint64_t h = 14695981039346656037ULL;
    h = ascend_fnv1a_update(h, resolved.data(), resolved.size());
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%08x", static_cast<unsigned int>(h & 0xffffffffu));
    return base + "-" + hex;
}

std::string ascend_ops_cache_root() {
    if (const char* v = std::getenv("JX_ASCEND_OPS_CACHE_DIR"); v && v[0] != '\0') {
        return std::string(v);
    }
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && xdg[0] != '\0') {
        return std::string(xdg) + "/janusx/ascend-ops";
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        return std::string(home) + "/.cache/janusx/ascend-ops";
    }
    return "/tmp/janusx-ascend-ops-cache";
}

struct AscendOpsCacheSpec {
    bool valid = false;
    std::string src_dir;
    std::string script_path;
    std::string toolkit_home;
    std::string effective_soc;
    std::string cache_dir;
    std::string cached_so;
};

AscendOpsCacheSpec resolve_ascend_ops_cache_spec(
    const std::string& self_dir,
    const std::string& detected_soc
) {
    AscendOpsCacheSpec spec;
    if (self_dir.empty()) {
        return spec;
    }
    std::string src_dir = self_dir + "_ascend_ops_src";
    std::string script_path = src_dir + "/build_ascend_ops.sh";
    std::string unpack_src = src_dir + "/ascend_bed2bit_unpack.cpp";
    std::string max6_src = src_dir + "/ascend_max6_bitset.cpp";
    auto has_all_ops_sources = [](const std::string& script,
                                  const std::string& unpack,
                                  const std::string& max6) -> bool {
        return ascend_path_is_file(script) &&
               ascend_path_is_file(unpack) &&
               ascend_path_is_file(max6);
    };
    if (!has_all_ops_sources(script_path, unpack_src, max6_src)) {
        // Editable install fallback: <repo>/python/janusx/ -> <repo>/{scripts,src/bed2bit_gpu}.
        const std::string repo_src_dir = self_dir + "../../src/bed2bit_gpu";
        const std::string repo_script_path = self_dir + "../../scripts/build_ascend_ops.sh";
        const std::string repo_unpack_src = repo_src_dir + "/ascend_bed2bit_unpack.cpp";
        const std::string repo_max6_src = repo_src_dir + "/ascend_max6_bitset.cpp";
        if (!has_all_ops_sources(repo_script_path, repo_unpack_src, repo_max6_src)) {
            return spec;
        }
        char real_buf[PATH_MAX];
        src_dir = (::realpath(repo_src_dir.c_str(), real_buf) != nullptr)
            ? std::string(real_buf)
            : repo_src_dir;
        script_path = (::realpath(repo_script_path.c_str(), real_buf) != nullptr)
            ? std::string(real_buf)
            : repo_script_path;
        unpack_src = src_dir + "/ascend_bed2bit_unpack.cpp";
        max6_src = src_dir + "/ascend_max6_bitset.cpp";
    }

    uint64_t h = 14695981039346656037ULL;
    if (!ascend_fnv1a_file(script_path, h) ||
        !ascend_fnv1a_file(unpack_src, h) ||
        !ascend_fnv1a_file(max6_src, h)) {
        return spec;
    }
    char src_hex[17];
    std::snprintf(src_hex, sizeof(src_hex), "%016llx", static_cast<unsigned long long>(h));

    std::string effective_soc;
    if (const char* env_soc = std::getenv("SOC_VERSION"); env_soc && env_soc[0] != '\0') {
        effective_soc = env_soc;
    } else if (!detected_soc.empty()) {
        effective_soc = detected_soc;
    }
    const std::string soc_token = ascend_sanitize_token(
        effective_soc.empty() ? std::string("default") : effective_soc
    );
    spec.toolkit_home = ascend_find_toolkit_home();
    const std::string cann_tag = ascend_cann_cache_tag(spec.toolkit_home);

    spec.src_dir = src_dir;
    spec.script_path = script_path;
    spec.effective_soc = effective_soc;
    spec.cache_dir = ascend_ops_cache_root() + "/" + soc_token + "-" + cann_tag + "-" + src_hex;
    spec.cached_so = spec.cache_dir + "/libjx_ascend_bed2bit_ops.so";
    spec.valid = true;
    return spec;
}

using jx_ascend_notice_cb_t = void (*)(int level, const char* msg);
std::atomic<jx_ascend_notice_cb_t> g_ascend_notice_cb{nullptr};

void emit_ascend_notice(int level, const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (auto cb = g_ascend_notice_cb.load(std::memory_order_acquire)) {
        cb(level, buf);
    } else {
        std::fprintf(stderr, "%s\n", buf);
        std::fflush(stderr);
    }
}

bool auto_build_ascend_ops_to_cache(const AscendOpsCacheSpec& spec) {
    if (!spec.valid || spec.toolkit_home.empty()) {
        return false;
    }
    if (ascend_env_is_disabled("JX_ASCEND_AUTO_BUILD_OPS")) {
        return false;
    }
    if (!ascend_mkdir_p(spec.cache_dir)) {
        return false;
    }
    const std::string lock_path = spec.cache_dir + "/.build.lock";
    const int lock_fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0644);
    if (lock_fd < 0) {
        return false;
    }
    if (::flock(lock_fd, LOCK_EX) != 0) {
        ::close(lock_fd);
        return false;
    }
    // Re-check after acquiring the cross-process lock.
    if (ascend_path_is_file(spec.cached_so)) {
        ::flock(lock_fd, LOCK_UN);
        ::close(lock_fd);
        return true;
    }

    const std::string log_path = spec.cache_dir + "/build.log";
    const std::string soc_label = spec.effective_soc.empty() ? std::string("auto") : spec.effective_soc;
    emit_ascend_notice(
        0,
        "[janusx] First-time Ascend NPU setup: compiling Ascend C kernels for %s (cached in %s)...",
        soc_label.c_str(),
        spec.cache_dir.c_str()
    );

    // Build child envp without mutating parent process environment.
    std::vector<std::string> env_storage;
    bool has_soc_env = false;
    if (environ != nullptr) {
        for (char** ep = environ; *ep != nullptr; ++ep) {
            std::string entry(*ep);
            if (entry.rfind("SOC_VERSION=", 0) == 0) {
                has_soc_env = true;
                if (!spec.effective_soc.empty()) {
                    entry = "SOC_VERSION=" + spec.effective_soc;
                }
            }
            env_storage.push_back(std::move(entry));
        }
    }
    if (!has_soc_env && !spec.effective_soc.empty()) {
        env_storage.push_back("SOC_VERSION=" + spec.effective_soc);
    }
    std::vector<char*> envp;
    envp.reserve(env_storage.size() + 1);
    for (auto& s : env_storage) {
        envp.push_back(s.data());
    }
    envp.push_back(nullptr);

    std::string bash_arg = "bash";
    std::string script_arg = spec.script_path;
    std::string out_arg = spec.cache_dir;
    char* argv[] = {bash_arg.data(), script_arg.data(), out_arg.data(), nullptr};

    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    posix_spawn_file_actions_adddup2(&actions, STDOUT_FILENO, STDERR_FILENO);

    pid_t pid = -1;
    const int spawn_rc = ::posix_spawnp(&pid, "bash", &actions, nullptr, argv, envp.data());
    posix_spawn_file_actions_destroy(&actions);

    bool ok = false;
    int exit_code = -1;
    if (spawn_rc == 0 && pid > 0) {
        int status = 0;
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
        }
        if (WIFEXITED(status)) {
            exit_code = WEXITSTATUS(status);
            ok = (exit_code == 0) && ascend_path_is_file(spec.cached_so);
        }
    }
    if (ok) {
        emit_ascend_notice(0, "[janusx] Ascend C kernels ready: %s", spec.cached_so.c_str());
    } else {
        emit_ascend_notice(
            1,
            "Ascend C kernel auto-build failed (spawn_rc=%d, exit=%d; see %s). Continuing with fallback.",
            spawn_rc,
            exit_code,
            log_path.c_str()
        );
    }

    ::flock(lock_fd, LOCK_UN);
    ::close(lock_fd);
    return ok;
}

// that touch libruntime; dlopen-ing them before aclInit() (or during
// `jx -device` probes) can fail with drvRet=87 / Resource_Busy(EL0005).
void ensure_ascend_ops_loaded(const std::string& detected_soc) {
    static std::once_flag ops_once;
    std::call_once(ops_once, [&detected_soc]() {
        AscendApi& api = mutable_ascend_api();
        const char* disable_unpack = std::getenv("JX_ASCEND_DISABLE_UNPACK_KERNEL");
        const bool unpack_disabled = (disable_unpack && (disable_unpack[0] == '1' || disable_unpack[0] == 't' || disable_unpack[0] == 'T'));
        if (!api.available || unpack_disabled) {
            return;
        }
        void* h_ops = nullptr;
        bool from_explicit_env = false;
        if (const char* explicit_ops = std::getenv("JX_ASCEND_OPS_LIB"); explicit_ops && explicit_ops[0] != '\0') {
            h_ops = dlopen(explicit_ops, RTLD_LAZY | RTLD_LOCAL);
            from_explicit_env = (h_ops != nullptr);
        }
        std::string self_dir;
        if (!h_ops) {
            Dl_info dli;
            if (dladdr(reinterpret_cast<const void*>(&load_ascend_api), &dli) != 0 && dli.dli_fname) {
                std::string self_path(dli.dli_fname);
                const size_t slash = self_path.find_last_of('/');
                if (slash != std::string::npos) {
                    self_dir = self_path.substr(0, slash + 1);
                    std::string sibling = self_dir + "libjx_ascend_bed2bit_ops.so";
                    h_ops = dlopen(sibling.c_str(), RTLD_LAZY | RTLD_LOCAL);
                }
            }
        }
        auto has_latest_ops = [](void* handle) -> bool {
            if (!handle) return false;
            if (dlsym(handle, "jx_ascendc_unpack_bed2bit_f32") == nullptr ||
                dlsym(handle, "jx_ascendc_unpack_bed2bit_f16") == nullptr ||
                dlsym(handle, "jx_ascendc_bed2bit_gemm_fwd_f32") == nullptr ||
                dlsym(handle, "jx_ascendc_bed2bit_gemm_adj_f32") == nullptr ||
                dlsym(handle, "jx_ascendc_repack_bed2bit_superblock_u8") == nullptr ||
                dlsym(handle, "jx_ascendc_bed2bit_tiled_fwd_f32") == nullptr ||
                dlsym(handle, "jx_ascendc_bed2bit_tiled_adj_f32") == nullptr) {
                return false;
            }
            using FnOpsAbiVersion = uint32_t (*)();
            auto fn_ver = reinterpret_cast<FnOpsAbiVersion>(
                dlsym(handle, "jx_ascendc_ops_abi_version")
            );
            return fn_ver != nullptr && fn_ver() >= 7u;
        };
        AscendOpsCacheSpec cache_spec;
        if (!from_explicit_env && !self_dir.empty() && !has_latest_ops(h_ops)) {
            cache_spec = resolve_ascend_ops_cache_spec(self_dir, detected_soc);
            void* h_cached = nullptr;
            if (cache_spec.valid && ascend_path_is_file(cache_spec.cached_so)) {
                h_cached = dlopen(cache_spec.cached_so.c_str(), RTLD_LAZY | RTLD_LOCAL);
            }
            if (!h_cached && cache_spec.valid && auto_build_ascend_ops_to_cache(cache_spec)) {
                h_cached = dlopen(cache_spec.cached_so.c_str(), RTLD_LAZY | RTLD_LOCAL);
            }
            if (h_cached) {
                if (h_ops) {
                    dlclose(h_ops);
                }
                h_ops = h_cached;
            }
        }
        if (!h_ops) {
            h_ops = dlopen("libjx_ascend_bed2bit_ops.so", RTLD_LAZY | RTLD_LOCAL);
        }
        if (!h_ops) {
            return;
        }
        api.unpackBed2BitF32 = reinterpret_cast<AscendApi::FnUnpackBed2BitF32>(
            dlsym(h_ops, "jx_ascendc_unpack_bed2bit_f32")
        );
        api.has_unpack_kernel = (api.unpackBed2BitF32 != nullptr);
        api.unpackBed2BitF16 = reinterpret_cast<AscendApi::FnUnpackBed2BitF16>(
            dlsym(h_ops, "jx_ascendc_unpack_bed2bit_f16")
        );
        api.has_unpack_f16_kernel = (api.unpackBed2BitF16 != nullptr);
        const char* disable_fused_ztz = std::getenv("JX_ASCEND_DISABLE_FUSED_ZTZ");
        const bool fused_ztz_disabled = (disable_fused_ztz && (disable_fused_ztz[0] == '1' || disable_fused_ztz[0] == 't' || disable_fused_ztz[0] == 'T'));
        if (!fused_ztz_disabled) {
            api.bed2bitGemmFwdF32 = reinterpret_cast<AscendApi::FnBed2BitGemmFwdF32>(
                dlsym(h_ops, "jx_ascendc_bed2bit_gemm_fwd_f32")
            );
            api.bed2bitGemmAdjF32 = reinterpret_cast<AscendApi::FnBed2BitGemmAdjF32>(
                dlsym(h_ops, "jx_ascendc_bed2bit_gemm_adj_f32")
            );
            api.has_ztz_fused_kernels = (
                api.bed2bitGemmFwdF32 != nullptr &&
                api.bed2bitGemmAdjF32 != nullptr
            );
            api.repackBed2BitSuperblockU8 = reinterpret_cast<AscendApi::FnRepackBed2BitSuperblockU8>(
                dlsym(h_ops, "jx_ascendc_repack_bed2bit_superblock_u8")
            );
            api.bed2bitTiledFwdF32 = reinterpret_cast<AscendApi::FnBed2BitTiledFwdF32>(
                dlsym(h_ops, "jx_ascendc_bed2bit_tiled_fwd_f32")
            );
            api.bed2bitTiledAdjF32 = reinterpret_cast<AscendApi::FnBed2BitTiledAdjF32>(
                dlsym(h_ops, "jx_ascendc_bed2bit_tiled_adj_f32")
            );
            api.has_ztz_tiled_kernels = (
                api.repackBed2BitSuperblockU8 != nullptr &&
                api.bed2bitTiledFwdF32 != nullptr &&
                api.bed2bitTiledAdjF32 != nullptr
            );
        }
        const char* disable_max6 = std::getenv("JX_ASCEND_DISABLE_MAX6_BITSET_KERNEL");
        const bool max6_disabled = (disable_max6 && (disable_max6[0] == '1' || disable_max6[0] == 't' || disable_max6[0] == 'T'));
        if (!max6_disabled) {
            api.max6BitsetBlocksReduceF32 =
                reinterpret_cast<AscendApi::FnMax6BitsetBlocksReduceF32>(
                    dlsym(h_ops, "jx_ascendc_max6_bitset_blocks_reduce_f32")
                );
            api.max6BitsetBlocksF32 =
                reinterpret_cast<AscendApi::FnMax6BitsetBlocksF32>(
                    dlsym(h_ops, "jx_ascendc_max6_bitset_blocks_f32")
                );
            api.has_max6_bitset_kernel = (
                api.max6BitsetBlocksReduceF32 != nullptr &&
                api.max6BitsetBlocksF32 != nullptr
            );
        }
        const char* disable_hetero = std::getenv("JX_ASCEND_DISABLE_MAX6_HETERO_KERNEL");
        const bool hetero_disabled = (disable_hetero && (disable_hetero[0] == '1' || disable_hetero[0] == 't' || disable_hetero[0] == 'T'));
        if (!hetero_disabled) {
            api.unpackMax6PanelF32 =
                reinterpret_cast<AscendApi::FnUnpackMax6PanelF32>(
                    dlsym(h_ops, "jx_ascendc_unpack_max6_panel_f32")
                );
            api.scoreReduceSuperTileF32 =
                reinterpret_cast<AscendApi::FnScoreReduceSuperTileF32>(
                    dlsym(h_ops, "jx_ascendc_score_reduce_super_tile_f32")
                );
            api.has_max6_hetero_kernels = (
                api.unpackMax6PanelF32 != nullptr &&
                api.scoreReduceSuperTileF32 != nullptr
            );
        }
    });
}

uint32_t parse_ascend_unpack_blocks_env() {
    const char* raw = std::getenv("JX_ASCEND_UNPACK_BLOCKS");
    if (!raw || raw[0] == '\0') {
        return 40u;
    }
    long v = std::strtol(raw, nullptr, 10);
    if (v > 0 && v <= 256) {
        return static_cast<uint32_t>(v);
    }
    return 40u;
}

bool parse_ascend_pcg_fp16_env() {
    const char* raw = std::getenv("JX_ASCEND_PCG_FP16");
    if (!raw || raw[0] == '\0') {
        return false;
    }
    return raw[0] == '1' || raw[0] == 't' || raw[0] == 'T' || raw[0] == 'y' || raw[0] == 'Y';
}

double parse_ascend_pcg_fp16_switch_tol_env(double target_tol) {
    const char* raw = std::getenv("JX_ASCEND_PCG_FP16_SWITCH_TOL");
    if (!raw || raw[0] == '\0') {
        return target_tol;
    }
    char* end = nullptr;
    const double v = std::strtod(raw, &end);
    if (end == raw) {
        return target_tol;
    }
    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) {
        ++end;
    }
    if (*end != '\0' || !std::isfinite(v) || v <= target_tol || v >= 1.0) {
        return target_tol;
    }
    return v;
}

long parse_ascend_pcg_refine_panel_mib_env() {
    const char* raw = std::getenv("JX_ASCEND_PCG_REFINE_PANEL_MIB");
    if (!raw || raw[0] == '\0') {
        return 0L;
    }
    char* end = nullptr;
    const long mib = std::strtol(raw, &end, 10);
    if (end == raw) {
        return 0L;
    }
    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) {
        ++end;
    }
    if (*end != '\0' || mib < 64L || mib > 8192L) {
        return 0L;
    }
    return mib;
}

bool parse_ascend_pcg_fused_refine_env() {
    const char* raw = std::getenv("JX_ASCEND_PCG_FUSED_REFINE");
    if (!raw || raw[0] == '\0') {
        return false;
    }
    return raw[0] == '1' || raw[0] == 't' || raw[0] == 'T' || raw[0] == 'y' || raw[0] == 'Y';
}


int parse_ascend_bool_override_env(const char* name) {
    const char* raw = std::getenv(name);
    if (!raw || raw[0] == '\0') {
        return -1;
    }
    if (raw[0] == '0' || raw[0] == 'f' || raw[0] == 'F' || raw[0] == 'n' || raw[0] == 'N') {
        return 0;
    }
    if (raw[0] == '1' || raw[0] == 't' || raw[0] == 'T' || raw[0] == 'y' || raw[0] == 'Y') {
        return 1;
    }
    return -1;
}

// Ascend 910B3 A/B measurements show the Vector-vs-Cube crossover is driven by
// 16x FP32 panel materialization overhead at large N vs Cube throughput at small N:
// - N < 65,536: Cube aclnnMm beats Vector fused across K = 1..16 (even K=1: 21.9ms vs 32.2ms).
// - N >= 65,536: Fused Vector avoids huge FP32 HBM panels and wins for K <= 5.
bool should_use_ascend_fused_ztz(const AscendApi& api, uint32_t n, uint32_t k) {
    if (!api.has_ztz_fused_kernels || k == 0u || k > 16u) {
        return false;
    }
    const int ov = parse_ascend_bool_override_env("JX_ASCEND_FUSED_ZTZ");
    if (ov >= 0) {
        return ov != 0;
    }
    return (n >= 65536u && k <= 5u);
}

// Standalone fused 2-bit Forward (gemm_fwd / gemm_fwd_resident_slice):
// - N < 65,536: K == 1 wins (+24%..+26%); K >= 2 uses Cube aclnnMm.
// - N >= 65,536: K <= 5 wins (+21%..+79%) while eliminating 16x FP32 panel HBM.
bool should_use_ascend_fused_fwd(const AscendApi& api, uint32_t n, uint32_t k) {
    if (!api.has_ztz_fused_kernels || k == 0u || k > 16u) {
        return false;
    }
    const int ov = parse_ascend_bool_override_env("JX_ASCEND_FUSED_STANDALONE");
    if (ov >= 0) {
        return ov != 0;
    }
    if (n < 65536u) {
        return k == 1u;
    }
    return k <= 5u;
}

// Standalone fused 2-bit Adjoint (gemm_adj_chunk / gemm_adj_resident_slice):
// - N >= 262,144: wins across K <= 16 (+69%..+385%) with 10x..350x less staging HBM.
// - 65,536 <= N < 262,144: wins across K <= 8 (+117%..+250%).
// - N < 65,536: Cube aclnnMm is faster by default (tight-budget fallback is handled
//   in run_gemm_adj_slabs_locked when Cube panel exceeds staging_budget_cap_bytes).
bool should_use_ascend_fused_adj(const AscendApi& api, uint32_t n, uint32_t k) {
    if (!api.has_ztz_fused_kernels || k == 0u || k > 16u) {
        return false;
    }
    const int ov = parse_ascend_bool_override_env("JX_ASCEND_FUSED_STANDALONE");
    if (ov >= 0) {
        return ov != 0;
    }
    if (n >= 262144u) {
        return k <= 16u;
    }
    if (n >= 65536u) {
        return k <= 8u;
    }
    return false;
}

// Only allocate/upload column-major rhs->buf_cm when fused Forward can actually use it.
bool should_prepare_ascend_rhs_cm(const AscendApi& api, uint32_t n, uint32_t k) {
    if (!api.has_ztz_fused_kernels || k < 2u || k > 16u) {
        return false;
    }
    const int ov = parse_ascend_bool_override_env("JX_ASCEND_FUSED_STANDALONE");
    if (ov >= 0) {
        return ov != 0;
    }
    return (n >= 65536u && k <= 5u);
}

void write_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) return;
    size_t n = std::min(cap - 1, msg.size());
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

bool has_ascend_davinci_device_node() {
    DIR* dir = opendir("/dev");
    if (!dir) return true;  // Fail open if /dev cannot be listed.
    bool found = false;
    while (struct dirent* ent = readdir(dir)) {
        const char* name = ent->d_name;
        if ((std::strncmp(name, "davinci", 7) == 0 && name[7] >= '0' && name[7] <= '9') ||
            (std::strncmp(name, "vdavinci", 8) == 0 && name[8] >= '0' && name[8] <= '9')) {
            found = true;
            break;
        }
    }
    closedir(dir);
    return found;
}

std::string summarize_acl_err_msg(const char* detail) {
    if (!detail || detail[0] == '\0') return {};
    std::string first_line;
    std::string drv_line;
    const char* p = detail;
    while (*p != '\0') {
        const char* line_start = p;
        while (*p != '\0' && *p != '\n' && *p != '\r') ++p;
        const char* a = line_start;
        const char* b = p;
        while (a < b && (*a == ' ' || *a == '\t')) ++a;
        while (b > a && (b[-1] == ' ' || b[-1] == '\t')) --b;
        if (a < b) {
            std::string line(a, static_cast<size_t>(b - a));
            if (first_line.empty()) {
                first_line = line;
            } else if (drv_line.empty() &&
                       (line.find("drvRet=") != std::string::npos ||
                        line.find("ret=") != std::string::npos ||
                        line.find("drvErr=") != std::string::npos)) {
                drv_line = line;
            }
        }
        while (*p == '\n' || *p == '\r') ++p;
    }
    if (!drv_line.empty() && first_line.find(drv_line) == std::string::npos) {
        return first_line + " | " + drv_line;
    }
    return first_line;
}

bool check_acl(aclError err, const char* context, char* err_buf, size_t err_cap) {
    if (err == ACL_SUCCESS) return true;
    const AscendApi& api = load_ascend_api();
    std::string msg = std::string("Ascend ") + context + " failed (code=" + std::to_string(err) + ")";
    if (api.getRecentErrMsg) {
        const std::string detail = summarize_acl_err_msg(api.getRecentErrMsg());
        if (!detail.empty()) {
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

static std::mutex& ascend_device_alloc_mutex(int32_t device_id) {
    static std::mutex map_mu;
    static std::unordered_map<int32_t, std::unique_ptr<std::mutex>> by_dev;
    std::lock_guard<std::mutex> guard(map_mu);
    auto& mu_ptr = by_dev[device_id];
    if (!mu_ptr) {
        mu_ptr = std::make_unique<std::mutex>();
    }
    return *mu_ptr;
}

static bool ascend_query_device_mem(
    const AscendApi& api,
    uint64_t& out_free,
    uint64_t& out_total
) {
    if (!api.rtGetMemInfo) {
        return false;
    }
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

inline uint64_t ascend_usable_95pct_bytes(uint64_t avail_bytes) {
    return (avail_bytes / 20u) * 19u + ((avail_bytes % 20u) * 19u) / 20u;
}

bool ascend_check_hbm_budget_delta(
    const AscendApi& api,
    size_t delta_bytes,
    char* err_buf,
    size_t err_cap
) {
    if (delta_bytes == 0u) {
        return true;
    }
    uint64_t free_mem = 0u;
    uint64_t total_mem = 0u;
    if (!ascend_query_device_mem(api, free_mem, total_mem)) {
        write_err(err_buf, err_cap, "Failed to query Ascend device memory for 95% available memory guard");
        return false;
    }
    const uint64_t usable_free = ascend_usable_95pct_bytes(free_mem);
    if (usable_free == 0u || static_cast<uint64_t>(delta_bytes) > usable_free) {
        write_err(err_buf, err_cap, "Ascend device allocation exceeds 95% available memory ceiling");
        return false;
    }
    return true;
}

bool ensure_device_buffer(
    const AscendApi& api,
    int32_t device_id,
    void*& ptr,
    size_t& cap_bytes,
    size_t need_bytes,
    char* err_buf,
    size_t err_cap,
    size_t max_cap_bytes = 0u
) {
    const size_t alloc_bytes = std::max<size_t>(need_bytes, 64u);
    if (ptr != nullptr && cap_bytes >= alloc_bytes) {
        return true;
    }
    if (max_cap_bytes > 0u && alloc_bytes > max_cap_bytes) {
        write_err(err_buf, err_cap, "Ascend device allocation exceeds approved memory budget");
        return false;
    }
    std::lock_guard<std::mutex> alloc_lock(ascend_device_alloc_mutex(device_id));
    size_t target = std::max(alloc_bytes, cap_bytes + (cap_bytes >> 2));
    if (max_cap_bytes > 0u && target > max_cap_bytes) {
        target = max_cap_bytes;
    }
    size_t delta = target > cap_bytes ? (target - cap_bytes) : 0u;
    if (!ascend_check_hbm_budget_delta(api, delta, err_buf, err_cap)) {
        if (target > alloc_bytes) {
            target = alloc_bytes;
            delta = target > cap_bytes ? (target - cap_bytes) : 0u;
            if (!ascend_check_hbm_budget_delta(api, delta, err_buf, err_cap)) {
                return false;
            }
        } else {
            return false;
        }
    }
    if (ptr != nullptr) {
        aclError free_err = api.rtFree(ptr);
        if (!check_acl(free_err, "aclrtFree staging buffer", err_buf, err_cap)) {
            return false;
        }
        ptr = nullptr;
        cap_bytes = 0;
    }
    void* next = nullptr;
    aclError err = api.rtMalloc(&next, target, ACL_MEM_MALLOC_HUGE_FIRST);
    if (err != ACL_SUCCESS || next == nullptr) {
        check_acl(err, "aclrtMalloc", err_buf, err_cap);
        return false;
    }
    ptr = next;
    cap_bytes = target;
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

void unpack_bed2bit_slice_to_f32(
    const uint8_t* packed,
    uint32_t bytes_per_snp,
    uint32_t byte_offset,
    uint32_t m_rows,
    uint32_t cur_n,
    const float* lut4,
    float* dst
) {
    const uint32_t full_bytes = cur_n >> 2;
    const uint32_t rem = cur_n & 3u;
    for (uint32_t r = 0u; r < m_rows; ++r) {
        const uint8_t* src_row = packed + static_cast<size_t>(r) * static_cast<size_t>(bytes_per_snp) + byte_offset;
        const float* lut = lut4 + static_cast<size_t>(r) * 4u;
        float* dst_row = dst + static_cast<size_t>(r) * static_cast<size_t>(cur_n);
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

bool fvlmm_ascend_stage_timing_enabled() {
    const char* raw = std::getenv("JX_FVLMM_BED_STAGE_TIMING");
    if (!raw || raw[0] == '\0') return false;
    return !(raw[0] == '0' || raw[0] == 'f' || raw[0] == 'F' || raw[0] == 'n' || raw[0] == 'N');
}

uint32_t round_up_u32(uint32_t x, uint32_t align) {
    return ((x + align - 1u) / align) * align;
}

void unpack_bed2bit_to_f32_strided(
    const uint8_t* packed,
    uint32_t bytes_per_snp,
    const uint32_t* row_indices,
    uint32_t row_start,
    uint32_t m_rows,
    uint32_t m_pad,
    uint32_t n,
    uint32_t row_stride,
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
        float* dst_row = dst + static_cast<size_t>(r) * static_cast<size_t>(row_stride);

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
        for (uint32_t c = n; c < row_stride; ++c) {
            dst_row[c] = 0.0f;
        }
    }
    if (m_pad > m_rows) {
        std::memset(
            dst + static_cast<size_t>(m_rows) * static_cast<size_t>(row_stride),
            0,
            static_cast<size_t>(m_pad - m_rows) * static_cast<size_t>(row_stride) * sizeof(float)
        );
    }
}

uint32_t choose_panel_slab_rows(uint32_t n, size_t elem_bytes) {
    constexpr size_t MAX_PANEL_BYTES = 128u * 1024u * 1024u;
    const size_t row_bytes = std::max<size_t>(static_cast<size_t>(n) * elem_bytes, 4u);
    const size_t rows = std::max<size_t>(64u, MAX_PANEL_BYTES / row_bytes);
    return static_cast<uint32_t>(std::min<size_t>(rows, 262144u));
}

// Dynamically scale panel slab budget up to max_panel_bytes when free HBM and
// JX_VRAM_LIMIT_BYTES (-vram-limit) permit. Prevents tiny 64-row slabs and thousands
// of aclnn*GetWorkspaceSize dispatches on large-N cohorts (e.g. N=500,000).
uint32_t choose_adaptive_panel_slab_rows(
    const AscendApi& api,
    size_t existing_panel_cap,
    uint32_t n,
    size_t elem_bytes,
    uint32_t panel_copies = 1u,
    size_t max_panel_bytes = 1024u * 1024u * 1024u,
    size_t extra_reserve_bytes = 0u,
    const char* panel_mib_env_override = nullptr
) {
    constexpr size_t MIN_PANEL_BYTES = 128u * 1024u * 1024u;
    constexpr uint64_t HEADROOM_BYTES = 2ull * 1024ull * 1024ull * 1024ull;
    size_t target_bytes = MIN_PANEL_BYTES;

    uint64_t free_mem = 0u;
    uint64_t total_mem = 0u;
    const bool has_mem = ascend_query_device_mem(api, free_mem, total_mem);
    uint64_t effective_free = free_mem;
    uint64_t vram_limit = 0u;
    if (const char* raw_lim = std::getenv("JX_VRAM_LIMIT_BYTES"); raw_lim && raw_lim[0] != '\0') {
        char* endp = nullptr;
        const unsigned long long parsed = std::strtoull(raw_lim, &endp, 10);
        if (endp != raw_lim && parsed > 0ull) {
            vram_limit = static_cast<uint64_t>(parsed);
        }
    }
    if (has_mem && vram_limit > 0u) {
        const uint64_t used_mem = (total_mem > free_mem) ? (total_mem - free_mem) : 0u;
        const uint64_t vram_rem = (vram_limit > used_mem) ? (vram_limit - used_mem) : 0u;
        effective_free = std::min<uint64_t>(effective_free, vram_rem);
    }
    const uint64_t avail_with_owned = effective_free + static_cast<uint64_t>(existing_panel_cap);
    const uint64_t reserve_bytes = HEADROOM_BYTES + static_cast<uint64_t>(extra_reserve_bytes);

    const char* raw_panel_env = (panel_mib_env_override && panel_mib_env_override[0] != '\0')
        ? std::getenv(panel_mib_env_override)
        : nullptr;
    if (!raw_panel_env || raw_panel_env[0] == '\0') {
        raw_panel_env = std::getenv("JX_ASCEND_PANEL_MIB");
    }
    if (const char* raw = raw_panel_env; raw && raw[0] != '\0') {
        const long mib = std::atol(raw);
        if (mib >= 64L && mib <= 8192L) {
            target_bytes = static_cast<size_t>(mib) * 1024u * 1024u;
        }
        if (has_mem && vram_limit > 0u) {
            const uint64_t max_allowed = (avail_with_owned > reserve_bytes)
                ? std::max<uint64_t>(MIN_PANEL_BYTES, (avail_with_owned - reserve_bytes) / 2u)
                : static_cast<uint64_t>(MIN_PANEL_BYTES);
            target_bytes = static_cast<size_t>(std::min<uint64_t>(target_bytes, max_allowed));
        }
    } else if (has_mem && avail_with_owned > reserve_bytes + MIN_PANEL_BYTES) {
        // Keep at least 2 GiB + extra_reserve_bytes headroom for aclnn workspaces & buffers,
        // and cap panel buffer at 25% of remaining free HBM (+ already-owned cap).
        const uint64_t usable = (avail_with_owned - reserve_bytes) / 4u;
        target_bytes = static_cast<size_t>(std::min<uint64_t>(
            std::max<uint64_t>(MIN_PANEL_BYTES, usable),
            static_cast<uint64_t>(max_panel_bytes)
        ));
    }
    const size_t copies = std::max<size_t>(1u, static_cast<size_t>(panel_copies));
    const size_t row_bytes = std::max<size_t>(static_cast<size_t>(n) * elem_bytes * copies, 4u);
    // Honor the actual byte budget without forcing a 64-row floor (which would overshoot
    // 96 MiB on N=500k or 128 MiB on N=1M).
    const size_t rows = std::max<size_t>(1u, target_bytes / row_bytes);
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

aclTensor* make_2d_strided_tensor(
    const AscendApi& api,
    void* data,
    int64_t rows,
    int64_t cols,
    int64_t ld,
    int64_t storage_rows,
    int64_t offset,
    aclDataType dtype
) {
    const int64_t view_dims[2] = { rows, cols };
    const int64_t stride[2] = { ld, 1 };
    const int64_t storage_dims[2] = { storage_rows, ld };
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

static bool sync_stream_checked(
    const AscendApi& api,
    aclrtStream stream,
    bool& stream_poisoned,
    const char* context,
    char* err_buf,
    size_t err_cap
) {
    if (!check_acl(api.rtSynchronizeStream(stream), context, err_buf, err_cap)) {
        stream_poisoned = true;
        return false;
    }
    return true;
}

static bool ensure_stream_workspace(
    const AscendApi& api,
    int32_t device_id,
    aclrtStream stream,
    bool& stream_poisoned,
    void*& ptr,
    size_t& cap,
    size_t bytes,
    char* err_buf,
    size_t err_cap,
    size_t max_allowed_bytes = 0u
) {
    const size_t alloc_bytes = (bytes > 0u) ? std::max<size_t>(bytes, 64u) : 0u;
    if (max_allowed_bytes > 0u && alloc_bytes > max_allowed_bytes) {
        write_err(err_buf, err_cap, "Ascend operator workspace exceeds approved memory budget");
        return false;
    }
    // If an already-retained workspace exceeds the current call's budget cap, sync and
    // shrink/free it safely before reusing so retained device memory stays within cap.
    if (max_allowed_bytes > 0u && ptr != nullptr && cap > max_allowed_bytes) {
        if (!sync_stream_checked(api, stream, stream_poisoned, "sync before workspace shrink", err_buf, err_cap)) {
            return false;
        }
        std::lock_guard<std::mutex> alloc_lock(ascend_device_alloc_mutex(device_id));
        if (!check_acl(api.rtFree(ptr), "aclrtFree oversized workspace", err_buf, err_cap)) {
            return false;
        }
        ptr = nullptr;
        cap = 0u;
    }
    if (bytes == 0u) return true;
    if (ptr != nullptr && cap >= alloc_bytes) {
        return true;
    }
    // Operators on this stream can reuse the same workspace in order. Growing
    // it frees the previous allocation, so wait for its last user first.
    if (ptr && cap < alloc_bytes &&
        !sync_stream_checked(api, stream, stream_poisoned, "sync before workspace growth", err_buf, err_cap)) {
        return false;
    }
    return ensure_device_buffer(api, device_id, ptr, cap, bytes, err_buf, err_cap, max_allowed_bytes);
}

bool run_mm_op(
    const AscendApi& api,
    int32_t device_id,
    aclrtStream stream,
    bool& stream_poisoned,
    void*& ws_ptr,
    size_t& ws_cap,
    const aclTensor* mat_a,
    const aclTensor* mat_b,
    aclTensor* mat_c,
    bool accumulate,
    int8_t cube_math_type,
    char* err_buf,
    size_t err_cap,
    size_t max_ws_bytes = 0u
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
        if (!ensure_stream_workspace(api, device_id, stream, stream_poisoned, ws_ptr, ws_cap,
                                     static_cast<size_t>(ws_size), err_buf, err_cap, max_ws_bytes)) {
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
    if (ok && (ws_size > 0u || (max_ws_bytes > 0u && ws_ptr != nullptr && ws_cap > max_ws_bytes))) {
        ok = ensure_stream_workspace(api, device_id, stream, stream_poisoned, ws_ptr, ws_cap,
                                     static_cast<size_t>(ws_size), err_buf, err_cap, max_ws_bytes);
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

static void sim_pinned_host_step(
    size_t& cur_cap,
    size_t need_bytes
) {
    const size_t alloc_bytes = std::max<size_t>(need_bytes, 64u);
    if (cur_cap < alloc_bytes) {
        cur_cap = std::max(alloc_bytes, cur_cap + (cur_cap >> 2));
    }
}

} // namespace

// =============================================================================
// Context & Handle Structs
// =============================================================================

struct AscendFvlmmMergedRhsCache {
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

// Lightweight persistent worker pool to avoid per-tile pthread create/join.
struct AscendWorkerPool {
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<std::thread> workers;
    std::function<void(size_t, size_t)> current_fn;
    size_t total_items = 0u;
    size_t active_threads = 0u;
    uint64_t generation = 0u;
    size_t remaining = 0u;
    bool stop = false;

    ~AscendWorkerPool() {
        shutdown();
    }

    void ensure_started(size_t max_threads) {
        if (!workers.empty() || max_threads <= 1u) return;
        const size_t n_bg = max_threads - 1u;
        workers.reserve(n_bg);
        for (size_t tid = 1u; tid <= n_bg; ++tid) {
            workers.emplace_back([this, tid]() {
                uint64_t seen_gen = 0u;
                for (;;) {
                    std::function<void(size_t, size_t)> fn;
                    size_t n_items = 0u;
                    size_t n_thr = 0u;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return stop || generation != seen_gen; });
                        if (stop) return;
                        seen_gen = generation;
                        fn = current_fn;
                        n_items = total_items;
                        n_thr = active_threads;
                    }
                    if (tid < n_thr) {
                        const size_t chunk = (n_items + n_thr - 1u) / n_thr;
                        const size_t begin = tid * chunk;
                        if (begin < n_items) {
                            const size_t end = std::min(n_items, begin + chunk);
                            fn(begin, end);
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--remaining == 0u) {
                            cv_done.notify_one();
                        }
                    }
                }
            });
        }
    }

    void parallel_for(size_t n_items, size_t max_threads, const std::function<void(size_t, size_t)>& fn) {
        if (n_items == 0u) return;
        const size_t n_thr = std::min(n_items, max_threads);
        if (n_thr <= 1u) {
            fn(0u, n_items);
            return;
        }
        ensure_started(max_threads);
        const size_t eff_thr = std::min(n_thr, workers.size() + 1u);
        if (eff_thr <= 1u) {
            fn(0u, n_items);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            current_fn = fn;
            total_items = n_items;
            active_threads = eff_thr;
            remaining = workers.size();
            ++generation;
        }
        cv_work.notify_all();
        const size_t chunk = (n_items + eff_thr - 1u) / eff_thr;
        fn(0u, std::min(n_items, chunk));
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return remaining == 0u; });
            current_fn = nullptr;
        }
    }

    void shutdown() {
        if (workers.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
        workers.clear();
    }
};

struct JxAscendBed2BitCtx {
    int32_t device_id = 0;
    aclrtContext acl_ctx = nullptr;
    aclrtStream stream = nullptr;
    std::string device_name;
    uint64_t max_working_set_bytes = 0;
    int8_t cube_math_type = CUBE_MATH_KEEP_DTYPE;

    mutable std::mutex staging_mu;
    bool stream_poisoned = false;
    bool async_cleanup_failed = false;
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
    void* buf_packed = nullptr;
    size_t cap_packed = 0;
    void* buf_luts = nullptr;
    size_t cap_luts = 0;
    AscendFvlmmMergedRhsCache fvlmm_merged_rhs;

    // Pinned host staging buffers for fast DMA H2D / D2H.
    void* host_panel = nullptr;
    size_t cap_host_panel = 0;
    void* host_packed = nullptr;
    size_t cap_host_packed = 0;
    void* host_luts = nullptr;
    size_t cap_host_luts = 0;
    void* host_t = nullptr;
    size_t cap_host_t = 0;
    void* host_y = nullptr;
    size_t cap_host_y = 0;
    void* host_d = nullptr;
    size_t cap_host_d = 0;
    void* host_grm = nullptr;
    size_t cap_host_grm = 0;

    // Persistent ARM worker pool & double-buffer events for max6_pair_blocks.
    AscendWorkerPool worker_pool;
    aclrtEvent ev_max6_d2h[2] = {nullptr, nullptr};

    // Resident panel cache metadata for Reduce -> Refine reuse in buf_panel.
    bool max6_panel_cache_valid = false;
    const uint64_t* max6_panel_cache_bits_ptr = nullptr;
    const float* max6_panel_cache_y_ptr = nullptr;
    uint32_t max6_panel_cache_m_rows = 0u;
    uint32_t max6_panel_cache_row_words = 0u;
    uint32_t max6_panel_cache_n = 0u;
    uint32_t max6_panel_cache_super_rows = 0u;
    uint64_t max6_panel_cache_fingerprint = 0ull;
    size_t max6_panel_cache_cap_panel = 0u;

    uint64_t retained_staging_bytes_locked() const {
        return static_cast<uint64_t>(cap_panel)
            + static_cast<uint64_t>(cap_panel_fp16)
            + static_cast<uint64_t>(cap_v)
            + static_cast<uint64_t>(cap_t)
            + static_cast<uint64_t>(cap_y)
            + static_cast<uint64_t>(cap_out)
            + static_cast<uint64_t>(cap_d_vec)
            + static_cast<uint64_t>(cap_grm_out)
            + static_cast<uint64_t>(cap_workspace)
            + static_cast<uint64_t>(cap_packed)
            + static_cast<uint64_t>(cap_luts)
            + static_cast<uint64_t>(fvlmm_merged_rhs.cap);
    }
};

struct JxAscendRhsColStrip {
    uint32_t col_start = 0;
    uint32_t col_len = 0;
    uint32_t row_start = 0; // aligned down to multiple of 16 for Cube alignment
    uint32_t row_len = 0;
};

struct JxAscendRhsMatrix {
    JxAscendBed2BitCtx* ctx = nullptr;
    void* buf = nullptr;
    void* buf_cm = nullptr; // Pre-transposed [k, n] for zero-transpose fused Fwd (k = 2..16)
    uint64_t version_id = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    std::vector<float> host_data;
    std::vector<JxAscendRhsColStrip> mm_strips;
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
    // Optional NPU-resident compact 2-bit buffers used by the Ascend C unpack kernel.
    void* d_packed = nullptr;
    void* d_luts = nullptr;
    void* d_row_idx = nullptr;
    size_t d_packed_bytes = 0;
    size_t d_luts_bytes = 0;
    size_t d_row_idx_bytes = 0;
    // Optional NPU-resident unpacked f32 matrix when it fits cleanly in HBM.
    bool allow_dense_f32_materialize = true;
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
    void* buf_packed = nullptr;
    size_t cap_packed = 0;
    void* buf_luts = nullptr;
    size_t cap_luts = 0;
    AscendFvlmmMergedRhsCache merged_rhs;

    void* host_panel = nullptr;
    size_t cap_host_panel = 0;
    void* host_packed = nullptr;
    size_t cap_host_packed = 0;
    void* host_luts = nullptr;
    size_t cap_host_luts = 0;
    void* host_d = nullptr;
    size_t cap_host_d = 0;
    void* host_proj = nullptr;
    size_t cap_host_proj = 0;

    bool in_flight = false;
    bool poisoned = false;
    bool timing_recorded = false;
    aclrtEvent ev_start = nullptr;
    aclrtEvent ev_h2d = nullptr;
    aclrtEvent ev_unpack = nullptr;
    aclrtEvent ev_mm = nullptr;
    aclrtEvent ev_sumsq = nullptr;
    aclrtEvent ev_end = nullptr;
    uint32_t m_rows = 0;
    uint32_t proj_k = 0;
};

struct JxAscendFvlmmAsync {
    JxAscendBed2BitCtx* ctx = nullptr;
    JxAscendFvlmmAsyncSlot slots[2];
    double timing_h2d_ms = 0.0;
    double timing_unpack_ms = 0.0;
    double timing_mm_ms = 0.0;
    double timing_sumsq_ms = 0.0;
    double timing_proj_d2h_ms = 0.0;
    double timing_total_ms = 0.0;
    uint64_t timing_chunks = 0;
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
    bool use_unpack_kernel = false;
    size_t grm_bytes = 0;
    void* buf_panel = nullptr;
    void* buf_panel_fp16 = nullptr;
    void* buf_packed = nullptr;
    void* buf_luts = nullptr;
    void* buf_grm_out = nullptr;
    void* host_panel = nullptr;
    void* host_packed = nullptr;
    void* host_luts = nullptr;
    void* host_grm = nullptr;
};

static bool bind_ctx(const AscendApi& api, const JxAscendBed2BitCtx* ctx, char* err_buf, size_t err_cap) {
    if (!ctx || !ctx->acl_ctx) {
        write_err(err_buf, err_cap, "Null Ascend context");
        return false;
    }
    return check_acl(api.rtSetCurrentContext(ctx->acl_ctx), "aclrtSetCurrentContext", err_buf, err_cap);
}

static bool check_stream_usable(
    bool stream_poisoned,
    const char* context,
    char* err_buf,
    size_t err_cap
) {
    if (!stream_poisoned) return true;
    write_err(
        err_buf, err_cap,
        std::string("Ascend ") + context + " aborted: previous stream drain failed; staging buffers cannot be reused"
    );
    return false;
}

static void drain_enqueued_on_error(
    const AscendApi& api,
    aclrtStream stream,
    bool& stream_poisoned
) {
    if (!stream || stream_poisoned) return;
    if (api.rtSynchronizeStream(stream) != ACL_SUCCESS) {
        stream_poisoned = true;
    }
}

// Stages a compact 2-bit slab + LUTs into pinned host memory, uploads via async H2D
// (~16x smaller than FP32), and launches the Ascend C on-device unpack kernel into buf_panel.
static bool enqueue_stream_packed_unpack_slab(
    const AscendApi& api,
    aclrtStream stream,
    void* buf_packed,
    void* buf_luts,
    void* host_packed,
    void* host_luts,
    void* buf_panel,
    const uint8_t* packed,
    const uint32_t* row_indices,
    const float* lut4,
    uint32_t row_start,
    uint32_t cur_m,
    uint32_t n,
    uint32_t bytes_per_snp,
    uint32_t unpack_blocks,
    bool& stream_has_pending,
    const char* context,
    char* err_buf,
    size_t err_cap
) {
    const size_t cur_packed_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(bytes_per_snp);
    const size_t cur_luts_bytes = static_cast<size_t>(cur_m) * 4u * sizeof(float);
    if (!row_indices) {
        std::memcpy(
            host_packed,
            packed + static_cast<size_t>(row_start) * static_cast<size_t>(bytes_per_snp),
            cur_packed_bytes
        );
    } else {
        uint8_t* dst = static_cast<uint8_t*>(host_packed);
        for (uint32_t r = 0u; r < cur_m; ++r) {
            const uint32_t src_r = row_indices[row_start + r];
            std::memcpy(
                dst + static_cast<size_t>(r) * static_cast<size_t>(bytes_per_snp),
                packed + static_cast<size_t>(src_r) * static_cast<size_t>(bytes_per_snp),
                bytes_per_snp
            );
        }
    }
    std::memcpy(
        host_luts,
        lut4 + static_cast<size_t>(row_start) * 4u,
        cur_luts_bytes
    );
    if (!check_acl(
            api.rtMemcpyAsync(buf_packed, cur_packed_bytes, host_packed, cur_packed_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream),
            context, err_buf, err_cap)) {
        return false;
    }
    stream_has_pending = true;
    if (!check_acl(
            api.rtMemcpyAsync(buf_luts, cur_luts_bytes, host_luts, cur_luts_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream),
            context, err_buf, err_cap)) {
        return false;
    }
    const int urc = api.unpackBed2BitF32(
        stream,
        static_cast<const uint8_t*>(buf_packed),
        static_cast<const float*>(buf_luts),
        nullptr,
        static_cast<float*>(buf_panel),
        0u,
        cur_m,
        n,
        bytes_per_snp,
        unpack_blocks
    );
    if (urc != 0) {
        write_err(err_buf, err_cap, std::string("Ascend C unpack kernel failed in ") + context + " (rc=" + std::to_string(urc) + ")");
        return false;
    }
    return true;
}

static bool query_live_hbm(
    const AscendApi& api,
    const JxAscendBed2BitCtx* ctx,
    uint64_t& out_free,
    uint64_t& out_total
) {
    if (!ctx || !ctx->acl_ctx) return false;
    if (api.rtSetCurrentContext(ctx->acl_ctx) != ACL_SUCCESS) return false;
    return ascend_query_device_mem(api, out_free, out_total);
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
static bool ascend_can_materialize_dense_f32(
    const AscendApi& api,
    const JxAscendBed2BitCtx* ctx,
    uint32_t m_rows,
    uint32_t n,
    uint64_t* out_dense_bytes
) {
    const uint64_t dense_bytes_u64 =
        static_cast<uint64_t>(m_rows) * static_cast<uint64_t>(n) * sizeof(float);
    if (out_dense_bytes) *out_dense_bytes = dense_bytes_u64;
    constexpr uint64_t MAX_RESIDENT_DENSE_BYTES = 4ull * 1024ull * 1024ull * 1024ull;
    if (dense_bytes_u64 == 0u || dense_bytes_u64 > MAX_RESIDENT_DENSE_BYTES) {
        return false;
    }
    uint64_t free_mem = 0u;
    uint64_t total_mem = 0u;
    if (!query_live_hbm(api, ctx, free_mem, total_mem) || dense_bytes_u64 > (free_mem / 3u)) {
        return false;
    }
    const uint64_t usable_free = ascend_usable_95pct_bytes(free_mem);
    return usable_free > 0u && dense_bytes_u64 <= usable_free;
}

static bool free_workspace_locked(
    const AscendApi& api,
    JxAscendBed2BitCtx* ctx,
    const char* sync_context,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx->buf_workspace) return true;
    if (!sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, sync_context, err_buf, err_cap)) {
        return false;
    }
    std::lock_guard<std::mutex> alloc_lock(ascend_device_alloc_mutex(ctx->device_id));
    if (!check_acl(api.rtFree(ctx->buf_workspace), "aclrtFree oversized workspace", err_buf, err_cap)) {
        return false;
    }
    ctx->buf_workspace = nullptr;
    ctx->cap_workspace = 0u;
    return true;
}

static void maybe_materialize_dense_f32_locked(
    const AscendApi& api,
    JxAscendBed2BitCtx* ctx,
    const JxAscendPackedMatrix* mat,
    uint64_t staging_budget_cap_bytes = 0u,
    uint64_t min_extra_staging_bytes = 0u
) {
    if (ctx->stream_poisoned || !mat->allow_dense_f32_materialize || mat->d_packed != nullptr || api.has_unpack_kernel || mat->dense_attempted || mat->buf_dense_f32 != nullptr) return;
    mat->dense_attempted = true;

    const uint64_t dense_bytes_u64 =
        static_cast<uint64_t>(mat->m_rows) * static_cast<uint64_t>(mat->n) * sizeof(float);
    constexpr uint64_t MAX_RESIDENT_DENSE_BYTES = 4ull * 1024ull * 1024ull * 1024ull;
    if (dense_bytes_u64 == 0u || dense_bytes_u64 > MAX_RESIDENT_DENSE_BYTES) {
        return;
    }
    if (staging_budget_cap_bytes > 0u) {
        const uint64_t non_ws_retained = ctx->retained_staging_bytes_locked()
            - static_cast<uint64_t>(ctx->cap_workspace);
        if (dense_bytes_u64 > staging_budget_cap_bytes ||
            non_ws_retained > staging_budget_cap_bytes - dense_bytes_u64 ||
            min_extra_staging_bytes > staging_budget_cap_bytes - dense_bytes_u64 - non_ws_retained) {
            return;
        }
        if (ctx->buf_workspace != nullptr &&
            static_cast<uint64_t>(ctx->cap_workspace) > staging_budget_cap_bytes - dense_bytes_u64 - non_ws_retained) {
            char tmp_ws_err[256] = {0};
            if (!free_workspace_locked(api, ctx, "sync before dense materialize workspace shrink", tmp_ws_err, sizeof(tmp_ws_err))) {
                return;
            }
        }
    }
    uint64_t free_mem = 0u;
    uint64_t total_mem = 0u;
    if (!query_live_hbm(api, ctx, free_mem, total_mem) || dense_bytes_u64 > (free_mem / 3u)) {
        return;
    }
    void* d_dense = nullptr;
    {
        std::lock_guard<std::mutex> alloc_lock(ascend_device_alloc_mutex(ctx->device_id));
        char guard_err[128] = {0};
        if (!ascend_check_hbm_budget_delta(api, static_cast<size_t>(dense_bytes_u64), guard_err, sizeof(guard_err))) {
            return;
        }
        if (api.rtMalloc(&d_dense, static_cast<size_t>(dense_bytes_u64), ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
            !d_dense) {
            return;
        }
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
    const JxAscendPackedMatrix* resident_hbm_packed,
    uint64_t staging_budget_cap_bytes,
    char* err_buf,
    size_t err_cap
) {
    if (!check_stream_usable(ctx->stream_poisoned, "ztz", err_buf, err_cap)) {
        return -2;
    }
    static const bool ztz_timing = []() {
        const char* raw = std::getenv("JX_ASCEND_ZTZ_TIMING");
        return raw && (raw[0] == '1' || raw[0] == 't' || raw[0] == 'T' || raw[0] == 'y' || raw[0] == 'Y');
    }();
    const auto ztz_wall_t0 = ztz_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const bool allow_fused_ztz = should_use_ascend_fused_ztz(api, n, k);
    const bool use_resident_fused_ztz = (
        resident_dense_f32 == nullptr &&
        resident_hbm_packed != nullptr &&
        resident_hbm_packed->d_packed != nullptr &&
        resident_hbm_packed->d_luts != nullptr &&
        allow_fused_ztz
    );
    const bool use_stream_fused_ztz = (
        resident_dense_f32 == nullptr &&
        resident_hbm_packed == nullptr &&
        packed != nullptr &&
        lut4 != nullptr &&
        allow_fused_ztz
    );
    if (use_resident_fused_ztz || use_stream_fused_ztz) {
        const uint32_t blocks = parse_ascend_unpack_blocks_env();
        constexpr size_t MAX_FUSED_T_BYTES = 128u * 1024u * 1024u;
        constexpr size_t MAX_STREAM_FUSED_PACKED_BYTES = 128u * 1024u * 1024u;
        const size_t row_t_bytes = static_cast<size_t>(k) * sizeof(float);
        uint32_t fused_slab_cap = 0u;
        if (use_resident_fused_ztz) {
            fused_slab_cap = std::min<uint32_t>(
                m_rows,
                static_cast<uint32_t>(std::max<size_t>(1024u, MAX_FUSED_T_BYTES / std::max<size_t>(row_t_bytes, 4u)))
            );
        } else {
            const size_t max_rows_by_packed = std::max<size_t>(
                64u,
                MAX_STREAM_FUSED_PACKED_BYTES / std::max<size_t>(bytes_per_snp, 1u)
            );
            fused_slab_cap = std::min<uint32_t>(m_rows, static_cast<uint32_t>(max_rows_by_packed));
        }
        const size_t v_bytes = static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(float);
        const size_t y_bytes = v_bytes;
        size_t t_bytes = static_cast<size_t>(fused_slab_cap) * row_t_bytes;
        size_t packed_slab_bytes = use_stream_fused_ztz
            ? static_cast<size_t>(fused_slab_cap) * static_cast<size_t>(bytes_per_snp)
            : 0u;
        size_t luts_slab_bytes = use_stream_fused_ztz
            ? static_cast<size_t>(fused_slab_cap) * 4u * sizeof(float)
            : 0u;

        auto non_ws_min_cap = [](size_t cur_cap, size_t need_bytes) -> uint64_t {
            return static_cast<uint64_t>(std::max(cur_cap, std::max<size_t>(need_bytes, 64u)));
        };
        auto min_non_ws_fused = [&]() -> uint64_t {
            const uint64_t fixed_non_ws = static_cast<uint64_t>(ctx->cap_panel)
                + static_cast<uint64_t>(ctx->cap_panel_fp16)
                + static_cast<uint64_t>(ctx->cap_out)
                + static_cast<uint64_t>(ctx->cap_d_vec)
                + static_cast<uint64_t>(ctx->cap_grm_out)
                + static_cast<uint64_t>(ctx->fvlmm_merged_rhs.cap);
            const uint64_t packed_need = use_stream_fused_ztz
                ? non_ws_min_cap(ctx->cap_packed, packed_slab_bytes)
                : static_cast<uint64_t>(ctx->cap_packed);
            const uint64_t luts_need = use_stream_fused_ztz
                ? non_ws_min_cap(ctx->cap_luts, luts_slab_bytes)
                : static_cast<uint64_t>(ctx->cap_luts);
            return fixed_non_ws
                + packed_need
                + luts_need
                + non_ws_min_cap(ctx->cap_v, v_bytes)
                + non_ws_min_cap(ctx->cap_t, t_bytes)
                + non_ws_min_cap(ctx->cap_y, y_bytes);
        };
        bool fused_budget_ok = true;
        if (staging_budget_cap_bytes > 0u) {
            uint64_t min_non_ws = min_non_ws_fused();
            if (use_resident_fused_ztz) {
                if (min_non_ws > staging_budget_cap_bytes && fused_slab_cap > 4096u) {
                    fused_slab_cap = std::min<uint32_t>(m_rows, 4096u);
                    t_bytes = static_cast<size_t>(fused_slab_cap) * row_t_bytes;
                    min_non_ws = min_non_ws_fused();
                }
            } else {
                while (min_non_ws > staging_budget_cap_bytes && fused_slab_cap > 64u) {
                    fused_slab_cap = std::max<uint32_t>(64u, fused_slab_cap / 2u);
                    t_bytes = static_cast<size_t>(fused_slab_cap) * row_t_bytes;
                    packed_slab_bytes = static_cast<size_t>(fused_slab_cap) * static_cast<size_t>(bytes_per_snp);
                    luts_slab_bytes = static_cast<size_t>(fused_slab_cap) * 4u * sizeof(float);
                    min_non_ws = min_non_ws_fused();
                }
            }
            if (min_non_ws > staging_budget_cap_bytes) {
                if (use_stream_fused_ztz) {
                    // Fall back to standard stream_unpack when staging budget is too tight.
                    fused_budget_ok = false;
                } else {
                    write_err(err_buf, err_cap, "Ascend device staging exceeds approved memory budget");
                    return -4;
                }
            }
            if (fused_budget_ok && ctx->buf_workspace != nullptr &&
                static_cast<uint64_t>(ctx->cap_workspace) > staging_budget_cap_bytes - min_non_ws) {
                if (!free_workspace_locked(api, ctx, "sync before fused ztz workspace shrink", err_buf, err_cap)) {
                    return -4;
                }
            }
        }
        if (fused_budget_ok) {
            auto ensure_fused_buf = [&](void*& ptr, size_t& cap, size_t need) -> bool {
                size_t max_cap = 0u;
                if (staging_budget_cap_bytes > 0u) {
                    const uint64_t other_min = min_non_ws_fused() - non_ws_min_cap(cap, need)
                        + static_cast<uint64_t>(ctx->cap_workspace);
                    if (other_min >= staging_budget_cap_bytes) {
                        write_err(err_buf, err_cap, "Ascend device staging exceeds approved memory budget");
                        return false;
                    }
                    max_cap = static_cast<size_t>(std::min<uint64_t>(staging_budget_cap_bytes - other_min, SIZE_MAX));
                }
                return ensure_device_buffer(api, ctx->device_id, ptr, cap, need, err_buf, err_cap, max_cap);
            };
            if (!ensure_fused_buf(ctx->buf_v, ctx->cap_v, v_bytes) ||
                !ensure_fused_buf(ctx->buf_t, ctx->cap_t, t_bytes) ||
                !ensure_fused_buf(ctx->buf_y, ctx->cap_y, y_bytes) ||
                !ensure_pinned_host_buffer(api, ctx->host_y, ctx->cap_host_y, y_bytes, err_buf, err_cap)) {
                return -4;
            }
            if (use_stream_fused_ztz) {
                if (!ensure_fused_buf(ctx->buf_packed, ctx->cap_packed, packed_slab_bytes) ||
                    !ensure_fused_buf(ctx->buf_luts, ctx->cap_luts, luts_slab_bytes) ||
                    !ensure_pinned_host_buffer(api, ctx->host_packed, ctx->cap_host_packed, packed_slab_bytes, err_buf, err_cap) ||
                    !ensure_pinned_host_buffer(api, ctx->host_luts, ctx->cap_host_luts, luts_slab_bytes, err_buf, err_cap)) {
                    return -4;
                }
            }

            const float* v_upload_ptr = v_rm;
            std::vector<float> v_cm;
            if (k > 1u) {
                v_cm.resize(static_cast<size_t>(n) * static_cast<size_t>(k));
                for (uint32_t s = 0u; s < n; ++s) {
                    const float* src_row = v_rm + static_cast<size_t>(s) * static_cast<size_t>(k);
                    for (uint32_t c = 0u; c < k; ++c) {
                        v_cm[static_cast<size_t>(c) * static_cast<size_t>(n) + static_cast<size_t>(s)] = src_row[c];
                    }
                }
                v_upload_ptr = v_cm.data();
            }
            if (!check_acl(api.rtMemcpy(ctx->buf_v, v_bytes, v_upload_ptr, v_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D V in fused ztz", err_buf, err_cap)) {
                return -5;
            }

            for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += fused_slab_cap) {
                const uint32_t cur_m = std::min(fused_slab_cap, m_rows - slab_start);
                const uint8_t* d_packed = nullptr;
                const float* d_luts = nullptr;
                const uint32_t* d_ridx = nullptr;
                uint32_t kernel_row_start = slab_start;
                if (use_resident_fused_ztz) {
                    d_packed = static_cast<const uint8_t*>(resident_hbm_packed->d_packed);
                    d_luts = static_cast<const float*>(resident_hbm_packed->d_luts);
                    d_ridx = static_cast<const uint32_t*>(resident_hbm_packed->d_row_idx);
                } else {
                    if (slab_start > 0u) {
                        // Ensure previous slab finished reading host_packed/host_luts before reuse.
                        if (!sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync stream_fused slab", err_buf, err_cap)) {
                            return -8;
                        }
                    }
                    const size_t cur_packed_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(bytes_per_snp);
                    const size_t cur_luts_bytes = static_cast<size_t>(cur_m) * 4u * sizeof(float);
                    if (!row_indices) {
                        std::memcpy(
                            ctx->host_packed,
                            packed + static_cast<size_t>(slab_start) * static_cast<size_t>(bytes_per_snp),
                            cur_packed_bytes
                        );
                    } else {
                        uint8_t* dst = static_cast<uint8_t*>(ctx->host_packed);
                        for (uint32_t r = 0u; r < cur_m; ++r) {
                            const uint32_t src_r = row_indices[slab_start + r];
                            std::memcpy(
                                dst + static_cast<size_t>(r) * static_cast<size_t>(bytes_per_snp),
                                packed + static_cast<size_t>(src_r) * static_cast<size_t>(bytes_per_snp),
                                bytes_per_snp
                            );
                        }
                    }
                    std::memcpy(
                        ctx->host_luts,
                        lut4 + static_cast<size_t>(slab_start) * 4u,
                        cur_luts_bytes
                    );
                    if (!check_acl(
                            api.rtMemcpyAsync(ctx->buf_packed, cur_packed_bytes, ctx->host_packed, cur_packed_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream),
                            "H2D packed in stream fused ztz", err_buf, err_cap) ||
                        !check_acl(
                            api.rtMemcpyAsync(ctx->buf_luts, cur_luts_bytes, ctx->host_luts, cur_luts_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream),
                            "H2D luts in stream fused ztz", err_buf, err_cap)) {
                        drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
                        return -5;
                    }
                    d_packed = static_cast<const uint8_t*>(ctx->buf_packed);
                    d_luts = static_cast<const float*>(ctx->buf_luts);
                    d_ridx = nullptr;
                    kernel_row_start = 0u;
                }
                const int frc = api.bed2bitGemmFwdF32(
                    ctx->stream, d_packed, d_luts, d_ridx,
                    static_cast<const float*>(ctx->buf_v),
                    static_cast<float*>(ctx->buf_t),
                    kernel_row_start, cur_m, n, k, bytes_per_snp, blocks
                );
                if (frc != 0) {
                    drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
                    write_err(err_buf, err_cap, "Ascend C fused ztz fwd kernel failed (rc=" + std::to_string(frc) + ")");
                    return -7;
                }
                const uint32_t adj_accumulate = (slab_start > 0u) ? 1u : 0u;
                const int arc = api.bed2bitGemmAdjF32(
                    ctx->stream, d_packed, d_luts, d_ridx,
                    static_cast<const float*>(ctx->buf_t),
                    static_cast<float*>(ctx->buf_y),
                    kernel_row_start, cur_m, n, k, bytes_per_snp, blocks, adj_accumulate
                );
                if (arc != 0) {
                    drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
                    write_err(err_buf, err_cap, "Ascend C fused ztz adj kernel failed (rc=" + std::to_string(arc) + ")");
                    return -7;
                }
            }
            // Single D2H + host accumulation after all slabs have accumulated into buf_y on device.
            if (!check_acl(
                    api.rtMemcpyAsync(ctx->host_y, y_bytes, ctx->buf_y, y_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
                    "D2H Y in fused ztz", err_buf, err_cap)) {
                drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
                return -8;
            }
            if (!sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync D2H Y in fused ztz", err_buf, err_cap)) {
                return -8;
            }
            const float* y_src = static_cast<const float*>(ctx->host_y);
            const bool write_overwrite = (accumulate_into_out == 0u);
            if (k == 1u) {
                if (write_overwrite) {
                    for (uint32_t s = 0u; s < n; ++s) {
                        out_y_f64[s] = static_cast<double>(y_src[s]);
                    }
                } else {
                    for (uint32_t s = 0u; s < n; ++s) {
                        out_y_f64[s] += static_cast<double>(y_src[s]);
                    }
                }
            } else if (write_overwrite) {
                for (uint32_t s = 0u; s < n; ++s) {
                    double* dst_row = out_y_f64 + static_cast<size_t>(s) * static_cast<size_t>(k);
                    for (uint32_t c = 0u; c < k; ++c) {
                        dst_row[c] = static_cast<double>(y_src[static_cast<size_t>(c) * static_cast<size_t>(n) + static_cast<size_t>(s)]);
                    }
                }
            } else {
                for (uint32_t s = 0u; s < n; ++s) {
                    double* dst_row = out_y_f64 + static_cast<size_t>(s) * static_cast<size_t>(k);
                    for (uint32_t c = 0u; c < k; ++c) {
                        dst_row[c] += static_cast<double>(y_src[static_cast<size_t>(c) * static_cast<size_t>(n) + static_cast<size_t>(s)]);
                    }
                }
            }
            if (ztz_timing) {
                const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ztz_wall_t0).count();
                const uint32_t n_slabs = (m_rows + fused_slab_cap - 1u) / fused_slab_cap;
                emit_ascend_notice(
                    0,
                    "[ascend_ztz] mode=%s M=%u N=%u k=%u slabs=%u wall=%.2fms (has_fused=%d)",
                    use_resident_fused_ztz ? "fused" : "stream_fused",
                    m_rows, n, k, n_slabs, wall_ms, api.has_ztz_fused_kernels ? 1 : 0
                );
            }
            return 0;
        }
    }
    const bool use_hbm_unpack = (
        resident_dense_f32 == nullptr &&
        resident_hbm_packed != nullptr &&
        resident_hbm_packed->d_packed != nullptr &&
        resident_hbm_packed->d_luts != nullptr &&
        api.has_unpack_kernel
    );
    const bool use_stream_unpack = (
        resident_dense_f32 == nullptr &&
        !use_hbm_unpack &&
        api.has_unpack_kernel
    );
    const uint32_t unpack_blocks = (use_hbm_unpack || use_stream_unpack) ? parse_ascend_unpack_blocks_env() : 0u;
    // Keep choose_panel_slab_rows when staging_budget_cap_bytes > 0 (e.g. rSVD / jx pca)
    // so slab allocation stays strictly aligned with ascend_rsvd_peaks_impl.
    // Cap default use_hbm_unpack panel to 256 MiB (910B3 measured optimum, overridable via
    // JX_ASCEND_PANEL_MIB) to balance L2 reuse against slab dispatch overhead without hitting
    // the 512+ MiB MM2 cliff.
    const uint32_t slab_cap = (use_hbm_unpack && staging_budget_cap_bytes == 0u)
        ? std::min(m_rows, choose_adaptive_panel_slab_rows(api, ctx->cap_panel, n, sizeof(float), 1u, 256u * 1024u * 1024u))
        : std::min(m_rows, choose_panel_slab_rows(n, sizeof(float)));
    const size_t panel_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(n) * sizeof(float);
    const size_t packed_slab_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(bytes_per_snp);
    const size_t luts_slab_bytes = static_cast<size_t>(slab_cap) * 4u * sizeof(float);
    const size_t v_bytes = static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(float);
    const size_t t_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(k) * sizeof(float);
    const size_t y_bytes = v_bytes;

    const uint64_t dense_bytes = resident_dense_f32
        ? static_cast<uint64_t>(m_rows) * static_cast<uint64_t>(n) * sizeof(float)
        : 0u;
    auto non_ws_min_cap = [](size_t cur_cap, size_t need_bytes) -> uint64_t {
        return static_cast<uint64_t>(std::max(cur_cap, std::max<size_t>(need_bytes, 64u)));
    };
    auto min_non_ws_locked = [&]() -> uint64_t {
        const uint64_t fixed_non_ws = static_cast<uint64_t>(ctx->cap_panel_fp16)
            + static_cast<uint64_t>(ctx->cap_out)
            + static_cast<uint64_t>(ctx->cap_d_vec)
            + static_cast<uint64_t>(ctx->cap_grm_out)
            + static_cast<uint64_t>(ctx->fvlmm_merged_rhs.cap)
            + dense_bytes;
        const uint64_t min_panel = !resident_dense_f32
            ? non_ws_min_cap(ctx->cap_panel, panel_bytes)
            : static_cast<uint64_t>(ctx->cap_panel);
        const uint64_t min_packed = (!resident_dense_f32 && use_stream_unpack)
            ? non_ws_min_cap(ctx->cap_packed, packed_slab_bytes)
            : static_cast<uint64_t>(ctx->cap_packed);
        const uint64_t min_luts = (!resident_dense_f32 && use_stream_unpack)
            ? non_ws_min_cap(ctx->cap_luts, luts_slab_bytes)
            : static_cast<uint64_t>(ctx->cap_luts);
        return fixed_non_ws
            + min_panel + min_packed + min_luts
            + non_ws_min_cap(ctx->cap_v, v_bytes)
            + non_ws_min_cap(ctx->cap_t, t_bytes)
            + non_ws_min_cap(ctx->cap_y, y_bytes);
    };
    if (staging_budget_cap_bytes > 0u) {
        const uint64_t min_non_ws = min_non_ws_locked();
        if (min_non_ws > staging_budget_cap_bytes) {
            write_err(err_buf, err_cap, "Ascend device staging exceeds approved memory budget");
            return -4;
        }
        if (ctx->buf_workspace != nullptr &&
            static_cast<uint64_t>(ctx->cap_workspace) > staging_budget_cap_bytes - min_non_ws) {
            if (!free_workspace_locked(api, ctx, "sync before ztz staging alloc workspace shrink", err_buf, err_cap)) {
                return -4;
            }
        }
    }
    auto ensure_non_ws_buf = [&](void*& ptr, size_t& cap, size_t need) -> bool {
        size_t max_cap = 0u;
        if (staging_budget_cap_bytes > 0u) {
            const uint64_t other_min = min_non_ws_locked() - non_ws_min_cap(cap, need)
                + static_cast<uint64_t>(ctx->cap_workspace);
            if (other_min >= staging_budget_cap_bytes) {
                write_err(err_buf, err_cap, "Ascend device staging exceeds approved memory budget");
                return false;
            }
            max_cap = static_cast<size_t>(std::min<uint64_t>(staging_budget_cap_bytes - other_min, SIZE_MAX));
        }
        return ensure_device_buffer(api, ctx->device_id, ptr, cap, need, err_buf, err_cap, max_cap);
    };

    if (!ensure_non_ws_buf(ctx->buf_v, ctx->cap_v, v_bytes) ||
        !ensure_non_ws_buf(ctx->buf_t, ctx->cap_t, t_bytes) ||
        !ensure_non_ws_buf(ctx->buf_y, ctx->cap_y, y_bytes) ||
        !ensure_pinned_host_buffer(api, ctx->host_y, ctx->cap_host_y, y_bytes, err_buf, err_cap)) {
        return -4;
    }
    if (!resident_dense_f32) {
        ctx->max6_panel_cache_valid = false;
        if (!ensure_non_ws_buf(ctx->buf_panel, ctx->cap_panel, panel_bytes)) {
            return -4;
        }
        if (use_stream_unpack) {
            if (!ensure_non_ws_buf(ctx->buf_packed, ctx->cap_packed, packed_slab_bytes) ||
                !ensure_non_ws_buf(ctx->buf_luts, ctx->cap_luts, luts_slab_bytes) ||
                !ensure_pinned_host_buffer(api, ctx->host_packed, ctx->cap_host_packed, packed_slab_bytes, err_buf, err_cap) ||
                !ensure_pinned_host_buffer(api, ctx->host_luts, ctx->cap_host_luts, luts_slab_bytes, err_buf, err_cap)) {
                return -4;
            }
        } else if (!use_hbm_unpack && !ensure_pinned_host_buffer(api, ctx->host_panel, ctx->cap_host_panel, panel_bytes, err_buf, err_cap)) {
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

    aclrtEvent ev0 = nullptr;
    aclrtEvent ev1 = nullptr;
    aclrtEvent ev2 = nullptr;
    aclrtEvent ev3 = nullptr;
    const bool profile_stages = ztz_timing
        && api.rtCreateEvent && api.rtDestroyEvent && api.rtRecordEvent
        && api.rtSynchronizeEvent && api.rtEventElapsedTime;
    bool has_stage_events = false;
    if (profile_stages) {
        if (api.rtCreateEvent(&ev0) == ACL_SUCCESS &&
            api.rtCreateEvent(&ev1) == ACL_SUCCESS &&
            api.rtCreateEvent(&ev2) == ACL_SUCCESS &&
            api.rtCreateEvent(&ev3) == ACL_SUCCESS) {
            has_stage_events = true;
        } else {
            if (ev0) { api.rtDestroyEvent(ev0); ev0 = nullptr; }
            if (ev1) { api.rtDestroyEvent(ev1); ev1 = nullptr; }
            if (ev2) { api.rtDestroyEvent(ev2); ev2 = nullptr; }
            if (ev3) { api.rtDestroyEvent(ev3); ev3 = nullptr; }
        }
    }
    auto destroy_stage_events = [&]() {
        if (ev0) { api.rtDestroyEvent(ev0); ev0 = nullptr; }
        if (ev1) { api.rtDestroyEvent(ev1); ev1 = nullptr; }
        if (ev2) { api.rtDestroyEvent(ev2); ev2 = nullptr; }
        if (ev3) { api.rtDestroyEvent(ev3); ev3 = nullptr; }
    };
    double stage_unpack_ms = 0.0;
    double stage_mm1_ms = 0.0;
    double stage_mm2_ms = 0.0;

    int rc = 0;
    bool stream_has_pending = false;
    for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += slab_cap) {
        const uint32_t cur_m = std::min(slab_cap, m_rows - slab_start);
        const size_t cur_panel_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(n) * sizeof(float);
        bool ev_ok = has_stage_events && (api.rtRecordEvent(ev0, ctx->stream) == ACL_SUCCESS);

        aclTensor* ten_z = nullptr;
        aclTensor* ten_zt = nullptr;
        if (resident_dense_f32) {
            const int64_t offset = static_cast<int64_t>(slab_start) * static_cast<int64_t>(n);
            void* base_ptr = const_cast<void*>(resident_dense_f32);
            ten_z = make_2d_tensor(api, base_ptr, cur_m, n, ACL_FLOAT, false, m_rows, n, offset);
            ten_zt = make_2d_tensor(api, base_ptr, cur_m, n, ACL_FLOAT, true, m_rows, n, offset);
        } else if (use_hbm_unpack) {
            const int urc = api.unpackBed2BitF32(
                ctx->stream,
                static_cast<const uint8_t*>(resident_hbm_packed->d_packed),
                static_cast<const float*>(resident_hbm_packed->d_luts),
                static_cast<const uint32_t*>(resident_hbm_packed->d_row_idx),
                static_cast<float*>(ctx->buf_panel),
                slab_start,
                cur_m,
                n,
                bytes_per_snp,
                unpack_blocks
            );
            if (urc != 0) {
                write_err(err_buf, err_cap, "Ascend C unpack kernel failed in ztz (rc=" + std::to_string(urc) + ")");
                rc = -7;
                break;
            }
            stream_has_pending = true;
            ten_z = make_2d_tensor(api, ctx->buf_panel, cur_m, n, ACL_FLOAT, false, cur_m, n, 0);
            ten_zt = make_2d_tensor(api, ctx->buf_panel, cur_m, n, ACL_FLOAT, true, cur_m, n, 0);
        } else if (use_stream_unpack) {
            if (!enqueue_stream_packed_unpack_slab(
                    api, ctx->stream,
                    ctx->buf_packed, ctx->buf_luts, ctx->host_packed, ctx->host_luts, ctx->buf_panel,
                    packed, row_indices, lut4, slab_start, cur_m, n, bytes_per_snp, unpack_blocks,
                    stream_has_pending, "ztz", err_buf, err_cap)) {
                rc = -5;
                break;
            }
            ten_z = make_2d_tensor(api, ctx->buf_panel, cur_m, n, ACL_FLOAT, false, cur_m, n, 0);
            ten_zt = make_2d_tensor(api, ctx->buf_panel, cur_m, n, ACL_FLOAT, true, cur_m, n, 0);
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
            stream_has_pending = true;
            ten_z = make_2d_tensor(api, ctx->buf_panel, cur_m, n, ACL_FLOAT, false, cur_m, n, 0);
            ten_zt = make_2d_tensor(api, ctx->buf_panel, cur_m, n, ACL_FLOAT, true, cur_m, n, 0);
        }
        if (ev_ok) {
            ev_ok = (api.rtRecordEvent(ev1, ctx->stream) == ACL_SUCCESS);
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

        auto compute_ws_limit_locked = [&](size_t& out_ws_limit) -> bool {
            out_ws_limit = 0u;
            if (staging_budget_cap_bytes == 0u) return true;
            const uint64_t other = ctx->retained_staging_bytes_locked()
                - static_cast<uint64_t>(ctx->cap_workspace)
                + dense_bytes;
            if (other > staging_budget_cap_bytes) {
                write_err(err_buf, err_cap, "Ascend device staging exceeds approved memory budget");
                return false;
            }
            // Exact budget (other == cap): allow 0-byte workspace (and shrink/free any
            // retained workspace via max_ws_bytes = 1u) while rejecting any ws_size > 0.
            out_ws_limit = (staging_budget_cap_bytes == other)
                ? 1u
                : static_cast<size_t>(std::min<uint64_t>(staging_budget_cap_bytes - other, SIZE_MAX));
            return true;
        };
        size_t ws_limit = 0u;
        const bool ok1 = compute_ws_limit_locked(ws_limit) && run_mm_op(
            api, ctx->device_id, ctx->stream, ctx->stream_poisoned, ctx->buf_workspace, ctx->cap_workspace,
            ten_z, ten_v, ten_t, false, ctx->cube_math_type, err_buf, err_cap, ws_limit
        );
        if (ok1) {
            stream_has_pending = true;
            if (ev_ok) {
                ev_ok = (api.rtRecordEvent(ev2, ctx->stream) == ACL_SUCCESS);
            }
        }
        const bool ok2 = ok1 && compute_ws_limit_locked(ws_limit) && run_mm_op(
            api, ctx->device_id, ctx->stream, ctx->stream_poisoned, ctx->buf_workspace, ctx->cap_workspace,
            ten_zt, ten_t, ten_y, slab_start > 0u, ctx->cube_math_type, err_buf, err_cap, ws_limit
        );
        if (ok2 && ev_ok) {
            if (api.rtRecordEvent(ev3, ctx->stream) == ACL_SUCCESS &&
                api.rtSynchronizeEvent(ev3) == ACL_SUCCESS) {
                float ms0 = 0.0f, ms1 = 0.0f, ms2 = 0.0f;
                if (api.rtEventElapsedTime(&ms0, ev0, ev1) == ACL_SUCCESS) stage_unpack_ms += static_cast<double>(ms0);
                if (api.rtEventElapsedTime(&ms1, ev1, ev2) == ACL_SUCCESS) stage_mm1_ms += static_cast<double>(ms1);
                if (api.rtEventElapsedTime(&ms2, ev2, ev3) == ACL_SUCCESS) stage_mm2_ms += static_cast<double>(ms2);
            }
        }

        // Sync before next slab overwrites ctx->host_panel (always independent of profiling).
        bool ok3 = ok2;
        if (ok2 && resident_dense_f32 == nullptr && !use_hbm_unpack) {
            ok3 = sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync slab in ztz", err_buf, err_cap);
            if (ok3) {
                stream_has_pending = false;
            }
        }

        api.destroyTensor(ten_z);
        api.destroyTensor(ten_zt);
        api.destroyTensor(ten_t);
        if (!ok3) {
            rc = -7;
            break;
        }
    }
    destroy_stage_events();

    api.destroyTensor(ten_v);
    api.destroyTensor(ten_y);
    if (rc != 0) {
        if (stream_has_pending && !ctx->stream_poisoned) {
            drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
        }
        return rc;
    }

    if (!check_acl(
            api.rtMemcpyAsync(ctx->host_y, y_bytes, ctx->buf_y, y_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
            "D2H Y in ztz", err_buf, err_cap)) {
        if (stream_has_pending) {
            drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
        }
        return -8;
    }
    if (!sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync D2H Y in ztz", err_buf, err_cap)) {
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
    if (ztz_timing) {
        const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ztz_wall_t0).count();
        const uint32_t n_slabs = (m_rows + slab_cap - 1u) / slab_cap;
        const double panel_mib = static_cast<double>(panel_bytes) / (1024.0 * 1024.0);
        const char* mode_str = resident_dense_f32 ? "dense" : (use_hbm_unpack ? "hbm_unpack" : (use_stream_unpack ? "stream_unpack" : "host_unpack"));
        if (has_stage_events) {
            emit_ascend_notice(
                0,
                "[ascend_ztz] mode=%s M=%u N=%u k=%u slab_cap=%u panel=%.1fMiB slabs=%u wall=%.2fms (unpack=%.2fms mm1=%.2fms mm2=%.2fms has_fused=%d)",
                mode_str, m_rows, n, k, slab_cap, panel_mib, n_slabs, wall_ms, stage_unpack_ms, stage_mm1_ms, stage_mm2_ms, api.has_ztz_fused_kernels ? 1 : 0
            );
        } else {
            emit_ascend_notice(
                0,
                "[ascend_ztz] mode=%s M=%u N=%u k=%u slab_cap=%u panel=%.1fMiB slabs=%u wall=%.2fms (has_fused=%d)",
                mode_str, m_rows, n, k, slab_cap, panel_mib, n_slabs, wall_ms, api.has_ztz_fused_kernels ? 1 : 0
            );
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
    const JxAscendPackedMatrix* resident_hbm_packed,
    uint32_t resident_total_rows,
    uint64_t staging_budget_cap_bytes,
    char* err_buf,
    size_t err_cap
) {
    if (!check_stream_usable(ctx->stream_poisoned, "gemm_adj", err_buf, err_cap)) {
        return -2;
    }
    const int standalone_ov = parse_ascend_bool_override_env("JX_ASCEND_FUSED_STANDALONE");
    bool allow_fused_adj = should_use_ascend_fused_adj(api, n, k);
    // Tight-budget fallback: when Cube is preferred for speed (e.g. N < 65,536) but its
    // FP32 panel exceeds staging_budget_cap_bytes, fall back to fused Adj instead of OOM.
    if (!allow_fused_adj &&
        standalone_ov != 0 &&
        staging_budget_cap_bytes > 0u &&
        resident_dense_f32 == nullptr &&
        api.has_ztz_fused_kernels &&
        k >= 1u && k <= 16u) {
        const uint32_t cube_slab_cap = std::min(m_rows, choose_panel_slab_rows(n, sizeof(float)));
        const size_t cube_panel_bytes = static_cast<size_t>(cube_slab_cap) * static_cast<size_t>(n) * sizeof(float);
        const bool cube_use_hbm_unpack = (
            resident_hbm_packed != nullptr &&
            resident_hbm_packed->d_packed != nullptr &&
            resident_hbm_packed->d_luts != nullptr &&
            api.has_unpack_kernel
        );
        const bool cube_use_stream_unpack = (!cube_use_hbm_unpack && api.has_unpack_kernel);
        const size_t cube_packed_bytes = static_cast<size_t>(cube_slab_cap) * static_cast<size_t>(bytes_per_snp);
        const size_t cube_luts_bytes = static_cast<size_t>(cube_slab_cap) * 4u * sizeof(float);
        const size_t cube_t_bytes = static_cast<size_t>(cube_slab_cap) * static_cast<size_t>(k) * sizeof(float);
        const size_t cube_y_bytes = static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(float);
        auto min_cap = [](size_t cur_cap, size_t need) -> uint64_t {
            return static_cast<uint64_t>(std::max(cur_cap, std::max<size_t>(need, 64u)));
        };
        const uint64_t cube_min_non_ws =
            static_cast<uint64_t>(ctx->cap_panel_fp16)
            + static_cast<uint64_t>(ctx->cap_v)
            + static_cast<uint64_t>(ctx->cap_out)
            + static_cast<uint64_t>(ctx->cap_d_vec)
            + static_cast<uint64_t>(ctx->cap_grm_out)
            + static_cast<uint64_t>(ctx->fvlmm_merged_rhs.cap)
            + min_cap(ctx->cap_panel, cube_panel_bytes)
            + (cube_use_stream_unpack ? min_cap(ctx->cap_packed, cube_packed_bytes) : static_cast<uint64_t>(ctx->cap_packed))
            + (cube_use_stream_unpack ? min_cap(ctx->cap_luts, cube_luts_bytes) : static_cast<uint64_t>(ctx->cap_luts))
            + min_cap(ctx->cap_t, cube_t_bytes)
            + min_cap(ctx->cap_y, cube_y_bytes);
        if (cube_min_non_ws > staging_budget_cap_bytes) {
            allow_fused_adj = true;
        }
    }
    const bool use_resident_fused_adj = (
        resident_dense_f32 == nullptr &&
        resident_hbm_packed != nullptr &&
        resident_hbm_packed->d_packed != nullptr &&
        resident_hbm_packed->d_luts != nullptr &&
        allow_fused_adj
    );
    const bool use_stream_fused_adj = (
        resident_dense_f32 == nullptr &&
        !use_resident_fused_adj &&
        packed != nullptr &&
        lut4 != nullptr &&
        allow_fused_adj
    );
    if (use_resident_fused_adj || use_stream_fused_adj) {
        const uint32_t blocks = parse_ascend_unpack_blocks_env();
        constexpr size_t MAX_FUSED_T_BYTES = 16u * 1024u * 1024u;
        constexpr size_t MAX_STREAM_FUSED_PACKED_BYTES = 32u * 1024u * 1024u;
        const size_t row_t_bytes = static_cast<size_t>(k) * sizeof(float);
        uint32_t fused_slab_cap = m_rows;
        if (use_resident_fused_adj) {
            fused_slab_cap = std::min<uint32_t>(
                m_rows,
                static_cast<uint32_t>(std::max<size_t>(1024u, MAX_FUSED_T_BYTES / std::max<size_t>(row_t_bytes, 4u)))
            );
        } else {
            const size_t max_rows_by_packed = std::max<size_t>(
                64u,
                MAX_STREAM_FUSED_PACKED_BYTES / std::max<size_t>(bytes_per_snp, 1u)
            );
            const size_t max_rows_by_t = std::max<size_t>(
                64u,
                MAX_FUSED_T_BYTES / std::max<size_t>(row_t_bytes, 4u)
            );
            fused_slab_cap = std::min<uint32_t>(m_rows, static_cast<uint32_t>(std::min(max_rows_by_packed, max_rows_by_t)));
        }
        const size_t y_bytes = static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(float);
        size_t t_bytes = static_cast<size_t>(fused_slab_cap) * row_t_bytes;
        size_t packed_slab_bytes = use_stream_fused_adj
            ? static_cast<size_t>(fused_slab_cap) * static_cast<size_t>(bytes_per_snp)
            : 0u;
        size_t luts_slab_bytes = use_stream_fused_adj
            ? static_cast<size_t>(fused_slab_cap) * 4u * sizeof(float)
            : 0u;
        auto non_ws_min_cap = [](size_t cur_cap, size_t need_bytes) -> uint64_t {
            return static_cast<uint64_t>(std::max(cur_cap, std::max<size_t>(need_bytes, 64u)));
        };
        auto min_non_ws_fused = [&]() -> uint64_t {
            const uint64_t fixed_non_ws = static_cast<uint64_t>(ctx->cap_panel)
                + static_cast<uint64_t>(ctx->cap_panel_fp16)
                + static_cast<uint64_t>(ctx->cap_v)
                + static_cast<uint64_t>(ctx->cap_out)
                + static_cast<uint64_t>(ctx->cap_d_vec)
                + static_cast<uint64_t>(ctx->cap_grm_out)
                + static_cast<uint64_t>(ctx->fvlmm_merged_rhs.cap);
            const uint64_t packed_need = use_stream_fused_adj
                ? non_ws_min_cap(ctx->cap_packed, packed_slab_bytes)
                : static_cast<uint64_t>(ctx->cap_packed);
            const uint64_t luts_need = use_stream_fused_adj
                ? non_ws_min_cap(ctx->cap_luts, luts_slab_bytes)
                : static_cast<uint64_t>(ctx->cap_luts);
            return fixed_non_ws
                + packed_need
                + luts_need
                + non_ws_min_cap(ctx->cap_t, t_bytes)
                + non_ws_min_cap(ctx->cap_y, y_bytes);
        };
        bool fused_budget_ok = true;
        if (staging_budget_cap_bytes > 0u) {
            uint64_t min_non_ws = min_non_ws_fused();
            if (use_resident_fused_adj) {
                if (min_non_ws > staging_budget_cap_bytes && fused_slab_cap > 4096u) {
                    fused_slab_cap = std::min<uint32_t>(m_rows, 4096u);
                    t_bytes = static_cast<size_t>(fused_slab_cap) * row_t_bytes;
                    min_non_ws = min_non_ws_fused();
                }
            } else {
                while (min_non_ws > staging_budget_cap_bytes && fused_slab_cap > 64u) {
                    fused_slab_cap = std::max<uint32_t>(64u, fused_slab_cap / 2u);
                    t_bytes = static_cast<size_t>(fused_slab_cap) * row_t_bytes;
                    packed_slab_bytes = static_cast<size_t>(fused_slab_cap) * static_cast<size_t>(bytes_per_snp);
                    luts_slab_bytes = static_cast<size_t>(fused_slab_cap) * 4u * sizeof(float);
                    min_non_ws = min_non_ws_fused();
                }
            }
            if (min_non_ws > staging_budget_cap_bytes) {
                if (use_stream_fused_adj) {
                    fused_budget_ok = false;
                } else {
                    write_err(err_buf, err_cap, "Ascend device staging exceeds approved memory budget");
                    return -4;
                }
            }
            if (fused_budget_ok && ctx->buf_workspace != nullptr &&
                static_cast<uint64_t>(ctx->cap_workspace) > staging_budget_cap_bytes - min_non_ws) {
                if (!free_workspace_locked(api, ctx, "sync before fused gemm_adj workspace shrink", err_buf, err_cap)) {
                    return -4;
                }
            }
        }
        if (fused_budget_ok) {
            auto ensure_fused_buf = [&](void*& ptr, size_t& cap, size_t need) -> bool {
                size_t max_cap = 0u;
                if (staging_budget_cap_bytes > 0u) {
                    const uint64_t other_min = min_non_ws_fused() - non_ws_min_cap(cap, need)
                        + static_cast<uint64_t>(ctx->cap_workspace);
                    if (other_min >= staging_budget_cap_bytes) {
                        write_err(err_buf, err_cap, "Ascend device staging exceeds approved memory budget");
                        return false;
                    }
                    max_cap = static_cast<size_t>(std::min<uint64_t>(staging_budget_cap_bytes - other_min, SIZE_MAX));
                }
                return ensure_device_buffer(api, ctx->device_id, ptr, cap, need, err_buf, err_cap, max_cap);
            };
            if (!ensure_fused_buf(ctx->buf_t, ctx->cap_t, t_bytes) ||
                !ensure_fused_buf(ctx->buf_y, ctx->cap_y, y_bytes) ||
                !ensure_pinned_host_buffer(api, ctx->host_t, ctx->cap_host_t, t_bytes, err_buf, err_cap) ||
                !ensure_pinned_host_buffer(api, ctx->host_y, ctx->cap_host_y, y_bytes, err_buf, err_cap)) {
                return -4;
            }
            if (use_stream_fused_adj) {
                if (!ensure_fused_buf(ctx->buf_packed, ctx->cap_packed, packed_slab_bytes) ||
                    !ensure_fused_buf(ctx->buf_luts, ctx->cap_luts, luts_slab_bytes) ||
                    !ensure_pinned_host_buffer(api, ctx->host_packed, ctx->cap_host_packed, packed_slab_bytes, err_buf, err_cap) ||
                    !ensure_pinned_host_buffer(api, ctx->host_luts, ctx->cap_host_luts, luts_slab_bytes, err_buf, err_cap)) {
                    return -4;
                }
            }

            for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += fused_slab_cap) {
                const uint32_t cur_m = std::min(fused_slab_cap, m_rows - slab_start);
                const size_t cur_t_bytes = static_cast<size_t>(cur_m) * row_t_bytes;
                if (slab_start > 0u) {
                    // Ensure previous slab finished reading pinned host staging buffers before reuse.
                    if (!sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync fused gemm_adj slab", err_buf, err_cap)) {
                        return -8;
                    }
                }
                float* host_t_cm = static_cast<float*>(ctx->host_t);
                const float* t_slab_src = t_rm + static_cast<size_t>(slab_start) * static_cast<size_t>(k);
                if (k == 1u) {
                    std::memcpy(host_t_cm, t_slab_src, cur_t_bytes);
                } else {
                    for (uint32_t r = 0u; r < cur_m; ++r) {
                        const float* src_row = t_slab_src + static_cast<size_t>(r) * static_cast<size_t>(k);
                        for (uint32_t c = 0u; c < k; ++c) {
                            host_t_cm[static_cast<size_t>(c) * static_cast<size_t>(cur_m) + static_cast<size_t>(r)] = src_row[c];
                        }
                    }
                }
                if (!check_acl(
                        api.rtMemcpyAsync(ctx->buf_t, cur_t_bytes, ctx->host_t, cur_t_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream),
                        "H2D T in fused gemm_adj", err_buf, err_cap)) {
                    drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
                    return -5;
                }

                const uint8_t* d_packed = nullptr;
                const float* d_luts = nullptr;
                const uint32_t* d_ridx = nullptr;
                uint32_t kernel_row_start = base_row_start + slab_start;
                if (use_resident_fused_adj) {
                    d_packed = static_cast<const uint8_t*>(resident_hbm_packed->d_packed);
                    d_luts = static_cast<const float*>(resident_hbm_packed->d_luts);
                    d_ridx = static_cast<const uint32_t*>(resident_hbm_packed->d_row_idx);
                } else {
                    const uint32_t abs_slab_start = base_row_start + slab_start;
                    const size_t cur_packed_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(bytes_per_snp);
                    const size_t cur_luts_bytes = static_cast<size_t>(cur_m) * 4u * sizeof(float);
                    if (!row_indices) {
                        std::memcpy(
                            ctx->host_packed,
                            packed + static_cast<size_t>(abs_slab_start) * static_cast<size_t>(bytes_per_snp),
                            cur_packed_bytes
                        );
                    } else {
                        uint8_t* dst = static_cast<uint8_t*>(ctx->host_packed);
                        for (uint32_t r = 0u; r < cur_m; ++r) {
                            const uint32_t src_r = row_indices[abs_slab_start + r];
                            std::memcpy(
                                dst + static_cast<size_t>(r) * static_cast<size_t>(bytes_per_snp),
                                packed + static_cast<size_t>(src_r) * static_cast<size_t>(bytes_per_snp),
                                bytes_per_snp
                            );
                        }
                    }
                    std::memcpy(
                        ctx->host_luts,
                        lut4 + static_cast<size_t>(abs_slab_start) * 4u,
                        cur_luts_bytes
                    );
                    if (!check_acl(
                            api.rtMemcpyAsync(ctx->buf_packed, cur_packed_bytes, ctx->host_packed, cur_packed_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream),
                            "H2D packed in stream fused gemm_adj", err_buf, err_cap) ||
                        !check_acl(
                            api.rtMemcpyAsync(ctx->buf_luts, cur_luts_bytes, ctx->host_luts, cur_luts_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream),
                            "H2D luts in stream fused gemm_adj", err_buf, err_cap)) {
                        drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
                        return -5;
                    }
                    d_packed = static_cast<const uint8_t*>(ctx->buf_packed);
                    d_luts = static_cast<const float*>(ctx->buf_luts);
                    d_ridx = nullptr;
                    kernel_row_start = 0u;
                }
                const uint32_t adj_accumulate = (slab_start > 0u) ? 1u : 0u;
                const int arc = api.bed2bitGemmAdjF32(
                    ctx->stream, d_packed, d_luts, d_ridx,
                    static_cast<const float*>(ctx->buf_t),
                    static_cast<float*>(ctx->buf_y),
                    kernel_row_start, cur_m, n, k, bytes_per_snp, blocks, adj_accumulate
                );
                if (arc != 0) {
                    drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
                    write_err(err_buf, err_cap, "Ascend C fused gemm_adj kernel failed (rc=" + std::to_string(arc) + ")");
                    return -7;
                }
            }

            if (!check_acl(
                    api.rtMemcpyAsync(ctx->host_y, y_bytes, ctx->buf_y, y_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
                    "D2H Y in fused gemm_adj", err_buf, err_cap)) {
                drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
                return -8;
            }
            if (!sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync D2H Y in fused gemm_adj", err_buf, err_cap)) {
                return -8;
            }
            const float* y_src = static_cast<const float*>(ctx->host_y);
            const bool write_overwrite = (accumulate_into_out == 0u);
            if (k == 1u) {
                if (write_overwrite) {
                    for (uint32_t s = 0u; s < n; ++s) {
                        out_y_f64[s] = static_cast<double>(y_src[s]);
                    }
                } else {
                    for (uint32_t s = 0u; s < n; ++s) {
                        out_y_f64[s] += static_cast<double>(y_src[s]);
                    }
                }
            } else if (write_overwrite) {
                for (uint32_t s = 0u; s < n; ++s) {
                    double* dst_row = out_y_f64 + static_cast<size_t>(s) * static_cast<size_t>(k);
                    for (uint32_t c = 0u; c < k; ++c) {
                        dst_row[c] = static_cast<double>(y_src[static_cast<size_t>(c) * static_cast<size_t>(n) + static_cast<size_t>(s)]);
                    }
                }
            } else {
                for (uint32_t s = 0u; s < n; ++s) {
                    double* dst_row = out_y_f64 + static_cast<size_t>(s) * static_cast<size_t>(k);
                    for (uint32_t c = 0u; c < k; ++c) {
                        dst_row[c] += static_cast<double>(y_src[static_cast<size_t>(c) * static_cast<size_t>(n) + static_cast<size_t>(s)]);
                    }
                }
            }
            return 0;
        }
    }

    const bool use_hbm_unpack = (
        resident_dense_f32 == nullptr &&
        resident_hbm_packed != nullptr &&
        resident_hbm_packed->d_packed != nullptr &&
        resident_hbm_packed->d_luts != nullptr &&
        api.has_unpack_kernel
    );
    const bool use_stream_unpack = (
        resident_dense_f32 == nullptr &&
        !use_hbm_unpack &&
        api.has_unpack_kernel
    );
    const uint32_t unpack_blocks = (use_hbm_unpack || use_stream_unpack) ? parse_ascend_unpack_blocks_env() : 0u;
    const uint32_t slab_cap = std::min(m_rows, choose_panel_slab_rows(n, sizeof(float)));
    const size_t panel_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(n) * sizeof(float);
    const size_t packed_slab_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(bytes_per_snp);
    const size_t luts_slab_bytes = static_cast<size_t>(slab_cap) * 4u * sizeof(float);
    const size_t t_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(k) * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(float);

    const uint64_t dense_bytes = resident_dense_f32
        ? static_cast<uint64_t>(resident_total_rows) * static_cast<uint64_t>(n) * sizeof(float)
        : 0u;
    auto non_ws_min_cap = [](size_t cur_cap, size_t need_bytes) -> uint64_t {
        return static_cast<uint64_t>(std::max(cur_cap, std::max<size_t>(need_bytes, 64u)));
    };
    auto min_non_ws_locked = [&]() -> uint64_t {
        const uint64_t fixed_non_ws = static_cast<uint64_t>(ctx->cap_panel_fp16)
            + static_cast<uint64_t>(ctx->cap_v)
            + static_cast<uint64_t>(ctx->cap_out)
            + static_cast<uint64_t>(ctx->cap_d_vec)
            + static_cast<uint64_t>(ctx->cap_grm_out)
            + static_cast<uint64_t>(ctx->fvlmm_merged_rhs.cap)
            + dense_bytes;
        const uint64_t min_panel = !resident_dense_f32
            ? non_ws_min_cap(ctx->cap_panel, panel_bytes)
            : static_cast<uint64_t>(ctx->cap_panel);
        const uint64_t min_packed = (!resident_dense_f32 && use_stream_unpack)
            ? non_ws_min_cap(ctx->cap_packed, packed_slab_bytes)
            : static_cast<uint64_t>(ctx->cap_packed);
        const uint64_t min_luts = (!resident_dense_f32 && use_stream_unpack)
            ? non_ws_min_cap(ctx->cap_luts, luts_slab_bytes)
            : static_cast<uint64_t>(ctx->cap_luts);
        return fixed_non_ws
            + min_panel + min_packed + min_luts
            + non_ws_min_cap(ctx->cap_t, t_bytes)
            + non_ws_min_cap(ctx->cap_y, y_bytes);
    };
    if (staging_budget_cap_bytes > 0u) {
        const uint64_t min_non_ws = min_non_ws_locked();
        if (min_non_ws > staging_budget_cap_bytes) {
            write_err(err_buf, err_cap, "Ascend device staging exceeds approved memory budget");
            return -4;
        }
        if (ctx->buf_workspace != nullptr &&
            static_cast<uint64_t>(ctx->cap_workspace) > staging_budget_cap_bytes - min_non_ws) {
            if (!free_workspace_locked(api, ctx, "sync before gemm_adj staging alloc workspace shrink", err_buf, err_cap)) {
                return -4;
            }
        }
    }
    auto ensure_non_ws_buf = [&](void*& ptr, size_t& cap, size_t need) -> bool {
        size_t max_cap = 0u;
        if (staging_budget_cap_bytes > 0u) {
            const uint64_t other_min = min_non_ws_locked() - non_ws_min_cap(cap, need)
                + static_cast<uint64_t>(ctx->cap_workspace);
            if (other_min >= staging_budget_cap_bytes) {
                write_err(err_buf, err_cap, "Ascend device staging exceeds approved memory budget");
                return false;
            }
            max_cap = static_cast<size_t>(std::min<uint64_t>(staging_budget_cap_bytes - other_min, SIZE_MAX));
        }
        return ensure_device_buffer(api, ctx->device_id, ptr, cap, need, err_buf, err_cap, max_cap);
    };

    if (!ensure_non_ws_buf(ctx->buf_t, ctx->cap_t, t_bytes) ||
        !ensure_non_ws_buf(ctx->buf_y, ctx->cap_y, y_bytes) ||
        !ensure_pinned_host_buffer(api, ctx->host_t, ctx->cap_host_t, t_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_y, ctx->cap_host_y, y_bytes, err_buf, err_cap)) {
        return -4;
    }
    if (!resident_dense_f32) {
        ctx->max6_panel_cache_valid = false;
        if (!ensure_non_ws_buf(ctx->buf_panel, ctx->cap_panel, panel_bytes)) {
            return -4;
        }
        if (use_stream_unpack) {
            if (!ensure_non_ws_buf(ctx->buf_packed, ctx->cap_packed, packed_slab_bytes) ||
                !ensure_non_ws_buf(ctx->buf_luts, ctx->cap_luts, luts_slab_bytes) ||
                !ensure_pinned_host_buffer(api, ctx->host_packed, ctx->cap_host_packed, packed_slab_bytes, err_buf, err_cap) ||
                !ensure_pinned_host_buffer(api, ctx->host_luts, ctx->cap_host_luts, luts_slab_bytes, err_buf, err_cap)) {
                return -4;
            }
        } else if (!use_hbm_unpack && !ensure_pinned_host_buffer(api, ctx->host_panel, ctx->cap_host_panel, panel_bytes, err_buf, err_cap)) {
            return -4;
        }
    }

    aclTensor* ten_y = make_2d_tensor(api, ctx->buf_y, n, k, ACL_FLOAT, false, n, k, 0);
    if (!ten_y) {
        write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for Y in gemm_adj");
        return -6;
    }

    int rc = 0;
    bool stream_has_pending = false;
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
        stream_has_pending = true;

        aclTensor* ten_zt = nullptr;
        if (resident_dense_f32) {
            const int64_t offset = static_cast<int64_t>(base_row_start + slab_start) * static_cast<int64_t>(n);
            ten_zt = make_2d_tensor(
                api, const_cast<void*>(resident_dense_f32), cur_m, n, ACL_FLOAT, true,
                resident_total_rows, n, offset
            );
        } else if (use_hbm_unpack) {
            const int urc = api.unpackBed2BitF32(
                ctx->stream,
                static_cast<const uint8_t*>(resident_hbm_packed->d_packed),
                static_cast<const float*>(resident_hbm_packed->d_luts),
                static_cast<const uint32_t*>(resident_hbm_packed->d_row_idx),
                static_cast<float*>(ctx->buf_panel),
                base_row_start + slab_start,
                cur_m,
                n,
                bytes_per_snp,
                unpack_blocks
            );
            if (urc != 0) {
                write_err(err_buf, err_cap, "Ascend C unpack kernel failed in gemm_adj (rc=" + std::to_string(urc) + ")");
                rc = -7;
                break;
            }
            ten_zt = make_2d_tensor(api, ctx->buf_panel, cur_m, n, ACL_FLOAT, true, cur_m, n, 0);
        } else if (use_stream_unpack) {
            if (!enqueue_stream_packed_unpack_slab(
                    api, ctx->stream,
                    ctx->buf_packed, ctx->buf_luts, ctx->host_packed, ctx->host_luts, ctx->buf_panel,
                    packed, row_indices, lut4, base_row_start + slab_start, cur_m, n, bytes_per_snp, unpack_blocks,
                    stream_has_pending, "gemm_adj", err_buf, err_cap)) {
                rc = -5;
                break;
            }
            ten_zt = make_2d_tensor(api, ctx->buf_panel, cur_m, n, ACL_FLOAT, true, cur_m, n, 0);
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

        size_t ws_limit = 0u;
        bool budget_ok = true;
        if (staging_budget_cap_bytes > 0u) {
            const uint64_t other = ctx->retained_staging_bytes_locked()
                - static_cast<uint64_t>(ctx->cap_workspace)
                + dense_bytes;
            if (other > staging_budget_cap_bytes) {
                write_err(err_buf, err_cap, "Ascend device staging exceeds approved memory budget");
                budget_ok = false;
            } else {
                // Exact budget (other == cap): allow 0-byte workspace (and shrink/free any
                // retained workspace via max_ws_bytes = 1u) while rejecting any ws_size > 0.
                ws_limit = (staging_budget_cap_bytes == other)
                    ? 1u
                    : static_cast<size_t>(std::min<uint64_t>(staging_budget_cap_bytes - other, SIZE_MAX));
            }
        }
        const bool ok1 = budget_ok && run_mm_op(
            api, ctx->device_id, ctx->stream, ctx->stream_poisoned, ctx->buf_workspace, ctx->cap_workspace,
            ten_zt, ten_t, ten_y, slab_start > 0u, ctx->cube_math_type, err_buf, err_cap, ws_limit
        );
        const bool ok2 = ok1 && sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync slab in gemm_adj", err_buf, err_cap);
        if (ok2) {
            stream_has_pending = false;
        }
        api.destroyTensor(ten_zt);
        api.destroyTensor(ten_t);
        if (!ok2) {
            rc = -7;
            break;
        }
    }

    api.destroyTensor(ten_y);
    if (rc != 0) {
        if (stream_has_pending && !ctx->stream_poisoned) {
            drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
        }
        return rc;
    }

    if (!check_acl(
            api.rtMemcpyAsync(ctx->host_y, y_bytes, ctx->buf_y, y_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
            "D2H Y in gemm_adj", err_buf, err_cap) ||
        !sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync D2H Y in gemm_adj", err_buf, err_cap)) {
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

static bool ensure_ascend_fvlmm_merged_rhs(
    const AscendApi& api,
    int32_t device_id,
    AscendFvlmmMergedRhsCache& cache,
    const JxAscendRhsMatrix* rhs_u,
    const JxAscendRhsMatrix* rhs_p,
    uint32_t n_pad,
    uint32_t k_merged_pad,
    char* err_buf,
    size_t err_cap
) {
    if (cache.buf != nullptr && cache.rhs_u_ver == rhs_u->version_id &&
        cache.rhs_p_ver == rhs_p->version_id && cache.n == rhs_u->n &&
        cache.n_pad == n_pad && cache.k_u == rhs_u->k &&
        cache.k_p == rhs_p->k && cache.k_merged_pad == k_merged_pad) {
        return true;
    }
    const size_t need_elems = static_cast<size_t>(n_pad) * static_cast<size_t>(k_merged_pad);
    const size_t need_bytes = need_elems * sizeof(float);
    if (!ensure_device_buffer(api, device_id, cache.buf, cache.cap, need_bytes, err_buf, err_cap)) {
        return false;
    }
    std::vector<float> host_merged(need_elems, 0.0f);
    const uint32_t k_u = rhs_u->k;
    const uint32_t k_p = rhs_p->k;
    for (uint32_t r = 0u; r < rhs_u->n; ++r) {
        float* dst_row = host_merged.data() + static_cast<size_t>(r) * static_cast<size_t>(k_merged_pad);
        std::memcpy(dst_row, rhs_u->host_data.data() + static_cast<size_t>(r) * static_cast<size_t>(k_u), static_cast<size_t>(k_u) * sizeof(float));
        std::memcpy(dst_row + k_u, rhs_p->host_data.data() + static_cast<size_t>(r) * static_cast<size_t>(k_p), static_cast<size_t>(k_p) * sizeof(float));
    }
    if (!check_acl(api.rtMemcpy(cache.buf, need_bytes, host_merged.data(), need_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D merged RHS", err_buf, err_cap)) {
        return false;
    }
    cache.rhs_u_ver = rhs_u->version_id;
    cache.rhs_p_ver = rhs_p->version_id;
    cache.n = rhs_u->n;
    cache.n_pad = n_pad;
    cache.k_u = k_u;
    cache.k_p = k_p;
    cache.k_merged_pad = k_merged_pad;
    return true;
}

static bool run_fvlmm_slab_on_stream(
    const AscendApi& api,
    int32_t device_id,
    aclrtStream stream,
    bool& stream_poisoned,
    int8_t cube_math_type,
    void*& buf_ws,
    size_t& cap_ws,
    void* buf_panel,
    void* buf_t,
    void* buf_t_sq,
    void* buf_d,
    void* buf_proj,
    const void* merged_rhs_buf,
    uint32_t cur_m,
    uint32_t cur_m_use,
    uint32_t n_use,
    uint32_t k_merged_pad,
    const JxAscendRhsMatrix* rhs_u_sqrtw,
    const JxAscendRhsMatrix* rhs_proj,
    char* err_buf,
    size_t err_cap,
    aclrtEvent ev_mm = nullptr,
    aclrtEvent ev_sumsq = nullptr
) {
    const bool use_merged = (merged_rhs_buf != nullptr && api.has_inplace_copy);
    if (use_merged) {
        aclTensor* ten_z = make_2d_tensor(api, buf_panel, cur_m_use, n_use, ACL_FLOAT, false, cur_m_use, n_use, 0);
        aclTensor* ten_rhs = make_2d_tensor(api, const_cast<void*>(merged_rhs_buf), n_use, k_merged_pad, ACL_FLOAT, false, n_use, k_merged_pad, 0);
        aclTensor* ten_y_full = make_2d_tensor(api, buf_t, cur_m_use, k_merged_pad, ACL_FLOAT, false, cur_m_use, k_merged_pad, 0);
        aclTensor* ten_t = make_2d_strided_tensor(api, buf_t, cur_m, rhs_u_sqrtw->k, k_merged_pad, cur_m_use, 0, ACL_FLOAT);
        aclTensor* ten_tsq = make_2d_tensor(api, buf_t_sq, cur_m, rhs_u_sqrtw->k, ACL_FLOAT, false, cur_m, rhs_u_sqrtw->k, 0);
        aclTensor* ten_d = make_1d_tensor(api, buf_d, cur_m, ACL_FLOAT);
        aclTensor* ten_p_src = make_2d_strided_tensor(api, buf_t, cur_m, rhs_proj->k, k_merged_pad, cur_m_use, rhs_u_sqrtw->k, ACL_FLOAT);
        aclTensor* ten_p_dst = make_2d_tensor(api, buf_proj, cur_m, rhs_proj->k, ACL_FLOAT, false, cur_m, rhs_proj->k, 0);
        const int64_t dim_val[1] = { 1 };
        aclIntArray* dims = api.createIntArray(dim_val, 1u);

        bool ok = (ten_z && ten_rhs && ten_y_full && ten_t && ten_tsq && ten_d && ten_p_src && ten_p_dst && dims);
        if (!ok) {
            write_err(err_buf, err_cap, "Ascend aclCreateTensor/aclCreateIntArray failed in fvlmm merged");
        }
        // 1. Aligned MM: Y[cur_m_use, k_merged_pad] = Z[cur_m_use, n_use] @ RHS_merged[n_use, k_merged_pad]
        //    When rhs_u_sqrtw is triangular/banded, execute striped strided aclnnMm to skip zero rows.
        if (ok) {
            if (!rhs_u_sqrtw->mm_strips.empty()) {
                for (const JxAscendRhsColStrip& st : rhs_u_sqrtw->mm_strips) {
                    const uint32_t r_len_use =
                        std::min(round_up_u32(st.row_len, 16u), n_use - st.row_start);
                    const int64_t rhs_off =
                        static_cast<int64_t>(st.row_start) * static_cast<int64_t>(k_merged_pad) +
                        static_cast<int64_t>(st.col_start);
                    aclTensor* ten_z_sub = make_2d_strided_tensor(
                        api, buf_panel, cur_m_use, r_len_use, n_use, cur_m_use, st.row_start, ACL_FLOAT);
                    aclTensor* ten_rhs_sub = make_2d_strided_tensor(
                        api, const_cast<void*>(merged_rhs_buf), r_len_use, st.col_len,
                        k_merged_pad, n_use, rhs_off, ACL_FLOAT);
                    aclTensor* ten_y_sub = make_2d_strided_tensor(
                        api, buf_t, cur_m_use, st.col_len, k_merged_pad, cur_m_use, st.col_start, ACL_FLOAT);
                    if (!ten_z_sub || !ten_rhs_sub || !ten_y_sub) {
                        write_err(err_buf, err_cap, "Ascend aclCreateTensor failed in striped fvlmm");
                        ok = false;
                    } else {
                        ok = run_mm_op(api, device_id, stream, stream_poisoned, buf_ws, cap_ws,
                                       ten_z_sub, ten_rhs_sub, ten_y_sub, false, cube_math_type, err_buf, err_cap);
                    }
                    if (ten_z_sub) api.destroyTensor(ten_z_sub);
                    if (ten_rhs_sub) api.destroyTensor(ten_rhs_sub);
                    if (ten_y_sub) api.destroyTensor(ten_y_sub);
                    if (!ok) break;
                }
                if (ok && rhs_proj->k > 0u) {
                    aclTensor* ten_rhs_proj = make_2d_strided_tensor(
                        api, const_cast<void*>(merged_rhs_buf), n_use, rhs_proj->k,
                        k_merged_pad, n_use, rhs_u_sqrtw->k, ACL_FLOAT);
                    aclTensor* ten_y_proj = make_2d_strided_tensor(
                        api, buf_t, cur_m_use, rhs_proj->k, k_merged_pad, cur_m_use, rhs_u_sqrtw->k, ACL_FLOAT);
                    if (!ten_rhs_proj || !ten_y_proj) {
                        write_err(err_buf, err_cap, "Ascend aclCreateTensor failed in striped fvlmm proj");
                        ok = false;
                    } else {
                        ok = run_mm_op(api, device_id, stream, stream_poisoned, buf_ws, cap_ws,
                                       ten_z, ten_rhs_proj, ten_y_proj, false, cube_math_type, err_buf, err_cap);
                    }
                    if (ten_rhs_proj) api.destroyTensor(ten_rhs_proj);
                    if (ten_y_proj) api.destroyTensor(ten_y_proj);
                }
            } else {
                ok = run_mm_op(api, device_id, stream, stream_poisoned, buf_ws, cap_ws,
                               ten_z, ten_rhs, ten_y_full, false, cube_math_type, err_buf, err_cap);
            }
        }
        if (ok && ev_mm && api.rtRecordEvent) {
            (void)api.rtRecordEvent(ev_mm, stream);
        }
        // 2. T_sq = T * T (strided view of leading k_u cols)
        if (ok) {
            uint64_t ws_size = 0u;
            aclOpExecutor* exec = nullptr;
            aclnnStatus st = api.mulGetWs(ten_t, ten_t, ten_tsq, &ws_size, &exec);
            ok = check_acl(st, "aclnnMulGetWorkspaceSize", err_buf, err_cap);
            if (ok && ws_size > 0u) {
                ok = ensure_stream_workspace(api, device_id, stream, stream_poisoned, buf_ws, cap_ws,
                                             static_cast<size_t>(ws_size), err_buf, err_cap);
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
                ok = ensure_stream_workspace(api, device_id, stream, stream_poisoned, buf_ws, cap_ws,
                                             static_cast<size_t>(ws_size), err_buf, err_cap);
            }
            if (ok) {
                st = api.reduceSumRun(ws_size > 0u ? buf_ws : nullptr, ws_size, exec, stream);
                ok = check_acl(st, "aclnnReduceSum", err_buf, err_cap);
            }
        }
        if (ok && ev_sumsq && api.rtRecordEvent) {
            (void)api.rtRecordEvent(ev_sumsq, stream);
        }
        // 4. Pack trailing proj cols on-device into contiguous buf_proj so D2H is a single linear transfer.
        if (ok) {
            uint64_t ws_size = 0u;
            aclOpExecutor* exec = nullptr;
            aclnnStatus st = api.inplaceCopyGetWs(ten_p_dst, ten_p_src, &ws_size, &exec);
            ok = check_acl(st, "aclnnInplaceCopyGetWorkspaceSize", err_buf, err_cap);
            if (ok && ws_size > 0u) {
                ok = ensure_stream_workspace(api, device_id, stream, stream_poisoned, buf_ws, cap_ws,
                                             static_cast<size_t>(ws_size), err_buf, err_cap);
            }
            if (ok) {
                st = api.inplaceCopyRun(ws_size > 0u ? buf_ws : nullptr, ws_size, exec, stream);
                ok = check_acl(st, "aclnnInplaceCopy", err_buf, err_cap);
            }
        }
        if (dims) api.destroyIntArray(dims);
        if (ten_z) api.destroyTensor(ten_z);
        if (ten_rhs) api.destroyTensor(ten_rhs);
        if (ten_y_full) api.destroyTensor(ten_y_full);
        if (ten_t) api.destroyTensor(ten_t);
        if (ten_tsq) api.destroyTensor(ten_tsq);
        if (ten_d) api.destroyTensor(ten_d);
        if (ten_p_src) api.destroyTensor(ten_p_src);
        if (ten_p_dst) api.destroyTensor(ten_p_dst);
        return ok;
    }

    aclTensor* ten_z = make_2d_tensor(api, buf_panel, cur_m, n_use, ACL_FLOAT, false, cur_m, n_use, 0);
    aclTensor* ten_u = make_2d_tensor(api, rhs_u_sqrtw->buf, n_use, rhs_u_sqrtw->k, ACL_FLOAT, false, n_use, rhs_u_sqrtw->k, 0);
    aclTensor* ten_t = make_2d_tensor(api, buf_t, cur_m, rhs_u_sqrtw->k, ACL_FLOAT, false, cur_m, rhs_u_sqrtw->k, 0);
    aclTensor* ten_tsq = make_2d_tensor(api, buf_t_sq, cur_m, rhs_u_sqrtw->k, ACL_FLOAT, false, cur_m, rhs_u_sqrtw->k, 0);
    aclTensor* ten_d = make_1d_tensor(api, buf_d, cur_m, ACL_FLOAT);
    aclTensor* ten_rp = make_2d_tensor(api, rhs_proj->buf, n_use, rhs_proj->k, ACL_FLOAT, false, n_use, rhs_proj->k, 0);
    aclTensor* ten_p = make_2d_tensor(api, buf_proj, cur_m, rhs_proj->k, ACL_FLOAT, false, cur_m, rhs_proj->k, 0);
    const int64_t dim_val[1] = { 1 };
    aclIntArray* dims = api.createIntArray(dim_val, 1u);

    bool ok = (ten_z && ten_u && ten_t && ten_tsq && ten_d && ten_rp && ten_p && dims);
    if (!ok) {
        write_err(err_buf, err_cap, "Ascend aclCreateTensor/aclCreateIntArray failed in fvlmm");
    }

    // 1. T = Z @ U_sqrtw
    if (ok) {
        if (!rhs_u_sqrtw->mm_strips.empty()) {
            for (const JxAscendRhsColStrip& st : rhs_u_sqrtw->mm_strips) {
                const uint32_t r_len_use = std::min(st.row_len, n_use - st.row_start);
                const int64_t u_off =
                    static_cast<int64_t>(st.row_start) * static_cast<int64_t>(rhs_u_sqrtw->k) +
                    static_cast<int64_t>(st.col_start);
                aclTensor* ten_z_sub = make_2d_strided_tensor(
                    api, buf_panel, cur_m, r_len_use, n_use, cur_m, st.row_start, ACL_FLOAT);
                aclTensor* ten_u_sub = make_2d_strided_tensor(
                    api, rhs_u_sqrtw->buf, r_len_use, st.col_len,
                    rhs_u_sqrtw->k, n_use, u_off, ACL_FLOAT);
                aclTensor* ten_t_sub = make_2d_strided_tensor(
                    api, buf_t, cur_m, st.col_len, rhs_u_sqrtw->k, cur_m, st.col_start, ACL_FLOAT);
                if (!ten_z_sub || !ten_u_sub || !ten_t_sub) {
                    write_err(err_buf, err_cap, "Ascend aclCreateTensor failed in striped fvlmm fallback");
                    ok = false;
                } else {
                    ok = run_mm_op(api, device_id, stream, stream_poisoned, buf_ws, cap_ws,
                                   ten_z_sub, ten_u_sub, ten_t_sub, false, cube_math_type, err_buf, err_cap);
                }
                if (ten_z_sub) api.destroyTensor(ten_z_sub);
                if (ten_u_sub) api.destroyTensor(ten_u_sub);
                if (ten_t_sub) api.destroyTensor(ten_t_sub);
                if (!ok) break;
            }
        } else {
            ok = run_mm_op(api, device_id, stream, stream_poisoned, buf_ws, cap_ws,
                           ten_z, ten_u, ten_t, false, cube_math_type, err_buf, err_cap);
        }
    }
    if (ok && ev_mm && api.rtRecordEvent) {
        (void)api.rtRecordEvent(ev_mm, stream);
    }
    // 2. T_sq = T * T
    if (ok) {
        uint64_t ws_size = 0u;
        aclOpExecutor* exec = nullptr;
        aclnnStatus st = api.mulGetWs(ten_t, ten_t, ten_tsq, &ws_size, &exec);
        ok = check_acl(st, "aclnnMulGetWorkspaceSize", err_buf, err_cap);
        if (ok && ws_size > 0u) {
            ok = ensure_stream_workspace(api, device_id, stream, stream_poisoned, buf_ws, cap_ws,
                                         static_cast<size_t>(ws_size), err_buf, err_cap);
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
            ok = ensure_stream_workspace(api, device_id, stream, stream_poisoned, buf_ws, cap_ws,
                                         static_cast<size_t>(ws_size), err_buf, err_cap);
        }
        if (ok) {
            st = api.reduceSumRun(ws_size > 0u ? buf_ws : nullptr, ws_size, exec, stream);
            ok = check_acl(st, "aclnnReduceSum", err_buf, err_cap);
        }
    }
    if (ok && ev_sumsq && api.rtRecordEvent) {
        (void)api.rtRecordEvent(ev_sumsq, stream);
    }
    // 4. P = Z @ rhs_proj
    if (ok) {
        ok = run_mm_op(api, device_id, stream, stream_poisoned, buf_ws, cap_ws,
                       ten_z, ten_rp, ten_p, false, cube_math_type, err_buf, err_cap);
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
        !sync_stream_checked(api, acc->ctx->stream, acc->ctx->stream_poisoned, "sync GRM flush", err_buf, err_cap)) {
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

void jx_ascend_set_notice_callback(jx_ascend_notice_cb_t cb) {
    g_ascend_notice_cb.store(cb, std::memory_order_release);
}

uint32_t jx_ascend_bed2bit_device_count(void) {
    if (!has_ascend_davinci_device_node()) return 0u;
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
    if (!has_ascend_davinci_device_node()) return -1;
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
    if (!has_ascend_davinci_device_node()) {
        write_err(err_buf, err_cap, "No /dev/davinci* NPU device node found");
        return nullptr;
    }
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
    if (!check_acl(api.rtGetDeviceCount(&dev_count), "aclrtGetDeviceCount", err_buf, err_cap)) {
        return nullptr;
    }
    if (dev_count == 0u) {
        write_err(err_buf, err_cap, "No Huawei Ascend NPU device detected");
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
    std::string detected_soc;
    if (api.rtGetSocName) {
        if (const char* soc = api.rtGetSocName(); soc && soc[0] != '\0') {
            detected_soc = soc;
            ctx->device_name = soc;
        }
    }
    ensure_ascend_ops_loaded(detected_soc);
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
    // A failed drain can leave DMA using both device and pinned host buffers.
    // Release them only after the runtime confirms completion.
    if (api.available && ctx->acl_ctx && !ctx->async_cleanup_failed &&
        api.rtSetCurrentContext(ctx->acl_ctx) == ACL_SUCCESS &&
        (!ctx->stream || (api.rtSynchronizeStream(ctx->stream) == ACL_SUCCESS &&
                          api.rtDestroyStream(ctx->stream) == ACL_SUCCESS))) {
        if (ctx->buf_panel) (void)api.rtFree(ctx->buf_panel);
        if (ctx->buf_panel_fp16) (void)api.rtFree(ctx->buf_panel_fp16);
        if (ctx->buf_v) (void)api.rtFree(ctx->buf_v);
        if (ctx->buf_t) (void)api.rtFree(ctx->buf_t);
        if (ctx->buf_y) (void)api.rtFree(ctx->buf_y);
        if (ctx->buf_out) (void)api.rtFree(ctx->buf_out);
        if (ctx->buf_d_vec) (void)api.rtFree(ctx->buf_d_vec);
        if (ctx->buf_grm_out) (void)api.rtFree(ctx->buf_grm_out);
        if (ctx->buf_workspace) (void)api.rtFree(ctx->buf_workspace);
        if (ctx->buf_packed) (void)api.rtFree(ctx->buf_packed);
        if (ctx->buf_luts) (void)api.rtFree(ctx->buf_luts);
        if (ctx->fvlmm_merged_rhs.buf) (void)api.rtFree(ctx->fvlmm_merged_rhs.buf);
        if (ctx->host_panel) (void)api.rtFreeHost(ctx->host_panel);
        if (ctx->host_packed) (void)api.rtFreeHost(ctx->host_packed);
        if (ctx->host_luts) (void)api.rtFreeHost(ctx->host_luts);
        if (ctx->host_t) (void)api.rtFreeHost(ctx->host_t);
        if (ctx->host_y) (void)api.rtFreeHost(ctx->host_y);
        if (ctx->host_d) (void)api.rtFreeHost(ctx->host_d);
        if (ctx->host_grm) (void)api.rtFreeHost(ctx->host_grm);
        if (api.rtDestroyEvent) {
            if (ctx->ev_max6_d2h[0]) (void)api.rtDestroyEvent(ctx->ev_max6_d2h[0]);
            if (ctx->ev_max6_d2h[1]) (void)api.rtDestroyEvent(ctx->ev_max6_d2h[1]);
        }
        (void)api.rtDestroyContext(ctx->acl_ctx);
        (void)api.rtResetDevice(ctx->device_id);
    }
    ctx->worker_pool.shutdown();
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
    if (!query_live_hbm(api, ctx, free_mem, total_mem) || total_mem == 0u) {
        return 0u;
    }
    // 95% of currently available HBM shared with ascend_check_hbm_budget_delta:
    // new allocations may use at most floor(free_mem * 95%).
    const uint64_t new_headroom = ascend_usable_95pct_bytes(free_mem);
    const uint64_t usable = (retained > UINT64_MAX - new_headroom)
        ? UINT64_MAX
        : (retained + new_headroom);
    return std::min<uint64_t>(usable, total_mem);
}

uint64_t jx_ascend_bed2bit_current_staging_bytes(JxAscendBed2BitCtx* ctx) {
    if (!ctx) return 0u;
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    return ctx->retained_staging_bytes_locked();
}

static void ascend_rsvd_peaks_impl(
    JxAscendBed2BitCtx* ctx,
    uint32_t init_rows,
    uint32_t ztz_rows,
    uint32_t n,
    uint32_t k,
    bool include_streaming_staging,
    bool will_materialize_dense,
    uint64_t* out_init_dev,
    uint64_t* out_ztz_dev,
    uint64_t* out_init_host,
    uint64_t* out_ztz_host
) {
    if (out_init_dev) *out_init_dev = 0u;
    if (out_ztz_dev) *out_ztz_dev = 0u;
    if (out_init_host) *out_init_host = 0u;
    if (out_ztz_host) *out_ztz_host = 0u;
    if (!ctx || n == 0u || k == 0u) return;

    const AscendApi& api = load_ascend_api();
    const bool sim_stream_unpack = include_streaming_staging && api.has_unpack_kernel;
    const bool use_host_panel = !api.has_unpack_kernel;
    const uint32_t total_res_rows = std::max(init_rows, ztz_rows);
    const uint32_t bps = (n + 3u) / 4u;
    const uint32_t max_slab_rows = choose_panel_slab_rows(n, sizeof(float));
    const size_t v_bytes = static_cast<size_t>(n) * static_cast<size_t>(k) * sizeof(float);
    const size_t y_bytes = v_bytes;

    std::lock_guard<std::mutex> lock(ctx->staging_mu);

    auto sim_branch = [&](bool materialize_dense,
                          uint64_t& init_dev,
                          uint64_t& ztz_dev,
                          uint64_t& init_host,
                          uint64_t& ztz_host) {
        const uint64_t dense_bytes = materialize_dense
            ? static_cast<uint64_t>(total_res_rows) * static_cast<uint64_t>(n) * sizeof(float)
            : 0u;
        init_dev = 0u;
        ztz_dev = 0u;
        init_host = 0u;
        ztz_host = 0u;

        if (out_init_dev || out_ztz_dev) {
            const uint64_t fixed_other = static_cast<uint64_t>(ctx->cap_panel_fp16)
                + static_cast<uint64_t>(ctx->cap_out)
                + static_cast<uint64_t>(ctx->cap_d_vec)
                + static_cast<uint64_t>(ctx->cap_grm_out)
                + static_cast<uint64_t>(ctx->cap_workspace)
                + dense_bytes;
            size_t cap_panel = ctx->cap_panel;
            size_t cap_v = ctx->cap_v;
            size_t cap_t = ctx->cap_t;
            size_t cap_y = ctx->cap_y;
            size_t cap_packed = ctx->cap_packed;
            size_t cap_luts = ctx->cap_luts;

            auto sum_dev = [&]() -> uint64_t {
                return fixed_other
                    + static_cast<uint64_t>(cap_panel)
                    + static_cast<uint64_t>(cap_v)
                    + static_cast<uint64_t>(cap_t)
                    + static_cast<uint64_t>(cap_y)
                    + static_cast<uint64_t>(cap_packed)
                    + static_cast<uint64_t>(cap_luts);
            };

            init_dev = sum_dev();
            if (init_rows > 0u) {
                uint64_t tr1 = 0u;
                const uint32_t slab1 = std::min(init_rows, max_slab_rows);
                if (!materialize_dense) {
                    sim_shared_buffer_step(cap_panel, static_cast<size_t>(slab1) * static_cast<size_t>(n) * sizeof(float), tr1);
                    if (sim_stream_unpack) {
                        sim_shared_buffer_step(cap_packed, static_cast<size_t>(slab1) * static_cast<size_t>(bps), tr1);
                        sim_shared_buffer_step(cap_luts, static_cast<size_t>(slab1) * 4u * sizeof(float), tr1);
                    }
                }
                sim_shared_buffer_step(cap_t, static_cast<size_t>(slab1) * static_cast<size_t>(k) * sizeof(float), tr1);
                sim_shared_buffer_step(cap_y, y_bytes, tr1);
                init_dev = sum_dev() + tr1;
            }

            ztz_dev = sum_dev();
            if (ztz_rows > 0u) {
                uint64_t tr2 = 0u;
                const bool sim_fused_ztz = (!materialize_dense && should_use_ascend_fused_ztz(api, n, k));
                const uint32_t slab2 = std::min(ztz_rows, max_slab_rows);
                if (!materialize_dense) {
                    if (!sim_fused_ztz) {
                        sim_shared_buffer_step(cap_panel, static_cast<size_t>(slab2) * static_cast<size_t>(n) * sizeof(float), tr2);
                    }
                    if (sim_stream_unpack) {
                        sim_shared_buffer_step(cap_packed, static_cast<size_t>(slab2) * static_cast<size_t>(bps), tr2);
                        sim_shared_buffer_step(cap_luts, static_cast<size_t>(slab2) * 4u * sizeof(float), tr2);
                    }
                }
                sim_shared_buffer_step(cap_v, v_bytes, tr2);
                const uint32_t t_rows = sim_fused_ztz ? std::min<uint32_t>(ztz_rows, 4096u) : slab2;
                sim_shared_buffer_step(cap_t, static_cast<size_t>(t_rows) * static_cast<size_t>(k) * sizeof(float), tr2);
                sim_shared_buffer_step(cap_y, y_bytes, tr2);
                ztz_dev = sum_dev() + tr2;
            }
        }

        if (out_init_host || out_ztz_host) {
            const uint64_t fixed_host = static_cast<uint64_t>(ctx->cap_host_d)
                + static_cast<uint64_t>(ctx->cap_host_grm);
            size_t cap_host_panel = ctx->cap_host_panel;
            size_t cap_host_packed = ctx->cap_host_packed;
            size_t cap_host_luts = ctx->cap_host_luts;
            size_t cap_host_t = ctx->cap_host_t;
            size_t cap_host_y = ctx->cap_host_y;

            auto sum_host = [&]() -> uint64_t {
                return fixed_host
                    + static_cast<uint64_t>(cap_host_panel)
                    + static_cast<uint64_t>(cap_host_packed)
                    + static_cast<uint64_t>(cap_host_luts)
                    + static_cast<uint64_t>(cap_host_t)
                    + static_cast<uint64_t>(cap_host_y);
            };

            init_host = sum_host();
            if (init_rows > 0u) {
                const uint32_t slab1 = std::min(init_rows, max_slab_rows);
                sim_pinned_host_step(cap_host_t, static_cast<size_t>(slab1) * static_cast<size_t>(k) * sizeof(float));
                sim_pinned_host_step(cap_host_y, y_bytes);
                if (sim_stream_unpack) {
                    sim_pinned_host_step(cap_host_packed, static_cast<size_t>(slab1) * static_cast<size_t>(bps));
                    sim_pinned_host_step(cap_host_luts, static_cast<size_t>(slab1) * 4u * sizeof(float));
                } else if (materialize_dense) {
                    const uint32_t mat_slab = std::min(total_res_rows, max_slab_rows);
                    sim_pinned_host_step(cap_host_panel, static_cast<size_t>(mat_slab) * static_cast<size_t>(n) * sizeof(float));
                } else if (use_host_panel) {
                    sim_pinned_host_step(cap_host_panel, static_cast<size_t>(slab1) * static_cast<size_t>(n) * sizeof(float));
                }
                init_host = sum_host();
            }

            ztz_host = sum_host();
            if (ztz_rows > 0u) {
                const uint32_t slab2 = std::min(ztz_rows, max_slab_rows);
                sim_pinned_host_step(cap_host_y, y_bytes);
                if (sim_stream_unpack) {
                    sim_pinned_host_step(cap_host_packed, static_cast<size_t>(slab2) * static_cast<size_t>(bps));
                    sim_pinned_host_step(cap_host_luts, static_cast<size_t>(slab2) * 4u * sizeof(float));
                } else if (materialize_dense) {
                    const uint32_t mat_slab = std::min(total_res_rows, max_slab_rows);
                    sim_pinned_host_step(cap_host_panel, static_cast<size_t>(mat_slab) * static_cast<size_t>(n) * sizeof(float));
                } else if (use_host_panel) {
                    sim_pinned_host_step(cap_host_panel, static_cast<size_t>(slab2) * static_cast<size_t>(n) * sizeof(float));
                }
                ztz_host = sum_host();
            }
        }
    };

    uint64_t init_dev = 0u, ztz_dev = 0u, init_host = 0u, ztz_host = 0u;
    sim_branch(will_materialize_dense, init_dev, ztz_dev, init_host, ztz_host);
    // When full FP32 materialization is approved, execution may still downgrade to
    // two-stage single-slab if HBM tightens (which can grow buf_panel/host_panel by 25%
    // between init_rows and ztz_rows). Envelope both paths from the same initial snapshot.
    if (will_materialize_dense) {
        uint64_t fb_init_dev = 0u, fb_ztz_dev = 0u, fb_init_host = 0u, fb_ztz_host = 0u;
        sim_branch(false, fb_init_dev, fb_ztz_dev, fb_init_host, fb_ztz_host);
        init_dev = std::max(init_dev, fb_init_dev);
        ztz_dev = std::max(ztz_dev, fb_ztz_dev);
        init_host = std::max(init_host, fb_init_host);
        ztz_host = std::max(ztz_host, fb_ztz_host);
    }

    if (out_init_dev) *out_init_dev = init_dev;
    if (out_ztz_dev) *out_ztz_dev = ztz_dev;
    if (out_init_host) *out_init_host = init_host;
    if (out_ztz_host) *out_ztz_host = ztz_host;
}

void jx_ascend_bed2bit_rsvd_scratch_peaks(
    JxAscendBed2BitCtx* ctx,
    uint32_t init_rows,
    uint32_t ztz_rows,
    uint32_t n,
    uint32_t k,
    uint32_t include_streaming_staging,
    uint64_t* out_init_peak,
    uint64_t* out_ztz_peak
) {
    const AscendApi& api = load_ascend_api();
    const bool will_dense = (include_streaming_staging == 0u)
        && !api.has_unpack_kernel
        && ascend_can_materialize_dense_f32(api, ctx, std::max(init_rows, ztz_rows), n, nullptr);
    ascend_rsvd_peaks_impl(
        ctx, init_rows, ztz_rows, n, k, include_streaming_staging != 0u, will_dense,
        out_init_peak, out_ztz_peak, nullptr, nullptr
    );
}

void jx_ascend_bed2bit_rsvd_host_scratch_peaks(
    JxAscendBed2BitCtx* ctx,
    uint32_t init_rows,
    uint32_t ztz_rows,
    uint32_t n,
    uint32_t k,
    uint32_t include_streaming_staging,
    uint64_t* out_init_peak,
    uint64_t* out_ztz_peak
) {
    const AscendApi& api = load_ascend_api();
    const bool will_dense = (include_streaming_staging == 0u)
        && !api.has_unpack_kernel
        && ascend_can_materialize_dense_f32(api, ctx, std::max(init_rows, ztz_rows), n, nullptr);
    ascend_rsvd_peaks_impl(
        ctx, init_rows, ztz_rows, n, k, include_streaming_staging != 0u, will_dense,
        nullptr, nullptr, out_init_peak, out_ztz_peak
    );
}

int jx_ascend_bed2bit_can_materialize_dense_f32(
    const JxAscendBed2BitCtx* ctx,
    uint32_t m_rows,
    uint32_t n
) {
    if (!ctx || m_rows == 0u || n == 0u) return 0;
    const AscendApi& api = load_ascend_api();
    if (api.has_unpack_kernel) return 0;
    return ascend_can_materialize_dense_f32(api, ctx, m_rows, n, nullptr) ? 1 : 0;
}

void jx_ascend_bed2bit_rsvd_resident_peaks(
    JxAscendBed2BitCtx* ctx,
    uint32_t init_rows,
    uint32_t ztz_rows,
    uint32_t n,
    uint32_t k,
    uint32_t allow_dense_materialize,
    uint64_t* out_init_dev,
    uint64_t* out_ztz_dev,
    uint64_t* out_init_host,
    uint64_t* out_ztz_host
) {
    const AscendApi& api = load_ascend_api();
    const bool will_dense = (allow_dense_materialize != 0u) && !api.has_unpack_kernel;
    ascend_rsvd_peaks_impl(
        ctx, init_rows, ztz_rows, n, k, false, will_dense,
        out_init_dev, out_ztz_dev, out_init_host, out_ztz_host
    );
}

int jx_ascend_bed2bit_packed_matrix_needs_stream_staging(const JxAscendPackedMatrix* mat) {
    const AscendApi& api = load_ascend_api();
    return (mat && mat->d_packed == nullptr && api.has_unpack_kernel) ? 1 : 0;
}

int jx_ascend_bed2bit_packed_matrix_is_device_resident(const JxAscendPackedMatrix* mat) {
    return (mat && (mat->d_packed != nullptr || mat->buf_dense_f32 != nullptr)) ? 1 : 0;
}

void jx_ascend_bed2bit_packed_matrix_set_dense_materialize(
    JxAscendPackedMatrix* mat,
    uint32_t allow
) {
    if (!mat) return;
    if (mat->ctx) {
        std::lock_guard<std::mutex> lock(mat->ctx->staging_mu);
        mat->allow_dense_f32_materialize = (allow != 0u);
    } else {
        mat->allow_dense_f32_materialize = (allow != 0u);
    }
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
    std::vector<float> host_buf(total_elems);
    if (rhs_is_transposed != 0u) {
        for (uint32_t col = 0u; col < k; ++col) {
            const float* src_row = rhs_data + static_cast<size_t>(col) * static_cast<size_t>(n);
            for (uint32_t row = 0u; row < n; ++row) {
                host_buf[static_cast<size_t>(row) * static_cast<size_t>(k) + col] = src_row[row];
            }
        }
    } else {
        std::memcpy(host_buf.data(), rhs_data, total_bytes);
    }

    const size_t rhs_alloc_bytes = std::max<size_t>(total_bytes, 64u);
    void* d_buf = nullptr;
    {
        std::lock_guard<std::mutex> alloc_lock(ascend_device_alloc_mutex(ctx->device_id));
        if (!ascend_check_hbm_budget_delta(api, rhs_alloc_bytes, err_buf, err_cap)) {
            return nullptr;
        }
        if (!check_acl(api.rtMalloc(&d_buf, rhs_alloc_bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc RHS", err_buf, err_cap)) {
            return nullptr;
        }
    }
    if (!check_acl(api.rtMemcpy(d_buf, total_bytes, host_buf.data(), total_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D RHS", err_buf, err_cap)) {
        (void)api.rtFree(d_buf);
        return nullptr;
    }

    void* d_buf_cm = nullptr;
    if (should_prepare_ascend_rhs_cm(api, n, k)) {
        const float* cm_src = rhs_data;
        std::vector<float> host_cm;
        if (rhs_is_transposed == 0u) {
            host_cm.resize(total_elems);
            for (uint32_t row = 0u; row < n; ++row) {
                const float* src_row = host_buf.data() + static_cast<size_t>(row) * static_cast<size_t>(k);
                for (uint32_t col = 0u; col < k; ++col) {
                    host_cm[static_cast<size_t>(col) * static_cast<size_t>(n) + static_cast<size_t>(row)] = src_row[col];
                }
            }
            cm_src = host_cm.data();
        }
        bool cm_ok = false;
        {
            std::lock_guard<std::mutex> alloc_lock(ascend_device_alloc_mutex(ctx->device_id));
            if (ascend_check_hbm_budget_delta(api, rhs_alloc_bytes, nullptr, 0u) &&
                api.rtMalloc(&d_buf_cm, rhs_alloc_bytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) {
                cm_ok = true;
            }
        }
        if (cm_ok) {
            if (api.rtMemcpy(d_buf_cm, total_bytes, cm_src, total_bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
                (void)api.rtFree(d_buf_cm);
                d_buf_cm = nullptr;
            }
        } else {
            d_buf_cm = nullptr;
        }
    }

    static std::atomic<uint64_t> next_rhs_version{1u};
    auto* mat = new JxAscendRhsMatrix();
    mat->ctx = ctx;
    mat->buf = d_buf;
    mat->buf_cm = d_buf_cm;
    mat->version_id = next_rhs_version.fetch_add(1u, std::memory_order_relaxed);
    mat->n = n;
    mat->k = k;

    // Detect triangular / banded sparsity along columns with coarser strips
    // (~8 strips, 16-aligned for Ascend Cube) so aclnnMm skips zero rows.
    if (n >= 256u && k >= 256u) {
        std::vector<uint32_t> col_min(k, n);
        std::vector<uint32_t> col_max(k, 0u);
        for (uint32_t row = 0u; row < n; ++row) {
            const float* rptr = host_buf.data() + static_cast<size_t>(row) * static_cast<size_t>(k);
            for (uint32_t col = 0u; col < k; ++col) {
                if (rptr[col] != 0.0f) {
                    if (col_min[col] == n) {
                        col_min[col] = row;
                    }
                    col_max[col] = row + 1u;
                }
            }
        }
        const uint32_t strip_cols = round_up_u32(std::max<uint32_t>(128u, (k + 7u) / 8u), 16u);
        std::vector<JxAscendRhsColStrip> strips;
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
            const uint32_t r_start = r_min & ~15u;
            const uint32_t r_len = r_max - r_start;
            strips.push_back(JxAscendRhsColStrip{c0, clen, r_start, r_len});
            strip_work += static_cast<uint64_t>(clen) * static_cast<uint64_t>(r_len);
        }
        const uint64_t full_work = static_cast<uint64_t>(n) * static_cast<uint64_t>(k);
        if (!has_empty_strip && strips.size() > 1u && strip_work * 100u <= full_work * 80u) {
            mat->mm_strips = std::move(strips);
        }
    }
    mat->host_data = std::move(host_buf);
    return mat;
}

void jx_ascend_bed2bit_destroy_rhs(JxAscendRhsMatrix* rhs) {
    if (!rhs) return;
    const AscendApi& api = load_ascend_api();
    if (api.available && (rhs->buf || rhs->buf_cm) && rhs->ctx && rhs->ctx->acl_ctx) {
        std::lock_guard<std::mutex> lock(rhs->ctx->staging_mu);
        if (!rhs->ctx->stream_poisoned && !rhs->ctx->async_cleanup_failed &&
            api.rtSetCurrentContext(rhs->ctx->acl_ctx) == ACL_SUCCESS) {
            if (rhs->buf) (void)api.rtFree(rhs->buf);
            if (rhs->buf_cm) (void)api.rtFree(rhs->buf_cm);
        }
    }
    delete rhs;
}

static bool try_alloc_and_upload_packed_hbm(
    const AscendApi& api,
    JxAscendBed2BitCtx* ctx,
    JxAscendPackedMatrix* mat,
    const uint8_t* packed,
    size_t packed_bytes,
    const float* lut4,
    const uint32_t* row_indices
) {
    if (!api.has_unpack_kernel || !ctx || !ctx->acl_ctx) return false;
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (ctx->stream_poisoned || ctx->async_cleanup_failed) return false;
    char tmp_err[256] = {0};
    if (!bind_ctx(api, ctx, tmp_err, sizeof(tmp_err))) return false;

    const size_t luts_bytes = static_cast<size_t>(mat->m_rows) * 4u * sizeof(float);
    const size_t ridx_bytes = row_indices ? static_cast<size_t>(mat->m_rows) * sizeof(uint32_t) : 0u;
    const size_t packed_alloc = std::max<size_t>(packed_bytes, 64u);
    const size_t luts_alloc = std::max<size_t>(luts_bytes, 64u);
    const size_t ridx_alloc = ridx_bytes > 0u ? std::max<size_t>(ridx_bytes, 64u) : 0u;
    const size_t total_dev_alloc = packed_alloc + luts_alloc + ridx_alloc;

    void* d_packed = nullptr;
    void* d_luts = nullptr;
    void* d_ridx = nullptr;
    bool ok = false;
    {
        std::lock_guard<std::mutex> alloc_lock(ascend_device_alloc_mutex(ctx->device_id));
        if (ascend_check_hbm_budget_delta(api, total_dev_alloc, tmp_err, sizeof(tmp_err))) {
            ok = (api.rtMalloc(&d_packed, packed_alloc, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS && d_packed != nullptr)
                && (api.rtMalloc(&d_luts, luts_alloc, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS && d_luts != nullptr);
            if (ok && ridx_alloc > 0u) {
                ok = (api.rtMalloc(&d_ridx, ridx_alloc, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS && d_ridx != nullptr);
            }
        }
    }
    if (ok && packed != nullptr && packed_bytes > 0u) {
        ok = (api.rtMemcpy(d_packed, packed_bytes, packed, packed_bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
    }
    if (ok && lut4 != nullptr && luts_bytes > 0u) {
        ok = (api.rtMemcpy(d_luts, luts_bytes, lut4, luts_bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
    }
    if (ok && row_indices != nullptr && ridx_bytes > 0u) {
        ok = (api.rtMemcpy(d_ridx, ridx_bytes, row_indices, ridx_bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
    }
    if (!ok) {
        if (d_packed) (void)api.rtFree(d_packed);
        if (d_luts) (void)api.rtFree(d_luts);
        if (d_ridx) (void)api.rtFree(d_ridx);
        return false;
    }
    mat->d_packed = d_packed;
    mat->d_luts = d_luts;
    mat->d_row_idx = d_ridx;
    mat->d_packed_bytes = packed_alloc;
    mat->d_luts_bytes = luts_alloc;
    mat->d_row_idx_bytes = ridx_alloc;
    return true;
}

static void free_packed_hbm_locked(const AscendApi& api, JxAscendPackedMatrix* mat) {
    if (!mat || !mat->ctx || !mat->ctx->acl_ctx) return;
    if (!mat->d_packed && !mat->d_luts && !mat->d_row_idx) return;
    if (!mat->ctx->stream_poisoned && !mat->ctx->async_cleanup_failed &&
        api.rtSetCurrentContext(mat->ctx->acl_ctx) == ACL_SUCCESS) {
        if (mat->d_packed) (void)api.rtFree(mat->d_packed);
        if (mat->d_luts) (void)api.rtFree(mat->d_luts);
        if (mat->d_row_idx) (void)api.rtFree(mat->d_row_idx);
    }
    mat->d_packed = nullptr;
    mat->d_luts = nullptr;
    mat->d_row_idx = nullptr;
    mat->d_packed_bytes = 0;
    mat->d_luts_bytes = 0;
    mat->d_row_idx_bytes = 0;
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
    const AscendApi& api = load_ascend_api();
    if (!try_alloc_and_upload_packed_hbm(api, ctx, mat, packed, packed_bytes, lut4, row_indices)) {
        mat->packed.assign(packed, packed + packed_bytes);
        mat->luts.assign(lut4, lut4 + static_cast<size_t>(m_rows) * 4u);
        if (row_indices) {
            mat->row_idx.assign(row_indices, row_indices + m_rows);
        }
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
    const size_t packed_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(bytes_per_snp);
    const AscendApi& api = load_ascend_api();
    if (!try_alloc_and_upload_packed_hbm(api, ctx, mat, nullptr, packed_bytes, lut4, nullptr)) {
        mat->packed.resize(packed_bytes, 0u);
        mat->luts.resize(static_cast<size_t>(m_rows) * 4u, 0.0f);
        if (lut4) {
            std::memcpy(mat->luts.data(), lut4, mat->luts.size() * sizeof(float));
        }
    }
    return mat;
}

static bool invalidate_packed_dense(
    JxAscendPackedMatrix* mat, char* err_buf, size_t err_cap
) {
    if (mat->buf_dense_f32) {
        const AscendApi& api = load_ascend_api();
        if (!check_stream_usable(mat->ctx->stream_poisoned, "packed matrix update", err_buf, err_cap) ||
            !bind_ctx(api, mat->ctx, err_buf, err_cap) ||
            !check_acl(api.rtFree(mat->buf_dense_f32), "aclrtFree dense matrix", err_buf, err_cap)) {
            return false;
        }
        mat->buf_dense_f32 = nullptr;
    }
    mat->dense_attempted = false;
    return true;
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
    std::lock_guard<std::mutex> lock(mat->ctx->staging_mu);
    if (mat->d_packed != nullptr) {
        const AscendApi& api = load_ascend_api();
        if (!check_stream_usable(mat->ctx->stream_poisoned, "write_rows", err_buf, err_cap) ||
            !bind_ctx(api, mat->ctx, err_buf, err_cap)) {
            return -4;
        }
        uint8_t* dst = static_cast<uint8_t*>(mat->d_packed)
            + static_cast<size_t>(row_start) * static_cast<size_t>(mat->bytes_per_snp);
        if (!check_acl(api.rtMemcpy(dst, copy_bytes, src_packed, copy_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D write_rows", err_buf, err_cap)) {
            return -5;
        }
        return 0;
    }
    if (!invalidate_packed_dense(mat, err_buf, err_cap)) return -4;
    std::memcpy(
        mat->packed.data() + static_cast<size_t>(row_start) * static_cast<size_t>(mat->bytes_per_snp),
        src_packed,
        copy_bytes
    );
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
    std::lock_guard<std::mutex> lock(mat->ctx->staging_mu);
    if (mat->d_luts != nullptr) {
        const AscendApi& api = load_ascend_api();
        if (!check_stream_usable(mat->ctx->stream_poisoned, "write_luts", err_buf, err_cap) ||
            !bind_ctx(api, mat->ctx, err_buf, err_cap)) {
            return -4;
        }
        const size_t copy_bytes = need_floats * sizeof(float);
        float* dst = static_cast<float*>(mat->d_luts) + static_cast<size_t>(row_start) * 4u;
        if (!check_acl(api.rtMemcpy(dst, copy_bytes, src_lut4, copy_bytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D write_luts", err_buf, err_cap)) {
            return -5;
        }
        return 0;
    }
    if (!invalidate_packed_dense(mat, err_buf, err_cap)) return -4;
    std::memcpy(
        mat->luts.data() + static_cast<size_t>(row_start) * 4u,
        src_lut4,
        need_floats * sizeof(float)
    );
    return 0;
}

void jx_ascend_bed2bit_destroy_packed_matrix(JxAscendPackedMatrix* mat) {
    if (!mat) return;
    if (mat->ctx) {
        const AscendApi& api = load_ascend_api();
        std::lock_guard<std::mutex> lock(mat->ctx->staging_mu);
        free_packed_hbm_locked(api, mat);
        if (mat->buf_dense_f32) {
            (void)invalidate_packed_dense(mat, nullptr, 0);
        }
    }
    delete mat;
}

int jx_ascend_bed2bit_ztz_resident_capped(
    JxAscendBed2BitCtx* ctx,
    const JxAscendPackedMatrix* mat,
    const float* v_rm,
    uint32_t k,
    double* out_y_f64,
    uint32_t accumulate_into_out,
    uint64_t staging_budget_cap_bytes,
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
    if (!check_stream_usable(ctx->stream_poisoned, "ztz_resident", err_buf, err_cap)) return -2;

    uint64_t min_extra = 0u;
    if (staging_budget_cap_bytes > 0u) {
        const uint32_t slab_cap = std::min(mat->m_rows, choose_panel_slab_rows(mat->n, sizeof(float)));
        const size_t v_bytes = static_cast<size_t>(mat->n) * static_cast<size_t>(k) * sizeof(float);
        const size_t t_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(k) * sizeof(float);
        const size_t y_bytes = v_bytes;
        auto extra_for = [](size_t cur_cap, size_t need) -> uint64_t {
            const size_t req = std::max<size_t>(need, 64u);
            return req > cur_cap ? static_cast<uint64_t>(req - cur_cap) : 0u;
        };
        min_extra = extra_for(ctx->cap_v, v_bytes)
            + extra_for(ctx->cap_t, t_bytes)
            + extra_for(ctx->cap_y, y_bytes);
    }
    maybe_materialize_dense_f32_locked(api, ctx, mat, staging_budget_cap_bytes, min_extra);
    return run_ztz_stream_slabs_locked(
        api, ctx,
        mat->packed.empty() ? nullptr : mat->packed.data(),
        mat->use_row_indices && !mat->row_idx.empty() ? mat->row_idx.data() : nullptr,
        mat->luts.empty() ? nullptr : mat->luts.data(),
        mat->bytes_per_snp,
        mat->m_rows,
        mat->n,
        v_rm,
        k,
        out_y_f64,
        accumulate_into_out,
        mat->buf_dense_f32,
        mat->d_packed ? mat : nullptr,
        staging_budget_cap_bytes,
        err_buf,
        err_cap
    );
}

static double ascend_host_resident_ss(
    const JxAscendPackedMatrix* mat,
    const uint32_t* sample_mult,
    uint32_t centered
) {
    const uint32_t n = mat->n;
    const uint32_t full_bytes = n >> 2;
    const uint32_t rem = n & 3u;
    const uint32_t* ridx = mat->use_row_indices && !mat->row_idx.empty() ? mat->row_idx.data() : nullptr;
    double total = 0.0;

    for (uint32_t r = 0u; r < mat->m_rows; ++r) {
        const uint32_t src_r = ridx ? ridx[r] : r;
        const uint8_t* row_ptr = mat->packed.data()
            + static_cast<size_t>(src_r) * static_cast<size_t>(mat->bytes_per_snp);
        uint64_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
        for (uint32_t b = 0u; b < full_bytes; ++b) {
            const uint32_t byte_u8 = row_ptr[b];
            const size_t s = static_cast<size_t>(b) * 4u;
            const uint32_t m0 = sample_mult[s];
            const uint32_t m1 = sample_mult[s + 1u];
            const uint32_t m2 = sample_mult[s + 2u];
            const uint32_t m3 = sample_mult[s + 3u];
            const uint32_t k0 = byte_u8 & 3u;
            const uint32_t k1 = (byte_u8 >> 2u) & 3u;
            const uint32_t k2 = (byte_u8 >> 4u) & 3u;
            const uint32_t k3 = (byte_u8 >> 6u) & 3u;
            c0 += (k0 == 0u ? m0 : 0u) + (k1 == 0u ? m1 : 0u) + (k2 == 0u ? m2 : 0u) + (k3 == 0u ? m3 : 0u);
            c1 += (k0 == 1u ? m0 : 0u) + (k1 == 1u ? m1 : 0u) + (k2 == 1u ? m2 : 0u) + (k3 == 1u ? m3 : 0u);
            c2 += (k0 == 2u ? m0 : 0u) + (k1 == 2u ? m1 : 0u) + (k2 == 2u ? m2 : 0u) + (k3 == 2u ? m3 : 0u);
            c3 += (k0 == 3u ? m0 : 0u) + (k1 == 3u ? m1 : 0u) + (k2 == 3u ? m2 : 0u) + (k3 == 3u ? m3 : 0u);
        }
        if (rem > 0u) {
            const uint32_t byte_u8 = row_ptr[full_bytes];
            const size_t s = static_cast<size_t>(full_bytes) * 4u;
            for (uint32_t lane = 0u; lane < rem; ++lane) {
                const uint32_t m = sample_mult[s + lane];
                const uint32_t k = (byte_u8 >> (lane * 2u)) & 3u;
                if (k == 0u) c0 += m;
                else if (k == 1u) c1 += m;
                else if (k == 2u) c2 += m;
                else c3 += m;
            }
        }
        const float* lut = mat->luts.data() + static_cast<size_t>(r) * 4u;
        const double v0 = static_cast<double>(lut[0]);
        const double v1 = static_cast<double>(lut[1]);
        const double v2 = static_cast<double>(lut[2]);
        const double v3 = static_cast<double>(lut[3]);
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
                total += (f0 * inv_n) * (f1 * d01 * d01 + f2 * d02 * d02 + f3 * d03 * d03)
                       + (f1 * inv_n) * (f2 * d12 * d12 + f3 * d13 * d13)
                       + (f2 * inv_n) * (f3 * d23 * d23);
            }
        } else {
            total += f0 * v0 * v0 + f1 * v1 * v1 + f2 * v2 * v2 + f3 * v3 * v3;
        }
    }
    return total;
}

int jx_ascend_bed2bit_resident_ss(
    JxAscendBed2BitCtx* ctx,
    const JxAscendPackedMatrix* mat,
    const uint32_t* sample_mult,
    uint32_t padded_n,
    uint32_t centered,
    double* out_sum_ss_f64,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !mat || !sample_mult || !out_sum_ss_f64) {
        write_err(err_buf, err_cap, "invalid arguments to ascend resident_ss");
        return -1;
    }
    if (mat->m_rows == 0u || mat->n == 0u) {
        *out_sum_ss_f64 = 0.0;
        return 0;
    }
    if (padded_n != mat->bytes_per_snp * 4u) {
        write_err(err_buf, err_cap, "padded_n mismatch in ascend resident_ss");
        return -2;
    }

    double n_total = 0.0;
    std::vector<float> mult_f32(mat->n, 0.0f);
    for (uint32_t i = 0u; i < mat->n; ++i) {
        const uint32_t m = sample_mult[i];
        n_total += static_cast<double>(m);
        mult_f32[i] = static_cast<float>(m);
    }
    if (n_total <= 0.0) {
        *out_sum_ss_f64 = 0.0;
        return 0;
    }

    const AscendApi& api = load_ascend_api();
    std::lock_guard<std::mutex> lock(ctx->staging_mu);

    // Host-RAM fallback: compute exact f64 SS directly on host without NPU launch.
    if (mat->d_packed == nullptr && mat->buf_dense_f32 == nullptr) {
        const double host_ss = ascend_host_resident_ss(mat, sample_mult, centered);
        if (!std::isfinite(host_ss) || host_ss < 0.0) {
            write_err(err_buf, err_cap, "Ascend host resident_ss produced non-finite or negative value");
            return -8;
        }
        *out_sum_ss_f64 = host_ss;
        return 0;
    }

    const bool use_hbm_unpack = (
        mat->buf_dense_f32 == nullptr &&
        mat->d_packed != nullptr &&
        mat->d_luts != nullptr &&
        api.has_unpack_kernel
    );
    const bool has_centered_ops = (
        centered == 0u ||
        (api.inplaceAddmmGetWs && api.inplaceAddmmRun && api.createScalar && api.destroyScalar)
    );
    if (!mat->buf_dense_f32 && !use_hbm_unpack) {
        if (!mat->packed.empty() && !mat->luts.empty()) {
            const double host_ss = ascend_host_resident_ss(mat, sample_mult, centered);
            if (!std::isfinite(host_ss) || host_ss < 0.0) {
                write_err(err_buf, err_cap, "Ascend host resident_ss produced non-finite or negative value");
                return -8;
            }
            *out_sum_ss_f64 = host_ss;
            return 0;
        }
        write_err(err_buf, err_cap, "Ascend resident_ss requires unpack kernel or dense/host matrix");
        return -3;
    }
    if (!api.mulGetWs || !api.mulRun || !has_centered_ops) {
        if (!mat->packed.empty() && !mat->luts.empty()) {
            const double host_ss = ascend_host_resident_ss(mat, sample_mult, centered);
            if (!std::isfinite(host_ss) || host_ss < 0.0) {
                write_err(err_buf, err_cap, "Ascend host resident_ss produced non-finite or negative value");
                return -8;
            }
            *out_sum_ss_f64 = host_ss;
            return 0;
        }
        write_err(err_buf, err_cap, "Ascend aclnnMul/aclnnInplaceAddmm unavailable for resident_ss");
        return -3;
    }

    if (!bind_ctx(api, ctx, err_buf, err_cap)) return -2;
    if (!check_stream_usable(ctx->stream_poisoned, "resident_ss", err_buf, err_cap)) return -2;

    const uint32_t unpack_blocks = use_hbm_unpack ? parse_ascend_unpack_blocks_env() : 0u;
    const uint32_t half_slab = std::max<uint32_t>(64u, choose_panel_slab_rows(mat->n, sizeof(float)) / 2u);
    const uint32_t slab_cap = std::min(mat->m_rows, half_slab);
    const size_t panel_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(mat->n) * sizeof(float);
    const size_t mult_bytes = static_cast<size_t>(mat->n) * sizeof(float);
    const size_t buf_v_bytes = (centered != 0u) ? (mult_bytes * 2u) : mult_bytes;
    const size_t vec_bytes = static_cast<size_t>(slab_cap) * sizeof(float);

    if (!ensure_device_buffer(api, ctx->device_id, ctx->buf_v, ctx->cap_v, buf_v_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, ctx->buf_out, ctx->cap_out, panel_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, ctx->buf_t, ctx->cap_t, vec_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_t, ctx->cap_host_t, vec_bytes, err_buf, err_cap)) {
        return -4;
    }
    if (centered != 0u) {
        if (!ensure_device_buffer(api, ctx->device_id, ctx->buf_y, ctx->cap_y, vec_bytes, err_buf, err_cap)) {
            return -4;
        }
    }
    if (!mat->buf_dense_f32 || centered != 0u) {
        ctx->max6_panel_cache_valid = false;
        if (!ensure_device_buffer(api, ctx->device_id, ctx->buf_panel, ctx->cap_panel, panel_bytes, err_buf, err_cap)) {
            return -4;
        }
    }

    if (centered != 0u) {
        std::vector<float> mult_and_ones(static_cast<size_t>(mat->n) * 2u, 1.0f);
        std::memcpy(mult_and_ones.data(), mult_f32.data(), mult_bytes);
        if (!check_acl(
                api.rtMemcpy(ctx->buf_v, buf_v_bytes, mult_and_ones.data(), buf_v_bytes, ACL_MEMCPY_HOST_TO_DEVICE),
                "H2D mult_and_ones in resident_ss", err_buf, err_cap)) {
            return -5;
        }
    } else {
        if (!check_acl(
                api.rtMemcpy(ctx->buf_v, mult_bytes, mult_f32.data(), mult_bytes, ACL_MEMCPY_HOST_TO_DEVICE),
                "H2D mult_f32 in resident_ss", err_buf, err_cap)) {
            return -5;
        }
    }

    aclTensor* ten_mult = make_2d_tensor(api, ctx->buf_v, mat->n, 1, ACL_FLOAT, false, mat->n, 1, 0);
    aclTensor* ten_ones = (centered != 0u)
        ? make_2d_tensor(api, static_cast<float*>(ctx->buf_v) + mat->n, 1, mat->n, ACL_FLOAT, false, 1, mat->n, 0)
        : nullptr;
    aclScalar* s_beta_one = nullptr;
    aclScalar* s_alpha_neg_inv_n = nullptr;
    if (centered != 0u) {
        float beta_one = 1.0f;
        float alpha_neg_inv_n = static_cast<float>(-1.0 / n_total);
        s_beta_one = api.createScalar(&beta_one, ACL_FLOAT);
        s_alpha_neg_inv_n = api.createScalar(&alpha_neg_inv_n, ACL_FLOAT);
    }
    if (!ten_mult || (centered != 0u && (!ten_ones || !s_beta_one || !s_alpha_neg_inv_n))) {
        if (ten_mult) api.destroyTensor(ten_mult);
        if (ten_ones) api.destroyTensor(ten_ones);
        if (s_beta_one) api.destroyScalar(s_beta_one);
        if (s_alpha_neg_inv_n) api.destroyScalar(s_alpha_neg_inv_n);
        write_err(err_buf, err_cap, "Ascend aclCreateTensor/Scalar failed in resident_ss");
        return -6;
    }

    double total_ss = 0.0;
    int rc = 0;
    bool stream_has_pending = false;
    for (uint32_t slab_start = 0u; slab_start < mat->m_rows; slab_start += slab_cap) {
        const uint32_t cur_m = std::min(slab_cap, mat->m_rows - slab_start);
        const size_t cur_vec_bytes = static_cast<size_t>(cur_m) * sizeof(float);
        const size_t cur_panel_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(mat->n) * sizeof(float);

        aclTensor* ten_z = nullptr;
        if (mat->buf_dense_f32 && centered == 0u) {
            const int64_t offset = static_cast<int64_t>(slab_start) * static_cast<int64_t>(mat->n);
            ten_z = make_2d_tensor(api, mat->buf_dense_f32, cur_m, mat->n, ACL_FLOAT, false, mat->m_rows, mat->n, offset);
        } else {
            if (mat->buf_dense_f32) {
                const float* src_ptr = static_cast<const float*>(mat->buf_dense_f32)
                    + static_cast<size_t>(slab_start) * static_cast<size_t>(mat->n);
                if (!check_acl(
                        api.rtMemcpyAsync(ctx->buf_panel, cur_panel_bytes, src_ptr, cur_panel_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx->stream),
                        "D2D dense slab copy in resident_ss", err_buf, err_cap)) {
                    rc = -7;
                    break;
                }
                stream_has_pending = true;
            } else {
                const int urc = api.unpackBed2BitF32(
                    ctx->stream,
                    static_cast<const uint8_t*>(mat->d_packed),
                    static_cast<const float*>(mat->d_luts),
                    static_cast<const uint32_t*>(mat->d_row_idx),
                    static_cast<float*>(ctx->buf_panel),
                    slab_start,
                    cur_m,
                    mat->n,
                    mat->bytes_per_snp,
                    unpack_blocks
                );
                if (urc != 0) {
                    write_err(err_buf, err_cap, "Ascend C unpack kernel failed in resident_ss (rc=" + std::to_string(urc) + ")");
                    rc = -7;
                    break;
                }
                stream_has_pending = true;
            }
            ten_z = make_2d_tensor(api, ctx->buf_panel, cur_m, mat->n, ACL_FLOAT, false, cur_m, mat->n, 0);
        }
        aclTensor* ten_z_sq = make_2d_tensor(api, ctx->buf_out, cur_m, mat->n, ACL_FLOAT, false, cur_m, mat->n, 0);
        aclTensor* ten_sumsq = make_2d_tensor(api, ctx->buf_t, cur_m, 1, ACL_FLOAT, false, cur_m, 1, 0);
        aclTensor* ten_sum = (centered != 0u)
            ? make_2d_tensor(api, ctx->buf_y, cur_m, 1, ACL_FLOAT, false, cur_m, 1, 0)
            : nullptr;
        if (!ten_z || !ten_z_sq || !ten_sumsq || (centered != 0u && !ten_sum)) {
            if (ten_z) api.destroyTensor(ten_z);
            if (ten_z_sq) api.destroyTensor(ten_z_sq);
            if (ten_sumsq) api.destroyTensor(ten_sumsq);
            if (ten_sum) api.destroyTensor(ten_sum);
            write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for slab in resident_ss");
            rc = -6;
            break;
        }

        bool ok = true;
        // Two-pass centering in FP32 avoids catastrophic cancellation of sum(z^2) - sum(z)^2/N:
        //   row_sum = Z @ mult_f32
        //   Z <- Z + (-1/N) * (row_sum @ 1^T)
        if (centered != 0u) {
            ok = run_mm_op(
                api, ctx->device_id, ctx->stream, ctx->stream_poisoned,
                ctx->buf_workspace, ctx->cap_workspace,
                ten_z, ten_mult, ten_sum, false, CUBE_MATH_KEEP_DTYPE, err_buf, err_cap
            );
            if (ok) {
                stream_has_pending = true;
                uint64_t ws_size = 0u;
                aclOpExecutor* exec = nullptr;
                aclnnStatus st = api.inplaceAddmmGetWs(
                    ten_z, ten_sum, ten_ones, s_beta_one, s_alpha_neg_inv_n,
                    CUBE_MATH_KEEP_DTYPE, &ws_size, &exec
                );
                ok = check_acl(st, "aclnnInplaceAddmmGetWorkspaceSize in resident_ss", err_buf, err_cap);
                if (ok && ws_size > 0u) {
                    ok = ensure_stream_workspace(
                        api, ctx->device_id, ctx->stream, ctx->stream_poisoned,
                        ctx->buf_workspace, ctx->cap_workspace,
                        static_cast<size_t>(ws_size), err_buf, err_cap
                    );
                }
                if (ok) {
                    st = api.inplaceAddmmRun(ws_size > 0u ? ctx->buf_workspace : nullptr, ws_size, exec, ctx->stream);
                    ok = check_acl(st, "aclnnInplaceAddmm in resident_ss", err_buf, err_cap);
                    if (ok) stream_has_pending = true;
                }
            }
        }
        // Z_sq = Z_work * Z_work (where Z_work is centered Z when centered!=0, else raw Z)
        if (ok) {
            uint64_t ws_size = 0u;
            aclOpExecutor* exec = nullptr;
            aclnnStatus st = api.mulGetWs(ten_z, ten_z, ten_z_sq, &ws_size, &exec);
            ok = check_acl(st, "aclnnMulGetWorkspaceSize in resident_ss", err_buf, err_cap);
            if (ok && ws_size > 0u) {
                ok = ensure_stream_workspace(
                    api, ctx->device_id, ctx->stream, ctx->stream_poisoned,
                    ctx->buf_workspace, ctx->cap_workspace,
                    static_cast<size_t>(ws_size), err_buf, err_cap
                );
            }
            if (ok) {
                st = api.mulRun(ws_size > 0u ? ctx->buf_workspace : nullptr, ws_size, exec, ctx->stream);
                ok = check_acl(st, "aclnnMul in resident_ss", err_buf, err_cap);
                if (ok) stream_has_pending = true;
            }
        }
        // row_ss = Z_sq @ mult_f32
        if (ok) {
            ok = run_mm_op(
                api, ctx->device_id, ctx->stream, ctx->stream_poisoned,
                ctx->buf_workspace, ctx->cap_workspace,
                ten_z_sq, ten_mult, ten_sumsq, false, CUBE_MATH_KEEP_DTYPE, err_buf, err_cap
            );
            if (ok) stream_has_pending = true;
        }
        // D2H small [cur_m] vector and sync
        if (ok) {
            ok = check_acl(
                api.rtMemcpyAsync(ctx->host_t, cur_vec_bytes, ctx->buf_t, cur_vec_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
                "D2H sumsq in resident_ss", err_buf, err_cap
            );
        }
        if (ok) {
            ok = sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync slab in resident_ss", err_buf, err_cap);
            if (ok) stream_has_pending = false;
        }

        api.destroyTensor(ten_z);
        api.destroyTensor(ten_z_sq);
        api.destroyTensor(ten_sumsq);
        if (ten_sum) api.destroyTensor(ten_sum);

        if (!ok) {
            rc = -7;
            break;
        }

        const float* sumsq_src = static_cast<const float*>(ctx->host_t);
        for (uint32_t r = 0u; r < cur_m; ++r) {
            const double v = static_cast<double>(sumsq_src[r]);
            if (!std::isfinite(v) || v < 0.0) {
                write_err(err_buf, err_cap, "Ascend resident_ss produced non-finite or negative row sum-of-squares");
                rc = -8;
                break;
            }
            total_ss += v;
        }
        if (rc != 0) {
            break;
        }
    }

    api.destroyTensor(ten_mult);
    if (ten_ones) api.destroyTensor(ten_ones);
    if (s_beta_one) api.destroyScalar(s_beta_one);
    if (s_alpha_neg_inv_n) api.destroyScalar(s_alpha_neg_inv_n);
    if (rc != 0) {
        if (stream_has_pending && !ctx->stream_poisoned) {
            drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
        }
        return rc;
    }
    if (!std::isfinite(total_ss) || total_ss < 0.0) {
        write_err(err_buf, err_cap, "Ascend resident_ss accumulated non-finite or negative total sum-of-squares");
        return -8;
    }

    *out_sum_ss_f64 = total_ss;
    return 0;
}

static void ascend_host_resident_ss_batch(
    const JxAscendPackedMatrix* mat,
    const uint32_t* sample_mults_rm,
    uint32_t padded_n,
    uint32_t k,
    uint32_t centered,
    double* out_sum_ss_f64
) {
    for (uint32_t c = 0u; c < k; ++c) {
        out_sum_ss_f64[c] = 0.0;
    }
    const uint32_t n = mat->n;
    const uint32_t full_bytes = n >> 2;
    const uint32_t rem = n & 3u;
    const uint32_t* ridx = mat->use_row_indices && !mat->row_idx.empty() ? mat->row_idx.data() : nullptr;

    for (uint32_t r = 0u; r < mat->m_rows; ++r) {
        const uint32_t src_r = ridx ? ridx[r] : r;
        const uint8_t* row_ptr = mat->packed.data()
            + static_cast<size_t>(src_r) * static_cast<size_t>(mat->bytes_per_snp);
        const float* lut = mat->luts.data() + static_cast<size_t>(r) * 4u;
        const double v0 = static_cast<double>(lut[0]);
        const double v1 = static_cast<double>(lut[1]);
        const double v2 = static_cast<double>(lut[2]);
        const double v3 = static_cast<double>(lut[3]);
        const double d01 = v0 - v1; const double d01_sq = d01 * d01;
        const double d02 = v0 - v2; const double d02_sq = d02 * d02;
        const double d03 = v0 - v3; const double d03_sq = d03 * d03;
        const double d12 = v1 - v2; const double d12_sq = d12 * d12;
        const double d13 = v1 - v3; const double d13_sq = d13 * d13;
        const double d23 = v2 - v3; const double d23_sq = d23 * d23;
        const double v0_sq = v0 * v0;
        const double v1_sq = v1 * v1;
        const double v2_sq = v2 * v2;
        const double v3_sq = v3 * v3;

        for (uint32_t c = 0u; c < k; ++c) {
            const uint32_t* sample_mult = sample_mults_rm
                + static_cast<size_t>(c) * static_cast<size_t>(padded_n);
            uint64_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
            for (uint32_t b = 0u; b < full_bytes; ++b) {
                const uint32_t byte_u8 = row_ptr[b];
                const size_t s = static_cast<size_t>(b) * 4u;
                const uint32_t m0 = sample_mult[s];
                const uint32_t m1 = sample_mult[s + 1u];
                const uint32_t m2 = sample_mult[s + 2u];
                const uint32_t m3 = sample_mult[s + 3u];
                const uint32_t k0 = byte_u8 & 3u;
                const uint32_t k1 = (byte_u8 >> 2u) & 3u;
                const uint32_t k2 = (byte_u8 >> 4u) & 3u;
                const uint32_t k3 = (byte_u8 >> 6u) & 3u;
                c0 += (k0 == 0u ? m0 : 0u) + (k1 == 0u ? m1 : 0u) + (k2 == 0u ? m2 : 0u) + (k3 == 0u ? m3 : 0u);
                c1 += (k0 == 1u ? m0 : 0u) + (k1 == 1u ? m1 : 0u) + (k2 == 1u ? m2 : 0u) + (k3 == 1u ? m3 : 0u);
                c2 += (k0 == 2u ? m0 : 0u) + (k1 == 2u ? m1 : 0u) + (k2 == 2u ? m2 : 0u) + (k3 == 2u ? m3 : 0u);
                c3 += (k0 == 3u ? m0 : 0u) + (k1 == 3u ? m1 : 0u) + (k2 == 3u ? m2 : 0u) + (k3 == 3u ? m3 : 0u);
            }
            if (rem > 0u) {
                const uint32_t byte_u8 = row_ptr[full_bytes];
                const size_t s = static_cast<size_t>(full_bytes) * 4u;
                for (uint32_t lane = 0u; lane < rem; ++lane) {
                    const uint32_t m = sample_mult[s + lane];
                    const uint32_t code = (byte_u8 >> (lane * 2u)) & 3u;
                    if (code == 0u) c0 += m;
                    else if (code == 1u) c1 += m;
                    else if (code == 2u) c2 += m;
                    else c3 += m;
                }
            }
            const double f0 = static_cast<double>(c0);
            const double f1 = static_cast<double>(c1);
            const double f2 = static_cast<double>(c2);
            const double f3 = static_cast<double>(c3);
            if (centered != 0u) {
                const double n_tot = f0 + f1 + f2 + f3;
                if (n_tot > 0.0) {
                    const double inv_n = 1.0 / n_tot;
                    out_sum_ss_f64[c] += (f0 * inv_n) * (f1 * d01_sq + f2 * d02_sq + f3 * d03_sq)
                                       + (f1 * inv_n) * (f2 * d12_sq + f3 * d13_sq)
                                       + (f2 * inv_n) * (f3 * d23_sq);
                }
            } else {
                out_sum_ss_f64[c] += f0 * v0_sq + f1 * v1_sq + f2 * v2_sq + f3 * v3_sq;
            }
        }
    }
}

static int ascend_resident_ss_batch_npu_locked(
    const AscendApi& api,
    JxAscendBed2BitCtx* ctx,
    const JxAscendPackedMatrix* mat,
    const uint32_t* sample_mults_rm,
    uint32_t k,
    uint32_t centered,
    double* out_sum_ss_f64,
    char* err_buf,
    size_t err_cap
) {
    const uint32_t m_rows = mat->m_rows;
    const uint32_t n = mat->n;
    const uint32_t padded_n = mat->bytes_per_snp * 4u;

    std::vector<double> n_totals(k, 0.0);
    bool any_nonzero = false;
    for (uint32_t c = 0u; c < k; ++c) {
        const uint32_t* col_src = sample_mults_rm + static_cast<size_t>(c) * static_cast<size_t>(padded_n);
        double n_tot = 0.0;
        for (uint32_t s = 0u; s < n; ++s) {
            n_tot += static_cast<double>(col_src[s]);
        }
        n_totals[c] = n_tot;
        if (n_tot > 0.0) {
            any_nonzero = true;
        }
        out_sum_ss_f64[c] = 0.0;
    }
    if (!any_nonzero) {
        return 0;
    }

    const bool use_hbm_unpack = (
        mat->buf_dense_f32 == nullptr &&
        mat->d_packed != nullptr &&
        mat->d_luts != nullptr &&
        api.has_unpack_kernel
    );
    const bool has_centered_ops = (
        centered == 0u ||
        (api.inplaceAddmmGetWs && api.inplaceAddmmRun && api.createScalar && api.destroyScalar)
    );
    if (!mat->buf_dense_f32 && !use_hbm_unpack) {
        if (!mat->packed.empty() && !mat->luts.empty()) {
            ascend_host_resident_ss_batch(mat, sample_mults_rm, padded_n, k, centered, out_sum_ss_f64);
            for (uint32_t c = 0u; c < k; ++c) {
                if (!std::isfinite(out_sum_ss_f64[c]) || out_sum_ss_f64[c] < 0.0) {
                    write_err(err_buf, err_cap, "Ascend host resident_ss_batch produced non-finite or negative value");
                    return -8;
                }
            }
            return 0;
        }
        write_err(err_buf, err_cap, "Ascend resident_ss_batch requires unpack kernel or dense/host matrix");
        return -3;
    }
    if (!api.mulGetWs || !api.mulRun || !has_centered_ops) {
        if (!mat->packed.empty() && !mat->luts.empty()) {
            ascend_host_resident_ss_batch(mat, sample_mults_rm, padded_n, k, centered, out_sum_ss_f64);
            for (uint32_t c = 0u; c < k; ++c) {
                if (!std::isfinite(out_sum_ss_f64[c]) || out_sum_ss_f64[c] < 0.0) {
                    write_err(err_buf, err_cap, "Ascend host resident_ss_batch produced non-finite or negative value");
                    return -8;
                }
            }
            return 0;
        }
        write_err(err_buf, err_cap, "Ascend aclnnMul/aclnnInplaceAddmm unavailable for resident_ss_batch");
        return -3;
    }

    if (!bind_ctx(api, ctx, err_buf, err_cap)) return -2;
    if (!check_stream_usable(ctx->stream_poisoned, "resident_ss_batch", err_buf, err_cap)) return -2;

    // Transpose valid sample multiplicities [k, padded_n] -> [n, k] row-major FP32 (ignoring
    // padding tail [n..padded_n)), optionally appending an all-ones column for row-mean shift.
    const size_t m_elems = static_cast<size_t>(n) * static_cast<size_t>(k);
    const size_t v_elems = (centered != 0u) ? (m_elems + static_cast<size_t>(n)) : m_elems;
    const size_t buf_v_bytes = v_elems * sizeof(float);
    std::vector<float> host_m_aug(v_elems, 1.0f);
    for (uint32_t c = 0u; c < k; ++c) {
        const uint32_t* col_src = sample_mults_rm + static_cast<size_t>(c) * static_cast<size_t>(padded_n);
        for (uint32_t s = 0u; s < n; ++s) {
            host_m_aug[static_cast<size_t>(s) * static_cast<size_t>(k) + c] = static_cast<float>(col_src[s]);
        }
    }

    const uint32_t unpack_blocks = use_hbm_unpack ? parse_ascend_unpack_blocks_env() : 0u;
    const uint32_t panel_copies = (mat->buf_dense_f32 && centered == 0u) ? 1u : 2u;
    // Cap default resident_ss_batch panel to 256 MiB (matching PCG HBM unpack default;
    // overridable via JX_ASCEND_PANEL_MIB) to avoid inflating ctx->buf_panel to 2 GiB.
    const uint32_t max_rows_panel = choose_adaptive_panel_slab_rows(
        api, ctx->cap_panel, n, sizeof(float), panel_copies, 256u * 1024u * 1024u
    );
    const uint32_t out_row_planes = (centered != 0u) ? 2u : 1u;
    constexpr size_t MAX_SS_OUT_BYTES = 64u * 1024u * 1024u;
    constexpr size_t SS_OUT_ALIGN_FLOATS = 128u; // 512-byte alignment for Ascend Fixpipe/DMA
    auto align_up_ss_out = [](size_t floats) -> size_t {
        return (floats + (SS_OUT_ALIGN_FLOATS - 1u)) & ~(SS_OUT_ALIGN_FLOATS - 1u);
    };
    const size_t out_row_bytes = std::max<size_t>(static_cast<size_t>(k) * out_row_planes * sizeof(float), 4u);
    const uint32_t max_rows_out_window = std::min<uint32_t>(
        m_rows,
        std::max<uint32_t>(64u, static_cast<uint32_t>(MAX_SS_OUT_BYTES / out_row_bytes))
    );
    const uint32_t slab_cap = std::min(m_rows, std::min(max_rows_panel, max_rows_out_window));
    const size_t panel_slab_floats = static_cast<size_t>(slab_cap) * static_cast<size_t>(n);
    const size_t panel_bytes = panel_slab_floats * static_cast<size_t>(panel_copies) * sizeof(float);
    // Allocate an output window large enough to accumulate many slabs (often all m_rows)
    // on-device before issuing a single D2H + stream sync, with 512B alignment per slab.
    const size_t single_slab_aligned_floats = align_up_ss_out(
        static_cast<size_t>(slab_cap) * static_cast<size_t>(k) * static_cast<size_t>(out_row_planes)
    );
    const size_t est_slabs_in_window = (static_cast<size_t>(max_rows_out_window) + static_cast<size_t>(slab_cap) - 1u) / static_cast<size_t>(slab_cap);
    const size_t out_window_floats = std::max<size_t>(
        single_slab_aligned_floats,
        align_up_ss_out(
            static_cast<size_t>(max_rows_out_window) * static_cast<size_t>(k) * static_cast<size_t>(out_row_planes)
            + est_slabs_in_window * SS_OUT_ALIGN_FLOATS
        )
    );
    const size_t out_bytes = out_window_floats * sizeof(float);
    const size_t sum_vec_bytes = static_cast<size_t>(slab_cap) * sizeof(float);

    ctx->max6_panel_cache_valid = false;
    if (!ensure_device_buffer(api, ctx->device_id, ctx->buf_v, ctx->cap_v, buf_v_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, ctx->buf_panel, ctx->cap_panel, panel_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, ctx->buf_t, ctx->cap_t, out_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_t, ctx->cap_host_t, out_bytes, err_buf, err_cap)) {
        return -4;
    }
    if (centered != 0u) {
        if (!ensure_device_buffer(api, ctx->device_id, ctx->buf_y, ctx->cap_y, sum_vec_bytes, err_buf, err_cap)) {
            return -4;
        }
    }

    if (!check_acl(
            api.rtMemcpy(ctx->buf_v, buf_v_bytes, host_m_aug.data(), buf_v_bytes, ACL_MEMCPY_HOST_TO_DEVICE),
            "H2D mult matrix in resident_ss_batch", err_buf, err_cap)) {
        return -5;
    }

    aclTensor* ten_m = make_2d_tensor(api, ctx->buf_v, n, k, ACL_FLOAT, false, n, k, 0);
    aclTensor* ten_ones_col = (centered != 0u)
        ? make_2d_tensor(api, static_cast<float*>(ctx->buf_v) + m_elems, n, 1, ACL_FLOAT, false, n, 1, 0)
        : nullptr;
    aclTensor* ten_ones_row = (centered != 0u)
        ? make_2d_tensor(api, static_cast<float*>(ctx->buf_v) + m_elems, 1, n, ACL_FLOAT, false, 1, n, 0)
        : nullptr;
    aclScalar* s_beta_one = nullptr;
    aclScalar* s_alpha_neg_inv_n = nullptr;
    if (centered != 0u) {
        float beta_one = 1.0f;
        float alpha_neg_inv_n = static_cast<float>(-1.0 / static_cast<double>(n));
        s_beta_one = api.createScalar(&beta_one, ACL_FLOAT);
        s_alpha_neg_inv_n = api.createScalar(&alpha_neg_inv_n, ACL_FLOAT);
    }
    if (!ten_m || (centered != 0u && (!ten_ones_col || !ten_ones_row || !s_beta_one || !s_alpha_neg_inv_n))) {
        if (ten_m) api.destroyTensor(ten_m);
        if (ten_ones_col) api.destroyTensor(ten_ones_col);
        if (ten_ones_row) api.destroyTensor(ten_ones_row);
        if (s_beta_one) api.destroyScalar(s_beta_one);
        if (s_alpha_neg_inv_n) api.destroyScalar(s_alpha_neg_inv_n);
        write_err(err_buf, err_cap, "Ascend aclCreateTensor/Scalar failed in resident_ss_batch");
        return -6;
    }

    int rc = 0;
    bool stream_has_pending = false;
    struct PendingSsSlab {
        uint32_t cur_m;
        size_t float_offset;
    };
    std::vector<PendingSsSlab> pending_slabs;
    pending_slabs.reserve((m_rows + slab_cap - 1u) / slab_cap);
    size_t out_float_offset = 0u;

    auto flush_pending_slabs = [&]() -> bool {
        if (pending_slabs.empty()) return true;
        const size_t copy_bytes = out_float_offset * sizeof(float);
        if (!check_acl(
                api.rtMemcpyAsync(ctx->host_t, copy_bytes, ctx->buf_t, copy_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
                "D2H batched sums in resident_ss_batch", err_buf, err_cap)) {
            rc = -7;
            return false;
        }
        if (!sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync batched slabs in resident_ss_batch", err_buf, err_cap)) {
            rc = -7;
            return false;
        }
        stream_has_pending = false;
        const float* base_out = static_cast<const float*>(ctx->host_t);
        for (const auto& ps : pending_slabs) {
            const float* out_src = base_out + ps.float_offset;
            if (centered != 0u) {
                const float* s1_ptr = out_src;
                const float* s2_ptr = out_src + static_cast<size_t>(ps.cur_m) * static_cast<size_t>(k);
                for (uint32_t r = 0u; r < ps.cur_m; ++r) {
                    const float* s1_row = s1_ptr + static_cast<size_t>(r) * static_cast<size_t>(k);
                    const float* s2_row = s2_ptr + static_cast<size_t>(r) * static_cast<size_t>(k);
                    for (uint32_t c = 0u; c < k; ++c) {
                        if (n_totals[c] <= 0.0) continue;
                        const double s1 = static_cast<double>(s1_row[c]);
                        const double s2 = static_cast<double>(s2_row[c]);
                        if (!std::isfinite(s1) || !std::isfinite(s2)) {
                            write_err(err_buf, err_cap, "Ascend resident_ss_batch produced non-finite intermediate sum");
                            rc = -8;
                            return false;
                        }
                        const double row_ss = s2 - (s1 * s1) / n_totals[c];
                        if (row_ss > 0.0) {
                            out_sum_ss_f64[c] += row_ss;
                        }
                    }
                }
            } else {
                for (uint32_t r = 0u; r < ps.cur_m; ++r) {
                    const float* s2_row = out_src + static_cast<size_t>(r) * static_cast<size_t>(k);
                    for (uint32_t c = 0u; c < k; ++c) {
                        if (n_totals[c] <= 0.0) continue;
                        const double v = static_cast<double>(s2_row[c]);
                        if (!std::isfinite(v) || v < 0.0) {
                            write_err(err_buf, err_cap, "Ascend resident_ss_batch produced non-finite or negative row sum-of-squares");
                            rc = -8;
                            return false;
                        }
                        out_sum_ss_f64[c] += v;
                    }
                }
            }
        }
        pending_slabs.clear();
        out_float_offset = 0u;
        return true;
    };

    // Bound queued async slabs so CANN never accumulates tens of thousands of
    // unflushed ops when slab_cap is small (e.g. under JX_ASCEND_PANEL_MIB=128).
    constexpr size_t MAX_PENDING_SS_SLABS = 64u;
    for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += slab_cap) {
        const uint32_t cur_m = std::min(slab_cap, m_rows - slab_start);
        const size_t cur_panel_floats = static_cast<size_t>(cur_m) * static_cast<size_t>(n);
        const size_t cur_panel_bytes = cur_panel_floats * sizeof(float);
        const size_t cur_out_floats = static_cast<size_t>(cur_m) * static_cast<size_t>(k) * static_cast<size_t>(out_row_planes);
        const size_t cur_out_stride_floats = align_up_ss_out(cur_out_floats);
        if (pending_slabs.size() >= MAX_PENDING_SS_SLABS || out_float_offset + cur_out_stride_floats > out_window_floats) {
            if (!flush_pending_slabs()) break;
        }

        float* panel_front = static_cast<float*>(ctx->buf_panel);
        float* panel_back = panel_front + cur_panel_floats;

        aclTensor* ten_z = nullptr;
        if (mat->buf_dense_f32 && centered == 0u) {
            const int64_t offset = static_cast<int64_t>(slab_start) * static_cast<int64_t>(n);
            ten_z = make_2d_tensor(api, mat->buf_dense_f32, cur_m, n, ACL_FLOAT, false, m_rows, n, offset);
        } else {
            if (mat->buf_dense_f32) {
                const float* src_ptr = static_cast<const float*>(mat->buf_dense_f32)
                    + static_cast<size_t>(slab_start) * static_cast<size_t>(n);
                if (!check_acl(
                        api.rtMemcpyAsync(panel_front, cur_panel_bytes, src_ptr, cur_panel_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx->stream),
                        "D2D dense slab copy in resident_ss_batch", err_buf, err_cap)) {
                    rc = -7;
                    break;
                }
                stream_has_pending = true;
            } else {
                const int urc = api.unpackBed2BitF32(
                    ctx->stream,
                    static_cast<const uint8_t*>(mat->d_packed),
                    static_cast<const float*>(mat->d_luts),
                    static_cast<const uint32_t*>(mat->d_row_idx),
                    panel_front,
                    slab_start,
                    cur_m,
                    n,
                    mat->bytes_per_snp,
                    unpack_blocks
                );
                if (urc != 0) {
                    write_err(err_buf, err_cap, "Ascend C unpack kernel failed in resident_ss_batch (rc=" + std::to_string(urc) + ")");
                    rc = -7;
                    break;
                }
                stream_has_pending = true;
            }
            ten_z = make_2d_tensor(api, panel_front, cur_m, n, ACL_FLOAT, false, cur_m, n, 0);
        }

        float* z_sq_ptr = (mat->buf_dense_f32 && centered == 0u) ? panel_front : panel_back;
        aclTensor* ten_z_sq = make_2d_tensor(api, z_sq_ptr, cur_m, n, ACL_FLOAT, false, cur_m, n, 0);
        aclTensor* ten_sum = (centered != 0u)
            ? make_2d_tensor(api, ctx->buf_y, cur_m, 1, ACL_FLOAT, false, cur_m, 1, 0)
            : nullptr;
        aclTensor* ten_mm_lhs = (centered != 0u)
            ? make_2d_tensor(api, panel_front, cur_m * 2u, n, ACL_FLOAT, false, cur_m * 2u, n, 0)
            : ten_z_sq;
        aclTensor* ten_mm_out = make_2d_tensor(
            api, static_cast<float*>(ctx->buf_t) + out_float_offset,
            cur_m * out_row_planes, k, ACL_FLOAT, false, cur_m * out_row_planes, k, 0
        );

        if (!ten_z || !ten_z_sq || !ten_mm_lhs || !ten_mm_out || (centered != 0u && !ten_sum)) {
            if (ten_z) api.destroyTensor(ten_z);
            if (ten_z_sq) api.destroyTensor(ten_z_sq);
            if (ten_sum) api.destroyTensor(ten_sum);
            if (ten_mm_lhs && ten_mm_lhs != ten_z_sq) api.destroyTensor(ten_mm_lhs);
            if (ten_mm_out) api.destroyTensor(ten_mm_out);
            write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for slab in resident_ss_batch");
            rc = -6;
            break;
        }

        bool ok = true;
        // Shift each row by its unweighted sample mean before squaring so large constant
        // offsets in LUTs cannot trigger catastrophic FP32 cancellation when computing
        // E[(Z - mu)^2] = E[Z'^2] - E[Z']^2.
        if (centered != 0u) {
            ok = run_mm_op(
                api, ctx->device_id, ctx->stream, ctx->stream_poisoned,
                ctx->buf_workspace, ctx->cap_workspace,
                ten_z, ten_ones_col, ten_sum, false, CUBE_MATH_KEEP_DTYPE, err_buf, err_cap
            );
            if (ok) {
                stream_has_pending = true;
                uint64_t ws_size = 0u;
                aclOpExecutor* exec = nullptr;
                aclnnStatus st = api.inplaceAddmmGetWs(
                    ten_z, ten_sum, ten_ones_row, s_beta_one, s_alpha_neg_inv_n,
                    CUBE_MATH_KEEP_DTYPE, &ws_size, &exec
                );
                ok = check_acl(st, "aclnnInplaceAddmmGetWorkspaceSize in resident_ss_batch", err_buf, err_cap);
                if (ok && ws_size > 0u) {
                    ok = ensure_stream_workspace(
                        api, ctx->device_id, ctx->stream, ctx->stream_poisoned,
                        ctx->buf_workspace, ctx->cap_workspace,
                        static_cast<size_t>(ws_size), err_buf, err_cap
                    );
                }
                if (ok) {
                    st = api.inplaceAddmmRun(ws_size > 0u ? ctx->buf_workspace : nullptr, ws_size, exec, ctx->stream);
                    ok = check_acl(st, "aclnnInplaceAddmm in resident_ss_batch", err_buf, err_cap);
                    if (ok) stream_has_pending = true;
                }
            }
        }
        // Z_sq = Z' * Z'
        if (ok) {
            uint64_t ws_size = 0u;
            aclOpExecutor* exec = nullptr;
            aclnnStatus st = api.mulGetWs(ten_z, ten_z, ten_z_sq, &ws_size, &exec);
            ok = check_acl(st, "aclnnMulGetWorkspaceSize in resident_ss_batch", err_buf, err_cap);
            if (ok && ws_size > 0u) {
                ok = ensure_stream_workspace(
                    api, ctx->device_id, ctx->stream, ctx->stream_poisoned,
                    ctx->buf_workspace, ctx->cap_workspace,
                    static_cast<size_t>(ws_size), err_buf, err_cap
                );
            }
            if (ok) {
                st = api.mulRun(ws_size > 0u ? ctx->buf_workspace : nullptr, ws_size, exec, ctx->stream);
                ok = check_acl(st, "aclnnMul in resident_ss_batch", err_buf, err_cap);
                if (ok) stream_has_pending = true;
            }
        }
        // Batched Cube MM: [S1; S2] = [Z'; Z'^2] @ M (or S2 = Z^2 @ M when uncentered)
        if (ok) {
            ok = run_mm_op(
                api, ctx->device_id, ctx->stream, ctx->stream_poisoned,
                ctx->buf_workspace, ctx->cap_workspace,
                ten_mm_lhs, ten_m, ten_mm_out, false, CUBE_MATH_KEEP_DTYPE, err_buf, err_cap
            );
            if (ok) stream_has_pending = true;
        }
        api.destroyTensor(ten_z);
        api.destroyTensor(ten_z_sq);
        if (ten_sum) api.destroyTensor(ten_sum);
        if (ten_mm_lhs != ten_z_sq) api.destroyTensor(ten_mm_lhs);
        api.destroyTensor(ten_mm_out);

        if (!ok) {
            rc = -7;
            break;
        }
        pending_slabs.push_back(PendingSsSlab{cur_m, out_float_offset});
        out_float_offset += cur_out_stride_floats;
    }
    if (rc == 0) {
        (void)flush_pending_slabs();
    }

    api.destroyTensor(ten_m);
    if (ten_ones_col) api.destroyTensor(ten_ones_col);
    if (ten_ones_row) api.destroyTensor(ten_ones_row);
    if (s_beta_one) api.destroyScalar(s_beta_one);
    if (s_alpha_neg_inv_n) api.destroyScalar(s_alpha_neg_inv_n);
    if (rc != 0) {
        if (stream_has_pending && !ctx->stream_poisoned) {
            drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
        }
        return rc;
    }
    for (uint32_t c = 0u; c < k; ++c) {
        if (!std::isfinite(out_sum_ss_f64[c]) || out_sum_ss_f64[c] < 0.0) {
            write_err(err_buf, err_cap, "Ascend resident_ss_batch accumulated non-finite or negative total sum-of-squares");
            return -8;
        }
    }
    return 0;
}

int jx_ascend_bed2bit_resident_ss_batch(
    JxAscendBed2BitCtx* ctx,
    const JxAscendPackedMatrix* mat,
    const uint32_t* sample_mults_rm,
    uint32_t padded_n,
    uint32_t k,
    uint32_t centered,
    double* out_sum_ss_f64,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !mat || !sample_mults_rm || !out_sum_ss_f64 || k == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to ascend resident_ss_batch");
        return -1;
    }
    if (mat->m_rows == 0u || mat->n == 0u) {
        for (uint32_t c = 0u; c < k; ++c) out_sum_ss_f64[c] = 0.0;
        return 0;
    }
    if (padded_n != mat->bytes_per_snp * 4u) {
        write_err(err_buf, err_cap, "padded_n mismatch in ascend resident_ss_batch");
        return -2;
    }
    const AscendApi& api = load_ascend_api();
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (mat->d_packed == nullptr && mat->buf_dense_f32 == nullptr) {
        ascend_host_resident_ss_batch(mat, sample_mults_rm, padded_n, k, centered, out_sum_ss_f64);
        for (uint32_t c = 0u; c < k; ++c) {
            if (!std::isfinite(out_sum_ss_f64[c]) || out_sum_ss_f64[c] < 0.0) {
                write_err(err_buf, err_cap, "Ascend host resident_ss_batch produced non-finite or negative value");
                return -8;
            }
        }
        return 0;
    }
    return ascend_resident_ss_batch_npu_locked(
        api, ctx, mat, sample_mults_rm, k, centered, out_sum_ss_f64, err_buf, err_cap
    );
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
    return jx_ascend_bed2bit_ztz_resident_capped(
        ctx, mat, v_rm, k, out_y_f64, accumulate_into_out, 0u, err_buf, err_cap
    );
}

int jx_ascend_bed2bit_ztz_chunk_capped(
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
    uint64_t staging_budget_cap_bytes,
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
        v_rm, k, out_y_f64, accumulate_into_out, nullptr, nullptr,
        staging_budget_cap_bytes, err_buf, err_cap
    );
}

int jx_ascend_bed2bit_ztz_chunk(
    JxAscendBed2BitCtx* ctx,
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
    return jx_ascend_bed2bit_ztz_chunk_capped(
        ctx, packed, packed_bytes, bytes_per_snp, row_indices, lut4,
        m_rows, n, v_rm, k, out_y_f64, accumulate_into_out, 0u, err_buf, err_cap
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
    if (!check_stream_usable(ctx->stream_poisoned, "gemm_fwd", err_buf, err_cap)) return -2;

    const void* rhs_v_cm = (rhs->k == 1u) ? rhs->buf : rhs->buf_cm;
    if (rhs_v_cm != nullptr && should_use_ascend_fused_fwd(api, n, rhs->k)) {
        const uint32_t blocks = parse_ascend_unpack_blocks_env();
        constexpr size_t MAX_STREAM_FUSED_PACKED_BYTES = 32u * 1024u * 1024u;
        constexpr size_t MAX_FUSED_OUT_BYTES = 16u * 1024u * 1024u;
        const size_t row_out_bytes = static_cast<size_t>(rhs->k) * sizeof(float);
        const size_t max_rows_by_packed = std::max<size_t>(64u, MAX_STREAM_FUSED_PACKED_BYTES / std::max<size_t>(bytes_per_snp, 1u));
        const size_t max_rows_by_out = std::max<size_t>(64u, MAX_FUSED_OUT_BYTES / std::max<size_t>(row_out_bytes, 4u));
        const uint32_t fused_slab_cap = std::min<uint32_t>(m_rows, static_cast<uint32_t>(std::min(max_rows_by_packed, max_rows_by_out)));
        const size_t packed_slab_bytes = static_cast<size_t>(fused_slab_cap) * static_cast<size_t>(bytes_per_snp);
        const size_t luts_slab_bytes = static_cast<size_t>(fused_slab_cap) * 4u * sizeof(float);
        const size_t out_slab_bytes = static_cast<size_t>(fused_slab_cap) * row_out_bytes;
        if (!ensure_device_buffer(api, ctx->device_id, ctx->buf_packed, ctx->cap_packed, packed_slab_bytes, err_buf, err_cap) ||
            !ensure_device_buffer(api, ctx->device_id, ctx->buf_luts, ctx->cap_luts, luts_slab_bytes, err_buf, err_cap) ||
            !ensure_device_buffer(api, ctx->device_id, ctx->buf_out, ctx->cap_out, out_slab_bytes, err_buf, err_cap) ||
            !ensure_pinned_host_buffer(api, ctx->host_packed, ctx->cap_host_packed, packed_slab_bytes, err_buf, err_cap) ||
            !ensure_pinned_host_buffer(api, ctx->host_luts, ctx->cap_host_luts, luts_slab_bytes, err_buf, err_cap) ||
            !ensure_pinned_host_buffer(api, ctx->host_y, ctx->cap_host_y, out_slab_bytes, err_buf, err_cap)) {
            return -4;
        }
        for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += fused_slab_cap) {
            const uint32_t cur_m = std::min(fused_slab_cap, m_rows - slab_start);
            const size_t cur_packed_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(bytes_per_snp);
            const size_t cur_luts_bytes = static_cast<size_t>(cur_m) * 4u * sizeof(float);
            const size_t cur_out_bytes = static_cast<size_t>(cur_m) * row_out_bytes;
            if (!row_indices) {
                std::memcpy(
                    ctx->host_packed,
                    packed + static_cast<size_t>(slab_start) * static_cast<size_t>(bytes_per_snp),
                    cur_packed_bytes
                );
            } else {
                uint8_t* dst = static_cast<uint8_t*>(ctx->host_packed);
                for (uint32_t r = 0u; r < cur_m; ++r) {
                    const uint32_t src_r = row_indices[slab_start + r];
                    std::memcpy(
                        dst + static_cast<size_t>(r) * static_cast<size_t>(bytes_per_snp),
                        packed + static_cast<size_t>(src_r) * static_cast<size_t>(bytes_per_snp),
                        bytes_per_snp
                    );
                }
            }
            std::memcpy(ctx->host_luts, lut4 + static_cast<size_t>(slab_start) * 4u, cur_luts_bytes);
            if (!check_acl(
                    api.rtMemcpyAsync(ctx->buf_packed, cur_packed_bytes, ctx->host_packed, cur_packed_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream),
                    "H2D packed in fused gemm_fwd", err_buf, err_cap) ||
                !check_acl(
                    api.rtMemcpyAsync(ctx->buf_luts, cur_luts_bytes, ctx->host_luts, cur_luts_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream),
                    "H2D luts in fused gemm_fwd", err_buf, err_cap)) {
                drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
                return -5;
            }
            const int frc = api.bed2bitGemmFwdF32(
                ctx->stream,
                static_cast<const uint8_t*>(ctx->buf_packed),
                static_cast<const float*>(ctx->buf_luts),
                nullptr,
                static_cast<const float*>(rhs_v_cm),
                static_cast<float*>(ctx->buf_out),
                0u, cur_m, n, rhs->k, bytes_per_snp, blocks
            );
            if (frc != 0) {
                drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
                write_err(err_buf, err_cap, "Ascend C fused gemm_fwd kernel failed (rc=" + std::to_string(frc) + ")");
                return -7;
            }
            if (!check_acl(
                    api.rtMemcpyAsync(ctx->host_y, cur_out_bytes, ctx->buf_out, cur_out_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
                    "D2H out in fused gemm_fwd", err_buf, err_cap)) {
                drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
                return -7;
            }
            if (!sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync fused gemm_fwd", err_buf, err_cap)) {
                return -7;
            }
            const float* out_cm = static_cast<const float*>(ctx->host_y);
            float* out_dst = out_y + static_cast<size_t>(slab_start) * static_cast<size_t>(rhs->k);
            if (rhs->k == 1u) {
                std::memcpy(out_dst, out_cm, cur_out_bytes);
            } else {
                for (uint32_t r = 0u; r < cur_m; ++r) {
                    float* dst_row = out_dst + static_cast<size_t>(r) * static_cast<size_t>(rhs->k);
                    for (uint32_t c = 0u; c < rhs->k; ++c) {
                        dst_row[c] = out_cm[static_cast<size_t>(c) * static_cast<size_t>(cur_m) + static_cast<size_t>(r)];
                    }
                }
            }
        }
        return 0;
    }

    const bool use_stream_unpack = api.has_unpack_kernel;
    const uint32_t unpack_blocks = use_stream_unpack ? parse_ascend_unpack_blocks_env() : 0u;
    const uint32_t slab_cap = std::min(m_rows, choose_panel_slab_rows(n, sizeof(float)));
    const size_t panel_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(n) * sizeof(float);
    const size_t packed_slab_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(bytes_per_snp);
    const size_t luts_slab_bytes = static_cast<size_t>(slab_cap) * 4u * sizeof(float);
    const size_t out_slab_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(rhs->k) * sizeof(float);
    const size_t full_packed_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(bytes_per_snp);
    const size_t full_luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
    const size_t full_out_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(rhs->k) * sizeof(float);
    // When a chunk spans multiple slabs (e.g. LM auto chunk_size > slab_cap) and
    // full-chunk pinned staging fits within 64 MiB, enqueue all slabs back-to-back
    // on ctx->stream and synchronize only once at the end instead of stalling per slab.
    const bool batch_multi_slab = use_stream_unpack
        && (m_rows > slab_cap)
        && ((full_packed_bytes + full_luts_bytes + full_out_bytes) <= (64u * 1024u * 1024u));
    ctx->max6_panel_cache_valid = false;
    if (!ensure_device_buffer(api, ctx->device_id, ctx->buf_panel, ctx->cap_panel, panel_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, ctx->buf_out, ctx->cap_out, out_slab_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_y, ctx->cap_host_y, batch_multi_slab ? full_out_bytes : out_slab_bytes, err_buf, err_cap)) {
        return -4;
    }
    if (use_stream_unpack) {
        if (!ensure_device_buffer(api, ctx->device_id, ctx->buf_packed, ctx->cap_packed, packed_slab_bytes, err_buf, err_cap) ||
            !ensure_device_buffer(api, ctx->device_id, ctx->buf_luts, ctx->cap_luts, luts_slab_bytes, err_buf, err_cap) ||
            !ensure_pinned_host_buffer(api, ctx->host_packed, ctx->cap_host_packed, batch_multi_slab ? full_packed_bytes : packed_slab_bytes, err_buf, err_cap) ||
            !ensure_pinned_host_buffer(api, ctx->host_luts, ctx->cap_host_luts, batch_multi_slab ? full_luts_bytes : luts_slab_bytes, err_buf, err_cap)) {
            return -4;
        }
    } else if (!ensure_pinned_host_buffer(api, ctx->host_panel, ctx->cap_host_panel, panel_bytes, err_buf, err_cap)) {
        return -4;
    }

    aclTensor* ten_rhs = make_2d_tensor(api, rhs->buf, n, rhs->k, ACL_FLOAT, false, n, rhs->k, 0);
    if (!ten_rhs) {
        write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for RHS in gemm_fwd");
        return -6;
    }

    int rc = 0;
    bool stream_has_pending = false;
    for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += slab_cap) {
        const uint32_t cur_m = std::min(slab_cap, m_rows - slab_start);
        const size_t cur_panel_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(n) * sizeof(float);
        const size_t cur_out_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(rhs->k) * sizeof(float);
        void* slab_host_packed = batch_multi_slab
            ? static_cast<void*>(static_cast<uint8_t*>(ctx->host_packed) + static_cast<size_t>(slab_start) * static_cast<size_t>(bytes_per_snp))
            : ctx->host_packed;
        void* slab_host_luts = batch_multi_slab
            ? static_cast<void*>(static_cast<float*>(ctx->host_luts) + static_cast<size_t>(slab_start) * 4u)
            : ctx->host_luts;
        void* slab_host_y = batch_multi_slab
            ? static_cast<void*>(static_cast<float*>(ctx->host_y) + static_cast<size_t>(slab_start) * static_cast<size_t>(rhs->k))
            : ctx->host_y;

        if (use_stream_unpack) {
            if (!enqueue_stream_packed_unpack_slab(
                    api, ctx->stream,
                    ctx->buf_packed, ctx->buf_luts, slab_host_packed, slab_host_luts, ctx->buf_panel,
                    packed, row_indices, lut4, slab_start, cur_m, n, bytes_per_snp, unpack_blocks,
                    stream_has_pending, "gemm_fwd", err_buf, err_cap)) {
                rc = -5;
                break;
            }
        } else {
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
            stream_has_pending = true;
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
        bool ok = run_mm_op(
                api, ctx->device_id, ctx->stream, ctx->stream_poisoned, ctx->buf_workspace, ctx->cap_workspace,
                ten_z, ten_rhs, ten_o, false, ctx->cube_math_type, err_buf, err_cap)
            && check_acl(
                api.rtMemcpyAsync(slab_host_y, cur_out_bytes, ctx->buf_out, cur_out_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
                "D2H out in gemm_fwd", err_buf, err_cap);
        if (ok && !batch_multi_slab) {
            ok = sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync gemm_fwd", err_buf, err_cap);
            if (ok) {
                stream_has_pending = false;
            }
        }
        api.destroyTensor(ten_z);
        api.destroyTensor(ten_o);
        if (!ok) {
            rc = -7;
            break;
        }
        if (!batch_multi_slab) {
            std::memcpy(
                out_y + static_cast<size_t>(slab_start) * static_cast<size_t>(rhs->k),
                ctx->host_y,
                cur_out_bytes
            );
        }
    }
    if (rc == 0 && batch_multi_slab) {
        if (!sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync batched gemm_fwd", err_buf, err_cap)) {
            rc = -7;
        } else {
            stream_has_pending = false;
            std::memcpy(out_y, ctx->host_y, full_out_bytes);
        }
    }
    api.destroyTensor(ten_rhs);
    if (rc != 0 && stream_has_pending && !ctx->stream_poisoned) {
        drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
    }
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
    if (!check_stream_usable(ctx->stream_poisoned, "gemm_fwd_resident_slice", err_buf, err_cap)) return -2;

    maybe_materialize_dense_f32_locked(api, ctx, mat);

    const void* rhs_v_cm = (rhs->k == 1u) ? rhs->buf : rhs->buf_cm;
    if (mat->buf_dense_f32 == nullptr &&
        mat->d_packed != nullptr &&
        mat->d_luts != nullptr &&
        rhs_v_cm != nullptr &&
        should_use_ascend_fused_fwd(api, mat->n, rhs->k)) {
        const uint32_t blocks = parse_ascend_unpack_blocks_env();
        constexpr size_t MAX_FUSED_OUT_BYTES = 16u * 1024u * 1024u;
        const size_t row_out_bytes = static_cast<size_t>(rhs->k) * sizeof(float);
        const uint32_t fused_slab_cap = std::min<uint32_t>(
            row_count,
            static_cast<uint32_t>(std::max<size_t>(1024u, MAX_FUSED_OUT_BYTES / std::max<size_t>(row_out_bytes, 4u)))
        );
        const size_t out_slab_bytes = static_cast<size_t>(fused_slab_cap) * row_out_bytes;
        if (!ensure_device_buffer(api, ctx->device_id, ctx->buf_out, ctx->cap_out, out_slab_bytes, err_buf, err_cap) ||
            !ensure_pinned_host_buffer(api, ctx->host_y, ctx->cap_host_y, out_slab_bytes, err_buf, err_cap)) {
            return -4;
        }
        for (uint32_t s = 0u; s < row_count; s += fused_slab_cap) {
            const uint32_t cur_m = std::min(fused_slab_cap, row_count - s);
            const size_t cur_out_bytes = static_cast<size_t>(cur_m) * row_out_bytes;
            const int frc = api.bed2bitGemmFwdF32(
                ctx->stream,
                static_cast<const uint8_t*>(mat->d_packed),
                static_cast<const float*>(mat->d_luts),
                static_cast<const uint32_t*>(mat->d_row_idx),
                static_cast<const float*>(rhs_v_cm),
                static_cast<float*>(ctx->buf_out),
                row_start + s, cur_m, mat->n, rhs->k, mat->bytes_per_snp, blocks
            );
            if (frc != 0) {
                drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
                write_err(err_buf, err_cap, "Ascend C fused gemm_fwd_resident_slice kernel failed (rc=" + std::to_string(frc) + ")");
                return -7;
            }
            if (!check_acl(
                    api.rtMemcpyAsync(ctx->host_y, cur_out_bytes, ctx->buf_out, cur_out_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
                    "D2H out in fused gemm_fwd_resident_slice", err_buf, err_cap)) {
                drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
                return -7;
            }
            if (!sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync fused gemm_fwd_resident_slice", err_buf, err_cap)) {
                return -7;
            }
            const float* out_cm = static_cast<const float*>(ctx->host_y);
            float* out_dst = out_y + static_cast<size_t>(s) * static_cast<size_t>(rhs->k);
            if (rhs->k == 1u) {
                std::memcpy(out_dst, out_cm, cur_out_bytes);
            } else {
                for (uint32_t r = 0u; r < cur_m; ++r) {
                    float* dst_row = out_dst + static_cast<size_t>(r) * static_cast<size_t>(rhs->k);
                    for (uint32_t c = 0u; c < rhs->k; ++c) {
                        dst_row[c] = out_cm[static_cast<size_t>(c) * static_cast<size_t>(cur_m) + static_cast<size_t>(r)];
                    }
                }
            }
        }
        return 0;
    }

    const bool use_hbm_unpack = (
        mat->buf_dense_f32 == nullptr &&
        mat->d_packed != nullptr &&
        mat->d_luts != nullptr &&
        api.has_unpack_kernel
    );
    const uint32_t unpack_blocks = use_hbm_unpack ? parse_ascend_unpack_blocks_env() : 0u;
    const uint32_t slab_cap = std::min(row_count, choose_panel_slab_rows(mat->n, sizeof(float)));
    const size_t panel_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(mat->n) * sizeof(float);
    const size_t out_slab_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(rhs->k) * sizeof(float);
    if (!ensure_device_buffer(api, ctx->device_id, ctx->buf_out, ctx->cap_out, out_slab_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_y, ctx->cap_host_y, out_slab_bytes, err_buf, err_cap)) {
        return -4;
    }
    if (!mat->buf_dense_f32) {
        ctx->max6_panel_cache_valid = false;
        if (!ensure_device_buffer(api, ctx->device_id, ctx->buf_panel, ctx->cap_panel, panel_bytes, err_buf, err_cap)) {
            return -4;
        }
        if (!use_hbm_unpack && !ensure_pinned_host_buffer(api, ctx->host_panel, ctx->cap_host_panel, panel_bytes, err_buf, err_cap)) {
            return -4;
        }
    }

    aclTensor* ten_rhs = make_2d_tensor(api, rhs->buf, mat->n, rhs->k, ACL_FLOAT, false, mat->n, rhs->k, 0);
    if (!ten_rhs) {
        write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for RHS in gemm_fwd_resident_slice");
        return -6;
    }

    int rc = 0;
    bool stream_has_pending = false;
    const uint32_t* ridx = mat->use_row_indices && !mat->row_idx.empty() ? mat->row_idx.data() : nullptr;
    for (uint32_t s = 0u; s < row_count; s += slab_cap) {
        const uint32_t cur_m = std::min(slab_cap, row_count - s);
        const size_t cur_panel_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(mat->n) * sizeof(float);
        const size_t cur_out_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(rhs->k) * sizeof(float);

        aclTensor* ten_z = nullptr;
        if (mat->buf_dense_f32) {
            const int64_t offset = static_cast<int64_t>(row_start + s) * static_cast<int64_t>(mat->n);
            ten_z = make_2d_tensor(api, mat->buf_dense_f32, cur_m, mat->n, ACL_FLOAT, false, mat->m_rows, mat->n, offset);
        } else if (use_hbm_unpack) {
            const int urc = api.unpackBed2BitF32(
                ctx->stream,
                static_cast<const uint8_t*>(mat->d_packed),
                static_cast<const float*>(mat->d_luts),
                static_cast<const uint32_t*>(mat->d_row_idx),
                static_cast<float*>(ctx->buf_panel),
                row_start + s,
                cur_m,
                mat->n,
                mat->bytes_per_snp,
                unpack_blocks
            );
            if (urc != 0) {
                write_err(err_buf, err_cap, "Ascend C unpack kernel failed in gemm_fwd_resident_slice (rc=" + std::to_string(urc) + ")");
                rc = -7;
                break;
            }
            stream_has_pending = true;
            ten_z = make_2d_tensor(api, ctx->buf_panel, cur_m, mat->n, ACL_FLOAT, false, cur_m, mat->n, 0);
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
            stream_has_pending = true;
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
        const bool ok_mm = run_mm_op(
                api, ctx->device_id, ctx->stream, ctx->stream_poisoned, ctx->buf_workspace, ctx->cap_workspace,
                ten_z, ten_rhs, ten_o, false, ctx->cube_math_type, err_buf, err_cap);
        if (ok_mm) {
            stream_has_pending = true;
        }
        const bool ok = ok_mm
            && check_acl(
                api.rtMemcpyAsync(ctx->host_y, cur_out_bytes, ctx->buf_out, cur_out_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
                "D2H out in gemm_fwd_resident_slice", err_buf, err_cap)
            && sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync gemm_fwd_resident_slice", err_buf, err_cap);
        if (ok) {
            stream_has_pending = false;
        }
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
    if (rc != 0 && stream_has_pending && !ctx->stream_poisoned) {
        drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
    }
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
    if (!check_stream_usable(ctx->stream_poisoned, "fvlmm_fused_stats", err_buf, err_cap)) return -2;

    const bool use_stream_unpack = api.has_unpack_kernel;
    const bool use_merged = api.has_inplace_copy;
    const uint32_t unpack_blocks = use_stream_unpack ? parse_ascend_unpack_blocks_env() : 0u;
    const uint32_t n_use = (!use_stream_unpack && use_merged) ? round_up_u32(n, 16u) : n;
    const uint32_t k_merged_pad = round_up_u32(rhs_u_sqrtw->k + rhs_proj->k, 16u);
    const uint32_t slab_cap = std::min(
        m_rows,
        choose_panel_slab_rows(std::max(n_use, k_merged_pad), sizeof(float))
    );
    const uint32_t slab_cap_pad = round_up_u32(slab_cap, 16u);
    const size_t panel_bytes = static_cast<size_t>(slab_cap_pad) * static_cast<size_t>(n_use) * sizeof(float);
    const size_t packed_slab_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(bytes_per_snp);
    const size_t luts_slab_bytes = static_cast<size_t>(slab_cap) * 4u * sizeof(float);
    const size_t t_bytes = use_merged
        ? (static_cast<size_t>(slab_cap_pad) * static_cast<size_t>(k_merged_pad) * sizeof(float))
        : (static_cast<size_t>(slab_cap) * static_cast<size_t>(rhs_u_sqrtw->k) * sizeof(float));
    const size_t t_sq_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(rhs_u_sqrtw->k) * sizeof(float);
    const size_t d_bytes = static_cast<size_t>(slab_cap) * sizeof(float);
    const size_t proj_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(rhs_proj->k) * sizeof(float);

    ctx->max6_panel_cache_valid = false;
    if (!ensure_device_buffer(api, ctx->device_id, ctx->buf_panel, ctx->cap_panel, panel_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, ctx->buf_t, ctx->cap_t, t_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, ctx->buf_out, ctx->cap_out, t_sq_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, ctx->buf_d_vec, ctx->cap_d_vec, d_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, ctx->buf_y, ctx->cap_y, proj_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_d, ctx->cap_host_d, d_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_y, ctx->cap_host_y, proj_bytes, err_buf, err_cap)) {
        return -4;
    }
    if (use_stream_unpack) {
        if (!ensure_device_buffer(api, ctx->device_id, ctx->buf_packed, ctx->cap_packed, packed_slab_bytes, err_buf, err_cap) ||
            !ensure_device_buffer(api, ctx->device_id, ctx->buf_luts, ctx->cap_luts, luts_slab_bytes, err_buf, err_cap) ||
            !ensure_pinned_host_buffer(api, ctx->host_packed, ctx->cap_host_packed, packed_slab_bytes, err_buf, err_cap) ||
            !ensure_pinned_host_buffer(api, ctx->host_luts, ctx->cap_host_luts, luts_slab_bytes, err_buf, err_cap)) {
            return -4;
        }
    } else if (!ensure_pinned_host_buffer(api, ctx->host_panel, ctx->cap_host_panel, panel_bytes, err_buf, err_cap)) {
        return -4;
    }
    if (use_merged &&
        !ensure_ascend_fvlmm_merged_rhs(
            api, ctx->device_id, ctx->fvlmm_merged_rhs, rhs_u_sqrtw, rhs_proj,
            n_use, k_merged_pad, err_buf, err_cap)) {
        return -4;
    }

    for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += slab_cap) {
        const uint32_t cur_m = std::min(slab_cap, m_rows - slab_start);
        const uint32_t cur_m_use = (use_merged && (!use_stream_unpack || api.rtMemsetAsync != nullptr))
            ? round_up_u32(cur_m, 16u)
            : cur_m;
        const size_t cur_panel_bytes = static_cast<size_t>(cur_m_use) * static_cast<size_t>(n_use) * sizeof(float);
        const size_t cur_d_bytes = static_cast<size_t>(cur_m) * sizeof(float);
        const size_t cur_proj_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(rhs_proj->k) * sizeof(float);

        if (use_stream_unpack) {
            bool stream_has_pending = false;
            if (!enqueue_stream_packed_unpack_slab(
                    api, ctx->stream,
                    ctx->buf_packed, ctx->buf_luts, ctx->host_packed, ctx->host_luts, ctx->buf_panel,
                    packed, row_indices, lut4, slab_start, cur_m, n, bytes_per_snp, unpack_blocks,
                    stream_has_pending, "fvlmm", err_buf, err_cap)) {
                if (stream_has_pending) {
                    drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
                }
                return -5;
            }
            if (cur_m_use > cur_m && api.rtMemsetAsync != nullptr) {
                const size_t tail_off = static_cast<size_t>(cur_m) * static_cast<size_t>(n_use) * sizeof(float);
                const size_t tail_bytes = static_cast<size_t>(cur_m_use - cur_m) * static_cast<size_t>(n_use) * sizeof(float);
                if (!check_acl(
                        api.rtMemsetAsync(static_cast<uint8_t*>(ctx->buf_panel) + tail_off, tail_bytes, 0, tail_bytes, ctx->stream),
                        "memset tail rows in fvlmm", err_buf, err_cap)) {
                    drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
                    return -5;
                }
            }
        } else {
            unpack_bed2bit_to_f32_strided(
                packed, bytes_per_snp, row_indices, slab_start, cur_m, cur_m_use, n, n_use,
                lut4, static_cast<float*>(ctx->host_panel)
            );
            if (!check_acl(
                    api.rtMemcpyAsync(ctx->buf_panel, cur_panel_bytes, ctx->host_panel, cur_panel_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream),
                    "H2D panel in fvlmm", err_buf, err_cap)) {
                return -5;
            }
        }
        if (!run_fvlmm_slab_on_stream(
                api, ctx->device_id, ctx->stream, ctx->stream_poisoned,
                ctx->cube_math_type, ctx->buf_workspace, ctx->cap_workspace,
                ctx->buf_panel, ctx->buf_t, ctx->buf_out, ctx->buf_d_vec, ctx->buf_y,
                use_merged ? ctx->fvlmm_merged_rhs.buf : nullptr,
                cur_m, cur_m_use, n_use, k_merged_pad, rhs_u_sqrtw, rhs_proj, err_buf, err_cap)) {
            drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
            return -7;
        }
        if (!check_acl(
                api.rtMemcpyAsync(ctx->host_d, cur_d_bytes, ctx->buf_d_vec, cur_d_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
                "D2H d in fvlmm", err_buf, err_cap) ||
            !check_acl(
                api.rtMemcpyAsync(ctx->host_y, cur_proj_bytes, ctx->buf_y, cur_proj_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
                "D2H proj in fvlmm", err_buf, err_cap)) {
            drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
            return -8;
        }
        if (!sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync fvlmm", err_buf, err_cap)) {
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
        std::lock_guard<std::mutex> lock(st->ctx->staging_mu);
        const bool bound = api.rtSetCurrentContext(st->ctx->acl_ctx) == ACL_SUCCESS;
        for (int i = 0; i < 2; ++i) {
            JxAscendFvlmmAsyncSlot& slot = st->slots[i];
            if (!slot.stream) continue;
            if (!bound || api.rtSynchronizeStream(slot.stream) != ACL_SUCCESS ||
                api.rtDestroyStream(slot.stream) != ACL_SUCCESS) {
                // The stream can still hold references to RHS buffers owned by the caller.
                st->ctx->async_cleanup_failed = true;
                continue;
            }
            if (api.rtDestroyEvent) {
                if (slot.ev_start) { (void)api.rtDestroyEvent(slot.ev_start); slot.ev_start = nullptr; }
                if (slot.ev_h2d) { (void)api.rtDestroyEvent(slot.ev_h2d); slot.ev_h2d = nullptr; }
                if (slot.ev_unpack) { (void)api.rtDestroyEvent(slot.ev_unpack); slot.ev_unpack = nullptr; }
                if (slot.ev_mm) { (void)api.rtDestroyEvent(slot.ev_mm); slot.ev_mm = nullptr; }
                if (slot.ev_sumsq) { (void)api.rtDestroyEvent(slot.ev_sumsq); slot.ev_sumsq = nullptr; }
                if (slot.ev_end) { (void)api.rtDestroyEvent(slot.ev_end); slot.ev_end = nullptr; }
            }
            if (slot.buf_panel) (void)api.rtFree(slot.buf_panel);
            if (slot.buf_t) (void)api.rtFree(slot.buf_t);
            if (slot.buf_t_sq) (void)api.rtFree(slot.buf_t_sq);
            if (slot.buf_d) (void)api.rtFree(slot.buf_d);
            if (slot.buf_proj) (void)api.rtFree(slot.buf_proj);
            if (slot.buf_ws) (void)api.rtFree(slot.buf_ws);
            if (slot.buf_packed) (void)api.rtFree(slot.buf_packed);
            if (slot.buf_luts) (void)api.rtFree(slot.buf_luts);
            if (slot.merged_rhs.buf) (void)api.rtFree(slot.merged_rhs.buf);
            if (slot.host_panel) (void)api.rtFreeHost(slot.host_panel);
            if (slot.host_packed) (void)api.rtFreeHost(slot.host_packed);
            if (slot.host_luts) (void)api.rtFreeHost(slot.host_luts);
            if (slot.host_d) (void)api.rtFreeHost(slot.host_d);
            if (slot.host_proj) (void)api.rtFreeHost(slot.host_proj);
        }
    }
    if (st->timing_chunks > 0u) {
        const double total_s = st->timing_total_ms * 1e-3;
        auto pct = [&](double ms) -> double {
            return (st->timing_total_ms > 0.0) ? (ms * 100.0 / st->timing_total_ms) : 0.0;
        };
        emit_ascend_notice(
            0,
            "FvLMM Ascend events: h2d=%.3fs (%.1f%%), unpack=%.3fs (%.1f%%), mm=%.3fs (%.1f%%), sumsq=%.3fs (%.1f%%), proj_d2h=%.3fs (%.1f%%), total=%.3fs, chunks=%llu",
            st->timing_h2d_ms * 1e-3,
            pct(st->timing_h2d_ms),
            st->timing_unpack_ms * 1e-3,
            pct(st->timing_unpack_ms),
            st->timing_mm_ms * 1e-3,
            pct(st->timing_mm_ms),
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
    if (!check_stream_usable(slot.poisoned, "fvlmm_async_submit", err_buf, err_cap)) {
        return -2;
    }
    if (!slot.stream) {
        if (!check_acl(api.rtCreateStream(&slot.stream), "aclrtCreateStream async slot", err_buf, err_cap)) {
            return -4;
        }
    }
    if (slot.in_flight) {
        if (!sync_stream_checked(api, slot.stream, slot.poisoned, "sync fvlmm_async_submit", err_buf, err_cap)) {
            return -7;
        }
        slot.in_flight = false;
    }

    const bool use_stream_unpack = api.has_unpack_kernel;
    const bool use_merged = api.has_inplace_copy;
    const uint32_t unpack_blocks = use_stream_unpack ? parse_ascend_unpack_blocks_env() : 0u;
    const uint32_t n_use = (!use_stream_unpack && use_merged) ? round_up_u32(n, 16u) : n;
    const uint32_t m_use = (use_merged && (!use_stream_unpack || api.rtMemsetAsync != nullptr))
        ? round_up_u32(m_rows, 16u)
        : m_rows;
    const uint32_t k_merged_pad = round_up_u32(rhs_u_sqrtw->k + rhs_proj->k, 16u);
    const size_t panel_bytes = static_cast<size_t>(m_use) * static_cast<size_t>(n_use) * sizeof(float);
    const size_t packed_slab_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(bytes_per_snp);
    const size_t luts_slab_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);
    const size_t t_bytes = use_merged
        ? (static_cast<size_t>(m_use) * static_cast<size_t>(k_merged_pad) * sizeof(float))
        : (static_cast<size_t>(m_rows) * static_cast<size_t>(rhs_u_sqrtw->k) * sizeof(float));
    const size_t t_sq_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(rhs_u_sqrtw->k) * sizeof(float);
    const size_t d_bytes = static_cast<size_t>(m_rows) * sizeof(float);
    const size_t proj_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(rhs_proj->k) * sizeof(float);

    if (!ensure_device_buffer(api, ctx->device_id, slot.buf_panel, slot.cap_panel, panel_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, slot.buf_t, slot.cap_t, t_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, slot.buf_t_sq, slot.cap_t_sq, t_sq_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, slot.buf_d, slot.cap_d, d_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, slot.buf_proj, slot.cap_proj, proj_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, slot.host_d, slot.cap_host_d, d_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, slot.host_proj, slot.cap_host_proj, proj_bytes, err_buf, err_cap)) {
        return -4;
    }
    if (use_stream_unpack) {
        if (!ensure_device_buffer(api, ctx->device_id, slot.buf_packed, slot.cap_packed, packed_slab_bytes, err_buf, err_cap) ||
            !ensure_device_buffer(api, ctx->device_id, slot.buf_luts, slot.cap_luts, luts_slab_bytes, err_buf, err_cap) ||
            !ensure_pinned_host_buffer(api, slot.host_packed, slot.cap_host_packed, packed_slab_bytes, err_buf, err_cap) ||
            !ensure_pinned_host_buffer(api, slot.host_luts, slot.cap_host_luts, luts_slab_bytes, err_buf, err_cap)) {
            return -4;
        }
    } else if (!ensure_pinned_host_buffer(api, slot.host_panel, slot.cap_host_panel, panel_bytes, err_buf, err_cap)) {
        return -4;
    }
    if (use_merged &&
        !ensure_ascend_fvlmm_merged_rhs(
            api, ctx->device_id, slot.merged_rhs, rhs_u_sqrtw, rhs_proj,
            n_use, k_merged_pad, err_buf, err_cap)) {
        return -4;
    }

    const bool want_timing = fvlmm_ascend_stage_timing_enabled() &&
        api.rtCreateEvent && api.rtDestroyEvent && api.rtRecordEvent && api.rtEventElapsedTime;
    bool timing_ready = false;
    if (want_timing) {
        if (!slot.ev_start) (void)api.rtCreateEvent(&slot.ev_start);
        if (!slot.ev_h2d) (void)api.rtCreateEvent(&slot.ev_h2d);
        if (!slot.ev_unpack) (void)api.rtCreateEvent(&slot.ev_unpack);
        if (!slot.ev_mm) (void)api.rtCreateEvent(&slot.ev_mm);
        if (!slot.ev_sumsq) (void)api.rtCreateEvent(&slot.ev_sumsq);
        if (!slot.ev_end) (void)api.rtCreateEvent(&slot.ev_end);
        timing_ready = (slot.ev_start && slot.ev_h2d && slot.ev_unpack &&
                        slot.ev_mm && slot.ev_sumsq && slot.ev_end);
    }
    if (timing_ready) {
        (void)api.rtRecordEvent(slot.ev_start, slot.stream);
    }

    if (use_stream_unpack) {
        bool stream_has_pending = false;
        if (!enqueue_stream_packed_unpack_slab(
                api, slot.stream,
                slot.buf_packed, slot.buf_luts, slot.host_packed, slot.host_luts, slot.buf_panel,
                packed, row_indices, lut4, 0u, m_rows, n, bytes_per_snp, unpack_blocks,
                stream_has_pending, "fvlmm_async_submit", err_buf, err_cap)) {
            if (stream_has_pending) {
                drain_enqueued_on_error(api, slot.stream, slot.poisoned);
            }
            return -5;
        }
        if (timing_ready) {
            (void)api.rtRecordEvent(slot.ev_h2d, slot.stream);
        }
        if (m_use > m_rows && api.rtMemsetAsync != nullptr) {
            const size_t tail_off = static_cast<size_t>(m_rows) * static_cast<size_t>(n_use) * sizeof(float);
            const size_t tail_bytes = static_cast<size_t>(m_use - m_rows) * static_cast<size_t>(n_use) * sizeof(float);
            if (!check_acl(
                    api.rtMemsetAsync(static_cast<uint8_t*>(slot.buf_panel) + tail_off, tail_bytes, 0, tail_bytes, slot.stream),
                    "memset tail rows async", err_buf, err_cap)) {
                drain_enqueued_on_error(api, slot.stream, slot.poisoned);
                return -5;
            }
        }
        if (timing_ready) {
            (void)api.rtRecordEvent(slot.ev_unpack, slot.stream);
        }
    } else {
        unpack_bed2bit_to_f32_strided(
            packed, bytes_per_snp, row_indices, 0u, m_rows, m_use, n, n_use,
            lut4, static_cast<float*>(slot.host_panel)
        );
        if (timing_ready) {
            (void)api.rtRecordEvent(slot.ev_unpack, slot.stream);
        }
        if (!check_acl(
                api.rtMemcpyAsync(slot.buf_panel, panel_bytes, slot.host_panel, panel_bytes, ACL_MEMCPY_HOST_TO_DEVICE, slot.stream),
                "H2D panel async", err_buf, err_cap)) {
            return -5;
        }
        if (timing_ready) {
            (void)api.rtRecordEvent(slot.ev_h2d, slot.stream);
        }
    }
    if (!run_fvlmm_slab_on_stream(
            api, ctx->device_id, slot.stream, slot.poisoned,
            ctx->cube_math_type, slot.buf_ws, slot.cap_ws,
            slot.buf_panel, slot.buf_t, slot.buf_t_sq, slot.buf_d, slot.buf_proj,
            use_merged ? slot.merged_rhs.buf : nullptr,
            m_rows, m_use, n_use, k_merged_pad, rhs_u_sqrtw, rhs_proj, err_buf, err_cap,
            timing_ready ? slot.ev_mm : nullptr,
            timing_ready ? slot.ev_sumsq : nullptr)) {
        drain_enqueued_on_error(api, slot.stream, slot.poisoned);
        return -7;
    }
    if (!check_acl(
            api.rtMemcpyAsync(slot.host_d, d_bytes, slot.buf_d, d_bytes, ACL_MEMCPY_DEVICE_TO_HOST, slot.stream),
            "D2H d async", err_buf, err_cap) ||
        !check_acl(
            api.rtMemcpyAsync(slot.host_proj, proj_bytes, slot.buf_proj, proj_bytes, ACL_MEMCPY_DEVICE_TO_HOST, slot.stream),
            "D2H proj async", err_buf, err_cap)) {
        drain_enqueued_on_error(api, slot.stream, slot.poisoned);
        return -8;
    }
    if (timing_ready) {
        (void)api.rtRecordEvent(slot.ev_end, slot.stream);
    }

    slot.in_flight = true;
    slot.timing_recorded = timing_ready;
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
    if (!check_stream_usable(slot.poisoned, "fvlmm_async_wait", err_buf, err_cap)) {
        return -2;
    }
    if (!slot.in_flight || !slot.stream) {
        write_err(err_buf, err_cap, "no in-flight Ascend stream work in slot");
        return -2;
    }

    const AscendApi& api = load_ascend_api();
    if (st->ctx && !bind_ctx(api, st->ctx, err_buf, err_cap)) return -2;
    if (!sync_stream_checked(api, slot.stream, slot.poisoned, "sync fvlmm_async_wait", err_buf, err_cap)) {
        return -7;
    }
    slot.in_flight = false;
    if (slot.timing_recorded && api.rtEventElapsedTime) {
        float ms_h2d = 0.0f, ms_unpack = 0.0f, ms_mm = 0.0f, ms_sumsq = 0.0f, ms_proj_d2h = 0.0f, ms_total = 0.0f;
        if (api.has_unpack_kernel) {
            (void)api.rtEventElapsedTime(&ms_h2d, slot.ev_start, slot.ev_h2d);
            (void)api.rtEventElapsedTime(&ms_unpack, slot.ev_h2d, slot.ev_unpack);
            (void)api.rtEventElapsedTime(&ms_mm, slot.ev_unpack, slot.ev_mm);
        } else {
            (void)api.rtEventElapsedTime(&ms_unpack, slot.ev_start, slot.ev_unpack);
            (void)api.rtEventElapsedTime(&ms_h2d, slot.ev_unpack, slot.ev_h2d);
            (void)api.rtEventElapsedTime(&ms_mm, slot.ev_h2d, slot.ev_mm);
        }
        (void)api.rtEventElapsedTime(&ms_sumsq, slot.ev_mm, slot.ev_sumsq);
        (void)api.rtEventElapsedTime(&ms_proj_d2h, slot.ev_sumsq, slot.ev_end);
        (void)api.rtEventElapsedTime(&ms_total, slot.ev_start, slot.ev_end);
        st->timing_h2d_ms += static_cast<double>(ms_h2d);
        st->timing_unpack_ms += static_cast<double>(ms_unpack);
        st->timing_mm_ms += static_cast<double>(ms_mm);
        st->timing_sumsq_ms += static_cast<double>(ms_sumsq);
        st->timing_proj_d2h_ms += static_cast<double>(ms_proj_d2h);
        st->timing_total_ms += static_cast<double>(ms_total);
        st->timing_chunks += 1u;
        slot.timing_recorded = false;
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
    if (!check_stream_usable(ctx->stream_poisoned, "grm_syrk_chunk", err_buf, err_cap)) return -2;

    size_t grm_bytes = 0u;
    if (!grm_f32_fits_ascend_budget(api, ctx, n, &grm_bytes)) {
        write_err(err_buf, err_cap, "GRM f32 matrix exceeds Ascend HBM budget");
        return -4;
    }

    const bool use_stream_unpack = api.has_unpack_kernel;
    const uint32_t unpack_blocks = use_stream_unpack ? parse_ascend_unpack_blocks_env() : 0u;
    const uint32_t slab_cap = std::min(m_rows, choose_panel_slab_rows(n, sizeof(float)));
    const size_t panel_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(n) * sizeof(float);
    const size_t packed_slab_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(bytes_per_snp);
    const size_t luts_slab_bytes = static_cast<size_t>(slab_cap) * 4u * sizeof(float);
    ctx->max6_panel_cache_valid = false;
    if (!ensure_device_buffer(api, ctx->device_id, ctx->buf_panel, ctx->cap_panel, panel_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, ctx->buf_grm_out, ctx->cap_grm_out, grm_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_grm, ctx->cap_host_grm, grm_bytes, err_buf, err_cap)) {
        return -5;
    }
    if (use_stream_unpack) {
        if (!ensure_device_buffer(api, ctx->device_id, ctx->buf_packed, ctx->cap_packed, packed_slab_bytes, err_buf, err_cap) ||
            !ensure_device_buffer(api, ctx->device_id, ctx->buf_luts, ctx->cap_luts, luts_slab_bytes, err_buf, err_cap) ||
            !ensure_pinned_host_buffer(api, ctx->host_packed, ctx->cap_host_packed, packed_slab_bytes, err_buf, err_cap) ||
            !ensure_pinned_host_buffer(api, ctx->host_luts, ctx->cap_host_luts, luts_slab_bytes, err_buf, err_cap)) {
            return -5;
        }
    } else if (!ensure_pinned_host_buffer(api, ctx->host_panel, ctx->cap_host_panel, panel_bytes, err_buf, err_cap)) {
        return -5;
    }

    aclTensor* ten_g = make_2d_tensor(api, ctx->buf_grm_out, n, n, ACL_FLOAT, false, n, n, 0);
    if (!ten_g) {
        write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for GRM");
        return -6;
    }

    int rc = 0;
    bool stream_has_pending = false;
    for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += slab_cap) {
        const uint32_t cur_m = std::min(slab_cap, m_rows - slab_start);
        const size_t cur_panel_bytes = static_cast<size_t>(cur_m) * static_cast<size_t>(n) * sizeof(float);

        if (use_stream_unpack) {
            if (!enqueue_stream_packed_unpack_slab(
                    api, ctx->stream,
                    ctx->buf_packed, ctx->buf_luts, ctx->host_packed, ctx->host_luts, ctx->buf_panel,
                    packed_ptr, nullptr, lut4_ptr, slab_start, cur_m, n, bytes_per_snp, unpack_blocks,
                    stream_has_pending, "grm_syrk_chunk", err_buf, err_cap)) {
                rc = -6;
                break;
            }
        } else {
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
            stream_has_pending = true;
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
                api, ctx->device_id, ctx->stream, ctx->stream_poisoned, ctx->buf_workspace, ctx->cap_workspace,
                ten_zt, ten_z, ten_g, slab_start > 0u, ctx->cube_math_type, err_buf, err_cap)
            && sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync slab in grm_syrk_chunk", err_buf, err_cap);
        if (ok) {
            stream_has_pending = false;
        }
        api.destroyTensor(ten_z);
        api.destroyTensor(ten_zt);
        if (!ok) {
            rc = -8;
            break;
        }
    }
    api.destroyTensor(ten_g);
    if (rc != 0) {
        if (stream_has_pending && !ctx->stream_poisoned) {
            drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
        }
        return rc;
    }

    if (!check_acl(
            api.rtMemcpyAsync(ctx->host_grm, grm_bytes, ctx->buf_grm_out, grm_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
            "D2H grm", err_buf, err_cap) ||
        !sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync grm", err_buf, err_cap)) {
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

    const bool use_unpack = api.has_unpack_kernel;
    const bool fp16 = (use_fp16 != 0u) && (use_unpack || api.has_cast);
    const uint32_t slab_rows_cap = std::min(max_chunk_rows, choose_panel_slab_rows(n, sizeof(float)));
    const size_t panel_f32_bytes = static_cast<size_t>(slab_rows_cap) * static_cast<size_t>(n) * sizeof(float);
    const size_t panel_f16_bytes = static_cast<size_t>(slab_rows_cap) * static_cast<size_t>(n) * sizeof(uint16_t);
    const size_t packed_slab_bytes = static_cast<size_t>(slab_rows_cap) * static_cast<size_t>(bytes_per_snp);
    const size_t luts_slab_bytes = static_cast<size_t>(slab_rows_cap) * 4u * sizeof(float);
    // Allocate host_panel large enough for f32 fallback when a slab has LUT values outside FP16 range.
    const size_t host_panel_bytes = panel_f32_bytes;
    const size_t total_dev_alloc = std::max<size_t>(panel_f32_bytes, 64u)
        + std::max<size_t>(grm_bytes, 64u)
        + (use_unpack
            ? (std::max<size_t>(packed_slab_bytes, 64u) + std::max<size_t>(luts_slab_bytes, 64u))
            : (fp16 ? std::max<size_t>(panel_f16_bytes, 64u) : 0u));
    void* d_panel = nullptr;
    void* d_panel_fp16 = nullptr;
    void* d_packed = nullptr;
    void* d_luts = nullptr;
    void* d_grm_out = nullptr;
    void* h_panel = nullptr;
    void* h_packed = nullptr;
    void* h_luts = nullptr;
    void* h_grm = nullptr;

    bool ok = false;
    {
        std::lock_guard<std::mutex> alloc_lock(ascend_device_alloc_mutex(ctx->device_id));
        if (!ascend_check_hbm_budget_delta(api, total_dev_alloc, err_buf, err_cap)) {
            return nullptr;
        }
        ok = check_acl(api.rtMalloc(&d_panel, std::max<size_t>(panel_f32_bytes, 64u), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc grm panel", err_buf, err_cap)
            && check_acl(api.rtMalloc(&d_grm_out, std::max<size_t>(grm_bytes, 64u), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc grm out", err_buf, err_cap);
        if (ok && use_unpack) {
            ok = check_acl(api.rtMalloc(&d_packed, std::max<size_t>(packed_slab_bytes, 64u), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc grm packed", err_buf, err_cap)
                && check_acl(api.rtMalloc(&d_luts, std::max<size_t>(luts_slab_bytes, 64u), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc grm luts", err_buf, err_cap);
        } else if (ok && fp16) {
            ok = check_acl(api.rtMalloc(&d_panel_fp16, std::max<size_t>(panel_f16_bytes, 64u), ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc grm panel_fp16", err_buf, err_cap);
        }
    }
    if (ok) {
        ok = check_acl(api.rtMallocHost(&h_grm, std::max<size_t>(grm_bytes, 64u)), "aclrtMallocHost grm out", err_buf, err_cap);
        if (ok && use_unpack) {
            ok = check_acl(api.rtMallocHost(&h_packed, std::max<size_t>(packed_slab_bytes, 64u)), "aclrtMallocHost grm packed", err_buf, err_cap)
                && check_acl(api.rtMallocHost(&h_luts, std::max<size_t>(luts_slab_bytes, 64u)), "aclrtMallocHost grm luts", err_buf, err_cap);
        } else if (ok) {
            ok = check_acl(api.rtMallocHost(&h_panel, std::max<size_t>(host_panel_bytes, 64u)), "aclrtMallocHost grm panel", err_buf, err_cap);
        }
    }
    if (!ok) {
        if (d_panel) (void)api.rtFree(d_panel);
        if (d_panel_fp16) (void)api.rtFree(d_panel_fp16);
        if (d_packed) (void)api.rtFree(d_packed);
        if (d_luts) (void)api.rtFree(d_luts);
        if (d_grm_out) (void)api.rtFree(d_grm_out);
        if (h_panel) (void)api.rtFreeHost(h_panel);
        if (h_packed) (void)api.rtFreeHost(h_packed);
        if (h_luts) (void)api.rtFreeHost(h_luts);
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
    acc->use_unpack_kernel = use_unpack;
    acc->grm_bytes = grm_bytes;
    acc->buf_panel = d_panel;
    acc->buf_panel_fp16 = d_panel_fp16;
    acc->buf_packed = d_packed;
    acc->buf_luts = d_luts;
    acc->buf_grm_out = d_grm_out;
    acc->host_panel = h_panel;
    acc->host_packed = h_packed;
    acc->host_luts = h_luts;
    acc->host_grm = h_grm;
    return acc;
}

void jx_ascend_bed2bit_grm_accum_destroy(JxAscendGrmAccum* acc) {
    if (!acc) return;
    const AscendApi& api = load_ascend_api();
    if (api.available && acc->ctx && acc->ctx->acl_ctx) {
        std::lock_guard<std::mutex> lock(acc->ctx->staging_mu);
        if (api.rtSetCurrentContext(acc->ctx->acl_ctx) != ACL_SUCCESS ||
            (acc->ctx->stream && api.rtSynchronizeStream(acc->ctx->stream) != ACL_SUCCESS)) {
            acc->ctx->stream_poisoned = true;
        } else {
            if (acc->buf_panel) (void)api.rtFree(acc->buf_panel);
            if (acc->buf_panel_fp16) (void)api.rtFree(acc->buf_panel_fp16);
            if (acc->buf_packed) (void)api.rtFree(acc->buf_packed);
            if (acc->buf_luts) (void)api.rtFree(acc->buf_luts);
            if (acc->buf_grm_out) (void)api.rtFree(acc->buf_grm_out);
            if (acc->host_panel) (void)api.rtFreeHost(acc->host_panel);
            if (acc->host_packed) (void)api.rtFreeHost(acc->host_packed);
            if (acc->host_luts) (void)api.rtFreeHost(acc->host_luts);
            if (acc->host_grm) (void)api.rtFreeHost(acc->host_grm);
        }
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
    if (!check_stream_usable(acc->ctx->stream_poisoned, "grm_accum_push", err_buf, err_cap)) return -2;

    aclTensor* ten_g = make_2d_tensor(api, acc->buf_grm_out, acc->n, acc->n, ACL_FLOAT, false, acc->n, acc->n, 0);
    if (!ten_g) {
        write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for GRM accum");
        return -5;
    }

    // Use HF32 (FP32 exponent range ~3.4e38, 10-bit mantissa) instead of USE_FP16 (which
    // overflows to Inf above 65,504 on Ascend 910B when accumulating GRM diagonals).
    const int8_t math_type = acc->use_fp16 ? CUBE_MATH_USE_HF32 : acc->ctx->cube_math_type;
    const uint32_t unpack_blocks = acc->use_unpack_kernel ? parse_ascend_unpack_blocks_env() : 0u;
    int rc = 0;
    bool stream_has_pending = false;
    for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += acc->slab_rows_cap) {
        const uint32_t cur_m = std::min(acc->slab_rows_cap, m_rows - slab_start);
        const bool accumulate = (acc->chunks_in_gpu > 0u) || (slab_start > 0u);

        if (acc->use_unpack_kernel && api.has_unpack_kernel) {
            if (!enqueue_stream_packed_unpack_slab(
                    api, acc->ctx->stream,
                    acc->buf_packed, acc->buf_luts, acc->host_packed, acc->host_luts, acc->buf_panel,
                    packed_ptr, nullptr, lut4_ptr, slab_start, cur_m, acc->n, acc->bytes_per_snp, unpack_blocks,
                    stream_has_pending, "grm_accum", err_buf, err_cap)) {
                rc = -5;
                break;
            }
        } else {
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
                stream_has_pending = true;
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
                    ok_cast = ensure_stream_workspace(
                        api, acc->ctx->device_id, acc->ctx->stream, acc->ctx->stream_poisoned,
                        acc->ctx->buf_workspace, acc->ctx->cap_workspace,
                        static_cast<size_t>(ws_size), err_buf, err_cap
                    );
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
                stream_has_pending = true;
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
                api, acc->ctx->device_id, acc->ctx->stream, acc->ctx->stream_poisoned,
                acc->ctx->buf_workspace, acc->ctx->cap_workspace,
                ten_zt, ten_z, ten_g, accumulate, math_type, err_buf, err_cap)
            && sync_stream_checked(api, acc->ctx->stream, acc->ctx->stream_poisoned, "sync slab in grm_accum", err_buf, err_cap);
        if (ok) {
            stream_has_pending = false;
        }
        api.destroyTensor(ten_z);
        api.destroyTensor(ten_zt);
        if (!ok) {
            rc = -7;
            break;
        }
    }

    api.destroyTensor(ten_g);
    if (rc != 0) {
        if (stream_has_pending && !acc->ctx->stream_poisoned) {
            drain_enqueued_on_error(api, acc->ctx->stream, acc->ctx->stream_poisoned);
        }
        return rc;
    }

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
        if (!check_stream_usable(acc->ctx->stream_poisoned, "grm_accum_finish", err_buf, err_cap)) return -2;
        if (!grm_accum_flush_lower_triangle(api, acc, out_grm_f64, err_buf, err_cap)) {
            return -3;
        }
        acc->chunks_in_gpu = 0u;
    }
    return 0;
}

int jx_ascend_bed2bit_gemm_adj_resident_slice_capped(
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
    uint64_t staging_budget_cap_bytes,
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
    if (!check_stream_usable(ctx->stream_poisoned, "gemm_adj_resident_slice", err_buf, err_cap)) return -2;

    uint64_t min_extra = 0u;
    if (staging_budget_cap_bytes > 0u) {
        const uint32_t slab_cap = std::min(row_count, choose_panel_slab_rows(mat->n, sizeof(float)));
        const size_t t_bytes = static_cast<size_t>(slab_cap) * static_cast<size_t>(k) * sizeof(float);
        const size_t y_bytes = static_cast<size_t>(mat->n) * static_cast<size_t>(k) * sizeof(float);
        auto extra_for = [](size_t cur_cap, size_t need) -> uint64_t {
            const size_t req = std::max<size_t>(need, 64u);
            return req > cur_cap ? static_cast<uint64_t>(req - cur_cap) : 0u;
        };
        min_extra = extra_for(ctx->cap_t, t_bytes)
            + extra_for(ctx->cap_y, y_bytes);
    }
    maybe_materialize_dense_f32_locked(api, ctx, mat, staging_budget_cap_bytes, min_extra);
    return run_gemm_adj_slabs_locked(
        api, ctx,
        mat->packed.empty() ? nullptr : mat->packed.data(),
        mat->use_row_indices && !mat->row_idx.empty() ? mat->row_idx.data() : nullptr,
        mat->luts.empty() ? nullptr : mat->luts.data(),
        row_start,
        mat->bytes_per_snp,
        row_count,
        mat->n,
        t_rm,
        k,
        out_y_f64,
        accumulate_into_out,
        mat->buf_dense_f32,
        mat->d_packed ? mat : nullptr,
        mat->m_rows,
        staging_budget_cap_bytes,
        err_buf,
        err_cap
    );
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
    return jx_ascend_bed2bit_gemm_adj_resident_slice_capped(
        ctx, mat, row_start, row_count, t_rm, t_len, k,
        out_y_f64, out_y_len, accumulate_into_out, 0u, err_buf, err_cap
    );
}

int jx_ascend_bed2bit_gemm_adj_chunk_capped(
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
    uint64_t staging_budget_cap_bytes,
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
        nullptr, nullptr, 0u, staging_budget_cap_bytes, err_buf, err_cap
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
    return jx_ascend_bed2bit_gemm_adj_chunk_capped(
        ctx, packed_ptr, packed_len, bytes_per_snp, row_indices_u32, lut4_ptr,
        m_rows, n, t_rm, t_len, k, out_y_f64, out_y_len, accumulate_into_out,
        0u, err_buf, err_cap
    );
}

int jx_ascend_bed2bit_ld_syrk_f32(
    JxAscendBed2BitCtx* ctx,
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
        write_err(err_buf, err_cap, "Null argument to ascend ld_syrk_f32");
        return -1;
    }
    if (m_rows == 0u || n == 0u || bytes_per_snp == 0u) return 0;

    const uint32_t expected_bps = (n / 4u) + ((n & 3u) != 0u);
    if (bytes_per_snp != expected_bps) {
        write_err(err_buf, err_cap, "bytes_per_snp mismatch in ascend ld_syrk_f32");
        return -2;
    }
    const size_t need_packed = static_cast<size_t>(m_rows) * static_cast<size_t>(bytes_per_snp);
    const size_t need_out = static_cast<size_t>(m_rows) * static_cast<size_t>(m_rows);
    if (packed_len < need_packed || out_gram_len < need_out) {
        write_err(err_buf, err_cap, "Buffer length too small in ascend ld_syrk_f32");
        return -2;
    }

    const AscendApi& api = load_ascend_api();
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!bind_ctx(api, ctx, err_buf, err_cap)) return -2;
    if (!check_stream_usable(ctx->stream_poisoned, "ld_syrk_f32", err_buf, err_cap)) return -2;

    size_t gram_bytes = 0u;
    if (!grm_f32_fits_ascend_budget(api, ctx, m_rows, &gram_bytes)) {
        write_err(err_buf, err_cap, "LD Gram f32 matrix exceeds Ascend HBM budget");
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
    const size_t panel_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(max_cur_n) * sizeof(float);
    const bool use_single_slab_unpack = (slab_bytes_cap >= bytes_per_snp) && api.has_unpack_kernel;
    const uint32_t unpack_blocks = use_single_slab_unpack ? parse_ascend_unpack_blocks_env() : 0u;
    const size_t luts_bytes = static_cast<size_t>(m_rows) * 4u * sizeof(float);

    ctx->max6_panel_cache_valid = false;
    if (!ensure_device_buffer(api, ctx->device_id, ctx->buf_panel, ctx->cap_panel, panel_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, ctx->buf_grm_out, ctx->cap_grm_out, gram_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_grm, ctx->cap_host_grm, gram_bytes, err_buf, err_cap)) {
        return -5;
    }
    if (use_single_slab_unpack) {
        if (!ensure_device_buffer(api, ctx->device_id, ctx->buf_packed, ctx->cap_packed, need_packed, err_buf, err_cap) ||
            !ensure_device_buffer(api, ctx->device_id, ctx->buf_luts, ctx->cap_luts, luts_bytes, err_buf, err_cap) ||
            !ensure_pinned_host_buffer(api, ctx->host_packed, ctx->cap_host_packed, need_packed, err_buf, err_cap) ||
            !ensure_pinned_host_buffer(api, ctx->host_luts, ctx->cap_host_luts, luts_bytes, err_buf, err_cap)) {
            return -5;
        }
    } else if (!ensure_pinned_host_buffer(api, ctx->host_panel, ctx->cap_host_panel, panel_bytes, err_buf, err_cap)) {
        return -5;
    }

    aclTensor* ten_g = make_2d_tensor(api, ctx->buf_grm_out, m_rows, m_rows, ACL_FLOAT, false, m_rows, m_rows, 0);
    if (!ten_g) {
        write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for LD Gram");
        return -6;
    }

    int rc = 0;
    bool stream_has_pending = false;
    for (uint32_t byte_off = 0u; byte_off < bytes_per_snp; byte_off += slab_bytes_cap) {
        const uint32_t cur_bytes = std::min(slab_bytes_cap, bytes_per_snp - byte_off);
        const uint32_t s_start = byte_off * 4u;
        const uint32_t cur_n = std::min(cur_bytes * 4u, n - s_start);
        const size_t cur_panel_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(cur_n) * sizeof(float);

        if (use_single_slab_unpack) {
            if (!enqueue_stream_packed_unpack_slab(
                    api, ctx->stream,
                    ctx->buf_packed, ctx->buf_luts, ctx->host_packed, ctx->host_luts, ctx->buf_panel,
                    packed_ptr, nullptr, lut4_ptr, 0u, m_rows, n, bytes_per_snp, unpack_blocks,
                    stream_has_pending, "ld_syrk_f32", err_buf, err_cap)) {
                rc = -6;
                break;
            }
        } else {
            unpack_bed2bit_slice_to_f32(
                packed_ptr, bytes_per_snp, byte_off, m_rows, cur_n,
                lut4_ptr, static_cast<float*>(ctx->host_panel)
            );
            if (!check_acl(
                    api.rtMemcpyAsync(ctx->buf_panel, cur_panel_bytes, ctx->host_panel, cur_panel_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream),
                    "H2D panel in ld_syrk_f32", err_buf, err_cap)) {
                rc = -6;
                break;
            }
            stream_has_pending = true;
        }

        aclTensor* ten_x = make_2d_tensor(api, ctx->buf_panel, m_rows, cur_n, ACL_FLOAT, false, m_rows, cur_n, 0);
        aclTensor* ten_xt = make_2d_tensor(api, ctx->buf_panel, m_rows, cur_n, ACL_FLOAT, true, m_rows, cur_n, 0);
        if (!ten_x || !ten_xt) {
            if (ten_x) api.destroyTensor(ten_x);
            if (ten_xt) api.destroyTensor(ten_xt);
            write_err(err_buf, err_cap, "Ascend aclCreateTensor failed in ld_syrk_f32");
            rc = -7;
            break;
        }
        const bool ok = run_mm_op(
                api, ctx->device_id, ctx->stream, ctx->stream_poisoned, ctx->buf_workspace, ctx->cap_workspace,
                ten_x, ten_xt, ten_g, byte_off > 0u, ctx->cube_math_type, err_buf, err_cap)
            && sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync slab in ld_syrk_f32", err_buf, err_cap);
        if (ok) {
            stream_has_pending = false;
        }
        api.destroyTensor(ten_x);
        api.destroyTensor(ten_xt);
        if (!ok) {
            rc = -8;
            break;
        }
    }
    api.destroyTensor(ten_g);
    if (rc != 0) {
        if (stream_has_pending && !ctx->stream_poisoned) {
            drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
        }
        return rc;
    }

    if (!check_acl(
            api.rtMemcpyAsync(ctx->host_grm, gram_bytes, ctx->buf_grm_out, gram_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
            "D2H ld_syrk_f32", err_buf, err_cap) ||
        !sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync ld_syrk_f32", err_buf, err_cap)) {
        return -10;
    }

    const float* gram_src = static_cast<const float*>(ctx->host_grm);
    for (size_t i = 0; i < need_out; ++i) {
        if (!std::isfinite(gram_src[i])) {
            write_err(err_buf, err_cap, "Ascend ld_syrk_f32 produced non-finite value (Inf/NaN)");
            return -11;
        }
    }
    std::memcpy(out_gram_f32, gram_src, gram_bytes);
    return 0;
}

static int ascend_max6_pair_tile_impl(
    JxAscendBed2BitCtx* ctx,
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
        write_err(err_buf, err_cap, "invalid arguments to ascend max6_pair_tile_f32");
        return -1;
    }
    if (filter_mode && (!out_pairs_ij || !out_meta || out_scores_len == 0u ||
                        !std::isfinite(min_score) || min_score < 0.0f)) {
        write_err(err_buf, err_cap, "invalid filter arguments to ascend max6_pair_tile_filter_f32");
        return -1;
    }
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
        write_err(err_buf, err_cap, "null B arguments to ascend max6_pair_tile_f32");
        return -1;
    }
    const uint32_t needed_words = (n + 63u) / 64u;
    if (row_words < needed_words) {
        write_err(err_buf, err_cap, "row_words too small in ascend max6_pair_tile_f32");
        return -2;
    }
    const size_t need_out = static_cast<size_t>(m_a) * static_cast<size_t>(m_b);
    if (!filter_mode && out_scores_len < need_out) {
        write_err(err_buf, err_cap, "out_scores_f32 too small in ascend max6_pair_tile_f32");
        return -3;
    }
    const AscendApi& api = load_ascend_api();
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!bind_ctx(api, ctx, err_buf, err_cap)) {
        return -2;
    }
    if (!check_stream_usable(ctx->stream_poisoned, "max6_pair_tile_f32", err_buf, err_cap)) {
        return -2;
    }

    const size_t panel_a_bytes = static_cast<size_t>(m_a) * static_cast<size_t>(n) * sizeof(float);
    const size_t panel_b_bytes = (same_ab != 0u)
        ? 0u
        : (static_cast<size_t>(m_b) * static_cast<size_t>(n) * sizeof(float));
    const size_t panel_total = panel_a_bytes * 2u + panel_b_bytes;
    const size_t out_bytes = need_out * sizeof(float);

    ctx->max6_panel_cache_valid = false;
    if (!ensure_pinned_host_buffer(api, ctx->host_grm, ctx->cap_host_grm, out_bytes * 2u, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_panel, ctx->cap_host_panel, panel_total, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, ctx->buf_panel, ctx->cap_panel, panel_total, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, ctx->buf_grm_out, ctx->cap_grm_out, out_bytes * 2u, err_buf, err_cap)) {
        return -4;
    }

    static constexpr float NIBBLE_F32[16][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 1.0f, 0.0f},
        {0.0f, 1.0f, 1.0f, 0.0f}, {1.0f, 1.0f, 1.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f},
        {0.0f, 1.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 0.0f, 1.0f},
        {0.0f, 0.0f, 1.0f, 1.0f}, {1.0f, 0.0f, 1.0f, 1.0f},
        {0.0f, 1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f},
    };
    const uint32_t full_words = n >> 6u;
    const uint32_t rem_start = full_words << 6u;

    float* h_ba = static_cast<float*>(ctx->host_panel);
    float* h_bya = h_ba + static_cast<size_t>(m_a) * static_cast<size_t>(n);
    float* h_bb = (same_ab != 0u) ? h_ba : (h_bya + static_cast<size_t>(m_a) * static_cast<size_t>(n));
    for (uint32_t r = 0u; r < m_a; ++r) {
        const uint64_t* row_bits = bits_a + static_cast<size_t>(r) * static_cast<size_t>(row_words);
        float* dst_b = h_ba + static_cast<size_t>(r) * static_cast<size_t>(n);
        float* dst_by = h_bya + static_cast<size_t>(r) * static_cast<size_t>(n);
        for (uint32_t w = 0u; w < full_words; ++w) {
            uint64_t word = row_bits[w];
            const uint32_t s_base = w << 6u;
            if (word == 0ull) {
                std::memset(dst_b + s_base, 0, 64u * sizeof(float));
                std::memset(dst_by + s_base, 0, 64u * sizeof(float));
                continue;
            }
            for (uint32_t k = 0u; k < 16u; ++k) {
                const float* f4 = NIBBLE_F32[word & 0xFu];
                const uint32_t s = s_base + (k << 2u);
                dst_b[s + 0u] = f4[0];
                dst_b[s + 1u] = f4[1];
                dst_b[s + 2u] = f4[2];
                dst_b[s + 3u] = f4[3];
                dst_by[s + 0u] = f4[0] * y_f32[s + 0u];
                dst_by[s + 1u] = f4[1] * y_f32[s + 1u];
                dst_by[s + 2u] = f4[2] * y_f32[s + 2u];
                dst_by[s + 3u] = f4[3] * y_f32[s + 3u];
                word >>= 4u;
            }
        }
        if (rem_start < n) {
            const uint64_t tail_word = row_bits[full_words];
            for (uint32_t s = rem_start; s < n; ++s) {
                const float bit = static_cast<float>((tail_word >> (s & 63u)) & 1ull);
                dst_b[s] = bit;
                dst_by[s] = bit * y_f32[s];
            }
        }
    }
    if (same_ab == 0u) {
        for (uint32_t r = 0u; r < m_b; ++r) {
            const uint64_t* row_bits = bits_b + static_cast<size_t>(r) * static_cast<size_t>(row_words);
            float* dst_b = h_bb + static_cast<size_t>(r) * static_cast<size_t>(n);
            for (uint32_t w = 0u; w < full_words; ++w) {
                uint64_t word = row_bits[w];
                const uint32_t s_base = w << 6u;
                if (word == 0ull) {
                    std::memset(dst_b + s_base, 0, 64u * sizeof(float));
                    continue;
                }
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const float* f4 = NIBBLE_F32[word & 0xFu];
                    const uint32_t s = s_base + (k << 2u);
                    dst_b[s + 0u] = f4[0];
                    dst_b[s + 1u] = f4[1];
                    dst_b[s + 2u] = f4[2];
                    dst_b[s + 3u] = f4[3];
                    word >>= 4u;
                }
            }
            if (rem_start < n) {
                const uint64_t tail_word = row_bits[full_words];
                for (uint32_t s = rem_start; s < n; ++s) {
                    dst_b[s] = static_cast<float>((tail_word >> (s & 63u)) & 1ull);
                }
            }
        }
    }

    if (!check_acl(
            api.rtMemcpyAsync(ctx->buf_panel, panel_total, ctx->host_panel, panel_total, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream),
            "H2D panels in max6_pair_tile_f32", err_buf, err_cap)) {
        return -5;
    }

    // Fuse [B_a; B_y_a] @ B_b^T -> [N11; Y11] into a single stacked aclnnMm launch,
    // halving Cube op dispatch overhead and reading B_b from HBM only once.
    uint8_t* d_panel = static_cast<uint8_t*>(ctx->buf_panel);
    uint8_t* d_out = static_cast<uint8_t*>(ctx->buf_grm_out);
    void* d_ba_stack = d_panel;
    void* d_bb = (same_ab != 0u) ? d_ba_stack : (d_panel + panel_a_bytes * 2u);

    const uint32_t m_a2 = m_a * 2u;
    aclTensor* t_ba_stack = make_2d_tensor(api, d_ba_stack, m_a2, n, ACL_FLOAT, false, m_a2, n, 0);
    aclTensor* t_bb_t = make_2d_tensor(api, d_bb, m_b, n, ACL_FLOAT, true, m_b, n, 0);
    aclTensor* t_out_stack = make_2d_tensor(api, d_out, m_a2, m_b, ACL_FLOAT, false, m_a2, m_b, 0);
    if (!t_ba_stack || !t_bb_t || !t_out_stack) {
        if (t_ba_stack) api.destroyTensor(t_ba_stack);
        if (t_bb_t) api.destroyTensor(t_bb_t);
        if (t_out_stack) api.destroyTensor(t_out_stack);
        drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
        write_err(err_buf, err_cap, "Ascend aclCreateTensor failed in max6_pair_tile_f32");
        return -6;
    }

    const bool ok = run_mm_op(
            api, ctx->device_id, ctx->stream, ctx->stream_poisoned, ctx->buf_workspace, ctx->cap_workspace,
            t_ba_stack, t_bb_t, t_out_stack, false, ctx->cube_math_type, err_buf, err_cap)
        && check_acl(
            api.rtMemcpyAsync(ctx->host_grm, out_bytes * 2u, ctx->buf_grm_out, out_bytes * 2u, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream),
            "D2H max6_pair_tile_f32", err_buf, err_cap)
        && sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync max6_pair_tile_f32", err_buf, err_cap);

    api.destroyTensor(t_ba_stack);
    api.destroyTensor(t_bb_t);
    api.destroyTensor(t_out_stack);
    if (!ok) {
        if (!ctx->stream_poisoned) {
            drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
        }
        return -7;
    }

    const float* n11_src = static_cast<const float*>(ctx->host_grm);
    const float* y11_src = n11_src + need_out;
    const bool has_groups = (groups_a != nullptr && groups_b != nullptr);
    const int32_t n_i = static_cast<int32_t>(n);
    const float n_f = static_cast<float>(n);
    const float inv_n = 1.0f / n_f;
    const uint32_t n_logic = (include_xor != 0u) ? 5u : 4u;
    const bool total_y_fin = std::isfinite(total_y);
    uint64_t scored = 0u;
    uint64_t emitted = 0u;
    uint64_t anomalies = 0u;

    for (uint32_t i = 0u; i < m_a; ++i) {
        const int32_t na = static_cast<int32_t>(n1_a[i]);
        const float ya = y1_a[i];
        const bool ya_fin = total_y_fin && std::isfinite(ya);
        const uint32_t ga = has_groups ? groups_a[i] : 0u;
        const size_t row_off = static_cast<size_t>(i) * static_cast<size_t>(m_b);
        const uint32_t j_start = (filter_mode && same_ab != 0u) ? (i + 1u) : 0u;
        for (uint32_t j = j_start; j < m_b; ++j) {
            const size_t idx = row_off + j;
            if ((same_ab != 0u && i >= j) || (has_groups && ga == groups_b[j])) {
                if (!filter_mode) out_scores_f32[idx] = -1.0f;
                continue;
            }
            const int32_t nb = static_cast<int32_t>(n1_b[j]);
            int32_t n11 = static_cast<int32_t>(std::rintf(n11_src[idx]));
            const int32_t max_n11 = (na < nb) ? na : nb;
            if (n11 < 0) n11 = 0;
            if (n11 > max_n11) n11 = max_n11;
            const int32_t c3 = n11;
            const int32_t c2 = na - n11;
            const int32_t c1 = nb - n11;
            const int32_t c0 = n_i - na - nb + n11;
            if (c0 < 0 || c1 < 0 || c2 < 0 || c3 < 0 ||
                static_cast<uint32_t>(c0) < min_cell ||
                static_cast<uint32_t>(c1) < min_cell ||
                static_cast<uint32_t>(c2) < min_cell ||
                static_cast<uint32_t>(c3) < min_cell) {
                if (!filter_mode) out_scores_f32[idx] = -1.0f;
                continue;
            }
            const float y11 = y11_src[idx];
            const float yb = y1_b[j];
            if (!ya_fin || !std::isfinite(y11) || !std::isfinite(yb)) {
                if (filter_mode) {
                    ++anomalies;
                } else {
                    out_scores_f32[idx] = -2.0f;
                }
                continue;
            }
            const float s3 = y11;
            const float s2 = ya - y11;
            const float s1 = yb - y11;
            const float s0 = total_y - ya - yb + y11;
            float best = -1.0f;
            bool overflow = false;
            const int32_t hits[5] = { c3, c1, c2, c0, c1 + c2 };
            const float sums[5] = { s3, s1, s2, s0, s1 + s2 };
            for (uint32_t g = 0u; g < n_logic; ++g) {
                const int32_t nh = hits[g];
                if (nh > 0 && nh < n_i) {
                    const float hf = static_cast<float>(nh);
                    const float mf = static_cast<float>(n_i - nh);
                    const float centered = sums[g] - (hf * inv_n) * total_y;
                    const float sc = (centered * centered) * (n_f / (hf * mf));
                    if (!std::isfinite(sc)) {
                        overflow = true;
                        break;
                    }
                    if (sc > best) best = sc;
                }
            }
            if (!overflow && best >= 0.0f && c0 > 0 && c1 > 0 && c2 > 0 && c3 > 0) {
                const float contrast = s3 / static_cast<float>(c3)
                                     - s2 / static_cast<float>(c2)
                                     - s1 / static_cast<float>(c1)
                                     + s0 / static_cast<float>(c0);
                const float inv_cnt = 1.0f / static_cast<float>(c0)
                                    + 1.0f / static_cast<float>(c1)
                                    + 1.0f / static_cast<float>(c2)
                                    + 1.0f / static_cast<float>(c3);
                const float dsc = (contrast * contrast) / inv_cnt;
                if (!std::isfinite(dsc)) {
                    overflow = true;
                } else if (dsc > best) {
                    best = dsc;
                }
            }
            if (filter_mode) {
                if (overflow) {
                    ++anomalies;
                } else if (best >= 0.0f) {
                    ++scored;
                    if (best >= min_score) {
                        if (emitted < out_scores_len) {
                            out_pairs_ij[emitted * 2u + 0u] = i;
                            out_pairs_ij[emitted * 2u + 1u] = j;
                            out_scores_f32[emitted] = best;
                        }
                        ++emitted;
                    }
                }
            } else {
                out_scores_f32[idx] = overflow ? -2.0f : best;
            }
        }
    }
    if (filter_mode) {
        out_meta[0] = scored;
        out_meta[1] = emitted;
        out_meta[2] = anomalies;
    }
    return 0;
}

int jx_ascend_bed2bit_max6_pair_tile_f32(
    JxAscendBed2BitCtx* ctx,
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
    return ascend_max6_pair_tile_impl(
        ctx, bits_a, n1_a, y1_a, groups_a, m_a, bits_b, n1_b, y1_b, groups_b, m_b,
        row_words, y_f32, n, total_y, min_cell, include_xor, same_ab,
        false, 0.0f, nullptr, out_scores_f32, out_scores_len, nullptr, err_buf, err_cap
    );
}

int jx_ascend_bed2bit_max6_pair_tile_filter_f32(
    JxAscendBed2BitCtx* ctx,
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
    return ascend_max6_pair_tile_impl(
        ctx, bits_a, n1_a, y1_a, groups_a, m_a, bits_b, n1_b, y1_b, groups_b, m_b,
        row_words, y_f32, n, total_y, min_cell, include_xor, same_ab,
        true, min_score, out_pairs_ij, out_scores_f32, max_out, out_meta, err_buf, err_cap
    );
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

static inline float ascend_score_max6_pair_f32(
    uint32_t na_u,
    uint32_t nb_u,
    float ya,
    float yb,
    float n11_raw,
    float y11,
    int32_t n_i,
    float n_f,
    float inv_n,
    float total_y,
    bool total_y_fin,
    uint32_t min_cell,
    uint32_t n_logic
) {
    if (!std::isfinite(n11_raw)) {
        return -2.0f;
    }
    if (na_u > static_cast<uint32_t>(n_i) || nb_u > static_cast<uint32_t>(n_i)) {
        return -1.0f;
    }
    const int32_t na = static_cast<int32_t>(na_u);
    const int32_t nb = static_cast<int32_t>(nb_u);
    int32_t n11 = static_cast<int32_t>(std::rintf(n11_raw));
    const int32_t max_n11 = (na < nb) ? na : nb;
    if (n11 < 0) n11 = 0;
    if (n11 > max_n11) n11 = max_n11;
    const int32_t c3 = n11;
    const int32_t c2 = na - n11;
    const int32_t c1 = nb - n11;
    const int32_t c0 = n_i - na - nb + n11;
    if (c0 < 0 || c1 < 0 || c2 < 0 || c3 < 0 ||
        static_cast<uint32_t>(c0) < min_cell ||
        static_cast<uint32_t>(c1) < min_cell ||
        static_cast<uint32_t>(c2) < min_cell ||
        static_cast<uint32_t>(c3) < min_cell) {
        return -1.0f;
    }
    if (!total_y_fin || !std::isfinite(ya) || !std::isfinite(yb) || !std::isfinite(y11)) {
        return -2.0f;
    }
    const float s3 = y11;
    const float s2 = ya - y11;
    const float s1 = yb - y11;
    const float s0 = total_y - ya - yb + y11;
    float best = -1.0f;
    const int32_t hits[5] = { c3, c1, c2, c0, c1 + c2 };
    const float sums[5] = { s3, s1, s2, s0, s1 + s2 };
    for (uint32_t g = 0u; g < n_logic; ++g) {
        const int32_t nh = hits[g];
        if (nh > 0 && nh < n_i) {
            const float hf = static_cast<float>(nh);
            const float mf = static_cast<float>(n_i - nh);
            const float centered = sums[g] - (hf * inv_n) * total_y;
            const float sc = (centered * centered) * (n_f / (hf * mf));
            if (!std::isfinite(sc)) {
                return -2.0f;
            }
            if (sc > best) best = sc;
        }
    }
    if (best >= 0.0f && c0 > 0 && c1 > 0 && c2 > 0 && c3 > 0) {
        const float contrast = s3 / static_cast<float>(c3)
                             - s2 / static_cast<float>(c2)
                             - s1 / static_cast<float>(c1)
                             + s0 / static_cast<float>(c0);
        const float inv_cnt = 1.0f / static_cast<float>(c0)
                            + 1.0f / static_cast<float>(c1)
                            + 1.0f / static_cast<float>(c2)
                            + 1.0f / static_cast<float>(c3);
        const float dsc = (contrast * contrast) / inv_cnt;
        if (!std::isfinite(dsc)) {
            return -2.0f;
        }
        if (dsc > best) {
            best = dsc;
        }
    }
    return best;
}

#if defined(__aarch64__)
static inline bool ascend_score_max6_pair_f32x4_neon(
    uint32_t na_u,
    const uint32_t* nb_ptr,
    float ya,
    const float* yb_ptr,
    const float* n11_ptr,
    const float* y11_ptr,
    int32_t n_i,
    float n_f,
    float inv_n,
    float total_y,
    bool total_y_fin,
    uint32_t min_cell,
    uint32_t n_logic,
    float out_vals[4]
) {
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    const float32x4_t n11_raw = vld1q_f32(n11_ptr);
    const uint32x4_t n11_bad = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(n11_raw), exp_mask), exp_mask);
    const uint32x4_t n_u_v = vdupq_n_u32(static_cast<uint32_t>(n_i));
    const uint32x4_t nb_u_v = vld1q_u32(nb_ptr);
    uint32x4_t bounds_ok = vcleq_u32(nb_u_v, n_u_v);
    if (na_u > static_cast<uint32_t>(n_i) || min_cell > static_cast<uint32_t>(n_i)) {
        bounds_ok = vdupq_n_u32(0u);
    }

    const int32x4_t na_v = vdupq_n_s32(static_cast<int32_t>(na_u));
    const int32x4_t nb_v = vreinterpretq_s32_u32(nb_u_v);
    const int32x4_t n_i_v = vdupq_n_s32(n_i);
    const int32x4_t zero_i = vdupq_n_s32(0);
    const int32x4_t min_cell_v = vdupq_n_s32(static_cast<int32_t>(min_cell));

    int32x4_t n11 = vcvtq_s32_f32(vrndiq_f32(n11_raw));
    n11 = vmaxq_s32(zero_i, vminq_s32(n11, vminq_s32(na_v, nb_v)));
    const int32x4_t c3 = n11;
    const int32x4_t c2 = vsubq_s32(na_v, n11);
    const int32x4_t c1 = vsubq_s32(nb_v, n11);
    const int32x4_t c0 = vaddq_s32(vsubq_s32(vsubq_s32(n_i_v, na_v), nb_v), n11);

    const uint32x4_t c_ok = vandq_u32(
        vandq_u32(vcgeq_s32(c0, min_cell_v), vcgeq_s32(c1, min_cell_v)),
        vandq_u32(vcgeq_s32(c2, min_cell_v), vcgeq_s32(c3, min_cell_v))
    );
    const uint32x4_t pass_mask = vbicq_u32(vandq_u32(bounds_ok, c_ok), n11_bad);

    const float32x4_t neg1_v = vdupq_n_f32(-1.0f);
    const float32x4_t neg2_v = vdupq_n_f32(-2.0f);
    if (vmaxvq_u32(pass_mask) == 0u) {
        if (vmaxvq_u32(n11_bad) == 0u) {
            return false;
        }
        vst1q_f32(out_vals, vbslq_f32(n11_bad, neg2_v, neg1_v));
        return true;
    }

    const float32x4_t ya_v = vdupq_n_f32(ya);
    const float32x4_t yb_v = vld1q_f32(yb_ptr);
    const float32x4_t y11_v = vld1q_f32(y11_ptr);
    const float32x4_t tot_v = vdupq_n_f32(total_y);
    const float32x4_t n_f_v = vdupq_n_f32(n_f);
    const float32x4_t inv_n_v = vdupq_n_f32(inv_n);

    uint32x4_t y_bad = vorrq_u32(
        vceqq_u32(vandq_u32(vreinterpretq_u32_f32(yb_v), exp_mask), exp_mask),
        vceqq_u32(vandq_u32(vreinterpretq_u32_f32(y11_v), exp_mask), exp_mask)
    );
    if (!total_y_fin || !std::isfinite(ya)) {
        y_bad = vdupq_n_u32(0xFFFFFFFFu);
    }

    const float32x4_t s3 = y11_v;
    const float32x4_t s2 = vsubq_f32(ya_v, y11_v);
    const float32x4_t s1 = vsubq_f32(yb_v, y11_v);
    const float32x4_t s0 = vaddq_f32(vsubq_f32(vsubq_f32(tot_v, ya_v), yb_v), y11_v);

    const int32x4_t hits[5] = { c3, c1, c2, c0, vaddq_s32(c1, c2) };
    const float32x4_t sums[5] = { s3, s1, s2, s0, vaddq_f32(s1, s2) };

    float32x4_t best = neg1_v;
    uint32x4_t sc_bad = vdupq_n_u32(0u);
    for (uint32_t g = 0u; g < n_logic; ++g) {
        const int32x4_t nh = hits[g];
        const uint32x4_t valid_g = vandq_u32(
            pass_mask,
            vandq_u32(vcgtq_s32(nh, zero_i), vcltq_s32(nh, n_i_v))
        );
        const float32x4_t hf = vcvtq_f32_s32(nh);
        const float32x4_t mf = vcvtq_f32_s32(vsubq_s32(n_i_v, nh));
        const float32x4_t centered = vsubq_f32(sums[g], vmulq_f32(vmulq_f32(hf, inv_n_v), tot_v));
        const float32x4_t sc = vmulq_f32(vmulq_f32(centered, centered), vdivq_f32(n_f_v, vmulq_f32(hf, mf)));
        const uint32x4_t not_fin = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(sc), exp_mask), exp_mask);
        sc_bad = vorrq_u32(sc_bad, vandq_u32(not_fin, valid_g));
        const uint32x4_t better = vandq_u32(valid_g, vcgtq_f32(sc, best));
        best = vbslq_f32(better, sc, best);
    }

    const uint32x4_t all_pos = vandq_u32(
        vandq_u32(vcgtq_s32(c0, zero_i), vcgtq_s32(c1, zero_i)),
        vandq_u32(vcgtq_s32(c2, zero_i), vcgtq_s32(c3, zero_i))
    );
    const uint32x4_t gate6_mask = vandq_u32(
        pass_mask,
        vandq_u32(all_pos, vcgeq_f32(best, vdupq_n_f32(0.0f)))
    );
    if (vmaxvq_u32(gate6_mask) != 0u) {
        const float32x4_t one_v = vdupq_n_f32(1.0f);
        const float32x4_t inv0 = vdivq_f32(one_v, vcvtq_f32_s32(c0));
        const float32x4_t inv1 = vdivq_f32(one_v, vcvtq_f32_s32(c1));
        const float32x4_t inv2 = vdivq_f32(one_v, vcvtq_f32_s32(c2));
        const float32x4_t inv3 = vdivq_f32(one_v, vcvtq_f32_s32(c3));
        const float32x4_t contrast = vaddq_f32(
            vsubq_f32(vsubq_f32(vmulq_f32(s3, inv3), vmulq_f32(s2, inv2)), vmulq_f32(s1, inv1)),
            vmulq_f32(s0, inv0)
        );
        const float32x4_t inv_cnt = vaddq_f32(vaddq_f32(vaddq_f32(inv0, inv1), inv2), inv3);
        const float32x4_t dsc = vdivq_f32(vmulq_f32(contrast, contrast), inv_cnt);
        const uint32x4_t dsc_not_fin = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(dsc), exp_mask), exp_mask);
        sc_bad = vorrq_u32(sc_bad, vandq_u32(dsc_not_fin, gate6_mask));
        const uint32x4_t better = vandq_u32(gate6_mask, vcgtq_f32(dsc, best));
        best = vbslq_f32(better, dsc, best);
    }

    const uint32x4_t bad_mask = vorrq_u32(n11_bad, vandq_u32(pass_mask, vorrq_u32(y_bad, sc_bad)));
    float32x4_t res = vbslq_f32(pass_mask, best, neg1_v);
    res = vbslq_f32(bad_mask, neg2_v, res);
    vst1q_f32(out_vals, res);
    return true;
}
#endif

static void ascend_unpack_max6_super_tile_f32(
    const uint64_t* bits,
    uint32_t row_words,
    const float* y_f32,
    uint32_t n,
    uint32_t row_start,
    uint32_t cur_m,
    float* dst_b_base,
    float* dst_by_base
) {
    static constexpr float NIBBLE_F32[16][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 1.0f, 0.0f},
        {0.0f, 1.0f, 1.0f, 0.0f}, {1.0f, 1.0f, 1.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f},
        {0.0f, 1.0f, 0.0f, 1.0f}, {1.0f, 1.0f, 0.0f, 1.0f},
        {0.0f, 0.0f, 1.0f, 1.0f}, {1.0f, 0.0f, 1.0f, 1.0f},
        {0.0f, 1.0f, 1.0f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f},
    };
    const uint32_t full_words = n >> 6u;
    const uint32_t rem_start = full_words << 6u;
    for (uint32_t r = 0u; r < cur_m; ++r) {
        const uint64_t* row_bits =
            bits + static_cast<size_t>(row_start + r) * static_cast<size_t>(row_words);
        float* dst_b = dst_b_base + static_cast<size_t>(r) * static_cast<size_t>(n);
        float* dst_by = dst_by_base
            ? (dst_by_base + static_cast<size_t>(r) * static_cast<size_t>(n))
            : nullptr;
        if (dst_by) {
            for (uint32_t w = 0u; w < full_words; ++w) {
                uint64_t word = row_bits[w];
                const uint32_t s_base = w << 6u;
                if (word == 0ull) {
                    std::memset(dst_b + s_base, 0, 64u * sizeof(float));
                    std::memset(dst_by + s_base, 0, 64u * sizeof(float));
                    continue;
                }
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const uint32_t s = s_base + (k << 2u);
#if defined(__aarch64__)
                    const float32x4_t b4 = vld1q_f32(NIBBLE_F32[word & 0xFu]);
                    vst1q_f32(dst_b + s, b4);
                    vst1q_f32(dst_by + s, vmulq_f32(b4, vld1q_f32(y_f32 + s)));
#else
                    const float* f4 = NIBBLE_F32[word & 0xFu];
                    dst_b[s + 0u] = f4[0];
                    dst_b[s + 1u] = f4[1];
                    dst_b[s + 2u] = f4[2];
                    dst_b[s + 3u] = f4[3];
                    dst_by[s + 0u] = f4[0] * y_f32[s + 0u];
                    dst_by[s + 1u] = f4[1] * y_f32[s + 1u];
                    dst_by[s + 2u] = f4[2] * y_f32[s + 2u];
                    dst_by[s + 3u] = f4[3] * y_f32[s + 3u];
#endif
                    word >>= 4u;
                }
            }
        } else {
            for (uint32_t w = 0u; w < full_words; ++w) {
                uint64_t word = row_bits[w];
                const uint32_t s_base = w << 6u;
                if (word == 0ull) {
                    std::memset(dst_b + s_base, 0, 64u * sizeof(float));
                    continue;
                }
                for (uint32_t k = 0u; k < 16u; ++k) {
                    const uint32_t s = s_base + (k << 2u);
#if defined(__aarch64__)
                    vst1q_f32(dst_b + s, vld1q_f32(NIBBLE_F32[word & 0xFu]));
#else
                    const float* f4 = NIBBLE_F32[word & 0xFu];
                    dst_b[s + 0u] = f4[0];
                    dst_b[s + 1u] = f4[1];
                    dst_b[s + 2u] = f4[2];
                    dst_b[s + 3u] = f4[3];
#endif
                    word >>= 4u;
                }
            }
        }
        if (rem_start < n) {
            const uint64_t tail_word = row_bits[full_words];
            for (uint32_t s = rem_start; s < n; ++s) {
                const float bit = static_cast<float>((tail_word >> (s & 63u)) & 1ull);
                dst_b[s] = bit;
                if (dst_by) {
                    dst_by[s] = bit * y_f32[s];
                }
            }
        }
    }
}

static int ascend_max6_pair_blocks_impl(
    JxAscendBed2BitCtx* ctx,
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
    bool reduce_mode,
    float* out_scores_f32,
    size_t out_scores_len,
    GarfieldBlockSummary* out_summaries,
    size_t out_summaries_len,
    char* err_buf,
    size_t err_cap
) {
    if (!ctx || !bits || !n1 || !y1 || !y_f32 || !block_list ||
        m_rows == 0u || n == 0u || row_words == 0u || num_blocks == 0u) {
        write_err(err_buf, err_cap, "invalid arguments to ascend max6_pair_blocks");
        return -1;
    }
    if (reduce_mode) {
        if (!out_summaries || out_summaries_len < static_cast<size_t>(num_blocks)) {
            write_err(err_buf, err_cap, "out_summaries too small in ascend max6_pair_blocks_reduce_f32");
            return -3;
        }
    } else {
        const size_t need_out = static_cast<size_t>(num_blocks) * 256u;
        if (!out_scores_f32 || out_scores_len < need_out) {
            write_err(err_buf, err_cap, "out_scores_f32 too small in ascend max6_pair_blocks_f32");
            return -3;
        }
    }
    const uint32_t needed_words = (n + 63u) / 64u;
    if (row_words < needed_words) {
        write_err(err_buf, err_cap, "row_words too small in ascend max6_pair_blocks");
        return -2;
    }
    if (!std::isfinite(total_y)) {
        write_err(err_buf, err_cap, "non-finite total_y in ascend max6_pair_blocks");
        return -2;
    }
    for (uint32_t s = 0u; s < n; ++s) {
        if (!std::isfinite(y_f32[s])) {
            write_err(err_buf, err_cap, "non-finite y_f32 in ascend max6_pair_blocks");
            return -2;
        }
    }
    for (uint32_t r = 0u; r < m_rows; ++r) {
        if (!std::isfinite(y1[r])) {
            write_err(err_buf, err_cap, "non-finite y1 in ascend max6_pair_blocks");
            return -2;
        }
    }

    const uint32_t n_blk = (m_rows + 15u) / 16u;
    for (uint32_t blk_idx = 0u; blk_idx < num_blocks; ++blk_idx) {
        const uint32_t bi = block_list[static_cast<size_t>(blk_idx) * 2u + 0u];
        const uint32_t bj = block_list[static_cast<size_t>(blk_idx) * 2u + 1u];
        if (bi >= n_blk || bj >= n_blk) {
            write_err(err_buf, err_cap, "block index out of bounds in ascend max6_pair_blocks");
            return -2;
        }
    }

    const AscendApi& api_fast = load_ascend_api();

    // Cube + Vector all-on-device heterogeneous pipeline (unified for BOTH Pass 1 Reduce
    // and Pass 3 Refine so Reduce summaries and Refine dense scores match bit-for-bit):
    //   1) H2D compact 1-bit bits (~8.6 MB) + metadata (skipped on Refine HBM panel cache hit!)
    //   2) Ascend C Vector kernel unpacks 1-bit -> [B; BY] FP32 panel in 1.6 TB/s HBM (cached)
    //   3) 1024x1024 Cube aclnnMm computes [n11; y11] in HBM (zero 250 MB D2H!)
    //   4) Ascend C 64-lane Vector kernel scores 6 gates + emits 48B summaries (Reduce) or
    //      256 FP32 scores (Refine) in HBM
    //   5) Single D2H of outputs + single stream sync at batch end
    constexpr uint64_t kMaxHeteroPanelBytes = 2048ull * 1024ull * 1024ull;
    const uint64_t hetero_panel_bytes =
        static_cast<uint64_t>(m_rows) * 2ull * static_cast<uint64_t>(n) * sizeof(float);
    if (api_fast.has_max6_hetero_kernels && hetero_panel_bytes <= kMaxHeteroPanelBytes) {
        constexpr uint32_t kSuperShiftH = 6u;
        constexpr uint32_t kSuperBlkMaskH = (1u << kSuperShiftH) - 1u;
        constexpr uint32_t kSuperRowsH = 1024u;

        std::vector<std::pair<uint64_t, uint32_t>> st_blks_h;
        st_blks_h.reserve(num_blocks);
        for (uint32_t blk_idx = 0u; blk_idx < num_blocks; ++blk_idx) {
            const uint32_t bi = block_list[static_cast<size_t>(blk_idx) * 2u + 0u];
            const uint32_t bj = block_list[static_cast<size_t>(blk_idx) * 2u + 1u];
            const uint32_t si = bi >> kSuperShiftH;
            const uint32_t sj = bj >> kSuperShiftH;
            st_blks_h.emplace_back((static_cast<uint64_t>(si) << 32u) | static_cast<uint64_t>(sj), blk_idx);
        }
        std::sort(st_blks_h.begin(), st_blks_h.end());
        // Packed sorted metadata: [blk_idx, bi, bj, 0] per block (16B/block) so AI Cores
        // batch-load 64 blocks in 1 DMA with zero random-access block_list lookups.
        std::vector<uint32_t> sorted_blk_meta(static_cast<size_t>(num_blocks) * 4u);
        struct HeteroTileJob {
            uint32_t si;
            uint32_t sj;
            uint32_t cur_a;
            uint32_t cur_b;
            size_t pos;
            size_t end;
        };
        std::vector<HeteroTileJob> htiles;
        {
            size_t pos = 0u;
            while (pos < st_blks_h.size()) {
                const uint64_t key = st_blks_h[pos].first;
                size_t end = pos;
                while (end < st_blks_h.size() && st_blks_h[end].first == key) {
                    const uint32_t blk_idx = st_blks_h[end].second;
                    const size_t dst_off = end * 4u;
                    sorted_blk_meta[dst_off + 0u] = blk_idx;
                    sorted_blk_meta[dst_off + 1u] = block_list[static_cast<size_t>(blk_idx) * 2u + 0u];
                    sorted_blk_meta[dst_off + 2u] = block_list[static_cast<size_t>(blk_idx) * 2u + 1u];
                    sorted_blk_meta[dst_off + 3u] = 0u;
                    ++end;
                }
                const uint32_t si = static_cast<uint32_t>(key >> 32u);
                const uint32_t sj = static_cast<uint32_t>(key & 0xFFFFFFFFull);
                const uint32_t cur_a = std::min(kSuperRowsH, m_rows - si * kSuperRowsH);
                const uint32_t cur_b = std::min(kSuperRowsH, m_rows - sj * kSuperRowsH);
                htiles.push_back(HeteroTileJob{si, sj, cur_a, cur_b, pos, end});
                pos = end;
            }
        }

        std::lock_guard<std::mutex> lock(ctx->staging_mu);
        if (!bind_ctx(api_fast, ctx, err_buf, err_cap)) {
            return -2;
        }
        if (!check_stream_usable(ctx->stream_poisoned, "max6_hetero", err_buf, err_cap)) {
            return -2;
        }
        const auto t_fn0 = std::chrono::steady_clock::now();
        const char* prof_env = std::getenv("JX_GARFIELD_STAGE_PROFILE");
        const bool profile_ascend = (prof_env != nullptr && prof_env[0] == '1' && prof_env[1] == '\0');

        auto hash_u64 = [](uint64_t h, uint64_t v) -> uint64_t {
            h ^= v;
            h *= 1099511628211ull;
            return h;
        };
        const size_t bits_words = static_cast<size_t>(m_rows) * static_cast<size_t>(row_words);
        uint64_t panel_fp = 14695981039346656037ull;
        panel_fp = hash_u64(panel_fp, bits[0]);
        panel_fp = hash_u64(panel_fp, bits[bits_words / 2u]);
        panel_fp = hash_u64(panel_fp, bits[bits_words - 1u]);
        uint32_t yf0 = 0u, yfm = 0u, yfl = 0u;
        std::memcpy(&yf0, &y_f32[0], sizeof(uint32_t));
        std::memcpy(&yfm, &y_f32[n / 2u], sizeof(uint32_t));
        std::memcpy(&yfl, &y_f32[n - 1u], sizeof(uint32_t));
        panel_fp = hash_u64(panel_fp, static_cast<uint64_t>(yf0) | (static_cast<uint64_t>(yfl) << 32u));
        panel_fp = hash_u64(panel_fp, static_cast<uint64_t>(yfm));

        const bool panel_cache_hit = ctx->max6_panel_cache_valid
            && ctx->max6_panel_cache_bits_ptr == bits
            && ctx->max6_panel_cache_y_ptr == y_f32
            && ctx->max6_panel_cache_m_rows == m_rows
            && ctx->max6_panel_cache_row_words == row_words
            && ctx->max6_panel_cache_n == n
            && ctx->max6_panel_cache_super_rows == kSuperRowsH
            && ctx->max6_panel_cache_fingerprint == panel_fp
            && ctx->cap_panel == ctx->max6_panel_cache_cap_panel
            && ctx->cap_panel >= static_cast<size_t>(hetero_panel_bytes);

        const size_t bits_bytes = static_cast<size_t>(m_rows) * static_cast<size_t>(row_words) * sizeof(uint64_t);
        const size_t y_bytes = static_cast<size_t>(n) * sizeof(float);
        const size_t n1_bytes = static_cast<size_t>(m_rows) * sizeof(uint32_t);
        const size_t n1_aligned = (n1_bytes + 31u) & ~static_cast<size_t>(31u);
        const size_t y1_bytes = static_cast<size_t>(m_rows) * sizeof(float);
        const size_t meta_bytes = n1_aligned + y1_bytes;
        const size_t blk_meta_bytes = sorted_blk_meta.size() * sizeof(uint32_t);
        const size_t tile_out_alloc =
            static_cast<size_t>(kSuperRowsH) * static_cast<size_t>(kSuperRowsH) * 2u * sizeof(float);
        const size_t out_bytes = reduce_mode
            ? (static_cast<size_t>(num_blocks) * sizeof(GarfieldBlockSummary))
            : (static_cast<size_t>(num_blocks) * 256u * sizeof(float));

        if (!panel_cache_hit) {
            ctx->max6_panel_cache_valid = false;
            if (!ensure_device_buffer(api_fast, ctx->device_id, ctx->buf_packed, ctx->cap_packed, bits_bytes, err_buf, err_cap) ||
                !ensure_device_buffer(api_fast, ctx->device_id, ctx->buf_y, ctx->cap_y, y_bytes, err_buf, err_cap) ||
                !ensure_device_buffer(api_fast, ctx->device_id, ctx->buf_panel, ctx->cap_panel, static_cast<size_t>(hetero_panel_bytes), err_buf, err_cap)) {
                return -4;
            }
        }
        if (!ensure_device_buffer(api_fast, ctx->device_id, ctx->buf_luts, ctx->cap_luts, meta_bytes, err_buf, err_cap) ||
            !ensure_device_buffer(api_fast, ctx->device_id, ctx->buf_d_vec, ctx->cap_d_vec, blk_meta_bytes, err_buf, err_cap) ||
            !ensure_device_buffer(api_fast, ctx->device_id, ctx->buf_grm_out, ctx->cap_grm_out, tile_out_alloc, err_buf, err_cap) ||
            !ensure_device_buffer(api_fast, ctx->device_id, ctx->buf_out, ctx->cap_out, out_bytes, err_buf, err_cap) ||
            !ensure_pinned_host_buffer(api_fast, ctx->host_grm, ctx->cap_host_grm, out_bytes, err_buf, err_cap)) {
            return -4;
        }

        uint8_t* d_meta = static_cast<uint8_t*>(ctx->buf_luts);
        uint32_t* d_blk_meta = static_cast<uint32_t*>(ctx->buf_d_vec);
        bool h2d_ok = true;
        if (!panel_cache_hit) {
            h2d_ok = check_acl(api_fast.rtMemcpyAsync(ctx->buf_packed, bits_bytes, bits, bits_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D bits max6_hetero", err_buf, err_cap)
                && check_acl(api_fast.rtMemcpyAsync(ctx->buf_y, y_bytes, y_f32, y_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D y max6_hetero", err_buf, err_cap);
        }
        if (!h2d_ok ||
            !check_acl(api_fast.rtMemcpyAsync(d_meta, n1_bytes, n1, n1_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D n1 max6_hetero", err_buf, err_cap) ||
            !check_acl(api_fast.rtMemcpyAsync(d_meta + n1_aligned, y1_bytes, y1, y1_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D y1 max6_hetero", err_buf, err_cap) ||
            !check_acl(api_fast.rtMemcpyAsync(d_blk_meta, blk_meta_bytes, sorted_blk_meta.data(), blk_meta_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D blk_meta max6_hetero", err_buf, err_cap)) {
            ctx->max6_panel_cache_valid = false;
            drain_enqueued_on_error(api_fast, ctx->stream, ctx->stream_poisoned);
            return -5;
        }
        const auto t_k0 = std::chrono::steady_clock::now();

        const uint32_t launch_blocks = parse_ascend_unpack_blocks_env();
        if (!panel_cache_hit) {
            if (api_fast.unpackMax6PanelF32(
                    ctx->stream,
                    static_cast<const uint64_t*>(ctx->buf_packed),
                    static_cast<const float*>(ctx->buf_y),
                    static_cast<float*>(ctx->buf_panel),
                    m_rows, row_words, n, kSuperRowsH, launch_blocks
                ) != 0) {
                ctx->max6_panel_cache_valid = false;
                drain_enqueued_on_error(api_fast, ctx->stream, ctx->stream_poisoned);
                write_err(err_buf, err_cap, "Ascend C unpack_max6_panel_f32 launch failed");
                return -7;
            }
        }

        const int64_t res_storage_rows = static_cast<int64_t>(m_rows) * 2;
        const uint32_t* d_n1_ptr = reinterpret_cast<const uint32_t*>(d_meta);
        const float* d_y1_ptr = reinterpret_cast<const float*>(d_meta + n1_aligned);

        for (const HeteroTileJob& tj : htiles) {
            const uint32_t cur_a2 = tj.cur_a * 2u;
            const int64_t off_a =
                static_cast<int64_t>(tj.si) * static_cast<int64_t>(kSuperRowsH) * 2 * static_cast<int64_t>(n);
            const int64_t off_b =
                static_cast<int64_t>(tj.sj) * static_cast<int64_t>(kSuperRowsH) * 2 * static_cast<int64_t>(n);
            aclTensor* t_ba = make_2d_tensor(
                api_fast, ctx->buf_panel, cur_a2, n, ACL_FLOAT, false, res_storage_rows, n, off_a
            );
            aclTensor* t_bb_t = make_2d_tensor(
                api_fast, ctx->buf_panel, tj.cur_b, n, ACL_FLOAT, true, res_storage_rows, n, off_b
            );
            aclTensor* t_out = make_2d_tensor(
                api_fast, ctx->buf_grm_out, cur_a2, tj.cur_b, ACL_FLOAT, false, cur_a2, tj.cur_b, 0
            );
            if (!t_ba || !t_bb_t || !t_out) {
                if (t_ba) api_fast.destroyTensor(t_ba);
                if (t_bb_t) api_fast.destroyTensor(t_bb_t);
                if (t_out) api_fast.destroyTensor(t_out);
                ctx->max6_panel_cache_valid = false;
                drain_enqueued_on_error(api_fast, ctx->stream, ctx->stream_poisoned);
                write_err(err_buf, err_cap, "Ascend aclCreateTensor failed in max6_hetero");
                return -6;
            }
            const bool mm_ok = run_mm_op(
                api_fast, ctx->device_id, ctx->stream, ctx->stream_poisoned,
                ctx->buf_workspace, ctx->cap_workspace,
                t_ba, t_bb_t, t_out, false, ctx->cube_math_type, err_buf, err_cap
            );
            api_fast.destroyTensor(t_ba);
            api_fast.destroyTensor(t_bb_t);
            api_fast.destroyTensor(t_out);
            if (!mm_ok) {
                ctx->max6_panel_cache_valid = false;
                if (!ctx->stream_poisoned) {
                    drain_enqueued_on_error(api_fast, ctx->stream, ctx->stream_poisoned);
                }
                return -7;
            }
            const uint32_t n_tile_blks = static_cast<uint32_t>(tj.end - tj.pos);
            if (api_fast.scoreReduceSuperTileF32(
                    ctx->stream,
                    static_cast<const float*>(ctx->buf_grm_out),
                    d_n1_ptr, d_y1_ptr, d_blk_meta, d_blk_meta + tj.pos * 4u, ctx->buf_out,
                    tj.cur_a, tj.cur_b, kSuperBlkMaskH, m_rows, n,
                    total_y, min_cell, include_xor, n_tile_blks,
                    reduce_mode ? 1u : 0u, launch_blocks
                ) != 0) {
                ctx->max6_panel_cache_valid = false;
                drain_enqueued_on_error(api_fast, ctx->stream, ctx->stream_poisoned);
                write_err(err_buf, err_cap, "Ascend C score_reduce_super_tile_f32 launch failed");
                return -7;
            }
        }
        const auto t_sync0 = std::chrono::steady_clock::now();

        if (!check_acl(api_fast.rtMemcpyAsync(ctx->host_grm, out_bytes, ctx->buf_out, out_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream), "D2H out max6_hetero", err_buf, err_cap) ||
            !sync_stream_checked(api_fast, ctx->stream, ctx->stream_poisoned, "sync max6_hetero", err_buf, err_cap)) {
            ctx->max6_panel_cache_valid = false;
            if (!ctx->stream_poisoned) {
                drain_enqueued_on_error(api_fast, ctx->stream, ctx->stream_poisoned);
            }
            return -7;
        }
        if (!panel_cache_hit) {
            ctx->max6_panel_cache_valid = true;
            ctx->max6_panel_cache_bits_ptr = bits;
            ctx->max6_panel_cache_y_ptr = y_f32;
            ctx->max6_panel_cache_m_rows = m_rows;
            ctx->max6_panel_cache_row_words = row_words;
            ctx->max6_panel_cache_n = n;
            ctx->max6_panel_cache_super_rows = kSuperRowsH;
            ctx->max6_panel_cache_fingerprint = panel_fp;
            ctx->max6_panel_cache_cap_panel = ctx->cap_panel;
        }
        if (reduce_mode) {
            std::memcpy(out_summaries, ctx->host_grm, out_bytes);
        } else {
            std::memcpy(out_scores_f32, ctx->host_grm, out_bytes);
        }
        if (profile_ascend) {
            const auto t_end = std::chrono::steady_clock::now();
            const double h2d_ms = std::chrono::duration<double, std::milli>(t_k0 - t_fn0).count();
            const double enq_ms = std::chrono::duration<double, std::milli>(t_sync0 - t_k0).count();
            const double sync_ms = std::chrono::duration<double, std::milli>(t_end - t_sync0).count();
            const double total_ms = std::chrono::duration<double, std::milli>(t_end - t_fn0).count();
            emit_ascend_notice(
                0,
                "[MAX6-ASCEND-HETERO] mode=%s cache_hit=%u m=%u n=%u blocks=%u super_tiles=%zu cores=%u total=%.2fms (h2d=%.2fms enqueue=%.2fms sync_d2h=%.2fms)",
                reduce_mode ? "reduce" : "refine",
                panel_cache_hit ? 1u : 0u,
                m_rows, n, num_blocks, htiles.size(), launch_blocks, total_ms, h2d_ms, enq_ms, sync_ms
            );
        }
        return 0;
    }

    // Fallback: group 16x16 blocks into 512x512 (32x32 blocks) super-tiles via aclnnMm.
    constexpr uint32_t kSuperShift = 5u;   // 32 blocks per super-tile side
    constexpr uint32_t kSuperBlkMask = (1u << kSuperShift) - 1u;
    constexpr uint32_t kSuperRows = 512u;  // 32 * 16 markers per super-tile side
    const uint32_t n_super = (n_blk + (1u << kSuperShift) - 1u) >> kSuperShift;

    std::vector<std::pair<uint64_t, uint32_t>> st_blks;
    st_blks.reserve(num_blocks);
    for (uint32_t blk_idx = 0u; blk_idx < num_blocks; ++blk_idx) {
        const uint32_t bi = block_list[static_cast<size_t>(blk_idx) * 2u + 0u];
        const uint32_t bj = block_list[static_cast<size_t>(blk_idx) * 2u + 1u];
        if (bi >= n_blk || bj >= n_blk) {
            write_err(err_buf, err_cap, "block index out of bounds in ascend max6_pair_blocks");
            return -2;
        }
        const uint32_t si = bi >> kSuperShift;
        const uint32_t sj = bj >> kSuperShift;
        st_blks.emplace_back((static_cast<uint64_t>(si) << 32u) | static_cast<uint64_t>(sj), blk_idx);
    }
    std::sort(st_blks.begin(), st_blks.end());

    struct SuperTileJob {
        uint32_t si;
        uint32_t sj;
        uint32_t cur_a;
        uint32_t cur_b;
        size_t pos;
        size_t end;
        size_t tile_elems;
        size_t tile_out_bytes;
    };
    std::vector<SuperTileJob> tiles;
    {
        size_t pos = 0u;
        while (pos < st_blks.size()) {
            const uint64_t key = st_blks[pos].first;
            size_t end = pos + 1u;
            while (end < st_blks.size() && st_blks[end].first == key) {
                ++end;
            }
            const uint32_t si = static_cast<uint32_t>(key >> 32u);
            const uint32_t sj = static_cast<uint32_t>(key & 0xFFFFFFFFull);
            const uint32_t cur_a = std::min(kSuperRows, m_rows - si * kSuperRows);
            const uint32_t cur_b = std::min(kSuperRows, m_rows - sj * kSuperRows);
            const size_t tile_elems = static_cast<size_t>(cur_a) * static_cast<size_t>(cur_b);
            tiles.push_back(SuperTileJob{
                si, sj, cur_a, cur_b, pos, end, tile_elems, tile_elems * 2u * sizeof(float)
            });
            pos = end;
        }
    }

    const AscendApi& api = load_ascend_api();
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!bind_ctx(api, ctx, err_buf, err_cap)) {
        return -2;
    }
    if (!check_stream_usable(ctx->stream_poisoned, "max6_pair_blocks", err_buf, err_cap)) {
        return -2;
    }

    const auto t_fn_start = std::chrono::steady_clock::now();
    const char* prof_env = std::getenv("JX_GARFIELD_STAGE_PROFILE");
    const bool profile_ascend = (prof_env != nullptr && prof_env[0] == '1' && prof_env[1] == '\0');
    double unpack_h2d_ms = 0.0;
    double mm_d2h_ms = 0.0;
    double score_reduce_ms = 0.0;

    constexpr uint64_t kMaxResidentPanelBytes = 2048ull * 1024ull * 1024ull;
    const uint64_t total_resident_rows = static_cast<uint64_t>(m_rows) * 2u;
    const uint64_t resident_panel_bytes =
        total_resident_rows * static_cast<uint64_t>(n) * sizeof(float);
    const size_t stream_panel_bytes =
        static_cast<size_t>(kSuperRows) * 3u * static_cast<size_t>(n) * sizeof(float);
    const size_t slot_out_bytes =
        static_cast<size_t>(kSuperRows) * static_cast<size_t>(kSuperRows) * 2u * sizeof(float);

    bool can_double_buf = (api.rtCreateEvent && api.rtRecordEvent && api.rtSynchronizeEvent);
    if (can_double_buf) {
        if (!ctx->ev_max6_d2h[0] && api.rtCreateEvent(&ctx->ev_max6_d2h[0]) != ACL_SUCCESS) {
            ctx->ev_max6_d2h[0] = nullptr;
        }
        if (!ctx->ev_max6_d2h[1] && api.rtCreateEvent(&ctx->ev_max6_d2h[1]) != ACL_SUCCESS) {
            ctx->ev_max6_d2h[1] = nullptr;
        }
        can_double_buf = (ctx->ev_max6_d2h[0] != nullptr && ctx->ev_max6_d2h[1] != nullptr);
    }

    const size_t out_alloc_bytes = can_double_buf ? (slot_out_bytes * 2u) : slot_out_bytes;
    if (!ensure_pinned_host_buffer(api, ctx->host_grm, ctx->cap_host_grm, out_alloc_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, ctx->buf_grm_out, ctx->cap_grm_out, out_alloc_bytes, err_buf, err_cap)) {
        return -4;
    }

    auto hash_u64 = [](uint64_t h, uint64_t v) -> uint64_t {
        h ^= v;
        h *= 1099511628211ull;
        return h;
    };
    const size_t bits_words = static_cast<size_t>(m_rows) * static_cast<size_t>(row_words);
    uint64_t panel_fp = 14695981039346656037ull;
    panel_fp = hash_u64(panel_fp, bits[0]);
    panel_fp = hash_u64(panel_fp, bits[bits_words / 2u]);
    panel_fp = hash_u64(panel_fp, bits[bits_words - 1u]);
    uint32_t yf0 = 0u, yfm = 0u, yfl = 0u;
    std::memcpy(&yf0, &y_f32[0], sizeof(uint32_t));
    std::memcpy(&yfm, &y_f32[n / 2u], sizeof(uint32_t));
    std::memcpy(&yfl, &y_f32[n - 1u], sizeof(uint32_t));
    panel_fp = hash_u64(panel_fp, static_cast<uint64_t>(yf0) | (static_cast<uint64_t>(yfl) << 32u));
    panel_fp = hash_u64(panel_fp, static_cast<uint64_t>(yfm));

    bool use_resident_panel = (resident_panel_bytes <= kMaxResidentPanelBytes);
    bool panel_cache_hit = use_resident_panel
        && ctx->max6_panel_cache_valid
        && ctx->max6_panel_cache_bits_ptr == bits
        && ctx->max6_panel_cache_y_ptr == y_f32
        && ctx->max6_panel_cache_m_rows == m_rows
        && ctx->max6_panel_cache_row_words == row_words
        && ctx->max6_panel_cache_n == n
        && ctx->max6_panel_cache_super_rows == kSuperRows
        && ctx->max6_panel_cache_fingerprint == panel_fp
        && ctx->cap_panel == ctx->max6_panel_cache_cap_panel
        && ctx->cap_panel >= static_cast<size_t>(resident_panel_bytes);

    size_t panel_alloc_bytes = use_resident_panel
        ? static_cast<size_t>(resident_panel_bytes)
        : stream_panel_bytes;
    if (use_resident_panel && !panel_cache_hit) {
        ctx->max6_panel_cache_valid = false;
        char res_err[256] = {0};
        if (!ensure_pinned_host_buffer(api, ctx->host_panel, ctx->cap_host_panel, panel_alloc_bytes, res_err, sizeof(res_err)) ||
            !ensure_device_buffer(api, ctx->device_id, ctx->buf_panel, ctx->cap_panel, panel_alloc_bytes, res_err, sizeof(res_err))) {
            use_resident_panel = false;
            panel_alloc_bytes = stream_panel_bytes;
        }
    }
    if (!use_resident_panel) {
        ctx->max6_panel_cache_valid = false;
        if (!ensure_pinned_host_buffer(api, ctx->host_panel, ctx->cap_host_panel, panel_alloc_bytes, err_buf, err_cap) ||
            !ensure_device_buffer(api, ctx->device_id, ctx->buf_panel, ctx->cap_panel, panel_alloc_bytes, err_buf, err_cap)) {
            return -4;
        }
    }

    const unsigned int hw_threads = std::thread::hardware_concurrency();
    const size_t max_pool_threads = (hw_threads > 1u)
        ? std::min<size_t>(static_cast<size_t>(hw_threads), 8u)
        : 1u;
    ctx->worker_pool.ensure_started(max_pool_threads);

    if (use_resident_panel && !panel_cache_hit) {
        const auto t_u0 = std::chrono::steady_clock::now();
        float* h_panel = static_cast<float*>(ctx->host_panel);
        uint8_t* h_panel_bytes = static_cast<uint8_t*>(ctx->host_panel);
        uint8_t* d_panel_bytes = static_cast<uint8_t*>(ctx->buf_panel);
        const size_t n_unpack_workers = (n_super >= 2u && resident_panel_bytes >= (1ull << 20u))
            ? max_pool_threads
            : 1u;
        // Unpack in chunks of 8 super-tiles and immediately enqueue async H2D so
        // PCIe DMA overlaps with ARM NEON unpack of the next chunk.
        constexpr size_t kUnpackH2dChunk = 8u;
        for (size_t s_chunk = 0u; s_chunk < n_super; s_chunk += kUnpackH2dChunk) {
            const size_t s_chunk_end = std::min<size_t>(n_super, s_chunk + kUnpackH2dChunk);
            const size_t chunk_sts = s_chunk_end - s_chunk;
            ctx->worker_pool.parallel_for(chunk_sts, n_unpack_workers, [&](size_t off_b, size_t off_e) {
                for (size_t off = off_b; off < off_e; ++off) {
                    const size_t s = s_chunk + off;
                    const uint32_t row0 = static_cast<uint32_t>(s) * kSuperRows;
                    const uint32_t cur_m = std::min(kSuperRows, m_rows - row0);
                    const uint64_t row_off = static_cast<uint64_t>(row0) * 2u;
                    float* dst_b = h_panel + row_off * static_cast<uint64_t>(n);
                    float* dst_by = dst_b + static_cast<size_t>(cur_m) * static_cast<size_t>(n);
                    ascend_unpack_max6_super_tile_f32(
                        bits, row_words, y_f32, n, row0, cur_m, dst_b, dst_by
                    );
                }
            });
            const uint32_t chunk_row_start = static_cast<uint32_t>(s_chunk) * kSuperRows;
            const uint32_t chunk_row_end = std::min<uint32_t>(
                m_rows, static_cast<uint32_t>(s_chunk_end) * kSuperRows
            );
            const size_t byte_off = static_cast<size_t>(chunk_row_start) * 2u
                * static_cast<size_t>(n) * sizeof(float);
            const size_t chunk_bytes = static_cast<size_t>(chunk_row_end - chunk_row_start) * 2u
                * static_cast<size_t>(n) * sizeof(float);
            if (!check_acl(
                    api.rtMemcpyAsync(
                        d_panel_bytes + byte_off, chunk_bytes,
                        h_panel_bytes + byte_off, chunk_bytes,
                        ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream
                    ),
                    "H2D resident panel chunk in max6_pair_blocks", err_buf, err_cap)) {
                ctx->max6_panel_cache_valid = false;
                drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
                return -5;
            }
        }
        if (profile_ascend) {
            unpack_h2d_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_u0
            ).count();
        }
    }

    const int32_t n_i = static_cast<int32_t>(n);
    const float n_f = static_cast<float>(n);
    const float inv_n = 1.0f / n_f;
    const uint32_t n_logic = (include_xor != 0u) ? 5u : 4u;
    const bool total_y_fin = std::isfinite(total_y);
    const int64_t resident_storage_rows = static_cast<int64_t>(total_resident_rows);
    const bool use_double_buf = use_resident_panel && can_double_buf && tiles.size() > 1u;

    auto enqueue_tile = [&](size_t tile_idx, size_t slot) -> int {
        const SuperTileJob& tj = tiles[tile_idx];
        const uint32_t cur_a2 = tj.cur_a * 2u;
        uint8_t* dev_out_ptr = static_cast<uint8_t*>(ctx->buf_grm_out) + slot * slot_out_bytes;
        uint8_t* host_out_ptr = static_cast<uint8_t*>(ctx->host_grm) + slot * slot_out_bytes;

        aclTensor* t_ba_stack = nullptr;
        aclTensor* t_bb_t = nullptr;
        aclTensor* t_out_stack = make_2d_tensor(
            api, dev_out_ptr, cur_a2, tj.cur_b, ACL_FLOAT, false, cur_a2, tj.cur_b, 0
        );

        if (use_resident_panel) {
            const int64_t off_a =
                static_cast<int64_t>(tj.si) * static_cast<int64_t>(kSuperRows) * 2 * static_cast<int64_t>(n);
            const int64_t off_b =
                static_cast<int64_t>(tj.sj) * static_cast<int64_t>(kSuperRows) * 2 * static_cast<int64_t>(n);
            t_ba_stack = make_2d_tensor(
                api, ctx->buf_panel, cur_a2, n, ACL_FLOAT, false, resident_storage_rows, n, off_a
            );
            t_bb_t = make_2d_tensor(
                api, ctx->buf_panel, tj.cur_b, n, ACL_FLOAT, true, resident_storage_rows, n, off_b
            );
        } else {
            const uint32_t a0 = tj.si * kSuperRows;
            const uint32_t b0 = tj.sj * kSuperRows;
            float* h_ba = static_cast<float*>(ctx->host_panel);
            float* h_bya = h_ba + static_cast<size_t>(tj.cur_a) * static_cast<size_t>(n);
            ascend_unpack_max6_super_tile_f32(bits, row_words, y_f32, n, a0, tj.cur_a, h_ba, h_bya);
            size_t h2d_bytes = static_cast<size_t>(cur_a2) * static_cast<size_t>(n) * sizeof(float);
            int64_t total_tmp_rows = static_cast<int64_t>(cur_a2);
            int64_t off_b = 0;
            if (tj.si != tj.sj) {
                float* h_bb = h_bya + static_cast<size_t>(tj.cur_a) * static_cast<size_t>(n);
                ascend_unpack_max6_super_tile_f32(bits, row_words, y_f32, n, b0, tj.cur_b, h_bb, nullptr);
                h2d_bytes += static_cast<size_t>(tj.cur_b) * static_cast<size_t>(n) * sizeof(float);
                total_tmp_rows += static_cast<int64_t>(tj.cur_b);
                off_b = static_cast<int64_t>(cur_a2) * static_cast<int64_t>(n);
            }
            if (!check_acl(
                    api.rtMemcpyAsync(
                        ctx->buf_panel, h2d_bytes, ctx->host_panel, h2d_bytes,
                        ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream
                    ),
                    "H2D streaming super-tile in max6_pair_blocks", err_buf, err_cap)) {
                if (t_out_stack) api.destroyTensor(t_out_stack);
                drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
                return -5;
            }
            t_ba_stack = make_2d_tensor(
                api, ctx->buf_panel, cur_a2, n, ACL_FLOAT, false, total_tmp_rows, n, 0
            );
            t_bb_t = make_2d_tensor(
                api, ctx->buf_panel, tj.cur_b, n, ACL_FLOAT, true, total_tmp_rows, n, off_b
            );
        }

        if (!t_ba_stack || !t_bb_t || !t_out_stack) {
            if (t_ba_stack) api.destroyTensor(t_ba_stack);
            if (t_bb_t) api.destroyTensor(t_bb_t);
            if (t_out_stack) api.destroyTensor(t_out_stack);
            drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
            write_err(err_buf, err_cap, "Ascend aclCreateTensor failed in max6_pair_blocks");
            return -6;
        }

        bool ok = run_mm_op(
                api, ctx->device_id, ctx->stream, ctx->stream_poisoned, ctx->buf_workspace, ctx->cap_workspace,
                t_ba_stack, t_bb_t, t_out_stack, false, ctx->cube_math_type, err_buf, err_cap)
            && check_acl(
                api.rtMemcpyAsync(
                    host_out_ptr, tj.tile_out_bytes, dev_out_ptr, tj.tile_out_bytes,
                    ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream
                ),
                "D2H super-tile in max6_pair_blocks", err_buf, err_cap);
        if (ok && use_double_buf) {
            ok = check_acl(
                api.rtRecordEvent(ctx->ev_max6_d2h[slot], ctx->stream),
                "record D2H event in max6_pair_blocks", err_buf, err_cap
            );
        }

        api.destroyTensor(t_ba_stack);
        api.destroyTensor(t_bb_t);
        api.destroyTensor(t_out_stack);
        if (!ok) {
            ctx->max6_panel_cache_valid = false;
            if (!ctx->stream_poisoned) {
                drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
            }
            return -7;
        }
        return 0;
    };

    if (!tiles.empty()) {
        const auto t_mm0 = std::chrono::steady_clock::now();
        int rc = enqueue_tile(0u, 0u);
        if (rc != 0) return rc;
        if (profile_ascend) {
            mm_d2h_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_mm0
            ).count();
        }
    }

    for (size_t t = 0u; t < tiles.size(); ++t) {
        const size_t cur_slot = use_double_buf ? (t & 1u) : 0u;
        const size_t next_slot = use_double_buf ? ((t + 1u) & 1u) : 0u;

        const auto t_mm0 = std::chrono::steady_clock::now();
        if (use_double_buf && (t + 1u < tiles.size())) {
            int rc = enqueue_tile(t + 1u, next_slot);
            if (rc != 0) return rc;
        }
        bool synced = use_double_buf
            ? check_acl(
                api.rtSynchronizeEvent(ctx->ev_max6_d2h[cur_slot]),
                "sync D2H event in max6_pair_blocks", err_buf, err_cap)
            : sync_stream_checked(
                api, ctx->stream, ctx->stream_poisoned, "sync max6_pair_blocks", err_buf, err_cap);
        if (!synced) {
            ctx->max6_panel_cache_valid = false;
            if (!ctx->stream_poisoned) {
                drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
            }
            return -7;
        }
        if (profile_ascend) {
            mm_d2h_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_mm0
            ).count();
        }

        const auto t_sc0 = std::chrono::steady_clock::now();
        const SuperTileJob& tj = tiles[t];
        const float* n11_src = reinterpret_cast<const float*>(
            static_cast<const uint8_t*>(ctx->host_grm) + cur_slot * slot_out_bytes
        );
        const float* y11_src = n11_src + tj.tile_elems;
        const uint32_t cur_b = tj.cur_b;
        const size_t pos = tj.pos;
        const size_t n_tile_blks = tj.end - tj.pos;

        const size_t sc_workers = (n_tile_blks >= 16u)
            ? std::min<size_t>(n_tile_blks / 8u, max_pool_threads)
            : 1u;
        ctx->worker_pool.parallel_for(n_tile_blks, sc_workers, [&](size_t off_begin, size_t off_end) {
            for (size_t k = pos + off_begin; k < pos + off_end; ++k) {
                const uint32_t blk_idx = st_blks[k].second;
                const uint32_t bi = block_list[static_cast<size_t>(blk_idx) * 2u + 0u];
                const uint32_t bj = block_list[static_cast<size_t>(blk_idx) * 2u + 1u];
                const uint32_t li0 = (bi & kSuperBlkMask) << 4u;
                const uint32_t lj0 = (bj & kSuperBlkMask) << 4u;
                const uint32_t gi0 = bi << 4u;
                const uint32_t gj0 = bj << 4u;

                if (reduce_mode) {
                    GarfieldBlockSummary summary{};
                    float m1 = -1.0f;
                    float m2 = -1.0f;
                    uint16_t c1 = static_cast<uint16_t>(0xFFFFu);
                    uint16_t scored_cnt = 0u;
                    uint32_t anom = 0u;
                    auto merge_score = [&](uint32_t lr, uint32_t lc, float val, uint16_t& row_mask) {
                        if (std::isfinite(val) && val >= 0.0f) {
                            row_mask |= static_cast<uint16_t>(1u << lc);
                            ++scored_cnt;
                            const uint16_t cell_id = static_cast<uint16_t>((lr << 4u) | lc);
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
                            anom = 1u;
                        }
                    };
                    for (uint32_t lr = 0u; lr < 16u; ++lr) {
                        const uint32_t gi = gi0 + lr;
                        uint16_t row_mask = 0u;
                        if (gi < m_rows) {
                            const uint32_t na = n1[gi];
                            const float ya = y1[gi];
                            const size_t row_off =
                                static_cast<size_t>(li0 + lr) * static_cast<size_t>(cur_b);
                            uint32_t lc = 0u;
#if defined(__aarch64__)
                            for (; lc + 4u <= 16u; lc += 4u) {
                                const uint32_t gj = gj0 + lc;
                                if (gj + 4u <= m_rows && gi < gj) {
                                    const size_t idx = row_off + static_cast<size_t>(lj0 + lc);
                                    float vals[4];
                                    if (ascend_score_max6_pair_f32x4_neon(
                                            na, &n1[gj], ya, &y1[gj],
                                            &n11_src[idx], &y11_src[idx],
                                            n_i, n_f, inv_n, total_y, total_y_fin,
                                            min_cell, n_logic, vals
                                        )) {
                                        merge_score(lr, lc + 0u, vals[0], row_mask);
                                        merge_score(lr, lc + 1u, vals[1], row_mask);
                                        merge_score(lr, lc + 2u, vals[2], row_mask);
                                        merge_score(lr, lc + 3u, vals[3], row_mask);
                                    }
                                } else {
                                    for (uint32_t d = 0u; d < 4u; ++d) {
                                        const uint32_t c = lc + d;
                                        const uint32_t cgj = gj0 + c;
                                        if (cgj >= m_rows || gi >= cgj) continue;
                                        const size_t idx = row_off + static_cast<size_t>(lj0 + c);
                                        const float val = ascend_score_max6_pair_f32(
                                            na, n1[cgj], ya, y1[cgj], n11_src[idx], y11_src[idx],
                                            n_i, n_f, inv_n, total_y, total_y_fin, min_cell, n_logic
                                        );
                                        merge_score(lr, c, val, row_mask);
                                    }
                                }
                            }
#endif
                            for (; lc < 16u; ++lc) {
                                const uint32_t gj = gj0 + lc;
                                if (gj >= m_rows || gi >= gj) {
                                    continue;
                                }
                                const size_t idx = row_off + static_cast<size_t>(lj0 + lc);
                                const float val = ascend_score_max6_pair_f32(
                                    na, n1[gj], ya, y1[gj], n11_src[idx], y11_src[idx],
                                    n_i, n_f, inv_n, total_y, total_y_fin, min_cell, n_logic
                                );
                                merge_score(lr, lc, val, row_mask);
                            }
                        }
                        summary.valid_rows[lr] = row_mask;
                    }
                    summary.max1_score = m1;
                    summary.max2_score = m2;
                    summary.max1_cell = c1;
                    summary.scored_count = scored_cnt;
                    summary.anomaly = anom;
                    out_summaries[blk_idx] = summary;
                } else {
                    float* dst_blk = out_scores_f32 + static_cast<size_t>(blk_idx) * 256u;
                    for (uint32_t lr = 0u; lr < 16u; ++lr) {
                        const uint32_t gi = gi0 + lr;
                        float* dst_row = dst_blk + static_cast<size_t>(lr) * 16u;
                        if (gi >= m_rows) {
                            for (uint32_t lc = 0u; lc < 16u; ++lc) {
                                dst_row[lc] = -1.0f;
                            }
                            continue;
                        }
                        const uint32_t na = n1[gi];
                        const float ya = y1[gi];
                        const size_t row_off =
                            static_cast<size_t>(li0 + lr) * static_cast<size_t>(cur_b);
                        uint32_t lc = 0u;
#if defined(__aarch64__)
                        for (; lc + 4u <= 16u; lc += 4u) {
                            const uint32_t gj = gj0 + lc;
                            if (gj + 4u <= m_rows && gi < gj) {
                                const size_t idx = row_off + static_cast<size_t>(lj0 + lc);
                                if (!ascend_score_max6_pair_f32x4_neon(
                                        na, &n1[gj], ya, &y1[gj],
                                        &n11_src[idx], &y11_src[idx],
                                        n_i, n_f, inv_n, total_y, total_y_fin,
                                        min_cell, n_logic, &dst_row[lc]
                                    )) {
                                    dst_row[lc + 0u] = -1.0f;
                                    dst_row[lc + 1u] = -1.0f;
                                    dst_row[lc + 2u] = -1.0f;
                                    dst_row[lc + 3u] = -1.0f;
                                }
                            } else {
                                for (uint32_t d = 0u; d < 4u; ++d) {
                                    const uint32_t c = lc + d;
                                    const uint32_t cgj = gj0 + c;
                                    if (cgj >= m_rows || gi >= cgj) {
                                        dst_row[c] = -1.0f;
                                        continue;
                                    }
                                    const size_t idx = row_off + static_cast<size_t>(lj0 + c);
                                    dst_row[c] = ascend_score_max6_pair_f32(
                                        na, n1[cgj], ya, y1[cgj], n11_src[idx], y11_src[idx],
                                        n_i, n_f, inv_n, total_y, total_y_fin, min_cell, n_logic
                                    );
                                }
                            }
                        }
#endif
                        for (; lc < 16u; ++lc) {
                            const uint32_t gj = gj0 + lc;
                            if (gj >= m_rows || gi >= gj) {
                                dst_row[lc] = -1.0f;
                                continue;
                            }
                            const size_t idx = row_off + static_cast<size_t>(lj0 + lc);
                            dst_row[lc] = ascend_score_max6_pair_f32(
                                na, n1[gj], ya, y1[gj], n11_src[idx], y11_src[idx],
                                n_i, n_f, inv_n, total_y, total_y_fin, min_cell, n_logic
                            );
                        }
                    }
                }
            }
        });
        if (profile_ascend) {
            score_reduce_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_sc0
            ).count();
        }

        if (!use_double_buf && (t + 1u < tiles.size())) {
            const auto t_mm1 = std::chrono::steady_clock::now();
            int rc = enqueue_tile(t + 1u, 0u);
            if (rc != 0) return rc;
            if (profile_ascend) {
                mm_d2h_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_mm1
                ).count();
            }
        }
    }

    if (use_resident_panel) {
        ctx->max6_panel_cache_valid = true;
        ctx->max6_panel_cache_bits_ptr = bits;
        ctx->max6_panel_cache_y_ptr = y_f32;
        ctx->max6_panel_cache_m_rows = m_rows;
        ctx->max6_panel_cache_row_words = row_words;
        ctx->max6_panel_cache_n = n;
        ctx->max6_panel_cache_super_rows = kSuperRows;
        ctx->max6_panel_cache_fingerprint = panel_fp;
        ctx->max6_panel_cache_cap_panel = ctx->cap_panel;
    }

    if (profile_ascend) {
        const double total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_fn_start
        ).count();
        emit_ascend_notice(
            0,
            "[MAX6-ASCEND-REDUCE] mode=%s resident=%d cache_hit=%d double_buf=%d m=%u n=%u blocks=%u super_tiles=%zu total=%.2fms (unpack_h2d=%.2fms mm_d2h=%.2fms score_reduce=%.2fms)",
            reduce_mode ? "reduce" : "refine",
            use_resident_panel ? 1 : 0,
            panel_cache_hit ? 1 : 0,
            use_double_buf ? 1 : 0,
            m_rows,
            n,
            num_blocks,
            tiles.size(),
            total_ms,
            unpack_h2d_ms,
            mm_d2h_ms,
            score_reduce_ms
        );
    }
    return 0;
}

int jx_ascend_bed2bit_max6_pair_blocks_f32(
    JxAscendBed2BitCtx* ctx,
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
    return ascend_max6_pair_blocks_impl(
        ctx, bits, n1, y1, m_rows, row_words, y_f32, n, total_y, min_cell, include_xor,
        block_list, num_blocks, false, out_scores_f32, out_scores_len, nullptr, 0u, err_buf, err_cap
    );
}

int jx_ascend_bed2bit_max6_pair_blocks_reduce_f32(
    JxAscendBed2BitCtx* ctx,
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
    void* out_summaries,
    size_t out_summaries_len,
    char* err_buf,
    size_t err_cap
) {
    return ascend_max6_pair_blocks_impl(
        ctx, bits, n1, y1, m_rows, row_words, y_f32, n, total_y, min_cell, include_xor,
        block_list, num_blocks, true, nullptr, 0u,
        static_cast<GarfieldBlockSummary*>(out_summaries), out_summaries_len, err_buf, err_cap
    );
}

} // extern "C"

namespace {

inline bool ascend_grm_int_profile_enabled() {
    static const bool enabled = []() {
        const char* raw = std::getenv("JX_GARFIELD_STAGE_PROFILE");
        if (!raw || raw[0] == '\0') return false;
        return (raw[0] == '1' || raw[0] == 't' || raw[0] == 'T' || raw[0] == 'y' || raw[0] == 'Y');
    }();
    return enabled;
}

inline size_t ascend_grm_int_max_threads() {
    const size_t hw = std::max<size_t>(1u, static_cast<size_t>(std::thread::hardware_concurrency()));
    return std::min<size_t>(hw, 16u);
}

template <typename Fn>
void ascend_pool_parallel_for(AscendWorkerPool& pool, size_t count, size_t min_per_thread, Fn&& fn) {
    if (count == 0u) return;
    const size_t max_threads = ascend_grm_int_max_threads();
    const size_t n_threads = std::min<size_t>(max_threads, (count + min_per_thread - 1u) / min_per_thread);
    if (n_threads <= 1u) {
        fn(static_cast<size_t>(0u), count);
        return;
    }
    pool.parallel_for(count, n_threads, std::forward<Fn>(fn));
}

inline uint8_t ascend_grm_int_fwl_score_host(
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
    *out_chisq = std::nan("");
    if (!std::isfinite(a00) || !std::isfinite(a11) || !std::isfinite(a01) ||
        !std::isfinite(b0) || !std::isfinite(b1) || !std::isfinite(t0) || !std::isfinite(t1) ||
        !std::isfinite(q) || !std::isfinite(c) || !std::isfinite(interaction_reference) ||
        !std::isfinite(score_scale) || score_scale <= 0.0) {
        return 3u;
    }
    const double metric_scale = std::fmax(a00, a11);
    if (!(a00 > 0.0 && a11 > 0.0 && std::isfinite(metric_scale) && metric_scale > 0.0)) {
        return 1u;
    }
    const double d0 = a00 / metric_scale;
    const double d1 = a11 / metric_scale;
    const double off = a01 / metric_scale;
    const double relative_det = d0 * d1 - off * off;
    if (!(std::isfinite(relative_det) && relative_det > GRM_INT_DENOMINATOR_EPS * d0 * d1)) {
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
    const double denominator_scale = std::fmax(
        std::fmax(std::fabs(q), std::fabs(t0 * beta_h0)),
        std::fmax(std::fabs(t1 * beta_h1), std::fabs(interaction_reference))
    );
    if (!std::isfinite(beta_y0) || !std::isfinite(beta_y1) ||
        !std::isfinite(beta_h0) || !std::isfinite(beta_h1) ||
        !std::isfinite(numerator) || !std::isfinite(denominator)) {
        return 3u;
    }
    if (!(std::isfinite(denominator_scale) && denominator_scale > 0.0 &&
          denominator > GRM_INT_DENOMINATOR_EPS * denominator_scale)) {
        return 2u;
    }
    const double chisq = score_scale * numerator * numerator / denominator;
    if (std::isfinite(chisq) && chisq >= 0.0) {
        *out_chisq = chisq;
        return 0u;
    }
    return 3u;
}

struct JxAscendGrmIntDenseCtx {
    int32_t device_id = 0;
    aclrtContext acl_ctx = nullptr;
    aclrtStream stream = nullptr;
    bool stream_poisoned = false;
    std::mutex mu;

    uint32_t n = 0;
    uint32_t words = 0;
    uint64_t last_mask = ~0ull;
    uint32_t slice_bits = 12;
    uint32_t n_slices = 5;
    uint32_t p_cols = 0;
    uint32_t sub_batch_cap = 512;
    double inv_two_b = 0.0;

    double ones_z_ones = 0.0;
    double py_sum = 0.0;
    double d_tot = 0.0;

    std::vector<double> p_c;
    std::vector<double> py;
    std::vector<double> metric_diag;
    std::vector<double> z_ones;
    std::vector<double> col_scale0;

    // Device HBM buffers for exact bit-limited FP32 Ozaki X @ P_all.
    void* d_p_all = nullptr;
    size_t cap_p_all = 0;
    void* d_x = nullptr;
    size_t cap_x = 0;
    void* d_y = nullptr;
    size_t cap_y = 0;
    void* d_ws = nullptr;
    size_t cap_ws = 0;

    // Pinned host staging buffers for DMA H2D / D2H.
    void* h_x = nullptr;
    void* h_y = nullptr;

    // Reusable host scratch vectors across score_batch calls.
    AscendWorkerPool worker_pool;
    std::vector<uint32_t> support;
    std::vector<uint8_t> flipped;
    std::vector<double> b_ep;
    std::vector<double> d_ep;
    std::vector<double> a_diag;
    std::vector<double> z_sum;
    std::vector<double> z_ep;

    // Profile accumulators.
    uint64_t prof_batches = 0;
    uint64_t prof_endpoints = 0;
    uint64_t prof_pairs = 0;
    double prof_prep_s = 0.0;
    double prof_x_pc_s = 0.0;
    double prof_z_merge_s = 0.0;
    double prof_q_pairs_s = 0.0;
    double prof_total_s = 0.0;
};

} // namespace

extern "C" {

void* jx_ascend_bed2bit_grm_int_create(
    JxAscendBed2BitCtx* ctx,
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
        write_err(err_buf, err_cap, "invalid arguments to jx_ascend_bed2bit_grm_int_create");
        return nullptr;
    }
    const AscendApi& api = load_ascend_api();
    if (!api.available) {
        write_err(err_buf, err_cap, api.load_error.empty() ? "Ascend CANN API unavailable" : api.load_error);
        return nullptr;
    }
    if (!check_acl(api.rtSetCurrentContext(ctx->acl_ctx), "aclrtSetCurrentContext grm_int_create", err_buf, err_cap)) {
        return nullptr;
    }

    const uint32_t max_k = std::max<uint32_t>(1u, n / 2u);
    uint32_t b = 14u;
    while (b > 8u && (static_cast<uint64_t>(max_k) << (b - 1u)) > (1ull << 23u)) {
        --b;
    }
    const uint32_t n_slices = (56u + b - 1u) / b;
    const uint32_t p_cols = n * n_slices;
    const size_t p_bytes = static_cast<size_t>(n) * static_cast<size_t>(p_cols) * sizeof(float);
    const size_t row_y_bytes = std::max<size_t>(static_cast<size_t>(p_cols) * sizeof(float), 1u);
    uint32_t sub_cap = static_cast<uint32_t>((128ull * 1024ull * 1024ull) / row_y_bytes);
    sub_cap = std::max<uint32_t>(64u, std::min<uint32_t>(sub_cap, 2048u));
    const size_t x_bytes = static_cast<size_t>(sub_cap) * static_cast<size_t>(n) * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(sub_cap) * static_cast<size_t>(p_cols) * sizeof(float);

    auto* g = new JxAscendGrmIntDenseCtx();
    g->device_id = ctx->device_id;
    g->acl_ctx = ctx->acl_ctx;
    g->n = n;
    g->words = (n + 63u) / 64u;
    g->last_mask = (n % 64u == 0u) ? ~0ull : ((1ull << (n % 64u)) - 1ull);
    g->slice_bits = b;
    g->n_slices = n_slices;
    g->p_cols = p_cols;
    g->sub_batch_cap = sub_cap;
    g->inv_two_b = std::ldexp(1.0, -static_cast<int>(b));
    g->ones_z_ones = ones_z_ones;
    g->py_sum = py_sum;
    g->d_tot = d_tot;

    auto cleanup_fail = [&]() -> void* {
        if (g->stream) api.rtDestroyStream(g->stream);
        if (g->d_p_all) api.rtFree(g->d_p_all);
        if (g->d_x) api.rtFree(g->d_x);
        if (g->d_y) api.rtFree(g->d_y);
        if (g->d_ws) api.rtFree(g->d_ws);
        if (g->h_x) api.rtFreeHost(g->h_x);
        if (g->h_y) api.rtFreeHost(g->h_y);
        delete g;
        return nullptr;
    };

    if (!check_acl(api.rtCreateStream(&g->stream), "aclrtCreateStream grm_int", err_buf, err_cap)) {
        return cleanup_fail();
    }
    if (!ensure_device_buffer(api, g->device_id, g->d_p_all, g->cap_p_all, p_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, g->device_id, g->d_x, g->cap_x, x_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, g->device_id, g->d_y, g->cap_y, y_bytes, err_buf, err_cap)) {
        return cleanup_fail();
    }
    if (!check_acl(api.rtMallocHost(&g->h_x, std::max<size_t>(x_bytes, 64u)), "aclrtMallocHost grm_int h_x", err_buf, err_cap) ||
        !check_acl(api.rtMallocHost(&g->h_y, std::max<size_t>(y_bytes, 64u)), "aclrtMallocHost grm_int h_y", err_buf, err_cap)) {
        return cleanup_fail();
    }

    const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);
    g->p_c.assign(p_c, p_c + nn);
    g->py.assign(projected_y, projected_y + n);
    g->metric_diag.assign(metric_diag, metric_diag + n);
    g->z_ones.assign(z_ones, z_ones + n);
    g->col_scale0.assign(n, 0.0);

    // Slice P_C column-by-column into n_slices exact b-bit integer FP32 slices, then upload to HBM.
    g->worker_pool.ensure_started(ascend_grm_int_max_threads());
    std::vector<float> host_p_all(static_cast<size_t>(n) * static_cast<size_t>(p_cols), 0.0f);
    const double inv_2b = g->inv_two_b;
    const int b_int = static_cast<int>(b);
    ascend_pool_parallel_for(g->worker_pool, static_cast<size_t>(n), 64u, [&](size_t j_begin, size_t j_end) {
        for (size_t j_sz = j_begin; j_sz < j_end; ++j_sz) {
            const uint32_t j = static_cast<uint32_t>(j_sz);
            double max_abs = 0.0;
            for (uint32_t i = 0u; i < n; ++i) {
                const double a = std::fabs(p_c[static_cast<size_t>(i) * n + j]);
                if (a > max_abs) max_abs = a;
            }
            if (!std::isfinite(max_abs) || max_abs == 0.0) {
                g->col_scale0[j] = 0.0;
                continue;
            }
            const int exp_j = std::ilogb(max_abs);
            const double scale0 = std::ldexp(1.0, exp_j - b_int + 2);
            g->col_scale0[j] = scale0;
            for (uint32_t i = 0u; i < n; ++i) {
                double r = p_c[static_cast<size_t>(i) * n + j];
                double scale = scale0;
                const size_t row_base = static_cast<size_t>(i) * p_cols + j;
                for (uint32_t s = 0u; s < n_slices; ++s) {
                    const double q = std::nearbyint(r / scale);
                    host_p_all[row_base + static_cast<size_t>(s) * n] = static_cast<float>(q);
                    r -= q * scale;
                    scale *= inv_2b;
                }
            }
        }
    });

    if (!check_acl(
            api.rtMemcpy(g->d_p_all, p_bytes, host_p_all.data(), p_bytes, ACL_MEMCPY_HOST_TO_DEVICE),
            "H2D P_all in grm_int_create", err_buf, err_cap)) {
        return cleanup_fail();
    }
    return g;
}

void jx_ascend_bed2bit_grm_int_destroy(void* raw) {
    if (!raw) return;
    auto* g = static_cast<JxAscendGrmIntDenseCtx*>(raw);
    const AscendApi& api = load_ascend_api();
    if (ascend_grm_int_profile_enabled() && g->prof_batches > 0u) {
        emit_ascend_notice(
            0,
            "[GRM-INT-ASCEND] n=%u mode=ozaki_f32 slices=%u b=%u batches=%llu endpoints=%llu pairs=%llu total=%.3fs (prep=%.3fs x_pc=%.3fs z_merge=%.3fs q_pairs=%.3fs)",
            g->n,
            g->n_slices,
            g->slice_bits,
            static_cast<unsigned long long>(g->prof_batches),
            static_cast<unsigned long long>(g->prof_endpoints),
            static_cast<unsigned long long>(g->prof_pairs),
            g->prof_total_s,
            g->prof_prep_s,
            g->prof_x_pc_s,
            g->prof_z_merge_s,
            g->prof_q_pairs_s
        );
    }
    if (api.available && api.rtSetCurrentContext(g->acl_ctx) == ACL_SUCCESS) {
        bool stream_ok = true;
        if (g->stream) {
            stream_ok = (api.rtSynchronizeStream(g->stream) == ACL_SUCCESS);
        }
        if (stream_ok && !g->stream_poisoned) {
            if (g->stream) api.rtDestroyStream(g->stream);
            if (g->d_p_all) api.rtFree(g->d_p_all);
            if (g->d_x) api.rtFree(g->d_x);
            if (g->d_y) api.rtFree(g->d_y);
            if (g->d_ws) api.rtFree(g->d_ws);
            if (g->h_x) api.rtFreeHost(g->h_x);
            if (g->h_y) api.rtFreeHost(g->h_y);
        }
    }
    delete g;
}

int jx_ascend_bed2bit_grm_int_score_batch(
    void* raw,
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
    if (!raw || (!ep_bits && ep_count > 0u) || (!pairs_ij && n_pairs > 0u) ||
        (!out_chisq && n_pairs > 0u) || (!out_status && n_pairs > 0u)) {
        write_err(err_buf, err_cap, "invalid arguments to jx_ascend_bed2bit_grm_int_score_batch");
        return -1;
    }
    if (n_pairs == 0u) return 0;

    auto* g = static_cast<JxAscendGrmIntDenseCtx*>(raw);
    const AscendApi& api = load_ascend_api();
    if (!api.available) {
        write_err(err_buf, err_cap, "Ascend CANN API unavailable");
        return -2;
    }
    std::lock_guard<std::mutex> lock(g->mu);
    if (g->stream_poisoned) {
        write_err(err_buf, err_cap, "Ascend grm_int stream is poisoned");
        return -3;
    }
    if (!check_acl(api.rtSetCurrentContext(g->acl_ctx), "aclrtSetCurrentContext grm_int_score_batch", err_buf, err_cap)) {
        return -2;
    }

    const bool prof = ascend_grm_int_profile_enabled();
    const auto t_total0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    const uint32_t n = g->n;
    const uint32_t words = g->words;
    const uint64_t last_mask = g->last_mask;
    const uint32_t n_slices = g->n_slices;
    const uint32_t p_cols = g->p_cols;
    const double inv_2b = g->inv_two_b;
    const uint32_t half_n = n / 2u;

    g->support.resize(ep_count);
    g->flipped.resize(ep_count);
    g->b_ep.resize(ep_count);
    g->d_ep.resize(ep_count);
    g->a_diag.resize(ep_count);
    g->z_sum.resize(ep_count);
    g->z_ep.resize(static_cast<size_t>(ep_count) * static_cast<size_t>(n));

    float* h_x_ptr = static_cast<float*>(g->h_x);
    const float* h_y_ptr = static_cast<const float*>(g->h_y);
    const double* py_ptr = g->py.data();
    const double* mdiag_ptr = g->metric_diag.data();
    const double* z_ones_ptr = g->z_ones.data();
    const double* col_scale0_ptr = g->col_scale0.data();
    const double* pc_ptr = g->p_c.data();

    aclTensor* ten_p = make_2d_tensor(
        api, g->d_p_all, static_cast<int64_t>(n), static_cast<int64_t>(p_cols),
        ACL_FLOAT, false, static_cast<int64_t>(n), static_cast<int64_t>(p_cols), 0
    );
    if (!ten_p) {
        write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for grm_int P_all");
        return -4;
    }

    for (uint32_t e0 = 0u; e0 < ep_count; e0 += g->sub_batch_cap) {
        const uint32_t cur_e = std::min(g->sub_batch_cap, ep_count - e0);
        const auto t_p0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        // 1. Parallel endpoint prep & X_eff unpack into pinned h_x.
        ascend_pool_parallel_for(g->worker_pool, static_cast<size_t>(cur_e), 32u, [&](size_t le_begin, size_t le_end) {
            for (size_t le_sz = le_begin; le_sz < le_end; ++le_sz) {
                const uint32_t le = static_cast<uint32_t>(le_sz);
                const uint32_t e = e0 + le;
                const uint64_t* row_bits = ep_bits + static_cast<size_t>(e) * words;
                uint32_t sup = 0u;
                double bv = 0.0;
                double dv = 0.0;
                for (uint32_t w = 0u; w < words; ++w) {
                    uint64_t bits = row_bits[w];
                    if (w + 1u == words) bits &= last_mask;
                    sup += static_cast<uint32_t>(__builtin_popcountll(bits));
                    const uint32_t base = w << 6u;
                    while (bits != 0ull) {
                        const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
                        const uint32_t idx = base + bit;
                        bv += py_ptr[idx];
                        dv += mdiag_ptr[idx];
                        bits &= bits - 1ull;
                    }
                }
                const uint8_t fl = (sup > half_n) ? 1u : 0u;
                g->support[e] = sup;
                g->flipped[e] = fl;
                g->b_ep[e] = bv;
                g->d_ep[e] = dv;

                float* x_row = h_x_ptr + static_cast<size_t>(le) * n;
                const float one_val = (fl != 0u) ? 0.0f : 1.0f;
                const float zero_val = (fl != 0u) ? 1.0f : 0.0f;
                for (uint32_t w = 0u; w < words; ++w) {
                    uint64_t bits = row_bits[w];
                    if (w + 1u == words) bits &= last_mask;
                    const uint32_t base = w << 6u;
                    const uint32_t lim = std::min<uint32_t>(64u, n - base);
                    for (uint32_t k = 0u; k < lim; ++k) {
                        x_row[base + k] = ((bits >> k) & 1ull) ? one_val : zero_val;
                    }
                }
            }
        });

        const auto t_g0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (prof) g->prof_prep_s += std::chrono::duration<double>(t_g0 - t_p0).count();

        // 2. H2D X_eff -> exact FP32 Cube aclnnMm (CUBE_MATH_KEEP_DTYPE) -> D2H Y_all.
        const size_t cur_x_bytes = static_cast<size_t>(cur_e) * static_cast<size_t>(n) * sizeof(float);
        const size_t cur_y_bytes = static_cast<size_t>(cur_e) * static_cast<size_t>(p_cols) * sizeof(float);
        if (!check_acl(
                api.rtMemcpyAsync(g->d_x, cur_x_bytes, g->h_x, cur_x_bytes, ACL_MEMCPY_HOST_TO_DEVICE, g->stream),
                "H2D X_eff in grm_int", err_buf, err_cap)) {
            api.destroyTensor(ten_p);
            return -5;
        }
        aclTensor* ten_x = make_2d_tensor(
            api, g->d_x, static_cast<int64_t>(cur_e), static_cast<int64_t>(n),
            ACL_FLOAT, false, static_cast<int64_t>(cur_e), static_cast<int64_t>(n), 0
        );
        aclTensor* ten_y = make_2d_tensor(
            api, g->d_y, static_cast<int64_t>(cur_e), static_cast<int64_t>(p_cols),
            ACL_FLOAT, false, static_cast<int64_t>(cur_e), static_cast<int64_t>(p_cols), 0
        );
        if (!ten_x || !ten_y) {
            if (ten_x) api.destroyTensor(ten_x);
            if (ten_y) api.destroyTensor(ten_y);
            api.destroyTensor(ten_p);
            drain_enqueued_on_error(api, g->stream, g->stream_poisoned);
            write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for grm_int X/Y");
            return -4;
        }
        const bool mm_ok = run_mm_op(
            api, g->device_id, g->stream, g->stream_poisoned,
            g->d_ws, g->cap_ws,
            ten_x, ten_p, ten_y,
            false, CUBE_MATH_KEEP_DTYPE, err_buf, err_cap
        );
        api.destroyTensor(ten_x);
        api.destroyTensor(ten_y);
        if (!mm_ok) {
            api.destroyTensor(ten_p);
            drain_enqueued_on_error(api, g->stream, g->stream_poisoned);
            return -6;
        }
        if (!check_acl(
                api.rtMemcpyAsync(g->h_y, cur_y_bytes, g->d_y, cur_y_bytes, ACL_MEMCPY_DEVICE_TO_HOST, g->stream),
                "D2H Y_all in grm_int", err_buf, err_cap)) {
            api.destroyTensor(ten_p);
            drain_enqueued_on_error(api, g->stream, g->stream_poisoned);
            return -7;
        }
        if (!sync_stream_checked(api, g->stream, g->stream_poisoned, "sync grm_int sub-batch", err_buf, err_cap)) {
            api.destroyTensor(ten_p);
            return -7;
        }

        const auto t_m0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (prof) g->prof_x_pc_s += std::chrono::duration<double>(t_m0 - t_g0).count();

        // 3. Parallel exact FP64 Horner reconstruction of Z[e, :], z_sum[e], and a_diag[e] = x_e' Z[e].
        ascend_pool_parallel_for(g->worker_pool, static_cast<size_t>(cur_e), 32u, [&](size_t le_begin, size_t le_end) {
            for (size_t le_sz = le_begin; le_sz < le_end; ++le_sz) {
                const uint32_t le = static_cast<uint32_t>(le_sz);
                const uint32_t e = e0 + le;
                const float* y_row = h_y_ptr + static_cast<size_t>(le) * p_cols;
                double* z_row = g->z_ep.data() + static_cast<size_t>(e) * n;
                const bool fl = (g->flipped[e] != 0u);
                double z_sum_acc = 0.0;
                for (uint32_t j = 0u; j < n; ++j) {
                    double acc = static_cast<double>(y_row[static_cast<size_t>(n_slices - 1u) * n + j]);
                    for (int s = static_cast<int>(n_slices) - 2; s >= 0; --s) {
                        acc = acc * inv_2b + static_cast<double>(y_row[static_cast<size_t>(s) * n + j]);
                    }
                    double zv = acc * col_scale0_ptr[j];
                    if (fl) zv = z_ones_ptr[j] - zv;
                    z_row[j] = zv;
                    z_sum_acc += zv;
                }
                g->z_sum[e] = z_sum_acc;
                const uint64_t* row_bits = ep_bits + static_cast<size_t>(e) * words;
                double a_acc = 0.0;
                for (uint32_t w = 0u; w < words; ++w) {
                    uint64_t bits = row_bits[w];
                    if (w + 1u == words) bits &= last_mask;
                    const uint32_t base = w << 6u;
                    while (bits != 0ull) {
                        const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
                        a_acc += z_row[base + bit];
                        bits &= bits - 1ull;
                    }
                }
                g->a_diag[e] = a_acc;
            }
        });

        if (prof) {
            const auto t_m1 = std::chrono::steady_clock::now();
            g->prof_z_merge_s += std::chrono::duration<double>(t_m1 - t_m0).count();
        }
    }
    api.destroyTensor(ten_p);

    // 4. Parallel exact FP64 4-cell min-cell q_cell + centered interaction FWL scoring.
    const auto t_q0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const double ones_z_ones = g->ones_z_ones;
    const double py_sum = g->py_sum;
    const double d_tot = g->d_tot;
    const double inv_n = 1.0 / static_cast<double>(n);
    ascend_pool_parallel_for(g->worker_pool, static_cast<size_t>(n_pairs), 128u, [&](size_t p_begin, size_t p_end) {
        std::vector<uint32_t> active_idx;
        active_idx.reserve(n / 4u + 1u);

        auto sum_over_bits = [&](const uint64_t* rbits, const double* vec, double vec_sum, uint32_t sup) -> double {
            if (sup <= half_n) {
                double acc = 0.0;
                for (uint32_t w = 0u; w < words; ++w) {
                    uint64_t sel = rbits[w];
                    if (w + 1u == words) sel &= last_mask;
                    const uint32_t base = w << 6u;
                    while (sel != 0ull) {
                        acc += vec[base + static_cast<uint32_t>(__builtin_ctzll(sel))];
                        sel &= sel - 1ull;
                    }
                }
                return acc;
            } else {
                double comp = 0.0;
                for (uint32_t w = 0u; w < words; ++w) {
                    uint64_t sel = ~rbits[w];
                    if (w + 1u == words) sel &= last_mask;
                    const uint32_t base = w << 6u;
                    while (sel != 0ull) {
                        comp += vec[base + static_cast<uint32_t>(__builtin_ctzll(sel))];
                        sel &= sel - 1ull;
                    }
                }
                return vec_sum - comp;
            }
        };

        for (size_t p_sz = p_begin; p_sz < p_end; ++p_sz) {
            const uint32_t p = static_cast<uint32_t>(p_sz);
            const uint32_t ei = pairs_ij[static_cast<size_t>(p) * 2u + 0u];
            const uint32_t ej = pairs_ij[static_cast<size_t>(p) * 2u + 1u];
            if (ei >= ep_count || ej >= ep_count) {
                out_chisq[p] = std::nan("");
                out_status[p] = 3u;
                continue;
            }
            const uint64_t* bits_i = ep_bits + static_cast<size_t>(ei) * words;
            const uint64_t* bits_j = ep_bits + static_cast<size_t>(ej) * words;
            const double* zi = g->z_ep.data() + static_cast<size_t>(ei) * n;
            const double* zj = g->z_ep.data() + static_cast<size_t>(ej) * n;
            const uint32_t s0 = g->support[ei];
            const uint32_t s1 = g->support[ej];
            const double m0 = static_cast<double>(s0) * inv_n;
            const double m1 = static_cast<double>(s1) * inv_n;
            const double a00 = g->a_diag[ei];
            const double a11 = g->a_diag[ej];
            const double b0 = g->b_ep[ei];
            const double b1 = g->b_ep[ej];
            const double d0 = g->d_ep[ei];
            const double d1 = g->d_ep[ej];
            const double z_sum_0 = g->z_sum[ei];
            const double z_sum_1 = g->z_sum[ej];

            uint32_t n11 = 0u;
            for (uint32_t w = 0u; w < words; ++w) {
                uint64_t inter = bits_i[w] & bits_j[w];
                if (w + 1u == words) inter &= last_mask;
                n11 += static_cast<uint32_t>(__builtin_popcountll(inter));
            }
            const uint32_t counts[4] = { n + n11 - s0 - s1, s1 - n11, s0 - n11, n11 };
            uint32_t chosen = 0u;
            for (uint32_t c_idx = 1u; c_idx < 4u; ++c_idx) {
                if (counts[c_idx] < counts[chosen]) chosen = c_idx;
            }

            active_idx.clear();
            for (uint32_t w = 0u; w < words; ++w) {
                const uint64_t bl = bits_i[w];
                const uint64_t br = bits_j[w];
                uint64_t sel = 0ull;
                if (chosen == 0u) sel = ~(bl | br);
                else if (chosen == 1u) sel = (~bl) & br;
                else if (chosen == 2u) sel = bl & (~br);
                else sel = bl & br;
                if (w + 1u == words) sel &= last_mask;
                const uint32_t base = w << 6u;
                while (sel != 0ull) {
                    active_idx.push_back(base + static_cast<uint32_t>(__builtin_ctzll(sel)));
                    sel &= sel - 1ull;
                }
            }

            const size_t k_cnt = active_idx.size();
            double q_diag = 0.0;
            double q_upper = 0.0;
            for (size_t a = 0u; a < k_cnt; ++a) {
                const uint32_t r = active_idx[a];
                const double* pc_row = pc_ptr + static_cast<size_t>(r) * n;
                q_diag += pc_row[r];
                size_t b_i = a + 1u;
                double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
                for (; b_i + 3u < k_cnt; b_i += 4u) {
                    a0 += pc_row[active_idx[b_i + 0u]];
                    a1 += pc_row[active_idx[b_i + 1u]];
                    a2 += pc_row[active_idx[b_i + 2u]];
                    a3 += pc_row[active_idx[b_i + 3u]];
                }
                double row_upper = (a0 + a1) + (a2 + a3);
                for (; b_i < k_cnt; ++b_i) {
                    row_upper += pc_row[active_idx[b_i]];
                }
                q_upper += row_upper;
            }
            const double q_cell = q_diag + 2.0 * q_upper;

            const double a01_lr = sum_over_bits(bits_i, zj, z_sum_1, s0);
            const double a01_rl = sum_over_bits(bits_j, zi, z_sum_0, s1);
            const double a01 = 0.5 * (a01_lr + a01_rl);

            double u0 = 0.0, u1 = 0.0, w11_z_ones = 0.0, c11 = 0.0, d11 = 0.0;
            if (chosen == 3u) {
                for (uint32_t s : active_idx) {
                    u0 += zi[s];
                    u1 += zj[s];
                    w11_z_ones += z_ones_ptr[s];
                    c11 += py_ptr[s];
                    d11 += mdiag_ptr[s];
                }
            } else {
                for (uint32_t w = 0u; w < words; ++w) {
                    uint64_t sel = bits_i[w] & bits_j[w];
                    if (w + 1u == words) sel &= last_mask;
                    const uint32_t base = w << 6u;
                    while (sel != 0ull) {
                        const uint32_t s = base + static_cast<uint32_t>(__builtin_ctzll(sel));
                        u0 += zi[s];
                        u1 += zj[s];
                        w11_z_ones += z_ones_ptr[s];
                        c11 += py_ptr[s];
                        d11 += mdiag_ptr[s];
                        sel &= sel - 1ull;
                    }
                }
            }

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

            double chisq = std::nan("");
            const uint8_t st = ascend_grm_int_fwl_score_host(
                a00, a11, a01, b0, b1, t0, t1, q, c,
                interaction_reference, score_scale, &chisq
            );
            out_chisq[p] = chisq;
            out_status[p] = st;
        }
    });

    if (prof) {
        const auto t_end = std::chrono::steady_clock::now();
        g->prof_q_pairs_s += std::chrono::duration<double>(t_end - t_q0).count();
        g->prof_total_s += std::chrono::duration<double>(t_end - t_total0).count();
        g->prof_batches += 1u;
        g->prof_endpoints += static_cast<uint64_t>(ep_count);
        g->prof_pairs += static_cast<uint64_t>(n_pairs);
    }
    return 0;
}

typedef int (*JxAscendPcgProgressCallback)(void* user_data, uint32_t iters_now, double max_rel_res, uint32_t all_done);

int jx_ascend_bed2bit_pcg_resident_batch(
    JxAscendBed2BitCtx* ctx,
    const JxAscendPackedMatrix* mat,
    const uint8_t* mask_rm,
    const float* b_rm,
    const float* lambdas,
    const uint32_t* n_train_arr,
    uint32_t k,
    uint32_t max_iter,
    double tol,
    double tiny,
    uint32_t step_iters,
    JxAscendPcgProgressCallback progress_cb,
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
        write_err(err_buf, err_cap, "invalid arguments to ascend pcg_resident_batch");
        return -1;
    }
    const AscendApi& api = load_ascend_api();
    if (!api.has_pcg_ops) {
        write_err(err_buf, err_cap, "Ascend aclnnAdd/aclnnMul/aclnnReduceSum unavailable for resident PCG");
        return -2;
    }
    std::lock_guard<std::mutex> lock(ctx->staging_mu);
    if (!bind_ctx(api, ctx, err_buf, err_cap)) return -2;
    if (!check_stream_usable(ctx->stream_poisoned, "pcg_resident_batch", err_buf, err_cap)) return -2;

    const bool use_fused = (
        mat->buf_dense_f32 == nullptr &&
        mat->d_packed != nullptr &&
        mat->d_luts != nullptr &&
        should_use_ascend_fused_ztz(api, mat->n, k)
    );
    bool use_tiled_fused = (
        use_fused &&
        api.has_ztz_tiled_kernels &&
        mat->d_row_idx == nullptr
    );
    const bool use_dense = (mat->buf_dense_f32 != nullptr);
    const bool use_hbm_unpack = (
        !use_fused && !use_dense &&
        mat->d_packed != nullptr &&
        mat->d_luts != nullptr &&
        api.has_unpack_kernel
    );
    const bool use_hbm_unpack_fp16 = (
        use_hbm_unpack &&
        parse_ascend_pcg_fp16_env() &&
        api.has_unpack_f16_kernel &&
        api.has_cast
    );
    const bool use_tiled_fused_refine_req = (
        use_hbm_unpack_fp16 &&
        !use_tiled_fused &&
        parse_ascend_pcg_fused_refine_env() &&
        api.has_ztz_tiled_kernels &&
        (k == 1u || api.has_inplace_copy) &&
        mat->d_row_idx == nullptr &&
        k > 0u && k <= 16u
    );
    bool use_tiled_fused_refine = use_tiled_fused_refine_req;
    if (!use_fused && !use_dense && !use_hbm_unpack) {
        write_err(err_buf, err_cap, "Ascend resident PCG requires HBM-resident matrix");
        return -2;
    }

    const uint32_t n = mat->n;
    const uint32_t m_rows = mat->m_rows;
    const uint32_t bytes_per_snp = mat->bytes_per_snp;
    const size_t vec_elems = static_cast<size_t>(n) * static_cast<size_t>(k);
    const size_t vec_bytes = std::max<size_t>(vec_elems * sizeof(float), 64u);
    const size_t k_bytes = std::max<size_t>(static_cast<size_t>(k) * sizeof(float), 64u);
    const bool col_major = use_fused;

    // Prepare initial host state matching Rust/CUDA step-for-step.
    std::vector<float> h_mask(vec_elems, 0.0f);
    std::vector<float> h_b(vec_elems, 0.0f);
    std::vector<double> h_inv_n(k, 0.0);
    std::vector<double> h_denom_b(k, 1e-12);
    std::vector<double> h_rz_old(k, 0.0);
    std::vector<double> h_rel_res(k, 0.0);
    std::vector<uint32_t> h_iters(k, 0u);
    std::vector<uint8_t> h_active(k, 0u);
    std::vector<uint8_t> h_converged(k, 0u);

    for (uint32_t s = 0u; s < n; ++s) {
        const size_t src_off = static_cast<size_t>(s) * static_cast<size_t>(k);
        for (uint32_t c = 0u; c < k; ++c) {
            const size_t dst_idx = col_major
                ? (static_cast<size_t>(c) * static_cast<size_t>(n) + static_cast<size_t>(s))
                : (src_off + static_cast<size_t>(c));
            const bool m_bit = (mask_rm[src_off + c] != 0u);
            h_mask[dst_idx] = m_bit ? 1.0f : 0.0f;
            h_b[dst_idx] = m_bit ? b_rm[src_off + c] : 0.0f;
        }
    }

    uint32_t any_active = 0u;
    double init_max_res = 0.0;
    for (uint32_t c = 0u; c < k; ++c) {
        const uint32_t n_c = n_train_arr[c];
        h_inv_n[c] = (n_c > 0u) ? (1.0 / static_cast<double>(n_c)) : 0.0;
        double b2 = 0.0;
        for (uint32_t s = 0u; s < n; ++s) {
            const size_t idx = col_major
                ? (static_cast<size_t>(c) * static_cast<size_t>(n) + static_cast<size_t>(s))
                : (static_cast<size_t>(s) * static_cast<size_t>(k) + static_cast<size_t>(c));
            if (h_mask[idx] != 0.0f) {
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
        std::memset(out_x_rm, 0, vec_elems * sizeof(float));
        for (uint32_t c = 0u; c < k; ++c) {
            out_iters[c] = 0u;
            out_converged[c] = h_converged[c];
            out_rel_res[c] = h_rel_res[c];
        }
        return 0;
    }

    // Ensure reusable Z^T(Z*q) staging buffers.
    const uint32_t fused_blocks = parse_ascend_unpack_blocks_env();
    constexpr size_t MAX_FUSED_T_BYTES = 128u * 1024u * 1024u;
    // Account for 7 local PCG vector buffers (d_mask..d_tmp2) + buf_v + buf_y when sizing panel.
    // Cap default use_hbm_unpack panel to 256 MiB (910B3 measured optimum, overridable via
    // JX_ASCEND_PANEL_MIB) to balance L2 reuse against slab dispatch overhead without hitting
    // the 512+ MiB MM2 cliff.
    const size_t pcg_vec_reserve_bytes = 9u * vec_bytes;
    const size_t panel_elem_bytes = use_hbm_unpack_fp16 ? sizeof(uint16_t) : sizeof(float);
    const size_t default_panel_cap_bytes = use_hbm_unpack_fp16
        ? (128u * 1024u * 1024u)
        : (256u * 1024u * 1024u);
    const uint32_t slab_cap = use_fused
        ? std::min<uint32_t>(m_rows, static_cast<uint32_t>(std::max<size_t>(1024u, MAX_FUSED_T_BYTES / std::max<size_t>(static_cast<size_t>(k) * sizeof(float), 4u))))
        : (use_hbm_unpack
            ? std::min<uint32_t>(m_rows, choose_adaptive_panel_slab_rows(api, ctx->cap_panel, n, panel_elem_bytes, 1u, default_panel_cap_bytes, pcg_vec_reserve_bytes, "JX_ASCEND_PCG_PANEL_MIB"))
            : std::min<uint32_t>(m_rows, choose_panel_slab_rows(n, sizeof(float))));
    const long refine_panel_mib = use_hbm_unpack_fp16 ? parse_ascend_pcg_refine_panel_mib_env() : 0L;
    const size_t refine_panel_cap_bytes = (refine_panel_mib > 0L)
        ? (static_cast<size_t>(refine_panel_mib) * 1024u * 1024u)
        : (256u * 1024u * 1024u);
    const uint32_t slab_cap_f32 = !use_hbm_unpack_fp16
        ? slab_cap
        : std::min<uint32_t>(
            m_rows,
            choose_adaptive_panel_slab_rows(
                api,
                ctx->cap_panel,
                n,
                sizeof(float),
                1u,
                refine_panel_cap_bytes,
                pcg_vec_reserve_bytes,
                (refine_panel_mib > 0L) ? "JX_ASCEND_PCG_REFINE_PANEL_MIB" : nullptr
            )
        );
    constexpr size_t TILED_SUPER_BUDGET_BYTES = 512u * 1024u * 1024u;
    uint32_t tiled_super_m = m_rows;
    if ((use_tiled_fused || use_tiled_fused_refine) && bytes_per_snp > 0u) {
        const size_t max_rows = TILED_SUPER_BUDGET_BYTES / static_cast<size_t>(bytes_per_snp);
        if (max_rows < static_cast<size_t>(m_rows)) {
            uint32_t aligned = static_cast<uint32_t>(max_rows & ~static_cast<size_t>(63u));
            if (aligned < 64u) aligned = 64u;
            tiled_super_m = std::min<uint32_t>(m_rows, aligned);
        }
    }
    const size_t panel_t_bytes = std::max<size_t>(
        static_cast<size_t>(slab_cap) * static_cast<size_t>(k) * panel_elem_bytes,
        use_hbm_unpack_fp16 ? (static_cast<size_t>(slab_cap_f32) * static_cast<size_t>(k) * sizeof(float)) : 0u
    );
    const size_t t_bytes = (use_tiled_fused || use_tiled_fused_refine)
        ? std::max<size_t>(
            std::max<size_t>(static_cast<size_t>(m_rows) * static_cast<size_t>(k) * sizeof(float), 64u),
            panel_t_bytes
        )
        : panel_t_bytes;
    const size_t panel_bytes = use_hbm_unpack
        ? std::max<size_t>(
            static_cast<size_t>(slab_cap) * static_cast<size_t>(n) * panel_elem_bytes,
            use_hbm_unpack_fp16 ? (static_cast<size_t>(slab_cap_f32) * static_cast<size_t>(n) * sizeof(float)) : 0u
        )
        : 0u;

    if (!ensure_device_buffer(api, ctx->device_id, ctx->buf_v, ctx->cap_v, vec_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, ctx->buf_t, ctx->cap_t, t_bytes, err_buf, err_cap) ||
        !ensure_device_buffer(api, ctx->device_id, ctx->buf_y, ctx->cap_y, vec_bytes, err_buf, err_cap) ||
        !ensure_pinned_host_buffer(api, ctx->host_y, ctx->cap_host_y, vec_bytes, err_buf, err_cap)) {
        return -4;
    }
    if (use_hbm_unpack) {
        ctx->max6_panel_cache_valid = false;
        if (!ensure_device_buffer(api, ctx->device_id, ctx->buf_panel, ctx->cap_panel, panel_bytes, err_buf, err_cap)) {
            return -4;
        }
    }

    // Allocate local PCG HBM buffers.
    void* d_mask = nullptr;
    void* d_x = nullptr;
    void* d_r = nullptr;
    void* d_p = nullptr;
    void* d_ap = nullptr;
    void* d_tmp1 = nullptr;
    void* d_tmp2 = nullptr;
    void* d_k_lam = nullptr;
    void* d_k_scalar = nullptr;
    void* d_k_active = nullptr;
    void* d_k_out = nullptr;
    void* d_v_f16 = nullptr;
    void* d_y_slab_f16 = nullptr;
    void* d_t_scaled = nullptr;
    void* d_t_scale_f32 = nullptr;
    void* d_t_scale_f16 = nullptr;
    void* d_v_cm = nullptr;
    void* d_y_cm = nullptr;
    const size_t vec_f16_bytes = std::max<size_t>(vec_elems * sizeof(uint16_t), 64u);
    const size_t t_scaled_bytes = std::max<size_t>(panel_t_bytes, 64u);

    aclTensor* ten_mask = nullptr;
    aclTensor* ten_x = nullptr;
    aclTensor* ten_r = nullptr;
    aclTensor* ten_p = nullptr;
    aclTensor* ten_ap = nullptr;
    aclTensor* ten_tmp1 = nullptr;
    aclTensor* ten_tmp2 = nullptr;
    aclTensor* ten_v = nullptr;
    aclTensor* ten_y = nullptr;
    aclTensor* ten_v_f16 = nullptr;
    aclTensor* ten_y_slab_f16 = nullptr;
    aclTensor* ten_t_scaled_full = nullptr;
    aclTensor* ten_t_scale_f32 = nullptr;
    aclTensor* ten_t_scale_f16 = nullptr;
    aclTensor* ten_v_t = nullptr;
    aclTensor* ten_v_cm = nullptr;
    aclTensor* ten_y_cm_t = nullptr;
    aclTensor* ten_k_lam = nullptr;
    aclTensor* ten_k_scalar = nullptr;
    aclTensor* ten_k_active = nullptr;
    aclTensor* ten_k_out = nullptr;
    aclTensor* ten_z_full = nullptr;
    aclTensor* ten_zt_full = nullptr;
    aclTensor* ten_t_full = nullptr;
    aclTensor* ten_z_f32_full = nullptr;
    aclTensor* ten_zt_f32_full = nullptr;
    aclTensor* ten_t_f32_full = nullptr;
    aclScalar* sc_one = nullptr;
    aclScalar* sc_neg_one = nullptr;
    aclIntArray* reduce_dims = nullptr;

    static const bool pcg_ztz_timing = []() {
        const char* raw = std::getenv("JX_ASCEND_ZTZ_TIMING");
        return raw != nullptr && raw[0] != '\0' && raw[0] != '0';
    }();
    double pcg_fwd_repack_ms = 0.0;
    double pcg_rev_repack_ms = 0.0;
    double pcg_fp32_verify_ms = 0.0;
    double pcg_fp32_refine_ms = 0.0;
    uint32_t pcg_fp32_verify_calls = 0u;
    uint32_t pcg_fp32_refine_calls = 0u;
    bool profiled_tiled_refine = false;

    bool packed_is_ntiled = false;
    auto repack_packed_layout = [&](bool to_tiled, uint32_t limit_rows) -> bool {
        if (!api.has_ztz_tiled_kernels || limit_rows == 0u || bytes_per_snp == 0u) return true;
        const size_t scratch_bytes = std::max<size_t>(
            static_cast<size_t>(std::min<uint32_t>(tiled_super_m, limit_rows)) * static_cast<size_t>(bytes_per_snp),
            64u
        );
        void* d_repack_tmp = nullptr;
        {
            std::lock_guard<std::mutex> alloc_lock(ascend_device_alloc_mutex(ctx->device_id));
            if (api.rtMalloc(&d_repack_tmp, scratch_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !d_repack_tmp) {
                return false;
            }
        }
        bool ok = true;
        uint32_t done_rows = 0u;
        for (uint32_t super_start = 0u; super_start < limit_rows; super_start += tiled_super_m) {
            const uint32_t cur_super_m = std::min<uint32_t>(tiled_super_m, limit_rows - super_start);
            const size_t cur_bytes = static_cast<size_t>(cur_super_m) * static_cast<size_t>(bytes_per_snp);
            uint8_t* super_ptr = static_cast<uint8_t*>(mat->d_packed) +
                static_cast<size_t>(super_start) * static_cast<size_t>(bytes_per_snp);
            const int rc = api.repackBed2BitSuperblockU8(
                ctx->stream,
                super_ptr,
                static_cast<uint8_t*>(d_repack_tmp),
                cur_super_m,
                bytes_per_snp,
                to_tiled ? 1u : 0u,
                fused_blocks
            );
            if (rc != 0 ||
                api.rtMemcpyAsync(super_ptr, cur_bytes, d_repack_tmp, cur_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx->stream) != ACL_SUCCESS) {
                ok = false;
                break;
            }
            done_rows = super_start + cur_super_m;
        }
        if (ok && api.rtSynchronizeStream(ctx->stream) != ACL_SUCCESS) {
            ok = false;
        }
        if (!ok && to_tiled && done_rows > 0u) {
            bool rollback_ok = true;
            for (uint32_t super_start = 0u; super_start < done_rows; super_start += tiled_super_m) {
                const uint32_t cur_super_m = std::min<uint32_t>(tiled_super_m, done_rows - super_start);
                const size_t cur_bytes = static_cast<size_t>(cur_super_m) * static_cast<size_t>(bytes_per_snp);
                uint8_t* super_ptr = static_cast<uint8_t*>(mat->d_packed) +
                    static_cast<size_t>(super_start) * static_cast<size_t>(bytes_per_snp);
                if (api.repackBed2BitSuperblockU8(
                        ctx->stream, super_ptr, static_cast<uint8_t*>(d_repack_tmp),
                        cur_super_m, bytes_per_snp, 0u, fused_blocks) != 0 ||
                    api.rtMemcpyAsync(super_ptr, cur_bytes, d_repack_tmp, cur_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx->stream) != ACL_SUCCESS) {
                    rollback_ok = false;
                    break;
                }
            }
            if (!rollback_ok || api.rtSynchronizeStream(ctx->stream) != ACL_SUCCESS) {
                ctx->stream_poisoned = true;
            }
        }
        {
            std::lock_guard<std::mutex> alloc_lock(ascend_device_alloc_mutex(ctx->device_id));
            (void)api.rtFree(d_repack_tmp);
        }
        return ok;
    };

    auto cleanup = [&]() -> bool {
        if (ten_mask) api.destroyTensor(ten_mask);
        if (ten_x) api.destroyTensor(ten_x);
        if (ten_r) api.destroyTensor(ten_r);
        if (ten_p) api.destroyTensor(ten_p);
        if (ten_ap) api.destroyTensor(ten_ap);
        if (ten_tmp1) api.destroyTensor(ten_tmp1);
        if (ten_tmp2) api.destroyTensor(ten_tmp2);
        if (ten_v) api.destroyTensor(ten_v);
        if (ten_y) api.destroyTensor(ten_y);
        if (ten_v_f16) api.destroyTensor(ten_v_f16);
        if (ten_y_slab_f16) api.destroyTensor(ten_y_slab_f16);
        if (ten_t_scaled_full) api.destroyTensor(ten_t_scaled_full);
        if (ten_t_scale_f32) api.destroyTensor(ten_t_scale_f32);
        if (ten_t_scale_f16) api.destroyTensor(ten_t_scale_f16);
        if (ten_v_t) api.destroyTensor(ten_v_t);
        if (ten_v_cm) api.destroyTensor(ten_v_cm);
        if (ten_y_cm_t) api.destroyTensor(ten_y_cm_t);
        if (ten_k_lam) api.destroyTensor(ten_k_lam);
        if (ten_k_scalar) api.destroyTensor(ten_k_scalar);
        if (ten_k_active) api.destroyTensor(ten_k_active);
        if (ten_k_out) api.destroyTensor(ten_k_out);
        if (ten_z_full) api.destroyTensor(ten_z_full);
        if (ten_zt_full) api.destroyTensor(ten_zt_full);
        if (ten_t_full) api.destroyTensor(ten_t_full);
        if (ten_z_f32_full) api.destroyTensor(ten_z_f32_full);
        if (ten_zt_f32_full) api.destroyTensor(ten_zt_f32_full);
        if (ten_t_f32_full) api.destroyTensor(ten_t_f32_full);
        if (sc_one) api.destroyScalar(sc_one);
        if (sc_neg_one) api.destroyScalar(sc_neg_one);
        if (reduce_dims) api.destroyIntArray(reduce_dims);
        {
            std::lock_guard<std::mutex> alloc_lock(ascend_device_alloc_mutex(ctx->device_id));
            auto free_dev = [&](void*& ptr) {
                if (ptr) {
                    api.rtFree(ptr);
                    ptr = nullptr;
                }
            };
            free_dev(d_mask);
            free_dev(d_x);
            free_dev(d_r);
            free_dev(d_p);
            free_dev(d_ap);
            free_dev(d_tmp1);
            free_dev(d_tmp2);
            free_dev(d_k_lam);
            free_dev(d_k_scalar);
            free_dev(d_k_active);
            free_dev(d_k_out);
            free_dev(d_v_f16);
            free_dev(d_y_slab_f16);
            free_dev(d_t_scaled);
            free_dev(d_t_scale_f32);
            free_dev(d_t_scale_f16);
            free_dev(d_v_cm);
            free_dev(d_y_cm);
        }
        bool restore_ok = true;
        if (packed_is_ntiled) {
            const auto t_rev0 = std::chrono::steady_clock::now();
            if (ctx->stream_poisoned || !repack_packed_layout(false, m_rows)) {
                ctx->stream_poisoned = true;
                restore_ok = false;
            } else {
                pcg_rev_repack_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rev0).count();
                if (pcg_ztz_timing) {
                    emit_ascend_notice(
                        0,
                        "[ascend_pcg] N-tiled superblock reverse repack M=%u N=%u super_m=%u wall=%.2fms",
                        m_rows, n, tiled_super_m, pcg_rev_repack_ms
                    );
                }
            }
            packed_is_ntiled = false;
        }
        return restore_ok;
    };

    auto alloc_dev = [&](void*& ptr, size_t bytes, const char* label) -> bool {
        std::lock_guard<std::mutex> alloc_lock(ascend_device_alloc_mutex(ctx->device_id));
        return check_acl(api.rtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), label, err_buf, err_cap);
    };
    if (!alloc_dev(d_mask, vec_bytes, "aclrtMalloc pcg mask") ||
        !alloc_dev(d_x, vec_bytes, "aclrtMalloc pcg x") ||
        !alloc_dev(d_r, vec_bytes, "aclrtMalloc pcg r") ||
        !alloc_dev(d_p, vec_bytes, "aclrtMalloc pcg p") ||
        !alloc_dev(d_ap, vec_bytes, "aclrtMalloc pcg ap") ||
        !alloc_dev(d_tmp1, vec_bytes, "aclrtMalloc pcg tmp1") ||
        !alloc_dev(d_tmp2, vec_bytes, "aclrtMalloc pcg tmp2") ||
        !alloc_dev(d_k_lam, k_bytes, "aclrtMalloc pcg lam") ||
        !alloc_dev(d_k_scalar, k_bytes, "aclrtMalloc pcg scalar") ||
        !alloc_dev(d_k_active, k_bytes, "aclrtMalloc pcg active") ||
        !alloc_dev(d_k_out, k_bytes, "aclrtMalloc pcg k_out") ||
        (use_hbm_unpack_fp16 && (!alloc_dev(d_v_f16, vec_f16_bytes, "aclrtMalloc pcg v_f16") ||
                                 !alloc_dev(d_y_slab_f16, vec_f16_bytes, "aclrtMalloc pcg y_slab_f16") ||
                                 !alloc_dev(d_t_scaled, t_scaled_bytes, "aclrtMalloc pcg t_scaled") ||
                                 !alloc_dev(d_t_scale_f32, 64u, "aclrtMalloc pcg t_scale_f32") ||
                                 !alloc_dev(d_t_scale_f16, 64u, "aclrtMalloc pcg t_scale_f16"))) ||
        (use_tiled_fused_refine && k > 1u && (!alloc_dev(d_v_cm, vec_bytes, "aclrtMalloc pcg v_cm") ||
                                              !alloc_dev(d_y_cm, vec_bytes, "aclrtMalloc pcg y_cm")))) {
        cleanup();
        return -4;
    }

    const int64_t dim0 = col_major ? static_cast<int64_t>(k) : static_cast<int64_t>(n);
    const int64_t dim1 = col_major ? static_cast<int64_t>(n) : static_cast<int64_t>(k);
    const int64_t k_dim0 = col_major ? static_cast<int64_t>(k) : 1;
    const int64_t k_dim1 = col_major ? 1 : static_cast<int64_t>(k);
    const int64_t red_dim_val = col_major ? 1 : 0;

    ten_mask = make_2d_tensor(api, d_mask, dim0, dim1, ACL_FLOAT, false, dim0, dim1, 0);
    ten_x = make_2d_tensor(api, d_x, dim0, dim1, ACL_FLOAT, false, dim0, dim1, 0);
    ten_r = make_2d_tensor(api, d_r, dim0, dim1, ACL_FLOAT, false, dim0, dim1, 0);
    ten_p = make_2d_tensor(api, d_p, dim0, dim1, ACL_FLOAT, false, dim0, dim1, 0);
    ten_ap = make_2d_tensor(api, d_ap, dim0, dim1, ACL_FLOAT, false, dim0, dim1, 0);
    ten_tmp1 = make_2d_tensor(api, d_tmp1, dim0, dim1, ACL_FLOAT, false, dim0, dim1, 0);
    ten_tmp2 = make_2d_tensor(api, d_tmp2, dim0, dim1, ACL_FLOAT, false, dim0, dim1, 0);
    ten_v = make_2d_tensor(api, ctx->buf_v, dim0, dim1, ACL_FLOAT, false, dim0, dim1, 0);
    ten_y = make_2d_tensor(api, ctx->buf_y, dim0, dim1, ACL_FLOAT, false, dim0, dim1, 0);
    ten_k_lam = make_2d_tensor(api, d_k_lam, k_dim0, k_dim1, ACL_FLOAT, false, k_dim0, k_dim1, 0);
    ten_k_scalar = make_2d_tensor(api, d_k_scalar, k_dim0, k_dim1, ACL_FLOAT, false, k_dim0, k_dim1, 0);
    ten_k_active = make_2d_tensor(api, d_k_active, k_dim0, k_dim1, ACL_FLOAT, false, k_dim0, k_dim1, 0);
    ten_k_out = make_1d_tensor(api, d_k_out, static_cast<int64_t>(k), ACL_FLOAT);
    float one_val = 1.0f;
    float neg_one_val = -1.0f;
    sc_one = api.createScalar(&one_val, ACL_FLOAT);
    sc_neg_one = api.createScalar(&neg_one_val, ACL_FLOAT);
    reduce_dims = api.createIntArray(&red_dim_val, 1u);

    const aclDataType panel_dtype = use_hbm_unpack_fp16 ? ACL_FLOAT16 : ACL_FLOAT;
    if (use_hbm_unpack) {
        ten_z_full = make_2d_tensor(api, ctx->buf_panel, slab_cap, n, panel_dtype, false, slab_cap, n, 0);
        ten_zt_full = make_2d_tensor(api, ctx->buf_panel, slab_cap, n, panel_dtype, true, slab_cap, n, 0);
        ten_t_full = make_2d_tensor(api, ctx->buf_t, slab_cap, k, panel_dtype, false, slab_cap, k, 0);
    }
    if (use_hbm_unpack_fp16) {
        ten_v_f16 = make_2d_tensor(api, d_v_f16, dim0, dim1, ACL_FLOAT16, false, dim0, dim1, 0);
        ten_y_slab_f16 = make_2d_tensor(api, d_y_slab_f16, dim0, dim1, ACL_FLOAT16, false, dim0, dim1, 0);
        ten_t_scaled_full = make_2d_tensor(api, d_t_scaled, slab_cap, k, ACL_FLOAT16, false, slab_cap, k, 0);
        ten_t_scale_f32 = make_2d_tensor(api, d_t_scale_f32, 1, 1, ACL_FLOAT, false, 1, 1, 0);
        ten_t_scale_f16 = make_2d_tensor(api, d_t_scale_f16, 1, 1, ACL_FLOAT16, false, 1, 1, 0);
        ten_z_f32_full = make_2d_tensor(api, ctx->buf_panel, slab_cap_f32, n, ACL_FLOAT, false, slab_cap_f32, n, 0);
        ten_zt_f32_full = make_2d_tensor(api, ctx->buf_panel, slab_cap_f32, n, ACL_FLOAT, true, slab_cap_f32, n, 0);
        ten_t_f32_full = make_2d_tensor(api, ctx->buf_t, slab_cap_f32, k, ACL_FLOAT, false, slab_cap_f32, k, 0);
    }
    if (use_tiled_fused_refine && k > 1u) {
        ten_v_t = make_2d_tensor(api, ctx->buf_v, n, k, ACL_FLOAT, true, n, k, 0);
        ten_v_cm = make_2d_tensor(api, d_v_cm, k, n, ACL_FLOAT, false, k, n, 0);
        ten_y_cm_t = make_2d_tensor(api, d_y_cm, k, n, ACL_FLOAT, true, k, n, 0);
    }
    if (!ten_mask || !ten_x || !ten_r || !ten_p || !ten_ap || !ten_tmp1 || !ten_tmp2 ||
        !ten_v || !ten_y || !ten_k_lam || !ten_k_scalar || !ten_k_active || !ten_k_out ||
        !sc_one || !sc_neg_one || !reduce_dims ||
        (use_hbm_unpack && (!ten_z_full || !ten_zt_full || !ten_t_full)) ||
        (use_hbm_unpack_fp16 && (!ten_v_f16 || !ten_y_slab_f16 || !ten_t_scaled_full || !ten_t_scale_f32 || !ten_t_scale_f16 ||
                                 !ten_z_f32_full || !ten_zt_f32_full || !ten_t_f32_full)) ||
        (use_tiled_fused_refine && k > 1u && (!ten_v_t || !ten_v_cm || !ten_y_cm_t))) {
        write_err(err_buf, err_cap, "Ascend aclCreateTensor/Scalar failed in pcg_resident_batch");
        cleanup();
        return -6;
    }

    auto fail_drain = [&](int rc) -> int {
        drain_enqueued_on_error(api, ctx->stream, ctx->stream_poisoned);
        cleanup();
        return rc;
    };

    const size_t raw_vec_bytes = vec_elems * sizeof(float);
    const size_t raw_k_bytes = static_cast<size_t>(k) * sizeof(float);
    if (!check_acl(api.rtMemcpyAsync(d_mask, raw_vec_bytes, h_mask.data(), raw_vec_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D pcg mask", err_buf, err_cap) ||
        !check_acl(api.rtMemsetAsync(d_x, vec_bytes, 0, raw_vec_bytes, ctx->stream), "memset pcg x", err_buf, err_cap) ||
        !check_acl(api.rtMemcpyAsync(d_r, raw_vec_bytes, h_b.data(), raw_vec_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D pcg r", err_buf, err_cap) ||
        !check_acl(api.rtMemcpyAsync(d_p, raw_vec_bytes, h_b.data(), raw_vec_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D pcg p", err_buf, err_cap) ||
        !check_acl(api.rtMemcpyAsync(d_k_lam, raw_k_bytes, lambdas, raw_k_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D pcg lam", err_buf, err_cap)) {
        return fail_drain(-5);
    }

    auto run_mul = [&](const aclTensor* a, const aclTensor* b, aclTensor* out) -> bool {
        uint64_t ws_size = 0u;
        aclOpExecutor* exec = nullptr;
        if (!check_acl(api.mulGetWs(a, b, out, &ws_size, &exec), "aclnnMulGetWorkspaceSize in pcg", err_buf, err_cap)) return false;
        if (ws_size > 0u && !ensure_stream_workspace(api, ctx->device_id, ctx->stream, ctx->stream_poisoned, ctx->buf_workspace, ctx->cap_workspace, static_cast<size_t>(ws_size), err_buf, err_cap)) return false;
        return check_acl(api.mulRun(ws_size > 0u ? ctx->buf_workspace : nullptr, ws_size, exec, ctx->stream), "aclnnMul in pcg", err_buf, err_cap);
    };
    auto run_add = [&](const aclTensor* a, const aclTensor* b, const aclScalar* alpha, aclTensor* out) -> bool {
        uint64_t ws_size = 0u;
        aclOpExecutor* exec = nullptr;
        if (!check_acl(api.addGetWs(a, b, alpha, out, &ws_size, &exec), "aclnnAddGetWorkspaceSize in pcg", err_buf, err_cap)) return false;
        if (ws_size > 0u && !ensure_stream_workspace(api, ctx->device_id, ctx->stream, ctx->stream_poisoned, ctx->buf_workspace, ctx->cap_workspace, static_cast<size_t>(ws_size), err_buf, err_cap)) return false;
        return check_acl(api.addRun(ws_size > 0u ? ctx->buf_workspace : nullptr, ws_size, exec, ctx->stream), "aclnnAdd in pcg", err_buf, err_cap);
    };
    auto run_cast = [&](const aclTensor* src, aclDataType dst_dtype, aclTensor* dst) -> bool {
        uint64_t ws_size = 0u;
        aclOpExecutor* exec = nullptr;
        if (!check_acl(api.castGetWs(src, dst_dtype, dst, &ws_size, &exec), "aclnnCastGetWorkspaceSize in pcg", err_buf, err_cap)) return false;
        if (ws_size > 0u && !ensure_stream_workspace(api, ctx->device_id, ctx->stream, ctx->stream_poisoned, ctx->buf_workspace, ctx->cap_workspace, static_cast<size_t>(ws_size), err_buf, err_cap)) return false;
        return check_acl(api.castRun(ws_size > 0u ? ctx->buf_workspace : nullptr, ws_size, exec, ctx->stream), "aclnnCast in pcg", err_buf, err_cap);
    };
    auto run_inplace_copy = [&](aclTensor* dst, const aclTensor* src) -> bool {
        uint64_t ws_size = 0u;
        aclOpExecutor* exec = nullptr;
        if (!check_acl(api.inplaceCopyGetWs(dst, src, &ws_size, &exec), "aclnnInplaceCopyGetWorkspaceSize in pcg", err_buf, err_cap)) return false;
        if (ws_size > 0u && !ensure_stream_workspace(api, ctx->device_id, ctx->stream, ctx->stream_poisoned, ctx->buf_workspace, ctx->cap_workspace, static_cast<size_t>(ws_size), err_buf, err_cap)) return false;
        return check_acl(api.inplaceCopyRun(ws_size > 0u ? ctx->buf_workspace : nullptr, ws_size, exec, ctx->stream), "aclnnInplaceCopy in pcg", err_buf, err_cap);
    };
    auto run_reduce_sum_to_host = [&](const aclTensor* src, std::vector<float>& out_k) -> bool {
        uint64_t ws_size = 0u;
        aclOpExecutor* exec = nullptr;
        if (!check_acl(api.reduceSumGetWs(src, reduce_dims, false, ACL_FLOAT, ten_k_out, &ws_size, &exec), "aclnnReduceSumGetWorkspaceSize in pcg", err_buf, err_cap)) return false;
        if (ws_size > 0u && !ensure_stream_workspace(api, ctx->device_id, ctx->stream, ctx->stream_poisoned, ctx->buf_workspace, ctx->cap_workspace, static_cast<size_t>(ws_size), err_buf, err_cap)) return false;
        if (!check_acl(api.reduceSumRun(ws_size > 0u ? ctx->buf_workspace : nullptr, ws_size, exec, ctx->stream), "aclnnReduceSum in pcg", err_buf, err_cap)) return false;
        if (!check_acl(api.rtMemcpyAsync(out_k.data(), raw_k_bytes, d_k_out, raw_k_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream), "D2H pcg reduce_sum", err_buf, err_cap)) return false;
        return sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync pcg reduce_sum", err_buf, err_cap);
    };
    // Keep FP16 scaling host buffers alive across async H2D transfers until the next stream sync.
    std::vector<float> h_fp16_scale(k, 1.0f);
    std::vector<float> h_fp16_inv_scale(k, 0.0f);
    std::vector<float> h_q_norm2(k, 0.0f);
    float h_t_inv_scale = 1.0f;
    float cached_t_inv_scale = 0.0f;
    // 0 = unprobed, 1 = aclnnMm(fp16,fp16->fp32) supported, -1 = fallback to scaled fp16 MM2 + cast
    int fp16_mm2_f32_state = 0;
    bool active_fp16_mode = use_hbm_unpack_fp16;
    const double fp16_switch_tol = active_fp16_mode
        ? parse_ascend_pcg_fp16_switch_tol_env(tol)
        : tol;
    auto pcg_mode_label = [&](bool force_fp32 = false, bool is_verify = false) -> const char* {
        if (use_tiled_fused) return is_verify ? "fused_tiled_verify" : "fused_tiled";
        if (use_fused) return is_verify ? "fused_verify" : "fused";
        if (use_dense) return is_verify ? "dense_verify" : "dense";
        if (!use_hbm_unpack_fp16) return is_verify ? "hbm_unpack_verify" : "hbm_unpack";
        if (use_tiled_fused_refine && (force_fp32 || !active_fp16_mode)) {
            return is_verify ? "fused_tiled_refine_verify" : "fused_tiled_refine";
        }
        if (is_verify) return "hbm_unpack_fp32_verify";
        if (force_fp32 || !active_fp16_mode) return "hbm_unpack_fp32_refine";
        return (fp16_mm2_f32_state > 0) ? "hbm_unpack_fp16_mm2f32" : "hbm_unpack_fp16_mm2f16";
    };
    auto try_mm_f32_probe = [&](const aclTensor* mat_a, const aclTensor* mat_b, aclTensor* mat_c, aclnnStatus& out_st, bool& ws_failed) -> bool {
        ws_failed = false;
        uint64_t ws_size = 0u;
        aclOpExecutor* executor = nullptr;
        out_st = api.mmGetWs(mat_a, mat_b, mat_c, ctx->cube_math_type, &ws_size, &executor);
        if (out_st != ACL_SUCCESS && ctx->cube_math_type == CUBE_MATH_USE_HF32) {
            ws_size = 0u;
            executor = nullptr;
            out_st = api.mmGetWs(mat_a, mat_b, mat_c, CUBE_MATH_KEEP_DTYPE, &ws_size, &executor);
        }
        if (out_st != ACL_SUCCESS) {
            return false;
        }
        if (!ensure_stream_workspace(api, ctx->device_id, ctx->stream, ctx->stream_poisoned,
                                     ctx->buf_workspace, ctx->cap_workspace,
                                     static_cast<size_t>(ws_size), err_buf, err_cap, 0u)) {
            ws_failed = true;
            out_st = -1;
            return false;
        }
        out_st = api.mmRun(ws_size > 0u ? ctx->buf_workspace : nullptr, ws_size, executor, ctx->stream);
        return (out_st == ACL_SUCCESS);
    };
    auto compute_t_inv_scale = [&](double cur_q_gain) -> double {
        // Worst-case |T_i| <= cur_q_gain * sqrt(N), so |Y_slab| <= slab_cap * cur_q_gain * sqrt(N) * max|Z_ij|.
        // Pick an exact power-of-2 scale <= 1024 / (slab_cap * cur_q_gain * sqrt(N)) so FP16 multiply is
        // mantissa-lossless and Y_slab stays below FP16 max (65504) for max|Z_ij| <= 64; extreme outliers
        // beyond that are caught by the non-finite diagnostic and host FP32 fallback.
        const double worst = static_cast<double>(slab_cap) * cur_q_gain * std::sqrt(static_cast<double>(n));
        if (!std::isfinite(worst) || worst <= 1024.0) {
            return 1.0;
        }
        const double raw = 1024.0 / worst;
        const double p2 = std::ldexp(1.0, static_cast<int>(std::floor(std::log2(raw))));
        return std::max<double>(1.0 / 8192.0, std::min<double>(1.0, p2));
    };
    auto ensure_t_scale_f16 = [&](double scale_val) -> bool {
        if (scale_val >= 1.0) {
            return true;
        }
        const float s_f32 = static_cast<float>(scale_val);
        if (s_f32 == cached_t_inv_scale) {
            return true;
        }
        h_t_inv_scale = s_f32;
        if (!check_acl(api.rtMemcpyAsync(d_t_scale_f32, sizeof(float), &h_t_inv_scale, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D pcg fp16 t_scale", err_buf, err_cap) ||
            !run_cast(ten_t_scale_f32, ACL_FLOAT16, ten_t_scale_f16)) {
            return false;
        }
        cached_t_inv_scale = s_f32;
        return true;
    };
    auto run_ztz_device = [&](uint32_t cur_iter, bool force_fp32 = false, bool is_verify = false) -> bool {
        // Lazy one-time forward repack right before the first FP32 true-residual verification in mixed-precision mode;
        // subsequent refinement, verifications, and restarts all reuse the same N-tiled layout until cleanup().
        if (use_tiled_fused_refine && force_fp32 && !packed_is_ntiled) {
            const auto t_rep0 = std::chrono::steady_clock::now();
            if (repack_packed_layout(true, m_rows)) {
                packed_is_ntiled = true;
                pcg_fwd_repack_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rep0).count();
                emit_ascend_notice(
                    0,
                    "[ascend_pcg] N-tiled refine forward repack iter=%u M=%u N=%u super_m=%u wall=%.2fms",
                    cur_iter, m_rows, n, tiled_super_m, pcg_fwd_repack_ms
                );
            } else {
                if (ctx->stream_poisoned) {
                    write_err(err_buf, err_cap, "Ascend N-tiled refine repack failed and rollback could not restore row-major layout");
                    return false;
                }
                use_tiled_fused_refine = false;
                emit_ascend_notice(
                    1,
                    "[ascend_pcg] N-tiled refine forward repack failed at iter=%u (M=%u N=%u super_m=%u); falling back to hbm_unpack_fp32_refine",
                    cur_iter, m_rows, n, tiled_super_m
                );
            }
        }
        const bool run_tiled_now = use_tiled_fused || (use_tiled_fused_refine && force_fp32 && packed_is_ntiled);
        const bool track_wall = pcg_ztz_timing || (use_tiled_fused_refine_req && force_fp32);
        const auto wall_t0 = track_wall ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const bool profile_first_tiled_refine = (use_tiled_fused_refine && run_tiled_now && !profiled_tiled_refine);
        const bool profile_stages = pcg_ztz_timing && (cur_iter == 1u || profile_first_tiled_refine)
            && api.rtCreateEvent && api.rtDestroyEvent && api.rtRecordEvent
            && api.rtSynchronizeEvent && api.rtEventElapsedTime;
        if (profile_first_tiled_refine && profile_stages) {
            profiled_tiled_refine = true;
        }
        aclrtEvent ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr;
        bool has_stage_events = false;
        if (profile_stages) {
            if (api.rtCreateEvent(&ev0) == ACL_SUCCESS &&
                api.rtCreateEvent(&ev1) == ACL_SUCCESS &&
                api.rtCreateEvent(&ev2) == ACL_SUCCESS &&
                api.rtCreateEvent(&ev3) == ACL_SUCCESS) {
                has_stage_events = true;
            } else {
                if (ev0) { api.rtDestroyEvent(ev0); ev0 = nullptr; }
                if (ev1) { api.rtDestroyEvent(ev1); ev1 = nullptr; }
                if (ev2) { api.rtDestroyEvent(ev2); ev2 = nullptr; }
                if (ev3) { api.rtDestroyEvent(ev3); ev3 = nullptr; }
            }
        }
        auto destroy_stage_events = [&]() {
            if (ev0) { api.rtDestroyEvent(ev0); ev0 = nullptr; }
            if (ev1) { api.rtDestroyEvent(ev1); ev1 = nullptr; }
            if (ev2) { api.rtDestroyEvent(ev2); ev2 = nullptr; }
            if (ev3) { api.rtDestroyEvent(ev3); ev3 = nullptr; }
        };
        double stage_unpack_ms = 0.0;
        double stage_mm1_ms = 0.0;
        double stage_mm2_ms = 0.0;
        uint32_t timed_slabs = 0u;
        const bool iter_fp16 = use_hbm_unpack_fp16 && !force_fp32;
        const uint32_t cur_slab_cap = (use_hbm_unpack_fp16 && force_fp32) ? slab_cap_f32 : slab_cap;
        const aclDataType cur_panel_dtype = iter_fp16 ? ACL_FLOAT16 : ACL_FLOAT;
        const uint32_t n_slabs = (m_rows + cur_slab_cap - 1u) / cur_slab_cap;

        if (run_tiled_now) {
            const uint8_t* d_packed = static_cast<const uint8_t*>(mat->d_packed);
            const float* d_luts = static_cast<const float*>(mat->d_luts);
            const bool need_transpose = (!col_major && k > 1u);
            if (need_transpose) {
                if (!run_inplace_copy(ten_v_cm, ten_v_t)) {
                    destroy_stage_events();
                    return false;
                }
            }
            const float* v_cm_ptr = need_transpose
                ? static_cast<const float*>(d_v_cm)
                : static_cast<const float*>(ctx->buf_v);
            float* y_cm_ptr = need_transpose
                ? static_cast<float*>(d_y_cm)
                : static_cast<float*>(ctx->buf_y);
            bool ev_ok = has_stage_events && (api.rtRecordEvent(ev0, ctx->stream) == ACL_SUCCESS);
            const int frc = api.bed2bitTiledFwdF32(
                ctx->stream, d_packed, d_luts,
                v_cm_ptr,
                static_cast<float*>(ctx->buf_t),
                m_rows, n, k, bytes_per_snp, tiled_super_m, fused_blocks
            );
            if (frc != 0) {
                destroy_stage_events();
                write_err(err_buf, err_cap, "Ascend C tiled fused ztz fwd kernel failed in pcg (rc=" + std::to_string(frc) + ")");
                return false;
            }
            if (ev_ok) ev_ok = (api.rtRecordEvent(ev1, ctx->stream) == ACL_SUCCESS);
            const int arc = api.bed2bitTiledAdjF32(
                ctx->stream, d_packed, d_luts,
                static_cast<const float*>(ctx->buf_t),
                y_cm_ptr,
                m_rows, n, k, bytes_per_snp, tiled_super_m, fused_blocks
            );
            if (arc != 0) {
                destroy_stage_events();
                write_err(err_buf, err_cap, "Ascend C tiled fused ztz adj kernel failed in pcg (rc=" + std::to_string(arc) + ")");
                return false;
            }
            if (ev_ok &&
                api.rtRecordEvent(ev2, ctx->stream) == ACL_SUCCESS &&
                api.rtSynchronizeEvent(ev2) == ACL_SUCCESS) {
                float ms1 = 0.0f, ms2 = 0.0f;
                if (api.rtEventElapsedTime(&ms1, ev0, ev1) == ACL_SUCCESS &&
                    api.rtEventElapsedTime(&ms2, ev1, ev2) == ACL_SUCCESS) {
                    stage_mm1_ms = static_cast<double>(ms1);
                    stage_mm2_ms = static_cast<double>(ms2);
                    timed_slabs = n_slabs;
                }
            }
            if (need_transpose) {
                if (!run_inplace_copy(ten_y, ten_y_cm_t)) {
                    destroy_stage_events();
                    return false;
                }
            }
            destroy_stage_events();
            if (track_wall) {
                const bool stage_complete = has_stage_events && (timed_slabs == n_slabs);
                if (!stage_complete || need_transpose) {
                    (void)api.rtSynchronizeStream(ctx->stream);
                }
                const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_t0).count();
                if (is_verify) {
                    pcg_fp32_verify_ms += wall_ms;
                    ++pcg_fp32_verify_calls;
                } else if (force_fp32) {
                    pcg_fp32_refine_ms += wall_ms;
                    ++pcg_fp32_refine_calls;
                }
                if (pcg_ztz_timing) {
                    const char* mode_str = pcg_mode_label(force_fp32, is_verify);
                    if (stage_complete) {
                        emit_ascend_notice(
                            0,
                            "[ascend_pcg] iter=%u mode=%s M=%u N=%u k=%u super_m=%u ztz_wall=%.2fms (fwd=%.2fms adj=%.2fms)",
                            cur_iter, mode_str, m_rows, n, k, tiled_super_m, wall_ms, stage_mm1_ms, stage_mm2_ms
                        );
                    } else {
                        emit_ascend_notice(
                            0,
                            "[ascend_pcg] iter=%u mode=%s M=%u N=%u k=%u super_m=%u ztz_wall=%.2fms",
                            cur_iter, mode_str, m_rows, n, k, tiled_super_m, wall_ms
                        );
                    }
                }
            }
            return true;
        }
        if (use_fused) {
            const uint8_t* d_packed = static_cast<const uint8_t*>(mat->d_packed);
            const float* d_luts = static_cast<const float*>(mat->d_luts);
            const uint32_t* d_ridx = static_cast<const uint32_t*>(mat->d_row_idx);
            for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += slab_cap) {
                const uint32_t cur_m = std::min(slab_cap, m_rows - slab_start);
                bool ev_ok = has_stage_events && (api.rtRecordEvent(ev0, ctx->stream) == ACL_SUCCESS);
                const int frc = api.bed2bitGemmFwdF32(
                    ctx->stream, d_packed, d_luts, d_ridx,
                    static_cast<const float*>(ctx->buf_v),
                    static_cast<float*>(ctx->buf_t),
                    slab_start, cur_m, n, k, bytes_per_snp, fused_blocks
                );
                if (frc != 0) {
                    destroy_stage_events();
                    write_err(err_buf, err_cap, "Ascend C fused ztz fwd kernel failed in pcg (rc=" + std::to_string(frc) + ")");
                    return false;
                }
                if (ev_ok) ev_ok = (api.rtRecordEvent(ev1, ctx->stream) == ACL_SUCCESS);
                const uint32_t adj_acc = (slab_start > 0u) ? 1u : 0u;
                const int arc = api.bed2bitGemmAdjF32(
                    ctx->stream, d_packed, d_luts, d_ridx,
                    static_cast<const float*>(ctx->buf_t),
                    static_cast<float*>(ctx->buf_y),
                    slab_start, cur_m, n, k, bytes_per_snp, fused_blocks, adj_acc
                );
                if (arc != 0) {
                    destroy_stage_events();
                    write_err(err_buf, err_cap, "Ascend C fused ztz adj kernel failed in pcg (rc=" + std::to_string(arc) + ")");
                    return false;
                }
                if (ev_ok &&
                    api.rtRecordEvent(ev2, ctx->stream) == ACL_SUCCESS &&
                    api.rtSynchronizeEvent(ev2) == ACL_SUCCESS) {
                    float ms1 = 0.0f, ms2 = 0.0f;
                    if (api.rtEventElapsedTime(&ms1, ev0, ev1) == ACL_SUCCESS &&
                        api.rtEventElapsedTime(&ms2, ev1, ev2) == ACL_SUCCESS) {
                        stage_mm1_ms += static_cast<double>(ms1);
                        stage_mm2_ms += static_cast<double>(ms2);
                        ++timed_slabs;
                    }
                }
            }
            destroy_stage_events();
            if (pcg_ztz_timing) {
                const bool stage_complete = has_stage_events && (timed_slabs == n_slabs);
                if (!stage_complete) {
                    (void)api.rtSynchronizeStream(ctx->stream);
                }
                const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_t0).count();
                const char* mode_str = pcg_mode_label(force_fp32, is_verify);
                if (stage_complete) {
                    emit_ascend_notice(
                        0,
                        "[ascend_pcg] iter=%u mode=%s M=%u N=%u k=%u slab_cap=%u slabs=%u ztz_wall=%.2fms (fwd=%.2fms adj=%.2fms)",
                        cur_iter, mode_str, m_rows, n, k, slab_cap, n_slabs, wall_ms, stage_mm1_ms, stage_mm2_ms
                    );
                } else if (has_stage_events) {
                    emit_ascend_notice(
                        0,
                        "[ascend_pcg] iter=%u mode=%s M=%u N=%u k=%u slab_cap=%u slabs=%u ztz_wall=%.2fms (fwd=%.2fms adj=%.2fms incomplete=%u/%u)",
                        cur_iter, mode_str, m_rows, n, k, slab_cap, n_slabs, wall_ms, stage_mm1_ms, stage_mm2_ms, timed_slabs, n_slabs
                    );
                } else {
                    emit_ascend_notice(
                        0,
                        "[ascend_pcg] iter=%u mode=%s M=%u N=%u k=%u slab_cap=%u slabs=%u ztz_wall=%.2fms",
                        cur_iter, mode_str, m_rows, n, k, slab_cap, n_slabs, wall_ms
                    );
                }
            }
            return true;
        }
        bool y_in_tmp2 = false;
        const double q_gain = (fp16_mm2_f32_state < 0) ? 1.0 : 4.0;
        double cur_t_inv_scale = (iter_fp16 && fp16_mm2_f32_state < 0)
            ? compute_t_inv_scale(q_gain)
            : 1.0;
        if (iter_fp16) {
            // Per-column L2 normalization of Q before casting to FP16 prevents both
            // underflow near PCG convergence and overflow in T = Z*Q (|T| <= q_gain*sqrt(N)).
            const double inv_q_gain = 1.0 / q_gain;
            if (!run_mul(ten_v, ten_v, ten_tmp1) || !run_reduce_sum_to_host(ten_tmp1, h_q_norm2)) {
                destroy_stage_events();
                return false;
            }
            for (uint32_t c = 0u; c < k; ++c) {
                const double norm_q = std::sqrt(std::max<double>(0.0, static_cast<double>(h_q_norm2[c])));
                if (std::isfinite(norm_q) && norm_q > 1e-30) {
                    h_fp16_scale[c] = static_cast<float>((norm_q * inv_q_gain) / cur_t_inv_scale);
                    h_fp16_inv_scale[c] = static_cast<float>(q_gain / norm_q);
                } else {
                    h_fp16_scale[c] = 0.0f;
                    h_fp16_inv_scale[c] = 0.0f;
                }
            }
            if (!check_acl(api.rtMemcpyAsync(d_k_scalar, raw_k_bytes, h_fp16_inv_scale.data(), raw_k_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D pcg fp16 inv_scale", err_buf, err_cap) ||
                !run_mul(ten_v, ten_k_scalar, ten_tmp1) ||
                !run_cast(ten_tmp1, ACL_FLOAT16, ten_v_f16) ||
                !ensure_t_scale_f16(cur_t_inv_scale)) {
                destroy_stage_events();
                return false;
            }
        }
        for (uint32_t slab_start = 0u; slab_start < m_rows; slab_start += cur_slab_cap) {
            const uint32_t cur_m = std::min(cur_slab_cap, m_rows - slab_start);
            bool ev_ok = has_stage_events && (api.rtRecordEvent(ev0, ctx->stream) == ACL_SUCCESS);
            aclTensor* ten_z = nullptr;
            aclTensor* ten_zt = nullptr;
            aclTensor* ten_t = nullptr;
            bool own_tensors = true;
            if (use_dense) {
                const int64_t off = static_cast<int64_t>(slab_start) * static_cast<int64_t>(n);
                ten_z = make_2d_tensor(api, const_cast<void*>(mat->buf_dense_f32), cur_m, n, ACL_FLOAT, false, m_rows, n, off);
                ten_zt = make_2d_tensor(api, const_cast<void*>(mat->buf_dense_f32), cur_m, n, ACL_FLOAT, true, m_rows, n, off);
                ten_t = make_2d_tensor(api, ctx->buf_t, cur_m, k, ACL_FLOAT, false, cur_m, k, 0);
            } else {
                const int urc = iter_fp16
                    ? api.unpackBed2BitF16(
                        ctx->stream,
                        static_cast<const uint8_t*>(mat->d_packed),
                        static_cast<const float*>(mat->d_luts),
                        static_cast<const uint32_t*>(mat->d_row_idx),
                        ctx->buf_panel,
                        slab_start, cur_m, n, bytes_per_snp, fused_blocks
                    )
                    : api.unpackBed2BitF32(
                        ctx->stream,
                        static_cast<const uint8_t*>(mat->d_packed),
                        static_cast<const float*>(mat->d_luts),
                        static_cast<const uint32_t*>(mat->d_row_idx),
                        static_cast<float*>(ctx->buf_panel),
                        slab_start, cur_m, n, bytes_per_snp, fused_blocks
                    );
                if (urc != 0) {
                    destroy_stage_events();
                    write_err(err_buf, err_cap, "Ascend C unpack kernel failed in pcg (rc=" + std::to_string(urc) + ")");
                    return false;
                }
                if (cur_m == cur_slab_cap) {
                    if (use_hbm_unpack_fp16 && force_fp32) {
                        ten_z = ten_z_f32_full;
                        ten_zt = ten_zt_f32_full;
                        ten_t = ten_t_f32_full;
                    } else {
                        ten_z = ten_z_full;
                        ten_zt = ten_zt_full;
                        ten_t = ten_t_full;
                    }
                    own_tensors = false;
                } else {
                    ten_z = make_2d_tensor(api, ctx->buf_panel, cur_m, n, cur_panel_dtype, false, cur_m, n, 0);
                    ten_zt = make_2d_tensor(api, ctx->buf_panel, cur_m, n, cur_panel_dtype, true, cur_m, n, 0);
                    ten_t = make_2d_tensor(api, ctx->buf_t, cur_m, k, cur_panel_dtype, false, cur_m, k, 0);
                }
            }
            if (ev_ok) ev_ok = (api.rtRecordEvent(ev1, ctx->stream) == ACL_SUCCESS);
            if (!ten_z || !ten_zt || !ten_t) {
                if (own_tensors) {
                    if (ten_z) api.destroyTensor(ten_z);
                    if (ten_zt) api.destroyTensor(ten_zt);
                    if (ten_t) api.destroyTensor(ten_t);
                }
                destroy_stage_events();
                write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for slab in pcg");
                return false;
            }
            const bool ok1 = run_mm_op(
                api, ctx->device_id, ctx->stream, ctx->stream_poisoned, ctx->buf_workspace, ctx->cap_workspace,
                ten_z, iter_fp16 ? ten_v_f16 : ten_v, ten_t, false, ctx->cube_math_type, err_buf, err_cap, 0u
            );
            if (ok1 && ev_ok) ev_ok = (api.rtRecordEvent(ev2, ctx->stream) == ACL_SUCCESS);
            bool ok2 = false;
            if (iter_fp16) {
                bool mm2_done = false;
                if (ok1 && fp16_mm2_f32_state == 0) {
                    aclnnStatus probe_st = ACL_SUCCESS;
                    bool ws_failed = false;
                    if (try_mm_f32_probe(ten_zt, ten_t, ten_y, probe_st, ws_failed)) {
                        fp16_mm2_f32_state = 1;
                        y_in_tmp2 = false;
                        ok2 = true;
                        mm2_done = true;
                    } else if (ws_failed || ctx->stream_poisoned) {
                        ok2 = false;
                        mm2_done = true;
                    } else {
                        fp16_mm2_f32_state = -1;
                        emit_ascend_notice(
                            0,
                            "[ascend_pcg] aclnnMm(fp16,fp16->fp32) unavailable (status=%d); using scaled fp16 MM2 with per-slab fp32 accumulation",
                            static_cast<int>(probe_st)
                        );
                        cur_t_inv_scale = compute_t_inv_scale(q_gain);
                        if (cur_t_inv_scale < 1.0) {
                            for (uint32_t c = 0u; c < k; ++c) {
                                h_fp16_scale[c] = static_cast<float>(static_cast<double>(h_fp16_scale[c]) / cur_t_inv_scale);
                            }
                        }
                        if (!ensure_t_scale_f16(cur_t_inv_scale)) {
                            ok2 = false;
                            mm2_done = true;
                        }
                    }
                }
                if (!mm2_done && ok1) {
                    if (fp16_mm2_f32_state > 0) {
                        if (slab_start == 0u) {
                            ok2 = run_mm_op(
                                api, ctx->device_id, ctx->stream, ctx->stream_poisoned, ctx->buf_workspace, ctx->cap_workspace,
                                ten_zt, ten_t, ten_y, false, ctx->cube_math_type, err_buf, err_cap, 0u
                            );
                            y_in_tmp2 = false;
                        } else {
                            ok2 = run_mm_op(
                                api, ctx->device_id, ctx->stream, ctx->stream_poisoned, ctx->buf_workspace, ctx->cap_workspace,
                                ten_zt, ten_t, ten_tmp1, false, ctx->cube_math_type, err_buf, err_cap, 0u
                            ) && run_add(y_in_tmp2 ? ten_tmp2 : ten_y, ten_tmp1, sc_one, y_in_tmp2 ? ten_y : ten_tmp2);
                            y_in_tmp2 = !y_in_tmp2;
                        }
                    } else {
                        const aclTensor* mm2_t = ten_t;
                        aclTensor* temp_t_scaled = nullptr;
                        bool scale_ok = true;
                        if (cur_t_inv_scale < 1.0) {
                            aclTensor* dst_t_scaled = (cur_m == slab_cap)
                                ? ten_t_scaled_full
                                : (temp_t_scaled = make_2d_tensor(api, d_t_scaled, cur_m, k, ACL_FLOAT16, false, cur_m, k, 0));
                            if (!dst_t_scaled) {
                                write_err(err_buf, err_cap, "Ascend aclCreateTensor failed for scaled slab T in pcg");
                                scale_ok = false;
                            } else {
                                scale_ok = run_mul(ten_t, ten_t_scale_f16, dst_t_scaled);
                                mm2_t = dst_t_scaled;
                            }
                        }
                        ok2 = scale_ok && run_mm_op(
                            api, ctx->device_id, ctx->stream, ctx->stream_poisoned, ctx->buf_workspace, ctx->cap_workspace,
                            ten_zt, mm2_t, ten_y_slab_f16, false, ctx->cube_math_type, err_buf, err_cap, 0u
                        );
                        if (temp_t_scaled) {
                            api.destroyTensor(temp_t_scaled);
                        }
                        if (ok2) {
                            if (slab_start == 0u) {
                                ok2 = run_cast(ten_y_slab_f16, ACL_FLOAT, ten_y);
                                y_in_tmp2 = false;
                            } else {
                                ok2 = run_cast(ten_y_slab_f16, ACL_FLOAT, ten_tmp1)
                                    && run_add(y_in_tmp2 ? ten_tmp2 : ten_y, ten_tmp1, sc_one, y_in_tmp2 ? ten_y : ten_tmp2);
                                y_in_tmp2 = !y_in_tmp2;
                            }
                        }
                    }
                }
            } else {
                ok2 = ok1 && run_mm_op(
                    api, ctx->device_id, ctx->stream, ctx->stream_poisoned, ctx->buf_workspace, ctx->cap_workspace,
                    ten_zt, ten_t, ten_y, slab_start > 0u, ctx->cube_math_type, err_buf, err_cap, 0u
                );
            }
            if (ok2 && ev_ok &&
                api.rtRecordEvent(ev3, ctx->stream) == ACL_SUCCESS &&
                api.rtSynchronizeEvent(ev3) == ACL_SUCCESS) {
                float ms0 = 0.0f, ms1 = 0.0f, ms2 = 0.0f;
                if (api.rtEventElapsedTime(&ms0, ev0, ev1) == ACL_SUCCESS &&
                    api.rtEventElapsedTime(&ms1, ev1, ev2) == ACL_SUCCESS &&
                    api.rtEventElapsedTime(&ms2, ev2, ev3) == ACL_SUCCESS) {
                    stage_unpack_ms += static_cast<double>(ms0);
                    stage_mm1_ms += static_cast<double>(ms1);
                    stage_mm2_ms += static_cast<double>(ms2);
                    ++timed_slabs;
                }
            }
            if (own_tensors) {
                api.destroyTensor(ten_z);
                api.destroyTensor(ten_zt);
                api.destroyTensor(ten_t);
            }
            if (!ok2) {
                destroy_stage_events();
                return false;
            }
        }
        if (iter_fp16) {
            if (!check_acl(api.rtMemcpyAsync(d_k_scalar, raw_k_bytes, h_fp16_scale.data(), raw_k_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D pcg fp16 scale", err_buf, err_cap)) {
                destroy_stage_events();
                return false;
            }
            if (y_in_tmp2) {
                if (!run_mul(ten_tmp2, ten_k_scalar, ten_y)) {
                    destroy_stage_events();
                    return false;
                }
            } else {
                if (!run_mul(ten_y, ten_k_scalar, ten_tmp2) ||
                    !check_acl(api.rtMemcpyAsync(ctx->buf_y, raw_vec_bytes, d_tmp2, raw_vec_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx->stream), "D2D pcg fp16 y", err_buf, err_cap)) {
                    destroy_stage_events();
                    return false;
                }
            }
        }
        destroy_stage_events();
        if (track_wall) {
            const bool stage_complete = has_stage_events && (timed_slabs == n_slabs);
            if (!stage_complete) {
                (void)api.rtSynchronizeStream(ctx->stream);
            }
            const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_t0).count();
            if (is_verify) {
                pcg_fp32_verify_ms += wall_ms;
                ++pcg_fp32_verify_calls;
            } else if (force_fp32) {
                pcg_fp32_refine_ms += wall_ms;
                ++pcg_fp32_refine_calls;
            }
            if (pcg_ztz_timing) {
                const double panel_mib = static_cast<double>(panel_bytes) / (1024.0 * 1024.0);
                const char* mode_str = pcg_mode_label(force_fp32, is_verify);
                if (stage_complete) {
                    emit_ascend_notice(
                        0,
                        "[ascend_pcg] iter=%u mode=%s M=%u N=%u k=%u slab_cap=%u panel=%.1fMiB slabs=%u ztz_wall=%.2fms (unpack=%.2fms mm1=%.2fms mm2=%.2fms)",
                        cur_iter, mode_str, m_rows, n, k, cur_slab_cap, panel_mib, n_slabs, wall_ms, stage_unpack_ms, stage_mm1_ms, stage_mm2_ms
                    );
                } else if (has_stage_events) {
                    emit_ascend_notice(
                        0,
                        "[ascend_pcg] iter=%u mode=%s M=%u N=%u k=%u slab_cap=%u panel=%.1fMiB slabs=%u ztz_wall=%.2fms (unpack=%.2fms mm1=%.2fms mm2=%.2fms incomplete=%u/%u)",
                        cur_iter, mode_str, m_rows, n, k, cur_slab_cap, panel_mib, n_slabs, wall_ms, stage_unpack_ms, stage_mm1_ms, stage_mm2_ms, timed_slabs, n_slabs
                    );
                } else {
                    emit_ascend_notice(
                        0,
                        "[ascend_pcg] iter=%u mode=%s M=%u N=%u k=%u slab_cap=%u panel=%.1fMiB slabs=%u ztz_wall=%.2fms",
                        cur_iter, mode_str, m_rows, n, k, cur_slab_cap, panel_mib, n_slabs, wall_ms
                    );
                }
            }
        }
        return true;
    };

    std::vector<float> h_k_out(k, 0.0f);
    std::vector<float> h_k_scalar(k, 0.0f);
    std::vector<float> h_k_active(k, 0.0f);
    std::vector<uint8_t> h_step_ok(k, 0u);
    // Encoded in out_converged[c]: 0=max_iter_reached, 1=converged, 2=residual_stagnation, 3=restart_limit_reached
    std::vector<uint8_t> h_stop_code(k, 0u);
    std::vector<double> h_prev_verify_res(k, std::numeric_limits<double>::infinity());
    constexpr uint32_t MAX_FP32_RESIDUAL_RESTARTS = 3u;
    uint32_t fp32_restarts = 0u;
    const uint32_t report_every = std::max<uint32_t>(1u, step_iters);

    if (use_tiled_fused) {
        const auto t_rep0 = std::chrono::steady_clock::now();
        if (repack_packed_layout(true, m_rows)) {
            packed_is_ntiled = true;
            pcg_fwd_repack_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_rep0).count();
            if (pcg_ztz_timing) {
                emit_ascend_notice(
                    0,
                    "[ascend_pcg] N-tiled superblock repack M=%u N=%u super_m=%u wall=%.2fms",
                    m_rows, n, tiled_super_m, pcg_fwd_repack_ms
                );
            }
        } else {
            if (ctx->stream_poisoned) {
                write_err(err_buf, err_cap, "Ascend N-tiled superblock repack failed and rollback could not restore row-major layout");
                cleanup();
                return -7;
            }
            use_tiled_fused = false;
            emit_ascend_notice(
                1,
                "[ascend_pcg] N-tiled superblock repack failed (M=%u N=%u super_m=%u); falling back to row-major fused ZTZ",
                m_rows, n, tiled_super_m
            );
        }
    }

    for (uint32_t it = 0u; it < max_iter; ++it) {
        const uint32_t cur_iter = it + 1u;

        // 1. Center p -> q (ctx->buf_v)
        if (!run_reduce_sum_to_host(ten_p, h_k_out)) return fail_drain(-7);
        for (uint32_t c = 0u; c < k; ++c) {
            h_k_active[c] = (h_active[c] != 0u) ? 1.0f : 0.0f;
            h_k_scalar[c] = (h_active[c] != 0u)
                ? static_cast<float>(-static_cast<double>(h_k_out[c]) * h_inv_n[c])
                : 0.0f;
        }
        if (!check_acl(api.rtMemcpyAsync(d_k_scalar, raw_k_bytes, h_k_scalar.data(), raw_k_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D pcg mean_p", err_buf, err_cap) ||
            !check_acl(api.rtMemcpyAsync(d_k_active, raw_k_bytes, h_k_active.data(), raw_k_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D pcg active_mask", err_buf, err_cap) ||
            !run_add(ten_p, ten_k_scalar, sc_one, ten_tmp1) ||
            !run_mul(ten_tmp1, ten_mask, ten_tmp2) ||
            !run_mul(ten_tmp2, ten_k_active, ten_v)) {
            return fail_drain(-7);
        }

        // 2. y = Z^T (Z * q) completely on NPU HBM
        if (!run_ztz_device(cur_iter, !active_fp16_mode)) return fail_drain(-7);

        // 3. u = y * mask, sum_u = sum(u)
        if (!run_mul(ten_y, ten_mask, ten_tmp1) ||
            !run_reduce_sum_to_host(ten_tmp1, h_k_out)) {
            return fail_drain(-7);
        }
        for (uint32_t c = 0u; c < k; ++c) {
            if (h_active[c] != 0u) {
                const double sum_u = static_cast<double>(h_k_out[c]);
                if (!std::isfinite(sum_u)) {
                    emit_ascend_notice(
                        1,
                        "[ascend_pcg] non-finite sum_u at iter=%u col=%u (mode=%s); aborting device PCG for host FP32 fallback",
                        cur_iter, c, pcg_mode_label()
                    );
                    write_err(
                        err_buf, err_cap,
                        "Ascend resident PCG numerical overflow (non-finite sum_u at iter=" + std::to_string(cur_iter) +
                        ", col=" + std::to_string(c) + ")"
                    );
                    return fail_drain(-8);
                }
                h_k_scalar[c] = static_cast<float>(-sum_u * h_inv_n[c]);
            } else {
                h_k_scalar[c] = 0.0f;
            }
        }

        // 4. ap = (u - mean_u) * mask + lam * p, denom = <p, ap>
        if (!check_acl(api.rtMemcpyAsync(d_k_scalar, raw_k_bytes, h_k_scalar.data(), raw_k_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D pcg mean_u", err_buf, err_cap) ||
            !run_add(ten_tmp1, ten_k_scalar, sc_one, ten_tmp2) ||
            !run_mul(ten_tmp2, ten_mask, ten_tmp1) ||
            !run_mul(ten_p, ten_k_lam, ten_tmp2) ||
            !run_add(ten_tmp1, ten_tmp2, sc_one, ten_ap) ||
            !run_mul(ten_p, ten_ap, ten_tmp1) ||
            !run_reduce_sum_to_host(ten_tmp1, h_k_out)) {
            return fail_drain(-7);
        }

        // 5. Compute alpha in f64 on host
        uint32_t any_step_ok = 0u;
        for (uint32_t c = 0u; c < k; ++c) {
            if (h_active[c] == 0u) {
                h_step_ok[c] = 0u;
                h_k_scalar[c] = 0.0f;
                continue;
            }
            const double denom = static_cast<double>(h_k_out[c]);
            if (!std::isfinite(denom)) {
                emit_ascend_notice(
                    1,
                    "[ascend_pcg] non-finite denom at iter=%u col=%u (mode=%s); aborting device PCG for host FP32 fallback",
                    cur_iter, c, pcg_mode_label()
                );
                write_err(
                    err_buf, err_cap,
                    "Ascend resident PCG numerical overflow (non-finite denom at iter=" + std::to_string(cur_iter) +
                    ", col=" + std::to_string(c) + ")"
                );
                return fail_drain(-8);
            }
            if (denom <= tiny) {
                h_active[c] = 0u;
                h_step_ok[c] = 0u;
                h_stop_code[c] = 2u;
                h_k_scalar[c] = 0.0f;
            } else {
                h_k_scalar[c] = static_cast<float>(h_rz_old[c] / denom);
                h_step_ok[c] = 1u;
                any_step_ok = 1u;
            }
        }

        if (any_step_ok != 0u) {
            // 6. Update x += alpha * p, r -= alpha * ap, rz_new = <r, r>
            if (!check_acl(api.rtMemcpyAsync(d_k_scalar, raw_k_bytes, h_k_scalar.data(), raw_k_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D pcg alpha", err_buf, err_cap) ||
                !run_mul(ten_p, ten_k_scalar, ten_tmp1) ||
                !run_add(ten_x, ten_tmp1, sc_one, ten_tmp2)) {
                return fail_drain(-7);
            }
            std::swap(d_x, d_tmp2);
            std::swap(ten_x, ten_tmp2);
            if (!run_mul(ten_ap, ten_k_scalar, ten_tmp1) ||
                !run_add(ten_r, ten_tmp1, sc_neg_one, ten_tmp2)) {
                return fail_drain(-7);
            }
            std::swap(d_r, d_tmp2);
            std::swap(ten_r, ten_tmp2);
            if (!run_mul(ten_r, ten_r, ten_tmp1) ||
                !run_reduce_sum_to_host(ten_tmp1, h_k_out)) {
                return fail_drain(-7);
            }

            // 7. Convergence check & beta in f64 on host
            for (uint32_t c = 0u; c < k; ++c) {
                if (h_step_ok[c] == 0u) {
                    h_k_scalar[c] = 0.0f;
                    continue;
                }
                const double rz_new = static_cast<double>(h_k_out[c]);
                if (!std::isfinite(rz_new)) {
                    emit_ascend_notice(
                        1,
                        "[ascend_pcg] non-finite rz_new at iter=%u col=%u (mode=%s); aborting device PCG for host FP32 fallback",
                        cur_iter, c, pcg_mode_label()
                    );
                    write_err(
                        err_buf, err_cap,
                        "Ascend resident PCG numerical overflow (non-finite rz_new at iter=" + std::to_string(cur_iter) +
                        ", col=" + std::to_string(c) + ")"
                    );
                    return fail_drain(-8);
                }
                const double rel_res = (rz_new >= 0.0)
                    ? std::max(std::sqrt(rz_new) / h_denom_b[c], 0.0)
                    : std::nan("");
                h_rel_res[c] = rel_res;
                h_iters[c] = cur_iter;
                const double iter_tol = active_fp16_mode ? fp16_switch_tol : tol;
                if (std::isfinite(rel_res) && rel_res <= iter_tol) {
                    if (rel_res <= tol) {
                        h_converged[c] = 1u;
                        h_stop_code[c] = 1u;
                    } else {
                        h_converged[c] = 0u;
                        h_stop_code[c] = 0u;
                    }
                    h_active[c] = 0u;
                    h_k_scalar[c] = 0.0f;
                } else if (rz_new <= tiny) {
                    h_active[c] = 0u;
                    h_stop_code[c] = 2u;
                    h_k_scalar[c] = 0.0f;
                } else {
                    const double old_safe = (h_rz_old[c] > tiny) ? h_rz_old[c] : tiny;
                    h_k_scalar[c] = static_cast<float>(rz_new / old_safe);
                    h_rz_old[c] = rz_new;
                }
            }
        }

        uint32_t still_active = 0u;
        double cur_max_res = 0.0;
        for (uint32_t c = 0u; c < k; ++c) {
            if (h_active[c] != 0u) {
                still_active = 1u;
                if (h_rel_res[c] > cur_max_res) cur_max_res = h_rel_res[c];
            }
        }
        bool restarted_from_verify = false;
        if (still_active == 0u || cur_iter == max_iter) {
            // Verify true FP32 residual r_true = b - A_fp32(x) for all Ascend PCG paths
            // (FP16, FP32 refinement, and pure FP32) before accepting convergence, because
            // recursive PCG residuals can drift below tol on ill-conditioned systems.
            bool any_to_verify = false;
            for (uint32_t c = 0u; c < k; ++c) {
                if (h_iters[c] > 0u) {
                    any_to_verify = true;
                    break;
                }
            }
            if (any_to_verify) {
                if (!run_reduce_sum_to_host(ten_x, h_k_out)) return fail_drain(-7);
                for (uint32_t c = 0u; c < k; ++c) {
                    const bool vcol = (h_iters[c] > 0u);
                    h_k_active[c] = vcol ? 1.0f : 0.0f;
                    h_k_scalar[c] = vcol
                        ? static_cast<float>(-static_cast<double>(h_k_out[c]) * h_inv_n[c])
                        : 0.0f;
                }
                if (!check_acl(api.rtMemcpyAsync(d_k_scalar, raw_k_bytes, h_k_scalar.data(), raw_k_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D pcg verify mean_x", err_buf, err_cap) ||
                    !check_acl(api.rtMemcpyAsync(d_k_active, raw_k_bytes, h_k_active.data(), raw_k_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D pcg verify active", err_buf, err_cap) ||
                    !run_add(ten_x, ten_k_scalar, sc_one, ten_tmp1) ||
                    !run_mul(ten_tmp1, ten_mask, ten_tmp2) ||
                    !run_mul(ten_tmp2, ten_k_active, ten_v) ||
                    !run_ztz_device(cur_iter, /*force_fp32=*/true, /*is_verify=*/true) ||
                    !run_mul(ten_y, ten_mask, ten_tmp1) ||
                    !run_reduce_sum_to_host(ten_tmp1, h_k_out)) {
                    return fail_drain(-7);
                }
                for (uint32_t c = 0u; c < k; ++c) {
                    if (h_iters[c] > 0u) {
                        const double sum_u = static_cast<double>(h_k_out[c]);
                        if (!std::isfinite(sum_u)) {
                            emit_ascend_notice(
                                1,
                                "[ascend_pcg] non-finite FP32 verify sum_u at iter=%u col=%u; aborting for host FP32 fallback",
                                cur_iter, c
                            );
                            write_err(
                                err_buf, err_cap,
                                "Ascend resident PCG FP32 true-residual check non-finite sum_u at iter=" + std::to_string(cur_iter) +
                                ", col=" + std::to_string(c)
                            );
                            return fail_drain(-8);
                        }
                        h_k_scalar[c] = static_cast<float>(-sum_u * h_inv_n[c]);
                    } else {
                        h_k_scalar[c] = 0.0f;
                    }
                }
                if (!check_acl(api.rtMemcpyAsync(d_k_scalar, raw_k_bytes, h_k_scalar.data(), raw_k_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D pcg verify mean_u", err_buf, err_cap) ||
                    !run_add(ten_tmp1, ten_k_scalar, sc_one, ten_tmp2) ||
                    !run_mul(ten_tmp2, ten_mask, ten_tmp1) ||
                    !run_mul(ten_x, ten_k_lam, ten_tmp2) ||
                    !run_add(ten_tmp1, ten_tmp2, sc_one, ten_ap) ||
                    !check_acl(api.rtMemcpyAsync(d_tmp2, raw_vec_bytes, h_b.data(), raw_vec_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D pcg verify b", err_buf, err_cap) ||
                    !run_add(ten_tmp2, ten_ap, sc_neg_one, ten_tmp1) ||
                    !run_mul(ten_tmp1, ten_mask, ten_tmp2)) {
                    return fail_drain(-7);
                }
                std::swap(d_r, d_tmp2);
                std::swap(ten_r, ten_tmp2);
                if (!run_mul(ten_r, ten_r, ten_tmp1) ||
                    !run_reduce_sum_to_host(ten_tmp1, h_k_out)) {
                    return fail_drain(-7);
                }
                bool any_unconverged = false;
                bool any_stagnated = false;
                double max_unconv_res = 0.0;
                still_active = 0u;
                cur_max_res = 0.0;
                for (uint32_t c = 0u; c < k; ++c) {
                    if (h_iters[c] == 0u) {
                        continue;
                    }
                    const double rz_true = static_cast<double>(h_k_out[c]);
                    if (!std::isfinite(rz_true) || rz_true < 0.0) {
                        emit_ascend_notice(
                            1,
                            "[ascend_pcg] non-finite FP32 true residual at iter=%u col=%u; aborting for host FP32 fallback",
                            cur_iter, c
                        );
                        write_err(
                            err_buf, err_cap,
                            "Ascend resident PCG FP32 true-residual check non-finite rz_true at iter=" + std::to_string(cur_iter) +
                            ", col=" + std::to_string(c)
                        );
                        return fail_drain(-8);
                    }
                    const double rel_res_true = std::max(std::sqrt(rz_true) / h_denom_b[c], 0.0);
                    h_rel_res[c] = rel_res_true;
                    if (rel_res_true <= tol) {
                        h_converged[c] = 1u;
                        h_stop_code[c] = 1u;
                        h_active[c] = 0u;
                        h_prev_verify_res[c] = rel_res_true;
                    } else {
                        any_unconverged = true;
                        if (rel_res_true > max_unconv_res) max_unconv_res = rel_res_true;
                        h_converged[c] = 0u;
                        const bool stagnated = !active_fp16_mode
                            && std::isfinite(h_prev_verify_res[c])
                            && (rel_res_true >= h_prev_verify_res[c] * 0.98);
                        if (stagnated || rz_true <= tiny) {
                            if (stagnated) any_stagnated = true;
                            h_stop_code[c] = 2u;
                            h_active[c] = 0u;
                        } else {
                            h_prev_verify_res[c] = rel_res_true;
                            h_active[c] = 1u;
                            h_rz_old[c] = rz_true;
                            still_active = 1u;
                        }
                    }
                    if (h_active[c] != 0u && rel_res_true > cur_max_res) {
                        cur_max_res = rel_res_true;
                    }
                }
                if (still_active != 0u && cur_iter < max_iter) {
                    if (active_fp16_mode) {
                        active_fp16_mode = false;
                        restarted_from_verify = true;
                        if (!check_acl(api.rtMemcpyAsync(d_p, raw_vec_bytes, d_r, raw_vec_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx->stream), "D2D pcg refine p=r", err_buf, err_cap)) {
                            return fail_drain(-7);
                        }
                        emit_ascend_notice(
                            1,
                            "[ascend_pcg] FP16->FP32 switch at iter=%u (switch_tol=%.3e, max_true_rel_res=%.3e, target_tol=%.3e); starting exact FP32 device PCG refinement",
                            cur_iter, fp16_switch_tol, cur_max_res, tol
                        );
                    } else if (fp32_restarts < MAX_FP32_RESIDUAL_RESTARTS) {
                        ++fp32_restarts;
                        restarted_from_verify = true;
                        if (!check_acl(api.rtMemcpyAsync(d_p, raw_vec_bytes, d_r, raw_vec_bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx->stream), "D2D pcg restart p=r", err_buf, err_cap)) {
                            return fail_drain(-7);
                        }
                        emit_ascend_notice(
                            1,
                            "[ascend_pcg] FP32 true-residual check exceeded tol at iter=%u (max_true_rel_res=%.3e > tol=%.3e); restarting with exact residual (%u/%u)",
                            cur_iter, cur_max_res, tol, fp32_restarts, MAX_FP32_RESIDUAL_RESTARTS
                        );
                    } else {
                        for (uint32_t c = 0u; c < k; ++c) {
                            if (h_converged[c] == 0u && h_active[c] != 0u) {
                                h_stop_code[c] = 3u;
                            }
                            h_active[c] = 0u;
                        }
                        still_active = 0u;
                        emit_ascend_notice(
                            1,
                            "[ascend_pcg] FP32 true-residual check still above tol after %u restarts at iter=%u (max_true_rel_res=%.3e > tol=%.3e); stopping with converged=false",
                            fp32_restarts, cur_iter, max_unconv_res, tol
                        );
                    }
                } else if (any_unconverged) {
                    for (uint32_t c = 0u; c < k; ++c) {
                        if (h_converged[c] == 0u && h_stop_code[c] != 2u && h_stop_code[c] != 3u) {
                            h_stop_code[c] = 0u;
                        }
                        h_active[c] = 0u;
                    }
                    still_active = 0u;
                    emit_ascend_notice(
                        1,
                        "[ascend_pcg] true-residual check did not reach tol at iter=%u/%u (max_true_rel_res=%.3e > tol=%.3e, stagnated=%u, restarts=%u/%u); stopping with converged=false",
                        cur_iter, max_iter, max_unconv_res, tol, any_stagnated ? 1u : 0u, fp32_restarts, MAX_FP32_RESIDUAL_RESTARTS
                    );
                }
            }
        }
        if (still_active == 0u) {
            for (uint32_t c = 0u; c < k; ++c) {
                if (h_rel_res[c] > cur_max_res) cur_max_res = h_rel_res[c];
            }
        }
        if (pcg_ztz_timing) {
            uint32_t n_active = 0u;
            for (uint32_t c = 0u; c < k; ++c) {
                if (h_active[c] != 0u) ++n_active;
            }
            emit_ascend_notice(
                0,
                "[ascend_pcg_res] iter=%u mode=%s active=%u max_rel_res=%.6e switch_tol=%.3e",
                cur_iter, pcg_mode_label(), n_active, cur_max_res, fp16_switch_tol
            );
        }
        const bool should_report = (still_active == 0u) || (cur_iter == max_iter) || ((cur_iter % report_every) == 0u);
        if (progress_cb != nullptr && should_report) {
            if (progress_cb(progress_user, cur_iter, cur_max_res, still_active == 0u ? 1u : 0u) != 0) {
                if (!cleanup()) {
                    write_err(err_buf, err_cap, "PCG cancelled by progress callback; failed to restore packed 2-bit HBM layout");
                } else {
                    write_err(err_buf, err_cap, "PCG cancelled by progress callback");
                }
                if (pcg_ztz_timing || use_tiled_fused_refine_req) {
                    emit_ascend_notice(
                        0,
                        "[ascend_pcg_summary] status=cancelled fused_refine=%u fwd_repack=%.2fms fp32_verify=%.2fms(%u) fp32_refine=%.2fms(%u) rev_repack=%.2fms",
                        use_tiled_fused_refine ? 1u : 0u, pcg_fwd_repack_ms, pcg_fp32_verify_ms, pcg_fp32_verify_calls, pcg_fp32_refine_ms, pcg_fp32_refine_calls, pcg_rev_repack_ms
                    );
                }
                return -8;
            }
        }
        if (still_active == 0u) {
            break;
        }
        if (cur_iter < max_iter && !restarted_from_verify) {
            // 8. Update p = r + beta * p
            if (!check_acl(api.rtMemcpyAsync(d_k_scalar, raw_k_bytes, h_k_scalar.data(), raw_k_bytes, ACL_MEMCPY_HOST_TO_DEVICE, ctx->stream), "H2D pcg beta", err_buf, err_cap) ||
                !run_mul(ten_p, ten_k_scalar, ten_tmp1) ||
                !run_add(ten_r, ten_tmp1, sc_one, ten_tmp2)) {
                return fail_drain(-7);
            }
            std::swap(d_p, d_tmp2);
            std::swap(ten_p, ten_tmp2);
        }
    }

    // Final D2H of x.
    if (!check_acl(api.rtMemcpyAsync(ctx->host_y, raw_vec_bytes, d_x, raw_vec_bytes, ACL_MEMCPY_DEVICE_TO_HOST, ctx->stream), "D2H pcg x", err_buf, err_cap) ||
        !sync_stream_checked(api, ctx->stream, ctx->stream_poisoned, "sync D2H pcg x", err_buf, err_cap)) {
        return fail_drain(-8);
    }
    const float* x_src = static_cast<const float*>(ctx->host_y);
    if (col_major && k > 1u) {
        for (uint32_t s = 0u; s < n; ++s) {
            float* dst_row = out_x_rm + static_cast<size_t>(s) * static_cast<size_t>(k);
            for (uint32_t c = 0u; c < k; ++c) {
                dst_row[c] = x_src[static_cast<size_t>(c) * static_cast<size_t>(n) + static_cast<size_t>(s)];
            }
        }
    } else {
        std::memcpy(out_x_rm, x_src, raw_vec_bytes);
    }
    for (uint32_t c = 0u; c < k; ++c) {
        out_iters[c] = h_iters[c];
        out_converged[c] = (h_converged[c] != 0u) ? 1u : h_stop_code[c];
        out_rel_res[c] = h_rel_res[c];
    }
    if (!cleanup()) {
        write_err(
            err_buf,
            err_cap,
            "failed to restore packed 2-bit HBM layout from N-tiled after PCG; device stream poisoned"
        );
        return -9;
    }
    if (pcg_ztz_timing || use_tiled_fused_refine_req) {
        emit_ascend_notice(
            0,
            "[ascend_pcg_summary] status=ok fused_refine=%u fwd_repack=%.2fms fp32_verify=%.2fms(%u) fp32_refine=%.2fms(%u) rev_repack=%.2fms",
            use_tiled_fused_refine ? 1u : 0u, pcg_fwd_repack_ms, pcg_fp32_verify_ms, pcg_fp32_verify_calls, pcg_fp32_refine_ms, pcg_fp32_refine_calls, pcg_rev_repack_ms
        );
    }
    return 0;
}

} // extern "C"

#endif // __linux__
