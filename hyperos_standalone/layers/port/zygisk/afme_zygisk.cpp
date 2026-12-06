/*
 * Copyright (C) 2026 SharkSpace-HyperOS-Port
 * SPDX-License-Identifier: Apache-2.0
 *
 * Minimal Zygisk companion module for OpenGL ES Frame Generation (Option 2: GLES Layer ABI).
 *
 * Behaviour:
 *  - On non-armed processes (including system_server): does NOTHING and unloads immediately
 *    via DLCLOSE_MODULE_LIBRARY (0 B resident RAM, 0 hooks, Dumpable stays 0, global
 *    debug.gles.layers stays EMPTY across the entire OS).
 *  - On armed processes (matching /data/misc/framefx/armed/<uid> OR persist.sys.afme.app)
 *    when persist.sys.afme.enable == 1:
 *      1. Calls android::GraphicsEnv::getInstance().setDebugLayersGLES("libAFME_layer.so")
 *         in-process (so global debug.gles.layers remains "" and zygote64's preloadOpenGL()
 *         never latches LayerLoader::mInitialized = true at boot).
 *      2. Pulses prctl(PR_SET_DUMPABLE, 1) once in postAppSpecialize so stock HyperOS
 *         libEGL.so (GraphicsEnv::isDebuggable()) loads /data/local/debug/gles/libAFME_layer.so
 *         in the system linker namespace; libAFME_layer.so immediately restores
 *         PR_SET_DUMPABLE=0 inside AndroidGLESLayer_Initialize(), and this Zygisk module
 *         unloads via DLCLOSE_MODULE_LIBRARY.
 */

#include <android/log.h>
#include <dlfcn.h>
#include <sys/prctl.h>
#include <sys/system_properties.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

#include "zygisk.hpp"

#define ZLOGI(...) __android_log_print(ANDROID_LOG_INFO, "AFME-Zygisk", __VA_ARGS__)
#define ZLOGW(...) __android_log_print(ANDROID_LOG_WARN, "AFME-Zygisk", __VA_ARGS__)

namespace {

bool propEqualsOne(const char* key) {
    char val[PROP_VALUE_MAX] = {};
    return __system_property_get(key, val) > 0 && val[0] == '1' && val[1] == '\0';
}

// libc++ ABI v1 little-endian 64-bit SSO std::__1::basic_string<char> layout
// (verified against Android 12-17 / HyperOS 1-4 /system/lib64/libgraphicsenv.so).
// Using SSO (len <= 22) avoids any cross-DSO heap allocation / operator new/delete.
struct alignas(8) LibcxxSsoString {
    uint8_t tag;      // (len << 1) with bit 0 == 0 (short string mode)
    char data[23];    // null-terminated payload (max 22 chars)
};
static_assert(sizeof(LibcxxSsoString) == 24, "Unexpected 64-bit libc++ std::string size");

bool configureProcessGlesLayer(const char* layerName) {
    if (!layerName) return false;
    const size_t len = strlen(layerName);
    if (len == 0 || len > 22) return false;

    using PFN_GetInstance = void* (*)();
    using PFN_SetDebugLayersGLES = void (*)(void*, const LibcxxSsoString*);

    static constexpr const char* kSymGetInstance =
        "_ZN7android11GraphicsEnv11getInstanceEv";
    static constexpr const char* kSymSetDebugLayersGLES =
        "_ZN7android11GraphicsEnv18setDebugLayersGLESERKNSt3__112basic_stringIcNS1_11char_traitsIcEENS1_9allocatorIcEEEE";

    void* handle = RTLD_DEFAULT;
    auto getInstance = reinterpret_cast<PFN_GetInstance>(dlsym(handle, kSymGetInstance));
    auto setLayers = reinterpret_cast<PFN_SetDebugLayersGLES>(dlsym(handle, kSymSetDebugLayersGLES));
    if (!getInstance || !setLayers) {
        void* h = dlopen("libgraphicsenv.so", RTLD_NOLOAD | RTLD_NOW);
        if (!h) h = dlopen("/system/lib64/libgraphicsenv.so", RTLD_NOLOAD | RTLD_NOW);
        if (h) {
            if (!getInstance) {
                getInstance = reinterpret_cast<PFN_GetInstance>(dlsym(h, kSymGetInstance));
            }
            if (!setLayers) {
                setLayers = reinterpret_cast<PFN_SetDebugLayersGLES>(dlsym(h, kSymSetDebugLayersGLES));
            }
        }
    }
    if (!getInstance || !setLayers) {
        ZLOGW("GraphicsEnv symbols unavailable (get=%p set=%p)",
              reinterpret_cast<void*>(getInstance), reinterpret_cast<void*>(setLayers));
        return false;
    }

    void* envObj = getInstance();
    if (!envObj) return false;

    LibcxxSsoString sso = {};
    sso.tag = static_cast<uint8_t>(len << 1);
    memcpy(sso.data, layerName, len + 1);
    setLayers(envObj, &sso);
    return true;
}

bool matchAllowlistProp(const char* proc) {
    if (!proc || proc[0] == '\0') return false;
    char allow[PROP_VALUE_MAX] = {};
    if (__system_property_get("persist.sys.afme.app", allow) <= 0 || allow[0] == '\0') {
        return false;
    }
    const char* p = allow;
    while (*p) {
        while (*p == ',' || *p == ';' || *p == ' ' || *p == '\t') p++;
        if (!*p) break;
        const char* start = p;
        while (*p && *p != ',' && *p != ';' && *p != ' ' && *p != '\t') p++;
        const size_t len = static_cast<size_t>(p - start);
        if (len > 0 && strncmp(proc, start, len) == 0 &&
            (proc[len] == '\0' || proc[len] == ':')) {
            return true;
        }
    }
    return false;
}

bool isArmed(uid_t uid, const char* niceName) {
    // 1. Optional UID marker (/data/misc/framefx/armed/<uid>)
    char marker[96];
    snprintf(marker, sizeof(marker), "/data/misc/framefx/armed/%u", static_cast<unsigned>(uid));
    if (access(marker, F_OK) == 0) return true;

    // 2. SELinux-universal package allowlist (persist.sys.afme.app)
    return matchAllowlistProp(niceName);
}

class AfmeGlesPulseModule : public zygisk::ModuleBase {
public:
    void onLoad(zygisk::Api* api, JNIEnv* env) override {
        api_ = api;
        env_ = env;
    }

    void preAppSpecialize(zygisk::AppSpecializeArgs* args) override {
        // [SHARK-PATCH] v2.6-nexus Rev.5: Query /data/misc/framefx/armed/<uid> (chmod 0700 root:root)
        // during preAppSpecialize while still in Zygote's root context so root control state stays
        // isolated from untrusted_app processes after specialization (least-privilege hygiene).
        preArmed_ = false;
        if (!args || !propEqualsOne("persist.sys.afme.enable")) {
            return;
        }
        const uid_t appUid = static_cast<uid_t>(args->uid);
        const char* nameStr = nullptr;
        if (env_ && args->nice_name) {
            nameStr = env_->GetStringUTFChars(args->nice_name, nullptr);
        }
        preArmed_ = isArmed(appUid, nameStr);
        if (env_ && args->nice_name && nameStr) {
            env_->ReleaseStringUTFChars(args->nice_name, nameStr);
        }
    }

    void postAppSpecialize(const zygisk::AppSpecializeArgs* args) override {
        if (!api_) return;

        // Always unload this Zygisk .so right after postAppSpecialize (0 B resident RAM)
        api_->setOption(zygisk::Option::DLCLOSE_MODULE_LIBRARY);

        if (!args || !propEqualsOne("persist.sys.afme.enable")) {
            return;
        }

        const uid_t appUid = static_cast<uid_t>(args->uid);
        const char* nameStr = nullptr;
        if (env_ && args->nice_name) {
            nameStr = env_->GetStringUTFChars(args->nice_name, nullptr);
        }

        const bool armed = preArmed_ || isArmed(appUid, nameStr);
        if (armed) {
            // Configure GLES layer strictly for this process via GraphicsEnv (global
            // debug.gles.layers remains "" so zygote64 never latches LayerLoader::mInitialized
            // and unarmed apps never touch the layer).
            const bool layerSet = configureProcessGlesLayer("libAFME_layer.so");
            int dumpable = 0;
            if (layerSet) {
                // Brief pulse so libEGL LayerLoader::InitLayers() sees isDebuggable()==true
                // and loads /data/local/debug/gles/libAFME_layer.so in system namespace.
                // libAFME_layer.so resets PR_SET_DUMPABLE=0 immediately in
                // AndroidGLESLayer_Initialize().
                prctl(PR_SET_DUMPABLE, 1, 0, 0, 0);
                dumpable = prctl(PR_GET_DUMPABLE, 0, 0, 0, 0);
            }
            ZLOGI("Armed GLES layer+pulse [proc=%s uid=%u setLayers=%d dumpable=%d]",
                  nameStr ? nameStr : "?", static_cast<unsigned>(appUid),
                  layerSet ? 1 : 0, dumpable);
        }

        if (env_ && args->nice_name && nameStr) {
            env_->ReleaseStringUTFChars(args->nice_name, nameStr);
        }
    }

    void postServerSpecialize(const zygisk::ServerSpecializeArgs*) override {
        if (api_) {
            api_->setOption(zygisk::Option::DLCLOSE_MODULE_LIBRARY);
        }
    }

private:
    zygisk::Api* api_ = nullptr;
    JNIEnv* env_ = nullptr;
    bool preArmed_ = false;
};

}  // namespace

// Register with Zygisk API v4 first (universally supported by Magisk v26+, ZygiskNext,
// and ReZygisk — api_table/module_abi layout is identical to v5 and we only read uid & nice_name),
// falling back to ZYGISK_API_VERSION (v5) if a loader ever requires v5 exclusively.
extern "C" [[gnu::visibility("default")]]
void zygisk_module_entry(zygisk::internal::api_table* table, JNIEnv* env) {
    static zygisk::Api api;
    struct ApiBridge {
        static void bind(zygisk::internal::api_table* t, JNIEnv* e) {
            static AfmeGlesPulseModule module;
            static zygisk::internal::module_abi abi(&module);
            abi.api_version = 4;
            if (!t->registerModule(t, &abi)) {
                abi.api_version = ZYGISK_API_VERSION;
                if (!t->registerModule(t, &abi)) return;
            }
            // Bind table into Api via placement/layout-compatible wrapper
            static_assert(sizeof(zygisk::Api) == sizeof(void*), "Unexpected zygisk::Api layout");
            *reinterpret_cast<zygisk::internal::api_table**>(&api) = t;
            module.onLoad(&api, e);
        }
    };
    ApiBridge::bind(table, env);
}
