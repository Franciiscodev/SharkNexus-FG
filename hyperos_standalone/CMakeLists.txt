# SPDX-FileCopyrightText: IRedDragonICY
# SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
# SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
#
# Unified Android NDK CMake build for Shark Nexus FG - HyperOS (Standalone v1.0)
# Targets: arm64-v8a, Android API 29+, 16 KB ELF page alignment, stripped, zero Live Filters.
cmake_minimum_required(VERSION 3.22.1)
project(shark_nexus_fg LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(UPSTREAM_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(AFME_SRC_DIR "${UPSTREAM_ROOT}/third_party/afme")
set(PORT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/layers/port")
set(PORT_INC_DIR "${PORT_DIR}/include")

set(AFME_COMMON_FLAGS
    -Wall
    -Werror
    -Wno-unused-parameter
    -fvisibility=hidden
    -DLOG_TAG="AFME"
    -DSHARK_HYPEROS_PORT=1
    -DSHARK_DISABLE_LIVE_FILTERS=1
    -O2
)

set(AFME_SHARED_LINK_FLAGS
    -Wl,-z,max-page-size=16384
    -Wl,--no-undefined
    -Wl,--gc-sections
    -Wl,--exclude-libs,ALL
)

# ─── Static: AFME_core (graphics-free control law & config, filter/LUT/DepthFX disabled) ─
add_library(AFME_core STATIC
    "${AFME_SRC_DIR}/afme_core.cpp"
)
target_include_directories(AFME_core PUBLIC
    "${AFME_SRC_DIR}"
    "${PORT_INC_DIR}"
)
target_compile_options(AFME_core PRIVATE ${AFME_COMMON_FLAGS})
target_link_libraries(AFME_core PUBLIC log)

# ─── Static: AFME_filter (zero-overhead stub — Live Filters disabled in standalone FG) ──
add_library(AFME_filter STATIC
    "${PORT_DIR}/afme_filter_stub.cpp"
)
target_include_directories(AFME_filter PUBLIC
    "${AFME_SRC_DIR}"
    "${PORT_INC_DIR}"
)
target_compile_options(AFME_filter PRIVATE ${AFME_COMMON_FLAGS})
target_link_libraries(AFME_filter PUBLIC AFME_core)

# ─── Generated: Upstream Luwes GLES 3.2 compute optical-flow shaders ────────────────────
set(LUWES_SHADER_DIR "${UPSTREAM_ROOT}/luwes/shaders")
set(LUWES_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(LUWES_GEN_HEADER "${LUWES_GEN_DIR}/shark_luwes_shaders.h")
set(LUWES_SHADER_FILES
    "${LUWES_SHADER_DIR}/fullscreen.vert"
    "${LUWES_SHADER_DIR}/pyramid.frag"
    "${LUWES_SHADER_DIR}/motion.comp"
    "${LUWES_SHADER_DIR}/output.frag"
    "${LUWES_SHADER_DIR}/hud.frag"
)
add_custom_command(
    OUTPUT "${LUWES_GEN_HEADER}"
    COMMAND python3 "${PORT_DIR}/embed_luwes_shaders.py"
            "${LUWES_GEN_HEADER}" "shark_luwes::source" ${LUWES_SHADER_FILES}
    DEPENDS "${PORT_DIR}/embed_luwes_shaders.py" ${LUWES_SHADER_FILES}
    COMMENT "Embedding upstream Luwes GLES 3.2 optical-flow shaders"
)

# ─── Shared: libAFME_layer.so (Android OpenGL ES Layer) ─────────────────────────────────
add_library(AFME_layer SHARED
    "${AFME_SRC_DIR}/afme_layer.cpp"
    "${LUWES_GEN_HEADER}"
)
target_include_directories(AFME_layer PRIVATE "${LUWES_GEN_DIR}")
target_compile_options(AFME_layer PRIVATE
    ${AFME_COMMON_FLAGS}
    -DEGL_EGLEXT_PROTOTYPES
)
target_link_options(AFME_layer PRIVATE ${AFME_SHARED_LINK_FLAGS})
target_link_libraries(AFME_layer PRIVATE
    AFME_core
    AFME_filter
    EGL
    android
    dl
    log
)

# ─── Rust staticlib: liblapis_rs.a (Upstream Lapis scene classifier) ────────────────────
set(LAPIS_RUST_ROOT "${UPSTREAM_ROOT}/lapis/rust/src/lib.rs")
set(LAPIS_RUST_LIB "${CMAKE_CURRENT_BINARY_DIR}/rust/liblapis_rs.a")
file(GLOB_RECURSE LAPIS_RUST_SRCS "${UPSTREAM_ROOT}/lapis/rust/src/*.rs")
find_program(RUSTC_BIN rustc HINTS "$ENV{HOME}/.cargo/bin")
if(NOT RUSTC_BIN)
    message(FATAL_ERROR "rustc not found (install via rustup + aarch64-linux-android)")
endif()
add_custom_command(
    OUTPUT "${LAPIS_RUST_LIB}"
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/rust"
    COMMAND "${RUSTC_BIN}"
            --edition 2021
            --crate-type staticlib
            --crate-name lapis_rs
            --target aarch64-linux-android
            -C opt-level=3
            -C relocation-model=pic
            -C panic=abort
            -o "${LAPIS_RUST_LIB}"
            "${LAPIS_RUST_ROOT}"
    DEPENDS ${LAPIS_RUST_SRCS}
    COMMENT "Compiling upstream Rust Lapis classifier (liblapis_rs.a -> aarch64-linux-android)"
)
add_custom_target(lapis_rs_build DEPENDS "${LAPIS_RUST_LIB}")

# ─── Static: AFME_lapis (Lapis HUD-Clean + Depth SGSR 2) ────────────────────────────────
add_library(AFME_lapis STATIC
    "${UPSTREAM_ROOT}/lapis/classifier.cpp"
    "${PORT_DIR}/shark_lapis_vk.cpp"
    "${PORT_DIR}/shark_vk_depth.cpp"
    "${PORT_DIR}/shark_depth_sgsr.cpp"
)
add_dependencies(AFME_lapis lapis_rs_build)
target_include_directories(AFME_lapis PUBLIC
    "${UPSTREAM_ROOT}"
    "${AFME_SRC_DIR}"
    "${PORT_INC_DIR}"
)
target_compile_options(AFME_lapis PRIVATE ${AFME_COMMON_FLAGS})
target_link_libraries(AFME_lapis PUBLIC AFME_core "${LAPIS_RUST_LIB}" GLESv3 log)

# ─── Shared: libVkLayer_AFME.so (Android Vulkan Implicit OEM Layer) ─────────────────────
add_library(VkLayer_AFME SHARED
    "${AFME_SRC_DIR}/afme_vk_layer.cpp"
    "${LUWES_GEN_HEADER}"
)
target_include_directories(VkLayer_AFME PRIVATE "${LUWES_GEN_DIR}")
target_compile_options(VkLayer_AFME PRIVATE
    ${AFME_COMMON_FLAGS}
    -Wno-unused-function
    -DVK_USE_PLATFORM_ANDROID_KHR
)
target_link_options(VkLayer_AFME PRIVATE ${AFME_SHARED_LINK_FLAGS})
target_link_libraries(VkLayer_AFME PRIVATE
    AFME_core
    AFME_filter
    AFME_lapis
    EGL
    GLESv3
    android
    log
)

# ─── Shared: libafme_zygisk.so → packaged as zygisk/arm64-v8a.so ────────────────────────
add_library(afme_zygisk SHARED
    "${PORT_DIR}/zygisk/afme_zygisk.cpp"
)
target_include_directories(afme_zygisk PRIVATE "${PORT_DIR}/zygisk")
target_compile_options(afme_zygisk PRIVATE ${AFME_COMMON_FLAGS})
target_link_options(afme_zygisk PRIVATE ${AFME_SHARED_LINK_FLAGS})
target_link_libraries(afme_zygisk PRIVATE dl log)

# ─── Executable: snge_daemon (C++20 zero-fork arming, GPU floor & logdr pid= telemetry) ─
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/daemon/src/main.cpp")
    add_library(snge_daemon_core STATIC
        daemon/src/config_store.cpp
        daemon/src/afme_logd.cpp
        daemon/src/proc_watch.cpp
        daemon/src/gpu_floor.cpp
        daemon/src/status_io.cpp
    )
    target_include_directories(snge_daemon_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/daemon/src")
    target_compile_options(snge_daemon_core PRIVATE
        -Wall -Wextra -Werror -O2 -fno-exceptions -fno-rtti
        -ffunction-sections -fdata-sections
    )
    add_executable(snge_daemon daemon/src/main.cpp)
    target_link_libraries(snge_daemon PRIVATE snge_daemon_core log)
    target_compile_options(snge_daemon PRIVATE
        -Wall -Wextra -Werror -O2 -fno-exceptions -fno-rtti
        -ffunction-sections -fdata-sections
    )
    target_link_options(snge_daemon PRIVATE
        -static-libstdc++
        -Wl,-z,max-page-size=16384
        -Wl,--gc-sections
        -Wl,--no-undefined
        -Wl,--exclude-libs,ALL
    )
endif()

# ─── Always strip DWARF/symtab in POST_BUILD ────────────────────────────────────────────
if(CMAKE_STRIP)
    foreach(_shark_so IN ITEMS AFME_layer VkLayer_AFME afme_zygisk)
        add_custom_command(TARGET ${_shark_so} POST_BUILD
            COMMAND "${CMAKE_STRIP}" --strip-unneeded "$<TARGET_FILE:${_shark_so}>"
            COMMENT "Stripping debug symbols from $<TARGET_FILE_NAME:${_shark_so}>"
        )
    endforeach()
    if(TARGET snge_daemon)
        add_custom_command(TARGET snge_daemon POST_BUILD
            COMMAND "${CMAKE_STRIP}" --strip-all "$<TARGET_FILE:snge_daemon>"
            COMMENT "Stripping snge_daemon ELF binary"
        )
    endif()
endif()
