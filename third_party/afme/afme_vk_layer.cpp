/*
 * AFME Vulkan Layer — Adreno Frame Motion Engine
 *
 * Copyright (C) 2025-2026 IRedDragonICY
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program. If not, see <https://www.gnu.org/licenses/>.
 *
 * HW-accelerated frame generation using Adreno glExtrapolateTex2DQCOM
 * via EGL/GLES interop with AHardwareBuffer shared images.
 * Supports 2x, 3x, 4x frame multiplier via persist.sys.afme.multiplier
 */

// clang-format off
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan_android.h>
// clang-format on

#include <atomic>
#include <mutex>
#include <string.h>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

// EGL/GLES for AFME HW interop
// clang-format off
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <GLES3/gl31.h> // Compute shaders, image load/store, memory barriers
#include <GLES3/gl32.h> // glCopyImageSubData
#include <GLES2/gl2ext.h>
#include <GLES3/gl3ext.h>
// clang-format on

// AHardwareBuffer
#include <android/hardware_buffer.h>

#include <android/log.h>
#include <cutils/properties.h>

#include "afme_core.h"
#include "afme_filter.h"
#ifdef SHARK_HYPEROS_PORT
// [SHARK-PATCH] Phase 16A: Luwes GLES 3.2 compute optical flow + crash-safety
// sentinel
#include "shark_depth_sgsr.h"
#include "shark_lapis_vk.h"
#include "shark_luwes_shaders.h"
#include "shark_safety.h"
#include "shark_vk_depth.h"
#endif

// ─── Constants ──────────────────────────────────────────────────────────────
#define LOG_TAG "AFME"
#define ALOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define ALOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define ALOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)
#define ALOGD(...) __android_log_print(ANDROID_LOG_DEBUG, LOG_TAG, __VA_ARGS__)

static const char kLayerName[] = "VK_LAYER_AFME_frame_gen";
static const char kLayerDescription[] =
    "AFME Frame Generation Layer (IRedDragonICY)";
static const uint32_t kLayerImplVersion = 5;
static const uint32_t kLayerSpecVersion = VK_MAKE_API_VERSION(0, 1, 3, 0);

// Maximum pre-allocated semaphores for frame generation (per swapchain)
// Each synth frame needs 2 sems (acquire + signal); deferred drain means up to
// 2 frames of sems may be in-flight simultaneously. 4x * 4 = 16 covers worst
// case.
static constexpr int kMaxSemaphorePool = afme::kMaxMultiplier * 4;
// Pre-allocated command buffer ring (avoid hot-path alloc/free)
static constexpr int kCmdRingSize =
    afme::kMaxMultiplier * 2 + 2; // +2 for copy steps

typedef void(GL_APIENTRYP PFNGLEXTRAPOLATETEX2DQCOMPROC)(GLuint, GLuint, GLuint,
                                                         float);
typedef void(GL_APIENTRYP PFNGLEGLIMAGETARGETTEXTURE2DOESPROC)(GLenum, void *);
typedef void *(EGLAPIENTRYP PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC)(
    const struct AHardwareBuffer *);
typedef void *(EGLAPIENTRYP PFNEGLCREATEIMAGEKHRPROC)(EGLDisplay, EGLContext,
                                                      EGLenum, EGLClientBuffer,
                                                      const EGLint *);
typedef EGLBoolean(EGLAPIENTRYP PFNEGLDESTROYIMAGEKHRPROC)(EGLDisplay, void *);

// QCOM motion estimation + depth estimation HW accelerators
typedef void(GL_APIENTRYP PFNGLTEXESTIMATEMOTIONQCOMPROC)(GLuint, GLuint,
                                                          GLuint);
typedef void(GL_APIENTRYP PFNGLTEXGENERATEDISPARITYQCOMPROC)(GLuint, GLuint);
typedef void(GL_APIENTRYP PFNGLSHADINGRATEQCOMPROC)(GLenum);

// QCOM motion estimation search block size query tokens
#define GL_MOTION_ESTIMATION_SEARCH_BLOCK_X_QCOM 0x8C90
#define GL_MOTION_ESTIMATION_SEARCH_BLOCK_Y_QCOM 0x8C91

// GL_QCOM_shading_rate — ABI values match ANGLE's include/GLES2/gl2ext.h
#ifndef GL_SHADING_RATE_1X1_PIXELS_QCOM
#define GL_SHADING_RATE_1X1_PIXELS_QCOM 0x96A6
#endif
#ifndef GL_SHADING_RATE_2X2_PIXELS_QCOM
#define GL_SHADING_RATE_2X2_PIXELS_QCOM 0x96A9
#endif

// ─── Global next-layer function pointers ────────────────────────────────────
namespace {

PFN_vkGetInstanceProcAddr next_vkGetInstanceProcAddr{};
PFN_vkGetDeviceProcAddr next_vkGetDeviceProcAddr{};

PFN_vkCreateInstance next_vkCreateInstance{};
PFN_vkDestroyInstance next_vkDestroyInstance{};
PFN_vkCreateDevice next_vkCreateDevice{};
PFN_vkDestroyDevice next_vkDestroyDevice{};

PFN_vkQueuePresentKHR next_vkQueuePresentKHR{};
PFN_vkQueueSubmit next_vkQueueSubmit{};
PFN_vkQueueWaitIdle next_vkQueueWaitIdle{};
PFN_vkGetDeviceQueue next_vkGetDeviceQueue{};

PFN_vkCreateSwapchainKHR next_vkCreateSwapchainKHR{};
PFN_vkDestroySwapchainKHR next_vkDestroySwapchainKHR{};
PFN_vkGetSwapchainImagesKHR next_vkGetSwapchainImagesKHR{};
PFN_vkAcquireNextImageKHR next_vkAcquireNextImageKHR{};

PFN_vkCreateCommandPool next_vkCreateCommandPool{};
PFN_vkDestroyCommandPool next_vkDestroyCommandPool{};
PFN_vkAllocateCommandBuffers next_vkAllocateCommandBuffers{};
PFN_vkFreeCommandBuffers next_vkFreeCommandBuffers{};
PFN_vkResetCommandBuffer next_vkResetCommandBuffer{};
PFN_vkBeginCommandBuffer next_vkBeginCommandBuffer{};
PFN_vkEndCommandBuffer next_vkEndCommandBuffer{};

PFN_vkCmdPipelineBarrier next_vkCmdPipelineBarrier{};
PFN_vkCmdBlitImage next_vkCmdBlitImage{};

PFN_vkCreateImage next_vkCreateImage{};
PFN_vkDestroyImage next_vkDestroyImage{};
PFN_vkGetImageMemoryRequirements next_vkGetImageMemoryRequirements{};
PFN_vkAllocateMemory next_vkAllocateMemory{};
PFN_vkFreeMemory next_vkFreeMemory{};
PFN_vkBindImageMemory next_vkBindImageMemory{};

PFN_vkCreateFence next_vkCreateFence{};
PFN_vkDestroyFence next_vkDestroyFence{};
PFN_vkWaitForFences next_vkWaitForFences{};
PFN_vkResetFences next_vkResetFences{};
PFN_vkCreateSemaphore next_vkCreateSemaphore{};
PFN_vkDestroySemaphore next_vkDestroySemaphore{};

PFN_vkGetAndroidHardwareBufferPropertiesANDROID
    next_vkGetAndroidHardwareBufferProperties{};
PFN_vkGetPhysicalDeviceMemoryProperties
    next_vkGetPhysicalDeviceMemoryProperties{};
PFN_vkGetPhysicalDeviceProperties next_vkGetPhysicalDeviceProperties{};
PFN_vkGetPhysicalDeviceFeatures next_vkGetPhysicalDeviceFeatures{};
PFN_vkCreateSampler next_vkCreateSampler{};
PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR
    next_vkGetPhysicalDeviceSurfaceCapabilities{};
PFN_vkEnumerateDeviceExtensionProperties
    next_vkEnumerateDeviceExtensionProperties{};
PFN_vkGetFenceFdKHR next_vkGetFenceFdKHR{};
PFN_vkImportSemaphoreFdKHR next_vkImportSemaphoreFdKHR{};
PFN_vkGetRefreshCycleDurationGOOGLE next_vkGetRefreshCycleDurationGOOGLE{};

// ─── Global State ───────────────────────────────────────────────────────────

std::mutex gLock;

// ─── SGSR1 Shader Sources (Qualcomm BSD-3) ──────────────────────────────────
// Fullscreen triangle vertex shader — no VBO needed, 3 vertices cover viewport
static const char *kSGSR1VertSrc = R"(
#version 300 es
out highp vec4 in_TEXCOORD0;
void main() {
    float x = float((gl_VertexID & 1) << 1);
    float y = float((gl_VertexID >> 1) & 1) * 2.0;
    gl_Position = vec4(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
    in_TEXCOORD0 = vec4(x, y, 0.0, 0.0);
}
)";

// SGSR1 fragment shader — 12-tap Lanczos-like upscaling + adaptive sharpening
// Source: snapdragon-gsr/sgsr/v1/include/glsl/sgsr1_shader_mobile.frag
static const char *kSGSR1FragSrc = R"(
#version 300 es
precision mediump float;
precision highp int;

#define OperationMode 1
#define EdgeThreshold 8.0/255.0
#define EdgeSharpness 2.0

uniform highp vec4 ViewportInfo[1];
uniform mediump sampler2D ps0;

layout(location=0) in highp vec4 in_TEXCOORD0;
layout(location=0) out vec4 out_Target0;

float fastLanczos2(float x) {
    float wA = x - 4.0;
    float wB = x * wA - wA;
    wA *= wA;
    return wB * wA;
}

vec2 weightY(float dx, float dy, float c, float std) {
    float x = ((dx*dx)+(dy*dy))*0.55 + clamp(abs(c)*std, 0.0, 1.0);
    float w = fastLanczos2(x);
    return vec2(w, w * c);
}

void main() {
    int mode = OperationMode;
    float edgeThreshold = EdgeThreshold;
    float edgeSharpness = EdgeSharpness;
    vec4 color;
    if(mode == 1)
        color.xyz = textureLod(ps0, in_TEXCOORD0.xy, 0.0).xyz;
    else
        color.xyzw = textureLod(ps0, in_TEXCOORD0.xy, 0.0).xyzw;

    if (mode != 4) {
        highp vec2 imgCoord = ((in_TEXCOORD0.xy*ViewportInfo[0].zw)+vec2(-0.5,0.5));
        highp vec2 imgCoordPixel = floor(imgCoord);
        highp vec2 coord = (imgCoordPixel*ViewportInfo[0].xy);
        vec2 pl = (imgCoord+(-imgCoordPixel));
        vec4 left = textureGather(ps0, coord, mode);

        float edgeVote = abs(left.z - left.y) + abs(color[mode] - left.y) + abs(color[mode] - left.z);
        if(edgeVote > edgeThreshold) {
            coord.x += ViewportInfo[0].x;
            vec4 right = textureGather(ps0, coord + highp vec2(ViewportInfo[0].x, 0.0), mode);
            vec4 upDown;
            upDown.xy = textureGather(ps0, coord + highp vec2(0.0, -ViewportInfo[0].y), mode).wz;
            upDown.zw = textureGather(ps0, coord + highp vec2(0.0, ViewportInfo[0].y), mode).yx;

            float mean = (left.y+left.z+right.x+right.w)*0.25;
            left = left - vec4(mean);
            right = right - vec4(mean);
            upDown = upDown - vec4(mean);
            color.w = color[mode] - mean;

            float sum = (((((abs(left.x)+abs(left.y))+abs(left.z))+abs(left.w))+(((abs(right.x)+abs(right.y))+abs(right.z))+abs(right.w)))+(((abs(upDown.x)+abs(upDown.y))+abs(upDown.z))+abs(upDown.w)));
            float std = 2.181818/sum;

            vec2 aWY = weightY(pl.x, pl.y+1.0, upDown.x, std);
            aWY += weightY(pl.x-1.0, pl.y+1.0, upDown.y, std);
            aWY += weightY(pl.x-1.0, pl.y-2.0, upDown.z, std);
            aWY += weightY(pl.x, pl.y-2.0, upDown.w, std);
            aWY += weightY(pl.x+1.0, pl.y-1.0, left.x, std);
            aWY += weightY(pl.x, pl.y-1.0, left.y, std);
            aWY += weightY(pl.x, pl.y, left.z, std);
            aWY += weightY(pl.x+1.0, pl.y, left.w, std);
            aWY += weightY(pl.x-1.0, pl.y-1.0, right.x, std);
            aWY += weightY(pl.x-2.0, pl.y-1.0, right.y, std);
            aWY += weightY(pl.x-2.0, pl.y, right.z, std);
            aWY += weightY(pl.x-1.0, pl.y, right.w, std);

            float finalY = aWY.y/aWY.x;
            float maxY = max(max(left.y,left.z),max(right.x,right.w));
            float minY = min(min(left.y,left.z),min(right.x,right.w));
            finalY = clamp(edgeSharpness*finalY, minY, maxY);
            float deltaY = finalY - color.w;
            deltaY = clamp(deltaY, -23.0/255.0, 23.0/255.0);

            color.x = clamp((color.x+deltaY), 0.0, 1.0);
            color.y = clamp((color.y+deltaY), 0.0, 1.0);
            color.z = clamp((color.z+deltaY), 0.0, 1.0);
        }
    }
    color.w = 1.0;
    out_Target0 = color;
}
)";

// ─── Helpers ────────────────────────────────────────────────────────────────

template <typename T>
bool initInstanceFunc(VkInstance instance, const char *name, T *func) {
#ifdef SHARK_HYPEROS_PORT
  // [SHARK-PATCH] Original: *func =
  // reinterpret_cast<T>(next_vkGetInstanceProcAddr(instance, name)); Preserve
  // any valid pointer resolved by an earlier instance (e.g., headless probe
  // instances without VK_KHR_surface must not clobber
  // next_vkGetPhysicalDeviceSurfaceCapabilities).
  T fn = reinterpret_cast<T>(next_vkGetInstanceProcAddr(instance, name));
  if (!fn) {
    ALOGW("AFME: No func: %s", name);
    return false;
  }
  *func = fn;
  return true;
#else
  *func = reinterpret_cast<T>(next_vkGetInstanceProcAddr(instance, name));
  if (!*func) {
    ALOGW("AFME: No func: %s", name);
    return false;
  }
  return true;
#endif
}

template <typename T>
bool initDeviceFunc(VkDevice device, const char *name, T *func) {
#ifdef SHARK_HYPEROS_PORT
  // [SHARK-PATCH] Original: *func =
  // reinterpret_cast<T>(next_vkGetDeviceProcAddr(device, name));
  T fn = reinterpret_cast<T>(next_vkGetDeviceProcAddr(device, name));
  if (!fn) {
    ALOGW("AFME: No func: %s", name);
    return false;
  }
  *func = fn;
  return true;
#else
  *func = reinterpret_cast<T>(next_vkGetDeviceProcAddr(device, name));
  if (!*func) {
    ALOGW("AFME: No func: %s", name);
    return false;
  }
  return true;
#endif
}

// The filter runs on this layer's private GLES context, so the entry points are
// simply the ones we link. (The GLES layer fills the same struct from
// eglGetProcAddress — see afme_filter.h for why it is a struct at all.)
static afme::FilterGL gFilterGl;
static std::once_flag gFilterGlOnce;

static void initFilterGl() {
  std::call_once(gFilterGlOnce, [] {
    gFilterGl.CreateShader = glCreateShader;
    gFilterGl.ShaderSource = glShaderSource;
    gFilterGl.CompileShader = glCompileShader;
    gFilterGl.GetShaderiv = glGetShaderiv;
    gFilterGl.GetShaderInfoLog = glGetShaderInfoLog;
    gFilterGl.DeleteShader = glDeleteShader;
    gFilterGl.CreateProgram = glCreateProgram;
    gFilterGl.AttachShader = glAttachShader;
    gFilterGl.LinkProgram = glLinkProgram;
    gFilterGl.GetProgramiv = glGetProgramiv;
    gFilterGl.GetProgramInfoLog = glGetProgramInfoLog;
    gFilterGl.DeleteProgram = glDeleteProgram;
    gFilterGl.UseProgram = glUseProgram;
    gFilterGl.GetUniformLocation = glGetUniformLocation;
    gFilterGl.Uniform1i = glUniform1i;
    gFilterGl.Uniform4f = glUniform4f;
    gFilterGl.Uniform1f = glUniform1f;
    gFilterGl.GenFramebuffers = glGenFramebuffers;
    gFilterGl.DeleteFramebuffers = glDeleteFramebuffers;
    gFilterGl.BindFramebuffer = glBindFramebuffer;
    gFilterGl.FramebufferTexture2D = glFramebufferTexture2D;
    gFilterGl.GenVertexArrays = glGenVertexArrays;
    gFilterGl.DeleteVertexArrays = glDeleteVertexArrays;
    gFilterGl.BindVertexArray = glBindVertexArray;
    gFilterGl.GenTextures = glGenTextures;
    gFilterGl.DeleteTextures = glDeleteTextures;
    gFilterGl.TexStorage2D = glTexStorage2D;
#ifdef SHARK_HYPEROS_PORT
    gFilterGl.TexImage3D = glTexImage3D;
#endif
    gFilterGl.GenerateMipmap = glGenerateMipmap;
    gFilterGl.ActiveTexture = glActiveTexture;
    gFilterGl.BindTexture = glBindTexture;
    gFilterGl.TexParameteri = glTexParameteri;
    gFilterGl.Viewport = glViewport;
    gFilterGl.DrawArrays = glDrawArrays;
    gFilterGl.Disable = glDisable;
  });
}

// The AHB staging buffer is allocated AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM, so
// a 10-bit or FP16 swapchain would round-trip the REAL frame through 8 bits.
// That is invisible while we only read the frame for generation, but the filter
// copies its result back — so refuse rather than quietly degrade the game.
static bool is8BitSwapchain(VkFormat f) {
  switch (f) {
  case VK_FORMAT_R8G8B8A8_UNORM:
  case VK_FORMAT_R8G8B8A8_SRGB:
  case VK_FORMAT_B8G8R8A8_UNORM:
  case VK_FORMAT_B8G8R8A8_SRGB:
    return true;
  default:
    return false;
  }
}

static uint32_t findMemoryType(const VkPhysicalDeviceMemoryProperties &memProps,
                               uint32_t typeFilter,
                               VkMemoryPropertyFlags flags) {
  for (uint32_t i = 0; i < memProps.memoryTypeCount; i++) {
    if ((typeFilter & (1 << i)) &&
        (memProps.memoryTypes[i].propertyFlags & flags) == flags) {
      return i;
    }
  }
  // Fallback: any compatible type
  for (uint32_t i = 0; i < memProps.memoryTypeCount; i++) {
    if (typeFilter & (1 << i))
      return i;
  }
  return 0;
}

// ─── AHB Image: shared between Vulkan and GLES ─────────────────────────────

struct AHBImage {
  AHardwareBuffer *ahb = nullptr;
  VkImage vkImage = VK_NULL_HANDLE;
  VkDeviceMemory vkMemory = VK_NULL_HANDLE;
  EGLImageKHR eglImage = EGL_NO_IMAGE_KHR;
  GLuint glTex = 0;
  bool valid = false;
};

// ─── AFME Context: one per swapchain ────────────────────────────────────────

struct AFMEContext {
  VkDevice device = VK_NULL_HANDLE;
  VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
  VkSwapchainKHR swapchain = VK_NULL_HANDLE;
  VkExtent2D extent = {0, 0};
  VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
  std::vector<VkImage> swapchainImages;
  uint32_t queueFamilyIndex = 0;

  // Vulkan resources
  VkCommandPool cmdPool = VK_NULL_HANDLE;
  VkFence copyFence = VK_NULL_HANDLE; // Fence for copy-to-AHB step
  VkPhysicalDeviceMemoryProperties memProps = {};

  // Pre-allocated semaphore pool (avoid per-frame create/destroy)
  VkSemaphore semPool[kMaxSemaphorePool] = {};
  uint32_t semPoolSize = 0;
  uint32_t semPoolCursor = 0;

  // Pre-allocated command buffer ring (avoid hot-path alloc/free)
  VkCommandBuffer cmdRing[kCmdRingSize] = {};
  uint32_t cmdRingSize = 0;
  uint32_t cmdRingCursor = 0;

  // SGSR1 GLES resources
  GLuint sgsrProgram = 0;
  GLuint sgsrFbo = 0;
  GLuint sgsrVao = 0;
  GLint sgsrViewportInfoLoc = -1;
  GLint sgsrPs0Loc = -1;
  bool sgsrInitialized = false;
  AHBImage sharpenedFrame; // Output of SGSR1 sharpening

  // Fence signaled by the LAST synth copy submit of a frame; waited at the
  // start of the next frame instead of vkQueueWaitIdle (which also waited
  // for the game's freshly submitted rendering and destroyed pipelining).
  VkFence drainFence = VK_NULL_HANDLE;
  bool drainPending = false;

  // Cadence control law, statistics and the game-loop discriminator. Shared
  // with the GLES layer — see afme_core.h. Per context, never file-scope:
  // games recreate swapchains (ZZZ makes several at startup) and a static
  // baseline from the old one underflows against the new context's small
  // counters (observed: "real=2147483647 total=-2" for one window).
  afme::Pacer pacer;
  afme::Stats stats;
  afme::EngagementGate gate;

  // Color filter. stageFrame holds the untouched present image; the filter
  // grades it INTO currFrame, so generation and the real frame both see the
  // graded result and the grade costs one pass per real frame at any
  // multiplier. Allocated lazily — a session that never enables the filter
  // pays nothing.
  AHBImage stageFrame;
  // Stage B output. Only allocated when a screen-space effect is actually
  // set, because it is a full extra frame of memory.
  AHBImage presentFrame;
  // Generation scratch: with stage B on, synthesis writes here and stage B
  // copies out to the synth AHB, since a pass cannot read and write one
  // texture. Without stage B, synthesis writes the AHB directly as before.
  GLuint genScratchTex = 0;
  afme::Filter filter;
  bool filterUnsupported = false; // non-8-bit swapchain: refuse, do not degrade

  // MobFGSR is built at swapchain creation, but the method property can flip
  // mid-session; this lets us build it on first use without retrying forever.
  bool mobfgsrAttempted = false;

  // VK_GOOGLE_display_timing pacing for synthetic frames
  bool hasDisplayTiming = false;
  uint32_t presentId = 0;

  // Measured panel refresh cycle (vkGetRefreshCycleDurationGOOGLE); 0 = use
  // the afme::config().displayHz prop instead. Vsync grid
  // calibration: the panel CAN differ from the staged prop (e.g. Battery
  // Saver votes 60Hz over the GameStateDispatcher force), and tier/limiter
  // math against the wrong grid produced exactly the invisible-generation
  // cadence seen on device.
  uint64_t refreshCycleNs = 0;
  PFNGLSHADINGRATEQCOMPROC glShadingRate = nullptr;

  // Native-fence (sync_fd) VK↔GLES interop — replaces vkWaitForFences and
  // glFinish on the game's render thread with GPU-side waits.
  bool hasNativeFenceSync = false;
  bool copyFencePending =
      false; // copyFence submitted, not yet CPU-waited or transferred
  VkSemaphore genDoneSem =
      VK_NULL_HANDLE; // Legacy fallback handle (mirrors glSyncSemPool[0])
#ifdef SHARK_HYPEROS_PORT
  // [SHARK-PATCH] Dedicated circular ring of sync_fd import semaphores so Step
  // 1b (filter) and Step 2b (generate) never overwrite an in-flight temporary
  // semaphore payload (VUID-vkImportSemaphoreFdKHR-semaphore-01142).
  static constexpr uint32_t kGlSyncSemPoolSize = 8;
  VkSemaphore glSyncSemPool[kGlSyncSemPoolSize] = {};
  uint32_t glSyncSemPoolSize = 0;
  uint32_t glSyncSemCursor = 0;
  VkSemaphore acquireGlSyncSem() {
    if (glSyncSemPoolSize == 0)
      return VK_NULL_HANDLE;
    VkSemaphore s = glSyncSemPool[glSyncSemCursor % glSyncSemPoolSize];
    glSyncSemCursor++;
    return s;
  }
#endif
  PFNEGLCREATESYNCKHRPROC eglCreateSyncKHR_ = nullptr;
  PFNEGLDESTROYSYNCKHRPROC eglDestroySyncKHR_ = nullptr;
  PFNEGLWAITSYNCKHRPROC eglWaitSyncKHR_ = nullptr;
  PFNEGLDUPNATIVEFENCEFDANDROIDPROC eglDupNativeFenceFD_ = nullptr;

  // AHB frames for AFME
  AHBImage prevFrame;
  AHBImage currFrame;
  AHBImage synthFrames[afme::kMaxMultiplier - 1]; // up to 3 for 4x

  // EGL/GLES context (owned by this swapchain context)
  EGLDisplay eglDpy = EGL_NO_DISPLAY;
  EGLContext eglCtx = EGL_NO_CONTEXT;
  EGLSurface eglSurf = EGL_NO_SURFACE;

  // GLES extension pointers
  PFNGLEXTRAPOLATETEX2DQCOMPROC glExtrapolateTex2D = nullptr;
  PFNGLEGLIMAGETARGETTEXTURE2DOESPROC glEGLImageTargetTexture2D = nullptr;
  PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC eglGetNativeClientBuffer = nullptr;
  PFNEGLCREATEIMAGEKHRPROC eglCreateImageKHR = nullptr;
  PFNEGLDESTROYIMAGEKHRPROC eglDestroyImageKHR = nullptr;

  // QCOM HW motion estimation + depth estimation
  PFNGLTEXESTIMATEMOTIONQCOMPROC glTexEstimateMotion = nullptr;
  PFNGLTEXGENERATEDISPARITYQCOMPROC glTexGenerateDisparity = nullptr;
  int motionBlockX = 16; // queried at runtime
  int motionBlockY = 16;

  // ─── MobFGSR resources ───────────────────────────────────
  bool mobfgsrInitialized = false;
  GLuint lumaConvertProg = 0; // RGB→R8 luminance (render pass, not compute)
  GLuint lumaFbo = 0;         // render target for the luminance pass
  GLuint lumaVao = 0;         // empty VAO for the fullscreen triangle
  GLint lumaSrcLoc = -1;
  GLuint mvUpsampleProg = 0; // Block-level MV → per-pixel MV
  GLuint dilateProg = 0;     // Nearest-depth dilation
  GLuint clearProg = 0;      // Clear reprojection buffer
  GLuint reprojectProg = 0;  // Scatter reproject with atomicMin
  GLuint fillProg = 0;       // Fill reprojection holes
  GLuint warpProg = 0;       // Warp + blend final output
  GLuint mobfgsrUBO = 0;     // Uniform buffer (binding=10)
#ifdef SHARK_HYPEROS_PORT
  // [SHARK-PATCH] Optimized Mode 1 (MobFGSR) state: half-res motion grid on
  // QHD+/3K, direct block-MV sampling when no HW depth, fragment-shader Warp
  // directly to AHB + VRS 2x2, and cached uniform locations (zero
  // glGetUniformLocation per frame).
  uint32_t mobWorkW = 0;
  uint32_t mobWorkH = 0;
  uint32_t mobReprojW = 0;
  uint32_t mobReprojH = 0;
  uint32_t mobScale = 1;
  bool mobHasDepth = false;
  GLuint prevMotionVecBlockTex = 0;
  GLuint warpFbo = 0;
  // Cached uniform locations
  GLint uReprojRenderSize = -1, uReprojDelta = -1, uReprojMvScale = -1,
        uReprojHasDepth = -1;
  GLint uFillRenderSize = -1, uFillHasDepth = -1;
  GLint uHudLumaSize = -1, uHudBlockSize = -1, uHudLumaThr = -1, uHudMvThr = -1;
  GLint uHudUpRate = -1, uHudDownRate = -1, uHudWorldThr = -1,
        uHudStructThr = -1;
  GLint uWarpWorkSize = -1, uWarpDelta = -1, uWarpMvScale = -1,
        uWarpHasDepth = -1;
  GLint uWarpDepthThr = -1, uWarpColorThr = -1, uWarpHudStr = -1;
  GLint uWarpHoleAnchor = -1, uWarpGhostStr = -1;
  GLint uWarpFilled = -1, uWarpCurColor = -1, uWarpPrevColor = -1;
  GLint uWarpCurDepth = -1, uWarpPrevDepth = -1;
  GLint uWarpCurMv = -1, uWarpPrevMv = -1, uWarpHudMask = -1;
#endif

  // MobFGSR GLES textures (NOT AHB — pure GLES on our private context)
  GLuint prevLumaTex = 0;         // R8 luminance, render res
  GLuint currLumaTex = 0;         // R8 luminance, render res
  GLuint motionVecBlockTex = 0;   // RGBA16F, W/blockX × H/blockY
  GLuint motionVecTex = 0;        // RG16F, per-pixel (upsampled)
  GLuint prevMotionVecTex = 0;    // RG16F, previous frame
  GLuint depthTex = 0;            // R32F, estimated depth
  GLuint prevDepthTex = 0;        // R32F, previous depth
  GLuint dilatedDepthTex = 0;     // R32F, dilated current
  GLuint dilatedMVTex = 0;        // RG16F, dilated current
  GLuint prevDilatedDepthTex = 0; // R32F, dilated previous
  GLuint prevDilatedMVTex = 0;    // RG16F, dilated previous
  GLuint reprojectionTex = 0;     // R32UI, reproject scatter buf
  GLuint filledReprojTex = 0;     // R32UI, filled reprojection
  GLuint fgResultTex = 0;         // RGBA8, frame gen result

  // ── HUD ghost protection ────────────────────────────────────────────
  // Per-block (motion-grid) accumulation of screen-STATIC content
  // (minimap, HP bars, buttons, subtitles). Moving world pixels fail the
  // "static" test, so the warp keeps blending them normally; HUD pixels
  // are locked to the current real frame instead of the warped/interpolated
  // value — which is what stops the classic FG "shadow trail" on UI.
  GLuint hudMaskProg = 0;    // block-grid static accumulation
  GLuint hudMaskTex = 0;     // R32F, W/blockX × H/blockY (write side)
  GLuint prevHudMaskTex = 0; // R32F, read side (baseline, swapped)

  bool initialized = false;
  bool afmeHWAvailable = false;
  bool hasPrevFrame = false;
#ifdef SHARK_HYPEROS_PORT
  // [SHARK-PATCH] Phase 16A: Luwes GLES 3.2 compute optical-flow state for
  // Vulkan
  static constexpr int kLuwesLevels = 4;
  bool hasQcomExtrapolate = false;
  bool luwesReady = false;
  bool luwesAttempted = false;
  bool luwesHasHistory = false;
  int luwesCur = 0;
  GLint luwesAlignedW = 0, luwesAlignedH = 0;
  GLuint luwesLuma[2][kLuwesLevels] = {};
  GLuint luwesLumaFb[2][kLuwesLevels] = {};
  GLuint luwesField[kLuwesLevels][2] = {};
  GLuint luwesGlobal = 0;
  GLuint luwesPyramidProg = 0;
  GLuint luwesMotionProg = 0;
  GLuint luwesOutputProg = 0;
  GLint luwesPyramidParams = -1;
  GLint luwesMotionParams = -1;
  GLint luwesOutputParams = -1;
  GLuint luwesVao = 0;
  GLuint luwesOutFbo = 0;
  int luwesLevelW(int k) const { return luwesAlignedW >> (k + 1); }
  int luwesLevelH(int k) const { return luwesAlignedH >> (k + 1); }

  // [SHARK-PATCH] Phase 16B: Lapis real HUD-Clean Vulkan separation &
  // compositing
  AHBImage lapisPrevScene;
  AHBImage lapisCurrScene;
  VkFormat lapisSceneFmt = VK_FORMAT_UNDEFINED;
  bool hasPrevLapisScene = false;
  bool lapisGlReady = false;
  bool lapisGlAttempted = false;
  bool lapisMatteValid = false;
  int lapisMatteCur = 0;
  bool lapisPrevWasGraded = false;
  int lapisGradedCur = 0;
  GLuint lapisHudProg = 0;
  GLint lapisHudParams = -1;
  GLuint lapisComposeProg = 0;
  GLint lapisComposeParams = -1;
  GLuint lapisHudLayerTex = 0;
  GLuint lapisHudMaskTex = 0;
  GLuint lapisMatteTex[2] = {};
  GLuint lapisHudFbo[2] = {};
  GLuint lapisGradedScene[2] = {};
  GLuint lapisSynthSceneTex = 0;
  GLuint lapisVao = 0;
  GLuint lapisFbo = 0;

  // [SHARK-PATCH] Phase 16C (v0.8): Lapis Depth AHB + Depth-Aware Kelir + SGSR
  // 2 Temporal
  AHBImage lapisDepthAHB;
  shark::vk_depth::DepthBlitter depthBlitter;
  shark::depth_sgsr::Engine depthSgsr;
  GLuint prePassScratchTex = 0;
  bool sgsr2PrevActive = false;
  bool depthFxPrevActive = false;
  bool sgsrAttempted = false;
#endif
  int allocatedMult =
      2; // Multiplier at init time (# synth frames = allocatedMult-1)
  uint64_t frameIdx = 0;
  uint64_t genFrames = 0;
  uint64_t skippedFrames = 0; // Frames skipped due to scene change

  // Semaphore pool helpers — cursor resets each frame to ensure drain
  VkSemaphore acquireSem() {
    if (semPoolSize == 0)
      return VK_NULL_HANDLE;
    VkSemaphore s = semPool[semPoolCursor % semPoolSize];
    semPoolCursor++;
    return s;
  }

  // Command buffer ring — cursor resets each frame
  VkCommandBuffer acquireCmd() {
    if (cmdRingSize == 0)
      return VK_NULL_HANDLE;
    VkCommandBuffer cb = cmdRing[cmdRingCursor % cmdRingSize];
    cmdRingCursor++;
    return cb;
  }
};

// Effective panel rate: prefer the measured refresh cycle (display_timing)
// over the staged prop — the two can disagree (Battery Saver 60Hz vote,
// 90Hz override sessions, future panels), and running the tier/limiter math
// on the wrong grid is how generation becomes invisible.
static inline int effectiveHz(const AFMEContext &ctx) {
  const int stagedHz = afme::config().displayHz.load(std::memory_order_relaxed);
  int measuredHz = 0;
  if (ctx.refreshCycleNs >= 2000000 &&
      ctx.refreshCycleNs <= 100000000) { // 10..500 Hz
    int hz = (int)(1000000000.0 / (double)ctx.refreshCycleNs + 0.5);
    if (hz >= 10 && hz <= 500)
      measuredHz = hz;
  }
#ifdef SHARK_HYPEROS_PORT
  // [SHARK-PATCH] v2.6-nexus Rev.4: Prevent HyperOS VRR/LTPO dips (60/90Hz) from
  // overriding an active 120/144Hz panel ceiling and deadlocking FG into passthrough.
  if (measuredHz > 0) {
    if (afme::config().fg.load(std::memory_order_relaxed) && stagedHz >= 90 &&
        stagedHz > measuredHz) {
      return stagedHz;
    }
    return measuredHz;
  }
  return stagedHz;
#else
  return (measuredHz > 0) ? measuredHz : stagedHz;
#endif
}

// Set fragment shading rate for our passes when the driver supports it.
static inline void setFgShadingRate(const AFMEContext &ctx, GLenum rate) {
  if (ctx.glShadingRate &&
      afme::config().vrsFg.load(std::memory_order_relaxed)) {
    ctx.glShadingRate(rate);
  }
}

// Swapchain → context mapping
std::unordered_map<VkSwapchainKHR, AFMEContext> gSwapchainContexts;
// Device → state mapping
std::unordered_map<VkDevice, VkPhysicalDevice> gDeviceToPhysical;
// Device → memProps mapping
std::unordered_map<VkDevice, VkPhysicalDeviceMemoryProperties> gDeviceMemProps;
// Device → VK_GOOGLE_display_timing enabled (for synth-frame pacing)
std::unordered_map<VkDevice, bool> gDeviceHasGoogleTiming;
// Device → VK_KHR_external_fence_fd + VK_KHR_external_semaphore_fd enabled
// (for GPU-side VK↔GLES sync without blocking the game thread)
std::unordered_map<VkDevice, bool> gDeviceHasNativeFence;

// ─── EGL Context Setup ─────────────────────────────────────────────────────

static bool initEGLContext(AFMEContext &ctx) {
  ctx.eglDpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
  if (ctx.eglDpy == EGL_NO_DISPLAY) {
    ALOGE("AFME: eglGetDisplay failed");
    return false;
  }

  EGLint major, minor;
  if (!eglInitialize(ctx.eglDpy, &major, &minor)) {
    ALOGE("AFME: eglInitialize failed: 0x%x", eglGetError());
    return false;
  }

  EGLint configAttribs[] = {EGL_RENDERABLE_TYPE,
                            EGL_OPENGL_ES3_BIT,
                            EGL_SURFACE_TYPE,
                            EGL_PBUFFER_BIT,
                            EGL_RED_SIZE,
                            8,
                            EGL_GREEN_SIZE,
                            8,
                            EGL_BLUE_SIZE,
                            8,
                            EGL_ALPHA_SIZE,
                            8,
                            EGL_NONE};

  EGLConfig config;
  EGLint numConfigs;
  if (!eglChooseConfig(ctx.eglDpy, configAttribs, &config, 1, &numConfigs) ||
      numConfigs == 0) {
    ALOGE("AFME: eglChooseConfig failed");
    return false;
  }

  EGLint surfAttribs[] = {EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE};
  ctx.eglSurf = eglCreatePbufferSurface(ctx.eglDpy, config, surfAttribs);

  EGLint ctxAttribs[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
  ctx.eglCtx = eglCreateContext(ctx.eglDpy, config, EGL_NO_CONTEXT, ctxAttribs);
  if (ctx.eglCtx == EGL_NO_CONTEXT) {
    ALOGE("AFME: eglCreateContext failed: 0x%x", eglGetError());
    return false;
  }

  // Resolve extension functions (don't make current yet — we save/restore)
  ctx.glExtrapolateTex2D = (PFNGLEXTRAPOLATETEX2DQCOMPROC)eglGetProcAddress(
      "glExtrapolateTex2DQCOM");
  ctx.glEGLImageTargetTexture2D =
      (PFNGLEGLIMAGETARGETTEXTURE2DOESPROC)eglGetProcAddress(
          "glEGLImageTargetTexture2DOES");
  ctx.eglGetNativeClientBuffer =
      (PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC)eglGetProcAddress(
          "eglGetNativeClientBufferANDROID");
  ctx.eglCreateImageKHR =
      (PFNEGLCREATEIMAGEKHRPROC)eglGetProcAddress("eglCreateImageKHR");
  ctx.eglDestroyImageKHR =
      (PFNEGLDESTROYIMAGEKHRPROC)eglGetProcAddress("eglDestroyImageKHR");

#ifdef SHARK_HYPEROS_PORT
  // [SHARK-PATCH] Phase 16A: allow AHB/EGL interop even when QCOM extrapolation
  // is absent so Luwes GLES 3.2 optical flow works universally across Adreno
  // 6xx/7xx/8xx.
  ctx.hasQcomExtrapolate = (ctx.glExtrapolateTex2D != nullptr);
  ctx.afmeHWAvailable = ctx.glEGLImageTargetTexture2D &&
                        ctx.eglGetNativeClientBuffer && ctx.eglCreateImageKHR;
#else
  ctx.afmeHWAvailable = ctx.glExtrapolateTex2D &&
                        ctx.glEGLImageTargetTexture2D &&
                        ctx.eglGetNativeClientBuffer && ctx.eglCreateImageKHR;
#endif

  ALOGI("AFME: EGL init — HW %s (glExtrapolateTex2DQCOM=%p)",
        ctx.afmeHWAvailable ? "AVAILABLE" : "UNAVAILABLE",
        ctx.glExtrapolateTex2D);

  // Resolve QCOM motion estimation. RE of libGLESv2_adreno.so confirms
  // glTexEstimateMotionQCOM is impl(ctx, uint prev, uint curr, uint outMV)
  // — exactly our 3-arg typedef, and GL_QCOM_motion_estimation is an
  // advertised extension. Safe to call.
  ctx.glTexEstimateMotion = (PFNGLTEXESTIMATEMOTIONQCOMPROC)eglGetProcAddress(
      "glTexEstimateMotionQCOM");

  // VRS for our own fragment passes (generation cost drops ~4x on the
  // shaded passes)
  ctx.glShadingRate =
      (PFNGLSHADINGRATEQCOMPROC)eglGetProcAddress("glShadingRateQCOM");

  // glTexGenerateDisparityQCOM is deliberately NOT resolved. RE of the
  // driver export shows its real ABI is
  //   (uint,uint,uint,uint,uint,uint,uint,uint, float,float)  — 8 uint + 2f
  // not the (uint,uint) this layer previously assumed. It is also NOT in
  // the driver's advertised GL_QCOM_* extension list (it's a hidden stereo
  // disparity primitive, not a monocular depth estimator). Calling it with
  // 2 args passed undefined register values as the other 8 params →
  // UB/corrupt output. MobFGSR runs its clean degraded path instead
  // (depthTex stays 0 → occlusion handling off, interpolation still valid).
  ctx.glTexGenerateDisparity = nullptr;

  // EGL_ANDROID_native_fence_sync + EGL_KHR_wait_sync for GPU-side VK↔GLES
  // synchronization (no game-thread blocking)
  ctx.eglCreateSyncKHR_ =
      (PFNEGLCREATESYNCKHRPROC)eglGetProcAddress("eglCreateSyncKHR");
  ctx.eglDestroySyncKHR_ =
      (PFNEGLDESTROYSYNCKHRPROC)eglGetProcAddress("eglDestroySyncKHR");
  ctx.eglWaitSyncKHR_ =
      (PFNEGLWAITSYNCKHRPROC)eglGetProcAddress("eglWaitSyncKHR");
  ctx.eglDupNativeFenceFD_ =
      (PFNEGLDUPNATIVEFENCEFDANDROIDPROC)eglGetProcAddress(
          "eglDupNativeFenceFDANDROID");

  ALOGI("AFME: HW MotionEstimation=%p DepthEstimation=%p",
        ctx.glTexEstimateMotion, ctx.glTexGenerateDisparity);

  return true;
}

// ─── SGSR1 Shader Initialization ────────────────────────────────────────────

static GLuint compileShader(GLenum type, const char *src) {
  GLuint shader = glCreateShader(type);
  glShaderSource(shader, 1, &src, nullptr);
  glCompileShader(shader);
  GLint ok = 0;
  glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    char log[512];
    glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
    ALOGE("AFME: SGSR1 shader compile error: %s", log);
    glDeleteShader(shader);
    return 0;
  }
  return shader;
}

static bool initSGSR(AFMEContext &ctx) {
  // Must be called with AFME's EGL context current
  GLuint vs = compileShader(GL_VERTEX_SHADER, kSGSR1VertSrc);
  GLuint fs = compileShader(GL_FRAGMENT_SHADER, kSGSR1FragSrc);
  if (!vs || !fs) {
    ALOGE("AFME: SGSR1 shader compilation failed");
    if (vs)
      glDeleteShader(vs);
    if (fs)
      glDeleteShader(fs);
    return false;
  }

  ctx.sgsrProgram = glCreateProgram();
  glAttachShader(ctx.sgsrProgram, vs);
  glAttachShader(ctx.sgsrProgram, fs);
  glLinkProgram(ctx.sgsrProgram);

  GLint linked = 0;
  glGetProgramiv(ctx.sgsrProgram, GL_LINK_STATUS, &linked);
  if (!linked) {
    char log[512];
    glGetProgramInfoLog(ctx.sgsrProgram, sizeof(log), nullptr, log);
    ALOGE("AFME: SGSR1 program link error: %s", log);
    glDeleteProgram(ctx.sgsrProgram);
    ctx.sgsrProgram = 0;
    glDeleteShader(vs);
    glDeleteShader(fs);
    return false;
  }

  glDeleteShader(vs); // Safe to delete after linking
  glDeleteShader(fs);

  ctx.sgsrViewportInfoLoc =
      glGetUniformLocation(ctx.sgsrProgram, "ViewportInfo");
  ctx.sgsrPs0Loc = glGetUniformLocation(ctx.sgsrProgram, "ps0");

  glGenFramebuffers(1, &ctx.sgsrFbo);
  glGenVertexArrays(1, &ctx.sgsrVao);

  ctx.sgsrInitialized = true;
  ALOGI("AFME: SGSR1 shader initialized (program=%u, viewportInfo=%d, ps0=%d)",
        ctx.sgsrProgram, ctx.sgsrViewportInfoLoc, ctx.sgsrPs0Loc);
  return true;
}

// Apply SGSR1 sharpening: inputTex → outputTex (same resolution)
// Must be called with AFME's EGL context current
static void applySGSR1(AFMEContext &ctx, GLuint inputTex, GLuint outputTex,
                       uint32_t w, uint32_t h) {
  glUseProgram(ctx.sgsrProgram);

  // ViewportInfo = {1/w, 1/h, w, h}
  float viewportInfo[4] = {1.0f / (float)w, 1.0f / (float)h, (float)w,
                           (float)h};
  glUniform4fv(ctx.sgsrViewportInfoLoc, 1, viewportInfo);

  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, inputTex);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glUniform1i(ctx.sgsrPs0Loc, 0);

  glBindFramebuffer(GL_FRAMEBUFFER, ctx.sgsrFbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                         outputTex, 0);
  glViewport(0, 0, w, h);

  glDisable(GL_DEPTH_TEST);
  glDisable(GL_BLEND);
  glDisable(GL_SCISSOR_TEST);

  setFgShadingRate(ctx, GL_SHADING_RATE_2X2_PIXELS_QCOM);
  glBindVertexArray(ctx.sgsrVao);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  setFgShadingRate(ctx, GL_SHADING_RATE_1X1_PIXELS_QCOM);

  glBindFramebuffer(GL_FRAMEBUFFER, 0);
  glBindVertexArray(0);
  glUseProgram(0);
}

// ─── MobFGSR Compute Shaders (ported to GLES 310 es) ───────────────────────
//
// Pipeline: HW motion estimation → dilate → clear → reproject → fill → warp
// Based on MobFGSR (BSD-3 license) adapted for Adreno 840 HW primitives.

// RGB → R8 luminance for motion estimation input.
//
// Done as a render-to-texture pass, not a compute imageStore: `r8` is not a
// required image format in GLSL ES 3.1/3.2, and this Adreno build does not
// expose GL_NV_image_formats, so `layout(r8, ...)` fails to compile with
// "not a legal layout qualifier id". R8 *is* colour-renderable though, so a
// plain fragment shader writing into an FBO works and keeps the single-channel
// format glTexEstimateMotionQCOM expects for its inputs.
static const char *kLumaVertSrc = R"(#version 300 es
out vec2 vUV;
void main() {
    // ids 0,1,2 -> (-1,-1), (3,-1), (-1,3): one triangle covering the viewport
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0,
                  (gl_VertexID == 2) ? 3.0 : -1.0);
    vUV = (p + 1.0) * 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
})";

static const char *kLumaFragSrc = R"(#version 300 es
precision mediump float;
uniform mediump sampler2D uSrc;
in vec2 vUV;
out vec4 outColor;
void main() {
    vec3 c = texture(uSrc, vUV).rgb;
    outColor = vec4(0.299 * c.r + 0.587 * c.g + 0.114 * c.b, 0.0, 0.0, 1.0);
})";

// Compute shader: Bilinear upsample block-level MVs → per-pixel MVs
// glTexEstimateMotionQCOM outputs pixel displacements at block granularity.
// MobFGSR expects UV-space (normalized) motion vectors at per-pixel resolution.
static const char *kMVUpsampleSrc = R"(#version 310 es
layout(local_size_x=8,local_size_y=8) in;
uniform mediump sampler2D blockMV;
layout(rgba16f, binding=0) writeonly uniform mediump image2D perPixelMV;
uniform ivec2 renderSize;
uniform ivec2 blockSize;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(p, renderSize))) return;
    // Map pixel position to UV in [0,1] — bilinear sampling handles block boundaries
    vec2 uv = (vec2(p) + 0.5) / vec2(renderSize);
    // Sample block-level MV texture (bilinear interpolation upsamples automatically)
    vec2 mvPixels = textureLod(blockMV, uv, 0.0).xy;
    // Convert from pixel displacement to UV-space for MobFGSR shaders
    vec2 mvUV = mvPixels / vec2(renderSize);
    imageStore(perPixelMV, p, vec4(mvUV, 0.0, 0.0));
})";

// Compute shader: Nearest-depth dilation (from MobFGSR Dilate.comp)
static const char *kDilateSrc = R"(#version 310 es
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform mediump sampler2D r_depth;
layout(binding=1) uniform mediump sampler2D r_mv;
layout(r32f, binding=0) writeonly uniform highp image2D rw_dilated_depth;
layout(rgba16f, binding=1) writeonly uniform mediump image2D rw_dilated_mv;
uniform ivec2 renderSize;
void main() {
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(pos, renderSize))) return;
    const ivec2 offsets[8] = ivec2[8](
        ivec2(-1,-1),ivec2(-1,0),ivec2(-1,1),ivec2(0,-1),
        ivec2(0,1),ivec2(1,-1),ivec2(1,0),ivec2(1,1));
    ivec2 nearestPos = pos;
    float nearestDepth = texelFetch(r_depth, pos, 0).x;
    for (int i=0; i<8; i++) {
        ivec2 sp = clamp(pos + offsets[i], ivec2(0), renderSize - ivec2(1));
        float d = texelFetch(r_depth, sp, 0).x;
        if (d < nearestDepth) { nearestPos = sp; nearestDepth = d; }
    }
    vec2 mv = texelFetch(r_mv, nearestPos, 0).xy;
    imageStore(rw_dilated_depth, pos, vec4(nearestDepth));
    imageStore(rw_dilated_mv, pos, vec4(mv, 0.0, 0.0));
})";

// Compute shader: Clear reprojection buffer
static const char *kClearSrc = R"(#version 310 es
layout(local_size_x=8,local_size_y=8) in;
layout(r32ui, binding=0) writeonly uniform highp uimage2D rw_reproj;
void main() {
    imageStore(rw_reproj, ivec2(gl_GlobalInvocationID.xy), uvec4(0xFFFFFFFFu));
})";

// Compute shader: Reproject with atomicMin (from MobFGSR Reproject_I.comp)
#ifdef SHARK_HYPEROS_PORT
// [SHARK-PATCH] Optimized Reproject: supports direct bilinear block-MV sampling
// (mvScale) and skips depth fetch when hasDepth == 0, eliminating MVUpsample +
// Dilate passes.
static const char *kReprojectSrc = R"(#version 310 es
#extension GL_OES_shader_image_atomic : require
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform mediump sampler2D r_depth;
layout(binding=1) uniform mediump sampler2D r_cur_mv;
layout(binding=2) uniform mediump sampler2D r_prev_mv;
layout(r32ui, binding=0) coherent uniform highp uimage2D rw_reproj;
uniform ivec2 renderSize;
uniform float delta;
uniform vec2 mvScale;
uniform int hasDepth;
const uint depthBits = 11u;
const uint xBits = 11u;
const uint yBits = 10u;
const uint maxDepth = (1u << depthBits) - 1u;
const int minX = -(1 << (int(xBits)-1));
const int minY = -(1 << (int(yBits)-1));
const int maxX = (1 << (int(xBits)-1)) - 1;
const int maxY_ = (1 << (int(yBits)-1)) - 1;
void main() {
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(pos, renderSize))) return;
    vec2 rs = vec2(renderSize);
    vec2 uv = (vec2(pos) + 0.5) / rs;
    vec2 mv_t1 = textureLod(r_cur_mv, uv, 0.0).xy * mvScale;
    vec2 uv_t0 = clamp(uv - mv_t1, vec2(0.0), vec2(1.0));
    vec2 mv_t0 = textureLod(r_prev_mv, uv_t0, 0.0).xy * mvScale;
    float d2 = delta * 0.5;
    float dw = delta * delta * 0.5;
    vec2 uvDelta = uv + (-1.0+d2+dw)*mv_t1 + (d2-dw)*mv_t0;
    if (all(greaterThanEqual(uvDelta, vec2(0.0))) && all(lessThanEqual(uvDelta, vec2(1.0)))) {
        ivec2 posDelta = clamp(ivec2(uvDelta * rs), ivec2(0), renderSize - ivec2(1));
        uint uD = 0u;
        if (hasDepth != 0) {
            float depth = texelFetch(r_depth, pos, 0).x;
            uD = uint(float(maxDepth) * depth);
        }
        ivec2 rel = clamp(posDelta - pos, ivec2(minX,minY), ivec2(maxX,maxY_));
        uvec2 uRel = uvec2(rel - ivec2(minX,minY));
        uint data = (uD << (32u-depthBits)) | (uRel.x << yBits) | uRel.y;
        imageAtomicMin(rw_reproj, posDelta, data);
    }
})";
#else
static const char *kReprojectSrc = R"(#version 310 es
// imageAtomicMin is not core until ES 3.2; on 3.1 it must be asked for by name.
// Adreno 840 advertises GL_OES_shader_image_atomic, so this compiles here —
// without it the shader failed with "requires extension ... to be enabled" and
// took the whole MobFGSR pipeline down with it.
#extension GL_OES_shader_image_atomic : require
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform mediump sampler2D r_depth;
layout(binding=1) uniform mediump sampler2D r_cur_mv;
layout(binding=2) uniform mediump sampler2D r_prev_mv;
layout(r32ui, binding=0) coherent uniform highp uimage2D rw_reproj;
uniform ivec2 renderSize;
uniform float delta;
const uint depthBits = 11u;
const uint xBits = 11u;
const uint yBits = 10u;
const uint maxDepth = (1u << depthBits) - 1u;
const int minX = -(1 << (int(xBits)-1));
const int minY = -(1 << (int(yBits)-1));
const int maxX = (1 << (int(xBits)-1)) - 1;
const int maxY_ = (1 << (int(yBits)-1)) - 1;
void main() {
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(pos, renderSize))) return;
    vec2 rsInv = 1.0 / vec2(renderSize);
    vec2 uv = (vec2(pos) + 0.5) * rsInv;
    vec2 mv_t1 = texelFetch(r_cur_mv, pos, 0).xy;
    ivec2 pos_t0 = ivec2((uv - mv_t1) * vec2(renderSize));
    vec2 mv_t0 = texelFetch(r_prev_mv, clamp(pos_t0,ivec2(0),renderSize-ivec2(1)), 0).xy;
    float d2 = delta * 0.5;
    float dw = delta * delta * 0.5;
    vec2 uvDelta = uv + (-1.0+d2+dw)*mv_t1 + (d2-dw)*mv_t0;
    if (all(greaterThanEqual(uvDelta, vec2(0.0))) && all(lessThanEqual(uvDelta, vec2(1.0)))) {
        ivec2 posDelta = ivec2(uvDelta * vec2(renderSize));
        float depth = texelFetch(r_depth, pos, 0).x;
        uint uD = uint(float(maxDepth) * depth);
        ivec2 rel = clamp(posDelta - pos, ivec2(minX,minY), ivec2(maxX,maxY_));
        uvec2 uRel = uvec2(rel - ivec2(minX,minY));
        uint data = (uD << (32u-depthBits)) | (uRel.x << yBits) | uRel.y;
        imageAtomicMin(rw_reproj, posDelta, data);
    }
})";
#endif

// Compute shader: Fill holes in reprojection (from MobFGSR Fill.comp)
#ifdef SHARK_HYPEROS_PORT
// [SHARK-PATCH] Fast-path early-out: when hasDepth == 0 and center != INV (~95%
// of pixels), all valid neighbors have identical depth (0.0) so the 8-tap loop
// is mathematically a no-op.
static const char *kFillSrc = R"(#version 310 es
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform highp usampler2D r_reproj;
layout(r32ui, binding=0) writeonly uniform highp uimage2D rw_filled;
uniform ivec2 renderSize;
uniform int hasDepth;
const uint INV = 0xFFFFFFFFu;
const uint depthBits = 11u;
float unpackDepth(uint d) { return float(d >> (32u-depthBits)) / float((1u<<depthBits)-1u); }
void main() {
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(pos, renderSize))) return;
    uint center = texelFetch(r_reproj, pos, 0).x;
    if (hasDepth == 0 && center != INV) {
        imageStore(rw_filled, pos, uvec4(center));
        return;
    }
    float cDepth = unpackDepth(center);
    float nearest = 1.0;
    uint selected = INV;
    uint mask = 1u << 4u;
    const ivec2 off[9] = ivec2[9](
        ivec2(-1,-1),ivec2(-1,0),ivec2(-1,1),
        ivec2(0,-1),ivec2(0,0),ivec2(0,1),
        ivec2(1,-1),ivec2(1,0),ivec2(1,1));
    for (int i=0; i<9; i++) {
        if (i==4) continue;
        ivec2 np = clamp(pos+off[i], ivec2(0), renderSize-ivec2(1));
        uint nd = texelFetch(r_reproj, np, 0).x;
        float nDepth = unpackDepth(nd);
        float diff = cDepth - nDepth;
        if (nd != INV && diff > 0.0005) {
            if (nDepth < nearest) { nearest = nDepth; selected = nd; }
        } else { mask |= (1u << uint(i)); }
    }
    const uint rej[4] = uint[4](
        (1u<<0u)|(1u<<1u)|(1u<<3u)|(1u<<4u),
        (1u<<1u)|(1u<<2u)|(1u<<4u)|(1u<<5u),
        (1u<<3u)|(1u<<4u)|(1u<<6u)|(1u<<7u),
        (1u<<4u)|(1u<<5u)|(1u<<7u)|(1u<<8u));
    bool reject = ((mask&rej[0])==rej[0])||((mask&rej[1])==rej[1])||
                  ((mask&rej[2])==rej[2])||((mask&rej[3])==rej[3]);
    uint result;
    if (reject) { result = (center != INV) ? center : INV; }
    else { result = selected; }
    imageStore(rw_filled, pos, uvec4(result));
})";
#else
static const char *kFillSrc = R"(#version 310 es
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform highp usampler2D r_reproj;
layout(r32ui, binding=0) writeonly uniform highp uimage2D rw_filled;
uniform ivec2 renderSize;
const uint INV = 0xFFFFFFFFu;
const uint depthBits = 11u;
float unpackDepth(uint d) { return float(d >> (32u-depthBits)) / float((1u<<depthBits)-1u); }
void main() {
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(pos, renderSize))) return;
    uint center = texelFetch(r_reproj, pos, 0).x;
    float cDepth = unpackDepth(center);
    float nearest = 1.0;
    uint selected = INV;
    uint mask = 1u << 4u;
    const ivec2 off[9] = ivec2[9](
        ivec2(-1,-1),ivec2(-1,0),ivec2(-1,1),
        ivec2(0,-1),ivec2(0,0),ivec2(0,1),
        ivec2(1,-1),ivec2(1,0),ivec2(1,1));
    for (int i=0; i<9; i++) {
        if (i==4) continue;
        ivec2 np = clamp(pos+off[i], ivec2(0), renderSize-ivec2(1));
        uint nd = texelFetch(r_reproj, np, 0).x;
        float nDepth = unpackDepth(nd);
        float diff = cDepth - nDepth;
        if (nd != INV && diff > 0.0005) {
            if (nDepth < nearest) { nearest = nDepth; selected = nd; }
        } else { mask |= (1u << uint(i)); }
    }
    const uint rej[4] = uint[4](
        (1u<<0u)|(1u<<1u)|(1u<<3u)|(1u<<4u),
        (1u<<1u)|(1u<<2u)|(1u<<4u)|(1u<<5u),
        (1u<<3u)|(1u<<4u)|(1u<<6u)|(1u<<7u),
        (1u<<4u)|(1u<<5u)|(1u<<7u)|(1u<<8u));
    bool reject = ((mask&rej[0])==rej[0])||((mask&rej[1])==rej[1])||
                  ((mask&rej[2])==rej[2])||((mask&rej[3])==rej[3]);
    uint result;
    if (reject) { result = (center != INV) ? center : INV; }
    else { result = selected; }
    imageStore(rw_filled, pos, uvec4(result));
})";
#endif

// Compute shader: HUD mask — per-BLOCK accumulation of screen-static content
// (minimap frames, HP bars, buttons, prompts). Runs on the motion-estimation
// block grid (8x8 px on Adreno 840), so one texel per ME block; the warp
// shader bilinearly upsamples it for free.
//
// Two tests, both required — luma alone is fooled by static sky/ground, MV
// alone is fooled by small-magnitude real motion:
//   1. 9-tap mean |Δluma| at the block centre ≈ 0   (content isn't changing)
//   2. the block's motion vector length < threshold (ME agrees it isn't moving)
// A static block accumulates toward 1 (+0.10/frame ≈ 10 frames to lock), a
// moved block releases fast (−0.50/frame ≈ 2 frames) so it can never smear.
// Note this is SAFE for static WORLD content too: static world pixels are
// identical in curr and prev, so pinning them to curr is exact, not a guess.
static const char *kHudMaskSrc = R"(#version 310 es
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform mediump sampler2D r_curr_luma;
layout(binding=1) uniform mediump sampler2D r_prev_luma;
layout(binding=2) uniform highp sampler2D r_block_mv;
layout(binding=3) uniform mediump sampler2D r_prev_mask;
// r32f, NOT r8: ESSL 3.10 only guarantees rgba32f/rgba16f/r32f/rgba8/
// rgba8_snorm/rgba*ui/r32ui/rgba*i/r32i as image formats. The Adreno compiler
// rejects r8, which failed the whole of initMobFGSR and silently downgraded
// method=motion to extrapolation.
layout(r32f, binding=0) writeonly uniform highp image2D rw_mask;
uniform ivec2 lumaSize;
uniform ivec2 blockSize;
uniform float lumaThr;
uniform float mvThr;
uniform float upRate;
uniform float downRate;
uniform float worldThr;
uniform float structThr;

float gradAt(mediump sampler2D t, ivec2 p, ivec2 lim) {
    float l = texelFetch(t, clamp(p + ivec2(-1, 0), ivec2(0), lim), 0).x;
    float r = texelFetch(t, clamp(p + ivec2( 1, 0), ivec2(0), lim), 0).x;
    float u = texelFetch(t, clamp(p + ivec2( 0,-1), ivec2(0), lim), 0).x;
    float d = texelFetch(t, clamp(p + ivec2( 0, 1), ivec2(0), lim), 0).x;
    return abs(r - l) + abs(d - u);
}

void main() {
    ivec2 blk = ivec2(gl_GlobalInvocationID.xy);
    ivec2 maskSize = imageSize(rw_mask);
    if (any(greaterThanEqual(blk, maskSize))) return;
    ivec2 lim = lumaSize - ivec2(1);

    // What is the WORLD doing around this block?
    //
    // Sampled at THREE scales, not one. A single tight ring only works for HUD
    // smaller than the ring: for a block in the middle of the minimap every
    // neighbour is still minimap, so the world reads as motionless, no evidence
    // is gathered, and the interior of every large element stays unmasked while
    // only its edges get protected. Strides of 3/10/24 blocks (24/80/192px at
    // an 8px block) escape everything from a skill icon to a dialogue box.
    vec2  worldSum = vec2(0.0);
    float worldMag = 0.0;
    int   n = 0;
    for (int ring = 0; ring < 3; ring++) {
        int step = (ring == 0) ? 3 : ((ring == 1) ? 10 : 24);
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                if (dx == 0 && dy == 0) continue;
                ivec2 q = clamp(blk + ivec2(dx, dy) * step,
                                ivec2(0), maskSize - ivec2(1));
                vec2 m = texelFetch(r_block_mv, q, 0).xy;
                worldSum += m;
                worldMag += length(m);
                n++;
            }
        }
    }
    worldMag /= float(n);
    vec2 worldDir = (length(worldSum) > 1e-5) ? normalize(worldSum) : vec2(0.0);

    // STRUCTURE PERSISTENCE — the signal that survives transparency.
    //
    // Game HUD is semi-transparent: the world shows through it, so the
    // COMPOSITED pixels genuinely move when the camera turns, block motion
    // estimation reports real motion, and a rule that releases the mask on
    // "moves with the world" therefore unmasks exactly the elements it was
    // meant to protect — the more transparent the element, the faster it is
    // released. That is why the icon row, the skill buttons and the party
    // panel kept ghosting.
    //
    // What does NOT move is the element's own edge pattern: an icon outline
    // sits on the SAME pixels in both frames, while world edges shift. So
    // compare the gradient image at fixed screen positions instead of the
    // colour. High edge energy that is identical frame to frame is
    // screen-locked content, transparent or not.
    ivec2 c = blk * blockSize + blockSize / 2;
    float diff = 0.0;
    float gCur = 0.0;
    float gDif = 0.0;
    for (int dy = -2; dy <= 2; dy += 2) {
        for (int dx = -2; dx <= 2; dx += 2) {
            ivec2 p = clamp(c + ivec2(dx, dy), ivec2(0), lim);
            diff += abs(texelFetch(r_curr_luma, p, 0).x -
                        texelFetch(r_prev_luma, p, 0).x);
        }
    }
    diff /= 9.0;
    for (int dy = -2; dy <= 2; dy += 4) {
        for (int dx = -2; dx <= 2; dx += 4) {
            ivec2 p = clamp(c + ivec2(dx, dy), ivec2(0), lim);
            float a = gradAt(r_curr_luma, p, lim);
            float b = gradAt(r_prev_luma, p, lim);
            gCur += a;
            gDif += abs(a - b);
        }
    }
    gCur *= 0.25;
    gDif *= 0.25;
    // 1 = the edge pattern is identical to last frame, 0 = completely redrawn.
    float structStable = 1.0 - clamp(gDif / max(gCur, 1e-4), 0.0, 1.0);
    bool  hasStructure = gCur > structThr;

    vec2  mvPx  = texelFetch(r_block_mv, blk, 0).xy;
    float mvLen = length(mvPx);
    float prev  = texelFetch(r_prev_mask, blk, 0).x;

    bool worldMoving = worldMag > worldThr;
    bool selfStill   = mvLen < mvThr;
    bool locked      = hasStructure && structStable > 0.70;

    // Release needs BOTH: it moves with the world AND its edges are being
    // redrawn as it goes. Translucent HUD satisfies the first and never the
    // second, which is precisely the case the previous rule got wrong.
    bool movesWithWorld = worldMoving && mvLen > mvThr &&
                          dot(mvPx / max(mvLen, 1e-5), worldDir) > 0.7 &&
                          structStable < 0.40;

    float m = prev;
    if (movesWithWorld) {
        m -= downRate;
    } else if (worldMoving && (selfStill || locked)) {
        // Full credit when the pixels are also unchanging (opaque static HUD),
        // half credit otherwise — that half is what carries animated and
        // translucent HUD, which changes every frame but never moves away.
        m += (diff < lumaThr || (locked && selfStill)) ? upRate : upRate * 0.5;
    }
    // Otherwise the frame carries no information about this block (camera
    // still, whole scene static) — hold rather than guess. Costs nothing: with
    // no motion there is nothing for the warp to get wrong.

    imageStore(rw_mask, blk, vec4(clamp(m, 0.0, 1.0)));
})";

// Compute shader: Warp + blend interpolation (from MobFGSR Warp_I.comp)
#ifdef SHARK_HYPEROS_PORT
// [SHARK-PATCH] Optimized Fragment-Shader Warp (#version 300 es, paired with
// kLumaVertSrc):
//  - Renders directly into synthFrames[i].glTex (eliminates 27 MB
//  glCopyImageSubData at 3.2K)
//  - Enables Adreno hardware VRS 2x2 (glShadingRateQCOM) on 3.2K output
//  - Reads motion/reprojection from workSize grid (1600x1064 on 3.2K) while
//  sampling FULL-RES color!
//  - Skips depth fetches when hasDepth == 0.
static const char *kWarpFragSrc = R"(#version 300 es
precision mediump float;
precision highp int;
in highp vec2 vUV;
out vec4 outColor;
uniform highp usampler2D r_filled;
uniform mediump sampler2D r_cur_color;
uniform mediump sampler2D r_prev_color;
uniform mediump sampler2D r_cur_depth;
uniform mediump sampler2D r_prev_depth;
uniform mediump sampler2D r_cur_mv;
uniform mediump sampler2D r_prev_mv;
uniform mediump sampler2D r_hud_mask;
uniform ivec2 workSize;
uniform float delta;
uniform vec2 mvScale;
uniform int hasDepth;
uniform float depthThreshold;
uniform float colorThreshold;
uniform float hudStrength;
uniform float holeAnchor;
uniform float ghostStrength;
const uint INV = 0xFFFFFFFFu;
const uint xBits = 11u;
const uint yBits = 10u;
const int minX = -(1 << (int(xBits)-1));
const int minY = -(1 << (int(yBits)-1));
ivec2 unpackSrc(uint d, ivec2 tgt) {
    uint ux = (d >> yBits) & ((1u<<xBits)-1u);
    uint uy = d & ((1u<<yBits)-1u);
    return tgt - (ivec2(ux,uy) + ivec2(minX,minY));
}
void main() {
    highp vec2 uv = vUV;
    highp vec2 ws = vec2(workSize);
    ivec2 wPos = clamp(ivec2(uv * ws), ivec2(0), workSize - ivec2(1));
    uint packed = texelFetch(r_filled, wPos, 0).x;
    vec2 mv_t1;
    ivec2 srcPos = ivec2(-1);
    if (packed == INV) {
        if (holeAnchor > 0.5) {
            outColor = vec4(textureLod(r_cur_color, uv, 0.0).rgb, 1.0);
            return;
        }
        mv_t1 = textureLod(r_prev_mv, uv, 0.0).xy * mvScale;
    } else {
        srcPos = clamp(unpackSrc(packed, wPos), ivec2(0), workSize - ivec2(1));
        highp vec2 uv_t1 = (vec2(srcPos) + 0.5) / ws;
        mv_t1 = textureLod(r_cur_mv, uv_t1, 0.0).xy * mvScale;
    }
    highp vec2 sampleUV_t1, sampleUV_t0;
    if (srcPos.x < 0) {
        sampleUV_t1 = uv + mv_t1 * (1.0 - delta);
        sampleUV_t0 = uv - mv_t1 * delta;
    } else {
        highp vec2 uv_t1 = (vec2(srcPos) + 0.5) / ws;
        highp vec2 uv_t0 = clamp(uv_t1 - mv_t1, vec2(0.0), vec2(1.0));
        vec2 mv_t0 = textureLod(r_prev_mv, uv_t0, 0.0).xy * mvScale;
        float d2 = delta * 0.5;
        float dw = delta * delta * 0.5;
        sampleUV_t0 = uv + (-d2 - dw) * mv_t1 + (-d2 + dw) * mv_t0;
        sampleUV_t1 = mv_t1 + sampleUV_t0;
    }
    vec3 c1 = textureLod(r_cur_color, clamp(sampleUV_t1, vec2(0.0), vec2(1.0)), 0.0).rgb;
    vec3 c0 = textureLod(r_prev_color, clamp(sampleUV_t0, vec2(0.0), vec2(1.0)), 0.0).rgb;
    float d1 = 0.0;
    float d0 = 0.0;
    float dd = 0.0;
    if (hasDepth != 0) {
        d1 = textureLod(r_cur_depth, clamp(sampleUV_t1, vec2(0.0), vec2(1.0)), 0.0).x;
        d0 = textureLod(r_prev_depth, clamp(sampleUV_t0, vec2(0.0), vec2(1.0)), 0.0).x;
        dd = abs(d0 - d1);
    }
    vec3 color;
    if (any(lessThan(sampleUV_t0, vec2(0.0))) || any(greaterThan(sampleUV_t0, vec2(1.0)))) {
        color = c1;
    } else if (any(lessThan(sampleUV_t1, vec2(0.0))) || any(greaterThan(sampleUV_t1, vec2(1.0)))) {
        color = c0;
    } else if (dd < depthThreshold) {
        vec3 cd = abs(c1 - c0);
        float ld = cd.r * 0.5 + cd.b * 0.5 + cd.g;
        if (ld < colorThreshold) {
            color = delta < 0.5 ? c0 : c1;
        } else {
            color = mix(c0, c1, delta);
            float ghost = clamp((ld - colorThreshold) * 8.0, 0.0, 1.0) * ghostStrength;
            if (ghost > 0.0) {
                vec3 near_ = delta < 0.5 ? c0 : c1;
                color = mix(color, near_, ghost * 0.75);
            }
        }
    } else {
        color = d1 > d0 ? c1 : c0;
    }

    float hud = textureLod(r_hud_mask, uv, 0.0).x * hudStrength;
    if (hud > 0.0) {
        vec3 px = textureLod(r_cur_color, uv, 0.0).rgb;
        color = mix(color, px, clamp(hud, 0.0, 1.0));
    }
    outColor = vec4(color, 1.0);
})";
#else
// [SHARK-PATCH] Legacy compute warp retained for non-port builds
static const char *kWarpSrc = R"(#version 310 es
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform highp usampler2D r_filled;
layout(binding=1) uniform mediump sampler2D r_cur_color;
layout(binding=2) uniform mediump sampler2D r_prev_color;
layout(binding=3) uniform mediump sampler2D r_cur_depth;
layout(binding=4) uniform mediump sampler2D r_prev_depth;
layout(binding=5) uniform mediump sampler2D r_cur_mv;
layout(binding=6) uniform mediump sampler2D r_prev_mv;
layout(binding=7) uniform mediump sampler2D r_hud_mask;
layout(rgba8, binding=0) writeonly uniform mediump image2D rw_result;
uniform ivec2 renderSize;
uniform float delta;
uniform float depthThreshold;
uniform float colorThreshold;
uniform float hudStrength;
uniform float holeAnchor;    // 1 = pin deep-occlusion holes to the real pixel
uniform float ghostStrength; // 1 = damp blend when warped samples disagree
const uint INV = 0xFFFFFFFFu;
const uint depthBits = 11u;
const uint xBits = 11u;
const uint yBits = 10u;
const int minX = -(1 << (int(xBits)-1));
const int minY = -(1 << (int(yBits)-1));
ivec2 unpackSrc(uint d, ivec2 tgt) {
    uint ux = (d >> yBits) & ((1u<<xBits)-1u);
    uint uy = d & ((1u<<yBits)-1u);
    return tgt - (ivec2(ux,uy) + ivec2(minX,minY));
}
void main() {
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(pos, renderSize))) return;
    vec2 rsInv = 1.0 / vec2(renderSize);
    vec2 uv = (vec2(pos) + 0.5) * rsInv;
    uint packed = texelFetch(r_filled, pos, 0).x;
    vec2 mv_t1;
    ivec2 srcPos = ivec2(-1);
    if (packed == INV) {
        // DEEP HOLE: the scatter-reprojection placed no source here — this is
        // a disocclusion (background revealed behind the moving character,
        // content entering past the frame edge). The legacy behaviour guessed
        // an MV from the *previous* frame's field and blended two warped
        // samples along it — the exact manufacturing recipe for the classic
        // frame-gen double-exposure "shadow trail" trailing the character.
        // Anchoring to the real current pixel is artifact-free: the content
        // at that exact location is the CORRECT instantaneous content.
        if (holeAnchor > 0.5) {
            vec3 px = texelFetch(r_cur_color, pos, 0).rgb;
            imageStore(rw_result, pos, vec4(px, 1.0));
            return;
        }
        mv_t1 = texelFetch(r_prev_mv, pos, 0).xy;
    } else {
        srcPos = unpackSrc(packed, pos);
        srcPos = clamp(srcPos, ivec2(0), renderSize - ivec2(1));
        mv_t1 = texelFetch(r_cur_mv, srcPos, 0).xy;
    }
    vec2 sampleUV_t1, sampleUV_t0;
    if (srcPos.x < 0) {
        sampleUV_t1 = uv + mv_t1 * (1.0 - delta);
        sampleUV_t0 = uv - mv_t1 * delta;
    } else {
        vec2 uv_t1 = (vec2(srcPos) + 0.5) * rsInv;
        vec2 uv_t0 = uv_t1 - mv_t1;
        vec2 mv_t0 = textureLod(r_prev_mv, uv_t0, 0.0).xy;
        float d2 = delta * 0.5;
        float dw = delta * delta * 0.5;
        sampleUV_t0 = uv + (-d2 - dw) * mv_t1 + (-d2 + dw) * mv_t0;
        sampleUV_t1 = mv_t1 + sampleUV_t0;
    }
    vec3 c1 = textureLod(r_cur_color, clamp(sampleUV_t1, vec2(0.0), vec2(1.0)), 0.0).rgb;
    vec3 c0 = textureLod(r_prev_color, clamp(sampleUV_t0, vec2(0.0), vec2(1.0)), 0.0).rgb;
    float d1 = texelFetch(r_cur_depth, clamp(ivec2(sampleUV_t1*vec2(renderSize)),ivec2(0),renderSize-ivec2(1)), 0).x;
    float d0 = texelFetch(r_prev_depth, clamp(ivec2(sampleUV_t0*vec2(renderSize)),ivec2(0),renderSize-ivec2(1)), 0).x;
    vec3 color;
    float dd = abs(d0 - d1);
    if (any(lessThan(sampleUV_t0, vec2(0.0))) || any(greaterThan(sampleUV_t0, vec2(1.0)))) {
        color = c1;
    } else if (any(lessThan(sampleUV_t1, vec2(0.0))) || any(greaterThan(sampleUV_t1, vec2(1.0)))) {
        color = c0;
    } else if (dd < depthThreshold) {
        vec3 cd = abs(c1 - c0);
        float ld = cd.r * 0.5 + cd.b * 0.5 + cd.g;
        if (ld < colorThreshold) {
            color = delta < 0.5 ? c0 : c1;
        } else {
            color = mix(c0, c1, delta);
            // Anti-ghost damping: a large disagreement between the two warped
            // samples means this pixel's MV is unreliable (silhouette edge of
            // a running character, animated/damage text, ME miss). Blending
            // them 50/50 manufactures two offset ghosts; damping toward the
            // temporally closer sample keeps ONE clean image instead.
            float ghost = clamp((ld - colorThreshold) * 8.0, 0.0, 1.0)
                          * ghostStrength;
            if (ghost > 0.0) {
                vec3 near_ = delta < 0.5 ? c0 : c1;
                color = mix(color, near_, ghost * 0.75);
            }
        }
    } else {
        color = d1 > d0 ? c1 : c0;
    }

    // HUD ghost protection: screen-static pixels (minimap, bars, prompts)
    // must NOT show the interpolated blend — anchor them to the real current
    // frame at their exact position. Static world pixels are unaffected in
    // practice (they match curr anyway).
    float hud = textureLod(r_hud_mask, uv, 0.0).x * hudStrength;
    if (hud > 0.0) {
        vec3 px = texelFetch(r_cur_color, pos, 0).rgb;
        color = mix(color, px, clamp(hud, 0.0, 1.0));
    }
    imageStore(rw_result, pos, vec4(color, 1.0));
})";
#endif

// Helper: compile a GLES compute shader program from source
static GLuint compileComputeProgram(const char *src, const char *name) {
  GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
  glShaderSource(shader, 1, &src, nullptr);
  glCompileShader(shader);
  GLint ok = 0;
  glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    char log[512];
    glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
    ALOGE("AFME: %s compile error: %s", name, log);
    glDeleteShader(shader);
    return 0;
  }
  GLuint prog = glCreateProgram();
  glAttachShader(prog, shader);
  glLinkProgram(prog);
  glDeleteShader(shader);
  GLint linked = 0;
  glGetProgramiv(prog, GL_LINK_STATUS, &linked);
  if (!linked) {
    char log[512];
    glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
    ALOGE("AFME: %s link error: %s", name, log);
    glDeleteProgram(prog);
    return 0;
  }
  ALOGI("AFME: %s compiled OK (prog=%u)", name, prog);
  return prog;
}

// Helper: create a GLES texture with specific format
static GLuint createGLTex(GLenum internalFormat, uint32_t w, uint32_t h,
                          GLenum filter) {
  GLuint tex;
  glGenTextures(1, &tex);
  glBindTexture(GL_TEXTURE_2D, tex);
  glTexStorage2D(GL_TEXTURE_2D, 1, internalFormat, w, h);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glBindTexture(GL_TEXTURE_2D, 0);
  return tex;
}

static bool initMobFGSR(AFMEContext &ctx) {
  // Must be called with AFME's EGL context current
  if (!ctx.glTexEstimateMotion) {
    ALOGW("AFME: MobFGSR init skipped — no HW motion estimation");
    return false;
  }

  uint32_t w = ctx.extent.width;
  uint32_t h = ctx.extent.height;

  // Query HW motion estimation block size
  glGetIntegerv(GL_MOTION_ESTIMATION_SEARCH_BLOCK_X_QCOM, &ctx.motionBlockX);
  glGetIntegerv(GL_MOTION_ESTIMATION_SEARCH_BLOCK_Y_QCOM, &ctx.motionBlockY);
  ALOGI("AFME: Motion estimation block size: %dx%d", ctx.motionBlockX,
        ctx.motionBlockY);

#ifdef SHARK_HYPEROS_PORT
  // [SHARK-PATCH] Optimized MobFGSR init:
  //  1) Half-res motion/reprojection grid on QHD+/3K (>2.65M px) -> 4x less
  //  compute/atomics. 2) Skip MVUpsample + Dilate + 8 full-res buffers when
  //  glTexGenerateDisparity == nullptr. 3) Compile Warp as a fullscreen
  //  fragment shader (direct AHB output + HW VRS 2x2). 4) Cache all uniform
  //  locations once.
  const uint32_t bx = (ctx.motionBlockX > 0) ? (uint32_t)ctx.motionBlockX : 8u;
  const uint32_t by = (ctx.motionBlockY > 0) ? (uint32_t)ctx.motionBlockY : 8u;
  ctx.mobScale = ((uint64_t)w * (uint64_t)h > 2650000ULL) ? 2u : 1u;
  uint32_t workW = ((w / ctx.mobScale) / bx) * bx;
  uint32_t workH = ((h / ctx.mobScale) / by) * by;
  if (workW < bx * 8u)
    workW = bx * 8u;
  if (workH < by * 8u)
    workH = by * 8u;
  ctx.mobWorkW = workW;
  ctx.mobWorkH = workH;
  ctx.mobHasDepth = (ctx.glTexGenerateDisparity != nullptr);

  // Luma fragment program
  {
    GLuint vs = compileShader(GL_VERTEX_SHADER, kLumaVertSrc);
    GLuint fs = compileShader(GL_FRAGMENT_SHADER, kLumaFragSrc);
    if (vs && fs) {
      ctx.lumaConvertProg = glCreateProgram();
      glAttachShader(ctx.lumaConvertProg, vs);
      glAttachShader(ctx.lumaConvertProg, fs);
      glLinkProgram(ctx.lumaConvertProg);
      GLint linked = 0;
      glGetProgramiv(ctx.lumaConvertProg, GL_LINK_STATUS, &linked);
      if (!linked) {
        char log[512];
        glGetProgramInfoLog(ctx.lumaConvertProg, sizeof(log), nullptr, log);
        ALOGE("AFME: Luma program link error: %s", log);
        glDeleteProgram(ctx.lumaConvertProg);
        ctx.lumaConvertProg = 0;
      } else {
        ctx.lumaSrcLoc = glGetUniformLocation(ctx.lumaConvertProg, "uSrc");
        glGenFramebuffers(1, &ctx.lumaFbo);
        glGenVertexArrays(1, &ctx.lumaVao);
        ALOGI("AFME: Luma render program ready (prog=%u)", ctx.lumaConvertProg);
      }
    }
    if (vs)
      glDeleteShader(vs);
    if (fs)
      glDeleteShader(fs);
  }

  // Fragment-shader Warp program (reuses kLumaVertSrc + lumaVao)
  {
    GLuint vs = compileShader(GL_VERTEX_SHADER, kLumaVertSrc);
    GLuint fs = compileShader(GL_FRAGMENT_SHADER, kWarpFragSrc);
    if (vs && fs) {
      ctx.warpProg = glCreateProgram();
      glAttachShader(ctx.warpProg, vs);
      glAttachShader(ctx.warpProg, fs);
      glLinkProgram(ctx.warpProg);
      GLint linked = 0;
      glGetProgramiv(ctx.warpProg, GL_LINK_STATUS, &linked);
      if (!linked) {
        char log[512];
        glGetProgramInfoLog(ctx.warpProg, sizeof(log), nullptr, log);
        ALOGE("AFME: WarpFrag link error: %s", log);
        glDeleteProgram(ctx.warpProg);
        ctx.warpProg = 0;
      } else {
        glGenFramebuffers(1, &ctx.warpFbo);
        ALOGI("AFME: WarpFrag compiled OK (prog=%u)", ctx.warpProg);
      }
    }
    if (vs)
      glDeleteShader(vs);
    if (fs)
      glDeleteShader(fs);
  }

  if (ctx.mobHasDepth) {
    ctx.mvUpsampleProg = compileComputeProgram(kMVUpsampleSrc, "MVUpsample");
    ctx.dilateProg = compileComputeProgram(kDilateSrc, "Dilate");
  }
  ctx.clearProg = compileComputeProgram(kClearSrc, "Clear");
  ctx.reprojectProg = compileComputeProgram(kReprojectSrc, "Reproject");
  ctx.fillProg = compileComputeProgram(kFillSrc, "Fill");
  ctx.hudMaskProg = compileComputeProgram(kHudMaskSrc, "HudMask");

  if (!ctx.lumaConvertProg || !ctx.clearProg || !ctx.reprojectProg ||
      !ctx.fillProg || !ctx.warpProg || !ctx.hudMaskProg ||
      (ctx.mobHasDepth && (!ctx.mvUpsampleProg || !ctx.dilateProg))) {
    ALOGE("AFME: MobFGSR shader compilation failed");
    return false;
  }

  // Cache all uniform locations once
  ctx.uReprojRenderSize = glGetUniformLocation(ctx.reprojectProg, "renderSize");
  ctx.uReprojDelta = glGetUniformLocation(ctx.reprojectProg, "delta");
  ctx.uReprojMvScale = glGetUniformLocation(ctx.reprojectProg, "mvScale");
  ctx.uReprojHasDepth = glGetUniformLocation(ctx.reprojectProg, "hasDepth");

  ctx.uFillRenderSize = glGetUniformLocation(ctx.fillProg, "renderSize");
  ctx.uFillHasDepth = glGetUniformLocation(ctx.fillProg, "hasDepth");

  ctx.uHudLumaSize = glGetUniformLocation(ctx.hudMaskProg, "lumaSize");
  ctx.uHudBlockSize = glGetUniformLocation(ctx.hudMaskProg, "blockSize");
  ctx.uHudLumaThr = glGetUniformLocation(ctx.hudMaskProg, "lumaThr");
  ctx.uHudMvThr = glGetUniformLocation(ctx.hudMaskProg, "mvThr");
  ctx.uHudUpRate = glGetUniformLocation(ctx.hudMaskProg, "upRate");
  ctx.uHudDownRate = glGetUniformLocation(ctx.hudMaskProg, "downRate");
  ctx.uHudWorldThr = glGetUniformLocation(ctx.hudMaskProg, "worldThr");
  ctx.uHudStructThr = glGetUniformLocation(ctx.hudMaskProg, "structThr");

  ctx.uWarpWorkSize = glGetUniformLocation(ctx.warpProg, "workSize");
  ctx.uWarpDelta = glGetUniformLocation(ctx.warpProg, "delta");
  ctx.uWarpMvScale = glGetUniformLocation(ctx.warpProg, "mvScale");
  ctx.uWarpHasDepth = glGetUniformLocation(ctx.warpProg, "hasDepth");
  ctx.uWarpDepthThr = glGetUniformLocation(ctx.warpProg, "depthThreshold");
  ctx.uWarpColorThr = glGetUniformLocation(ctx.warpProg, "colorThreshold");
  ctx.uWarpHudStr = glGetUniformLocation(ctx.warpProg, "hudStrength");
  ctx.uWarpHoleAnchor = glGetUniformLocation(ctx.warpProg, "holeAnchor");
  ctx.uWarpGhostStr = glGetUniformLocation(ctx.warpProg, "ghostStrength");
  ctx.uWarpFilled = glGetUniformLocation(ctx.warpProg, "r_filled");
  ctx.uWarpCurColor = glGetUniformLocation(ctx.warpProg, "r_cur_color");
  ctx.uWarpPrevColor = glGetUniformLocation(ctx.warpProg, "r_prev_color");
  ctx.uWarpCurDepth = glGetUniformLocation(ctx.warpProg, "r_cur_depth");
  ctx.uWarpPrevDepth = glGetUniformLocation(ctx.warpProg, "r_prev_depth");
  ctx.uWarpCurMv = glGetUniformLocation(ctx.warpProg, "r_cur_mv");
  ctx.uWarpPrevMv = glGetUniformLocation(ctx.warpProg, "r_prev_mv");
  ctx.uWarpHudMask = glGetUniformLocation(ctx.warpProg, "r_hud_mask");

  // Set constant Warp sampler unit bindings once
  glUseProgram(ctx.warpProg);
  if (ctx.uWarpFilled >= 0)
    glUniform1i(ctx.uWarpFilled, 0);
  if (ctx.uWarpCurColor >= 0)
    glUniform1i(ctx.uWarpCurColor, 1);
  if (ctx.uWarpPrevColor >= 0)
    glUniform1i(ctx.uWarpPrevColor, 2);
  if (ctx.uWarpCurDepth >= 0)
    glUniform1i(ctx.uWarpCurDepth, 3);
  if (ctx.uWarpPrevDepth >= 0)
    glUniform1i(ctx.uWarpPrevDepth, 4);
  if (ctx.uWarpCurMv >= 0)
    glUniform1i(ctx.uWarpCurMv, 5);
  if (ctx.uWarpPrevMv >= 0)
    glUniform1i(ctx.uWarpPrevMv, 6);
  if (ctx.uWarpHudMask >= 0)
    glUniform1i(ctx.uWarpHudMask, 7);
  glUseProgram(0);

  // Create minimal GLES textures:
  //  - Luma + HW ME run at workW x workH -> mvW x mvH block grid
  //  (high-precision MVs)
  //  - Without HW depth, Reproject (imageAtomicMin) + Fill run at 2x the MV
  //  block grid
  //    (e.g. 400x266 on 3.2K = 425 KB per R32UI target -> 100% L2 cache
  //    resident, 64x fewer atomics than full-res!) while kWarpFragSrc still
  //    samples full native-resolution color.
  uint32_t mvW = workW / bx;
  uint32_t mvH = workH / by;
  ctx.mobReprojW = ctx.mobHasDepth ? workW : (mvW * 2u);
  ctx.mobReprojH = ctx.mobHasDepth ? workH : (mvH * 2u);

  ctx.prevLumaTex = createGLTex(GL_R8, workW, workH, GL_NEAREST);
  ctx.currLumaTex = createGLTex(GL_R8, workW, workH, GL_NEAREST);
  ctx.motionVecBlockTex = createGLTex(GL_RGBA16F, mvW, mvH, GL_LINEAR);
  ctx.prevMotionVecBlockTex = createGLTex(GL_RGBA16F, mvW, mvH, GL_LINEAR);
  ctx.reprojectionTex =
      createGLTex(GL_R32UI, ctx.mobReprojW, ctx.mobReprojH, GL_NEAREST);
  ctx.filledReprojTex =
      createGLTex(GL_R32UI, ctx.mobReprojW, ctx.mobReprojH, GL_NEAREST);

  if (ctx.mobHasDepth) {
    ctx.motionVecTex = createGLTex(GL_RGBA16F, workW, workH, GL_LINEAR);
    ctx.prevMotionVecTex = createGLTex(GL_RGBA16F, workW, workH, GL_LINEAR);
    ctx.depthTex = createGLTex(GL_R32F, workW, workH, GL_LINEAR);
    ctx.prevDepthTex = createGLTex(GL_R32F, workW, workH, GL_LINEAR);
    ctx.dilatedDepthTex = createGLTex(GL_R32F, workW, workH, GL_LINEAR);
    ctx.dilatedMVTex = createGLTex(GL_RGBA16F, workW, workH, GL_LINEAR);
    ctx.prevDilatedDepthTex = createGLTex(GL_R32F, workW, workH, GL_LINEAR);
    ctx.prevDilatedMVTex = createGLTex(GL_RGBA16F, workW, workH, GL_LINEAR);
  }

  // Zero-init block MV ping-pong so frame 1 has no garbage MVs
  {
    std::vector<float> mvZeros((size_t)mvW * (size_t)mvH * 4u, 0.0f);
    for (GLuint t : {ctx.motionVecBlockTex, ctx.prevMotionVecBlockTex}) {
      glBindTexture(GL_TEXTURE_2D, t);
      glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, (GLsizei)mvW, (GLsizei)mvH,
                      GL_RGBA, GL_FLOAT, mvZeros.data());
    }
    glBindTexture(GL_TEXTURE_2D, 0);
  }

  // HUD mask ping-pong at the ME block grid
  ctx.hudMaskTex = createGLTex(GL_R32F, mvW, mvH, GL_LINEAR);
  ctx.prevHudMaskTex = createGLTex(GL_R32F, mvW, mvH, GL_LINEAR);
  {
    std::vector<float> zeros((size_t)mvW * (size_t)mvH, 0.0f);
    for (GLuint t : {ctx.hudMaskTex, ctx.prevHudMaskTex}) {
      glBindTexture(GL_TEXTURE_2D, t);
      glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, (GLsizei)mvW, (GLsizei)mvH,
                      GL_RED, GL_FLOAT, zeros.data());
    }
    glBindTexture(GL_TEXTURE_2D, 0);
  }

  ctx.mobfgsrInitialized = true;
  ALOGI("AFME: MobFGSR-OPT initialized (out %ux%u, work %ux%u [1/%ux], MV "
        "%ux%u, reproj %ux%u, depth=%d, warpFrag+VRS)",
        w, h, workW, workH, ctx.mobScale, mvW, mvH, ctx.mobReprojW,
        ctx.mobReprojH, (int)ctx.mobHasDepth);
  return true;
#else
  // Compile all compute shaders
  // Luminance is a render pass (see kLumaFragSrc for why it cannot be compute)
  {
    GLuint vs = compileShader(GL_VERTEX_SHADER, kLumaVertSrc);
    GLuint fs = compileShader(GL_FRAGMENT_SHADER, kLumaFragSrc);
    if (vs && fs) {
      ctx.lumaConvertProg = glCreateProgram();
      glAttachShader(ctx.lumaConvertProg, vs);
      glAttachShader(ctx.lumaConvertProg, fs);
      glLinkProgram(ctx.lumaConvertProg);
      GLint linked = 0;
      glGetProgramiv(ctx.lumaConvertProg, GL_LINK_STATUS, &linked);
      if (!linked) {
        char log[512];
        glGetProgramInfoLog(ctx.lumaConvertProg, sizeof(log), nullptr, log);
        ALOGE("AFME: Luma program link error: %s", log);
        glDeleteProgram(ctx.lumaConvertProg);
        ctx.lumaConvertProg = 0;
      } else {
        ctx.lumaSrcLoc = glGetUniformLocation(ctx.lumaConvertProg, "uSrc");
        glGenFramebuffers(1, &ctx.lumaFbo);
        glGenVertexArrays(1, &ctx.lumaVao);
        ALOGI("AFME: Luma render program ready (prog=%u)", ctx.lumaConvertProg);
      }
    }
    if (vs)
      glDeleteShader(vs);
    if (fs)
      glDeleteShader(fs);
  }
  ctx.mvUpsampleProg = compileComputeProgram(kMVUpsampleSrc, "MVUpsample");
  ctx.dilateProg = compileComputeProgram(kDilateSrc, "Dilate");
  ctx.clearProg = compileComputeProgram(kClearSrc, "Clear");
  ctx.reprojectProg = compileComputeProgram(kReprojectSrc, "Reproject");
  ctx.fillProg = compileComputeProgram(kFillSrc, "Fill");
  ctx.warpProg = compileComputeProgram(kWarpSrc, "Warp");
  ctx.hudMaskProg = compileComputeProgram(kHudMaskSrc, "HudMask");

  if (!ctx.lumaConvertProg || !ctx.mvUpsampleProg || !ctx.dilateProg ||
      !ctx.clearProg || !ctx.reprojectProg || !ctx.fillProg || !ctx.warpProg ||
      !ctx.hudMaskProg) {
    ALOGE("AFME: MobFGSR shader compilation failed");
    return false;
  }

  // Create GLES textures
  uint32_t mvW = w / ctx.motionBlockX;
  uint32_t mvH = h / ctx.motionBlockY;

  ctx.prevLumaTex = createGLTex(GL_R8, w, h, GL_NEAREST);
  ctx.currLumaTex = createGLTex(GL_R8, w, h, GL_NEAREST);
  ctx.motionVecBlockTex = createGLTex(GL_RGBA16F, mvW, mvH, GL_LINEAR);
  ctx.motionVecTex = createGLTex(GL_RGBA16F, w, h, GL_NEAREST);
  ctx.prevMotionVecTex = createGLTex(GL_RGBA16F, w, h, GL_NEAREST);
  ctx.depthTex = createGLTex(GL_R32F, w, h, GL_NEAREST);
  ctx.prevDepthTex = createGLTex(GL_R32F, w, h, GL_NEAREST);
  ctx.dilatedDepthTex = createGLTex(GL_R32F, w, h, GL_NEAREST);
  ctx.dilatedMVTex = createGLTex(GL_RGBA16F, w, h, GL_NEAREST);
  ctx.prevDilatedDepthTex = createGLTex(GL_R32F, w, h, GL_NEAREST);
  ctx.prevDilatedMVTex = createGLTex(GL_RGBA16F, w, h, GL_NEAREST);
  ctx.reprojectionTex = createGLTex(GL_R32UI, w, h, GL_NEAREST);
  ctx.filledReprojTex = createGLTex(GL_R32UI, w, h, GL_NEAREST);
  ctx.fgResultTex = createGLTex(GL_RGBA8, w, h, GL_LINEAR);

  // HUD mask ping-pong at the ME block grid; LINEAR so the warp pass gets
  // soft mask edges for free (hard 8px block edges would halo visibly).
  ctx.hudMaskTex = createGLTex(GL_R32F, mvW, mvH, GL_LINEAR);
  ctx.prevHudMaskTex = createGLTex(GL_R32F, mvW, mvH, GL_LINEAR);

  // Initialize both mask sides to 0 (no HUD assumed) — garbage would
  // otherwise pollute the first seconds of accumulation. Uploaded rather than
  // cleared through an FBO: R32F is only color-renderable with
  // EXT_color_buffer_float, and an incomplete-FBO clear would leave the masks
  // undefined on any driver that lacks it.
  {
    std::vector<float> zeros((size_t)mvW * (size_t)mvH, 0.0f);
    for (GLuint t : {ctx.hudMaskTex, ctx.prevHudMaskTex}) {
      glBindTexture(GL_TEXTURE_2D, t);
      glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, (GLsizei)mvW, (GLsizei)mvH,
                      GL_RED, GL_FLOAT, zeros.data());
    }
    glBindTexture(GL_TEXTURE_2D, 0);
  }

  ctx.mobfgsrInitialized = true;
  ALOGI("AFME: MobFGSR initialized (%ux%u, MV block %dx%d → %ux%u, hud mask "
        "%ux%u)",
        w, h, ctx.motionBlockX, ctx.motionBlockY, mvW, mvH, mvW, mvH);
  return true;
#endif
}

// MobFGSR stage 1 — per-GAME-frame preparation (delta-independent):
// luminance conversion, HW motion estimation, depth estimation, MV upsample,
// dilation. Run ONCE per real frame; the per-delta warp stage below reuses
// the results for every generated frame (3x/4x no longer recompute ME).
// Must be called with AFME's EGL context current.
#ifdef SHARK_HYPEROS_PORT
static void applyMobFGSRPrepare(AFMEContext &ctx, GLuint currColorTex = 0) {
  const GLuint srcCurrColor = currColorTex ? currColorTex : ctx.currFrame.glTex;
#else
static void applyMobFGSRPrepare(AFMEContext &ctx) {
#endif
#ifdef SHARK_HYPEROS_PORT
  // [SHARK-PATCH] Optimized MobFGSR Stage 1: runs Luma/HW-ME/HudMask at workW x
  // workH, skips MVUpsample + Dilate completely when mobHasDepth == false, uses
  // cached uniforms.
  uint32_t w = ctx.mobWorkW;
  uint32_t h = ctx.mobWorkH;
  int gx = (int)((w + 7) / 8);
  int gy = (int)((h + 7) / 8);

  // Step 1: Convert current frame to luminance (R8) at workW x workH
  glUseProgram(ctx.lumaConvertProg);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, ctx.lumaFbo);
  glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                         GL_TEXTURE_2D, ctx.currLumaTex, 0);
  glViewport(0, 0, (GLsizei)w, (GLsizei)h);
  glDisable(GL_DEPTH_TEST);
  glDisable(GL_SCISSOR_TEST);
  glDisable(GL_BLEND);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, srcCurrColor);
  if (ctx.lumaSrcLoc >= 0)
    glUniform1i(ctx.lumaSrcLoc, 0);
  glBindVertexArray(ctx.lumaVao);
  setFgShadingRate(ctx, GL_SHADING_RATE_2X2_PIXELS_QCOM);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  setFgShadingRate(ctx, GL_SHADING_RATE_1X1_PIXELS_QCOM);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);

  // Step 2: HW motion estimation at workW x workH (4x fewer blocks on 3.2K!)
  ctx.glTexEstimateMotion(ctx.prevLumaTex, ctx.currLumaTex,
                          ctx.motionVecBlockTex);
  glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);

  // Steps 3-5: ONLY when HW depth estimation is present (otherwise Reproject &
  // Warp sample motionVecBlockTex directly with HW bilinear filtering -> 0
  // extra passes!)
  if (ctx.mobHasDepth && ctx.glTexGenerateDisparity) {
    ctx.glTexGenerateDisparity(srcCurrColor, ctx.depthTex);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);

    glUseProgram(ctx.mvUpsampleProg);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, ctx.motionVecBlockTex);
    glUniform1i(glGetUniformLocation(ctx.mvUpsampleProg, "blockMV"), 0);
    glBindImageTexture(0, ctx.motionVecTex, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                       GL_RGBA16F);
    glUniform2i(glGetUniformLocation(ctx.mvUpsampleProg, "renderSize"),
                (GLint)w, (GLint)h);
    glUniform2i(glGetUniformLocation(ctx.mvUpsampleProg, "blockSize"),
                ctx.motionBlockX, ctx.motionBlockY);
    glDispatchCompute(gx, gy, 1);
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                    GL_TEXTURE_FETCH_BARRIER_BIT);

    glUseProgram(ctx.dilateProg);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, ctx.depthTex);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, ctx.motionVecTex);
    glBindImageTexture(0, ctx.dilatedDepthTex, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                       GL_R32F);
    glBindImageTexture(1, ctx.dilatedMVTex, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                       GL_RGBA16F);
    glUniform2i(glGetUniformLocation(ctx.dilateProg, "renderSize"), (GLint)w,
                (GLint)h);
    glDispatchCompute(gx, gy, 1);
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                    GL_TEXTURE_FETCH_BARRIER_BIT);
  }

  // Step 6: HUD mask accumulation on the block grid (only if hudMask enabled)
  if (afme::config().hudMask.load(std::memory_order_relaxed)) {
    uint32_t mvW = w / (uint32_t)ctx.motionBlockX;
    uint32_t mvH = h / (uint32_t)ctx.motionBlockY;
    if (mvW > 0 && mvH > 0) {
      int bgx = (int)((mvW + 7) / 8);
      int bgy = (int)((mvH + 7) / 8);
      const float invScale = 1.0f / (float)ctx.mobScale;

      glUseProgram(ctx.hudMaskProg);
      glActiveTexture(GL_TEXTURE0);
      glBindTexture(GL_TEXTURE_2D, ctx.currLumaTex);
      glActiveTexture(GL_TEXTURE1);
      glBindTexture(GL_TEXTURE_2D, ctx.prevLumaTex);
      glActiveTexture(GL_TEXTURE2);
      glBindTexture(GL_TEXTURE_2D, ctx.motionVecBlockTex);
      glActiveTexture(GL_TEXTURE3);
      glBindTexture(GL_TEXTURE_2D, ctx.prevHudMaskTex);
      glBindImageTexture(0, ctx.hudMaskTex, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                         GL_R32F);
      if (ctx.uHudLumaSize >= 0)
        glUniform2i(ctx.uHudLumaSize, (GLint)w, (GLint)h);
      if (ctx.uHudBlockSize >= 0)
        glUniform2i(ctx.uHudBlockSize, ctx.motionBlockX, ctx.motionBlockY);
      if (ctx.uHudLumaThr >= 0)
        glUniform1f(ctx.uHudLumaThr, 6.0f / 255.0f);
      if (ctx.uHudMvThr >= 0)
        glUniform1f(ctx.uHudMvThr, 1.25f * invScale);
      if (ctx.uHudUpRate >= 0)
        glUniform1f(ctx.uHudUpRate, 0.10f);
      if (ctx.uHudDownRate >= 0)
        glUniform1f(ctx.uHudDownRate, 0.34f);
      if (ctx.uHudWorldThr >= 0)
        glUniform1f(ctx.uHudWorldThr, 1.5f * invScale);
      if (ctx.uHudStructThr >= 0)
        glUniform1f(ctx.uHudStructThr, 0.06f);
      glDispatchCompute(bgx, bgy, 1);
      glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                      GL_TEXTURE_FETCH_BARRIER_BIT);
    }
  }
#else
  uint32_t w = ctx.extent.width;
  uint32_t h = ctx.extent.height;
  int gx = (w + 7) / 8;
  int gy = (h + 7) / 8;

  // Step 1: Convert current frame to luminance (R8) for HW motion estimation.
  // Render pass rather than compute — r8 is not a legal image-store format
  // here (no GL_NV_image_formats on this driver).
  glUseProgram(ctx.lumaConvertProg);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, ctx.lumaFbo);
  glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                         GL_TEXTURE_2D, ctx.currLumaTex, 0);
  glViewport(0, 0, (GLsizei)w, (GLsizei)h);
  glDisable(GL_DEPTH_TEST);
  glDisable(GL_SCISSOR_TEST);
  glDisable(GL_BLEND);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, ctx.currFrame.glTex);
  if (ctx.lumaSrcLoc >= 0)
    glUniform1i(ctx.lumaSrcLoc, 0);
  glBindVertexArray(ctx.lumaVao);
  // Luma is already a downsampled input for block ME — shade it at 2x2.
  setFgShadingRate(ctx, GL_SHADING_RATE_2X2_PIXELS_QCOM);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  setFgShadingRate(ctx, GL_SHADING_RATE_1X1_PIXELS_QCOM);
  // Detach before glTexEstimateMotionQCOM samples currLumaTex: reading a
  // texture still attached to the bound framebuffer is a feedback loop.
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);

  // Step 2: HW motion estimation (Adreno accelerated!)
  ctx.glTexEstimateMotion(ctx.prevLumaTex, ctx.currLumaTex,
                          ctx.motionVecBlockTex);
  glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);

  // Step 3: HW depth estimation (or fallback)
  if (ctx.glTexGenerateDisparity) {
    ctx.glTexGenerateDisparity(ctx.currFrame.glTex, ctx.depthTex);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
  }
  // If no HW disparity: depthTex stays at 0.0 (initialized by glTexStorage2D).
  // With uniform depth=0: Dilate→no-op, Warp depth diff → always 0 → blends
  // normally. This is a valid degraded mode: interpolation works but without
  // occlusion handling.

  // Step 4: Upsample block-level MVs to per-pixel
  glUseProgram(ctx.mvUpsampleProg);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, ctx.motionVecBlockTex);
  glUniform1i(glGetUniformLocation(ctx.mvUpsampleProg, "blockMV"), 0);
  glBindImageTexture(0, ctx.motionVecTex, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                     GL_RGBA16F);
  glUniform2i(glGetUniformLocation(ctx.mvUpsampleProg, "renderSize"), w, h);
  glUniform2i(glGetUniformLocation(ctx.mvUpsampleProg, "blockSize"),
              ctx.motionBlockX, ctx.motionBlockY);
  glDispatchCompute(gx, gy, 1);
  glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                  GL_TEXTURE_FETCH_BARRIER_BIT);

  // Step 5: Dilate depth + motion vectors (nearest-depth selection)
  glUseProgram(ctx.dilateProg);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, ctx.depthTex);
  glActiveTexture(GL_TEXTURE1);
  glBindTexture(GL_TEXTURE_2D, ctx.motionVecTex);
  glBindImageTexture(0, ctx.dilatedDepthTex, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                     GL_R32F);
  glBindImageTexture(1, ctx.dilatedMVTex, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                     GL_RGBA16F);
  glUniform2i(glGetUniformLocation(ctx.dilateProg, "renderSize"), w, h);
  glDispatchCompute(gx, gy, 1);
  glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                  GL_TEXTURE_FETCH_BARRIER_BIT);

  // Step 6: HUD mask accumulation on the block grid (cheap: ~w/8 × h/8
  // invocations). Reads prev-luma vs curr-luma + the just-estimated block
  // MVs, so it sees exactly what motion estimation saw this frame.
  {
    uint32_t mvW = w / ctx.motionBlockX;
    uint32_t mvH = h / ctx.motionBlockY;
    if (mvW == 0 || mvH == 0)
      return;
    int bgx = (int)((mvW + 7) / 8);
    int bgy = (int)((mvH + 7) / 8);

    glUseProgram(ctx.hudMaskProg);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, ctx.currLumaTex);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, ctx.prevLumaTex);
    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, ctx.motionVecBlockTex);
    glActiveTexture(GL_TEXTURE3);
    glBindTexture(GL_TEXTURE_2D, ctx.prevHudMaskTex);
    glBindImageTexture(0, ctx.hudMaskTex, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                       GL_R32F);
    glUniform2i(glGetUniformLocation(ctx.hudMaskProg, "lumaSize"), (GLint)w,
                (GLint)h);
    glUniform2i(glGetUniformLocation(ctx.hudMaskProg, "blockSize"),
                ctx.motionBlockX, ctx.motionBlockY);
    // Slightly above the VRS 2x2 luma noise floor.
    glUniform1f(glGetUniformLocation(ctx.hudMaskProg, "lumaThr"),
                6.0f / 255.0f);
    glUniform1f(glGetUniformLocation(ctx.hudMaskProg, "mvThr"), 1.25f); // px
    glUniform1f(glGetUniformLocation(ctx.hudMaskProg, "upRate"), 0.10f);
    glUniform1f(glGetUniformLocation(ctx.hudMaskProg, "downRate"), 0.34f);
    // Below this the "world" is not moving enough for stillness to mean
    // anything, so the frame is treated as carrying no evidence either way.
    glUniform1f(glGetUniformLocation(ctx.hudMaskProg, "worldThr"), 1.5f);
    // Edge energy (sum of |dx|+|dy| luma differences, 0..~2) above which a
    // block has a pattern worth tracking. Below it there is nothing to be
    // stable ABOUT and flat sky would read as locked.
    glUniform1f(glGetUniformLocation(ctx.hudMaskProg, "structThr"), 0.06f);
    glDispatchCompute(bgx, bgy, 1);
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                    GL_TEXTURE_FETCH_BARRIER_BIT);
  }
#endif
}

// MobFGSR stage 2 — per-GENERATED-frame warp for one interpolation position.
// Inputs: results of applyMobFGSRPrepare + prev/curr color.
// Output: targetTex (directly synthFrames[i].glTex when no post-pass, or
// fgResultTex). Must be called with AFME's EGL context current.
#ifdef SHARK_HYPEROS_PORT
// [SHARK-PATCH] Optimized Stage 2: Clear+Reproject+Fill at L2-resident
// mobReprojW x mobReprojH (64x fewer atomics on 3.2K when mobHasDepth ==
// false), Fragment-shader Warp directly into targetTex at full native
// resolution with HW VRS 2x2!
static void applyMobFGSRWarp(AFMEContext &ctx, float delta, GLuint targetTex,
                             GLuint currColorTex = 0, GLuint prevColorTex = 0) {
  const GLuint srcCurrColor = currColorTex ? currColorTex : ctx.currFrame.glTex;
  const GLuint srcPrevColor = prevColorTex ? prevColorTex : ctx.prevFrame.glTex;
  uint32_t rw = ctx.mobReprojW;
  uint32_t rh = ctx.mobReprojH;
  int gx = (int)((rw + 7) / 8);
  int gy = (int)((rh + 7) / 8);

  const GLuint curMvTex =
      ctx.mobHasDepth ? ctx.dilatedMVTex : ctx.motionVecBlockTex;
  const GLuint prevMvTex =
      ctx.mobHasDepth ? ctx.prevDilatedMVTex : ctx.prevMotionVecBlockTex;
  // Block-MV pixel displacements are in mobWorkW x mobWorkH coordinates ->
  // normalize by mobWorkW/H
  const float mvScaleX = ctx.mobHasDepth ? 1.0f : (1.0f / (float)ctx.mobWorkW);
  const float mvScaleY = ctx.mobHasDepth ? 1.0f : (1.0f / (float)ctx.mobWorkH);
  const GLint hasDepthI = ctx.mobHasDepth ? 1 : 0;

  // Step 6: Clear reprojection buffer (mobReprojW x mobReprojH)
  glUseProgram(ctx.clearProg);
  glBindImageTexture(0, ctx.reprojectionTex, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                     GL_R32UI);
  glDispatchCompute(gx, gy, 1);
  glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

  // Step 7: Reproject at mobReprojW x mobReprojH (L2-resident R32UI atomics!)
  glUseProgram(ctx.reprojectProg);
  if (ctx.mobHasDepth) {
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, ctx.dilatedDepthTex);
  }
  glActiveTexture(GL_TEXTURE1);
  glBindTexture(GL_TEXTURE_2D, curMvTex);
  glActiveTexture(GL_TEXTURE2);
  glBindTexture(GL_TEXTURE_2D, prevMvTex);
  glBindImageTexture(0, ctx.reprojectionTex, 0, GL_FALSE, 0, GL_READ_WRITE,
                     GL_R32UI);
  if (ctx.uReprojRenderSize >= 0)
    glUniform2i(ctx.uReprojRenderSize, (GLint)rw, (GLint)rh);
  if (ctx.uReprojDelta >= 0)
    glUniform1f(ctx.uReprojDelta, delta);
  if (ctx.uReprojMvScale >= 0)
    glUniform2f(ctx.uReprojMvScale, mvScaleX, mvScaleY);
  if (ctx.uReprojHasDepth >= 0)
    glUniform1i(ctx.uReprojHasDepth, hasDepthI);
  glDispatchCompute(gx, gy, 1);
  glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                  GL_TEXTURE_FETCH_BARRIER_BIT);

  // Step 8: Fill holes at mobReprojW x mobReprojH (with 95% fast-path early-out
  // when hasDepth == 0)
  glUseProgram(ctx.fillProg);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, ctx.reprojectionTex);
  glBindImageTexture(0, ctx.filledReprojTex, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                     GL_R32UI);
  if (ctx.uFillRenderSize >= 0)
    glUniform2i(ctx.uFillRenderSize, (GLint)rw, (GLint)rh);
  if (ctx.uFillHasDepth >= 0)
    glUniform1i(ctx.uFillHasDepth, hasDepthI);
  glDispatchCompute(gx, gy, 1);
  glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);

  // Step 9: Fullscreen Fragment-Shader Warp directly into targetTex (full
  // extent) + HW VRS 2x2
  glUseProgram(ctx.warpProg);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, ctx.warpFbo);
  glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                         GL_TEXTURE_2D, targetTex, 0);
  glViewport(0, 0, (GLsizei)ctx.extent.width, (GLsizei)ctx.extent.height);
  glDisable(GL_DEPTH_TEST);
  glDisable(GL_SCISSOR_TEST);
  glDisable(GL_BLEND);

  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, ctx.filledReprojTex);
  glActiveTexture(GL_TEXTURE1);
  glBindTexture(GL_TEXTURE_2D, srcCurrColor);
  glActiveTexture(GL_TEXTURE2);
  glBindTexture(GL_TEXTURE_2D, srcPrevColor);
  if (ctx.mobHasDepth) {
    glActiveTexture(GL_TEXTURE3);
    glBindTexture(GL_TEXTURE_2D, ctx.dilatedDepthTex);
    glActiveTexture(GL_TEXTURE4);
    glBindTexture(GL_TEXTURE_2D, ctx.prevDilatedDepthTex);
  }
  glActiveTexture(GL_TEXTURE5);
  glBindTexture(GL_TEXTURE_2D, curMvTex);
  glActiveTexture(GL_TEXTURE6);
  glBindTexture(GL_TEXTURE_2D, prevMvTex);
  glActiveTexture(GL_TEXTURE7);
  glBindTexture(GL_TEXTURE_2D, ctx.hudMaskTex);

  if (ctx.uWarpWorkSize >= 0)
    glUniform2i(ctx.uWarpWorkSize, (GLint)rw, (GLint)rh);
  if (ctx.uWarpDelta >= 0)
    glUniform1f(ctx.uWarpDelta, delta);
  if (ctx.uWarpMvScale >= 0)
    glUniform2f(ctx.uWarpMvScale, mvScaleX, mvScaleY);
  if (ctx.uWarpHasDepth >= 0)
    glUniform1i(ctx.uWarpHasDepth, hasDepthI);
  if (ctx.uWarpDepthThr >= 0)
    glUniform1f(ctx.uWarpDepthThr, 0.004f);
  if (ctx.uWarpColorThr >= 0)
    glUniform1f(ctx.uWarpColorThr, 0.01f);
  if (ctx.uWarpHudStr >= 0)
    glUniform1f(ctx.uWarpHudStr,
                afme::config().hudMask.load(std::memory_order_relaxed) ? 1.0f
                                                                       : 0.0f);
  if (ctx.uWarpHoleAnchor >= 0)
    glUniform1f(
        ctx.uWarpHoleAnchor,
        afme::config().antiGhost.load(std::memory_order_relaxed) ? 1.0f : 0.0f);
  if (ctx.uWarpGhostStr >= 0)
    glUniform1f(
        ctx.uWarpGhostStr,
        afme::config().antiGhost.load(std::memory_order_relaxed) ? 1.0f : 0.0f);

  glBindVertexArray(ctx.lumaVao);
  setFgShadingRate(ctx, GL_SHADING_RATE_2X2_PIXELS_QCOM);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  setFgShadingRate(ctx, GL_SHADING_RATE_1X1_PIXELS_QCOM);

  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
  glBindVertexArray(0);
  glUseProgram(0);
}
#else
static void applyMobFGSRWarp(AFMEContext &ctx, float delta) {
  uint32_t w = ctx.extent.width;
  uint32_t h = ctx.extent.height;
  int gx = (w + 7) / 8;
  int gy = (h + 7) / 8;

  // Step 6: Clear reprojection buffer
  glUseProgram(ctx.clearProg);
  glBindImageTexture(0, ctx.reprojectionTex, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                     GL_R32UI);
  glDispatchCompute(gx, gy, 1);
  glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

  // Step 7: Reproject — scatter current pixels to interpolated positions
  glUseProgram(ctx.reprojectProg);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, ctx.dilatedDepthTex);
  glActiveTexture(GL_TEXTURE1);
  glBindTexture(GL_TEXTURE_2D, ctx.dilatedMVTex);
  glActiveTexture(GL_TEXTURE2);
  glBindTexture(GL_TEXTURE_2D, ctx.prevDilatedMVTex);
  glBindImageTexture(0, ctx.reprojectionTex, 0, GL_FALSE, 0, GL_READ_WRITE,
                     GL_R32UI);
  glUniform2i(glGetUniformLocation(ctx.reprojectProg, "renderSize"), w, h);
  glUniform1f(glGetUniformLocation(ctx.reprojectProg, "delta"), delta);
  glDispatchCompute(gx, gy, 1);
  glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                  GL_TEXTURE_FETCH_BARRIER_BIT);

  // Step 8: Fill — fill gaps in reprojection
  glUseProgram(ctx.fillProg);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, ctx.reprojectionTex);
  glBindImageTexture(0, ctx.filledReprojTex, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                     GL_R32UI);
  glUniform2i(glGetUniformLocation(ctx.fillProg, "renderSize"), w, h);
  glDispatchCompute(gx, gy, 1);
  glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                  GL_TEXTURE_FETCH_BARRIER_BIT);

  // Step 9: Warp — sample from both frames, blend by delta
  glUseProgram(ctx.warpProg);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, ctx.filledReprojTex);
  glActiveTexture(GL_TEXTURE1);
  glBindTexture(GL_TEXTURE_2D, ctx.currFrame.glTex);
  glActiveTexture(GL_TEXTURE2);
  glBindTexture(GL_TEXTURE_2D, ctx.prevFrame.glTex);
  glActiveTexture(GL_TEXTURE3);
  glBindTexture(GL_TEXTURE_2D, ctx.dilatedDepthTex);
  glActiveTexture(GL_TEXTURE4);
  glBindTexture(GL_TEXTURE_2D, ctx.prevDilatedDepthTex);
  glActiveTexture(GL_TEXTURE5);
  glBindTexture(GL_TEXTURE_2D, ctx.dilatedMVTex);
  glActiveTexture(GL_TEXTURE6);
  glBindTexture(GL_TEXTURE_2D, ctx.prevDilatedMVTex);
  glActiveTexture(GL_TEXTURE7);
  glBindTexture(GL_TEXTURE_2D, ctx.hudMaskTex); // fresh mask from prepare
  glBindImageTexture(0, ctx.fgResultTex, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                     GL_RGBA8);
  glUniform2i(glGetUniformLocation(ctx.warpProg, "renderSize"), w, h);
  glUniform1f(glGetUniformLocation(ctx.warpProg, "delta"), delta);
  glUniform1f(glGetUniformLocation(ctx.warpProg, "depthThreshold"), 0.004f);
  glUniform1f(glGetUniformLocation(ctx.warpProg, "colorThreshold"), 0.01f);
  glUniform1f(glGetUniformLocation(ctx.warpProg, "hudStrength"),
              afme::config().hudMask.load(std::memory_order_relaxed) ? 1.0f
                                                                     : 0.0f);
  glUniform1f(glGetUniformLocation(ctx.warpProg, "holeAnchor"),
              afme::config().antiGhost.load(std::memory_order_relaxed) ? 1.0f
                                                                       : 0.0f);
  glUniform1f(glGetUniformLocation(ctx.warpProg, "ghostStrength"),
              afme::config().antiGhost.load(std::memory_order_relaxed) ? 1.0f
                                                                       : 0.0f);
  glDispatchCompute(gx, gy, 1);
  glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
}
#endif

// Swap MobFGSR prev/curr textures after each real frame
static void swapMobFGSRBuffers(AFMEContext &ctx) {
  std::swap(ctx.prevLumaTex, ctx.currLumaTex);
#ifdef SHARK_HYPEROS_PORT
  // [SHARK-PATCH] Swap block-MV ping-pong for direct block-MV sampling path
  std::swap(ctx.prevMotionVecBlockTex, ctx.motionVecBlockTex);
#endif
  std::swap(ctx.prevDepthTex, ctx.depthTex);
  std::swap(ctx.prevMotionVecTex, ctx.motionVecTex);
  std::swap(ctx.prevDilatedDepthTex, ctx.dilatedDepthTex);
  std::swap(ctx.prevDilatedMVTex, ctx.dilatedMVTex);
  std::swap(ctx.prevHudMaskTex, ctx.hudMaskTex);
}

// ─── AHB Image Creation ────────────────────────────────────────────────────

static bool createAHBImage(AFMEContext &ctx, AHBImage &img, uint32_t w,
                           uint32_t h,
                           VkFormat formatOverride = VK_FORMAT_UNDEFINED,
                           VkImageUsageFlags extraUsage = 0) {
  AHardwareBuffer_Desc desc = {};
  desc.width = w;
  desc.height = h;
  desc.layers = 1;
  desc.format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM;
  desc.usage = AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE |
               AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT |
               AHARDWAREBUFFER_USAGE_GPU_FRAMEBUFFER;

  if (AHardwareBuffer_allocate(&desc, &img.ahb) != 0) {
    ALOGE("AFME: AHB alloc failed %ux%u", w, h);
    return false;
  }

  // Import AHB into Vulkan
  // Create VkImage with external memory handle type for AHB
  VkExternalMemoryImageCreateInfo extMemInfo = {};
  extMemInfo.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
  extMemInfo.handleTypes =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;

  // Match the source's transfer function: for sRGB images, view the
  // AHB as sRGB so vkCmdBlitImage does a raw copy instead of a lossy
  // linearize→re-encode round trip through 8-bit UNORM (crushes shadows on
  // every generated frame). The AHB byte layout is identical either way.
  const VkFormat matchFmt =
      (formatOverride != VK_FORMAT_UNDEFINED) ? formatOverride : ctx.format;
  VkFormat ahbViewFormat = (matchFmt == VK_FORMAT_R8G8B8A8_SRGB ||
                            matchFmt == VK_FORMAT_B8G8R8A8_SRGB)
                               ? VK_FORMAT_R8G8B8A8_SRGB
                               : VK_FORMAT_R8G8B8A8_UNORM;

  VkImageCreateInfo imageInfo = {};
  imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  imageInfo.pNext = &extMemInfo;
  imageInfo.imageType = VK_IMAGE_TYPE_2D;
  imageInfo.format = ahbViewFormat;
  imageInfo.extent = {w, h, 1};
  imageInfo.mipLevels = 1;
  imageInfo.arrayLayers = 1;
  imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
  imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
  imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                    VK_IMAGE_USAGE_SAMPLED_BIT | extraUsage;
  imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

  if (next_vkCreateImage(ctx.device, &imageInfo, nullptr, &img.vkImage) !=
      VK_SUCCESS) {
    ALOGE("AFME: VkImage create failed");
    AHardwareBuffer_release(img.ahb);
    img.ahb = nullptr;
    return false;
  }

  // Use vkGetImageMemoryRequirements to get alloc size + type bits
  // (avoids dependency on vkGetAndroidHardwareBufferPropertiesANDROID
  //  which may not be available if extension wasn't enabled by game)
  VkMemoryRequirements memReqs = {};
  next_vkGetImageMemoryRequirements(ctx.device, img.vkImage, &memReqs);

  VkImportAndroidHardwareBufferInfoANDROID importInfo = {};
  importInfo.sType =
      VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID;
  importInfo.buffer = img.ahb;
  VkMemoryDedicatedAllocateInfo dedicatedInfo = {};
  dedicatedInfo.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
  dedicatedInfo.pNext = &importInfo;
  dedicatedInfo.image = img.vkImage;
  VkMemoryAllocateInfo allocInfo = {};
  allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  allocInfo.pNext = &dedicatedInfo;
  allocInfo.allocationSize = memReqs.size;
  allocInfo.memoryTypeIndex =
      findMemoryType(ctx.memProps, memReqs.memoryTypeBits,
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

  if (next_vkAllocateMemory(ctx.device, &allocInfo, nullptr, &img.vkMemory) !=
      VK_SUCCESS) {
    ALOGE("AFME: VkMemory alloc failed");
    next_vkDestroyImage(ctx.device, img.vkImage, nullptr);
    AHardwareBuffer_release(img.ahb);
    img.vkImage = VK_NULL_HANDLE;
    img.ahb = nullptr;
    return false;
  }
  next_vkBindImageMemory(ctx.device, img.vkImage, img.vkMemory, 0);

  // Import into GLES via EGLImage — need EGL context current
  EGLDisplay oldDpy = eglGetCurrentDisplay();
  EGLSurface oldRead = eglGetCurrentSurface(EGL_READ);
  EGLSurface oldDraw = eglGetCurrentSurface(EGL_DRAW);
  EGLContext oldCtx = eglGetCurrentContext();

  eglMakeCurrent(ctx.eglDpy, ctx.eglSurf, ctx.eglSurf, ctx.eglCtx);

  EGLClientBuffer clientBuf = ctx.eglGetNativeClientBuffer(img.ahb);
  if (!clientBuf) {
    ALOGE("AFME: eglGetNativeClientBuffer failed");
    eglMakeCurrent(oldDpy, oldDraw, oldRead, oldCtx);
    return false;
  }

  EGLint attrs[] = {EGL_IMAGE_PRESERVED_KHR, EGL_TRUE, EGL_NONE};
  img.eglImage = ctx.eglCreateImageKHR(
      ctx.eglDpy, EGL_NO_CONTEXT, EGL_NATIVE_BUFFER_ANDROID, clientBuf, attrs);
  if (img.eglImage == EGL_NO_IMAGE_KHR) {
    ALOGE("AFME: eglCreateImageKHR failed: 0x%x", eglGetError());
    eglMakeCurrent(oldDpy, oldDraw, oldRead, oldCtx);
    return false;
  }

  glGenTextures(1, &img.glTex);
  glBindTexture(GL_TEXTURE_2D, img.glTex);
  ctx.glEGLImageTargetTexture2D(GL_TEXTURE_2D, img.eglImage);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
#ifdef SHARK_HYPEROS_PORT
  // [SHARK-PATCH] Clamp AHB color textures to edge so bilinear warp at UV 0/1
  // never wraps
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
#endif
  glBindTexture(GL_TEXTURE_2D, 0);

  // Restore original EGL context
  if (oldCtx != EGL_NO_CONTEXT) {
    eglMakeCurrent(oldDpy, oldDraw, oldRead, oldCtx);
  } else {
    eglMakeCurrent(ctx.eglDpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
  }

  img.valid = true;
  ALOGD("AFME: AHB %ux%u gl=%u vk=%p", w, h, img.glTex, (void *)img.vkImage);
  return true;
}

// ─── Vulkan Command Helpers ─────────────────────────────────────────────────

static void cmdBarrier(VkCommandBuffer cmd, VkImage image,
                       VkImageLayout oldLayout, VkImageLayout newLayout,
                       VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                       VkPipelineStageFlags srcStage,
                       VkPipelineStageFlags dstStage) {
  VkImageMemoryBarrier barrier = {};
  barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  barrier.oldLayout = oldLayout;
  barrier.newLayout = newLayout;
  barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.image = image;
  barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  barrier.srcAccessMask = srcAccess;
  barrier.dstAccessMask = dstAccess;
  next_vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr,
                            1, &barrier);
}

static VkCommandBuffer allocCmdBuf(AFMEContext &ctx) {
  VkCommandBufferAllocateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  info.commandPool = ctx.cmdPool;
  info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  info.commandBufferCount = 1;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  next_vkAllocateCommandBuffers(ctx.device, &info, &cmd);
  return cmd;
}

static void beginCmd(VkCommandBuffer cmd) {
  VkCommandBufferBeginInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  next_vkBeginCommandBuffer(cmd, &info);
}

// Copy src image → dst image via blit (handles format conversion)
static void cmdCopyImage(VkCommandBuffer cmd, VkImage src, VkImage dst,
                         uint32_t w, uint32_t h, VkImageLayout srcStartLayout,
                         bool srcPresentable, VkImageLayout dstStartLayout,
                         bool dstPresentable) {
  // src → TRANSFER_SRC
  cmdBarrier(cmd, src, srcStartLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
             srcPresentable ? 0 : VK_ACCESS_MEMORY_WRITE_BIT,
             VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
             VK_PIPELINE_STAGE_TRANSFER_BIT);

  // dst → TRANSFER_DST
  cmdBarrier(cmd, dst, dstStartLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
             VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
             VK_PIPELINE_STAGE_TRANSFER_BIT);

  VkImageBlit region = {};
  region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.srcOffsets[1] = {(int32_t)w, (int32_t)h, 1};
  region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.dstOffsets[1] = {(int32_t)w, (int32_t)h, 1};
  next_vkCmdBlitImage(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region,
                      VK_FILTER_NEAREST);

  // Restore layouts
  if (srcPresentable) {
    cmdBarrier(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
               VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_ACCESS_TRANSFER_READ_BIT, 0,
               VK_PIPELINE_STAGE_TRANSFER_BIT,
               VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
  }
  if (dstPresentable) {
    cmdBarrier(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_ACCESS_TRANSFER_WRITE_BIT,
               VK_ACCESS_MEMORY_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
               VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
  }
}

// ─── AFME Context Initialization ────────────────────────────────────────────

#ifdef SHARK_HYPEROS_PORT
// ─── [SHARK-PATCH] Phase 16A: Luwes GLES 3.2 Compute Optical Flow (Vulkan) ───
// Adapted from android_framefx/luwes/shaders.cpp & luwes/gles.cpp
// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

static constexpr int kLuwesAlignVk = 128;
static constexpr int kLuwesSearchRadiusVk = 12;
static constexpr float kLuwesSmoothnessVk = 0.004f;
static constexpr int kLuwesFinestVk = 1;
static constexpr float kLuwesFieldScaleVk =
    static_cast<float>(2 << kLuwesFinestVk);

enum LuwesMotionPassVk {
  kLuwesVkSearch = 0,
  kLuwesVkCandidates = 1,
  kLuwesVkPropagate = 2,
  kLuwesVkRefine = 3,
  kLuwesVkMedian = 4,
  kLuwesVkGlobal = 5,
};

static const char *kLuwesVkPrelude = R"(#version 320 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp image2D;
#define BINDING(vk, gl) binding = gl
#define VERTEX_ID gl_VertexID
#define PARAMS uniform vec4 uParams[4]
#define PARAMS8 uniform vec4 uParams[8]
#define P(i) uParams[i]
)";

static void luwesVkBind(GLenum unit, GLuint tex) {
  glActiveTexture(GL_TEXTURE0 + unit);
  glBindTexture(GL_TEXTURE_2D, tex);
}

static GLuint luwesVkCompileShader(GLenum stage, const char *body,
                                   const char *label) {
  GLuint sh = glCreateShader(stage);
  if (!sh)
    return 0;
  const char *parts[2] = {kLuwesVkPrelude, body};
  glShaderSource(sh, 2, parts, nullptr);
  glCompileShader(sh);
  GLint ok = 0;
  glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    char log[512] = {};
    glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
    ALOGE("AFME-VK: luwes %s shader compile failed: %s", label, log);
    glDeleteShader(sh);
    return 0;
  }
  return sh;
}

static GLuint luwesVkLinkProgram(GLuint a, GLuint b, const char *label) {
  GLuint p = glCreateProgram();
  if (!p)
    return 0;
  glAttachShader(p, a);
  if (b)
    glAttachShader(p, b);
  glLinkProgram(p);
  GLint ok = 0;
  glGetProgramiv(p, GL_LINK_STATUS, &ok);
  if (!ok) {
    char log[512] = {};
    glGetProgramInfoLog(p, sizeof(log), nullptr, log);
    ALOGE("AFME-VK: luwes %s program link failed: %s", label, log);
    glDeleteProgram(p);
    return 0;
  }
  return p;
}

static GLuint luwesVkCreateStorageTex(GLenum internalFmt, GLsizei w, GLsizei h,
                                      GLenum filter) {
  GLuint tex = 0;
  glGenTextures(1, &tex);
  glBindTexture(GL_TEXTURE_2D, tex);
  glTexStorage2D(GL_TEXTURE_2D, 1, internalFmt, w, h);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glBindTexture(GL_TEXTURE_2D, 0);
  return tex;
}

static GLuint luwesVkAttachFbo(GLuint tex) {
  GLuint fb = 0;
  glGenFramebuffers(1, &fb);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fb);
  glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                         GL_TEXTURE_2D, tex, 0);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
  return fb;
}

static void destroyLuwesFlowVk(AFMEContext &ctx) {
  if (ctx.luwesPyramidProg)
    glDeleteProgram(ctx.luwesPyramidProg);
  if (ctx.luwesMotionProg)
    glDeleteProgram(ctx.luwesMotionProg);
  if (ctx.luwesOutputProg)
    glDeleteProgram(ctx.luwesOutputProg);
  for (int p = 0; p < 2; ++p) {
    for (int k = 0; k < AFMEContext::kLuwesLevels; ++k) {
      if (ctx.luwesLumaFb[p][k])
        glDeleteFramebuffers(1, &ctx.luwesLumaFb[p][k]);
      if (ctx.luwesLuma[p][k])
        glDeleteTextures(1, &ctx.luwesLuma[p][k]);
      ctx.luwesLumaFb[p][k] = 0;
      ctx.luwesLuma[p][k] = 0;
    }
  }
  for (int k = 0; k < AFMEContext::kLuwesLevels; ++k) {
    for (int j = 0; j < 2; ++j) {
      if (ctx.luwesField[k][j])
        glDeleteTextures(1, &ctx.luwesField[k][j]);
      ctx.luwesField[k][j] = 0;
    }
  }
  if (ctx.luwesGlobal)
    glDeleteTextures(1, &ctx.luwesGlobal);
  if (ctx.luwesVao)
    glDeleteVertexArrays(1, &ctx.luwesVao);
  if (ctx.luwesOutFbo)
    glDeleteFramebuffers(1, &ctx.luwesOutFbo);
  ctx.luwesPyramidProg = ctx.luwesMotionProg = ctx.luwesOutputProg = 0;
  ctx.luwesGlobal = ctx.luwesVao = ctx.luwesOutFbo = 0;
  ctx.luwesReady = false;
  ctx.luwesHasHistory = false;
}

static bool initLuwesFlowVk(AFMEContext &ctx) {
  ctx.luwesAttempted = true;
  if (!shark::safety::arm(afme::processName(),
                          shark::safety::Feature::kLuwes)) {
    return false;
  }

  while (glGetError() != GL_NO_ERROR) {
  }

  GLuint vs = luwesVkCompileShader(
      GL_VERTEX_SHADER, shark_luwes::source::kFullscreenVert, "vert");
  GLuint pyrFs = luwesVkCompileShader(
      GL_FRAGMENT_SHADER, shark_luwes::source::kPyramidFrag, "pyramid");
  GLuint motCs = luwesVkCompileShader(
      GL_COMPUTE_SHADER, shark_luwes::source::kMotionComp, "motion");
  GLuint outFs = luwesVkCompileShader(
      GL_FRAGMENT_SHADER, shark_luwes::source::kOutputFrag, "output");

  if (vs && pyrFs)
    ctx.luwesPyramidProg = luwesVkLinkProgram(vs, pyrFs, "pyramid");
  if (motCs)
    ctx.luwesMotionProg = luwesVkLinkProgram(motCs, 0, "motion");
  if (vs && outFs)
    ctx.luwesOutputProg = luwesVkLinkProgram(vs, outFs, "output");

  for (GLuint sh : {vs, pyrFs, motCs, outFs}) {
    if (sh)
      glDeleteShader(sh);
  }
  if (!ctx.luwesPyramidProg || !ctx.luwesMotionProg || !ctx.luwesOutputProg) {
    destroyLuwesFlowVk(ctx);
    return false;
  }

  ctx.luwesPyramidParams =
      glGetUniformLocation(ctx.luwesPyramidProg, "uParams");
  ctx.luwesMotionParams = glGetUniformLocation(ctx.luwesMotionProg, "uParams");
  ctx.luwesOutputParams = glGetUniformLocation(ctx.luwesOutputProg, "uParams");

  ctx.luwesAlignedW =
      (static_cast<GLint>(ctx.extent.width) + kLuwesAlignVk - 1) /
      kLuwesAlignVk * kLuwesAlignVk;
  ctx.luwesAlignedH =
      (static_cast<GLint>(ctx.extent.height) + kLuwesAlignVk - 1) /
      kLuwesAlignVk * kLuwesAlignVk;
  ctx.luwesCur = 0;

  for (int p = 0; p < 2; ++p) {
    for (int k = 0; k < AFMEContext::kLuwesLevels; ++k) {
      ctx.luwesLuma[p][k] = luwesVkCreateStorageTex(
          GL_R8, ctx.luwesLevelW(k), ctx.luwesLevelH(k), GL_LINEAR);
      ctx.luwesLumaFb[p][k] = luwesVkAttachFbo(ctx.luwesLuma[p][k]);
    }
  }
  for (int k = 0; k < AFMEContext::kLuwesLevels; ++k) {
    for (int j = 0; j < 2; ++j) {
      ctx.luwesField[k][j] =
          luwesVkCreateStorageTex(GL_RGBA16F, ctx.luwesLevelW(k) / 8,
                                  ctx.luwesLevelH(k) / 8, GL_LINEAR);
    }
  }
  ctx.luwesGlobal = luwesVkCreateStorageTex(GL_RGBA16F, 1, 1, GL_NEAREST);
  glGenVertexArrays(1, &ctx.luwesVao);
  glGenFramebuffers(1, &ctx.luwesOutFbo);

  GLenum err = glGetError();
  if (err != GL_NO_ERROR) {
    ALOGE("AFME-VK: Luwes resource init GL error 0x%x", err);
    destroyLuwesFlowVk(ctx);
    return false;
  }

  ctx.luwesHasHistory = false;
  ctx.luwesReady = true;
  ALOGI(
      "AFME-VK: Luwes optical flow ready (%ux%u -> aligned %dx%d, field %dx%d)",
      ctx.extent.width, ctx.extent.height, ctx.luwesAlignedW, ctx.luwesAlignedH,
      ctx.luwesLevelW(kLuwesFinestVk) / 8, ctx.luwesLevelH(kLuwesFinestVk) / 8);
  return true;
}

static void luwesVkMotionPass(const AFMEContext &ctx, LuwesMotionPassVk pass,
                              int level, GLuint parentTex, GLuint inputTex,
                              GLuint globalTex, GLuint outTex) {
  const int cur = ctx.luwesCur;
  const float params[16] = {
      static_cast<float>(pass),
      static_cast<float>(kLuwesSearchRadiusVk),
      kLuwesSmoothnessVk,
      static_cast<float>(1 << (AFMEContext::kLuwesLevels - 1 - level)),
  };
  glUniform4fv(ctx.luwesMotionParams, 4, params);
  luwesVkBind(0, ctx.luwesLuma[cur][level]);
  luwesVkBind(1, ctx.luwesLuma[1 - cur][level]);
  luwesVkBind(2, parentTex);
  luwesVkBind(3, inputTex);
  luwesVkBind(4, globalTex);
  glBindImageTexture(0, outTex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
  if (pass == kLuwesVkGlobal) {
    glDispatchCompute(1, 1, 1);
  } else {
    glDispatchCompute(static_cast<GLuint>(ctx.luwesLevelW(level) / 8),
                      static_cast<GLuint>(ctx.luwesLevelH(level) / 8), 1);
  }
  glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                  GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
}

static void luwesVkAnalyse(AFMEContext &ctx, GLuint currTex, bool history) {
  const int cur = ctx.luwesCur;
  glDisable(GL_DEPTH_TEST);
  glDisable(GL_BLEND);
  glDisable(GL_SCISSOR_TEST);
  glUseProgram(ctx.luwesPyramidProg);
  glBindVertexArray(ctx.luwesVao);
  for (int k = 0; k < AFMEContext::kLuwesLevels; ++k) {
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, ctx.luwesLumaFb[cur][k]);
    const GLenum att = GL_COLOR_ATTACHMENT0;
    glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 1, &att);
    glViewport(0, 0, ctx.luwesLevelW(k), ctx.luwesLevelH(k));
    const float sw =
        static_cast<float>(k == 0 ? ctx.extent.width : ctx.luwesLevelW(k - 1));
    const float sh =
        static_cast<float>(k == 0 ? ctx.extent.height : ctx.luwesLevelH(k - 1));
    const float params[16] = {1.0f / sw, 1.0f / sh, k == 0 ? 1.0f : 0.0f};
    glUniform4fv(ctx.luwesPyramidParams, 4, params);
    luwesVkBind(0, k == 0 ? currTex : ctx.luwesLuma[cur][k - 1]);
    glDrawArrays(GL_TRIANGLES, 0, 3);
  }
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
  if (!history) {
    glBindVertexArray(0);
    glUseProgram(0);
    return;
  }

  glUseProgram(ctx.luwesMotionProg);
  const int top = AFMEContext::kLuwesLevels - 1;
  const auto &f = ctx.luwesField;
  luwesVkMotionPass(ctx, kLuwesVkSearch, top, f[top][1], f[top][1],
                    ctx.luwesGlobal, f[top][0]);
  luwesVkMotionPass(ctx, kLuwesVkMedian, top, f[top][0], f[top][0],
                    ctx.luwesGlobal, f[top][1]);
  luwesVkMotionPass(ctx, kLuwesVkGlobal, top, f[top][0], f[top][1], f[top][0],
                    ctx.luwesGlobal);
  for (int k = top - 1; k >= kLuwesFinestVk; --k) {
    const GLuint parent = (k + 1 == top) ? f[top][1] : f[k + 1][0];
    luwesVkMotionPass(ctx, kLuwesVkCandidates, k, parent, f[k][1],
                      ctx.luwesGlobal, f[k][0]);
    luwesVkMotionPass(ctx, kLuwesVkPropagate, k, parent, f[k][0],
                      ctx.luwesGlobal, f[k][1]);
    luwesVkMotionPass(ctx, kLuwesVkRefine, k, parent, f[k][1], ctx.luwesGlobal,
                      f[k][0]);
    luwesVkMotionPass(ctx, kLuwesVkRefine, k, parent, f[k][0], ctx.luwesGlobal,
                      f[k][1]);
    luwesVkMotionPass(ctx, kLuwesVkMedian, k, parent, f[k][1], ctx.luwesGlobal,
                      f[k][0]);
  }
  glBindVertexArray(0);
  glUseProgram(0);
}

static void luwesVkDraw(const AFMEContext &ctx, GLuint currTex, GLuint prevTex,
                        GLuint dstTex, int mode, float t,
                        GLuint hudLayerTex = 0, GLuint hudMaskTex = 0) {
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, ctx.luwesOutFbo);
  glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                         GL_TEXTURE_2D, dstTex, 0);
  const GLenum att = GL_COLOR_ATTACHMENT0;
  glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 1, &att);
  glViewport(0, 0, static_cast<GLsizei>(ctx.extent.width),
             static_cast<GLsizei>(ctx.extent.height));
  glDisable(GL_DEPTH_TEST);
  glDisable(GL_BLEND);
  glDisable(GL_SCISSOR_TEST);

  const bool hasHud = (hudLayerTex != 0 && hudMaskTex != 0);
  const float params[16] = {
      static_cast<float>(ctx.extent.width),
      static_cast<float>(ctx.extent.height),
      static_cast<float>(ctx.luwesAlignedW),
      static_cast<float>(ctx.luwesAlignedH),
      t,
      static_cast<float>(mode),
      kLuwesFieldScaleVk,
      0.0f,
      0.0f,
      0.0f,
      hasHud ? 1.0f : 0.0f, // P(2).z: composite HUD over 3D-only frame
      0.0f,
      0.0f,
      0.0f,
      0.0f,
      0.0f};
  glUseProgram(ctx.luwesOutputProg);
  glUniform4fv(ctx.luwesOutputParams, 4, params);
  luwesVkBind(0, currTex);
  luwesVkBind(1, prevTex);
  luwesVkBind(2, ctx.luwesField[kLuwesFinestVk][0]);
  luwesVkBind(3, hasHud ? hudLayerTex : currTex);
  luwesVkBind(4, hasHud ? hudMaskTex : currTex);
  setFgShadingRate(ctx, GL_SHADING_RATE_2X2_PIXELS_QCOM);
  glBindVertexArray(ctx.luwesVao);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  setFgShadingRate(ctx, GL_SHADING_RATE_1X1_PIXELS_QCOM);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
  glBindVertexArray(0);
  glUseProgram(0);
  glActiveTexture(GL_TEXTURE0);
}

// ─── [SHARK-PATCH] Phase 16B: Lapis HUD-Clean GLES separation & compositing ──

static void destroyLapisHudGl(AFMEContext &ctx) {
  if (ctx.lapisHudProg)
    glDeleteProgram(ctx.lapisHudProg);
  if (ctx.lapisComposeProg)
    glDeleteProgram(ctx.lapisComposeProg);
  if (ctx.lapisHudLayerTex)
    glDeleteTextures(1, &ctx.lapisHudLayerTex);
  if (ctx.lapisHudMaskTex)
    glDeleteTextures(1, &ctx.lapisHudMaskTex);
  if (ctx.lapisMatteTex[0])
    glDeleteTextures(1, &ctx.lapisMatteTex[0]);
  if (ctx.lapisMatteTex[1])
    glDeleteTextures(1, &ctx.lapisMatteTex[1]);
  if (ctx.lapisHudFbo[0])
    glDeleteFramebuffers(1, &ctx.lapisHudFbo[0]);
  if (ctx.lapisHudFbo[1])
    glDeleteFramebuffers(1, &ctx.lapisHudFbo[1]);
  if (ctx.lapisGradedScene[0])
    glDeleteTextures(1, &ctx.lapisGradedScene[0]);
  if (ctx.lapisGradedScene[1])
    glDeleteTextures(1, &ctx.lapisGradedScene[1]);
  if (ctx.lapisSynthSceneTex)
    glDeleteTextures(1, &ctx.lapisSynthSceneTex);
  if (ctx.lapisVao)
    glDeleteVertexArrays(1, &ctx.lapisVao);
  if (ctx.lapisFbo)
    glDeleteFramebuffers(1, &ctx.lapisFbo);
  ctx.lapisHudProg = ctx.lapisComposeProg = 0;
  ctx.lapisHudLayerTex = ctx.lapisHudMaskTex = 0;
  ctx.lapisMatteTex[0] = ctx.lapisMatteTex[1] = 0;
  ctx.lapisHudFbo[0] = ctx.lapisHudFbo[1] = 0;
  ctx.lapisGradedScene[0] = ctx.lapisGradedScene[1] = 0;
  ctx.lapisSynthSceneTex = 0;
  ctx.lapisVao = ctx.lapisFbo = 0;
  ctx.lapisGlReady = false;
  ctx.lapisMatteValid = false;
  ctx.lapisPrevWasGraded = false;
}

static bool initLapisHudGl(AFMEContext &ctx) {
  if (ctx.lapisGlReady)
    return true;
  if (ctx.lapisGlAttempted)
    return false;
  ctx.lapisGlAttempted = true;

  while (glGetError() != GL_NO_ERROR) {
  }

  GLuint vs = luwesVkCompileShader(
      GL_VERTEX_SHADER, shark_luwes::source::kFullscreenVert, "lapis-vert");
  GLuint hudFs = luwesVkCompileShader(
      GL_FRAGMENT_SHADER, shark_luwes::source::kHudFrag, "lapis-hud");
  GLuint cmpFs = luwesVkCompileShader(
      GL_FRAGMENT_SHADER, shark_luwes::source::kOutputFrag, "lapis-compose");
  if (vs && hudFs)
    ctx.lapisHudProg = luwesVkLinkProgram(vs, hudFs, "lapis-hud");
  if (vs && cmpFs)
    ctx.lapisComposeProg = luwesVkLinkProgram(vs, cmpFs, "lapis-compose");
  for (GLuint sh : {vs, hudFs, cmpFs}) {
    if (sh)
      glDeleteShader(sh);
  }
  if (!ctx.lapisHudProg || !ctx.lapisComposeProg) {
    destroyLapisHudGl(ctx);
    return false;
  }

  ctx.lapisHudParams = glGetUniformLocation(ctx.lapisHudProg, "uParams");
  ctx.lapisComposeParams =
      glGetUniformLocation(ctx.lapisComposeProg, "uParams");

  const GLsizei w = static_cast<GLsizei>(ctx.extent.width);
  const GLsizei h = static_cast<GLsizei>(ctx.extent.height);
  ctx.lapisHudLayerTex = luwesVkCreateStorageTex(GL_RGBA8, w, h, GL_NEAREST);
  ctx.lapisHudMaskTex = luwesVkCreateStorageTex(GL_R8, w, h, GL_NEAREST);
  ctx.lapisMatteTex[0] = luwesVkCreateStorageTex(GL_RGBA16F, w, h, GL_NEAREST);
  ctx.lapisMatteTex[1] = luwesVkCreateStorageTex(GL_RGBA16F, w, h, GL_NEAREST);
  ctx.lapisGradedScene[0] = luwesVkCreateStorageTex(GL_RGBA8, w, h, GL_LINEAR);
  ctx.lapisGradedScene[1] = luwesVkCreateStorageTex(GL_RGBA8, w, h, GL_LINEAR);
  ctx.lapisSynthSceneTex = luwesVkCreateStorageTex(GL_RGBA8, w, h, GL_LINEAR);
  glGenVertexArrays(1, &ctx.lapisVao);
  glGenFramebuffers(1, &ctx.lapisFbo);
  glGenFramebuffers(2, ctx.lapisHudFbo);

  bool fbOk = true;
  const GLenum bufs[3] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1,
                          GL_COLOR_ATTACHMENT2};
  for (int i = 0; i < 2; i++) {
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, ctx.lapisHudFbo[i]);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, ctx.lapisHudLayerTex, 0);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT1,
                           GL_TEXTURE_2D, ctx.lapisHudMaskTex, 0);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT2,
                           GL_TEXTURE_2D, ctx.lapisMatteTex[i], 0);
    glDrawBuffers(3, bufs);
    if (glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) !=
        GL_FRAMEBUFFER_COMPLETE) {
      fbOk = false;
    }
  }
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);

  GLenum err = glGetError();
  if (!fbOk || err != GL_NO_ERROR) {
    ALOGW("AFME-LAPIS: HUD-Clean GL init failed (fbOk=%d err=0x%x)", (int)fbOk,
          err);
    destroyLapisHudGl(ctx);
    return false;
  }
  ctx.lapisMatteCur = 0;
  ctx.lapisMatteValid = false;
  ctx.lapisGradedCur = 0;
  ctx.lapisPrevWasGraded = false;
  ctx.lapisGlReady = true;
  ALOGI("AFME-LAPIS: HUD-Clean GLES separator ready (%ux%u, swapFmt=%d "
        "sceneFmt=%d, 3-MRT matte + 2x graded)",
        ctx.extent.width, ctx.extent.height, (int)ctx.format,
        (int)ctx.lapisSceneFmt);
  return true;
}

static void lapisVkExtractHud(AFMEContext &ctx, GLuint realTex,
                              GLuint sceneTex) {
  const int cur = ctx.lapisMatteCur;
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, ctx.lapisHudFbo[cur]);
  const GLenum bufs[3] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1,
                          GL_COLOR_ATTACHMENT2};
  glDrawBuffers(3, bufs);
  glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 3, bufs);
  glViewport(0, 0, static_cast<GLsizei>(ctx.extent.width),
             static_cast<GLsizei>(ctx.extent.height));
  glDisable(GL_DEPTH_TEST);
  glDisable(GL_BLEND);
  glDisable(GL_SCISSOR_TEST);

  const float params[16] = {static_cast<float>(ctx.extent.width),
                            static_cast<float>(ctx.extent.height),
                            0.0f,
                            0.0f,
                            0.015f,
                            0.08f,
                            0.0f,
                            0.0f,
                            ctx.lapisMatteValid ? 1.0f : 0.0f,
                            0.92f,
                            0.002f,
                            0.12f,
                            0.0f,
                            0.0f,
                            0.0f,
                            0.0f};
  glUseProgram(ctx.lapisHudProg);
  glUniform4fv(ctx.lapisHudParams, 4, params);
  luwesVkBind(0, realTex);
  luwesVkBind(1, sceneTex);
  luwesVkBind(2, ctx.lapisMatteTex[1 - cur]);
  glBindVertexArray(ctx.lapisVao);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
  glBindVertexArray(0);
  glUseProgram(0);
  glActiveTexture(GL_TEXTURE0);

  ctx.lapisMatteCur = 1 - cur;
  ctx.lapisMatteValid = true;
}

static void lapisVkComposeHud(const AFMEContext &ctx, GLuint sceneTex,
                              GLuint dstTex) {
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, ctx.lapisFbo);
  glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                         GL_TEXTURE_2D, dstTex, 0);
  const GLenum att = GL_COLOR_ATTACHMENT0;
  glDrawBuffers(1, &att);
  glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 1, &att);
  glViewport(0, 0, static_cast<GLsizei>(ctx.extent.width),
             static_cast<GLsizei>(ctx.extent.height));
  glDisable(GL_DEPTH_TEST);
  glDisable(GL_BLEND);
  glDisable(GL_SCISSOR_TEST);

  const float params[16] = {static_cast<float>(ctx.extent.width),
                            static_cast<float>(ctx.extent.height),
                            static_cast<float>(ctx.extent.width),
                            static_cast<float>(ctx.extent.height),
                            0.0f,
                            3.0f, // kComposeLayer in output.frag
                            1.0f,
                            0.0f,
                            0.0f,
                            0.0f,
                            0.0f,
                            0.0f,
                            0.0f,
                            0.0f,
                            0.0f,
                            0.0f};
  glUseProgram(ctx.lapisComposeProg);
  glUniform4fv(ctx.lapisComposeParams, 4, params);
  luwesVkBind(0, sceneTex);
  luwesVkBind(1, ctx.lapisHudLayerTex);
  luwesVkBind(2, ctx.lapisHudMaskTex);
  glBindVertexArray(ctx.lapisVao);
  glDrawArrays(GL_TRIANGLES, 0, 3);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
  glBindVertexArray(0);
  glUseProgram(0);
  glActiveTexture(GL_TEXTURE0);
}

static void cmdBlitSceneToAHB(VkCommandBuffer cmd,
                              const shark::lapis_vk::SceneTap &tap,
                              VkImage dstAHB, uint32_t dstW, uint32_t dstH) {
  cmdBarrier(cmd, tap.sceneImage, tap.sceneLayout,
             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
             VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
             VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
             VK_PIPELINE_STAGE_TRANSFER_BIT);
  cmdBarrier(cmd, dstAHB, VK_IMAGE_LAYOUT_UNDEFINED,
             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
             VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
             VK_PIPELINE_STAGE_TRANSFER_BIT);

  VkImageBlit region = {};
  region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.srcOffsets[0] = {0, 0, 0};
  region.srcOffsets[1] = {static_cast<int32_t>(tap.sceneWidth),
                          static_cast<int32_t>(tap.sceneHeight), 1};
  region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  region.dstOffsets[0] = {tap.flipX ? static_cast<int32_t>(dstW) : 0,
                          tap.flipY ? static_cast<int32_t>(dstH) : 0, 0};
  region.dstOffsets[1] = {tap.flipX ? 0 : static_cast<int32_t>(dstW),
                          tap.flipY ? 0 : static_cast<int32_t>(dstH), 1};
  next_vkCmdBlitImage(cmd, tap.sceneImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                      dstAHB, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region,
                      VK_FILTER_LINEAR);

  cmdBarrier(cmd, tap.sceneImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
             tap.sceneLayout, VK_ACCESS_TRANSFER_READ_BIT,
             VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
             VK_PIPELINE_STAGE_TRANSFER_BIT,
             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
  cmdBarrier(cmd, dstAHB, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
             VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT, 0,
             VK_PIPELINE_STAGE_TRANSFER_BIT,
             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
}
#endif

static bool initAFMEContext(AFMEContext &ctx) {
  if (ctx.initialized)
    return true;
  if (!ctx.afmeHWAvailable)
    return false;

  uint32_t w = ctx.extent.width;
  uint32_t h = ctx.extent.height;
  if (w == 0 || h == 0)
    return false;

  ALOGI("AFME: Initializing context %ux%u", w, h);

  // The native-fence path needs the EGL side too
  if (ctx.hasNativeFenceSync &&
      !(ctx.eglCreateSyncKHR_ && ctx.eglDestroySyncKHR_ &&
        ctx.eglWaitSyncKHR_ && ctx.eglDupNativeFenceFD_)) {
    ALOGW("AFME: EGL native fence functions missing — CPU sync fallback");
    ctx.hasNativeFenceSync = false;
  }

  // Create command pool
  VkCommandPoolCreateInfo poolInfo = {};
  poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT |
                   VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
  poolInfo.queueFamilyIndex = ctx.queueFamilyIndex;
  if (next_vkCreateCommandPool(ctx.device, &poolInfo, nullptr, &ctx.cmdPool) !=
      VK_SUCCESS) {
    ALOGE("AFME: CreateCommandPool failed");
    return false;
  }

  // Create fence for copy operations — exportable as a sync_fd when the
  // native-fence path is available so GLES can wait for it on the GPU.
  VkExportFenceCreateInfo exportFenceInfo = {};
  exportFenceInfo.sType = VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO;
  exportFenceInfo.handleTypes = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT;
  VkFenceCreateInfo fenceInfo = {};
  fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  if (ctx.hasNativeFenceSync)
    fenceInfo.pNext = &exportFenceInfo;
  if (next_vkCreateFence(ctx.device, &fenceInfo, nullptr, &ctx.copyFence) !=
      VK_SUCCESS) {
    if (ctx.hasNativeFenceSync) {
      // Retry as a plain fence and fall back to CPU waits
      ALOGW("AFME: exportable copy fence failed, falling back to CPU sync");
      ctx.hasNativeFenceSync = false;
      fenceInfo.pNext = nullptr;
    }
    if (next_vkCreateFence(ctx.device, &fenceInfo, nullptr, &ctx.copyFence) !=
        VK_SUCCESS) {
      ALOGE("AFME: CreateFence (copy) failed");
      return false;
    }
  }

  // Reusable semaphores for GLES-complete → Vulkan-copy ordering
  // (payload replaced via temporary sync_fd import; circular ring avoids
  //  re-importing into a semaphore still in-flight from Step 1b or prior frame)
  if (ctx.hasNativeFenceSync) {
    VkSemaphoreCreateInfo genSemInfo = {};
    genSemInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
#ifdef SHARK_HYPEROS_PORT
    ctx.glSyncSemPoolSize = AFMEContext::kGlSyncSemPoolSize;
    ctx.glSyncSemCursor = 0;
    for (uint32_t i = 0; i < ctx.glSyncSemPoolSize; i++) {
      if (next_vkCreateSemaphore(ctx.device, &genSemInfo, nullptr,
                                 &ctx.glSyncSemPool[i]) != VK_SUCCESS) {
        ALOGW("AFME: glSyncSemPool[%u] creation failed", i);
        ctx.glSyncSemPoolSize = i;
        break;
      }
    }
    ctx.genDoneSem =
        (ctx.glSyncSemPoolSize > 0) ? ctx.glSyncSemPool[0] : VK_NULL_HANDLE;
    if (ctx.genDoneSem == VK_NULL_HANDLE) {
      ALOGW("AFME: glSyncSemPool creation failed, falling back to glFinish");
    }
#else
    if (next_vkCreateSemaphore(ctx.device, &genSemInfo, nullptr,
                               &ctx.genDoneSem) != VK_SUCCESS) {
      ALOGW("AFME: genDoneSem creation failed, falling back to glFinish");
      ctx.genDoneSem = VK_NULL_HANDLE;
    }
#endif
  }

  // Create the per-frame drain fence (signaled by the last synth submit)
  if (next_vkCreateFence(ctx.device, &fenceInfo, nullptr, &ctx.drainFence) !=
      VK_SUCCESS) {
    ALOGE("AFME: CreateFence (drain) failed");
    return false;
  }

  // Pre-allocate semaphore pool
  VkSemaphoreCreateInfo semInfo = {};
  semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  ctx.semPoolSize = kMaxSemaphorePool;
  ctx.semPoolCursor = 0;
  for (uint32_t i = 0; i < ctx.semPoolSize; i++) {
    if (next_vkCreateSemaphore(ctx.device, &semInfo, nullptr,
                               &ctx.semPool[i]) != VK_SUCCESS) {
      ALOGE("AFME: CreateSemaphore pool[%u] failed", i);
      ctx.semPoolSize = i;
      break;
    }
  }

  // Pre-allocate command buffer ring
  VkCommandBufferAllocateInfo cbInfo = {};
  cbInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbInfo.commandPool = ctx.cmdPool;
  cbInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbInfo.commandBufferCount = kCmdRingSize;
  ctx.cmdRingSize = kCmdRingSize;
  ctx.cmdRingCursor = 0;
  if (next_vkAllocateCommandBuffers(ctx.device, &cbInfo, ctx.cmdRing) !=
      VK_SUCCESS) {
    ALOGE("AFME: AllocateCommandBuffers ring failed");
    ctx.cmdRingSize = 0;
  }
#ifdef SHARK_HYPEROS_PORT
  for (int i = 0; i < ctx.cmdRingSize; i++) {
    shark::lapis_vk::ignoreCommandBuffer(ctx.cmdRing[i]);
  }
#endif

  // Create AHB images: prev, curr, and synth frames
  if (!createAHBImage(ctx, ctx.prevFrame, w, h))
    return false;
  if (!createAHBImage(ctx, ctx.currFrame, w, h))
    return false;

  int mult = afme::config().multiplier.load();
  ctx.allocatedMult = mult; // Track what we actually allocated
  for (int i = 0; i < mult - 1; i++) {
    if (!createAHBImage(ctx, ctx.synthFrames[i], w, h)) {
      ALOGE("AFME: Failed to create synthFrame[%d]", i);
      return false;
    }
  }

  // Initialize GLES-based features (SGSR1, MobFGSR)
  // Need EGL context current for shader compilation + texture creation
  {
    EGLDisplay oldDpy = eglGetCurrentDisplay();
    EGLSurface oldRead = eglGetCurrentSurface(EGL_READ);
    EGLSurface oldDraw = eglGetCurrentSurface(EGL_DRAW);
    EGLContext oldCtx = eglGetCurrentContext();

    eglMakeCurrent(ctx.eglDpy, ctx.eglSurf, ctx.eglSurf, ctx.eglCtx);

#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Phase 16A: Validate QCOM entrypoints against GL_EXTENSIONS
    // so Adreno 6xx stubs never produce black frames; auto-init Luwes when
    // selected or needed.
    const char *glExts =
        reinterpret_cast<const char *>(glGetString(GL_EXTENSIONS));
    if (glExts) {
      if (ctx.glExtrapolateTex2D &&
          !strstr(glExts, "GL_QCOM_frame_extrapolation")) {
        ALOGW("AFME-VK: GL_QCOM_frame_extrapolation absent in GL_EXTENSIONS — "
              "routing to Luwes");
        ctx.glExtrapolateTex2D = nullptr;
        ctx.hasQcomExtrapolate = false;
      }
      if (ctx.glTexEstimateMotion &&
          !strstr(glExts, "GL_QCOM_motion_estimation")) {
        ctx.glTexEstimateMotion = nullptr;
      }
      if (ctx.glShadingRate && !strstr(glExts, "GL_QCOM_shading_rate")) {
        ctx.glShadingRate = nullptr;
      }
    }
#endif

    // SGSR1: adaptive sharpening
    if (afme::config().sgsrMode.load() >= 1) {
      if (initSGSR(ctx)) {
        // Create sharpened frame buffer for SGSR1 output
        // (uses createGLTex since it's GLES-only, not AHB)
        ctx.sharpenedFrame.glTex = createGLTex(GL_RGBA8, w, h, GL_LINEAR);
        ctx.sharpenedFrame.valid = (ctx.sharpenedFrame.glTex != 0);
        ALOGI("AFME: SGSR1 sharpen buffer created (tex=%u)",
              ctx.sharpenedFrame.glTex);
      }
    }

    // MobFGSR: motion-vector based interpolation (method=1)
    if (afme::config().wantMotion()) {
      ctx.mobfgsrAttempted = true;
      initMobFGSR(ctx);
    }

#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Phase 16A: Build Luwes optical flow upfront if requested or
    // fallback needed
    if (afme::config().method.load() == afme::Method::kLuwesFlow ||
        !ctx.hasQcomExtrapolate) {
      initLuwesFlowVk(ctx);
    }
#endif

    // Restore EGL
    if (oldCtx != EGL_NO_CONTEXT) {
      eglMakeCurrent(oldDpy, oldDraw, oldRead, oldCtx);
    } else {
      eglMakeCurrent(ctx.eglDpy, EGL_NO_SURFACE, EGL_NO_SURFACE,
                     EGL_NO_CONTEXT);
    }
  }

  // Vsync-grid calibration: ask the display pipeline for the TRUE refresh
  // cycle instead of trusting the staged prop (the EGL equivalent is
  // eglGetCompositorTimingANDROID — this is the Vulkan path).
  if (ctx.hasDisplayTiming && next_vkGetRefreshCycleDurationGOOGLE) {
    VkRefreshCycleDurationGOOGLE dur = {};
    if (next_vkGetRefreshCycleDurationGOOGLE(ctx.device, ctx.swapchain, &dur) ==
        VK_SUCCESS) {
      ctx.refreshCycleNs = dur.refreshDuration;
      ALOGI("AFME: Measured panel refresh cycle %llu ns (~%d Hz, prop Hz=%d)",
            (unsigned long long)ctx.refreshCycleNs, effectiveHz(ctx),
            afme::config().displayHz.load());
    }
  }

  ctx.initialized = true;
  ALOGI("AFME: Context initialized (%ux%u, %d synth frames for %dx, %u sems, "
        "sgsr=%d, mobfgsr=%d, nativeFence=%d, displayTiming=%d)",
        w, h, mult - 1, mult, ctx.semPoolSize, ctx.sgsrInitialized ? 1 : 0,
        ctx.mobfgsrInitialized ? 1 : 0, ctx.hasNativeFenceSync ? 1 : 0,
        ctx.hasDisplayTiming ? 1 : 0);
  return true;
}

// ─── Vulkan Hooks ───────────────────────────────────────────────────────────

static VKAPI_ATTR VkResult VKAPI_CALL layer_vkCreateInstance(
    const VkInstanceCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator, VkInstance *pInstance) {
  auto *layerInfo =
      reinterpret_cast<const VkLayerInstanceCreateInfo *>(pCreateInfo->pNext);
  while (layerInfo &&
         (layerInfo->sType != VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO ||
          layerInfo->function != VK_LAYER_LINK_INFO)) {
    layerInfo =
        reinterpret_cast<const VkLayerInstanceCreateInfo *>(layerInfo->pNext);
  }
  if (!layerInfo) {
    ALOGE("AFME: No layer link info in vkCreateInstance");
    return VK_ERROR_INITIALIZATION_FAILED;
  }

  next_vkGetInstanceProcAddr =
      layerInfo->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  const_cast<VkLayerInstanceCreateInfo *>(layerInfo)->u.pLayerInfo =
      layerInfo->u.pLayerInfo->pNext;

  next_vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(
      next_vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance"));

  VkResult result = next_vkCreateInstance(pCreateInfo, pAllocator, pInstance);
  if (result != VK_SUCCESS)
    return result;

  initInstanceFunc(*pInstance, "vkDestroyInstance", &next_vkDestroyInstance);
  initInstanceFunc(*pInstance, "vkCreateDevice", &next_vkCreateDevice);
  initInstanceFunc(*pInstance, "vkGetPhysicalDeviceMemoryProperties",
                   &next_vkGetPhysicalDeviceMemoryProperties);
  initInstanceFunc(*pInstance, "vkGetPhysicalDeviceProperties",
                   &next_vkGetPhysicalDeviceProperties);
  initInstanceFunc(*pInstance, "vkGetPhysicalDeviceFeatures",
                   &next_vkGetPhysicalDeviceFeatures);
  initInstanceFunc(*pInstance, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR",
                   &next_vkGetPhysicalDeviceSurfaceCapabilities);
  initInstanceFunc(*pInstance, "vkEnumerateDeviceExtensionProperties",
                   &next_vkEnumerateDeviceExtensionProperties);

  afme::config().poll();
#ifdef SHARK_HYPEROS_PORT
  // [SHARK-PATCH] Original: ALOGI("AFME VK Layer v8: Instance created
  // (enabled=%d fg=%d multiplier=%dx af=%dx)", ...)
  if (afme::isProcessArmed()) {
    shark::lapis_vk::armForProcess();
    ALOGI("AFME VK Layer v8: Instance created [proc=%s armed=1] (enabled=%d "
          "fg=%d multiplier=%dx af=%dx lapis=%d)",
          afme::processName(), afme::config().enabled.load(),
          afme::config().fg.load(), afme::config().multiplier.load(),
          afme::config().af.load(), shark::lapis_vk::isArmed() ? 1 : 0);
  } else {
    ALOGD("AFME VK Layer v8: Passthrough [proc=%s armed=0]",
          afme::processName());
  }
#else
  ALOGI("AFME VK Layer v8: Instance created (enabled=%d fg=%d multiplier=%dx "
        "af=%dx)",
        afme::config().enabled.load(), afme::config().fg.load(),
        afme::config().multiplier.load(), afme::config().af.load());
#endif
  return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL layer_vkDestroyInstance(
    VkInstance instance, const VkAllocationCallbacks *pAllocator) {
  if (next_vkDestroyInstance)
    next_vkDestroyInstance(instance, pAllocator);
}

// ─── Anisotropic filtering override ─────────────────────────────────────────
//
// There is no driver property for AF on Adreno — see the matching section in
// afme_layer.cpp for the evidence. The override therefore happens where the
// state is actually created: every sampler the game builds for a mipmapped
// texture gets its anisotropy raised on the way through.
//
// Set at device creation, read at sampler creation.
std::atomic<bool> gAfAnisoEnabled{false}; // samplerAnisotropy on this device
std::atomic<float> gAfDriverMax{1.0f};    // limits.maxSamplerAnisotropy
#ifdef SHARK_HYPEROS_PORT
// [SHARK-PATCH] Phase 14 (v0.5): limits.maxSamplerLodBias for
// persist.sys.afme.lod_bias
std::atomic<float> gMaxLodBias{0.0f};
#endif

static VKAPI_ATTR VkResult VKAPI_CALL layer_vkCreateSampler(
    VkDevice device, const VkSamplerCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator, VkSampler *pSampler) {
  if (!next_vkCreateSampler)
    return VK_ERROR_INITIALIZATION_FAILED;

  const int want = afme::config().af.load(std::memory_order_relaxed);
  const float driverMax = gAfDriverMax.load(std::memory_order_relaxed);

#ifdef SHARK_HYPEROS_PORT
  // [SHARK-PATCH] Phase 14 (v0.5): Support both AF tap raise (even if app asked
  // for lower anisotropy) and Texture LOD Bias (persist.sys.afme.lod_bias,
  // ported from android_framefx/src/texture.cpp).
  const float lodBias = afme::config().lodBias.load(std::memory_order_relaxed);
  const float maxLodBias = gMaxLodBias.load(std::memory_order_relaxed);
  const bool baseOk = pCreateInfo != nullptr &&
                      pCreateInfo->unnormalizedCoordinates == VK_FALSE &&
                      pCreateInfo->magFilter != VK_FILTER_CUBIC_EXT &&
                      pCreateInfo->minFilter != VK_FILTER_CUBIC_EXT &&
                      pCreateInfo->maxLod > pCreateInfo->minLod;
  const bool doAf = baseOk && want > 1 &&
                    gAfAnisoEnabled.load(std::memory_order_relaxed) &&
                    driverMax > 1.0f;
  const bool doLod = baseOk && lodBias != 0.0f && maxLodBias > 0.0f &&
                     pCreateInfo->pNext == nullptr && pCreateInfo->flags == 0 &&
                     pCreateInfo->compareEnable == VK_FALSE &&
                     pCreateInfo->magFilter == VK_FILTER_LINEAR &&
                     pCreateInfo->minFilter == VK_FILTER_LINEAR;

  if (!doAf && !doLod) {
    return next_vkCreateSampler(device, pCreateInfo, pAllocator, pSampler);
  }

  VkSamplerCreateInfo info = *pCreateInfo;
  if (doAf) {
    const float asked = info.anisotropyEnable ? info.maxAnisotropy : 1.0f;
    const float capped = (float)want < driverMax ? (float)want : driverMax;
    info.anisotropyEnable = VK_TRUE;
    info.maxAnisotropy = asked > capped ? asked : capped;
    info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
  }
  if (doLod) {
    float nb = info.mipLodBias + lodBias;
    if (nb < -maxLodBias)
      nb = -maxLodBias;
    if (nb > maxLodBias)
      nb = maxLodBias;
    info.mipLodBias = nb;
  }
  return next_vkCreateSampler(device, &info, pAllocator, pSampler);
#else
  // Every condition here is a spec requirement or a case anisotropy cannot
  // help, not a heuristic:
  //   - the feature must be enabled on the device (VUID-anisotropyEnable)
  //   - unnormalizedCoordinates forbids anisotropy outright
  //   - cubic filtering forbids it too
  //   - maxLod == minLod means the sampler never leaves one mip level, so
  //     there is no minification footprint to sample along
  const bool eligible = want > 1 &&
                        gAfAnisoEnabled.load(std::memory_order_relaxed) &&
                        driverMax > 1.0f && pCreateInfo != nullptr &&
                        pCreateInfo->anisotropyEnable == VK_FALSE &&
                        pCreateInfo->unnormalizedCoordinates == VK_FALSE &&
                        pCreateInfo->magFilter != VK_FILTER_CUBIC_EXT &&
                        pCreateInfo->minFilter != VK_FILTER_CUBIC_EXT &&
                        pCreateInfo->maxLod > pCreateInfo->minLod;

  if (!eligible) {
    return next_vkCreateSampler(device, pCreateInfo, pAllocator, pSampler);
  }

  VkSamplerCreateInfo info = *pCreateInfo;
  info.anisotropyEnable = VK_TRUE;
  info.maxAnisotropy = (float)want < driverMax ? (float)want : driverMax;
  // Same reasoning as the GLES path: extra taps are wasted if the mip
  // transition itself is a hard cut.
  info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
  return next_vkCreateSampler(device, &info, pAllocator, pSampler);
#endif
}

static VKAPI_ATTR VkResult VKAPI_CALL layer_vkCreateDevice(
    VkPhysicalDevice physicalDevice, const VkDeviceCreateInfo *pCreateInfo,
    const VkAllocationCallbacks *pAllocator, VkDevice *pDevice) {
  auto *layerInfo =
      reinterpret_cast<const VkLayerDeviceCreateInfo *>(pCreateInfo->pNext);
  while (layerInfo &&
         (layerInfo->sType != VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO ||
          layerInfo->function != VK_LAYER_LINK_INFO)) {
    layerInfo =
        reinterpret_cast<const VkLayerDeviceCreateInfo *>(layerInfo->pNext);
  }
  if (!layerInfo)
    return VK_ERROR_INITIALIZATION_FAILED;

  PFN_vkGetInstanceProcAddr gipaNext =
      layerInfo->u.pLayerInfo->pfnNextGetInstanceProcAddr;
  next_vkGetDeviceProcAddr = layerInfo->u.pLayerInfo->pfnNextGetDeviceProcAddr;
  const_cast<VkLayerDeviceCreateInfo *>(layerInfo)->u.pLayerInfo =
      layerInfo->u.pLayerInfo->pNext;

#ifdef SHARK_HYPEROS_PORT
  // [SHARK-PATCH] Pure passthrough for non-armed processes: do not mutate
  // extensions or features
  if (!afme::isProcessArmed()) {
    auto createDevice = reinterpret_cast<PFN_vkCreateDevice>(
        gipaNext(VK_NULL_HANDLE, "vkCreateDevice"));
    VkResult result =
        createDevice(physicalDevice, pCreateInfo, pAllocator, pDevice);
    if (result == VK_SUCCESS) {
      initDeviceFunc(*pDevice, "vkDestroyDevice", &next_vkDestroyDevice);
    }
    return result;
  }
#endif

  // Inject AHB extensions needed for AFME frame sharing
  std::vector<const char *> extensions(pCreateInfo->ppEnabledExtensionNames,
                                       pCreateInfo->ppEnabledExtensionNames +
                                           pCreateInfo->enabledExtensionCount);

  auto hasExt = [&](const char *name) {
    for (auto &e : extensions)
      if (strcmp(e, name) == 0)
        return true;
    return false;
  };
  if (!hasExt("VK_ANDROID_external_memory_android_hardware_buffer"))
    extensions.push_back("VK_ANDROID_external_memory_android_hardware_buffer");
  if (!hasExt("VK_KHR_external_memory"))
    extensions.push_back("VK_KHR_external_memory");
  if (!hasExt("VK_KHR_dedicated_allocation"))
    extensions.push_back("VK_KHR_dedicated_allocation");
  if (!hasExt("VK_KHR_get_memory_requirements2"))
    extensions.push_back("VK_KHR_get_memory_requirements2");
  if (!hasExt("VK_KHR_sampler_ycbcr_conversion"))
    extensions.push_back("VK_KHR_sampler_ycbcr_conversion");
  if (!hasExt("VK_KHR_bind_memory2"))
    extensions.push_back("VK_KHR_bind_memory2");
  if (!hasExt("VK_KHR_maintenance1"))
    extensions.push_back("VK_KHR_maintenance1");

  // VK_GOOGLE_display_timing (implemented by the Android loader when the
  // driver exposes present timestamps): lets us schedule synthetic frames
  // at the temporal midpoint of the game-frame interval instead of the
  // very next vsync slot. Without it, presents pace as
  // [real][synth]————gap————[real][synth] (measured: 8ms/16-24ms bimodal
  // present2present) which strobes instead of smoothing. Only inject when
  // actually supported so the create doesn't fall back and lose AHB too.
  bool hasGoogleTiming = false;
  bool hasFenceFd = false;
  bool hasSemFd = false;
  if (next_vkEnumerateDeviceExtensionProperties) {
    uint32_t extCount = 0;
    next_vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr,
                                              &extCount, nullptr);
    std::vector<VkExtensionProperties> extProps(extCount);
    if (extCount > 0) {
      next_vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr,
                                                &extCount, extProps.data());
      for (const auto &p : extProps) {
        if (strcmp(p.extensionName, "VK_GOOGLE_display_timing") == 0)
          hasGoogleTiming = true;
        else if (strcmp(p.extensionName, "VK_KHR_external_fence_fd") == 0)
          hasFenceFd = true;
        else if (strcmp(p.extensionName, "VK_KHR_external_semaphore_fd") == 0)
          hasSemFd = true;
      }
    }
  }
  if (hasGoogleTiming && !hasExt("VK_GOOGLE_display_timing"))
    extensions.push_back("VK_GOOGLE_display_timing");

  // sync_fd interop: lets the GLES generation pass wait for the Vulkan copy
  // ON THE GPU (and vice versa) instead of vkWaitForFences/glFinish on the
  // game's render thread — the CPU stalls that cost real FPS when AFME is on.
  if (hasFenceFd && !hasExt("VK_KHR_external_fence_fd"))
    extensions.push_back("VK_KHR_external_fence_fd");
  if (hasSemFd && !hasExt("VK_KHR_external_semaphore_fd"))
    extensions.push_back("VK_KHR_external_semaphore_fd");
  bool hasNativeFence = hasFenceFd && hasSemFd;

  VkDeviceCreateInfo modifiedCreateInfo = *pCreateInfo;
  modifiedCreateInfo.enabledExtensionCount =
      static_cast<uint32_t>(extensions.size());
  modifiedCreateInfo.ppEnabledExtensionNames = extensions.data();

  // ── Anisotropic filtering: enable the feature the override needs ────────
  //
  // vkCreateSampler may only set anisotropyEnable if samplerAnisotropy was
  // enabled at device creation, and a game that never uses AF has no reason to
  // ask for it. So turn it on here, once, and remember whether it took — the
  // sampler hook must not touch anisotropy on a device that lacks it.
  //
  // pEnabledFeatures and a VkPhysicalDeviceFeatures2 in pNext are mutually
  // exclusive, so exactly one of the two branches applies.
  VkPhysicalDeviceFeatures afFeatures{};
  VkPhysicalDeviceFeatures2 *appFeatures2 = nullptr;
  VkBool32 savedFeatures2Aniso = VK_FALSE;
  bool wantAniso = false;
  if (next_vkGetPhysicalDeviceFeatures) {
    VkPhysicalDeviceFeatures supported{};
    next_vkGetPhysicalDeviceFeatures(physicalDevice, &supported);
    wantAniso = supported.samplerAnisotropy == VK_TRUE;
  }
  if (wantAniso) {
    for (auto *p =
             reinterpret_cast<const VkBaseInStructure *>(pCreateInfo->pNext);
         p != nullptr; p = p->pNext) {
      if (p->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) {
        appFeatures2 = const_cast<VkPhysicalDeviceFeatures2 *>(
            reinterpret_cast<const VkPhysicalDeviceFeatures2 *>(p));
        break;
      }
    }
    if (appFeatures2) {
      // Flip it in place for the duration of the call and restore after:
      // the chain is the app's memory and it may create a second device
      // from the same structs.
      savedFeatures2Aniso = appFeatures2->features.samplerAnisotropy;
      appFeatures2->features.samplerAnisotropy = VK_TRUE;
    } else {
      if (pCreateInfo->pEnabledFeatures)
        afFeatures = *pCreateInfo->pEnabledFeatures;
      afFeatures.samplerAnisotropy = VK_TRUE;
      modifiedCreateInfo.pEnabledFeatures = &afFeatures;
    }
  }

  auto createDevice = reinterpret_cast<PFN_vkCreateDevice>(
      gipaNext(VK_NULL_HANDLE, "vkCreateDevice"));
  VkResult result =
      createDevice(physicalDevice, &modifiedCreateInfo, pAllocator, pDevice);
  if (result != VK_SUCCESS) {
    // Fallback: try without our extensions
    ALOGW("AFME: Device creation with AHB extensions failed, trying original");
    if (appFeatures2)
      appFeatures2->features.samplerAnisotropy = savedFeatures2Aniso;
    result = createDevice(physicalDevice, pCreateInfo, pAllocator, pDevice);
    if (result != VK_SUCCESS)
      return result;
    hasGoogleTiming = false; // our extension list was not applied
    hasNativeFence = false;
    // The retry used the app's own create info, so the feature is only on if
    // the app asked for it itself.
    wantAniso = (appFeatures2 && savedFeatures2Aniso == VK_TRUE) ||
                (!appFeatures2 && pCreateInfo->pEnabledFeatures &&
                 pCreateInfo->pEnabledFeatures->samplerAnisotropy == VK_TRUE);
  } else if (appFeatures2) {
    appFeatures2->features.samplerAnisotropy = savedFeatures2Aniso;
  }
  gAfAnisoEnabled.store(wantAniso, std::memory_order_relaxed);
#ifdef SHARK_HYPEROS_PORT
  if (next_vkGetPhysicalDeviceProperties) {
    VkPhysicalDeviceProperties props{};
    next_vkGetPhysicalDeviceProperties(physicalDevice, &props);
    if (wantAniso) {
      gAfDriverMax.store(props.limits.maxSamplerAnisotropy,
                         std::memory_order_relaxed);
    }
    gMaxLodBias.store(props.limits.maxSamplerLodBias,
                      std::memory_order_relaxed);
  }
#else
  if (wantAniso && next_vkGetPhysicalDeviceProperties) {
    VkPhysicalDeviceProperties props{};
    next_vkGetPhysicalDeviceProperties(physicalDevice, &props);
    gAfDriverMax.store(props.limits.maxSamplerAnisotropy,
                       std::memory_order_relaxed);
  }
#endif

  // Resolve device functions
  initDeviceFunc(*pDevice, "vkDestroyDevice", &next_vkDestroyDevice);
  initDeviceFunc(*pDevice, "vkCreateSampler", &next_vkCreateSampler);
  initDeviceFunc(*pDevice, "vkQueuePresentKHR", &next_vkQueuePresentKHR);
  initDeviceFunc(*pDevice, "vkQueueSubmit", &next_vkQueueSubmit);
  initDeviceFunc(*pDevice, "vkGetDeviceQueue", &next_vkGetDeviceQueue);
  initDeviceFunc(*pDevice, "vkCreateSwapchainKHR", &next_vkCreateSwapchainKHR);
  initDeviceFunc(*pDevice, "vkDestroySwapchainKHR",
                 &next_vkDestroySwapchainKHR);
  initDeviceFunc(*pDevice, "vkGetSwapchainImagesKHR",
                 &next_vkGetSwapchainImagesKHR);
  initDeviceFunc(*pDevice, "vkAcquireNextImageKHR",
                 &next_vkAcquireNextImageKHR);
  initDeviceFunc(*pDevice, "vkCreateCommandPool", &next_vkCreateCommandPool);
  initDeviceFunc(*pDevice, "vkDestroyCommandPool", &next_vkDestroyCommandPool);
  initDeviceFunc(*pDevice, "vkAllocateCommandBuffers",
                 &next_vkAllocateCommandBuffers);
  initDeviceFunc(*pDevice, "vkFreeCommandBuffers", &next_vkFreeCommandBuffers);
  initDeviceFunc(*pDevice, "vkResetCommandBuffer", &next_vkResetCommandBuffer);
  initDeviceFunc(*pDevice, "vkBeginCommandBuffer", &next_vkBeginCommandBuffer);
  initDeviceFunc(*pDevice, "vkEndCommandBuffer", &next_vkEndCommandBuffer);
  initDeviceFunc(*pDevice, "vkCmdPipelineBarrier", &next_vkCmdPipelineBarrier);
  initDeviceFunc(*pDevice, "vkCmdBlitImage", &next_vkCmdBlitImage);
  initDeviceFunc(*pDevice, "vkCreateImage", &next_vkCreateImage);
  initDeviceFunc(*pDevice, "vkDestroyImage", &next_vkDestroyImage);
  initDeviceFunc(*pDevice, "vkGetImageMemoryRequirements",
                 &next_vkGetImageMemoryRequirements);
  initDeviceFunc(*pDevice, "vkAllocateMemory", &next_vkAllocateMemory);
  initDeviceFunc(*pDevice, "vkFreeMemory", &next_vkFreeMemory);
  initDeviceFunc(*pDevice, "vkBindImageMemory", &next_vkBindImageMemory);
  initDeviceFunc(*pDevice, "vkCreateFence", &next_vkCreateFence);
  initDeviceFunc(*pDevice, "vkDestroyFence", &next_vkDestroyFence);
  initDeviceFunc(*pDevice, "vkWaitForFences", &next_vkWaitForFences);
  initDeviceFunc(*pDevice, "vkResetFences", &next_vkResetFences);
  initDeviceFunc(*pDevice, "vkCreateSemaphore", &next_vkCreateSemaphore);
  initDeviceFunc(*pDevice, "vkDestroySemaphore", &next_vkDestroySemaphore);
  initDeviceFunc(*pDevice, "vkQueueWaitIdle", &next_vkQueueWaitIdle);
  initDeviceFunc(*pDevice, "vkGetAndroidHardwareBufferPropertiesANDROID",
                 &next_vkGetAndroidHardwareBufferProperties);
  if (hasNativeFence) {
    initDeviceFunc(*pDevice, "vkGetFenceFdKHR", &next_vkGetFenceFdKHR);
    initDeviceFunc(*pDevice, "vkImportSemaphoreFdKHR",
                   &next_vkImportSemaphoreFdKHR);
    if (!next_vkGetFenceFdKHR || !next_vkImportSemaphoreFdKHR)
      hasNativeFence = false;
  }
  if (hasGoogleTiming) {
    initDeviceFunc(*pDevice, "vkGetRefreshCycleDurationGOOGLE",
                   &next_vkGetRefreshCycleDurationGOOGLE);
  }

  {
    std::lock_guard<std::mutex> lock(gLock);
    gDeviceToPhysical[*pDevice] = physicalDevice;
    gDeviceHasGoogleTiming[*pDevice] = hasGoogleTiming;
    gDeviceHasNativeFence[*pDevice] = hasNativeFence;
    if (next_vkGetPhysicalDeviceMemoryProperties) {
      next_vkGetPhysicalDeviceMemoryProperties(physicalDevice,
                                               &gDeviceMemProps[*pDevice]);
    }
  }
#ifdef SHARK_HYPEROS_PORT
  afme::config().poll();
  shark::lapis_vk::onCreateDevice(*pDevice, next_vkGetDeviceProcAddr,
                                  &gDeviceMemProps[*pDevice]);
#endif

  ALOGI("AFME VK Layer v8: Device created");
  return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL layer_vkDestroyDevice(
    VkDevice device, const VkAllocationCallbacks *pAllocator) {
#ifdef SHARK_HYPEROS_PORT
  shark::lapis_vk::onDestroyDevice(device);
#endif
  {
    std::lock_guard<std::mutex> lock(gLock);
    gDeviceToPhysical.erase(device);
    gDeviceMemProps.erase(device);
    gDeviceHasGoogleTiming.erase(device);
    gDeviceHasNativeFence.erase(device);
  }
  if (next_vkDestroyDevice)
    next_vkDestroyDevice(device, pAllocator);
}

// ═══ HOOK: vkCreateSwapchainKHR ═══

static VKAPI_ATTR VkResult VKAPI_CALL layer_vkCreateSwapchainKHR(
    VkDevice device, const VkSwapchainCreateInfoKHR *pCreateInfo,
    const VkAllocationCallbacks *pAllocator, VkSwapchainKHR *pSwapchain) {
  if (!next_vkCreateSwapchainKHR ||
      !afme::config().enabled.load(std::memory_order_relaxed)) {
    return next_vkCreateSwapchainKHR
               ? next_vkCreateSwapchainKHR(device, pCreateInfo, pAllocator,
                                           pSwapchain)
               : VK_ERROR_INITIALIZATION_FAILED;
  }

  int mult = afme::config().multiplier.load();

  // Modify swapchain: increase image count + add TRANSFER usage for blit ops
  VkSwapchainCreateInfoKHR modifiedInfo = *pCreateInfo;
  uint32_t requestedCount =
      pCreateInfo->minImageCount + (uint32_t)(mult - 1) + 1;

  // Cap to maxImageCount from surface capabilities (issue found in
  // interpolation engines)
  VkSurfaceCapabilitiesKHR surfCaps = {};
  if (next_vkGetPhysicalDeviceSurfaceCapabilities) {
    VkPhysicalDevice physDev = VK_NULL_HANDLE;
    {
      std::lock_guard<std::mutex> lock(gLock);
      auto it = gDeviceToPhysical.find(device);
      if (it != gDeviceToPhysical.end())
        physDev = it->second;
    }
    if (physDev &&
        next_vkGetPhysicalDeviceSurfaceCapabilities(
            physDev, pCreateInfo->surface, &surfCaps) == VK_SUCCESS) {
      if (surfCaps.maxImageCount > 0 &&
          requestedCount > surfCaps.maxImageCount) {
        ALOGW("AFME: Capping images %u→%u (driver max)", requestedCount,
              surfCaps.maxImageCount);
        requestedCount = surfCaps.maxImageCount;
      }
    }
  }
  modifiedInfo.minImageCount = requestedCount;
  modifiedInfo.imageUsage |=
      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

  // Frame generation requires FIFO: MAILBOX/IMMEDIATE overwrite the pending
  // buffer before latch, so synthetic frames would be discarded while the
  // stats still count them (bug E from the 2026-07-28 analysis — generation
  // "working" invisibly). FIFO keeps every present a definite vsync occupant.
  if (afme::config().enabled.load(std::memory_order_relaxed) &&
      modifiedInfo.presentMode != VK_PRESENT_MODE_FIFO_KHR) {
    ALOGI("AFME: Forcing presentMode FIFO (was %d) — synth frames need "
          "reliable vsync latching",
          (int)pCreateInfo->presentMode);
    modifiedInfo.presentMode = VK_PRESENT_MODE_FIFO_KHR;
  }

  ALOGI("AFME: CreateSwapchain %ux%u images %u→%u (for %dx)",
        pCreateInfo->imageExtent.width, pCreateInfo->imageExtent.height,
        pCreateInfo->minImageCount, modifiedInfo.minImageCount, mult);

  // Retire old swapchain context
  if (pCreateInfo->oldSwapchain) {
    std::lock_guard<std::mutex> lock(gLock);
    gSwapchainContexts.erase(pCreateInfo->oldSwapchain);
  }

  VkResult result =
      next_vkCreateSwapchainKHR(device, &modifiedInfo, pAllocator, pSwapchain);
  if (result != VK_SUCCESS) {
    // Fallback: try original params
    ALOGW("AFME: Modified CreateSwapchain failed, trying original");
    result =
        next_vkCreateSwapchainKHR(device, pCreateInfo, pAllocator, pSwapchain);
    if (result != VK_SUCCESS)
      return result;
  }

  // Create AFME context for this swapchain
  {
    std::lock_guard<std::mutex> lock(gLock);
    AFMEContext &ctx = gSwapchainContexts[*pSwapchain];
    ctx = AFMEContext{};
    ctx.device = device;
    ctx.swapchain = *pSwapchain;
    ctx.extent = pCreateInfo->imageExtent;
    ctx.format = pCreateInfo->imageFormat;

    auto devIt = gDeviceToPhysical.find(device);
    if (devIt != gDeviceToPhysical.end())
      ctx.physicalDevice = devIt->second;

    auto timingIt = gDeviceHasGoogleTiming.find(device);
    ctx.hasDisplayTiming =
        (timingIt != gDeviceHasGoogleTiming.end()) && timingIt->second;

    auto fenceIt = gDeviceHasNativeFence.find(device);
    ctx.hasNativeFenceSync =
        (fenceIt != gDeviceHasNativeFence.end()) && fenceIt->second;

    auto memIt = gDeviceMemProps.find(device);
    if (memIt != gDeviceMemProps.end())
      ctx.memProps = memIt->second;

    // Find queue family from create info
    if (pCreateInfo->queueFamilyIndexCount > 0 &&
        pCreateInfo->pQueueFamilyIndices) {
      ctx.queueFamilyIndex = pCreateInfo->pQueueFamilyIndices[0];
    }

    // Get swapchain images
    uint32_t imageCount = 0;
    next_vkGetSwapchainImagesKHR(device, *pSwapchain, &imageCount, nullptr);
    ctx.swapchainImages.resize(imageCount);
    next_vkGetSwapchainImagesKHR(device, *pSwapchain, &imageCount,
                                 ctx.swapchainImages.data());

    // Initialize EGL
    initEGLContext(ctx);
#ifdef SHARK_HYPEROS_PORT
    shark::lapis_vk::onCreateSwapchain(device, *pSwapchain, ctx.extent.width,
                                       ctx.extent.height, ctx.format,
                                       ctx.swapchainImages);
#endif

    ALOGI("AFME: Swapchain context created (%u images, %ux%u, HW=%d)",
          imageCount, ctx.extent.width, ctx.extent.height, ctx.afmeHWAvailable);
  }

  return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
layer_vkDestroySwapchainKHR(VkDevice device, VkSwapchainKHR swapchain,
                            const VkAllocationCallbacks *pAllocator) {
#ifdef SHARK_HYPEROS_PORT
  shark::lapis_vk::onDestroySwapchain(swapchain);
  shark::safety::disarmAll();
#endif
  {
    std::lock_guard<std::mutex> lock(gLock);
#ifdef SHARK_HYPEROS_PORT
    auto it = gSwapchainContexts.find(swapchain);
    if (it != gSwapchainContexts.end()) {
      AFMEContext &c = it->second;
      c.depthBlitter.destroy();
      if (c.eglCtx != EGL_NO_CONTEXT &&
          (c.luwesReady || c.lapisGlReady || c.prePassScratchTex)) {
        EGLDisplay oldDpy = eglGetCurrentDisplay();
        EGLSurface oldRead = eglGetCurrentSurface(EGL_READ);
        EGLSurface oldDraw = eglGetCurrentSurface(EGL_DRAW);
        EGLContext oldCtx = eglGetCurrentContext();
        if (eglMakeCurrent(c.eglDpy, c.eglSurf, c.eglSurf, c.eglCtx)) {
          destroyLuwesFlowVk(c);
          destroyLapisHudGl(c);
          c.depthSgsr.destroy();
          if (c.prePassScratchTex) {
            glDeleteTextures(1, &c.prePassScratchTex);
            c.prePassScratchTex = 0;
          }
          if (oldCtx != EGL_NO_CONTEXT) {
            eglMakeCurrent(oldDpy, oldDraw, oldRead, oldCtx);
          } else {
            eglMakeCurrent(c.eglDpy, EGL_NO_SURFACE, EGL_NO_SURFACE,
                           EGL_NO_CONTEXT);
          }
        }
      }
    }
#endif
    gSwapchainContexts.erase(swapchain);
  }
  if (next_vkDestroySwapchainKHR)
    next_vkDestroySwapchainKHR(device, swapchain, pAllocator);
}

// ═══ CORE: vkQueuePresentKHR — Frame Generation ═══

static VKAPI_ATTR VkResult VKAPI_CALL
layer_vkQueuePresentKHR(VkQueue queue, const VkPresentInfoKHR *pPresentInfo) {
  if (!next_vkQueuePresentKHR)
    return VK_ERROR_DEVICE_LOST;

  static std::atomic<uint64_t> sPresentCount{0};
  const uint64_t fc = sPresentCount.fetch_add(1);
  if ((fc % afme::kPollInterval) == 0) {
    afme::config().poll();
    afme::pollFilterProps();
  } else if (afme::filterLive()) {
    // GameSpace has the filter panel open: follow every slider movement.
    afme::pollFilterProps();
  }

  if (!afme::config().enabled.load(std::memory_order_relaxed)) {
    return next_vkQueuePresentKHR(queue, pPresentInfo);
  }

  // Only handle single-swapchain presents for now
  if (pPresentInfo->swapchainCount != 1 || pPresentInfo->swapchainCount == 0) {
    return next_vkQueuePresentKHR(queue, pPresentInfo);
  }

  VkSwapchainKHR swapchain = pPresentInfo->pSwapchains[0];
  uint32_t presentIdx = pPresentInfo->pImageIndices[0];
  int mult = afme::config().multiplier.load();

  AFMEContext *ctxPtr = nullptr;
  {
    std::lock_guard<std::mutex> lock(gLock);
    auto it = gSwapchainContexts.find(swapchain);
    if (it != gSwapchainContexts.end())
      ctxPtr = &it->second;
  }

  if (!ctxPtr) {
    return next_vkQueuePresentKHR(queue, pPresentInfo);
  }

  AFMEContext &ctx = *ctxPtr;

  // ── Engagement gate ─────────────────────────────────────────────────
  // Runs before the lazy resource init below, so a swapchain we never
  // accelerate costs nothing but this counter.
  if (!ctx.gate.check(afme::nowNs(), (int)ctx.extent.width,
                      (int)ctx.extent.height)) {
    return next_vkQueuePresentKHR(queue, pPresentInfo);
  }

  // Dynamic synth frame reallocation: if user increased multiplier
  // mid-game (e.g. 2x→3x), allocate the missing synth frames now.
  if (mult > ctx.allocatedMult && ctx.initialized) {
    ALOGI("AFME: Multiplier changed %dx→%dx, allocating %d more synth frames",
          ctx.allocatedMult, mult, (mult - 1) - (ctx.allocatedMult - 1));
    bool ok = true;
    for (int i = ctx.allocatedMult - 1; i < mult - 1; i++) {
      if (!createAHBImage(ctx, ctx.synthFrames[i], ctx.extent.width,
                          ctx.extent.height)) {
        ALOGE("AFME: Failed to create synthFrame[%d] for %dx", i, mult);
        ok = false;
        break;
      }
    }
    if (ok) {
      ctx.allocatedMult = mult;
    } else {
      // Fallback: clamp to what we have
      mult = ctx.allocatedMult;
    }
  } else if (mult > ctx.allocatedMult) {
    // Not initialized yet — clamp for safety
    mult = ctx.allocatedMult;
  }
  // Lazy init AFME resources on first present
  if (!ctx.initialized && ctx.afmeHWAvailable) {
    if (!initAFMEContext(ctx)) {
      ALOGW("AFME: Init failed, passthrough");
      return next_vkQueuePresentKHR(queue, pPresentInfo);
    }
  }

  // [SHARK-PATCH] v2.6-nexus Rev.4: Re-calibrate vsync grid every ~5s (300 frames)
  // without pacer.reset(), preventing VRR/LTPO thrashing and spacingScale collapse.
  if (ctx.hasDisplayTiming && next_vkGetRefreshCycleDurationGOOGLE &&
      (fc % 300) == 299) {
    VkRefreshCycleDurationGOOGLE dur = {};
    if (next_vkGetRefreshCycleDurationGOOGLE(ctx.device, ctx.swapchain, &dur) ==
            VK_SUCCESS &&
        dur.refreshDuration != ctx.refreshCycleNs) {
      double oldNs = (double)ctx.refreshCycleNs;
      double dAbs = (double)dur.refreshDuration - oldNs;
      if (dAbs < 0.0)
        dAbs = -dAbs;
      double rel = (oldNs > 0.0) ? dAbs / oldNs : 1.0;
      if (rel >= 0.001) {
        ALOGI("AFME: Panel refresh cycle changed %llu → %llu ns (~%d Hz, eff=%d Hz)",
              (unsigned long long)ctx.refreshCycleNs,
              (unsigned long long)dur.refreshDuration,
              (int)(1000000000.0 / (double)dur.refreshDuration + 0.5),
              effectiveHz(ctx));
        ctx.refreshCycleNs = dur.refreshDuration;
      }
    }
  }

  if (!ctx.initialized || !ctx.afmeHWAvailable) {
    if ((fc % 300) == 0) {
      ALOGI("AFME: Frame %lu — passthrough (HW=%d init=%d)", (unsigned long)fc,
            ctx.afmeHWAvailable, ctx.initialized);
    }
    return next_vkQueuePresentKHR(queue, pPresentInfo);
  }

  // ═══════════════════════════════════════════════════════════════════
  // AFME Frame Generation Pipeline v6
  //
  // Two orderings, chosen by generation mode:
  //
  //  EXTRAPOLATION (modes 0-2, glExtrapolateTex2DQCOM): synthetic frames
  //  depict time t+f AFTER the current frame, so the REAL frame is
  //  presented FIRST (no added latency) and synth frames fill the
  //  following vsync slots. v5.2 presented synth first — the display
  //  stepped backwards in time once per real frame (visible judder).
  //
  //  INTERPOLATION (mode 3, MobFGSR): synthetic frames lie BETWEEN prev
  //  and curr, so they are presented BEFORE the real frame (standard
  //  ordering; costs ~1 vsync of latency — inherent to interpolation).
  //
  // Sync design:
  //  - The real present waits the swapchain→AHB copy on the GPU timeline
  //    via a semaphore; the CPU no longer blocks before the real present.
  //  - vkQueueWaitIdle is GONE: it also waited for the game's freshly
  //    submitted next-frame rendering, serializing CPU and GPU every
  //    frame. A fence on our LAST synth copy submit is waited at the
  //    start of the next present instead.
  //  - The generation ratio adapts to panel headroom: on a 60Hz-locked
  //    panel (Battery Saver) a 60fps game gets 0 synth frames instead of
  //    being throttled to 30fps by FIFO back-pressure.
  // ═══════════════════════════════════════════════════════════════════

  // Step 0: Drain previous frame's synth submissions (fence, not queue
  // idle). Pools are sized so entries are reused ≥2 frames later; cursors
  // wrap instead of resetting.
  if (ctx.drainPending) {
    next_vkWaitForFences(ctx.device, 1, &ctx.drainFence, VK_TRUE, 50000000ULL);
    next_vkResetFences(ctx.device, 1, &ctx.drainFence);
    ctx.drainPending = false;
  }

  const int64_t nowNs = afme::nowNs();
  const afme::Pacer::Tier tier =
      ctx.pacer.beginPresent(nowNs, mult, effectiveHz(ctx));
  // Frame generation and the color filter are independent features: a
  // filter-only session is legitimate, and generation must not be a
  // precondition for grading.
  const bool fgOn = afme::config().fg.load(std::memory_order_relaxed);
  const int numGenFrames = fgOn ? tier.numGen : 0;

  const afme::FilterStack fp = afme::filterStack();
  bool filterOn = afme::filterEnabled() && !fp.empty() &&
                  !ctx.filterUnsupported && !ctx.filter.failed();
  if (filterOn && !is8BitSwapchain(ctx.format)) {
    ALOGW("AFME: color filter disabled — swapchain format %d is not 8-bit, "
          "and the staging buffer would truncate the real frame",
          (int)ctx.format);
    ctx.filterUnsupported = true;
    filterOn = false;
  }
  if (filterOn && !ctx.stageFrame.valid) {
    if (!createAHBImage(ctx, ctx.stageFrame, ctx.extent.width,
                        ctx.extent.height)) {
      ALOGE("AFME: filter staging buffer allocation failed");
      ctx.filterUnsupported = true;
      filterOn = false;
    }
  }

  // Stage B holds the screen-space effects — vignette, grain, letterbox —
  // which must run AFTER generation on every present, or the motion field
  // would warp them off the screen and the grain would be read as motion.
  bool stageB = filterOn && fp.hasScreenSpace();
  if (stageB && !ctx.presentFrame.valid) {
    if (!createAHBImage(ctx, ctx.presentFrame, ctx.extent.width,
                        ctx.extent.height)) {
      ALOGE("AFME: stage-B buffer allocation failed — "
            "screen-space effects disabled");
      stageB = false;
    }
  }

  // Every present the game makes is a real frame, whether or not we generate
  // from it. Counting it only on the generating path reported real=0 for the
  // whole time the panel had no headroom — the GLES layer already did this
  // correctly, and the overlay reads one channel from both.
  ctx.stats.addReal();

#ifdef SHARK_HYPEROS_PORT
  // [SHARK-PATCH] Phase 16B/C: Lapis Rust frame classification, pre-HUD Scene S
  // + Depth D tap, Depth-Aware Kelir FX, and SGSR 2 Temporal controls.
  const int sgsrMode = afme::config().sgsrMode.load(std::memory_order_relaxed);
  const int depthFxMode =
      afme::config().depthFx.load(std::memory_order_relaxed);
  const float depthStrength =
      afme::config().depthStrength.load(std::memory_order_relaxed);
  const float depthParam =
      afme::config().depthParam.load(std::memory_order_relaxed);

  shark::lapis_vk::SceneTap lapisTap;
  if (shark::lapis_vk::isArmed()) {
    lapisTap = shark::lapis_vk::onPresent(ctx.device, swapchain,
                                          ctx.swapchainImages[presentIdx],
                                          ctx.extent.width, ctx.extent.height);
  }
  const bool hudCleanWant =
      shark::lapis_vk::isArmed() &&
      afme::config().hudClean.load(std::memory_order_relaxed);
  bool lapisActive = hudCleanWant && lapisTap.valid &&
                     !lapisTap.gameGenerates && is8BitSwapchain(ctx.format) &&
                     !ctx.lapisGlAttempted;
  if (hudCleanWant && lapisTap.valid && !lapisTap.gameGenerates &&
      is8BitSwapchain(ctx.format) && ctx.lapisGlReady) {
    lapisActive = true;
  }
  if (lapisActive && (!ctx.lapisPrevScene.valid || !ctx.lapisCurrScene.valid)) {
    bool ok = true;
    ctx.lapisSceneFmt = lapisTap.sceneFormat;
    if (!ctx.lapisPrevScene.valid)
      ok = ok && createAHBImage(ctx, ctx.lapisPrevScene, ctx.extent.width,
                                ctx.extent.height, lapisTap.sceneFormat);
    if (!ctx.lapisCurrScene.valid)
      ok = ok && createAHBImage(ctx, ctx.lapisCurrScene, ctx.extent.width,
                                ctx.extent.height, lapisTap.sceneFormat);
    if (!ok) {
      ALOGW("AFME-LAPIS: Scene AHB allocation failed — disabling HUD-Clean");
      lapisActive = false;
      ctx.lapisGlAttempted = true;
    }
  }

  const bool wantSgsr2 =
      (sgsrMode == 2) && is8BitSwapchain(ctx.format) &&
      shark::safety::arm(afme::processName(), shark::safety::Feature::kSgsr2);
  const bool wantDepthFx =
      (depthFxMode > 0 && depthStrength > 1e-4f) &&
      is8BitSwapchain(ctx.format) &&
      shark::safety::arm(afme::processName(), shark::safety::Feature::kDepth);

  bool lapisDepthActive = lapisActive && lapisTap.depthValid &&
                          (wantDepthFx || wantSgsr2) &&
                          !ctx.depthBlitter.failed();
  if (lapisDepthActive && !ctx.lapisDepthAHB.valid) {
    // [SHARK-PATCH] Phase 16C opt: Half-res DepthBlitter AHB (4x less MSAA depth
    // bandwidth & 1:1 with half-res Depth AO on Adreno 650/735).
    const uint32_t depthW = std::max(1u, ctx.extent.width / 2u);
    const uint32_t depthH = std::max(1u, ctx.extent.height / 2u);
    if (createAHBImage(ctx, ctx.lapisDepthAHB, depthW, depthH,
                       VK_FORMAT_R8G8B8A8_UNORM,
                       VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) {
      if (!ctx.depthBlitter.init(ctx.device, next_vkGetDeviceProcAddr,
                                 ctx.lapisDepthAHB.vkImage, depthW, depthH)) {
        lapisDepthActive = false;
      }
    } else {
      lapisDepthActive = false;
    }
  }
  if (lapisDepthActive && !ctx.depthBlitter.ready()) {
    lapisDepthActive = false;
  }

  const bool depthFxNow = wantDepthFx && lapisDepthActive;
  const bool sgsr2Now = wantSgsr2;
  bool prePassOn = filterOn || depthFxNow || sgsr2Now;
  if (prePassOn && !ctx.stageFrame.valid) {
    if (!createAHBImage(ctx, ctx.stageFrame, ctx.extent.width,
                        ctx.extent.height)) {
      ALOGE("AFME: prePass staging buffer allocation failed");
      prePassOn = false;
      filterOn = false;
    }
  }

  ctx.stats.setLapisState(
      !hudCleanWant ? 0 : (lapisActive ? (lapisTap.depthValid ? 3 : 2) : 1));
  bool lapisHudExtracted = false;
#endif

#ifdef SHARK_HYPEROS_PORT
  if (numGenFrames == 0 && !prePassOn) {
#else
  if (numGenFrames == 0 && !filterOn) {
#endif
    // Nothing to do: the game already fills the panel and no grade is set.
    // The committed tier deliberately survives this path — see
    // afme::Pacer::abortPresent().
    ctx.hasPrevFrame = false;
#ifdef SHARK_HYPEROS_PORT
    ctx.hasPrevLapisScene = false;
    ctx.lapisMatteValid = false;
    ctx.sgsr2PrevActive = false;
    ctx.depthSgsr.resetSgsr2History();
#endif
    ctx.pacer.abortPresent(nowNs);
    ctx.stats.publish(nowNs);
    if ((fc % 300) == 0) {
      // Say WHY. "No headroom" is a conclusion, and the inputs that
      // produced it — the capability estimate and the interval it came
      // from — are the only things that distinguish a genuinely saturated
      // panel from a capability estimate that has run away.
      ALOGI("AFME: no display headroom @ %dHz — passthrough "
            "(cap=%.1ffps interval=%.2fms mult=%d fg=%d)",
            effectiveHz(ctx), ctx.pacer.capabilityFps(), ctx.pacer.intervalMs(),
            mult, (int)fgOn);
    }
    return next_vkQueuePresentKHR(queue, pPresentInfo);
  }

  VkImage swapImg = ctx.swapchainImages[presentIdx];

#ifndef SHARK_HYPEROS_PORT
  const int sgsrMode = afme::config().sgsrMode.load();
#endif
#ifdef SHARK_HYPEROS_PORT
  // [SHARK-PATCH] Phase 16A: Support Luwes Optical Flow (method=2, extrap +
  // true interp) alongside MobFGSR (method=1) and QCOM HW Extrapolate
  // (method=0).
  const int cfgMethod = afme::config().method.load(std::memory_order_relaxed);
  const bool wantLuwes =
      (cfgMethod == afme::Method::kLuwesFlow) ||
      (cfgMethod == afme::Method::kExtrapolate && !ctx.hasQcomExtrapolate);
  const bool useLuwesPre = wantLuwes && ctx.luwesReady;
  const bool luwesInterp =
      useLuwesPre && afme::config().interpolate.load(std::memory_order_relaxed);
  const bool useMobFGSR =
      !wantLuwes && afme::config().wantMotion() && ctx.mobfgsrInitialized;
  const bool interpolation = numGenFrames > 0 && (useMobFGSR || luwesInterp);
#else
  // The motion method interpolates, so it must hold the real frame back until
  // the synthetic one is ready; extrapolation presents the real frame first.
  // Falls back to extrapolation if MobFGSR could not be built for this ctx.
  const bool interpolation =
      numGenFrames > 0 && afme::config().wantMotion() && ctx.mobfgsrInitialized;
#endif
  // Visibility for a silent downgrade: a failed MobFGSR build used to look
  // identical in logcat to interpolation working. One WARN per 300 frames.
  if (afme::config().wantMotion() && !ctx.mobfgsrInitialized &&
      ctx.mobfgsrAttempted && (fc % 300) == 0) {
    ALOGW("AFME: method=motion requested but MobFGSR unavailable for this "
          "swapchain — falling back to extrapolation (see init errors above)");
  }
  // Only generate when generation is on AND a tier was chosen for it.
  const bool generate = ctx.hasPrevFrame && numGenFrames > 0;
#ifdef SHARK_HYPEROS_PORT
  bool luwesRanThisFrame = false;
#endif

  // With any pre-pass (filter, Depth FX, SGSR2) on, the present image is copied
  // into stageFrame and written into currFrame; without it, straight into
  // currFrame.
#ifdef SHARK_HYPEROS_PORT
  const VkImage copyDst =
      prePassOn ? ctx.stageFrame.vkImage : ctx.currFrame.vkImage;
  VkSemaphore copyDoneSem = prePassOn ? VK_NULL_HANDLE : ctx.acquireSem();
#else
  const VkImage copyDst =
      filterOn ? ctx.stageFrame.vkImage : ctx.currFrame.vkImage;
  VkSemaphore copyDoneSem =
      (interpolation || filterOn) ? VK_NULL_HANDLE : ctx.acquireSem();
#endif
  {
    VkCommandBuffer cmd = ctx.acquireCmd();
    if (cmd == VK_NULL_HANDLE)
      cmd = allocCmdBuf(ctx); // fallback
    next_vkResetCommandBuffer(cmd, 0);
    beginCmd(cmd);
    cmdCopyImage(cmd, swapImg, copyDst, ctx.extent.width, ctx.extent.height,
                 VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, true,
                 VK_IMAGE_LAYOUT_UNDEFINED, false);
    // Leave the destination in GENERAL for GLES to read
    cmdBarrier(cmd, copyDst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
               VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT, 0,
               VK_PIPELINE_STAGE_TRANSFER_BIT,
               VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Phase 16B/C: Blit Lapis pre-HUD 3D scene S & Depth D into
    // AHBs
    if (lapisActive) {
      cmdBlitSceneToAHB(cmd, lapisTap, ctx.lapisCurrScene.vkImage,
                        ctx.extent.width, ctx.extent.height);
    }
    if (lapisDepthActive && ctx.depthBlitter.ready()) {
      ctx.depthBlitter.recordBlit(cmd, lapisTap);
    }
#endif
    next_vkEndCommandBuffer(cmd);

    // Wait for game's render to finish (via present semaphores)
    VkSubmitInfo submitInfo = {};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &cmd;
    // Clamp to the fixed stage array: a game presenting with >8 wait
    // semaphores would otherwise exceed waitStages' declared bounds.
    if (pPresentInfo->waitSemaphoreCount > 8) {
      ALOGW("AFME: game presented with %u wait semaphores — clamping to 8",
            pPresentInfo->waitSemaphoreCount);
    }
    submitInfo.waitSemaphoreCount = (pPresentInfo->waitSemaphoreCount > 8)
                                        ? 8
                                        : pPresentInfo->waitSemaphoreCount;
    submitInfo.pWaitSemaphores = pPresentInfo->pWaitSemaphores;
    VkPipelineStageFlags waitStages[8] = {};
#ifdef SHARK_HYPEROS_PORT
    const VkPipelineStageFlags waitMask =
        lapisDepthActive ? (VK_PIPELINE_STAGE_TRANSFER_BIT |
                            VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT)
                         : VK_PIPELINE_STAGE_TRANSFER_BIT;
    for (uint32_t i = 0; i < pPresentInfo->waitSemaphoreCount && i < 8; i++)
      waitStages[i] = waitMask;
#else
    for (uint32_t i = 0; i < pPresentInfo->waitSemaphoreCount && i < 8; i++)
      waitStages[i] = VK_PIPELINE_STAGE_TRANSFER_BIT;
#endif
    submitInfo.pWaitDstStageMask = waitStages;
    if (copyDoneSem != VK_NULL_HANDLE) {
      submitInfo.signalSemaphoreCount = 1;
      submitInfo.pSignalSemaphores = &copyDoneSem;
    }

    // Only CPU-wait copyFence if it was NOT already transferred (reset to
    // unsignaled by vkGetFenceFdKHR SYNC_FD) or waited in the previous frame.
    if (ctx.copyFencePending) {
      next_vkWaitForFences(ctx.device, 1, &ctx.copyFence, VK_TRUE, 16000000ULL);
    }
    next_vkResetFences(ctx.device, 1, &ctx.copyFence);
    next_vkQueueSubmit(queue, 1, &submitInfo, ctx.copyFence);
    ctx.copyFencePending = true;
  }

  VkResult finalResult = VK_SUCCESS;
  bool synthSubmitted = false;
#ifdef SHARK_HYPEROS_PORT
  // [SHARK-PATCH] Track whether Step 1b already exported/waited copyFence on
  // ctx.eglCtx so Step 2b (running on the exact same GLES queue) never
  // double-exports a reset fence.
  bool copyWaitedOnGl = false;
#endif

  // ── Step 1b: Depth FX + SGSR 2 Temporal + Stage A/B grade ────────────
  // stageFrame → currFrame on the private GLES context, then currFrame back
  // into the present image so the REAL frame receives the exact same look
  // as synthetic frames (zero 60Hz strobe).
  VkSemaphore filterDoneSem = VK_NULL_HANDLE;
#ifdef SHARK_HYPEROS_PORT
  if (prePassOn) {
#else
  if (filterOn) {
#endif
    // GLES must not read stageFrame before the copy lands. Same GPU-side
    // wait the generation path uses; CPU fence wait as the fallback.
    int copyFd = -2;
    if (ctx.hasNativeFenceSync && next_vkGetFenceFdKHR) {
      VkFenceGetFdInfoKHR fdInfo = {};
      fdInfo.sType = VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR;
      fdInfo.fence = ctx.copyFence;
      fdInfo.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT;
      if (next_vkGetFenceFdKHR(ctx.device, &fdInfo, &copyFd) == VK_SUCCESS) {
        // SYNC_FD export has transference semantics: copyFence is now
        // unsignaled!
        ctx.copyFencePending = false;
      } else {
        copyFd = -2;
      }
    }
    if (copyFd == -2) {
      next_vkWaitForFences(ctx.device, 1, &ctx.copyFence, VK_TRUE, 16000000ULL);
      ctx.copyFencePending = false;
    }

    EGLDisplay oldDpy = eglGetCurrentDisplay();
    EGLSurface oldRead = eglGetCurrentSurface(EGL_READ);
    EGLSurface oldDraw = eglGetCurrentSurface(EGL_DRAW);
    EGLContext oldCtx = eglGetCurrentContext();
    eglMakeCurrent(ctx.eglDpy, ctx.eglSurf, ctx.eglSurf, ctx.eglCtx);

    if (copyFd >= 0) {
      EGLint syncAttrs[] = {EGL_SYNC_NATIVE_FENCE_FD_ANDROID, copyFd, EGL_NONE};
      EGLSyncKHR copySync = ctx.eglCreateSyncKHR_(
          ctx.eglDpy, EGL_SYNC_NATIVE_FENCE_ANDROID, syncAttrs);
      if (copySync != EGL_NO_SYNC_KHR) {
        ctx.eglWaitSyncKHR_(ctx.eglDpy, copySync, 0);
        ctx.eglDestroySyncKHR_(ctx.eglDpy, copySync);
      } else {
        close(copyFd);
        if (ctx.copyFencePending) {
          next_vkWaitForFences(ctx.device, 1, &ctx.copyFence, VK_TRUE,
                               16000000ULL);
          ctx.copyFencePending = false;
        }
      }
    }
#ifdef SHARK_HYPEROS_PORT
    copyWaitedOnGl = true;

    bool prePassRan = false;
    const bool needFilter = filterOn;
    bool filterReady = false;
    if (needFilter) {
      initFilterGl();
      filterReady = ctx.filter.init(gFilterGl);
      if (!filterReady) {
        filterOn = false;
        stageB = false;
      }
    }

    if ((depthFxNow || sgsr2Now) && !ctx.prePassScratchTex) {
      ctx.prePassScratchTex =
          createGLTex(GL_RGBA8, ctx.extent.width, ctx.extent.height, GL_LINEAR);
    }

    // Motion vectors available from prior frame for SGSR 2 Temporal
    GLuint sgsr2MvTex = 0;
    float sgsr2MvScaleX = 0.0f, sgsr2MvScaleY = 0.0f;
    float sgsr2MvLimX = 1.0f, sgsr2MvLimY = 1.0f;
    if (sgsr2Now) {
      if (ctx.luwesReady && ctx.luwesHasHistory && ctx.luwesAlignedW > 0 &&
          ctx.luwesAlignedH > 0) {
        sgsr2MvTex = ctx.luwesField[kLuwesFinestVk][0];
        sgsr2MvScaleX =
            kLuwesFieldScaleVk / static_cast<float>(ctx.extent.width);
        sgsr2MvScaleY =
            kLuwesFieldScaleVk / static_cast<float>(ctx.extent.height);
        sgsr2MvLimX = static_cast<float>(ctx.extent.width) /
                      static_cast<float>(ctx.luwesAlignedW);
        sgsr2MvLimY = static_cast<float>(ctx.extent.height) /
                      static_cast<float>(ctx.luwesAlignedH);
      } else if (ctx.mobfgsrInitialized && ctx.hasPrevFrame &&
                 ctx.mobWorkW > 0 && ctx.mobWorkH > 0) {
        sgsr2MvTex = ctx.motionVecBlockTex;
        sgsr2MvScaleX = -1.0f / static_cast<float>(ctx.mobWorkW);
        sgsr2MvScaleY = -1.0f / static_cast<float>(ctx.mobWorkH);
        sgsr2MvLimX = 1.0f;
        sgsr2MvLimY = 1.0f;
      }
    }
    const float activeSplitX = filterReady ? fp.splitPos() : -1.0f;

    if (lapisActive && initLapisHudGl(ctx)) {
      lapisVkExtractHud(ctx, ctx.stageFrame.glTex, ctx.lapisCurrScene.glTex);
      lapisHudExtracted = true;

      GLuint curScene = ctx.lapisCurrScene.glTex;
      const GLuint gradedDst = ctx.lapisGradedScene[ctx.lapisGradedCur];
      const GLuint depthGl = lapisDepthActive ? ctx.lapisDepthAHB.glTex : 0;

      if (depthFxNow && depthGl) {
        const GLuint dst =
            (!sgsr2Now && !filterReady) ? gradedDst : ctx.prePassScratchTex;
        if (dst &&
            ctx.depthSgsr.applyDepthFx(
                curScene, depthGl, dst, ctx.extent.width, ctx.extent.height,
                depthFxMode, depthStrength, depthParam, activeSplitX)) {
          curScene = dst;
          prePassRan = true;
        }
      }

      if (sgsr2Now) {
        const GLuint dst = !filterReady ? gradedDst
                                        : ((curScene == ctx.prePassScratchTex)
                                               ? ctx.lapisSynthSceneTex
                                               : ctx.prePassScratchTex);
        if (dst &&
            ctx.depthSgsr.applySgsr2Temporal(
                curScene, dst, ctx.extent.width, ctx.extent.height, sgsr2MvTex,
                sgsr2MvScaleX, sgsr2MvScaleY, sgsr2MvLimX, sgsr2MvLimY, depthGl,
                activeSplitX, !ctx.sgsr2PrevActive)) {
          curScene = dst;
          prePassRan = true;
        }
      }

      if (filterReady) {
        ctx.filter.applyStageA(curScene, gradedDst, ctx.extent.width,
                               ctx.extent.height, fp);
        curScene = gradedDst;
        prePassRan = true;
      }

      if (prePassRan && curScene != gradedDst) {
        glCopyImageSubData(curScene, GL_TEXTURE_2D, 0, 0, 0, 0, gradedDst,
                           GL_TEXTURE_2D, 0, 0, 0, 0, ctx.extent.width,
                           ctx.extent.height, 1);
        curScene = gradedDst;
      }

      if (prePassRan) {
        lapisVkComposeHud(ctx, curScene, ctx.currFrame.glTex);
        if (stageB && filterReady) {
          ctx.filter.applyStageB(ctx.currFrame.glTex, ctx.presentFrame.glTex,
                                 ctx.extent.width, ctx.extent.height, fp,
                                 ctx.frameIdx);
        }
      }
    } else {
      if (lapisActive)
        lapisActive = false;
      GLuint curTex = ctx.stageFrame.glTex;
      if (sgsr2Now) {
        const GLuint dst =
            filterReady ? ctx.prePassScratchTex : ctx.currFrame.glTex;
        if (dst && ctx.depthSgsr.applySgsr2Temporal(
                       curTex, dst, ctx.extent.width, ctx.extent.height,
                       sgsr2MvTex, sgsr2MvScaleX, sgsr2MvScaleY, sgsr2MvLimX,
                       sgsr2MvLimY, 0, activeSplitX, !ctx.sgsr2PrevActive)) {
          curTex = dst;
          prePassRan = true;
        }
      }
      if (filterReady) {
        ctx.filter.applyStageA(curTex, ctx.currFrame.glTex, ctx.extent.width,
                               ctx.extent.height, fp);
        curTex = ctx.currFrame.glTex;
        prePassRan = true;
      }
      if (prePassRan && curTex != ctx.currFrame.glTex) {
        glCopyImageSubData(curTex, GL_TEXTURE_2D, 0, 0, 0, 0,
                           ctx.currFrame.glTex, GL_TEXTURE_2D, 0, 0, 0, 0,
                           ctx.extent.width, ctx.extent.height, 1);
      }
      if (prePassRan && stageB && filterReady) {
        ctx.filter.applyStageB(ctx.currFrame.glTex, ctx.presentFrame.glTex,
                               ctx.extent.width, ctx.extent.height, fp,
                               ctx.frameIdx);
      }
    }

    if (!prePassRan) {
      // Copy untouched stageFrame -> currFrame if all pre-passes
      // declined/failed
      glCopyImageSubData(ctx.stageFrame.glTex, GL_TEXTURE_2D, 0, 0, 0, 0,
                         ctx.currFrame.glTex, GL_TEXTURE_2D, 0, 0, 0, 0,
                         ctx.extent.width, ctx.extent.height, 1);
      prePassOn = false;
    }
#else
    initFilterGl();
    if (ctx.filter.init(gFilterGl)) {
      ctx.filter.applyStageA(ctx.stageFrame.glTex, ctx.currFrame.glTex,
                             ctx.extent.width, ctx.extent.height, fp);
      if (stageB) {
        ctx.filter.applyStageB(ctx.currFrame.glTex, ctx.presentFrame.glTex,
                               ctx.extent.width, ctx.extent.height, fp,
                               ctx.frameIdx);
      }
    } else {
      filterOn = false;
    }
#endif

    // Hand the graded/depth/SGSR2 frame back to Vulkan using a dedicated
    // semaphore from glSyncSemPool so Step 2b never clobbers this in-flight
    // sync_fd payload.
    bool filterSemValid = false;
#ifdef SHARK_HYPEROS_PORT
    const bool writeBackReal = prePassOn;
    VkSemaphore filterSyncSem = ctx.acquireGlSyncSem();
#else
    const bool writeBackReal = filterOn;
    VkSemaphore filterSyncSem = ctx.genDoneSem;
#endif
    if (writeBackReal && ctx.hasNativeFenceSync &&
        filterSyncSem != VK_NULL_HANDLE && next_vkImportSemaphoreFdKHR) {
      EGLSyncKHR fSync = ctx.eglCreateSyncKHR_(
          ctx.eglDpy, EGL_SYNC_NATIVE_FENCE_ANDROID, nullptr);
      if (fSync != EGL_NO_SYNC_KHR) {
        glFlush();
        int fFd = ctx.eglDupNativeFenceFD_(ctx.eglDpy, fSync);
        ctx.eglDestroySyncKHR_(ctx.eglDpy, fSync);
        if (fFd >= 0) {
          VkImportSemaphoreFdInfoKHR imp = {};
          imp.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
          imp.semaphore = filterSyncSem;
          imp.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
          imp.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
          imp.fd = fFd;
          if (next_vkImportSemaphoreFdKHR(ctx.device, &imp) == VK_SUCCESS)
            filterSemValid = true;
          else
            close(fFd);
        }
      }
    }
    if (writeBackReal && !filterSemValid)
      glFinish();

    if (oldCtx != EGL_NO_CONTEXT) {
      eglMakeCurrent(oldDpy, oldDraw, oldRead, oldCtx);
    } else {
      eglMakeCurrent(ctx.eglDpy, EGL_NO_SURFACE, EGL_NO_SURFACE,
                     EGL_NO_CONTEXT);
    }

    if (writeBackReal) {
      // Write the processed frame back into the image the game is presenting.
      filterDoneSem = ctx.acquireSem();
      VkCommandBuffer cmd = ctx.acquireCmd();
      if (cmd == VK_NULL_HANDLE)
        cmd = allocCmdBuf(ctx);
      next_vkResetCommandBuffer(cmd, 0);
      beginCmd(cmd);
      cmdCopyImage(
          cmd, stageB ? ctx.presentFrame.vkImage : ctx.currFrame.vkImage,
          swapImg, ctx.extent.width, ctx.extent.height, VK_IMAGE_LAYOUT_GENERAL,
          false, VK_IMAGE_LAYOUT_UNDEFINED, true);
      next_vkEndCommandBuffer(cmd);

      VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
      VkSubmitInfo si = {};
      si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
      si.commandBufferCount = 1;
      si.pCommandBuffers = &cmd;
      si.waitSemaphoreCount = filterSemValid ? 1u : 0u;
      si.pWaitSemaphores = &filterSyncSem;
      si.pWaitDstStageMask = &waitStage;
      if (filterDoneSem != VK_NULL_HANDLE) {
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &filterDoneSem;
      }
      next_vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
    }
  }

  // Step 2a (extrapolation): REAL frame goes out immediately — the
  // presentation engine waits copyDoneSem, the game thread keeps running.
  if (!interpolation) {
    VkPresentInfoKHR realPresent = {};
    realPresent.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    realPresent.pNext = pPresentInfo->pNext;
    const VkSemaphore realWait =
        (filterDoneSem != VK_NULL_HANDLE) ? filterDoneSem : copyDoneSem;
    realPresent.waitSemaphoreCount = (realWait != VK_NULL_HANDLE) ? 1u : 0u;
    realPresent.pWaitSemaphores = &realWait;
    realPresent.swapchainCount = 1;
    realPresent.pSwapchains = &swapchain;
    realPresent.pImageIndices = &presentIdx;
    realPresent.pResults = pPresentInfo->pResults;
    finalResult = next_vkQueuePresentKHR(queue, &realPresent);

    // Anchor for spacing the synthetic frames that follow.
    ctx.pacer.anchorReal(afme::nowNs());
  }

  // Step 2b: Generate synth frames (both modes)
  if (generate) {
    // GLES must not read currFrame before the swapchain→AHB copy lands.
    // If Step 1b already waited copyFence on ctx.eglCtx, the GLES queue is
    // already ordered behind Step 1 — do NOT re-export a transferred fence!
    int copyFd = -2; // -2 = use CPU fallback, -3 = already waited on GLES queue
#ifdef SHARK_HYPEROS_PORT
    if (copyWaitedOnGl) {
      copyFd = -3;
    }
#endif
    if (copyFd == -2 && ctx.hasNativeFenceSync && next_vkGetFenceFdKHR) {
      VkFenceGetFdInfoKHR fdInfo = {};
      fdInfo.sType = VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR;
      fdInfo.fence = ctx.copyFence;
      fdInfo.handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT;
      if (next_vkGetFenceFdKHR(ctx.device, &fdInfo, &copyFd) == VK_SUCCESS) {
        ctx.copyFencePending = false;
      } else {
        copyFd = -2;
      }
    }
    if (copyFd == -2) {
      next_vkWaitForFences(ctx.device, 1, &ctx.copyFence, VK_TRUE, 16000000ULL);
      ctx.copyFencePending = false;
    }

    // Save EGL state
    EGLDisplay oldDpy = eglGetCurrentDisplay();
    EGLSurface oldRead = eglGetCurrentSurface(EGL_READ);
    EGLSurface oldDraw = eglGetCurrentSurface(EGL_DRAW);
    EGLContext oldCtx = eglGetCurrentContext();

    eglMakeCurrent(ctx.eglDpy, ctx.eglSurf, ctx.eglSurf, ctx.eglCtx);

    // GPU-side wait for the swapchain→AHB copy. fd == -1 means the fence
    // was already signaled at export time — nothing to wait on.
    if (copyFd >= 0) {
      EGLint syncAttrs[] = {EGL_SYNC_NATIVE_FENCE_FD_ANDROID, copyFd, EGL_NONE};
      EGLSyncKHR copySync = ctx.eglCreateSyncKHR_(
          ctx.eglDpy, EGL_SYNC_NATIVE_FENCE_ANDROID, syncAttrs);
      if (copySync != EGL_NO_SYNC_KHR) {
        ctx.eglWaitSyncKHR_(ctx.eglDpy, copySync, 0);
        ctx.eglDestroySyncKHR_(ctx.eglDpy, copySync);
      } else {
        close(copyFd);
        if (ctx.copyFencePending) {
          next_vkWaitForFences(ctx.device, 1, &ctx.copyFence, VK_TRUE,
                               16000000ULL);
          ctx.copyFencePending = false;
        }
      }
    }

    // The method property can flip mid-session (GameSpace writes it while
    // the game runs), but MobFGSR is otherwise only built at swapchain
    // creation — so selecting "motion" on a running game used to silently
    // keep extrapolating. Build it on first use instead. AFME's EGL
    // context is current here, which is what initMobFGSR requires.
    if (afme::config().wantMotion() && !ctx.mobfgsrInitialized &&
        !ctx.mobfgsrAttempted) {
      ctx.mobfgsrAttempted = true;
      ALOGI("AFME: method=motion selected at runtime — building MobFGSR");
      initMobFGSR(ctx);
    }
#ifdef SHARK_HYPEROS_PORT
    if (wantLuwes && !ctx.luwesReady && !ctx.luwesAttempted) {
      ALOGI("AFME-VK: method=luwes selected at runtime — building Luwes "
            "optical flow");
      initLuwesFlowVk(ctx);
    }
    const bool useLuwesNow = wantLuwes && ctx.luwesReady;
    const int luwesMode = (useLuwesNow && interpolation && luwesInterp) ? 1 : 0;
#endif

    // Generation reads the RAW frame pair.
    //
    // This used to sharpen currFrame and hand the sharpened copy to
    // generation as src2 while src1 stayed raw. Sharpening exactly one of
    // the two inputs injects a full-frame high-frequency delta, and QCOM's
    // block matcher scores that delta as MOTION: every synthetic frame was
    // displaced along a bogus global vector, and alternating with untouched
    // real frames the whole image snapped top-left <-> bottom-right once per
    // real frame. Confirmed on onyx/Genshin — persist.sys.sgsr.mode=0 made
    // the artifact vanish completely, and moving the pass here kept the
    // sharpening while removing the artifact.
    //
    // SGSR1 is a presentation sharpener, so it belongs on the generated
    // RESULT: same visual gain, motion estimation left honest.
#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Phase 16B/C: Extract HUD layer + mask when !prePassOn, then
    // feed HUD-less 3D scene pair (lapisGradedScene[2] when prePassOn, or
    // lapisPrev/CurrScene AHBs when !prePassOn) into frame generation!
    if (lapisActive && !lapisHudExtracted) {
      if (initLapisHudGl(ctx)) {
        lapisVkExtractHud(ctx, ctx.currFrame.glTex, ctx.lapisCurrScene.glTex);
        lapisHudExtracted = true;
      } else {
        lapisActive = false;
      }
    }
    const bool useLapisGen = lapisActive && lapisHudExtracted &&
                             ctx.lapisGlReady && ctx.hasPrevLapisScene;
    GLuint srcPrevTex = ctx.prevFrame.glTex;
    GLuint srcCurrTex = ctx.currFrame.glTex;
    if (useLapisGen) {
      if (prePassOn) {
        srcCurrTex = ctx.lapisGradedScene[ctx.lapisGradedCur];
        if (ctx.lapisPrevWasGraded) {
          srcPrevTex = ctx.lapisGradedScene[1 - ctx.lapisGradedCur];
        } else {
          // Single transition frame when prePass just toggled ON: avoid
          // matching raw vs processed
          srcPrevTex = srcCurrTex;
          ctx.luwesHasHistory = false;
        }
      } else {
        srcCurrTex = ctx.lapisCurrScene.glTex;
        if (!ctx.lapisPrevWasGraded) {
          srcPrevTex = ctx.lapisPrevScene.glTex;
        } else {
          srcPrevTex = srcCurrTex;
          ctx.luwesHasHistory = false;
        }
      }
    }
    // Lazy-init SGSR1 if switched ON live during a session
    if (sgsrMode == 1 && !ctx.sgsrInitialized && !ctx.sgsrAttempted) {
      ctx.sgsrAttempted = true;
      if (initSGSR(ctx)) {
        ctx.sharpenedFrame.glTex = createGLTex(GL_RGBA8, ctx.extent.width,
                                               ctx.extent.height, GL_LINEAR);
        ctx.sharpenedFrame.valid = (ctx.sharpenedFrame.glTex != 0);
      }
    }
    // Mode 1 = SGSR1 post-sharpen; Mode 2 = SGSR2 Temporal (already ran in Step
    // 1b!)
    bool sharpen =
        (sgsrMode == 1) && ctx.sgsrInitialized && ctx.sharpenedFrame.glTex;
#else
    GLuint srcPrevTex = ctx.prevFrame.glTex;
    GLuint srcCurrTex = ctx.currFrame.glTex;
    bool sharpen = (sgsrMode == 1 || sgsrMode == 2) && ctx.sgsrInitialized &&
                   ctx.sharpenedFrame.glTex;
#endif

    // Motion estimation / dilation run ONCE per real frame; only the
    // warp is repeated per generated frame (3x/4x no longer pay ME 2-3×)
#ifdef SHARK_HYPEROS_PORT
    if (useLuwesNow) {
      if (!ctx.luwesHasHistory) {
        luwesVkAnalyse(ctx, srcPrevTex, false);
        ctx.luwesCur = 1 - ctx.luwesCur;
        ctx.luwesHasHistory = true;
      }
      luwesVkAnalyse(ctx, srcCurrTex, true);
      luwesRanThisFrame = true;
    } else if (useMobFGSR) {
      applyMobFGSRPrepare(ctx, srcCurrTex);
    }

    // Scratch texture when a post-pass (SGSR1 / Stage B) follows Luwes or HW
    // extrapolate
    if (!useMobFGSR && (stageB || sharpen) && !ctx.genScratchTex) {
      ctx.genScratchTex =
          createGLTex(GL_RGBA8, ctx.extent.width, ctx.extent.height, GL_LINEAR);
      if (!ctx.genScratchTex) {
        stageB = false;
        sharpen = false;
      }
    }
#else
    if (interpolation) {
      applyMobFGSRPrepare(ctx);
    }

    // Interpolation already lands in fgResultTex, so only the extrapolation
    // path needs somewhere to write before a post pass reads it back.
    if (!interpolation && (stageB || sharpen) && !ctx.genScratchTex) {
      ctx.genScratchTex =
          createGLTex(GL_RGBA8, ctx.extent.width, ctx.extent.height, GL_LINEAR);
      if (!ctx.genScratchTex) {
        stageB = false;
        sharpen = false;
      }
    }
#endif

    float userFactor = afme::config().factorOverride.load(); // 0 = auto
    for (int i = 0; i < numGenFrames; i++) {
      // Divide by the ACTUAL number of presents per interval
      // (numGenFrames+1), not the requested multiplier. With the tier
      // clamp reducing generation below mult-1, /mult placed synth
      // frames at the wrong temporal phase (measured: 1 gen at 4x
      // produced factor=0.25 — quarter-phase motion displayed in the
      // half-phase slot, the interpolation was literally half-strength).
      float autoFactor = (float)(i + 1) / (float)(numGenFrames + 1);
      float factor = (userFactor > 0.0f) ? autoFactor * userFactor : autoFactor;

      // ── produce the raw generated frame ──────────────────────────
      GLuint rawTex;
#ifdef SHARK_HYPEROS_PORT
      if (useLuwesNow) {
        rawTex =
            (sharpen || stageB) ? ctx.genScratchTex : ctx.synthFrames[i].glTex;
        // Fused HUD composite when Lapis is active (0 extra passes!)
        luwesVkDraw(ctx, srcCurrTex, srcPrevTex, rawTex, luwesMode, factor,
                    useLapisGen ? ctx.lapisHudLayerTex : 0,
                    useLapisGen ? ctx.lapisHudMaskTex : 0);
      } else if (useMobFGSR) {
        // [SHARK-PATCH] Warp directly into synthFrames[i].glTex when no
        // post-pass follows, eliminating the 27 MB full-res glCopyImageSubData
        // copy.
        const bool needPost = sharpen || stageB;
        if (needPost && !ctx.fgResultTex) {
          ctx.fgResultTex = createGLTex(GL_RGBA8, ctx.extent.width,
                                        ctx.extent.height, GL_LINEAR);
        }
        rawTex = (needPost && ctx.fgResultTex) ? ctx.fgResultTex
                                               : ctx.synthFrames[i].glTex;
        if (useLapisGen) {
          applyMobFGSRWarp(ctx, factor, ctx.lapisSynthSceneTex, srcCurrTex,
                           srcPrevTex);
          lapisVkComposeHud(ctx, ctx.lapisSynthSceneTex, rawTex);
        } else {
          applyMobFGSRWarp(ctx, factor, rawTex, srcCurrTex, srcPrevTex);
        }
      } else if (ctx.hasQcomExtrapolate && ctx.glExtrapolateTex2D) {
        rawTex =
            (sharpen || stageB) ? ctx.genScratchTex : ctx.synthFrames[i].glTex;
        if (useLapisGen) {
          ctx.glExtrapolateTex2D(srcPrevTex, srcCurrTex, ctx.lapisSynthSceneTex,
                                 factor);
          lapisVkComposeHud(ctx, ctx.lapisSynthSceneTex, rawTex);
        } else {
          ctx.glExtrapolateTex2D(srcPrevTex, srcCurrTex, rawTex, factor);
        }
      } else {
        rawTex =
            (sharpen || stageB) ? ctx.genScratchTex : ctx.synthFrames[i].glTex;
        glCopyImageSubData(srcCurrTex, GL_TEXTURE_2D, 0, 0, 0, 0, rawTex,
                           GL_TEXTURE_2D, 0, 0, 0, 0, ctx.extent.width,
                           ctx.extent.height, 1);
      }
#else
      if (interpolation) {
        // ═══ MobFGSR interpolation ═══
        applyMobFGSRWarp(ctx, factor);
        rawTex = ctx.fgResultTex;
      } else {
        // ═══ HW Extrapolation (modes 0-2) ═══
        // A pass cannot read and write one texture, so whenever a post
        // pass follows, the driver writes scratch and the post pass
        // reads it back out into the synth AHB.
        rawTex =
            (sharpen || stageB) ? ctx.genScratchTex : ctx.synthFrames[i].glTex;
        ctx.glExtrapolateTex2D(srcPrevTex, srcCurrTex, rawTex, factor);
      }
#endif

      // ── post chain: sharpen → screen-space effects → synth AHB ────
      // Each step writes the next stage's input; the last one must land
      // in synthFrames[i], which is what gets blitted to the swapchain.
      if (sharpen && stageB) {
        applySGSR1(ctx, rawTex, ctx.sharpenedFrame.glTex, ctx.extent.width,
                   ctx.extent.height);
        ctx.filter.applyStageB(ctx.sharpenedFrame.glTex,
                               ctx.synthFrames[i].glTex, ctx.extent.width,
                               ctx.extent.height, fp,
                               ctx.frameIdx * 8 + (uint64_t)i);
      } else if (sharpen) {
        applySGSR1(ctx, rawTex, ctx.synthFrames[i].glTex, ctx.extent.width,
                   ctx.extent.height);
      } else if (stageB) {
        // Stage B REPLACES the result→AHB copy rather than adding a
        // pass: it has to read rawTex and write the AHB either way.
        ctx.filter.applyStageB(rawTex, ctx.synthFrames[i].glTex,
                               ctx.extent.width, ctx.extent.height, fp,
                               ctx.frameIdx * 8 + (uint64_t)i);
      } else if (interpolation && rawTex != ctx.synthFrames[i].glTex) {
        glCopyImageSubData(rawTex, GL_TEXTURE_2D, 0, 0, 0, 0,
                           ctx.synthFrames[i].glTex, GL_TEXTURE_2D, 0, 0, 0, 0,
                           ctx.extent.width, ctx.extent.height, 1);
      }

      if ((fc % 300) == 0 && i == 0) {
#ifdef SHARK_HYPEROS_PORT
        const char *mLabel =
            useLuwesNow ? (luwesMode == 1 ? "luwes-interp" : "luwes-extrap")
                        : (useMobFGSR ? "motion" : "extrapolate");
        ALOGI("AFME: Gen frame %d/%d factor=%.2f method=%s sgsr=%d "
              "(frame %lu, %dx)",
              i + 1, numGenFrames, factor, mLabel, sgsrMode, (unsigned long)fc,
              mult);
#else
        ALOGI("AFME: Gen frame %d/%d factor=%.2f method=%s sgsr=%d "
              "(frame %lu, %dx)",
              i + 1, numGenFrames, factor,
              interpolation ? "motion" : "extrapolate", sgsrMode,
              (unsigned long)fc, mult);
#endif
      }
    }

    // GLES→Vulkan sync using a fresh semaphore from glSyncSemPool so we never
    // overwrite an in-flight temporary semaphore from Step 1b or an earlier
    // frame.
    bool genSemValid = false;
#ifdef SHARK_HYPEROS_PORT
    VkSemaphore genSyncSem = ctx.acquireGlSyncSem();
#else
    VkSemaphore genSyncSem = ctx.genDoneSem;
#endif
    if (ctx.hasNativeFenceSync && genSyncSem != VK_NULL_HANDLE &&
        next_vkImportSemaphoreFdKHR) {
      EGLSyncKHR genSync = ctx.eglCreateSyncKHR_(
          ctx.eglDpy, EGL_SYNC_NATIVE_FENCE_ANDROID, nullptr);
      if (genSync != EGL_NO_SYNC_KHR) {
        glFlush(); // makes the native fence fd available
        int genFd = ctx.eglDupNativeFenceFD_(ctx.eglDpy, genSync);
        ctx.eglDestroySyncKHR_(ctx.eglDpy, genSync);
        if (genFd >= 0) {
          VkImportSemaphoreFdInfoKHR importInfo = {};
          importInfo.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR;
          importInfo.semaphore = genSyncSem;
          importInfo.flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT;
          importInfo.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
          importInfo.fd = genFd;
          if (next_vkImportSemaphoreFdKHR(ctx.device, &importInfo) ==
              VK_SUCCESS) {
            genSemValid = true; // fd ownership moved to semaphore
          } else {
            close(genFd);
          }
        }
      }
    }
    if (!genSemValid)
      glFinish();

    // Restore EGL context — minimize EGL hold time
    if (oldCtx != EGL_NO_CONTEXT) {
      eglMakeCurrent(oldDpy, oldDraw, oldRead, oldCtx);
    } else {
      eglMakeCurrent(ctx.eglDpy, EGL_NO_SURFACE, EGL_NO_SURFACE,
                     EGL_NO_CONTEXT);
    }

    // Present the synth frames. The LAST copy submit signals drainFence —
    // next frame's drain point.
    //
    // Interpolation mode anchor: the real frame is presented AFTER the
    // synths, so the anchor used by the spacing sleep must be relative to
    // the START of the synth emission — otherwise the anchor stays 0 and
    // the spacing path is silently dead for method=1 (bug D).
    if (interpolation)
      ctx.pacer.anchorReal(afme::nowNs());
    for (int i = 0; i < numGenFrames; i++) {
      VkSemaphore acquireSem = ctx.acquireSem();
      if (acquireSem == VK_NULL_HANDLE) {
        ALOGW("AFME: Semaphore pool exhausted at gen frame %d", i);
        break;
      }

      uint32_t newIdx = 0;
      // 2ms, not 100ms: this runs on the game's render thread, and a
      // starved swapchain used to stall it for a twelfth of a second.
      // A synthetic frame is always worth dropping instead.
      VkResult acqResult =
          next_vkAcquireNextImageKHR(ctx.device, swapchain, 2000000ULL,
                                     acquireSem, VK_NULL_HANDLE, &newIdx);

      if (acqResult != VK_SUCCESS && acqResult != VK_SUBOPTIMAL_KHR) {
        ALOGW("AFME: AcquireNextImage failed: %d", acqResult);
        break;
      }

      VkImage newSwapImg = ctx.swapchainImages[newIdx];
      VkSemaphore copySem = ctx.acquireSem();

      VkCommandBuffer cmd = ctx.acquireCmd();
      if (cmd == VK_NULL_HANDLE)
        cmd = allocCmdBuf(ctx); // fallback
      next_vkResetCommandBuffer(cmd, 0);
      beginCmd(cmd);
      cmdCopyImage(cmd, ctx.synthFrames[i].vkImage, newSwapImg,
                   ctx.extent.width, ctx.extent.height, VK_IMAGE_LAYOUT_GENERAL,
                   false, VK_IMAGE_LAYOUT_UNDEFINED, true);
      next_vkEndCommandBuffer(cmd);

      // The first synth copy also waits the GLES generation fence
      // (imported into genSyncSem); later submits are ordered behind
      // it by same-queue submission order.
      VkSemaphore submitWaits[2] = {acquireSem, genSyncSem};
      VkPipelineStageFlags submitWaitStages[2] = {
          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT};
      VkSubmitInfo submitInfo = {};
      submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
      submitInfo.commandBufferCount = 1;
      submitInfo.pCommandBuffers = &cmd;
      submitInfo.waitSemaphoreCount = (i == 0 && genSemValid) ? 2u : 1u;
      submitInfo.pWaitSemaphores = submitWaits;
      submitInfo.pWaitDstStageMask = submitWaitStages;
      if (copySem != VK_NULL_HANDLE) {
        submitInfo.signalSemaphoreCount = 1;
        submitInfo.pSignalSemaphores = &copySem;
      }

      // Fence on the LAST synth submit = next frame's drain point
      VkFence submitFence =
          (i == numGenFrames - 1) ? ctx.drainFence : VK_NULL_HANDLE;
      next_vkQueueSubmit(queue, 1, &submitInfo, submitFence);
      if (submitFence != VK_NULL_HANDLE)
        synthSubmitted = true;

      VkPresentInfoKHR genPresent = {};
      genPresent.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
      if (copySem != VK_NULL_HANDLE) {
        genPresent.waitSemaphoreCount = 1;
        genPresent.pWaitSemaphores = &copySem;
      }
      genPresent.swapchainCount = 1;
      genPresent.pSwapchains = &swapchain;
      genPresent.pImageIndices = &newIdx;

      // Hold this synthetic frame until its temporal slot inside the
      // game's frame interval. Presenting it now would land it in the
      // vsync immediately after the real frame, which is what makes
      // generation invisible: the real frame gets one vsync of screen
      // time and the synthetic one gets the rest.
      //
      // Scaled by the governor, so if the sleep turns out to cost the
      // game real frames this decays to a no-op on its own.
      ctx.pacer.spaceSynth(i, numGenFrames, !interpolation);

      next_vkQueuePresentKHR(queue, &genPresent);
      ctx.stats.addGen();
    }

    ctx.drainPending = synthSubmitted;
  }

  // Step 2c (interpolation): the REAL frame goes out AFTER the in-between
  // frames — correct temporal order for interpolation, +1 vsync latency.
  if (interpolation) {
    // The real present waits filterDoneSem (when filterOn) or copyDoneSem
    // (when !filterOn) directly on the GPU timeline — never CPU-wait a
    // copyFence whose SYNC_FD payload was already transferred!
    const VkSemaphore realWait =
        (filterDoneSem != VK_NULL_HANDLE) ? filterDoneSem : copyDoneSem;
    if (realWait == VK_NULL_HANDLE && ctx.copyFencePending) {
      next_vkWaitForFences(ctx.device, 1, &ctx.copyFence, VK_TRUE, 16000000ULL);
      ctx.copyFencePending = false;
    }
    // The real frame owns the LAST slot of the interval. Without this hold
    // it goes out immediately behind the final synth, so at 2x half of all
    // presents arrive as a bunched pair.
    ctx.pacer.spaceRealTail(numGenFrames);
    VkPresentInfoKHR realPresent = {};
    realPresent.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    realPresent.pNext = pPresentInfo->pNext;
    realPresent.waitSemaphoreCount = (realWait != VK_NULL_HANDLE) ? 1u : 0u;
    realPresent.pWaitSemaphores = &realWait;
    realPresent.swapchainCount = 1;
    realPresent.pSwapchains = &swapchain;
    realPresent.pImageIndices = &presentIdx;
    realPresent.pResults = pPresentInfo->pResults;
    finalResult = next_vkQueuePresentKHR(queue, &realPresent);
  }

  // Step 3: Rotate prev ↔ curr (and MobFGSR / Luwes buffers if active)
  std::swap(ctx.prevFrame, ctx.currFrame);
  if (ctx.mobfgsrInitialized) {
    swapMobFGSRBuffers(ctx);
  }
#ifdef SHARK_HYPEROS_PORT
  if (luwesRanThisFrame) {
    ctx.luwesCur = 1 - ctx.luwesCur;
  } else if (ctx.luwesReady) {
    ctx.luwesHasHistory = false;
  }
  if (lapisActive && ctx.lapisCurrScene.valid && ctx.lapisPrevScene.valid) {
    std::swap(ctx.lapisPrevScene, ctx.lapisCurrScene);
    ctx.hasPrevLapisScene = true;
    ctx.lapisPrevWasGraded = prePassOn;
    if (prePassOn) {
      ctx.lapisGradedCur = 1 - ctx.lapisGradedCur;
    }
  } else {
    ctx.hasPrevLapisScene = false;
    ctx.lapisMatteValid = false;
    ctx.lapisPrevWasGraded = false;
  }
  ctx.sgsr2PrevActive = sgsr2Now && prePassOn;
  ctx.depthFxPrevActive = depthFxNow && prePassOn;
  if (!ctx.sgsr2PrevActive) {
    ctx.depthSgsr.resetSgsr2History();
  }
#endif
  ctx.hasPrevFrame = true;
  ctx.frameIdx++;

  if ((fc % 300) == 0) {
    ALOGI("AFME: Frame %lu — %dx active (%d gen/frame), gen=%lu total, "
          "hz=%d paceable=%d spacingScale=%.2f cap=%.1ffps interval=%.2fms",
          (unsigned long)fc, mult, numGenFrames, (unsigned long)ctx.frameIdx,
          effectiveHz(ctx), (int)tier.paceable, ctx.pacer.spacingScale(),
          ctx.pacer.capabilityFps(), ctx.pacer.intervalMs());
  }

  // ── FPS stats ────────────────────────────────────────────────────
  // Published as a log line because property_set() from a game process can
  // never work: platform sepolicy carries `neverallow all_untrusted_apps
  // property_type:property_service set`. GameSpace (system_app, READ_LOGS)
  // parses "AFME-STATS" out of logcat for the overlay.
  ctx.stats.publish(afme::nowNs());

  // Pace the game to exactly (numGen+1) vsync slots so total presents fill
  // every slot: 120Hz / 3 = a locked 40fps base, a steady 120 total. Prefer
  // the measured vsync period; fall back to inverting the staged prop.
  const int effHz = effectiveHz(ctx);
  const int measHz = (ctx.refreshCycleNs >= 2000000 && ctx.refreshCycleNs <= 100000000)
                         ? (int)(1000000000.0 / (double)ctx.refreshCycleNs + 0.5)
                         : 0;
  const int64_t vsyncNs =
      (measHz > 0 && effHz == measHz)
          ? (int64_t)ctx.refreshCycleNs
          : 1000000000LL / (int64_t)(effHz > 0 ? effHz : 120);
  ctx.pacer.endPresent(afme::nowNs(), numGenFrames, tier.paceable, vsyncNs);
#ifdef SHARK_HYPEROS_PORT
  shark::safety::onPresent();
#endif

  return finalResult;
}

} // anonymous namespace

// ─── GetProcAddr dispatchers ────────────────────────────────────────────────

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
layer_vkGetInstanceProcAddr(VkInstance instance, const char *pName);
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
layer_vkGetDeviceProcAddr(VkDevice device, const char *pName);

static const std::unordered_map<std::string, PFN_vkVoidFunction>
    kLayerFunctions = {
        {"vkCreateInstance",
         reinterpret_cast<PFN_vkVoidFunction>(&layer_vkCreateInstance)},
        {"vkDestroyInstance",
         reinterpret_cast<PFN_vkVoidFunction>(&layer_vkDestroyInstance)},
        {"vkCreateDevice",
         reinterpret_cast<PFN_vkVoidFunction>(&layer_vkCreateDevice)},
        {"vkDestroyDevice",
         reinterpret_cast<PFN_vkVoidFunction>(&layer_vkDestroyDevice)},
        {"vkGetInstanceProcAddr",
         reinterpret_cast<PFN_vkVoidFunction>(&layer_vkGetInstanceProcAddr)},
        {"vkGetDeviceProcAddr",
         reinterpret_cast<PFN_vkVoidFunction>(&layer_vkGetDeviceProcAddr)},
    };

static const std::unordered_map<std::string, PFN_vkVoidFunction> kDeviceHooks =
    {
        {"vkQueuePresentKHR",
         reinterpret_cast<PFN_vkVoidFunction>(&layer_vkQueuePresentKHR)},
        {"vkCreateSwapchainKHR",
         reinterpret_cast<PFN_vkVoidFunction>(&layer_vkCreateSwapchainKHR)},
        {"vkDestroySwapchainKHR",
         reinterpret_cast<PFN_vkVoidFunction>(&layer_vkDestroySwapchainKHR)},
        {"vkDestroyDevice",
         reinterpret_cast<PFN_vkVoidFunction>(&layer_vkDestroyDevice)},
        // Claimed unconditionally: the dispatch table is built once at device
        // creation, and AF is switched live, per game, long after that.
        {"vkCreateSampler",
         reinterpret_cast<PFN_vkVoidFunction>(&layer_vkCreateSampler)},
    };

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
layer_vkGetInstanceProcAddr(VkInstance instance, const char *pName) {
  if (!pName)
    return nullptr;

  auto it = kLayerFunctions.find(pName);
  if (it != kLayerFunctions.end())
    return it->second;

#ifdef SHARK_HYPEROS_PORT
  // [SHARK-PATCH] Only expose device hooks when current process matches
  // persist.sys.afme.app
  if (afme::isProcessArmed()) {
    auto hit = kDeviceHooks.find(pName);
    if (hit != kDeviceHooks.end())
      return hit->second;
    if (PFN_vkVoidFunction lfn =
            shark::lapis_vk::getDeviceProcAddr(VK_NULL_HANDLE, pName)) {
      return lfn;
    }
  }
#else
  auto hit = kDeviceHooks.find(pName);
  if (hit != kDeviceHooks.end())
    return hit->second;
#endif

  if (strcmp(pName, "vkEnumerateInstanceLayerProperties") == 0)
    return reinterpret_cast<PFN_vkVoidFunction>(
        &vkEnumerateInstanceLayerProperties);
  if (strcmp(pName, "vkEnumerateInstanceExtensionProperties") == 0)
    return reinterpret_cast<PFN_vkVoidFunction>(
        &vkEnumerateInstanceExtensionProperties);

  if (next_vkGetInstanceProcAddr)
    return next_vkGetInstanceProcAddr(instance, pName);
  return nullptr;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
layer_vkGetDeviceProcAddr(VkDevice device, const char *pName) {
  if (!pName)
    return nullptr;

  auto it = kLayerFunctions.find(pName);
  if (it != kLayerFunctions.end())
    return it->second;

#ifdef SHARK_HYPEROS_PORT
  // [SHARK-PATCH] Non-armed processes get direct driver function pointers (0 ns
  // overhead)
  if (afme::isProcessArmed()) {
    auto hit = kDeviceHooks.find(pName);
    if (hit != kDeviceHooks.end())
      return hit->second;
    if (PFN_vkVoidFunction lfn =
            shark::lapis_vk::getDeviceProcAddr(device, pName)) {
      return lfn;
    }
  }
#else
  auto hit = kDeviceHooks.find(pName);
  if (hit != kDeviceHooks.end())
    return hit->second;
#endif

  if (next_vkGetDeviceProcAddr)
    return next_vkGetDeviceProcAddr(device, pName);
  return nullptr;
}

// ─── Exported layer enumeration ─────────────────────────────────────────────

extern "C" {

__attribute__((visibility("default"))) VKAPI_ATTR VkResult VKAPI_CALL
vkEnumerateInstanceLayerProperties(uint32_t *pPropertyCount,
                                   VkLayerProperties *pProperties) {
  if (!pProperties) {
    *pPropertyCount = 1;
    return VK_SUCCESS;
  }
  if (*pPropertyCount < 1)
    return VK_INCOMPLETE;
  *pPropertyCount = 1;
  memset(pProperties, 0, sizeof(VkLayerProperties));
  strncpy(pProperties->layerName, kLayerName,
          sizeof(pProperties->layerName) - 1);
  strncpy(pProperties->description, kLayerDescription,
          sizeof(pProperties->description) - 1);
  pProperties->specVersion = kLayerSpecVersion;
  pProperties->implementationVersion = kLayerImplVersion;
  return VK_SUCCESS;
}

__attribute__((visibility("default"))) VKAPI_ATTR VkResult VKAPI_CALL
vkEnumerateInstanceExtensionProperties(const char *pLayerName,
                                       uint32_t *pPropertyCount,
                                       VkExtensionProperties *) {
  if (pLayerName && strcmp(pLayerName, kLayerName) == 0) {
    *pPropertyCount = 0;
    return VK_SUCCESS;
  }
  return VK_ERROR_LAYER_NOT_PRESENT;
}

__attribute__((visibility("default"))) VKAPI_ATTR VkResult VKAPI_CALL
vkEnumerateDeviceLayerProperties(VkPhysicalDevice, uint32_t *pPropertyCount,
                                 VkLayerProperties *pProperties) {
  return vkEnumerateInstanceLayerProperties(pPropertyCount, pProperties);
}

__attribute__((visibility("default"))) VKAPI_ATTR VkResult VKAPI_CALL
vkEnumerateDeviceExtensionProperties(VkPhysicalDevice, const char *pLayerName,
                                     uint32_t *pPropertyCount,
                                     VkExtensionProperties *) {
  if (pLayerName && strcmp(pLayerName, kLayerName) == 0) {
    *pPropertyCount = 0;
    return VK_SUCCESS;
  }
  return VK_ERROR_LAYER_NOT_PRESENT;
}

__attribute__((visibility("default"))) VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
VK_LAYER_AFME_frame_genGetInstanceProcAddr(VkInstance instance,
                                           const char *pName) {
  return layer_vkGetInstanceProcAddr(instance, pName);
}

__attribute__((visibility("default"))) VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
VK_LAYER_AFME_frame_genGetDeviceProcAddr(VkDevice device, const char *pName) {
  return layer_vkGetDeviceProcAddr(device, pName);
}

__attribute__((visibility("default"))) VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetInstanceProcAddr(VkInstance instance, const char *pName) {
  return layer_vkGetInstanceProcAddr(instance, pName);
}

__attribute__((visibility("default"))) VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vkGetDeviceProcAddr(VkDevice device, const char *pName) {
  return layer_vkGetDeviceProcAddr(device, pName);
}

} // extern "C"
