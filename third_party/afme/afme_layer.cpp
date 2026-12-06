/*
 * Copyright (C) 2025-2026 IRedDragonICY
 * SPDX-License-Identifier: Apache-2.0
 *
 * AFME (Adreno Frame Motion Engine) — EGL Layer for GPU Frame Generation
 *
 * Architecture:
 * ┌──────────┐     ┌───────────┐     ┌──────────┐     ┌─────────┐
 * │  Game    │────>│ AFME Layer│────>│ Adreno   │────>│ Display │
 * │ (60fps)  │     │ eglSwap   │     │ GPU      │     │ (120fps)│
 * └──────────┘     │ intercept │     │ AFME HW  │     └─────────┘
 *                  └───────────┘     └──────────┘
 *
 * Two frame-generation methods, selected by persist.sys.afme.method:
 *
 *   method=0  EXTRAPOLATE — glExtrapolateTex2DQCOM(prev, curr, out, factor).
 *             The driver's black-box frame extrapolator. One call, lowest CPU
 *             cost, no shaders. Quality is whatever the firmware does.
 *
 *   method=1  MOTION — glTexEstimateMotionQCOM(prevLuma, currLuma, blockMV)
 *             followed by our own warp shader. The HW motion estimator gives a
 *             block-granularity motion field; we forward-project `curr` along
 *             it. Costs two extra full-screen passes but the motion field is
 *             inspectable, so we can clamp wild vectors and refuse to warp
 *             disoccluded regions — which the black-box path cannot do.
 *
 * Both methods keep the same presentation ORDER: the real frame goes out first,
 * then the synthetic one. Neither delays the real frame, so neither adds input
 * latency. (True interpolation — holding frame N to blend it with N+1 — would;
 * that is the Vulkan layer's MobFGSR path, which has the frame budget for it.)
 *
 * Flow per frame:
 * 1. Game renders frame N to default FBO
 * 2. AFME layer intercepts eglSwapBuffers
 * 3. Blit default FBO → currTex
 * 4. If a previous frame exists:
 *    a. Present the REAL frame N via the real eglSwapBuffers (low latency)
 *    b. Synthesize: extrapolate, or estimate-motion + warp
 *    c. Blit the synthetic frame to the default FBO and present it
 * 5. Save current as previous
 *
 * Control:
 *   persist.sys.afme.enable     = 1/0       enable/disable
 *   persist.sys.afme.multiplier = 2/3/4     frame multiplier
 *   persist.sys.afme.method     = 0/1       0=extrapolate, 1=motion estimation
 *   persist.sys.afme.factor     = float     phase override (0/empty = auto)
 *   persist.sys.afme.display_hz = int       panel rate, for the headroom clamp
 *   persist.sys.afme.af         = 0/2/4/8/16  anisotropic filtering override
 */

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <GLES3/gl3ext.h>
#include <GLES2/gl2ext.h>   // GL_MOTION_ESTIMATION_SEARCH_BLOCK_{X,Y}_QCOM

#include <string>
#include <unordered_map>
#include <mutex>
#include <atomic>
#include <cstring>
#include <cstdlib>
#include <ctime>
#include <cmath>
#include <utility>

#include <android/log.h>
#include <cutils/properties.h>
#ifdef SHARK_HYPEROS_PORT
// [SHARK-PATCH] Phase 14 (v0.5): prctl hygiene, NDK ANativeWindow timing/unthrottle,
// and embedded Luwes GLES 3.2 compute optical-flow shaders (IRedDragonICY).
#include <GLES3/gl32.h>
#include <sys/prctl.h>
#include <unistd.h>
#include "shark_window_timing.h"
#include "shark_luwes_shaders.h"
#include "shark_safety.h"
#endif

#include "afme_core.h"
#include "afme_filter.h"

// ─── Android EGL Layer types (not in standard EGL headers) ──────────────────
// Defined by Android's GLES layer loading system.
// See: frameworks/native/opengl/libs/EGL/GLES_layers.md
typedef void* EGLFuncPointer;
typedef void* (*PFNEGLGETNEXTLAYERPROCADDRESSPROC)(void*, const char*);

#define ALOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define ALOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define ALOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)
#define ALOGD(...) __android_log_print(ANDROID_LOG_DEBUG, LOG_TAG, __VA_ARGS__)

// Older gl2ext.h revisions predate QCOM_motion_estimation. The values are
// stable ABI (see external/angle/include/GLES2/gl2ext.h).
#ifndef GL_MOTION_ESTIMATION_SEARCH_BLOCK_X_QCOM
#define GL_MOTION_ESTIMATION_SEARCH_BLOCK_X_QCOM 0x8C90
#endif
#ifndef GL_MOTION_ESTIMATION_SEARCH_BLOCK_Y_QCOM
#define GL_MOTION_ESTIMATION_SEARCH_BLOCK_Y_QCOM 0x8C91
#endif

// ─── GL function pointer typedefs (resolved at runtime via eglGetProcAddress) ─
// GLES 3.0 functions — NOT available at link time for vendor EGL layers
typedef void (*PFNGLGENFRAMEBUFFERSPROC)(GLsizei, GLuint*);
typedef void (*PFNGLDELETEFRAMEBUFFERSPROC)(GLsizei, const GLuint*);
typedef void (*PFNGLBINDFRAMEBUFFERPROC)(GLenum, GLuint);
typedef void (*PFNGLFRAMEBUFFERTEXTURE2DPROC)(GLenum, GLenum, GLenum, GLuint, GLint);
typedef void (*PFNGLBLITFRAMEBUFFERPROC)(GLint, GLint, GLint, GLint,
                                          GLint, GLint, GLint, GLint,
                                          GLbitfield, GLenum);
typedef GLenum (*PFNGLCHECKFRAMEBUFFERSTATUSPROC)(GLenum);
typedef void (*PFNGLGENTEXTURESPROC)(GLsizei, GLuint*);
typedef void (*PFNGLDELETETEXTURESPROC)(GLsizei, const GLuint*);
typedef void (*PFNGLBINDTEXTUREPROC)(GLenum, GLuint);
typedef void (*PFNGLTEXIMAGE2DPROC_)(GLenum, GLint, GLint, GLsizei, GLsizei,
                                      GLint, GLenum, GLenum, const void*);
typedef void (*PFNGLTEXSTORAGE2DPROC_)(GLenum, GLsizei, GLenum, GLsizei, GLsizei);
typedef void (*PFNGLTEXPARAMETERIPROC_)(GLenum, GLenum, GLint);
typedef void (*PFNGLTEXPARAMETERFPROC_)(GLenum, GLenum, GLfloat);
typedef void (*PFNGLSAMPLERPARAMETERIPROC_)(GLuint, GLenum, GLint);
typedef void (*PFNGLSAMPLERPARAMETERFPROC_)(GLuint, GLenum, GLfloat);
typedef const GLubyte* (*PFNGLGETSTRINGPROC_)(GLenum);
typedef void (*PFNGLACTIVETEXTUREPROC_)(GLenum);
typedef void (*PFNGLGENERATEMIPMAPPROC_)(GLenum);
typedef void (*PFNGLFINISHPROC)(void);
typedef void (*PFNGLFLUSHPROC)(void);
typedef void (*PFNGLGETINTEGERVPROC_)(GLenum, GLint*);
typedef void (*PFNGLGETBOOLEANVPROC_)(GLenum, GLboolean*);
typedef GLboolean (*PFNGLISENABLEDPROC_)(GLenum);
typedef void (*PFNGLENABLEPROC_)(GLenum);
typedef void (*PFNGLDISABLEPROC_)(GLenum);
typedef void (*PFNGLVIEWPORTPROC_)(GLint, GLint, GLsizei, GLsizei);
typedef void (*PFNGLCOLORMASKPROC_)(GLboolean, GLboolean, GLboolean, GLboolean);
typedef void (*PFNGLDEPTHMASKPROC_)(GLboolean);
typedef void (*PFNGLDRAWARRAYSPROC_)(GLenum, GLint, GLsizei);
typedef GLenum (*PFNGLGETERRORPROC_)(void);

// Shader / program objects (for the motion-estimation warp)
typedef GLuint (*PFNGLCREATESHADERPROC_)(GLenum);
typedef void (*PFNGLSHADERSOURCEPROC_)(GLuint, GLsizei, const GLchar* const*, const GLint*);
typedef void (*PFNGLCOMPILESHADERPROC_)(GLuint);
typedef void (*PFNGLGETSHADERIVPROC_)(GLuint, GLenum, GLint*);
typedef void (*PFNGLGETSHADERINFOLOGPROC_)(GLuint, GLsizei, GLsizei*, GLchar*);
typedef void (*PFNGLDELETESHADERPROC_)(GLuint);
typedef GLuint (*PFNGLCREATEPROGRAMPROC_)(void);
typedef void (*PFNGLATTACHSHADERPROC_)(GLuint, GLuint);
typedef void (*PFNGLLINKPROGRAMPROC_)(GLuint);
typedef void (*PFNGLGETPROGRAMIVPROC_)(GLuint, GLenum, GLint*);
typedef void (*PFNGLGETPROGRAMINFOLOGPROC_)(GLuint, GLsizei, GLsizei*, GLchar*);
typedef void (*PFNGLDELETEPROGRAMPROC_)(GLuint);
typedef void (*PFNGLUSEPROGRAMPROC_)(GLuint);
typedef GLint (*PFNGLGETUNIFORMLOCATIONPROC_)(GLuint, const GLchar*);
typedef void (*PFNGLUNIFORM1IPROC_)(GLint, GLint);
typedef void (*PFNGLUNIFORM1FPROC_)(GLint, GLfloat);
typedef void (*PFNGLUNIFORM2FPROC_)(GLint, GLfloat, GLfloat);
typedef void (*PFNGLUNIFORM4FPROC_)(GLint, GLfloat, GLfloat, GLfloat, GLfloat);
typedef void (*PFNGLGENVERTEXARRAYSPROC_)(GLsizei, GLuint*);
typedef void (*PFNGLBINDVERTEXARRAYPROC_)(GLuint);
typedef void (*PFNGLDELETEVERTEXARRAYSPROC_)(GLsizei, const GLuint*);

// QCOM extensions
typedef void (*PFNGLEXTRAPOLATETEX2DQCOMPROC)(GLuint, GLuint, GLuint, GLfloat);
typedef void (*PFNGLTEXESTIMATEMOTIONQCOMPROC)(GLuint, GLuint, GLuint);
typedef void (*PFNGLSHADINGRATEQCOMPROC)(GLenum);

// GL_QCOM_shading_rate — ABI values match external/angle include/GLES2/gl2ext.h
// (not guaranteed to exist in vendor GLES headers).
#ifndef GL_SHADING_RATE_1X1_PIXELS_QCOM
#define GL_SHADING_RATE_1X1_PIXELS_QCOM 0x96A6
#endif
#ifndef GL_SHADING_RATE_2X1_PIXELS_QCOM
#define GL_SHADING_RATE_2X1_PIXELS_QCOM 0x96A8
#endif
#ifndef GL_SHADING_RATE_2X2_PIXELS_QCOM
#define GL_SHADING_RATE_2X2_PIXELS_QCOM 0x96A9
#endif
#ifndef GL_SHADING_RATE_4X4_PIXELS_QCOM
#define GL_SHADING_RATE_4X4_PIXELS_QCOM 0x96AE
#endif
#ifdef SHARK_HYPEROS_PORT
// [SHARK-PATCH] Phase 14 (v0.5) GLES 3.2 + QCOM LOD bias + EGL sync typedefs
#ifndef GL_TEXTURE_LOD_BIAS_QCOM
#define GL_TEXTURE_LOD_BIAS_QCOM 0x8C96
#endif
#ifndef GL_COLOR
#define GL_COLOR 0x1800
#endif
#ifndef GL_COMPUTE_SHADER
#define GL_COMPUTE_SHADER 0x91B9
#endif
#ifndef GL_WRITE_ONLY
#define GL_WRITE_ONLY 0x88B9
#endif
#ifndef GL_TEXTURE_FETCH_BARRIER_BIT
#define GL_TEXTURE_FETCH_BARRIER_BIT 0x00000008
#endif
#ifndef GL_SHADER_IMAGE_ACCESS_BARRIER_BIT
#define GL_SHADER_IMAGE_ACCESS_BARRIER_BIT 0x00000020
#endif
typedef void (*PFNGLINVALIDATEFRAMEBUFFERPROC_)(GLenum, GLsizei, const GLenum*);
typedef void (*PFNGLDISPATCHCOMPUTEPROC_)(GLuint, GLuint, GLuint);
typedef void (*PFNGLBINDIMAGETEXTUREPROC_)(GLuint, GLuint, GLint, GLboolean, GLint, GLenum, GLenum);
typedef void (*PFNGLMEMORYBARRIERPROC_)(GLbitfield);
typedef void (*PFNGLUNIFORM4FVPROC_)(GLint, GLsizei, const GLfloat*);
typedef void (*PFNGLTEXPARAMETERIVPROC_)(GLenum, GLenum, const GLint*);
typedef void (*PFNGLTEXPARAMETERFVPROC_)(GLenum, GLenum, const GLfloat*);
typedef void (*PFNGLSAMPLERPARAMETERIVPROC_)(GLuint, GLenum, const GLint*);
typedef void (*PFNGLSAMPLERPARAMETERFVPROC_)(GLuint, GLenum, const GLfloat*);
// [SHARK-PATCH] Phase 16A: 3D LUT texture upload entrypoint
typedef void (*PFNGLTEXIMAGE3DPROC_)(GLenum, GLint, GLint, GLsizei, GLsizei, GLsizei,
                                     GLint, GLenum, GLenum, const void*);
#endif

// EGL_ANDROID_presentation_time: stamp a buffer's latch time
typedef EGLBoolean (*PFNEGLPRESENTATIONTIMEANDROIDPROC)(EGLDisplay, EGLSurface, EGLnsecsANDROID);

// ─── Layer state ────────────────────────────────────────────────────────────
namespace {

// Resolved GL function pointers
struct GLFuncs {
    PFNGLGENFRAMEBUFFERSPROC     GenFramebuffers = nullptr;
    PFNGLDELETEFRAMEBUFFERSPROC  DeleteFramebuffers = nullptr;
    PFNGLBINDFRAMEBUFFERPROC     BindFramebuffer = nullptr;
    PFNGLFRAMEBUFFERTEXTURE2DPROC FramebufferTexture2D = nullptr;
    PFNGLBLITFRAMEBUFFERPROC     BlitFramebuffer = nullptr;
    PFNGLCHECKFRAMEBUFFERSTATUSPROC CheckFramebufferStatus = nullptr;
    PFNGLGENTEXTURESPROC         GenTextures = nullptr;
    PFNGLDELETETEXTURESPROC      DeleteTextures = nullptr;
    PFNGLBINDTEXTUREPROC         BindTexture = nullptr;
    PFNGLTEXIMAGE2DPROC_         TexImage2D = nullptr;
    PFNGLTEXSTORAGE2DPROC_       TexStorage2D = nullptr;
#ifdef SHARK_HYPEROS_PORT
    PFNGLTEXIMAGE3DPROC_         TexImage3D = nullptr;
#endif
    PFNGLTEXPARAMETERIPROC_      TexParameteri = nullptr;
    PFNGLTEXPARAMETERFPROC_      TexParameterf = nullptr;
    PFNGLSAMPLERPARAMETERIPROC_  SamplerParameteri = nullptr;
    PFNGLSAMPLERPARAMETERFPROC_  SamplerParameterf = nullptr;
    PFNGLGETSTRINGPROC_          GetString = nullptr;
    PFNGLACTIVETEXTUREPROC_      ActiveTexture = nullptr;
    PFNGLGENERATEMIPMAPPROC_     GenerateMipmap = nullptr;
    PFNGLFINISHPROC              Finish = nullptr;
    PFNGLFLUSHPROC               Flush = nullptr;
    PFNGLGETINTEGERVPROC_        GetIntegerv = nullptr;
    PFNGLGETBOOLEANVPROC_        GetBooleanv = nullptr;
    PFNGLISENABLEDPROC_          IsEnabled = nullptr;
    PFNGLENABLEPROC_             Enable = nullptr;
    PFNGLDISABLEPROC_            Disable = nullptr;
    PFNGLVIEWPORTPROC_           Viewport = nullptr;
    PFNGLCOLORMASKPROC_          ColorMask = nullptr;
    PFNGLDEPTHMASKPROC_          DepthMask = nullptr;
    PFNGLDRAWARRAYSPROC_         DrawArrays = nullptr;
    PFNGLGETERRORPROC_           GetError = nullptr;

    PFNGLCREATESHADERPROC_       CreateShader = nullptr;
    PFNGLSHADERSOURCEPROC_       ShaderSource = nullptr;
    PFNGLCOMPILESHADERPROC_      CompileShader = nullptr;
    PFNGLGETSHADERIVPROC_        GetShaderiv = nullptr;
    PFNGLGETSHADERINFOLOGPROC_   GetShaderInfoLog = nullptr;
    PFNGLDELETESHADERPROC_       DeleteShader = nullptr;
    PFNGLCREATEPROGRAMPROC_      CreateProgram = nullptr;
    PFNGLATTACHSHADERPROC_       AttachShader = nullptr;
    PFNGLLINKPROGRAMPROC_        LinkProgram = nullptr;
    PFNGLGETPROGRAMIVPROC_       GetProgramiv = nullptr;
    PFNGLGETPROGRAMINFOLOGPROC_  GetProgramInfoLog = nullptr;
    PFNGLDELETEPROGRAMPROC_      DeleteProgram = nullptr;
    PFNGLUSEPROGRAMPROC_         UseProgram = nullptr;
    PFNGLGETUNIFORMLOCATIONPROC_ GetUniformLocation = nullptr;
    PFNGLUNIFORM1IPROC_          Uniform1i = nullptr;
    PFNGLUNIFORM1FPROC_          Uniform1f = nullptr;
    PFNGLUNIFORM2FPROC_          Uniform2f = nullptr;
    PFNGLUNIFORM4FPROC_          Uniform4f = nullptr;
    PFNGLGENVERTEXARRAYSPROC_    GenVertexArrays = nullptr;
    PFNGLBINDVERTEXARRAYPROC_    BindVertexArray = nullptr;
    PFNGLDELETEVERTEXARRAYSPROC_ DeleteVertexArrays = nullptr;

    PFNGLEXTRAPOLATETEX2DQCOMPROC ExtrapolateTex2D = nullptr;
    PFNGLTEXESTIMATEMOTIONQCOMPROC EstimateMotion = nullptr;
    PFNGLSHADINGRATEQCOMPROC ShadingRate = nullptr;
    PFNEGLPRESENTATIONTIMEANDROIDPROC PresentationTime = nullptr;
#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Phase 14 (v0.5): GLES 3.2 compute + GMEM invalidate + EGL GPU fence sync
    PFNGLINVALIDATEFRAMEBUFFERPROC_ InvalidateFramebuffer = nullptr;
    PFNGLDISPATCHCOMPUTEPROC_       DispatchCompute = nullptr;
    PFNGLBINDIMAGETEXTUREPROC_      BindImageTexture = nullptr;
    PFNGLMEMORYBARRIERPROC_         MemoryBarrier = nullptr;
    PFNGLUNIFORM4FVPROC_            Uniform4fv = nullptr;
    PFNEGLCREATESYNCKHRPROC         CreateSyncKHR = nullptr;
    PFNEGLDESTROYSYNCKHRPROC        DestroySyncKHR = nullptr;
    PFNEGLWAITSYNCKHRPROC           WaitSyncKHR = nullptr;
    bool hasQcomLodBias = false;
    bool hasCompute = false;
#endif
    bool resolved = false;
};

GLFuncs sGL;

// EGL layer function map
std::unordered_map<std::string, EGLFuncPointer> sFuncMap;
std::mutex sMapMutex;

// Layer initialization state
void* sLayerId = nullptr;
PFNEGLGETNEXTLAYERPROCADDRESSPROC sGetNextLayerProcAddress = nullptr;

// ─── Shaders for the motion-estimation warp ─────────────────────────────────
//
// Both passes are full-screen draws with no vertex buffer: the vertex shader
// synthesizes a covering triangle from gl_VertexID, so we never touch the
// game's array buffers or attribute state.

static const char* kFullscreenVertSrc = R"(#version 300 es
out vec2 vUV;
void main() {
    // ids 0,1,2 → (-1,-1), (3,-1), (-1,3): one triangle covering the viewport
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0,
                  (gl_VertexID == 2) ? 3.0 : -1.0);
    vUV = (p + 1.0) * 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
})";

// RGB → luminance (R8). glTexEstimateMotionQCOM takes single-channel inputs.
static const char* kLumaFragSrc = R"(#version 300 es
precision mediump float;
uniform mediump sampler2D uSrc;
in vec2 vUV;
out vec4 outColor;
void main() {
    vec3 c = texture(uSrc, vUV).rgb;
    outColor = vec4(0.299 * c.r + 0.587 * c.g + 0.114 * c.b, 0.0, 0.0, 1.0);
})";

// Forward-project `curr` along the estimated motion field.
//
// The HW motion estimator gives, per block, mv = pos_curr - pos_prev in PIXELS,
// indexed at the CURRENT position (same convention the Vulkan layer's MobFGSR
// reproject/warp shaders assume). Content presently at p is therefore heading
// for p + mv per frame interval, so the pixel that will occupy p at time
// curr+factor is currently at p - mv*factor: a backward fetch with a scaled MV.
//
// uMV is sampled with LINEAR filtering, which bilinearly upsamples the
// block-resolution field to per-pixel for free — no separate upsample pass.
static const char* kWarpFragSrc = R"(#version 300 es
precision highp float;
uniform mediump sampler2D uCurr;  // current color, values in [0,1]
// highp is load-bearing: GLSL ES 3.0 defaults sampler2D to lowp in fragment
// shaders, and this texture holds motion in PIXELS (hundreds), which lowp's
// ~±2 range would flatten to nothing. The Vulkan layer's MobFGSR shaders get
// away with mediump because they store motion in UV space instead.
uniform highp sampler2D uMV;      // block motion field, RGBA16F, .xy = pixels
uniform vec2  uRenderSize;
uniform float uFactor;          // how far past `curr` to project (0..1)
uniform float uMaxMV;           // reject implausible vectors, in pixels
in  vec2 vUV;
out vec4 outColor;
void main() {
    vec2 mvPx = texture(uMV, vUV).xy;

    // Guard 1 — magnitude. A scene cut or an ME miss produces vectors far
    // larger than any real object motion; warping by those smears the whole
    // frame. Above the threshold we distrust the vector entirely rather than
    // clamping it, since a clamped bogus vector is still bogus.
    float len = length(mvPx);
    if (len > uMaxMV) mvPx = vec2(0.0);

    vec2 src = vUV - (mvPx / uRenderSize) * uFactor;

    // Guard 2 — disocclusion at the frame border. Sampling outside the frame
    // would stretch edge pixels inward; keep the real pixel there instead.
    vec2 cl = clamp(src, vec2(0.0), vec2(1.0));
    float outside = any(notEqual(cl, src)) ? 1.0 : 0.0;

    outColor = mix(texture(uCurr, cl), texture(uCurr, vUV), outside);
})";

#ifdef SHARK_HYPEROS_PORT
// [SHARK-PATCH] Phase 14 (v0.5): Luwes GLES 3.2 compute optical-flow prelude & constants
// Adapted from android_framefx/luwes/shaders.cpp & luwes/gles.cpp
// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
static constexpr int   kLuwesLevels       = 4;
static constexpr int   kLuwesAlign        = 128;
static constexpr int   kLuwesSearchRadius = 12;
static constexpr float kLuwesSmoothness   = 0.004f;
static constexpr int   kLuwesFinest       = 1;
static constexpr float kLuwesFieldScale   = static_cast<float>(2 << kLuwesFinest);
static constexpr int   kWindowBuffers     = 7;  // luwes/gles.cpp: kMaxPresents(4) + 3
static constexpr int64_t kRefreshCheckNs  = 5000000000LL;

enum LuwesMotionPass {
    kLuwesSearch = 0,
    kLuwesCandidates = 1,
    kLuwesPropagate = 2,
    kLuwesRefine = 3,
    kLuwesMedian = 4,
    kLuwesGlobal = 5,
};

static const char* kLuwesGlesPrelude = R"(#version 320 es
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

struct SurfaceWindowInfo {
    ANativeWindow* window = nullptr;
    EGLConfig config = nullptr;
};
std::unordered_map<EGLSurface, SurfaceWindowInfo> sSurfaceWindows;
std::mutex sWindowMutex;

// Per-draw VRS guards: only active on the thread presenting an engaged GLES game surface,
// and never re-entered during AFME's own passes.
thread_local bool tGamePresents = false;
thread_local bool tInAfme = false;
thread_local bool tGameVrsActive = false;
#endif

// ─── Per-surface AFME state ─────────────────────────────────────────────────
struct AFMEState {
    GLuint prevTex = 0;
    GLuint currTex = 0;
    GLuint synthTex = 0;
    GLuint readFBO = 0;
    GLuint drawFBO = 0;
    GLint width = 0;
    GLint height = 0;
    bool initialized = false;
    bool hasPrevFrame = false;
    uint32_t frameCount = 0;
    bool extensionsAvailable = false;

    // Cadence control law, statistics and the game-loop discriminator. Shared
    // with the Vulkan layer — see afme_core.h. Per surface, never file-scope:
    // a surface recreated at a new size must not inherit the old baselines.
    afme::Pacer pacer;
    afme::Stats stats;
    afme::EngagementGate gate;

    // Color filter. stageTex holds the untouched backbuffer; the grade writes
    // into currTex, which then goes back to the backbuffer AND feeds frame
    // generation — so synthetic frames inherit the grade for free.
    GLuint stageTex = 0;
    // Stage B output, and the generation scratch a stage-B pass needs because
    // it cannot read and write one texture. Both allocated only on demand.
    GLuint presentTex = 0;
    GLuint genScratchTex = 0;
    afme::Filter filter;

    // ── Motion-estimation resources (method=1 only) ──
    bool motionReady = false;      // ME path fully initialized
    bool motionAttempted = false;  // don't retry setup every frame on failure
    GLuint prevLumaTex = 0;
    GLuint currLumaTex = 0;
    GLuint mvBlockTex = 0;
    GLuint lumaFBO = 0;            // renders into {prev,curr}LumaTex
    GLuint genFBO = 0;             // renders into synthTex
    GLuint vao = 0;
    GLuint lumaProg = 0;
    GLuint warpProg = 0;
    GLint lumaSrcLoc = -1;
    GLint warpCurrLoc = -1, warpMVLoc = -1;
    GLint warpSizeLoc = -1, warpFactorLoc = -1, warpMaxMVLoc = -1;
    GLint blockX = 16, blockY = 16;
#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Phase 14 (v0.5):
    // - Half-res luma/ME working grid (>=1.5M px, covers 1080p & 3.2K)
    // - Private GLES 3.2 EGLContext + GPU-side EGLSyncKHR isolation
    // - BufferQueue unthrottle + 7 buffers + real display refresh calibration
    // - Luwes 4-level GLES 3.2 compute optical flow (method=2, extrapolate & interpolate)
    // - Lightweight per-stage timing accumulators logged every 300 frames
    GLint lumaW = 0, lumaH = 0, lumaScale = 1;
    bool glAllocated = false;
    bool ctxDecided = false;
    bool useOwnCtx = false;
    bool ownCtxConfigured = false;
    EGLDisplay ownDpy = EGL_NO_DISPLAY;
    EGLContext ownCtx = EGL_NO_CONTEXT;
    EGLConfig  eglConfig = nullptr;

    bool windowTuned = false;
    bool windowUnthrottled = false;
    int  appliedSwapInterval = -1;
    int64_t measuredRefreshNs = 0;
    int64_t refreshCheckedNs = 0;

    // Luwes 4-level compute optical-flow resources (method=2 / universal fallback)
    bool luwesReady = false;
    bool luwesAttempted = false;
    bool luwesHasHistory = false;
    int  luwesCur = 0;
    GLint luwesAlignedW = 0, luwesAlignedH = 0;
    GLuint luwesLuma[2][kLuwesLevels] = {};
    GLuint luwesLumaFb[2][kLuwesLevels] = {};
    GLuint luwesField[kLuwesLevels][2] = {};
    GLuint luwesGlobal = 0;
    GLuint luwesPyramidProg = 0;
    GLuint luwesMotionProg = 0;
    GLuint luwesOutputProg = 0;
    GLint  luwesPyramidParams = -1;
    GLint  luwesMotionParams = -1;
    GLint  luwesOutputParams = -1;
    int luwesLevelW(int k) const { return luwesAlignedW >> (k + 1); }
    int luwesLevelH(int k) const { return luwesAlignedH >> (k + 1); }

    int64_t profCapNs = 0, profGenNs = 0, profSwapRNs = 0, profSwapSNs = 0, profSpaceNs = 0;
    uint32_t profFrames = 0;
#endif
    bool hasLumaHistory = false;   // prevLumaTex holds a real previous frame

};

std::unordered_map<EGLSurface, AFMEState> sStates;
std::mutex sStateMutex;

// Set the fragment shading rate for our passes when supported. Never touches
// the game's rendering: we leave 1X1 behind and the driver resets it per
// framebuffer anyway. Compute dispatches are unaffected by VRS.
void setVrsRate(GLenum rate) {
    if (sGL.ShadingRate && afme::config().vrsFg.load(std::memory_order_relaxed)) {
        sGL.ShadingRate(rate);
    }
}

void resolveGLFunctions() {
    if (sGL.resolved) return;

    #define RESOLVE(field, type, name) \
        sGL.field = (type)eglGetProcAddress(name)

    // Framebuffers / textures — the extrapolation path needs only these
    RESOLVE(GenFramebuffers, PFNGLGENFRAMEBUFFERSPROC, "glGenFramebuffers");
    RESOLVE(DeleteFramebuffers, PFNGLDELETEFRAMEBUFFERSPROC, "glDeleteFramebuffers");
    RESOLVE(BindFramebuffer, PFNGLBINDFRAMEBUFFERPROC, "glBindFramebuffer");
    RESOLVE(FramebufferTexture2D, PFNGLFRAMEBUFFERTEXTURE2DPROC, "glFramebufferTexture2D");
    RESOLVE(BlitFramebuffer, PFNGLBLITFRAMEBUFFERPROC, "glBlitFramebuffer");
    RESOLVE(CheckFramebufferStatus, PFNGLCHECKFRAMEBUFFERSTATUSPROC, "glCheckFramebufferStatus");
    RESOLVE(GenTextures, PFNGLGENTEXTURESPROC, "glGenTextures");
    RESOLVE(DeleteTextures, PFNGLDELETETEXTURESPROC, "glDeleteTextures");
    RESOLVE(BindTexture, PFNGLBINDTEXTUREPROC, "glBindTexture");
    RESOLVE(TexImage2D, PFNGLTEXIMAGE2DPROC_, "glTexImage2D");
    RESOLVE(TexStorage2D, PFNGLTEXSTORAGE2DPROC_, "glTexStorage2D");
    RESOLVE(TexParameteri, PFNGLTEXPARAMETERIPROC_, "glTexParameteri");
    RESOLVE(TexParameterf, PFNGLTEXPARAMETERFPROC_, "glTexParameterf");
    RESOLVE(SamplerParameteri, PFNGLSAMPLERPARAMETERIPROC_, "glSamplerParameteri");
    RESOLVE(SamplerParameterf, PFNGLSAMPLERPARAMETERFPROC_, "glSamplerParameterf");
    RESOLVE(GetString, PFNGLGETSTRINGPROC_, "glGetString");
    RESOLVE(ActiveTexture, PFNGLACTIVETEXTUREPROC_, "glActiveTexture");
    RESOLVE(GenerateMipmap, PFNGLGENERATEMIPMAPPROC_, "glGenerateMipmap");
    RESOLVE(Finish, PFNGLFINISHPROC, "glFinish");
    RESOLVE(Flush, PFNGLFLUSHPROC, "glFlush");
    RESOLVE(GetIntegerv, PFNGLGETINTEGERVPROC_, "glGetIntegerv");
    RESOLVE(GetBooleanv, PFNGLGETBOOLEANVPROC_, "glGetBooleanv");
    RESOLVE(IsEnabled, PFNGLISENABLEDPROC_, "glIsEnabled");
    RESOLVE(Enable, PFNGLENABLEPROC_, "glEnable");
    RESOLVE(Disable, PFNGLDISABLEPROC_, "glDisable");
    RESOLVE(Viewport, PFNGLVIEWPORTPROC_, "glViewport");
    RESOLVE(ColorMask, PFNGLCOLORMASKPROC_, "glColorMask");
    RESOLVE(DepthMask, PFNGLDEPTHMASKPROC_, "glDepthMask");
    RESOLVE(DrawArrays, PFNGLDRAWARRAYSPROC_, "glDrawArrays");
    RESOLVE(GetError, PFNGLGETERRORPROC_, "glGetError");

    // Shader objects — only the motion-estimation path needs these
    RESOLVE(CreateShader, PFNGLCREATESHADERPROC_, "glCreateShader");
    RESOLVE(ShaderSource, PFNGLSHADERSOURCEPROC_, "glShaderSource");
    RESOLVE(CompileShader, PFNGLCOMPILESHADERPROC_, "glCompileShader");
    RESOLVE(GetShaderiv, PFNGLGETSHADERIVPROC_, "glGetShaderiv");
    RESOLVE(GetShaderInfoLog, PFNGLGETSHADERINFOLOGPROC_, "glGetShaderInfoLog");
    RESOLVE(DeleteShader, PFNGLDELETESHADERPROC_, "glDeleteShader");
    RESOLVE(CreateProgram, PFNGLCREATEPROGRAMPROC_, "glCreateProgram");
    RESOLVE(AttachShader, PFNGLATTACHSHADERPROC_, "glAttachShader");
    RESOLVE(LinkProgram, PFNGLLINKPROGRAMPROC_, "glLinkProgram");
    RESOLVE(GetProgramiv, PFNGLGETPROGRAMIVPROC_, "glGetProgramiv");
    RESOLVE(GetProgramInfoLog, PFNGLGETPROGRAMINFOLOGPROC_, "glGetProgramInfoLog");
    RESOLVE(DeleteProgram, PFNGLDELETEPROGRAMPROC_, "glDeleteProgram");
    RESOLVE(UseProgram, PFNGLUSEPROGRAMPROC_, "glUseProgram");
    RESOLVE(GetUniformLocation, PFNGLGETUNIFORMLOCATIONPROC_, "glGetUniformLocation");
    RESOLVE(Uniform1i, PFNGLUNIFORM1IPROC_, "glUniform1i");
    RESOLVE(Uniform1f, PFNGLUNIFORM1FPROC_, "glUniform1f");
    RESOLVE(Uniform2f, PFNGLUNIFORM2FPROC_, "glUniform2f");
    RESOLVE(Uniform4f, PFNGLUNIFORM4FPROC_, "glUniform4f");
    RESOLVE(GenVertexArrays, PFNGLGENVERTEXARRAYSPROC_, "glGenVertexArrays");
    RESOLVE(BindVertexArray, PFNGLBINDVERTEXARRAYPROC_, "glBindVertexArray");
    RESOLVE(DeleteVertexArrays, PFNGLDELETEVERTEXARRAYSPROC_, "glDeleteVertexArrays");

    // QCOM extensions
    RESOLVE(ExtrapolateTex2D, PFNGLEXTRAPOLATETEX2DQCOMPROC, "glExtrapolateTex2DQCOM");
    RESOLVE(EstimateMotion, PFNGLTEXESTIMATEMOTIONQCOMPROC, "glTexEstimateMotionQCOM");
    RESOLVE(ShadingRate, PFNGLSHADINGRATEQCOMPROC, "glShadingRateQCOM");
    // EGL_ANDROID_presentation_time — used to place synthetic frames on
    // exact vsync slots.
    sGL.PresentationTime = (PFNEGLPRESENTATIONTIMEANDROIDPROC)
            eglGetProcAddress("eglPresentationTimeANDROID");
#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Phase 14 (v0.5): GLES 3.2 compute, GMEM invalidation, EGL fence sync
    RESOLVE(InvalidateFramebuffer, PFNGLINVALIDATEFRAMEBUFFERPROC_, "glInvalidateFramebuffer");
    RESOLVE(DispatchCompute, PFNGLDISPATCHCOMPUTEPROC_, "glDispatchCompute");
    RESOLVE(BindImageTexture, PFNGLBINDIMAGETEXTUREPROC_, "glBindImageTexture");
    RESOLVE(MemoryBarrier, PFNGLMEMORYBARRIERPROC_, "glMemoryBarrier");
    RESOLVE(Uniform4fv, PFNGLUNIFORM4FVPROC_, "glUniform4fv");
    RESOLVE(CreateSyncKHR, PFNEGLCREATESYNCKHRPROC, "eglCreateSyncKHR");
    RESOLVE(DestroySyncKHR, PFNEGLDESTROYSYNCKHRPROC, "eglDestroySyncKHR");
    RESOLVE(WaitSyncKHR, PFNEGLWAITSYNCKHRPROC, "eglWaitSyncKHR");
    RESOLVE(TexImage3D, PFNGLTEXIMAGE3DPROC_, "glTexImage3D");
#endif

    #undef RESOLVE

#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] On Adreno 6xx (e.g. Adreno 650 / SD 870), eglGetProcAddress()
    // returns a non-null driver stub for glExtrapolateTex2DQCOM even when the GPU
    // does NOT advertise GL_QCOM_frame_extrapolation — leaving synthTex black and
    // causing severe black flashing in Mode 0. Validate every QCOM entrypoint
    // against GL_EXTENSIONS so Adreno 6xx auto-routes Mode 0 -> Mode 1 (MOTION).
    const char* glExts = sGL.GetString
        ? reinterpret_cast<const char*>(sGL.GetString(GL_EXTENSIONS)) : nullptr;
    if (glExts) {
        if (sGL.ExtrapolateTex2D && !strstr(glExts, "GL_QCOM_frame_extrapolation")) {
            ALOGW("AFME: GL_QCOM_frame_extrapolation NOT in GL_EXTENSIONS — ignoring stub (%p), routing to Mode 1 MOTION",
                  sGL.ExtrapolateTex2D);
            sGL.ExtrapolateTex2D = nullptr;
        }
        if (sGL.EstimateMotion && !strstr(glExts, "GL_QCOM_motion_estimation")) {
            ALOGW("AFME: GL_QCOM_motion_estimation NOT in GL_EXTENSIONS — ignoring stub (%p)",
                  sGL.EstimateMotion);
            sGL.EstimateMotion = nullptr;
        }
        if (sGL.ShadingRate && !strstr(glExts, "GL_QCOM_shading_rate")) {
            sGL.ShadingRate = nullptr;
        }
        if (!sGL.ShadingRate && strstr(glExts, "GL_EXT_fragment_shading_rate")) {
            sGL.ShadingRate = reinterpret_cast<PFNGLSHADINGRATEQCOMPROC>(
                    eglGetProcAddress("glShadingRateEXT"));
        }
        sGL.hasQcomLodBias = (strstr(glExts, "GL_QCOM_texture_lod_bias") != nullptr);
    }
    sGL.hasCompute = (sGL.DispatchCompute && sGL.BindImageTexture && sGL.MemoryBarrier &&
                      sGL.Uniform4fv && sGL.TexStorage2D && sGL.CreateProgram && sGL.DrawArrays);
    ALOGI("AFME: GLES v0.5 caps: extrap=%d qcomME=%d luwesCompute=%d vrs=%d lodBias=%d gpuSync=%d",
          sGL.ExtrapolateTex2D != nullptr, sGL.EstimateMotion != nullptr,
          sGL.hasCompute, sGL.ShadingRate != nullptr, sGL.hasQcomLodBias,
          (sGL.CreateSyncKHR && sGL.DestroySyncKHR && sGL.WaitSyncKHR));
#endif

    sGL.resolved = true;

    if (sGL.ExtrapolateTex2D) {
        ALOGI("AFME: GL_QCOM_frame_extrapolation resolved (%p)",
              sGL.ExtrapolateTex2D);
    } else {
        ALOGW("AFME: GL_QCOM_frame_extrapolation NOT available");
    }

    if (sGL.EstimateMotion) {
        ALOGI("AFME: GL_QCOM_motion_estimation resolved (%p)", sGL.EstimateMotion);
    } else {
        ALOGW("AFME: GL_QCOM_motion_estimation NOT available — method=1 unusable");
    }

    if (sGL.BlitFramebuffer) {
        ALOGI("AFME: glBlitFramebuffer resolved (%p)", sGL.BlitFramebuffer);
    } else {
        ALOGW("AFME: glBlitFramebuffer NOT available — cannot operate");
    }
}

// The filter reaches GL through a dispatch struct rather than direct calls,
// because this layer resolves every entry point at runtime and links only
// libEGL — see afme_filter.h.
afme::FilterGL sFilterGl;
bool sFilterGlReady = false;

void initFilterGl() {
    if (sFilterGlReady) return;
    sFilterGl.CreateShader = sGL.CreateShader;
    sFilterGl.ShaderSource = sGL.ShaderSource;
    sFilterGl.CompileShader = sGL.CompileShader;
    sFilterGl.GetShaderiv = sGL.GetShaderiv;
    sFilterGl.GetShaderInfoLog = sGL.GetShaderInfoLog;
    sFilterGl.DeleteShader = sGL.DeleteShader;
    sFilterGl.CreateProgram = sGL.CreateProgram;
    sFilterGl.AttachShader = sGL.AttachShader;
    sFilterGl.LinkProgram = sGL.LinkProgram;
    sFilterGl.GetProgramiv = sGL.GetProgramiv;
    sFilterGl.GetProgramInfoLog = sGL.GetProgramInfoLog;
    sFilterGl.DeleteProgram = sGL.DeleteProgram;
    sFilterGl.UseProgram = sGL.UseProgram;
    sFilterGl.GetUniformLocation = sGL.GetUniformLocation;
    sFilterGl.Uniform1i = sGL.Uniform1i;
    sFilterGl.Uniform4f = sGL.Uniform4f;
    sFilterGl.Uniform1f = sGL.Uniform1f;
    sFilterGl.GenFramebuffers = sGL.GenFramebuffers;
    sFilterGl.DeleteFramebuffers = sGL.DeleteFramebuffers;
    sFilterGl.BindFramebuffer = sGL.BindFramebuffer;
    sFilterGl.FramebufferTexture2D = sGL.FramebufferTexture2D;
    sFilterGl.GenVertexArrays = sGL.GenVertexArrays;
    sFilterGl.DeleteVertexArrays = sGL.DeleteVertexArrays;
    sFilterGl.BindVertexArray = sGL.BindVertexArray;
    sFilterGl.GenTextures = sGL.GenTextures;
    sFilterGl.DeleteTextures = sGL.DeleteTextures;
    sFilterGl.TexStorage2D = sGL.TexStorage2D;
#ifdef SHARK_HYPEROS_PORT
    sFilterGl.TexImage3D = sGL.TexImage3D;
#endif
    sFilterGl.GenerateMipmap = sGL.GenerateMipmap;
    sFilterGl.ActiveTexture = sGL.ActiveTexture;
    sFilterGl.BindTexture = sGL.BindTexture;
    sFilterGl.TexParameteri = sGL.TexParameteri;
    sFilterGl.Viewport = sGL.Viewport;
    sFilterGl.DrawArrays = sGL.DrawArrays;
    sFilterGl.Disable = sGL.Disable;
    sFilterGlReady = true;
}

// ─── GL state isolation ─────────────────────────────────────────────────────
//
// We run our passes inside the GAME's context, so every binding we touch must
// be put back exactly as we found it. Anything we miss corrupts the next draw
// the game issues — which shows up as flicker or geometry loss that looks
// nothing like a frame-generation bug.
struct GLStateGuard {
    GLint program = 0;
    GLint drawFBO = 0, readFBO = 0;
    GLint vao = 0;
    GLint activeTex = GL_TEXTURE0;
    GLint tex0 = 0, tex1 = 0;
#ifdef SHARK_HYPEROS_PORT
    GLint tex2 = 0, tex3 = 0, tex3_3d = 0, tex4 = 0;
#endif
    GLint viewport[4] = {0, 0, 0, 0};
    GLboolean colorMask[4] = {GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE};
    GLboolean depthMask = GL_TRUE;
    GLboolean depthTest = GL_FALSE, scissor = GL_FALSE, stencil = GL_FALSE;
    GLboolean cull = GL_FALSE, blend = GL_FALSE;
    bool active = false;

    // Every getter and setter we rely on must exist before we start rewriting
    // the game's pipeline state; a half-applied guard is worse than none.
    static bool supported() {
        return sGL.GetIntegerv && sGL.GetBooleanv && sGL.IsEnabled &&
               sGL.Enable && sGL.Disable && sGL.ColorMask && sGL.DepthMask &&
               sGL.Viewport && sGL.ActiveTexture && sGL.BindTexture &&
               sGL.BindVertexArray && sGL.UseProgram && sGL.BindFramebuffer;
    }

    void save() {
        active = supported();
        if (!active) return;
        sGL.GetIntegerv(GL_CURRENT_PROGRAM, &program);
        sGL.GetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &drawFBO);
        sGL.GetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &readFBO);
        sGL.GetIntegerv(GL_VERTEX_ARRAY_BINDING, &vao);
        sGL.GetIntegerv(GL_ACTIVE_TEXTURE, &activeTex);
        sGL.GetIntegerv(GL_VIEWPORT, viewport);
        sGL.GetBooleanv(GL_COLOR_WRITEMASK, colorMask);
        sGL.GetBooleanv(GL_DEPTH_WRITEMASK, &depthMask);
        depthTest = sGL.IsEnabled(GL_DEPTH_TEST);
        scissor   = sGL.IsEnabled(GL_SCISSOR_TEST);
        stencil   = sGL.IsEnabled(GL_STENCIL_TEST);
        cull      = sGL.IsEnabled(GL_CULL_FACE);
        blend     = sGL.IsEnabled(GL_BLEND);

        // Texture bindings are per-unit; save units 0..4 when Luwes compute is present.
        sGL.ActiveTexture(GL_TEXTURE0);
        sGL.GetIntegerv(GL_TEXTURE_BINDING_2D, &tex0);
        sGL.ActiveTexture(GL_TEXTURE1);
        sGL.GetIntegerv(GL_TEXTURE_BINDING_2D, &tex1);
#ifdef SHARK_HYPEROS_PORT
        sGL.ActiveTexture(GL_TEXTURE2);
        sGL.GetIntegerv(GL_TEXTURE_BINDING_2D, &tex2);
        sGL.ActiveTexture(GL_TEXTURE3);
        sGL.GetIntegerv(GL_TEXTURE_BINDING_2D, &tex3);
        sGL.GetIntegerv(GL_TEXTURE_BINDING_3D, &tex3_3d);
        sGL.ActiveTexture(GL_TEXTURE4);
        sGL.GetIntegerv(GL_TEXTURE_BINDING_2D, &tex4);
#endif
    }

    // Put the pipeline into the neutral configuration our passes assume:
    // no depth/stencil/cull/blend/scissor, full color write, no depth write.
    void neutralize() {
        if (!active) return;
        if (depthTest) sGL.Disable(GL_DEPTH_TEST);
        if (scissor)   sGL.Disable(GL_SCISSOR_TEST);
        if (stencil)   sGL.Disable(GL_STENCIL_TEST);
        if (cull)      sGL.Disable(GL_CULL_FACE);
        if (blend)     sGL.Disable(GL_BLEND);
        sGL.ColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        sGL.DepthMask(GL_FALSE);
    }

    void restore() {
        if (!active) return;
#ifdef SHARK_HYPEROS_PORT
        sGL.ActiveTexture(GL_TEXTURE4);
        sGL.BindTexture(GL_TEXTURE_2D, (GLuint)tex4);
        sGL.ActiveTexture(GL_TEXTURE3);
        sGL.BindTexture(GL_TEXTURE_2D, (GLuint)tex3);
        sGL.BindTexture(GL_TEXTURE_3D, (GLuint)tex3_3d);
        sGL.ActiveTexture(GL_TEXTURE2);
        sGL.BindTexture(GL_TEXTURE_2D, (GLuint)tex2);
#endif
        sGL.ActiveTexture(GL_TEXTURE1);
        sGL.BindTexture(GL_TEXTURE_2D, (GLuint)tex1);
        sGL.ActiveTexture(GL_TEXTURE0);
        sGL.BindTexture(GL_TEXTURE_2D, (GLuint)tex0);
        sGL.ActiveTexture((GLenum)activeTex);

        sGL.BindVertexArray((GLuint)vao);
        sGL.UseProgram((GLuint)program);
        sGL.BindFramebuffer(GL_DRAW_FRAMEBUFFER, (GLuint)drawFBO);
        sGL.BindFramebuffer(GL_READ_FRAMEBUFFER, (GLuint)readFBO);
        sGL.Viewport(viewport[0], viewport[1], viewport[2], viewport[3]);
        sGL.ColorMask(colorMask[0], colorMask[1], colorMask[2], colorMask[3]);
        sGL.DepthMask(depthMask);

        if (depthTest) sGL.Enable(GL_DEPTH_TEST);
        if (scissor)   sGL.Enable(GL_SCISSOR_TEST);
        if (stencil)   sGL.Enable(GL_STENCIL_TEST);
        if (cull)      sGL.Enable(GL_CULL_FACE);
        if (blend)     sGL.Enable(GL_BLEND);
    }
};

#ifdef SHARK_HYPEROS_PORT
// [SHARK-PATCH] Phase 14 (v0.5): Private GLES 3.2 EGLContext + GPU-side EGLSyncKHR scope.
// Eliminates ~15 glGet* calls per frame and isolates all AFME FBO/VAO/shader state from
// the game context, with automatic fallback to GLStateGuard if private context is disabled
// or unavailable.
struct AFMEContextScope {
    EGLDisplay gameDpy = EGL_NO_DISPLAY;
    EGLContext gameCtx = EGL_NO_CONTEXT;
    EGLSurface gameDraw = EGL_NO_SURFACE;
    EGLSurface gameRead = EGL_NO_SURFACE;
    bool inOwnCtx = false;
    bool restored = false;
    GLStateGuard guard;

    AFMEContextScope(AFMEState& state, EGLDisplay dpy, EGLSurface surface) {
        tInAfme = true;

        if (!state.ctxDecided) {
            state.ctxDecided = true;
            if (afme::config().glPrivateCtx.load(std::memory_order_relaxed) &&
                sGL.CreateSyncKHR && sGL.DestroySyncKHR && sGL.WaitSyncKHR) {
                EGLConfig cfg = state.eglConfig;
                if (!cfg) {
                    EGLint cfgId = 0;
                    if (eglQuerySurface(dpy, surface, EGL_CONFIG_ID, &cfgId) == EGL_TRUE && cfgId > 0) {
                        const EGLint q[] = {EGL_CONFIG_ID, cfgId, EGL_NONE};
                        EGLint n = 0;
                        eglChooseConfig(dpy, q, &cfg, 1, &n);
                        if (n > 0) state.eglConfig = cfg;
                    }
                }
                if (cfg) {
                    const EGLint attribs32[] = {
                        EGL_CONTEXT_CLIENT_VERSION, 3,
                        EGL_CONTEXT_MINOR_VERSION_KHR, 2,
                        EGL_NONE
                    };
                    state.ownCtx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, attribs32);
                    if (state.ownCtx == EGL_NO_CONTEXT) {
                        const EGLint attribs30[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
                        state.ownCtx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, attribs30);
                    }
                    if (state.ownCtx != EGL_NO_CONTEXT) {
                        state.useOwnCtx = true;
                        state.ownDpy = dpy;
                        ALOGI("AFME: Private GLES 3.2 EGLContext created (%p) for %dx%d",
                              state.ownCtx, state.width, state.height);
                    } else {
                        ALOGW("AFME: Private EGLContext creation failed (err=0x%x) — using GLStateGuard",
                              eglGetError());
                    }
                }
            }
        }

        if (state.useOwnCtx && state.ownCtx != EGL_NO_CONTEXT) {
            gameDpy = eglGetCurrentDisplay();
            gameCtx = eglGetCurrentContext();
            gameDraw = eglGetCurrentSurface(EGL_DRAW);
            gameRead = eglGetCurrentSurface(EGL_READ);

            EGLSyncKHR fence = sGL.CreateSyncKHR(dpy, EGL_SYNC_FENCE_KHR, nullptr);
            if (sGL.Flush) sGL.Flush();

            if (eglMakeCurrent(dpy, surface, surface, state.ownCtx) == EGL_TRUE) {
                inOwnCtx = true;
                if (fence != EGL_NO_SYNC_KHR) {
                    sGL.WaitSyncKHR(dpy, fence, 0);
                    sGL.DestroySyncKHR(dpy, fence);
                }
                if (!state.ownCtxConfigured) {
                    state.ownCtxConfigured = true;
                    if (sGL.Disable) sGL.Disable(GL_DITHER);
                }
                return;
            }
            if (fence != EGL_NO_SYNC_KHR) sGL.DestroySyncKHR(dpy, fence);
            ALOGW("AFME: eglMakeCurrent(ownCtx) failed (err=0x%x) — falling back to GLStateGuard",
                  eglGetError());
            eglDestroyContext(dpy, state.ownCtx);
            state.ownCtx = EGL_NO_CONTEXT;
            state.useOwnCtx = false;
        }

        guard.save();
        guard.neutralize();
    }

    void restore() {
        if (restored) return;
        restored = true;
        if (inOwnCtx) {
            eglMakeCurrent(gameDpy, gameDraw, gameRead, gameCtx);
            inOwnCtx = false;
        } else if (guard.active) {
            guard.restore();
            guard.active = false;
        }
        tInAfme = false;
    }

    ~AFMEContextScope() {
        restore();
    }
};

void invalidateDrawFbo(GLenum attachment) {
    if (sGL.InvalidateFramebuffer) {
        sGL.InvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 1, &attachment);
    }
}
#endif

// Clear any error flags our own passes raised. glGetError is sticky, so an
// error we leave behind would surface in the game's next check and be blamed on
// the game's own draw. Logged rather than silently swallowed so our bugs stay
// visible.
void drainGLErrors(AFMEState& state, const char* where) {
    if (!sGL.GetError) return;
    GLenum err;
    int drained = 0;
    while ((err = sGL.GetError()) != GL_NO_ERROR) {
        if (drained == 0 && (state.frameCount % 300) == 0) {
            ALOGW("AFME: GL error 0x%x in %s", err, where);
        }
        if (++drained > 8) break;  // don't spin if the context is lost
    }
}

// ─── Texture / program creation ─────────────────────────────────────────────

GLuint createTexture(GLint width, GLint height) {
    GLuint tex;
    sGL.GenTextures(1, &tex);
    sGL.BindTexture(GL_TEXTURE_2D, tex);
    sGL.TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0,
                   GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    sGL.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    sGL.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    sGL.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    sGL.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    sGL.BindTexture(GL_TEXTURE_2D, 0);
    return tex;
}

GLuint createStorageTexture(GLenum internalFormat, GLint w, GLint h, GLint filter) {
    GLuint tex = 0;
    sGL.GenTextures(1, &tex);
    sGL.BindTexture(GL_TEXTURE_2D, tex);
    sGL.TexStorage2D(GL_TEXTURE_2D, 1, internalFormat, w, h);
    sGL.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
    sGL.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
    sGL.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    sGL.TexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    sGL.BindTexture(GL_TEXTURE_2D, 0);
    return tex;
}

GLuint compileShader(GLenum type, const char* src, const char* label) {
    GLuint sh = sGL.CreateShader(type);
    if (!sh) return 0;
    sGL.ShaderSource(sh, 1, &src, nullptr);
    sGL.CompileShader(sh);
    GLint ok = GL_FALSE;
    sGL.GetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512] = {0};
        sGL.GetShaderInfoLog(sh, sizeof(log) - 1, nullptr, log);
        ALOGE("AFME: %s shader compile failed: %s", label, log);
        sGL.DeleteShader(sh);
        return 0;
    }
    return sh;
}

GLuint buildProgram(const char* vertSrc, const char* fragSrc, const char* label) {
    GLuint vs = compileShader(GL_VERTEX_SHADER, vertSrc, label);
    if (!vs) return 0;
    GLuint fs = compileShader(GL_FRAGMENT_SHADER, fragSrc, label);
    if (!fs) { sGL.DeleteShader(vs); return 0; }

    GLuint prog = sGL.CreateProgram();
    if (!prog) { sGL.DeleteShader(vs); sGL.DeleteShader(fs); return 0; }
    sGL.AttachShader(prog, vs);
    sGL.AttachShader(prog, fs);
    sGL.LinkProgram(prog);

    // Shaders are reference-counted by the program; drop our references now so
    // they are freed with it.
    sGL.DeleteShader(vs);
    sGL.DeleteShader(fs);

    GLint linked = GL_FALSE;
    sGL.GetProgramiv(prog, GL_LINK_STATUS, &linked);
    if (!linked) {
        char log[512] = {0};
        sGL.GetProgramInfoLog(prog, sizeof(log) - 1, nullptr, log);
        ALOGE("AFME: %s program link failed: %s", label, log);
        sGL.DeleteProgram(prog);
        return 0;
    }
    return prog;
}

// ─── Motion-estimation path setup ───────────────────────────────────────────

bool haveMotionFuncs() {
    return sGL.EstimateMotion && sGL.TexStorage2D && sGL.CreateProgram &&
           sGL.GenVertexArrays && sGL.DrawArrays && sGL.Uniform2f &&
           sGL.GetUniformLocation && sGL.ActiveTexture && sGL.IsEnabled &&
           sGL.GetBooleanv && sGL.ColorMask && sGL.DepthMask && sGL.Viewport;
}

// Must run with the game's context current and a GLStateGuard in effect.
bool initMotionEstimation(AFMEState& state) {
    state.motionAttempted = true;

    if (!haveMotionFuncs()) {
        ALOGW("AFME: motion estimation unavailable (missing entrypoints) — "
              "falling back to extrapolation");
        return false;
    }

    // Block granularity is a driver property, not a guess. If the driver does
    // not know these enums it raises GL_INVALID_ENUM and leaves the values
    // alone, so clear the flag and treat the defaults as unverified.
    if (sGL.GetError) while (sGL.GetError() != GL_NO_ERROR) {}
    sGL.GetIntegerv(GL_MOTION_ESTIMATION_SEARCH_BLOCK_X_QCOM, &state.blockX);
    sGL.GetIntegerv(GL_MOTION_ESTIMATION_SEARCH_BLOCK_Y_QCOM, &state.blockY);
    if (sGL.GetError && sGL.GetError() != GL_NO_ERROR) {
        ALOGW("AFME: driver rejected the ME block-size query — "
              "GL_QCOM_motion_estimation not really present");
        while (sGL.GetError() != GL_NO_ERROR) {}
        return false;
    }
    if (state.blockX <= 0 || state.blockY <= 0) {
        ALOGW("AFME: bogus ME block size %dx%d — falling back to extrapolation",
              state.blockX, state.blockY);
        return false;
    }

#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Half-res luma + HW motion estimation on >=1.5M px (covers 1080p
    // 2400x1080 -> 1200x536 / 150x67 MV blocks AND 3.2K 3200x2136 -> 1600x1064 / 200x133
    // blocks, cutting Luma + ME GPU work by 4x with zero visible motion quality loss).
    state.lumaScale = ((int64_t)state.width * (int64_t)state.height >= 1500000LL) ? 2 : 1;
    state.lumaW = ((state.width / state.lumaScale) / state.blockX) * state.blockX;
    state.lumaH = ((state.height / state.lumaScale) / state.blockY) * state.blockY;
    if (state.lumaW < state.blockX * 8) state.lumaW = state.blockX * 8;
    if (state.lumaH < state.blockY * 8) state.lumaH = state.blockY * 8;
    GLint mvW = state.lumaW / state.blockX;
    GLint mvH = state.lumaH / state.blockY;
#else
    GLint mvW = state.width / state.blockX;
    GLint mvH = state.height / state.blockY;
#endif
    if (mvW < 1 || mvH < 1) {
        ALOGW("AFME: surface %dx%d smaller than ME block %dx%d",
              state.width, state.height, state.blockX, state.blockY);
        return false;
    }

    state.lumaProg = buildProgram(kFullscreenVertSrc, kLumaFragSrc, "luma");
    state.warpProg = buildProgram(kFullscreenVertSrc, kWarpFragSrc, "warp");
    if (!state.lumaProg || !state.warpProg) return false;

    state.lumaSrcLoc    = sGL.GetUniformLocation(state.lumaProg, "uSrc");
    state.warpCurrLoc   = sGL.GetUniformLocation(state.warpProg, "uCurr");
    state.warpMVLoc     = sGL.GetUniformLocation(state.warpProg, "uMV");
    state.warpSizeLoc   = sGL.GetUniformLocation(state.warpProg, "uRenderSize");
    state.warpFactorLoc = sGL.GetUniformLocation(state.warpProg, "uFactor");
    state.warpMaxMVLoc  = sGL.GetUniformLocation(state.warpProg, "uMaxMV");

#ifdef SHARK_HYPEROS_PORT
    state.prevLumaTex = createStorageTexture(GL_R8, state.lumaW, state.lumaH, GL_NEAREST);
    state.currLumaTex = createStorageTexture(GL_R8, state.lumaW, state.lumaH, GL_NEAREST);
#else
    state.prevLumaTex = createStorageTexture(GL_R8, state.width, state.height, GL_NEAREST);
    state.currLumaTex = createStorageTexture(GL_R8, state.width, state.height, GL_NEAREST);
#endif
    // LINEAR: the warp shader relies on bilinear filtering to upsample the
    // block field to per-pixel, so there is no separate upsample pass.
    state.mvBlockTex  = createStorageTexture(GL_RGBA16F, mvW, mvH, GL_LINEAR);

    sGL.GenFramebuffers(1, &state.lumaFBO);
    sGL.GenFramebuffers(1, &state.genFBO);
    sGL.GenVertexArrays(1, &state.vao);

    if (!state.prevLumaTex || !state.currLumaTex || !state.mvBlockTex ||
        !state.lumaFBO || !state.genFBO || !state.vao) {
        ALOGE("AFME: motion-estimation resource allocation failed");
        return false;
    }

    // Validate the luma FBO once rather than trusting it every frame.
    sGL.BindFramebuffer(GL_DRAW_FRAMEBUFFER, state.lumaFBO);
    sGL.FramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                             GL_TEXTURE_2D, state.currLumaTex, 0);
    GLenum fbStatus = sGL.CheckFramebufferStatus(GL_DRAW_FRAMEBUFFER);
    sGL.BindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    if (fbStatus != GL_FRAMEBUFFER_COMPLETE) {
        ALOGE("AFME: luma FBO incomplete (0x%x) — falling back to extrapolation",
              fbStatus);
        return false;
    }

    state.hasLumaHistory = false;
    state.motionReady = true;
#ifdef SHARK_HYPEROS_PORT
    ALOGI("AFME: GLES motion estimation ready (out %dx%d, work %dx%d [1/%dx], MV block %dx%d → %dx%d)",
          state.width, state.height, state.lumaW, state.lumaH, state.lumaScale,
          state.blockX, state.blockY, mvW, mvH);
#else
    ALOGI("AFME: motion estimation ready (%dx%d, MV block %dx%d → %dx%d)",
          state.width, state.height, state.blockX, state.blockY, mvW, mvH);
#endif
    return true;
}

// Full-screen pass: render `prog` into `targetTex` at w×h.
void runFullscreenPass(AFMEState& state, GLuint fbo, GLuint targetTex,
                       GLuint prog, GLint w, GLint h) {
    sGL.BindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
    sGL.FramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                             GL_TEXTURE_2D, targetTex, 0);
#ifdef SHARK_HYPEROS_PORT
    invalidateDrawFbo(GL_COLOR_ATTACHMENT0);
#endif
    sGL.Viewport(0, 0, w, h);
    sGL.UseProgram(prog);
    sGL.BindVertexArray(state.vao);
    sGL.DrawArrays(GL_TRIANGLES, 0, 3);
}

// Convert currTex → currLumaTex. Once per real frame.
void updateLuma(AFMEState& state) {
    sGL.ActiveTexture(GL_TEXTURE0);
    sGL.BindTexture(GL_TEXTURE_2D, state.currTex);
    sGL.UseProgram(state.lumaProg);
    if (state.lumaSrcLoc >= 0) sGL.Uniform1i(state.lumaSrcLoc, 0);
    setVrsRate(GL_SHADING_RATE_2X2_PIXELS_QCOM);  // luma is downsampled input
#ifdef SHARK_HYPEROS_PORT
    runFullscreenPass(state, state.lumaFBO, state.currLumaTex,
                      state.lumaProg, state.lumaW, state.lumaH);
#else
    runFullscreenPass(state, state.lumaFBO, state.currLumaTex,
                      state.lumaProg, state.width, state.height);
#endif
    setVrsRate(GL_SHADING_RATE_1X1_PIXELS_QCOM);

    // Drop lumaFBO as the draw target before anyone samples currLumaTex.
    // Sampling a texture still attached to the *bound* framebuffer is a
    // feedback loop and undefined — and glTexEstimateMotionQCOM reads exactly
    // this texture on the very next call.
    sGL.BindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
}

// Warp currTex by factor along the motion field → synthTex.
void warpFrame(AFMEState& state, float factor) {
    sGL.ActiveTexture(GL_TEXTURE0);
    sGL.BindTexture(GL_TEXTURE_2D, state.currTex);
    sGL.ActiveTexture(GL_TEXTURE1);
    sGL.BindTexture(GL_TEXTURE_2D, state.mvBlockTex);

    sGL.UseProgram(state.warpProg);
    if (state.warpCurrLoc >= 0)   sGL.Uniform1i(state.warpCurrLoc, 0);
    if (state.warpMVLoc >= 0)     sGL.Uniform1i(state.warpMVLoc, 1);
#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] MV displacements are in lumaW x lumaH pixel units -> normalize by lumaW/H
    // and shade output with Adreno HW VRS 2x2 (controlled live by persist.sys.afme.vrs_fg).
    const float mvW = (float)state.lumaW;
    const float mvH = (float)state.lumaH;
    if (state.warpSizeLoc >= 0)   sGL.Uniform2f(state.warpSizeLoc, mvW, mvH);
    if (state.warpFactorLoc >= 0) sGL.Uniform1f(state.warpFactorLoc, factor);
    if (state.warpMaxMVLoc >= 0) {
        float diag = std::sqrt(mvW * mvW + mvH * mvH);
        sGL.Uniform1f(state.warpMaxMVLoc, diag * 0.12f);
    }
    setVrsRate(GL_SHADING_RATE_2X2_PIXELS_QCOM);
    runFullscreenPass(state, state.genFBO, state.synthTex,
                      state.warpProg, state.width, state.height);
    setVrsRate(GL_SHADING_RATE_1X1_PIXELS_QCOM);
#else
    if (state.warpSizeLoc >= 0)   sGL.Uniform2f(state.warpSizeLoc,
                                                (float)state.width,
                                                (float)state.height);
    if (state.warpFactorLoc >= 0) sGL.Uniform1f(state.warpFactorLoc, factor);
    // 12% of the diagonal: comfortably above real object motion at 60fps,
    // below the frame-wide displacement a scene cut produces.
    if (state.warpMaxMVLoc >= 0) {
        float diag = std::sqrt((float)state.width * (float)state.width +
                               (float)state.height * (float)state.height);
        sGL.Uniform1f(state.warpMaxMVLoc, diag * 0.12f);
    }

    runFullscreenPass(state, state.genFBO, state.synthTex,
                      state.warpProg, state.width, state.height);
#endif
}

#ifdef SHARK_HYPEROS_PORT
// ─── Luwes 4-level GLES 3.2 compute optical flow (method=2 / universal fallback) ──
// Adapted from android_framefx/luwes/gles.cpp
// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0

void luwesBind(GLenum unit, GLuint tex) {
    sGL.ActiveTexture(GL_TEXTURE0 + unit);
    sGL.BindTexture(GL_TEXTURE_2D, tex);
}

GLuint luwesCompileShader(GLenum stage, const char* body, const char* label) {
    GLuint sh = sGL.CreateShader(stage);
    if (!sh) return 0;
    const char* parts[2] = {kLuwesGlesPrelude, body};
    sGL.ShaderSource(sh, 2, parts, nullptr);
    sGL.CompileShader(sh);
    GLint ok = GL_FALSE;
    sGL.GetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512] = {};
        sGL.GetShaderInfoLog(sh, sizeof(log) - 1, nullptr, log);
        ALOGE("AFME: luwes %s shader compile failed: %s", label, log);
        sGL.DeleteShader(sh);
        return 0;
    }
    return sh;
}

GLuint luwesLinkProgram(GLuint a, GLuint b, const char* label) {
    GLuint prog = sGL.CreateProgram();
    if (!prog) return 0;
    sGL.AttachShader(prog, a);
    if (b != 0) sGL.AttachShader(prog, b);
    sGL.LinkProgram(prog);
    GLint ok = GL_FALSE;
    sGL.GetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[512] = {};
        sGL.GetProgramInfoLog(prog, sizeof(log) - 1, nullptr, log);
        ALOGE("AFME: luwes %s program link failed: %s", label, log);
        sGL.DeleteProgram(prog);
        return 0;
    }
    return prog;
}

GLuint createAttachedFbo(GLuint tex) {
    GLuint fb = 0;
    sGL.GenFramebuffers(1, &fb);
    sGL.BindFramebuffer(GL_DRAW_FRAMEBUFFER, fb);
    sGL.FramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    return fb;
}

bool initLuwesFlow(AFMEState& state) {
    state.luwesAttempted = true;
    if (!shark::safety::arm(afme::processName(), shark::safety::Feature::kLuwes)) {
        return false;
    }
    if (!sGL.hasCompute || !sGL.GenVertexArrays || !sGL.BindVertexArray) {
        ALOGW("AFME: Luwes compute optical flow unavailable (missing GLES 3.2 compute entrypoints)");
        return false;
    }

    if (sGL.GetError) while (sGL.GetError() != GL_NO_ERROR) {}

    GLuint vs = luwesCompileShader(GL_VERTEX_SHADER, shark_luwes::source::kFullscreenVert, "vert");
    GLuint pyrFs = luwesCompileShader(GL_FRAGMENT_SHADER, shark_luwes::source::kPyramidFrag, "pyramid");
    GLuint motCs = luwesCompileShader(GL_COMPUTE_SHADER, shark_luwes::source::kMotionComp, "motion");
    GLuint outFs = luwesCompileShader(GL_FRAGMENT_SHADER, shark_luwes::source::kOutputFrag, "output");

    if (vs && pyrFs) state.luwesPyramidProg = luwesLinkProgram(vs, pyrFs, "pyramid");
    if (motCs)       state.luwesMotionProg  = luwesLinkProgram(motCs, 0, "motion");
    if (vs && outFs) state.luwesOutputProg  = luwesLinkProgram(vs, outFs, "output");

    for (GLuint sh : {vs, pyrFs, motCs, outFs}) {
        if (sh) sGL.DeleteShader(sh);
    }
    if (!state.luwesPyramidProg || !state.luwesMotionProg || !state.luwesOutputProg) {
        return false;
    }

    state.luwesPyramidParams = sGL.GetUniformLocation(state.luwesPyramidProg, "uParams");
    state.luwesMotionParams  = sGL.GetUniformLocation(state.luwesMotionProg,  "uParams");
    state.luwesOutputParams  = sGL.GetUniformLocation(state.luwesOutputProg,  "uParams");

    state.luwesAlignedW = (state.width  + kLuwesAlign - 1) / kLuwesAlign * kLuwesAlign;
    state.luwesAlignedH = (state.height + kLuwesAlign - 1) / kLuwesAlign * kLuwesAlign;
    state.luwesCur = 0;

    for (int p = 0; p < 2; ++p) {
        for (int k = 0; k < kLuwesLevels; ++k) {
            state.luwesLuma[p][k] = createStorageTexture(
                    GL_R8, state.luwesLevelW(k), state.luwesLevelH(k), GL_LINEAR);
            state.luwesLumaFb[p][k] = createAttachedFbo(state.luwesLuma[p][k]);
        }
    }
    for (int k = kLuwesFinest; k < kLuwesLevels; ++k) {
        for (int j = 0; j < 2; ++j) {
            state.luwesField[k][j] = createStorageTexture(
                    GL_RGBA16F, state.luwesLevelW(k) / 8, state.luwesLevelH(k) / 8, GL_LINEAR);
        }
    }
    state.luwesGlobal = createStorageTexture(GL_RGBA16F, 1, 1, GL_NEAREST);
    if (!state.vao) sGL.GenVertexArrays(1, &state.vao);
    if (!state.genFBO) sGL.GenFramebuffers(1, &state.genFBO);
    sGL.BindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);

    if (sGL.GetError && sGL.GetError() != GL_NO_ERROR) {
        while (sGL.GetError() != GL_NO_ERROR) {}
        ALOGE("AFME: Luwes optical-flow resource allocation failed");
        return false;
    }

    state.luwesHasHistory = false;
    state.luwesReady = true;
    ALOGI("AFME: Luwes 4-level GLES 3.2 compute optical flow ready (%dx%d, aligned %dx%d, finest %dx%d blocks)",
          state.width, state.height, state.luwesAlignedW, state.luwesAlignedH,
          state.luwesLevelW(kLuwesFinest) / 8, state.luwesLevelH(kLuwesFinest) / 8);
    return true;
}

void luwesMotionPass(const AFMEState& state, LuwesMotionPass pass, int level,
                     GLuint parentTex, GLuint inputTex, GLuint globalTex, GLuint outTex) {
    const int cur = state.luwesCur;
    const float params[16] = {
        static_cast<float>(pass),
        static_cast<float>(kLuwesSearchRadius),
        kLuwesSmoothness,
        static_cast<float>(1 << (kLuwesLevels - 1 - level)),
    };
    sGL.Uniform4fv(state.luwesMotionParams, 4, params);
    luwesBind(0, state.luwesLuma[cur][level]);
    luwesBind(1, state.luwesLuma[1 - cur][level]);
    luwesBind(2, parentTex);
    luwesBind(3, inputTex);
    luwesBind(4, globalTex);
    sGL.BindImageTexture(0, outTex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    if (pass == kLuwesGlobal) {
        sGL.DispatchCompute(1, 1, 1);
    } else {
        sGL.DispatchCompute(static_cast<GLuint>(state.luwesLevelW(level) / 8),
                            static_cast<GLuint>(state.luwesLevelH(level) / 8), 1);
    }
    sGL.MemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
}

void luwesAnalyse(AFMEState& state, bool history) {
    const int cur = state.luwesCur;
    sGL.UseProgram(state.luwesPyramidProg);
    sGL.BindVertexArray(state.vao);
    for (int k = 0; k < kLuwesLevels; ++k) {
        sGL.BindFramebuffer(GL_DRAW_FRAMEBUFFER, state.luwesLumaFb[cur][k]);
        invalidateDrawFbo(GL_COLOR_ATTACHMENT0);
        sGL.Viewport(0, 0, state.luwesLevelW(k), state.luwesLevelH(k));
        const float sw = static_cast<float>(k == 0 ? state.width : state.luwesLevelW(k - 1));
        const float sh = static_cast<float>(k == 0 ? state.height : state.luwesLevelH(k - 1));
        const float params[16] = {1.0f / sw, 1.0f / sh, k == 0 ? 1.0f : 0.0f};
        sGL.Uniform4fv(state.luwesPyramidParams, 4, params);
        luwesBind(0, k == 0 ? state.currTex : state.luwesLuma[cur][k - 1]);
        sGL.DrawArrays(GL_TRIANGLES, 0, 3);
    }
    sGL.BindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    if (!history) return;

    sGL.UseProgram(state.luwesMotionProg);
    const int top = kLuwesLevels - 1;
    const auto& f = state.luwesField;
    luwesMotionPass(state, kLuwesSearch, top, f[top][1], f[top][1], state.luwesGlobal, f[top][0]);
    luwesMotionPass(state, kLuwesMedian, top, f[top][0], f[top][0], state.luwesGlobal, f[top][1]);
    luwesMotionPass(state, kLuwesGlobal, top, f[top][0], f[top][1], f[top][0], state.luwesGlobal);
    for (int k = top - 1; k >= kLuwesFinest; --k) {
        const GLuint parent = (k + 1 == top) ? f[top][1] : f[k + 1][0];
        luwesMotionPass(state, kLuwesCandidates, k, parent, f[k][1], state.luwesGlobal, f[k][0]);
        luwesMotionPass(state, kLuwesPropagate,  k, parent, f[k][0], state.luwesGlobal, f[k][1]);
        luwesMotionPass(state, kLuwesRefine,     k, parent, f[k][1], state.luwesGlobal, f[k][0]);
        luwesMotionPass(state, kLuwesRefine,     k, parent, f[k][0], state.luwesGlobal, f[k][1]);
        luwesMotionPass(state, kLuwesMedian,     k, parent, f[k][1], state.luwesGlobal, f[k][0]);
    }
}

void luwesDraw(const AFMEState& state, GLuint dstFbo, GLuint dstTex, int mode, float t) {
    if (dstFbo == 0) {
        sGL.BindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
        invalidateDrawFbo(GL_COLOR);
    } else {
        sGL.BindFramebuffer(GL_DRAW_FRAMEBUFFER, dstFbo);
        sGL.FramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dstTex, 0);
        invalidateDrawFbo(GL_COLOR_ATTACHMENT0);
    }
    sGL.Viewport(0, 0, state.width, state.height);
    const float params[16] = {
        static_cast<float>(state.width),
        static_cast<float>(state.height),
        static_cast<float>(state.luwesAlignedW),
        static_cast<float>(state.luwesAlignedH),
        t,
        static_cast<float>(mode),
        kLuwesFieldScale,
    };
    sGL.UseProgram(state.luwesOutputProg);
    sGL.Uniform4fv(state.luwesOutputParams, 4, params);
    luwesBind(0, state.currTex);
    luwesBind(1, state.prevTex);
    luwesBind(2, state.luwesField[kLuwesFinest][0]);
    setVrsRate(GL_SHADING_RATE_2X2_PIXELS_QCOM);
    sGL.BindVertexArray(state.vao);
    sGL.DrawArrays(GL_TRIANGLES, 0, 3);
    setVrsRate(GL_SHADING_RATE_1X1_PIXELS_QCOM);
}

bool ensureGLResources(AFMEState& state) {
    if (state.glAllocated) return true;
    state.prevTex  = createTexture(state.width, state.height);
    state.currTex  = createTexture(state.width, state.height);
    state.synthTex = createTexture(state.width, state.height);
    sGL.GenFramebuffers(1, &state.readFBO);
    sGL.GenFramebuffers(1, &state.drawFBO);
    if (sGL.GenVertexArrays && !state.vao) sGL.GenVertexArrays(1, &state.vao);
    state.glAllocated = (state.prevTex && state.currTex && state.synthTex &&
                         state.readFBO && state.drawFBO);
    if (state.glAllocated) {
        ALOGI("AFME: Initialized %dx%d (prev=%u curr=%u synth=%u ownCtx=%d)",
              state.width, state.height, state.prevTex, state.currTex, state.synthTex,
              state.useOwnCtx ? 1 : 0);
    }
    return state.glAllocated;
}

ANativeWindow* lookupSurfaceWindow(EGLSurface surface, EGLConfig* outConfig = nullptr) {
    std::lock_guard<std::mutex> lock(sWindowMutex);
    auto it = sSurfaceWindows.find(surface);
    if (it == sSurfaceWindows.end()) return nullptr;
    if (outConfig) *outConfig = it->second.config;
    return it->second.window;
}

void restoreWindowTuning(EGLSurface surface, AFMEState& state) {
    if (!state.windowTuned) return;
    if (state.windowUnthrottled) {
        if (ANativeWindow* win = lookupSurfaceWindow(surface)) {
            shark_win::setProducerThrottlingEnabled(win, true);
        }
        state.windowUnthrottled = false;
    }
    state.windowTuned = false;
    state.appliedSwapInterval = -1;
}
#endif

void initState(AFMEState& state, EGLDisplay dpy, EGLSurface surface) {
    eglQuerySurface(dpy, surface, EGL_WIDTH, &state.width);
    eglQuerySurface(dpy, surface, EGL_HEIGHT, &state.height);

    if (state.width <= 0 || state.height <= 0) {
        ALOGW("AFME: Invalid surface dimensions %dx%d", state.width, state.height);
        return;
    }

    resolveGLFunctions();

    // Check both AFME extension AND basic GL functions
#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Original: state.extensionsAvailable = (sGL.ExtrapolateTex2D != nullptr && sGL.BlitFramebuffer != nullptr);
    // Allow Mode 0 (QCOM Extrapolate), Mode 1 (QCOM ME), OR Mode 2 (Luwes GLES 3.2 compute).
    state.extensionsAvailable = ((sGL.ExtrapolateTex2D != nullptr ||
                                  sGL.EstimateMotion != nullptr ||
                                  sGL.hasCompute)
                                 && sGL.BlitFramebuffer != nullptr);
    EGLConfig cfg = nullptr;
    lookupSurfaceWindow(surface, &cfg);
    if (cfg) state.eglConfig = cfg;
    state.initialized = true;
    state.hasPrevFrame = false;
    state.frameCount = 0;
    if (!state.extensionsAvailable) {
        ALOGW("AFME: Required functions not available, passthrough mode");
    }
    // Defer GL texture/FBO allocation to ensureGLResources() inside AFMEContextScope
    // once EngagementGate passes: avoids allocating VRAM on HWUI surfaces and guarantees
    // all objects live inside state.ownCtx when private EGLContext is enabled.
    return;
#else
    state.extensionsAvailable = (sGL.ExtrapolateTex2D != nullptr
                                 && sGL.BlitFramebuffer != nullptr);

    if (!state.extensionsAvailable) {
        ALOGW("AFME: Required functions not available, passthrough mode");
        state.initialized = true;
        return;
    }

    state.prevTex = createTexture(state.width, state.height);
    state.currTex = createTexture(state.width, state.height);
    state.synthTex = createTexture(state.width, state.height);

    sGL.GenFramebuffers(1, &state.readFBO);
    sGL.GenFramebuffers(1, &state.drawFBO);

    state.initialized = true;
    state.hasPrevFrame = false;
    state.frameCount = 0;

    ALOGI("AFME: Initialized %dx%d (prev=%u curr=%u synth=%u)",
          state.width, state.height, state.prevTex, state.currTex, state.synthTex);
#endif
}

void captureFramebuffer(AFMEState& state, GLuint targetTex) {
    sGL.BindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    sGL.BindFramebuffer(GL_DRAW_FRAMEBUFFER, state.drawFBO);
    sGL.FramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                             GL_TEXTURE_2D, targetTex, 0);
    sGL.BlitFramebuffer(0, 0, state.width, state.height,
                        0, 0, state.width, state.height,
                        GL_COLOR_BUFFER_BIT, GL_NEAREST);
    sGL.BindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    sGL.BindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
}

void blitTextureToFramebuffer(AFMEState& state, GLuint srcTex) {
    sGL.BindFramebuffer(GL_READ_FRAMEBUFFER, state.readFBO);
    sGL.FramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                             GL_TEXTURE_2D, srcTex, 0);
    sGL.BindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    sGL.BlitFramebuffer(0, 0, state.width, state.height,
                        0, 0, state.width, state.height,
                        GL_COLOR_BUFFER_BIT, GL_NEAREST);
    sGL.BindFramebuffer(GL_READ_FRAMEBUFFER, 0);
}

void cleanupState(AFMEState& state) {
#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] If resources live in our private EGLContext, destroying the
    // context frees every GL object inside it cleanly without touching the game's
    // context (which could hold colliding GL object IDs).
    if (state.useOwnCtx) {
        if (state.ownCtx != EGL_NO_CONTEXT && state.ownDpy != EGL_NO_DISPLAY) {
            eglDestroyContext(state.ownDpy, state.ownCtx);
        }
        state.ownCtx = EGL_NO_CONTEXT;
        state.ownDpy = EGL_NO_DISPLAY;
        state.useOwnCtx = false;
        state.ownCtxConfigured = false;
        state.ctxDecided = false;
        state.glAllocated = false;
        state.prevTex = state.currTex = state.synthTex = 0;
        state.stageTex = state.presentTex = state.genScratchTex = 0;
        state.filter = afme::Filter{};
        state.prevLumaTex = state.currLumaTex = state.mvBlockTex = 0;
        state.readFBO = state.drawFBO = state.lumaFBO = state.genFBO = 0;
        state.vao = state.lumaProg = state.warpProg = 0;
        for (int p = 0; p < 2; ++p) {
            for (int k = 0; k < kLuwesLevels; ++k) {
                state.luwesLuma[p][k] = 0;
                state.luwesLumaFb[p][k] = 0;
            }
        }
        for (int k = 0; k < kLuwesLevels; ++k) {
            state.luwesField[k][0] = state.luwesField[k][1] = 0;
        }
        state.luwesGlobal = 0;
        state.luwesPyramidProg = state.luwesMotionProg = state.luwesOutputProg = 0;
        state.initialized = false;
        state.hasPrevFrame = false;
        state.motionReady = false;
        state.motionAttempted = false;
        state.hasLumaHistory = false;
        state.luwesReady = false;
        state.luwesAttempted = false;
        state.luwesHasHistory = false;
        state.luwesCur = 0;
        state.profCapNs = state.profGenNs = state.profSwapRNs = state.profSwapSNs = state.profSpaceNs = 0;
        state.profFrames = 0;
        return;
    }
#endif
    if (sGL.DeleteTextures) {
        if (state.prevTex) { sGL.DeleteTextures(1, &state.prevTex); state.prevTex = 0; }
        if (state.currTex) { sGL.DeleteTextures(1, &state.currTex); state.currTex = 0; }
        if (state.synthTex) { sGL.DeleteTextures(1, &state.synthTex); state.synthTex = 0; }
        if (state.stageTex) { sGL.DeleteTextures(1, &state.stageTex); state.stageTex = 0; }
        if (state.presentTex) { sGL.DeleteTextures(1, &state.presentTex); state.presentTex = 0; }
        if (state.genScratchTex) { sGL.DeleteTextures(1, &state.genScratchTex); state.genScratchTex = 0; }
        state.filter.destroy();
        if (state.prevLumaTex) { sGL.DeleteTextures(1, &state.prevLumaTex); state.prevLumaTex = 0; }
        if (state.currLumaTex) { sGL.DeleteTextures(1, &state.currLumaTex); state.currLumaTex = 0; }
        if (state.mvBlockTex) { sGL.DeleteTextures(1, &state.mvBlockTex); state.mvBlockTex = 0; }
#ifdef SHARK_HYPEROS_PORT
        for (int p = 0; p < 2; ++p) {
            for (int k = 0; k < kLuwesLevels; ++k) {
                if (state.luwesLuma[p][k]) { sGL.DeleteTextures(1, &state.luwesLuma[p][k]); state.luwesLuma[p][k] = 0; }
            }
        }
        for (int k = 0; k < kLuwesLevels; ++k) {
            for (int j = 0; j < 2; ++j) {
                if (state.luwesField[k][j]) { sGL.DeleteTextures(1, &state.luwesField[k][j]); state.luwesField[k][j] = 0; }
            }
        }
        if (state.luwesGlobal) { sGL.DeleteTextures(1, &state.luwesGlobal); state.luwesGlobal = 0; }
#endif
    }
    if (sGL.DeleteFramebuffers) {
        if (state.readFBO) { sGL.DeleteFramebuffers(1, &state.readFBO); state.readFBO = 0; }
        if (state.drawFBO) { sGL.DeleteFramebuffers(1, &state.drawFBO); state.drawFBO = 0; }
        if (state.lumaFBO) { sGL.DeleteFramebuffers(1, &state.lumaFBO); state.lumaFBO = 0; }
        if (state.genFBO) { sGL.DeleteFramebuffers(1, &state.genFBO); state.genFBO = 0; }
#ifdef SHARK_HYPEROS_PORT
        for (int p = 0; p < 2; ++p) {
            for (int k = 0; k < kLuwesLevels; ++k) {
                if (state.luwesLumaFb[p][k]) { sGL.DeleteFramebuffers(1, &state.luwesLumaFb[p][k]); state.luwesLumaFb[p][k] = 0; }
            }
        }
#endif
    }
    if (sGL.DeleteVertexArrays && state.vao) {
        sGL.DeleteVertexArrays(1, &state.vao); state.vao = 0;
    }
    if (sGL.DeleteProgram) {
        if (state.lumaProg) { sGL.DeleteProgram(state.lumaProg); state.lumaProg = 0; }
        if (state.warpProg) { sGL.DeleteProgram(state.warpProg); state.warpProg = 0; }
#ifdef SHARK_HYPEROS_PORT
        if (state.luwesPyramidProg) { sGL.DeleteProgram(state.luwesPyramidProg); state.luwesPyramidProg = 0; }
        if (state.luwesMotionProg)  { sGL.DeleteProgram(state.luwesMotionProg);  state.luwesMotionProg = 0; }
        if (state.luwesOutputProg)  { sGL.DeleteProgram(state.luwesOutputProg);  state.luwesOutputProg = 0; }
#endif
    }
    state.initialized = false;
    state.hasPrevFrame = false;
    state.motionReady = false;
    state.motionAttempted = false;
    state.hasLumaHistory = false;
#ifdef SHARK_HYPEROS_PORT
    state.glAllocated = false;
    state.ctxDecided = false;
    state.luwesReady = false;
    state.luwesAttempted = false;
    state.luwesHasHistory = false;
    state.luwesCur = 0;
    state.profCapNs = state.profGenNs = state.profSwapRNs = state.profSwapSNs = state.profSpaceNs = 0;
    state.profFrames = 0;
#endif
}

// ─── Hooked EGL functions ───────────────────────────────────────────────────

EGLBoolean EGLAPIENTRY afme_eglSwapBuffers(EGLDisplay dpy, EGLSurface surface) {
    EGLFuncPointer realSwap;
    {
        std::lock_guard<std::mutex> lock(sMapMutex);
        realSwap = sFuncMap["eglSwapBuffers"];
    }

    typedef EGLBoolean (*PFNEGLSWAPBUFFERSPROC)(EGLDisplay, EGLSurface);
    auto nextSwap = reinterpret_cast<PFNEGLSWAPBUFFERSPROC>(realSwap);

#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Pure passthrough for non-armed processes
    if (!afme::isProcessArmed()) {
        return nextSwap(dpy, surface);
    }
#endif

    static uint64_t sPresentCount = 0;
    if ((sPresentCount++ % afme::kPollInterval) == 0) {
        afme::config().poll();
        afme::pollFilterProps();
    } else if (afme::filterLive()) {
        // GameSpace has the filter panel open: follow every slider movement.
        afme::pollFilterProps();
    }

    if (!afme::config().enabled.load(std::memory_order_relaxed)) {
#ifdef SHARK_HYPEROS_PORT
        {
            std::lock_guard<std::mutex> lock(sStateMutex);
            auto it = sStates.find(surface);
            if (it != sStates.end() && it->second.windowTuned) {
                restoreWindowTuning(surface, it->second);
            }
        }
#endif
        return nextSwap(dpy, surface);
    }

    AFMEState* state;
    {
        std::lock_guard<std::mutex> lock(sStateMutex);
        state = &sStates[surface];
    }

    if (!state->initialized) {
        initState(*state, dpy, surface);
    }

    if (!state->extensionsAvailable) {
        return nextSwap(dpy, surface);
    }

    // Check for surface resize
    GLint curW, curH;
    eglQuerySurface(dpy, surface, EGL_WIDTH, &curW);
    eglQuerySurface(dpy, surface, EGL_HEIGHT, &curH);
    if (curW != state->width || curH != state->height) {
        ALOGI("AFME: Surface resized %dx%d -> %dx%d",
              state->width, state->height, curW, curH);
        cleanupState(*state);
        initState(*state, dpy, surface);
    }

    // ═══ AFME Frame Generation Pipeline ═══

    const int64_t nowNs = afme::nowNs();

    // Is this surface a game render loop, or the Activity's HWUI window behind
    // a SurfaceView game? Both layers are armed for the package because which
    // graphics API a game presents with is not knowable before it runs, so this
    // layer does get loaded into Vulkan games — where accelerating the only EGL
    // surface in the process would be pure waste.
    if (!state->gate.check(nowNs, state->width, state->height)) {
        return nextSwap(dpy, surface);
    }

#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Phase 14 (v0.5):
    // 1. Mark this thread as the engaged GLES game present thread (for per-draw VRS).
    // 2. Measure the real display refresh cycle duration via ANativeWindow::perform(23).
    // 3. Tune BufferQueue once upon engagement:
    //    - Expand buffer pool to 7 buffers (clamped to MAX_BUFFER_COUNT).
    //    - Disable Android 17 producer throttling (ANativeWindow_setProducerThrottlingEnabled(false))
    //      so swap #2 (synth) never stalls waiting for swap #1 (real) on GPU.
    //    - Choose swapInterval: if unthrottled succeeded -> swapInterval=1 (sync FIFO: throttling
    //      disable takes effect AND generated frames are never dropped by async queue); if OS < API 37
    //      (unthrottle unavailable) -> swapInterval=0 (v0.4.2 unlock). Overridable via persist.sys.afme.swap_interval.
    tGamePresents = true;
    ANativeWindow* surfWin = lookupSurfaceWindow(surface);
    if (surfWin && (nowNs - state->refreshCheckedNs > kRefreshCheckNs || state->measuredRefreshNs <= 0)) {
        int64_t rns = 0;
        if (shark_win::getRefreshCycleDuration(surfWin, &rns) && rns > 0) {
            // [SHARK-PATCH] v2.6-nexus Rev.4: Adopt measured refresh cycle smoothly without calling
            // pacer.reset() — resetting EMAs/spacingScale on HyperOS VRR/LTPO shifts caused 50-frame
            // spacing collapse and 60Hz passthrough deadlocks.
            state->measuredRefreshNs = rns;
        }
        state->refreshCheckedNs = nowNs;
    }
    if (!state->windowTuned) {
        state->windowTuned = true;
        int appliedBufs = 0;
        if (surfWin && afme::config().glUnthrottle.load(std::memory_order_relaxed)) {
            shark_win::setBufferCount(surfWin, kWindowBuffers, &appliedBufs);
            state->windowUnthrottled = shark_win::setProducerThrottlingEnabled(surfWin, false);
        }
        const int siOverride = afme::config().swapInterval.load(std::memory_order_relaxed);
        const int targetSi = (siOverride >= 0) ? siOverride
                                               : (state->windowUnthrottled ? 1 : 0);
        state->appliedSwapInterval = targetSi;
        EGLFuncPointer realSwapInterval = nullptr;
        {
            std::lock_guard<std::mutex> lock(sMapMutex);
            auto it = sFuncMap.find("eglSwapInterval");
            if (it != sFuncMap.end()) realSwapInterval = it->second;
        }
        typedef EGLBoolean (*PFNEGLSWAPINTERVAL)(EGLDisplay, EGLint);
        EGLBoolean ok = EGL_FALSE;
        if (realSwapInterval) {
            ok = reinterpret_cast<PFNEGLSWAPINTERVAL>(realSwapInterval)(dpy, targetSi);
        } else {
            ok = eglSwapInterval(dpy, targetSi);
        }
        if (surfWin && ok != EGL_TRUE) {
            shark_win::setSwapInterval(surfWin, targetSi);
        }
        const int measuredHz = state->measuredRefreshNs > 0
                ? static_cast<int>((1000000000LL + state->measuredRefreshNs / 2) / state->measuredRefreshNs)
                : 0;
        ALOGI("AFME: Engaged surface tuned (win=%p unthrottle=%d buffers=%d swapInterval=%d ok=%d measuredHz=%d)",
              surfWin, state->windowUnthrottled ? 1 : 0, appliedBufs, targetSi, (int)ok, measuredHz);
    }
#endif

    // Every swap the game makes is a real frame, whether or not we end up
    // generating from it. Counting it only on the generating path would report
    // real=0 for the whole time the panel has no headroom.
    state->stats.addReal();

    const int mult = afme::config().multiplier.load(std::memory_order_relaxed);
#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] v2.6-nexus Rev.4: Guard against HyperOS VRR/LTPO stepping down to 60/90Hz
    // during menus/loading screens. Keep staged ceiling when FG is enabled and stagedHz >= 90Hz.
    const int stagedHz = afme::config().displayHz.load(std::memory_order_relaxed);
    const int measuredHz = (state->measuredRefreshNs > 0)
            ? static_cast<int>((1000000000LL + state->measuredRefreshNs / 2) / state->measuredRefreshNs)
            : 0;
    const bool fgEnabledProp = afme::config().fg.load(std::memory_order_relaxed);
    const int hz = (measuredHz > 0)
            ? ((fgEnabledProp && stagedHz >= 90 && stagedHz > measuredHz) ? stagedHz : measuredHz)
            : stagedHz;
#else
    const int hz = afme::config().displayHz.load(std::memory_order_relaxed);
#endif
    const afme::Pacer::Tier tier = state->pacer.beginPresent(nowNs, mult, hz);

    // Frame generation and the color filter are independent features: a
    // filter-only session is legitimate, and generation must not be a
    // precondition for grading.
    const bool fgOn = afme::config().fg.load(std::memory_order_relaxed);
    const int numGenFrames = fgOn ? tier.numGen : 0;

    const afme::FilterStack fp = afme::filterStack();
    const bool filterOn = afme::filterEnabled() && !fp.empty() &&
                          !state->filter.failed();
    // Screen-space effects must run AFTER generation on every present, or the
    // motion field warps them off the screen and the grain is read as motion.
    bool stageB = filterOn && fp.hasScreenSpace();

    if (numGenFrames == 0 && !filterOn) {
        // Nothing to do: the game already fills the panel and no grade is set.
        state->hasPrevFrame = false;
        state->hasLumaHistory = false;
#ifdef SHARK_HYPEROS_PORT
        state->luwesHasHistory = false;
#endif
        state->pacer.abortPresent(nowNs);
        state->stats.publish(nowNs);
        return nextSwap(dpy, surface);
    }

    const int method = afme::config().method.load(std::memory_order_relaxed);

    // Everything below rewrites GL state the game owns. Save it once here and
    // restore it once before handing control back: the game cannot issue a draw
    // while we are inside its eglSwapBuffers, so there is no need to round-trip
    // the state around each present — and a save is ~13 glGet* calls, which
    // some drivers resolve by syncing with the GPU.
#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Phase 14 (v0.5): Private GLES 3.2 EGLContext + GPU fence sync
    // (auto-falls back to GLStateGuard if private context unavailable or disabled).
    const int64_t tCap0 = afme::nowNs();
    AFMEContextScope ctxScope(*state, dpy, surface);
    if (!ensureGLResources(*state)) {
        ctxScope.restore();
        state->pacer.abortPresent(nowNs);
        state->stats.publish(nowNs);
        return nextSwap(dpy, surface);
    }
#else
    GLStateGuard guard;
    guard.save();
    guard.neutralize();
#endif

    // Step 1: Capture the current frame, grading it on the way in when the
    // filter is on. The grade lands in currTex, so it reaches BOTH the real
    // frame (blitted back to the backbuffer just below) and every synthetic
    // frame generated from currTex — one pass per real frame at any multiplier.
    if (filterOn) {
        if (!state->stageTex) {
            state->stageTex = createTexture(state->width, state->height);
        }
        if (stageB && !state->presentTex) {
            state->presentTex = createTexture(state->width, state->height);
            if (!state->presentTex) stageB = false;
        }
        initFilterGl();
        if (state->stageTex && state->filter.init(sFilterGl)) {
            captureFramebuffer(*state, state->stageTex);
            state->filter.applyStageA(state->stageTex, state->currTex,
                                      state->width, state->height, fp);
            if (stageB) {
                state->filter.applyStageB(state->currTex, state->presentTex,
                                          state->width, state->height, fp,
                                          state->frameCount);
                blitTextureToFramebuffer(*state, state->presentTex);
            } else {
                blitTextureToFramebuffer(*state, state->currTex);
            }
        } else {
            stageB = false;
            captureFramebuffer(*state, state->currTex);
        }
    } else {
        captureFramebuffer(*state, state->currTex);
    }
#ifdef SHARK_HYPEROS_PORT
    const int64_t tCap1 = afme::nowNs();
    state->profCapNs += (tCap1 - tCap0);
#endif

    // Filter-only session: the graded frame is already in the backbuffer, so
    // present it and skip everything generation-related.
    if (numGenFrames == 0) {
        drainGLErrors(*state, "filter");
#ifdef SHARK_HYPEROS_PORT
        EGLBoolean filterRes = nextSwap(dpy, surface);
        ctxScope.restore();
        state->hasPrevFrame = false;
        state->hasLumaHistory = false;
        state->luwesHasHistory = false;
        state->pacer.abortPresent(nowNs);
        state->stats.publish(nowNs);
        return filterRes;
#else
        guard.restore();
        state->hasPrevFrame = false;
        state->hasLumaHistory = false;
        state->pacer.abortPresent(nowNs);
        state->stats.publish(nowNs);
        return nextSwap(dpy, surface);
#endif
    }

    // Lazily bring up the motion-estimation / Luwes compute path the first time
    // it is asked for. If it cannot be built we degrade cleanly along the
    // capability ladder rather than dropping frame generation altogether.
#ifdef SHARK_HYPEROS_PORT
    enum ActiveEngine { kEngNone = -1, kEngExtrap = 0, kEngMotion = 1, kEngLuwes = 2 };
    ActiveEngine engine = kEngNone;
    auto tryMotion = [&]() -> bool {
        if (!state->motionReady && !state->motionAttempted) initMotionEstimation(*state);
        return state->motionReady;
    };
    auto tryLuwes = [&]() -> bool {
        if (!state->luwesReady && !state->luwesAttempted) initLuwesFlow(*state);
        return state->luwesReady;
    };

    if (method == afme::kLuwesFlow) {
        if (tryLuwes())                  engine = kEngLuwes;
        else if (tryMotion())            engine = kEngMotion;
        else if (sGL.ExtrapolateTex2D)   engine = kEngExtrap;
    } else if (method == afme::kMotion) {
        if (tryMotion())                 engine = kEngMotion;
        else if (tryLuwes())             engine = kEngLuwes;
        else if (sGL.ExtrapolateTex2D)   engine = kEngExtrap;
    } else {
        if (sGL.ExtrapolateTex2D)        engine = kEngExtrap;
        else if (tryMotion())            engine = kEngMotion;
        else if (tryLuwes())             engine = kEngLuwes;
    }

    if (engine == kEngNone) {
        ctxScope.restore();
        state->pacer.abortPresent(nowNs);
        state->stats.publish(nowNs);
        return nextSwap(dpy, surface);
    }
    const bool useMotion = (engine == kEngMotion);
    const bool useLuwes  = (engine == kEngLuwes);
    const bool useInterp = useLuwes && afme::config().interpolate.load(std::memory_order_relaxed);
#else
    bool useMotion = false;
    if (method == afme::kMotion) {
        if (!state->motionReady && !state->motionAttempted) {
            initMotionEstimation(*state);
        }
        useMotion = state->motionReady;
    }
#endif

    // Step 2: For motion / Luwes paths, derive this frame's luminance & flow
    // while the real frame is still the newest thing we have. Runs once per
    // real frame regardless of multiplier, so 3x/4x do not pay extra estimation.
#ifdef SHARK_HYPEROS_PORT
    const int64_t tMe0 = afme::nowNs();
    if (useMotion) {
        updateLuma(*state);
        if (state->hasLumaHistory) {
            sGL.EstimateMotion(state->prevLumaTex, state->currLumaTex,
                               state->mvBlockTex);
        }
    } else if (useLuwes) {
        luwesAnalyse(*state, state->luwesHasHistory);
    }
    const int64_t tSwapR0 = afme::nowNs();
    state->profGenNs += (tSwapR0 - tMe0);

    const bool canGenerate = state->hasPrevFrame &&
                             ((!useMotion || state->hasLumaHistory) &&
                              (!useLuwes  || state->luwesHasHistory));
    EGLBoolean result = EGL_TRUE;

    if (useInterp && canGenerate) {
        // [SHARK-PATCH] True Interpolation (Luwes mode=1): emit synth frames at phases
        // 1/(N+1)..N/(N+1) blending prev->curr FIRST, then redraw & present REAL frame last!
        state->pacer.anchorReal(tSwapR0);
        for (int i = 0; i < numGenFrames; i++) {
            const float phase = (float)(i + 1) / (float)(numGenFrames + 1);
            const int64_t tGen0 = afme::nowNs();
            if (!stageB) {
                luwesDraw(*state, 0, 0, /*mode=interpolate*/1, phase);
            } else {
                luwesDraw(*state, state->genFBO, state->synthTex, /*mode=interpolate*/1, phase);
                GLuint presentSrc = state->synthTex;
                if (!state->genScratchTex) {
                    state->genScratchTex = createTexture(state->width, state->height);
                }
                if (state->genScratchTex) {
                    state->filter.applyStageB(state->synthTex, state->genScratchTex,
                                              state->width, state->height, fp,
                                              (uint64_t)state->frameCount * 8u + (uint64_t)i);
                    presentSrc = state->genScratchTex;
                }
                blitTextureToFramebuffer(*state, presentSrc);
            }
            const int64_t tSpace0 = afme::nowNs();
            state->profGenNs += (tSpace0 - tGen0);
            state->pacer.spaceSynth(i, numGenFrames, /*realFirst=*/false);
            const int64_t tSwapS0 = afme::nowNs();
            state->profSpaceNs += (tSwapS0 - tSpace0);
            nextSwap(dpy, surface);
            const int64_t tSwapS1 = afme::nowNs();
            state->profSwapSNs += (tSwapS1 - tSwapS0);
            state->stats.addGen();
        }
        // Restore held real frame into FBO 0 and present at interval tail slot
        const int64_t tRealDraw0 = afme::nowNs();
        blitTextureToFramebuffer(*state, (filterOn && stageB && state->presentTex)
                                         ? state->presentTex : state->currTex);
        const int64_t tTailSpace0 = afme::nowNs();
        state->profGenNs += (tTailSpace0 - tRealDraw0);
        state->pacer.spaceRealTail(numGenFrames);
        const int64_t tRealSwap0 = afme::nowNs();
        state->profSpaceNs += (tRealSwap0 - tTailSpace0);
        result = nextSwap(dpy, surface);
        const int64_t tRealSwap1 = afme::nowNs();
        state->profSwapRNs += (tRealSwap1 - tRealSwap0);
        if (result != EGL_TRUE) {
            ctxScope.restore();
            return result;
        }
    } else {
        // Step 3: Present the REAL frame first (zero added input latency)
        result = nextSwap(dpy, surface);
        const int64_t tSwapR1 = afme::nowNs();
        state->profSwapRNs += (tSwapR1 - tSwapR0);
        if (result != EGL_TRUE) {
            ctxScope.restore();
            return result;
        }
        state->pacer.anchorReal(tSwapR1);

        // Step 4: If we have a previous frame, synthesize and present.
        if (canGenerate) {
            const float userFactor =
                    afme::config().factorOverride.load(std::memory_order_relaxed);
            for (int i = 0; i < numGenFrames; i++) {
                float autoFactor = (float)(i + 1) / (float)(numGenFrames + 1);
                float factor = (userFactor > 0.0f) ? autoFactor * userFactor : autoFactor;

                const int64_t tGen0 = afme::nowNs();
                if (useLuwes && !stageB) {
                    luwesDraw(*state, 0, 0, /*mode=extrapolate*/0, factor);
                } else if (useMotion && !stageB) {
                    // [SHARK-PATCH] Render warp directly into default FBO 0 at HW VRS 2x2
                    // with GMEM invalidation: skips synthTex write + glBlitFramebuffer copy.
                    sGL.ActiveTexture(GL_TEXTURE0);
                    sGL.BindTexture(GL_TEXTURE_2D, state->currTex);
                    sGL.ActiveTexture(GL_TEXTURE1);
                    sGL.BindTexture(GL_TEXTURE_2D, state->mvBlockTex);
                    sGL.UseProgram(state->warpProg);
                    if (state->warpCurrLoc >= 0)   sGL.Uniform1i(state->warpCurrLoc, 0);
                    if (state->warpMVLoc >= 0)     sGL.Uniform1i(state->warpMVLoc, 1);
                    const float mvW = (float)state->lumaW;
                    const float mvH = (float)state->lumaH;
                    if (state->warpSizeLoc >= 0)   sGL.Uniform2f(state->warpSizeLoc, mvW, mvH);
                    if (state->warpFactorLoc >= 0) sGL.Uniform1f(state->warpFactorLoc, factor);
                    if (state->warpMaxMVLoc >= 0) {
                        float diag = std::sqrt(mvW * mvW + mvH * mvH);
                        sGL.Uniform1f(state->warpMaxMVLoc, diag * 0.12f);
                    }
                    sGL.BindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
                    invalidateDrawFbo(GL_COLOR);
                    sGL.Viewport(0, 0, state->width, state->height);
                    setVrsRate(GL_SHADING_RATE_2X2_PIXELS_QCOM);
                    sGL.BindVertexArray(state->vao);
                    sGL.DrawArrays(GL_TRIANGLES, 0, 3);
                    setVrsRate(GL_SHADING_RATE_1X1_PIXELS_QCOM);
                } else {
                    if (useLuwes) {
                        luwesDraw(*state, state->genFBO, state->synthTex, /*mode=extrapolate*/0, factor);
                    } else if (useMotion) {
                        warpFrame(*state, factor);
                    } else {
                        sGL.ExtrapolateTex2D(state->prevTex, state->currTex,
                                             state->synthTex, factor);
                    }
                    GLuint presentSrc = state->synthTex;
                    if (stageB) {
                        if (!state->genScratchTex) {
                            state->genScratchTex =
                                    createTexture(state->width, state->height);
                        }
                        if (state->genScratchTex) {
                            state->filter.applyStageB(
                                    state->synthTex, state->genScratchTex,
                                    state->width, state->height, fp,
                                    (uint64_t)state->frameCount * 8u + (uint64_t)i);
                            presentSrc = state->genScratchTex;
                        }
                    }
                    blitTextureToFramebuffer(*state, presentSrc);
                }
                const int64_t tSpace0 = afme::nowNs();
                state->profGenNs += (tSpace0 - tGen0);
                state->pacer.spaceSynth(i, numGenFrames, /*realFirst=*/true);
                const int64_t tSwapS0 = afme::nowNs();
                state->profSpaceNs += (tSwapS0 - tSpace0);
                result = nextSwap(dpy, surface);
                const int64_t tSwapS1 = afme::nowNs();
                state->profSwapSNs += (tSwapS1 - tSwapS0);
                state->stats.addGen();
            }
        }
    }

    drainGLErrors(*state, useLuwes ? "luwes path" : (useMotion ? "motion path" : "extrapolate path"));
    ctxScope.restore();
#else
    if (useMotion) {
        updateLuma(*state);
        if (state->hasLumaHistory) {
            sGL.EstimateMotion(state->prevLumaTex, state->currLumaTex,
                               state->mvBlockTex);
        }
    }

    // Step 3: Present the REAL frame first (low latency)
    EGLBoolean result = nextSwap(dpy, surface);
    if (result != EGL_TRUE) {
        guard.restore();
        return result;
    }
    // Anchor for spacing the synthetic frames that follow.
    state->pacer.anchorReal(afme::nowNs());

    // Step 4: If we have a previous frame, synthesize and present.
    // The motion path additionally needs a luma history to have an MV field.
    const bool canGenerate = state->hasPrevFrame &&
                             (!useMotion || state->hasLumaHistory);
    if (canGenerate) {
        const float userFactor =
                afme::config().factorOverride.load(std::memory_order_relaxed);

        for (int i = 0; i < numGenFrames; i++) {
            float autoFactor = (float)(i + 1) / (float)(numGenFrames + 1);
            float factor = (userFactor > 0.0f) ? autoFactor * userFactor : autoFactor;

            if (useMotion) {
                warpFrame(*state, factor);
            } else {
                sGL.ExtrapolateTex2D(state->prevTex, state->currTex,
                                     state->synthTex, factor);
            }

            GLuint presentSrc = state->synthTex;
            if (stageB) {
                if (!state->genScratchTex) {
                    state->genScratchTex =
                            createTexture(state->width, state->height);
                }
                if (state->genScratchTex) {
                    state->filter.applyStageB(
                            state->synthTex, state->genScratchTex,
                            state->width, state->height, fp,
                            (uint64_t)state->frameCount * 8u + (uint64_t)i);
                    presentSrc = state->genScratchTex;
                }
            }

            blitTextureToFramebuffer(*state, presentSrc);
            state->pacer.spaceSynth(i, numGenFrames, /*realFirst=*/true);
            result = nextSwap(dpy, surface);
            state->stats.addGen();
        }
    }

    drainGLErrors(*state, useMotion ? "motion path" : "extrapolate path");
    guard.restore();
#endif

    // Step 5: Rotate history (no data copy)
    GLuint tmp = state->prevTex;
    state->prevTex = state->currTex;
    state->currTex = tmp;
    state->hasPrevFrame = true;

    if (useMotion) {
        std::swap(state->prevLumaTex, state->currLumaTex);
        state->hasLumaHistory = true;
    }
#ifdef SHARK_HYPEROS_PORT
    if (useLuwes) {
        state->luwesCur = 1 - state->luwesCur;
        state->luwesHasHistory = true;
    }
#endif

    state->frameCount++;

    const int64_t endNs = afme::nowNs();
    state->stats.publish(endNs);

#ifdef SHARK_HYPEROS_PORT
    state->profFrames++;
    if ((state->frameCount % 300) == 0 && state->profFrames > 0) {
        const double inv = 1.0 / ((double)state->profFrames * 1e6);
        const char* methodTag = useLuwes ? (useInterp ? "luwes-interp" : "luwes-extrap")
                                         : (useMotion ? "motion" : "extrapolate");
        ALOGI("AFME: %u frames (%dx, %d gen/f, method=%s, ownCtx=%d, unthr=%d, %dHz) [%dx%d] "
              "perf(ms): cap=%.2f gen=%.2f swapR=%.2f space=%.2f swapS=%.2f",
              state->frameCount, mult, numGenFrames, methodTag,
              state->useOwnCtx ? 1 : 0, state->windowUnthrottled ? 1 : 0, hz,
              state->width, state->height,
              state->profCapNs * inv, state->profGenNs * inv,
              state->profSwapRNs * inv, state->profSpaceNs * inv,
              state->profSwapSNs * inv);
        state->profCapNs = state->profGenNs = state->profSwapRNs = state->profSwapSNs = state->profSpaceNs = 0;
        state->profFrames = 0;
    }
    const int64_t vsyncNs = (state->measuredRefreshNs > 0 && hz == measuredHz)
            ? state->measuredRefreshNs
            : (1000000000LL / (int64_t)(hz > 0 ? hz : 60));
#else
    if ((state->frameCount % 300) == 0) {
        ALOGI("AFME: %u frames generated (%dx mode, %d gen/frame, method=%s) "
              "[%dx%d]",
              state->frameCount, mult, numGenFrames,
              useMotion ? "motion" : "extrapolate",
              state->width, state->height);
    }
    const int64_t vsyncNs = 1000000000LL / (int64_t)(hz > 0 ? hz : 60);
#endif

    // Lock the game to (numGen+1) vsync slots so total presents fill every
    // slot. Without this the base rate floats, and a base that straddles a tier
    // boundary flips the display cadence every few seconds — which is exactly
    // the stutter the Vulkan layer was fixed for in v6. This layer had no
    // limiter at all until the control law became shared.
    state->pacer.endPresent(endNs, numGenFrames, tier.paceable, vsyncNs);
#ifdef SHARK_HYPEROS_PORT
    shark::safety::onPresent();
#endif

    return result;
}

#ifdef SHARK_HYPEROS_PORT
// [SHARK-PATCH] Phase 14 (v0.5): Capture ANativeWindow* + EGLConfig on window surface
// creation so engaged surfaces can tune BufferQueue (unthrottle + 7 buffers + refresh Hz)
// and create an isolated GLES 3.2 EGLContext.
void recordSurfaceWindow(EGLSurface surf, EGLConfig config, ANativeWindow* win) {
    if (surf == EGL_NO_SURFACE || !shark_win::isValidWindow(win)) return;
    ANativeWindow_acquire(win);
    std::lock_guard<std::mutex> lock(sWindowMutex);
    auto it = sSurfaceWindows.find(surf);
    if (it != sSurfaceWindows.end() && it->second.window) {
        ANativeWindow_release(it->second.window);
    }
    sSurfaceWindows[surf] = SurfaceWindowInfo{win, config};
}

EGLSurface EGLAPIENTRY afme_eglCreateWindowSurface(
        EGLDisplay dpy, EGLConfig config, EGLNativeWindowType win, const EGLint* attrib_list) {
    EGLFuncPointer realFn;
    {
        std::lock_guard<std::mutex> lock(sMapMutex);
        realFn = sFuncMap["eglCreateWindowSurface"];
    }
    typedef EGLSurface (*PFN)(EGLDisplay, EGLConfig, EGLNativeWindowType, const EGLint*);
    EGLSurface surf = reinterpret_cast<PFN>(realFn)(dpy, config, win, attrib_list);
    recordSurfaceWindow(surf, config, reinterpret_cast<ANativeWindow*>(win));
    return surf;
}

EGLSurface EGLAPIENTRY afme_eglCreatePlatformWindowSurface(
        EGLDisplay dpy, EGLConfig config, void* native_window, const EGLAttrib* attrib_list) {
    EGLFuncPointer realFn;
    {
        std::lock_guard<std::mutex> lock(sMapMutex);
        realFn = sFuncMap["eglCreatePlatformWindowSurface"];
    }
    typedef EGLSurface (*PFN)(EGLDisplay, EGLConfig, void*, const EGLAttrib*);
    EGLSurface surf = reinterpret_cast<PFN>(realFn)(dpy, config, native_window, attrib_list);
    recordSurfaceWindow(surf, config, reinterpret_cast<ANativeWindow*>(native_window));
    return surf;
}

EGLSurface EGLAPIENTRY afme_eglCreatePlatformWindowSurfaceEXT(
        EGLDisplay dpy, EGLConfig config, void* native_window, const EGLint* attrib_list) {
    EGLFuncPointer realFn;
    {
        std::lock_guard<std::mutex> lock(sMapMutex);
        realFn = sFuncMap["eglCreatePlatformWindowSurfaceEXT"];
    }
    typedef EGLSurface (*PFN)(EGLDisplay, EGLConfig, void*, const EGLint*);
    EGLSurface surf = reinterpret_cast<PFN>(realFn)(dpy, config, native_window, attrib_list);
    recordSurfaceWindow(surf, config, reinterpret_cast<ANativeWindow*>(native_window));
    return surf;
}
#endif

EGLBoolean EGLAPIENTRY afme_eglDestroySurface(EGLDisplay dpy, EGLSurface surface) {
    {
        std::lock_guard<std::mutex> lock(sStateMutex);
        auto it = sStates.find(surface);
        if (it != sStates.end()) {
#ifdef SHARK_HYPEROS_PORT
            restoreWindowTuning(surface, it->second);
#endif
            cleanupState(it->second);
            sStates.erase(it);
#ifdef SHARK_HYPEROS_PORT
            shark::safety::disarmAll();
#endif
            ALOGI("AFME: Cleaned up state for surface %p", surface);
        }
    }
#ifdef SHARK_HYPEROS_PORT
    {
        std::lock_guard<std::mutex> lock(sWindowMutex);
        auto it = sSurfaceWindows.find(surface);
        if (it != sSurfaceWindows.end()) {
            if (it->second.window) ANativeWindow_release(it->second.window);
            sSurfaceWindows.erase(it);
        }
    }
#endif

    EGLFuncPointer realDestroy;
    {
        std::lock_guard<std::mutex> lock(sMapMutex);
        realDestroy = sFuncMap["eglDestroySurface"];
    }
    typedef EGLBoolean (*PFNEGLDESTROYSURF)(EGLDisplay, EGLSurface);
    return reinterpret_cast<PFNEGLDESTROYSURF>(realDestroy)(dpy, surface);
}

EGLBoolean EGLAPIENTRY afme_eglSwapInterval(EGLDisplay dpy, EGLint interval) {
    EGLFuncPointer realSwapInterval;
    {
        std::lock_guard<std::mutex> lock(sMapMutex);
        realSwapInterval = sFuncMap["eglSwapInterval"];
    }
    typedef EGLBoolean (*PFNEGLSWAPINTERVAL)(EGLDisplay, EGLint);
    auto next = reinterpret_cast<PFNEGLSWAPINTERVAL>(realSwapInterval);

    if (afme::config().enabled.load(std::memory_order_relaxed)) {
#ifdef SHARK_HYPEROS_PORT
        // [SHARK-PATCH] Phase 14 (v0.5): When Android 17 producer-throttling disable
        // is available (sync FIFO mode), keep swapInterval=1 so generated frames are
        // never dropped by an async queue; on Android <17 (or explicit override=0),
        // unlock to swapInterval=0 as in v0.4.2.
        const int siOverride = afme::config().swapInterval.load(std::memory_order_relaxed);
        if (siOverride >= 0) {
            return next(dpy, siOverride);
        }
        const bool canUnthrottle = afme::config().glUnthrottle.load(std::memory_order_relaxed) &&
                                   (shark_win::resolveSetProducerThrottling() != nullptr);
        if (canUnthrottle) {
            return next(dpy, interval < 1 ? 1 : 1);
        }
#endif
        if (interval > 0) {
            ALOGD("AFME: Overriding swap interval %d -> 0 for frame gen", interval);
            return next(dpy, 0);
        }
    }
    return next(dpy, interval);
}

// ─── Anisotropic filtering override ─────────────────────────────────────────
//
// There is no driver property for AF on Adreno. Both user-mode drivers were
// dumped off the device and searched: libGLESv2_adreno.so mentions anisotropy
// exactly once, as the extension name string, and reads no property that could
// carry a level; vulkan.adreno.so has no anisotropy string at all. So the only
// place the override CAN happen is where the state is set — here, in the layer
// that already sits in front of the game's GL calls.
//
// Every mipmapped texture the game creates gets its anisotropy raised, and a
// *_MIPMAP_NEAREST min filter is promoted to *_MIPMAP_LINEAR so the mip
// transition is smooth enough for the extra taps to be worth anything. The
// magnification half of the filter is left exactly as the game set it, so
// point-sampled art stays point-sampled.
//
// Only mipmapped filters are touched. That is deliberate: it excludes render
// targets, UI atlases, lookup tables and GL_TEXTURE_EXTERNAL_OES — none of which
// have mips, and none of which anisotropy could improve.

#ifndef GL_TEXTURE_MAX_ANISOTROPY_EXT
#define GL_TEXTURE_MAX_ANISOTROPY_EXT 0x84FE
#endif
#ifndef GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT
#define GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT 0x84FF
#endif

std::once_flag sGlResolveOnce;
std::atomic<int> sAfDriverMax{-1};   // -1 = not probed, 0 = unsupported

/**
 * Highest tap count the driver accepts, or 0 when AF is unavailable.
 *
 * The extension string is checked BEFORE the limit query: asking glGetIntegerv
 * for an unsupported enum would push GL_INVALID_ENUM into the app's error queue,
 * and a game that checks glGetError would see a failure it did not cause.
 */
int afDriverMax() {
    const int cached = sAfDriverMax.load(std::memory_order_relaxed);
    if (cached >= 0) return cached;

    int taps = 0;
    if (sGL.GetString && sGL.GetIntegerv) {
        const char* ext = reinterpret_cast<const char*>(sGL.GetString(GL_EXTENSIONS));
        if (ext && strstr(ext, "GL_EXT_texture_filter_anisotropic")) {
            GLint maxTaps = 0;
            sGL.GetIntegerv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &maxTaps);
            if (maxTaps > 1) taps = (int)maxTaps;
        }
    }
    sAfDriverMax.store(taps, std::memory_order_relaxed);
    ALOGI("AFME: anisotropic filtering %s (driver max %dx)",
          taps ? "available" : "NOT available", taps);
    return taps;
}

/** Taps to force, or 0 to leave this call alone. */
int afTapsFor(GLenum pname, GLint filter) {
    if (pname != GL_TEXTURE_MIN_FILTER) return 0;
    const int want = afme::config().af.load(std::memory_order_relaxed);
    if (want <= 0) return 0;
    switch (filter) {
        case GL_NEAREST_MIPMAP_NEAREST:
        case GL_NEAREST_MIPMAP_LINEAR:
        case GL_LINEAR_MIPMAP_NEAREST:
        case GL_LINEAR_MIPMAP_LINEAR:
            break;
        default:
            return 0;   // no mips: nothing for anisotropy to sample
    }
    // Resolving here rather than at first present: games build most of their
    // textures before the first frame, so the hook fires first.
    std::call_once(sGlResolveOnce, [] { resolveGLFunctions(); });
    const int driverMax = afDriverMax();
    if (driverMax <= 1) return 0;
    return want < driverMax ? want : driverMax;
}

/** Trilinear equivalent of a mip filter, preserving the in-mip component. */
GLint afSmoothMipFilter(GLint filter) {
    switch (filter) {
        case GL_NEAREST_MIPMAP_NEAREST: return GL_NEAREST_MIPMAP_LINEAR;
        case GL_LINEAR_MIPMAP_NEAREST:  return GL_LINEAR_MIPMAP_LINEAR;
        default:                        return filter;
    }
}

// Next-in-chain pointers for the AF, LOD bias & per-draw VRS hooks, cached at layer setup.
// The generic sFuncMap path takes a mutex and hashes a string; these sit on the app's
// texture-setup and draw hot paths.
enum AfProc {
    kTexParamI,
    kTexParamF,
    kSamplerParamI,
    kSamplerParamF,
#ifdef SHARK_HYPEROS_PORT
    kTexParamIv,
    kTexParamFv,
    kSamplerParamIv,
    kSamplerParamFv,
    kGlEnable,
    kGlDisable,
#endif
    kAfProcCount
};
std::atomic<void*> sAfNext[kAfProcCount]{};

/** Record a next-in-chain pointer if `name` is one of the hot-path GL hooks. */
void cacheAfNext(const char* name, EGLFuncPointer next) {
    static const char* const kNames[kAfProcCount] = {
        "glTexParameteri", "glTexParameterf",
        "glSamplerParameteri", "glSamplerParameterf",
#ifdef SHARK_HYPEROS_PORT
        "glTexParameteriv", "glTexParameterfv",
        "glSamplerParameteriv", "glSamplerParameterfv",
        "glEnable", "glDisable",
#endif
    };
    for (int i = 0; i < kAfProcCount; ++i) {
        if (!strcmp(name, kNames[i])) {
            sAfNext[i].store(reinterpret_cast<void*>(next), std::memory_order_relaxed);
            return;
        }
    }
}

template <typename T>
T afNext(AfProc which) {
    return reinterpret_cast<T>(sAfNext[which].load(std::memory_order_relaxed));
}

#ifdef SHARK_HYPEROS_PORT
bool isMipFilter(GLint filter) {
    switch (filter) {
        case GL_NEAREST_MIPMAP_NEAREST:
        case GL_NEAREST_MIPMAP_LINEAR:
        case GL_LINEAR_MIPMAP_NEAREST:
        case GL_LINEAR_MIPMAP_LINEAR:
            return true;
        default:
            return false;
    }
}

float lodBiasFor(GLenum pname, GLint filter) {
    if (pname != GL_TEXTURE_MIN_FILTER || !isMipFilter(filter)) return 0.0f;
    const float bias = afme::config().lodBias.load(std::memory_order_relaxed);
    if (bias == 0.0f) return 0.0f;
    std::call_once(sGlResolveOnce, [] { resolveGLFunctions(); });
    return sGL.hasQcomLodBias ? bias : 0.0f;
}

float raiseAnisotropy(float asked) {
    const int want = afme::config().af.load(std::memory_order_relaxed);
    if (want <= 0) return asked;
    std::call_once(sGlResolveOnce, [] { resolveGLFunctions(); });
    const int driverMax = afDriverMax();
    if (driverMax <= 1) return asked;
    const float target = static_cast<float>(want < driverMax ? want : driverMax);
    return asked > target ? asked : target;
}

GLenum glVrsRateOf(int level) {
    switch (level) {
        case 1: return GL_SHADING_RATE_2X1_PIXELS_QCOM;
        case 2: return GL_SHADING_RATE_2X2_PIXELS_QCOM;
        case 3: return GL_SHADING_RATE_4X4_PIXELS_QCOM;
        default: return GL_SHADING_RATE_1X1_PIXELS_QCOM;
    }
}
#endif

void GL_APIENTRY afme_glTexParameteri(GLenum target, GLenum pname, GLint param) {
    auto real = afNext<PFNGLTEXPARAMETERIPROC_>(kTexParamI);
    if (!real) return;
#ifdef SHARK_HYPEROS_PORT
    if (pname == GL_TEXTURE_MAX_ANISOTROPY_EXT) {
        real(target, pname, static_cast<GLint>(raiseAnisotropy(static_cast<float>(param))));
        return;
    }
    const int taps = afTapsFor(pname, param);
    const float bias = lodBiasFor(pname, param);
    real(target, pname, taps ? afSmoothMipFilter(param) : param);
    if (sGL.TexParameterf) {
        if (taps) sGL.TexParameterf(target, GL_TEXTURE_MAX_ANISOTROPY_EXT, (GLfloat)taps);
        if (bias != 0.0f) sGL.TexParameterf(target, GL_TEXTURE_LOD_BIAS_QCOM, bias);
    }
#else
    const int taps = afTapsFor(pname, param);
    real(target, pname, taps ? afSmoothMipFilter(param) : param);
    if (taps && sGL.TexParameterf) {
        sGL.TexParameterf(target, GL_TEXTURE_MAX_ANISOTROPY_EXT, (GLfloat)taps);
    }
#endif
}

void GL_APIENTRY afme_glTexParameterf(GLenum target, GLenum pname, GLfloat param) {
    auto real = afNext<PFNGLTEXPARAMETERFPROC_>(kTexParamF);
    if (!real) return;
#ifdef SHARK_HYPEROS_PORT
    if (pname == GL_TEXTURE_MAX_ANISOTROPY_EXT) {
        real(target, pname, raiseAnisotropy(param));
        return;
    }
    const int taps = afTapsFor(pname, (GLint)param);
    const float bias = lodBiasFor(pname, (GLint)param);
    real(target, pname, taps ? (GLfloat)afSmoothMipFilter((GLint)param) : param);
    if (sGL.TexParameterf) {
        if (taps) sGL.TexParameterf(target, GL_TEXTURE_MAX_ANISOTROPY_EXT, (GLfloat)taps);
        if (bias != 0.0f) sGL.TexParameterf(target, GL_TEXTURE_LOD_BIAS_QCOM, bias);
    }
#else
    const int taps = afTapsFor(pname, (GLint)param);
    real(target, pname, taps ? (GLfloat)afSmoothMipFilter((GLint)param) : param);
    if (taps && sGL.TexParameterf) {
        sGL.TexParameterf(target, GL_TEXTURE_MAX_ANISOTROPY_EXT, (GLfloat)taps);
    }
#endif
}

void GL_APIENTRY afme_glSamplerParameteri(GLuint sampler, GLenum pname, GLint param) {
    auto real = afNext<PFNGLSAMPLERPARAMETERIPROC_>(kSamplerParamI);
    if (!real) return;
#ifdef SHARK_HYPEROS_PORT
    if (pname == GL_TEXTURE_MAX_ANISOTROPY_EXT) {
        real(sampler, pname, static_cast<GLint>(raiseAnisotropy(static_cast<float>(param))));
        return;
    }
#endif
    const int taps = afTapsFor(pname, param);
    real(sampler, pname, taps ? afSmoothMipFilter(param) : param);
    if (taps && sGL.SamplerParameterf) {
        sGL.SamplerParameterf(sampler, GL_TEXTURE_MAX_ANISOTROPY_EXT, (GLfloat)taps);
    }
}

void GL_APIENTRY afme_glSamplerParameterf(GLuint sampler, GLenum pname, GLfloat param) {
    auto real = afNext<PFNGLSAMPLERPARAMETERFPROC_>(kSamplerParamF);
    if (!real) return;
#ifdef SHARK_HYPEROS_PORT
    if (pname == GL_TEXTURE_MAX_ANISOTROPY_EXT) {
        real(sampler, pname, raiseAnisotropy(param));
        return;
    }
#endif
    const int taps = afTapsFor(pname, (GLint)param);
    real(sampler, pname, taps ? (GLfloat)afSmoothMipFilter((GLint)param) : param);
    if (taps && sGL.SamplerParameterf) {
        sGL.SamplerParameterf(sampler, GL_TEXTURE_MAX_ANISOTROPY_EXT, (GLfloat)taps);
    }
}

#ifdef SHARK_HYPEROS_PORT
void GL_APIENTRY afme_glTexParameteriv(GLenum target, GLenum pname, const GLint* params) {
    if (params && (pname == GL_TEXTURE_MIN_FILTER || pname == GL_TEXTURE_MAX_ANISOTROPY_EXT)) {
        afme_glTexParameteri(target, pname, params[0]);
        return;
    }
    auto real = afNext<PFNGLTEXPARAMETERIVPROC_>(kTexParamIv);
    if (real) real(target, pname, params);
}

void GL_APIENTRY afme_glTexParameterfv(GLenum target, GLenum pname, const GLfloat* params) {
    if (params && (pname == GL_TEXTURE_MIN_FILTER || pname == GL_TEXTURE_MAX_ANISOTROPY_EXT)) {
        afme_glTexParameterf(target, pname, params[0]);
        return;
    }
    auto real = afNext<PFNGLTEXPARAMETERFVPROC_>(kTexParamFv);
    if (real) real(target, pname, params);
}

void GL_APIENTRY afme_glSamplerParameteriv(GLuint sampler, GLenum pname, const GLint* params) {
    if (params && (pname == GL_TEXTURE_MIN_FILTER || pname == GL_TEXTURE_MAX_ANISOTROPY_EXT)) {
        afme_glSamplerParameteri(sampler, pname, params[0]);
        return;
    }
    auto real = afNext<PFNGLSAMPLERPARAMETERIVPROC_>(kSamplerParamIv);
    if (real) real(sampler, pname, params);
}

void GL_APIENTRY afme_glSamplerParameterfv(GLuint sampler, GLenum pname, const GLfloat* params) {
    if (params && (pname == GL_TEXTURE_MIN_FILTER || pname == GL_TEXTURE_MAX_ANISOTROPY_EXT)) {
        afme_glSamplerParameterf(sampler, pname, params[0]);
        return;
    }
    auto real = afNext<PFNGLSAMPLERPARAMETERFVPROC_>(kSamplerParamFv);
    if (real) real(sampler, pname, params);
}

// Per-draw Adaptive VRS on 3D geometry only (ported from framefx/src/shading.cpp).
// Depth-tested draws receive persist.sys.afme.game_vrs (1=2x1, 2=2x2, 3=4x4);
// 2D UI / HUD draws (GL_DEPTH_TEST disabled) always restore native 1x1 sharpness.
void GL_APIENTRY afme_glEnable(GLenum cap) {
    auto real = afNext<PFNGLENABLEPROC_>(kGlEnable);
    if (real) real(cap);
    if (cap != GL_DEPTH_TEST || !tGamePresents || tInAfme) return;
    const int gvrs = afme::config().gameVrs.load(std::memory_order_relaxed);
    if (gvrs > 0 && sGL.ShadingRate) {
        static thread_local int tVrsSafety = -1;
        if (tVrsSafety < 0) {
            tVrsSafety = shark::safety::arm(afme::processName(),
                                            shark::safety::Feature::kVrs) ? 1 : 0;
        }
        if (tVrsSafety > 0) {
            sGL.ShadingRate(glVrsRateOf(gvrs));
            tGameVrsActive = true;
        }
    }
}

void GL_APIENTRY afme_glDisable(GLenum cap) {
    auto real = afNext<PFNGLDISABLEPROC_>(kGlDisable);
    if (real) real(cap);
    if (cap != GL_DEPTH_TEST || !tGamePresents || tInAfme) return;
    if (tGameVrsActive && sGL.ShadingRate) {
        sGL.ShadingRate(GL_SHADING_RATE_1X1_PIXELS_QCOM);
        tGameVrsActive = false;
    }
}
#endif

// ─── EGL Layer Interface ────────────────────────────────────────────────────

EGLFuncPointer eglGPA(const char* funcName) {
    #define GETPROCADDR(func) if(!strcmp(funcName, #func)) { \
        return (EGLFuncPointer)afme_##func; }

    GETPROCADDR(eglSwapBuffers);
    GETPROCADDR(eglDestroySurface);
    GETPROCADDR(eglSwapInterval);
#ifdef SHARK_HYPEROS_PORT
    GETPROCADDR(eglCreateWindowSurface);
    GETPROCADDR(eglCreatePlatformWindowSurface);
    GETPROCADDR(eglCreatePlatformWindowSurfaceEXT);
#endif

    // Anisotropic filtering + LOD bias + per-draw VRS overrides. Claimed
    // unconditionally because entry points are wired once at load time and
    // settings can be toggled live per game afterwards.
    GETPROCADDR(glTexParameteri);
    GETPROCADDR(glTexParameterf);
    GETPROCADDR(glSamplerParameteri);
    GETPROCADDR(glSamplerParameterf);
#ifdef SHARK_HYPEROS_PORT
    GETPROCADDR(glTexParameteriv);
    GETPROCADDR(glTexParameterfv);
    GETPROCADDR(glSamplerParameteriv);
    GETPROCADDR(glSamplerParameterfv);
    GETPROCADDR(glEnable);
    GETPROCADDR(glDisable);
#endif

    #undef GETPROCADDR
    return nullptr;
}

void glesLayer_InitializeLayer(
        void* layer_id,
        PFNEGLGETNEXTLAYERPROCADDRESSPROC get_next_layer_proc_address) {
#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Immediately restore Dumpable=0 after libEGL finishes loading the layer
    // (the Zygisk companion pulsed PR_SET_DUMPABLE=1 only for armed apps during EGL init).
    prctl(PR_SET_DUMPABLE, 0, 0, 0, 0);
#endif
    sLayerId = layer_id;
    sGetNextLayerProcAddress = get_next_layer_proc_address;
    afme::config().poll();
#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Original: ALOGI("AFME: Layer initialized (enabled=%d fg=%d multiplier=%d method=%d af=%dx)", ...)
    const int dumpableNow = prctl(PR_GET_DUMPABLE, 0, 0, 0, 0);
    if (afme::isProcessArmed()) {
        ALOGI("AFME GLES Layer v0.5: initialized [proc=%s uid=%u armed=1 dumpable=%d] "
              "(enabled=%d fg=%d mult=%d method=%d interp=%d af=%dx lod=%.2f gameVrs=%d unthr=%d ownCtx=%d)",
              afme::processName(), static_cast<unsigned>(getuid()), dumpableNow,
              afme::config().enabled.load(), afme::config().fg.load(),
              afme::config().multiplier.load(), afme::config().method.load(),
              afme::config().interpolate.load() ? 1 : 0,
              afme::config().af.load(), afme::config().lodBias.load(),
              afme::config().gameVrs.load(), afme::config().glUnthrottle.load() ? 1 : 0,
              afme::config().glPrivateCtx.load() ? 1 : 0);
    } else {
        ALOGD("AFME GLES Layer: Passthrough [proc=%s uid=%u armed=0 dumpable=%d]",
              afme::processName(), static_cast<unsigned>(getuid()), dumpableNow);
    }
#else
    ALOGI("AFME: Layer initialized (enabled=%d fg=%d multiplier=%d method=%d af=%dx)",
          afme::config().enabled.load(), afme::config().fg.load(),
          afme::config().multiplier.load(), afme::config().method.load(),
          afme::config().af.load());
#endif
}

EGLFuncPointer glesLayer_GetLayerProcAddress(
        const char* funcName, EGLFuncPointer next) {
#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Non-armed processes get untouched driver function pointers (0 ns overhead)
    if (!afme::isProcessArmed()) {
        return next;
    }
#endif
    EGLFuncPointer entry = eglGPA(funcName);
    if (entry != nullptr) {
        {
            std::lock_guard<std::mutex> lock(sMapMutex);
            sFuncMap[std::string(funcName)] = next;
        }
        cacheAfNext(funcName, next);
        return entry;
    }
    return next;
}

} // anonymous namespace

// ─── Exported symbols ───────────────────────────────────────────────────────
extern "C" {

__attribute__((visibility("default")))
EGLAPI void AndroidGLESLayer_Initialize(
        void* layer_id,
        PFNEGLGETNEXTLAYERPROCADDRESSPROC get_next_layer_proc_address) {
    return (void)glesLayer_InitializeLayer(layer_id, get_next_layer_proc_address);
}

__attribute__((visibility("default")))
EGLAPI void* AndroidGLESLayer_GetProcAddress(
        const char* funcName, EGLFuncPointer next) {
    return (void*)glesLayer_GetLayerProcAddress(funcName, next);
}

} // extern "C"
