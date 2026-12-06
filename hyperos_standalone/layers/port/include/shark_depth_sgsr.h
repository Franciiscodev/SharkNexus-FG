/*
 * Copyright (C) 2025-2026 IRedDragonICY
 * Copyright (C) 2024 Qualcomm Innovation Center, Inc.
 * Copyright (C) 2026 SharkSpace-HyperOS-Port
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 *
 * Phase 16C (v0.8):
 *  - Depth-Aware Kelir effects (Depth AO, Depth Fog, Auto-Focus Bokeh DoF,
 *    Depth Outlines) driven by Lapis Vulkan Depth Buffer D exported to 24-bit
 *    RGB+sky AHB.
 *  - Snapdragon SGSR 2 Temporal reconstruction (5-tap Fast Lanczos, reversible
 *    tonemap, 3x3 variance color-box anti-ghosting, optional depth-edge clip)
 *    using Luwes or QCOM HW motion vectors.
 */
#ifndef SHARK_DEPTH_SGSR_H
#define SHARK_DEPTH_SGSR_H

#include <GLES3/gl3.h>
#include <cstdint>

namespace shark {
namespace depth_sgsr {

enum DepthFxMode : int {
    kDepthOff      = 0,
    kDepthAo       = 1,
    kDepthFog      = 2,
    kDepthDof      = 3,
    kDepthOutlines = 4,
};

class Engine {
public:
    void destroy();

    /**
     * Run Depth-Aware Kelir effect on 3D scene @p srcTex -> @p dstTex using
     * 24-bit RGB+sky linearized depth texture @p depthTex (must be GL_NEAREST).
     * Returns true if dstTex was written.
     */
    bool applyDepthFx(GLuint srcTex, GLuint depthTex, GLuint dstTex,
                      uint32_t w, uint32_t h,
                      int mode, float strength, float param, float splitX);

    /**
     * Run SGSR 2 Temporal reconstruction on @p currTex -> @p dstTex (also
     * updating internal temporal history via 2-MRT in a single pass).
     *
     * @p mvTex      Motion vector field (luwesField or MobFGSR block MV), or 0.
     * @p mvUvScaleX/Y Multiplier converting mvTex.xy into UV displacement
     *               (currUv -> prevUv = currUv + mv.xy * mvUvScale).
     * @p depthTex   24-bit RGB+sky linearized depth texture, or 0.
     * @p resetHist  Force history reset (e.g. first frame or scene cut).
     */
    bool applySgsr2Temporal(GLuint currTex, GLuint dstTex,
                            uint32_t w, uint32_t h,
                            GLuint mvTex, float mvUvScaleX, float mvUvScaleY,
                            float mvUvLimitX, float mvUvLimitY,
                            GLuint depthTex, float splitX, bool resetHist);

    void resetSgsr2History() { sgsr2HistValid_ = false; }

private:
    bool ensureCommon();
    bool ensureDepthProgs(uint32_t w, uint32_t h);
    bool ensureSgsr2Prog(uint32_t w, uint32_t h);

    GLuint vao_ = 0;
    GLuint fbo_ = 0;

    // Depth FX resources (lazy)
    bool   depthAttempted_ = false;
    bool   depthReady_ = false;
    GLuint aoProg_ = 0;
    GLuint focusProg_ = 0;
    GLuint sceneProg_ = 0;
    GLint  aoParams_ = -1;
    GLint  sceneParams_ = -1;
    GLuint aoTex_ = 0;          // w/2 x h/2 GL_R8
    GLuint focusTex_[2] = {};   // 1x1 GL_RGBA16F ping-pong
    int    focusCur_ = 0;
    bool   focusValid_ = false;
    uint32_t depthW_ = 0, depthH_ = 0;

    // SGSR 2 Temporal resources (lazy)
    bool   sgsr2Attempted_ = false;
    bool   sgsr2Ready_ = false;
    GLuint sgsr2Prog_ = 0;
    GLint  sgsr2Params_ = -1;
    GLuint sgsr2Hist_[2] = {};  // w x h GL_RGBA8 ping-pong
    int    sgsr2Cur_ = 0;
    bool   sgsr2HistValid_ = false;
    uint32_t sgsr2W_ = 0, sgsr2H_ = 0;
};

}  // namespace depth_sgsr
}  // namespace shark

#endif  // SHARK_DEPTH_SGSR_H
