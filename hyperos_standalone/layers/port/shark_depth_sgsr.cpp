/*
 * Copyright (C) 2025-2026 IRedDragonICY
 * Copyright (C) 2024 Qualcomm Innovation Center, Inc.
 * Copyright (C) 2026 SharkSpace-HyperOS-Port
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */
#include "shark_depth_sgsr.h"

#include <android/log.h>
#include <algorithm>
#include <cmath>

#ifndef LOG_TAG
#define LOG_TAG "AFME"
#endif
#define ALOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define ALOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define ALOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace shark {
namespace depth_sgsr {
namespace {

static const char* kFullVertSrc = R"(#version 300 es
out vec2 vUV;
void main() {
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0,
                  (gl_VertexID == 2) ? 3.0 : -1.0);
    vUV = (p + 1.0) * 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
})";

// Half-res Ambient Occlusion adapted from android_framefx/luwes/shaders/ao.frag
// Runs 1:1 on the half-res linearized DepthBlitter AHB (6-tap Fibonacci disc).
// SPDX-FileCopyrightText: IRedDragonICY
static const char* kDepthAoFragSrc = R"(#version 300 es
precision highp float;
uniform sampler2D uDepth24;
uniform vec4 uP[4]; // P[0]: aoW, aoH, 1/aoW, 1/aoH; P[1]: radius, focalX, focalY, unused
in vec2 vUV;
out vec4 outAo;

const int   kTaps = 6;
const float kFar  = 500.0;
const float kSky  = 495.0;

float unpackZ(vec2 uv) {
    vec4 raw = textureLod(uDepth24, clamp(uv, vec2(0.0), vec2(1.0)), 0.0);
    if (raw.a > 0.5) return kFar;
    float s = raw.r * 255.0 * 65536.0 + raw.g * 255.0 * 256.0 + raw.b * 255.0;
    return (s / 16777215.0) * kFar;
}

vec3 viewAt(vec2 uv) {
    vec2 at = (floor(uv * uP[0].xy) + 0.5) * uP[0].zw;
    float z = unpackZ(at);
    vec2 ndc = at * 2.0 - 1.0;
    return vec3(ndc * z / uP[1].yz, z);
}

void main() {
    vec2 uv = (floor(gl_FragCoord.xy) + 0.5) * uP[0].zw;
    vec3 p = viewAt(uv);
    if (p.z >= kSky) {
        outAo = vec4(1.0);
        return;
    }
    vec2 tx = uP[0].zw;
    vec3 l = viewAt(uv - vec2(tx.x, 0.0));
    vec3 r = viewAt(uv + vec2(tx.x, 0.0));
    vec3 b = viewAt(uv - vec2(0.0, tx.y));
    vec3 t = viewAt(uv + vec2(0.0, tx.y));
    vec3 dx = abs(r.z - p.z) < abs(p.z - l.z) ? r - p : p - l;
    vec3 dy = abs(t.z - p.z) < abs(p.z - b.z) ? t - p : p - b;
    vec3 cr = cross(dx, dy);
    float len2 = dot(cr, cr);
    if (len2 < 1e-12) {
        outAo = vec4(1.0);
        return;
    }
    vec3 n = cr * inversesqrt(len2);
    if (dot(n, p) > 0.0) n = -n;

    float radius = uP[1].x;
    vec2 reach = min(0.5 * radius * abs(uP[1].yz) / max(p.z, 0.1), vec2(0.09));
    float turn = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy,
                                                           vec2(0.06711056, 0.00583715))));
    float occ = 0.0;
    for (int i = 0; i < kTaps; i++) {
        float a = turn + float(i) * 2.3999632;
        vec2 o = vec2(cos(a), sin(a)) * sqrt((float(i) + 0.5) / float(kTaps)) * reach;
        vec3 v = viewAt(uv + o) - p;
        float dist2 = dot(v, v);
        float falloff = max(0.0, 1.0 - dist2 / max(radius * radius, 1e-4));
        occ += max(0.0, dot(n, v) * inversesqrt(max(dist2, 1e-8)) - 0.12) * falloff;
    }
    outAo = vec4(clamp(1.0 - 1.60 * occ / float(kTaps), 0.0, 1.0));
})";

// Auto-focus tracker adapted from android_framefx/luwes/shaders/focus.frag
// SPDX-FileCopyrightText: IRedDragonICY
static const char* kFocusFragSrc = R"(#version 300 es
precision highp float;
uniform sampler2D uDepth24;
uniform sampler2D uPrevFocus;
uniform float uValid;
out vec4 outFocus;

const float kFar = 500.0;

float unpackZ(vec2 uv) {
    vec4 raw = textureLod(uDepth24, uv, 0.0);
    if (raw.a > 0.5) return kFar;
    float s = raw.r * 255.0 * 65536.0 + raw.g * 255.0 * 256.0 + raw.b * 255.0;
    return max((s / 16777215.0) * kFar, 0.1);
}

void main() {
    float z[5];
    z[0] = unpackZ(vec2(0.50, 0.50));
    z[1] = unpackZ(vec2(0.46, 0.50));
    z[2] = unpackZ(vec2(0.54, 0.50));
    z[3] = unpackZ(vec2(0.50, 0.45));
    z[4] = unpackZ(vec2(0.50, 0.55));
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4 - i; j++) {
            float lo = min(z[j], z[j + 1]);
            float hi = max(z[j], z[j + 1]);
            z[j] = lo;
            z[j + 1] = hi;
        }
    }
    float med = z[2];
    float prev = (uValid > 0.5) ? texelFetch(uPrevFocus, ivec2(0), 0).r : med;
    float eased = (prev > 0.05) ? mix(prev, med, 0.14) : med;
    outFocus = vec4(eased, 0.0, 0.0, 1.0);
})";

// Full-res Depth-Aware Kelir apply pass (AO bilateral, Fog, Bokeh DoF, Outlines)
// Adapted from android_framefx/luwes/shaders/scene.frag
// SPDX-FileCopyrightText: IRedDragonICY
static const char* kDepthSceneFragSrc = R"(#version 300 es
precision highp float;
uniform sampler2D uSrc;
uniform sampler2D uDepth24;
uniform sampler2D uAo;
uniform sampler2D uFocus;
uniform vec4 uP[4];
// P[0]: w, h, 1/w, 1/h
// P[1]: mode (1=AO, 2=Fog, 3=DoF, 4=Outlines), strength, param, splitX
in vec2 vUV;
out vec4 outColor;

const float kFar = 500.0;
const float kSky = 495.0;
const int   kDofTaps = 12;

float unpackZ(vec2 uv) {
    vec4 raw = textureLod(uDepth24, clamp(uv, vec2(0.0), vec2(1.0)), 0.0);
    if (raw.a > 0.5) return kFar;
    float s = raw.r * 255.0 * 65536.0 + raw.g * 255.0 * 256.0 + raw.b * 255.0;
    return max((s / 16777215.0) * kFar, 0.1);
}

float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

float bilateralWeight(float dz, float invScale) {
    float r = dz * invScale;
    return 1.0 / (1.0 + r * r);
}

float occlusionAt(vec2 uv, float z) {
    vec2 cell = 2.0 * uP[0].zw;
    float invScale = 1.0 / max(0.05 * z, 1e-4);
    float sum = textureLod(uAo, uv, 0.0).r;
    float weight = 1.0;
    for (int i = 0; i < 4; i++) {
        vec2 o = vec2((i == 0 || i == 1) ? -1.0 : 1.0, (i == 0 || i == 2) ? -1.0 : 1.0) * cell;
        float w = bilateralWeight(unpackZ(uv + o) - z, invScale);
        sum += textureLod(uAo, uv + o, 0.0).r * w;
        weight += w;
    }
    return sum / weight;
}

float blurOf(float z, float focusAt, float aperture, float strength) {
    float spread = abs(1.0 - focusAt / max(z, 0.1));
    return clamp(spread / mix(0.22, 1.05, 1.0 - aperture), 0.0, 1.0) * strength;
}

void main() {
    vec3 orig = textureLod(uSrc, vUV, 0.0).rgb;
    float splitX = uP[1].w;
    if (splitX >= 0.0 && vUV.x < splitX) {
        outColor = vec4(orig, 1.0);
        return;
    }

    int   mode     = int(uP[1].x + 0.5);
    float strength = clamp(uP[1].y, 0.0, 1.0);
    float param    = clamp(uP[1].z, 0.0, 1.0);
    float z = unpackZ(vUV);
    vec3 c = orig;

    if (mode == 1) {
        // Depth AO (bilateral half-res SSAO)
        if (z < kSky) {
            float aoVal = occlusionAt(vUV, z);
            c *= mix(1.0, aoVal, strength);
        }
    } else if (mode == 2) {
        // Depth Fog (atmospheric exponential haze)
        float fogStart   = mix(26.0, 3.5, param);
        float fogDensity = mix(0.0045, 0.036, param);
        float f = 1.0 - exp(-fogDensity * max(z - fogStart, 0.0));
        if (z >= kSky) f *= 0.45;
        // Sample horizon tint gently so fog harmonizes with day & night scenes
        vec3 skyTint = mix(textureLod(uSrc, vec2(0.5, 0.18), 0.0).rgb,
                           vec3(0.62, 0.72, 0.84), 0.55);
        c = mix(c, skyTint, clamp(f * strength, 0.0, 0.92));
    } else if (mode == 3) {
        // Auto-Focus Bokeh DoF (foreground-preserving 16-tap Fibonacci disc)
        float focusAt = clamp(texelFetch(uFocus, ivec2(0), 0).r, 0.3, 300.0);
        float maxPx = mix(0.008, 0.022, param) * uP[0].y;
        float own = blurOf(z, focusAt, param, strength) * maxPx;
        vec3 sum = c;
        float weight = 1.0;
        float turn = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy,
                                                               vec2(0.06711056, 0.00583715))));
        for (int i = 0; i < kDofTaps; i++) {
            float a = turn + float(i) * 2.3999632;
            vec2 o = vec2(cos(a), sin(a)) * sqrt((float(i) + 0.5) / float(kDofTaps)) * maxPx;
            vec2 at = clamp(vUV + o * uP[0].zw, vec2(0.0), vec2(1.0));
            float zt = unpackZ(at);
            float theirs = blurOf(zt, focusAt, param, strength) * maxPx;
            float reach = (zt < z) ? theirs : min(theirs, own);
            float w = clamp(reach - length(o) + 1.0, 0.0, 1.0);
            sum += textureLod(uSrc, at, 0.0).rgb * w;
            weight += w;
        }
        c = sum / weight;
    } else if (mode == 4) {
        // Depth Outlines (3D silhouette ink + color-contrast gate)
        vec2 tx = uP[0].zw * mix(1.0, 2.2, param);
        vec2 txD = max(uP[0].zw * 2.0, tx);
        float lz = unpackZ(vUV - vec2(txD.x, 0.0));
        float rz = unpackZ(vUV + vec2(txD.x, 0.0));
        float bz = unpackZ(vUV - vec2(0.0, txD.y));
        float tz = unpackZ(vUV + vec2(0.0, txD.y));
        vec4 farD = vec4(lz, rz, bz, tz) - z;
        float jumpX = max(farD.x, farD.y) - max(min(farD.x, farD.y), 0.0);
        float jumpY = max(farD.z, farD.w) - max(min(farD.z, farD.w), 0.0);
        float jump = max(jumpX, jumpY) / max(z, 0.1);
        vec3 cl = textureLod(uSrc, vUV - vec2(tx.x, 0.0), 0.0).rgb;
        vec3 cr = textureLod(uSrc, vUV + vec2(tx.x, 0.0), 0.0).rgb;
        vec3 cb = textureLod(uSrc, vUV - vec2(0.0, tx.y), 0.0).rgb;
        vec3 ct = textureLod(uSrc, vUV + vec2(0.0, tx.y), 0.0).rgb;
        vec3 dh = abs(cl - cr);
        vec3 dv = abs(cb - ct);
        float shown = smoothstep(0.025, 0.09,
                                 max(max(max(dh.r, dh.g), dh.b), max(max(dv.r, dv.g), dv.b)));
        float depthLine = smoothstep(0.03, 0.12, jump) * shown;
        float lumaLine = smoothstep(0.16, 0.42, max(abs(luma(cl) - luma(cr)),
                                                    abs(luma(cb) - luma(ct)))) * 0.45;
        c *= 1.0 - max(depthLine, lumaLine) * strength * 0.85;
    }

    if (splitX >= 0.0 && abs(gl_FragCoord.x - splitX * uP[0].x) < 0.9) {
        c = mix(c, vec3(0.0, 0.843, 0.400), 0.65);
    }

    outColor = vec4(clamp(c, 0.0, 1.0), 1.0);
})";

// Snapdragon SGSR 2 Temporal Reconstruction (2-MRT: history + sharpened scene)
// Adapted from android_framefx/luwes/shaders/temporal_up.frag
// SPDX-FileCopyrightText: 2024 Qualcomm Innovation Center, Inc.
// SPDX-FileCopyrightText: IRedDragonICY
// SPDX-License-Identifier: BSD-3-Clause
static const char* kSgsr2TemporalFragSrc = R"(#version 300 es
precision highp float;
uniform sampler2D uCurr;
uniform sampler2D uHistory;
uniform sampler2D uMotion;
uniform sampler2D uDepth24;
uniform vec4 uP[4];
// P[0]: outW, outH, 1/outW, 1/outH
// P[1]: mvScaleX, mvScaleY, mvLimitX, mvLimitY  (0 => static/no MV)
// P[2]: hasMv, hasDepth, resetHist, splitX
in vec2 vUV;
layout(location = 0) out vec4 outHist;
layout(location = 1) out vec4 outScene;

const float kFar = 500.0;

float fastLanczos(float base) {
    float y = base - 1.0;
    float y2 = y * y;
    return (0.75 * y + y2) * y2;
}

vec3 tonemap(vec3 c) {
    c = max(c, vec3(0.0));
    return c / (1.0 + max(c.r, max(c.g, c.b)));
}

vec3 untonemap(vec3 c) {
    c = clamp(c, vec3(0.0), vec3(0.999));
    return c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-3);
}

float unpackZ(vec2 uv) {
    vec4 raw = textureLod(uDepth24, clamp(uv, vec2(0.0), vec2(1.0)), 0.0);
    if (raw.a > 0.5) return kFar;
    float s = raw.r * 255.0 * 65536.0 + raw.g * 255.0 * 256.0 + raw.b * 255.0;
    return max((s / 16777215.0) * kFar, 0.1);
}

void main() {
    vec2 tx = uP[0].zw;
    vec3 currRgb = textureLod(uCurr, vUV, 0.0).rgb;
    vec3 currTm  = tonemap(currRgb);

    if (uP[2].z > 0.5) {
        outHist = vec4(currTm, 1.0);
        outScene = vec4(currRgb, 1.0);
        return;
    }

    // 3x3 variance color box + reuse cardinal taps for 5-tap Fast Lanczos (saves 5 fetches/px!)
    vec3 cN = tonemap(textureLod(uCurr, clamp(vUV + vec2(0.0,  tx.y), vec2(0.0), vec2(1.0)), 0.0).rgb);
    vec3 cS = tonemap(textureLod(uCurr, clamp(vUV + vec2(0.0, -tx.y), vec2(0.0), vec2(1.0)), 0.0).rgb);
    vec3 cE = tonemap(textureLod(uCurr, clamp(vUV + vec2( tx.x, 0.0), vec2(0.0), vec2(1.0)), 0.0).rgb);
    vec3 cW = tonemap(textureLod(uCurr, clamp(vUV + vec2(-tx.x, 0.0), vec2(0.0), vec2(1.0)), 0.0).rgb);
    vec3 cNW = tonemap(textureLod(uCurr, clamp(vUV + vec2(-tx.x,  tx.y), vec2(0.0), vec2(1.0)), 0.0).rgb);
    vec3 cNE = tonemap(textureLod(uCurr, clamp(vUV + vec2( tx.x,  tx.y), vec2(0.0), vec2(1.0)), 0.0).rgb);
    vec3 cSW = tonemap(textureLod(uCurr, clamp(vUV + vec2(-tx.x, -tx.y), vec2(0.0), vec2(1.0)), 0.0).rgb);
    vec3 cSE = tonemap(textureLod(uCurr, clamp(vUV + vec2( tx.x, -tx.y), vec2(0.0), vec2(1.0)), 0.0).rgb);

    vec3 boxMin = min(currTm, min(min(min(cN, cS), min(cE, cW)), min(min(cNW, cNE), min(cSW, cSE))));
    vec3 boxMax = max(currTm, max(max(max(cN, cS), max(cE, cW)), max(max(cNW, cNE), max(cSW, cSE))));
    vec3 m1 = currTm + cN + cS + cE + cW + cNW + cNE + cSW + cSE;
    vec3 m2 = currTm * currTm + cN * cN + cS * cS + cE * cE + cW * cW
            + cNW * cNW + cNE * cNE + cSW * cSW + cSE * cSE;
    vec3 mean = m1 / 9.0;
    vec3 stdDev = sqrt(max(m2 / 9.0 - mean * mean, vec3(0.0)));

    // 5-tap Lanczos detail reconstruction around pixel center
    float w0 = fastLanczos(0.0);
    float w1 = fastLanczos(0.55);
    vec3 recon = (currTm * w0 + (cN + cS + cE + cW) * w1) / max(w0 + 4.0 * w1, 1e-4);
    recon = clamp(recon, boxMin - 0.03, boxMax + 0.03);

    // Motion reprojection from Luwes or QCOM HW motion field
    vec2 mvUv = vec2(0.0);
    if (uP[2].x > 0.5) {
        vec2 mvCoord = vUV * uP[1].zw;
        vec2 rawMv = textureLod(uMotion, clamp(mvCoord, vec2(0.0), vec2(1.0)), 0.0).xy;
        mvUv = rawMv * uP[1].xy;
    }
    vec2 prevUv = vUV + mvUv;
    bool offscreen = any(lessThan(prevUv, vec2(0.0))) || any(greaterThan(prevUv, vec2(1.0)));
    float motionPx = length(mvUv * uP[0].xy);

    // Depth-discontinuity clip when half-res Lapis depth D is active
    float depthFactor = 0.0;
    if (uP[2].y > 0.5) {
        vec2 dtx = tx * 2.0;
        float zc = unpackZ(vUV);
        float zL = unpackZ(vUV - vec2(dtx.x, 0.0));
        float zR = unpackZ(vUV + vec2(dtx.x, 0.0));
        float zU = unpackZ(vUV - vec2(0.0, dtx.y));
        float zD = unpackZ(vUV + vec2(0.0, dtx.y));
        float jump = max(max(abs(zL - zc), abs(zR - zc)), max(abs(zU - zc), abs(zD - zc)));
        depthFactor = smoothstep(0.03, 0.14, jump / max(zc, 0.1));
    }

    vec3 histTm = offscreen ? recon : textureLod(uHistory, clamp(prevUv, vec2(0.0), vec2(1.0)), 0.0).rgb;
    float boxGamma = mix(1.35, 0.75, clamp(max(depthFactor, motionPx * 0.04), 0.0, 1.0));
    vec3 cMin = max(boxMin, mean - stdDev * boxGamma);
    vec3 cMax = min(boxMax, mean + stdDev * boxGamma);
    vec3 clampedHist = clamp(histTm, cMin, cMax);

    float baseAlpha = mix(0.18, 0.65, clamp(motionPx * 0.05, 0.0, 1.0));
    baseAlpha = max(baseAlpha, depthFactor * 0.65);
    if (offscreen) baseAlpha = 1.0;

    vec3 hiTm = mix(clampedHist, recon, baseAlpha);
    outHist = vec4(hiTm, 1.0);

    vec3 hiRgb = clamp(untonemap(hiTm), 0.0, 1.0);
    // Gentle SGSR-style local detail crispness (clamped to avoid ringing)
    vec3 avgCross = 0.25 * (untonemap(cN) + untonemap(cS) + untonemap(cE) + untonemap(cW));
    vec3 detail = clamp((hiRgb - avgCross) * 0.35, vec3(-0.08), vec3(0.08));
    vec3 finalRgb = clamp(hiRgb + detail * (1.0 - depthFactor * 0.5), 0.0, 1.0);

    float splitX = uP[2].w;
    if (splitX >= 0.0) {
        if (vUV.x < splitX) finalRgb = currRgb;
        if (abs(gl_FragCoord.x - splitX * uP[0].x) < 0.9) {
            finalRgb = mix(finalRgb, vec3(0.0, 0.843, 0.400), 0.65);
        }
    }
    outScene = vec4(finalRgb, 1.0);
})";

GLuint compileGlShader(GLenum type, const char* src, const char* label) {
    GLuint sh = glCreateShader(type);
    if (!sh) return 0;
    glShaderSource(sh, 1, &src, nullptr);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512] = {};
        glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
        ALOGE("AFME-16C: %s compile error: %s", label, log);
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

GLuint linkGlProg(GLuint vs, const char* fsSrc, const char* label) {
    GLuint fs = compileGlShader(GL_FRAGMENT_SHADER, fsSrc, label);
    if (!fs) return 0;
    GLuint prog = glCreateProgram();
    if (!prog) { glDeleteShader(fs); return 0; }
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(fs);
    GLint linked = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &linked);
    if (!linked) {
        char log[512] = {};
        glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
        ALOGE("AFME-16C: %s link error: %s", label, log);
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

GLuint makeTex(GLenum fmt, GLsizei w, GLsizei h, GLenum filter) {
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexStorage2D(GL_TEXTURE_2D, 1, fmt, w, h);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);
    return t;
}

}  // namespace

void Engine::destroy() {
    if (aoProg_)       glDeleteProgram(aoProg_);
    if (focusProg_)    glDeleteProgram(focusProg_);
    if (sceneProg_)    glDeleteProgram(sceneProg_);
    if (sgsr2Prog_)    glDeleteProgram(sgsr2Prog_);
    if (aoTex_)        glDeleteTextures(1, &aoTex_);
    if (focusTex_[0])  glDeleteTextures(1, &focusTex_[0]);
    if (focusTex_[1])  glDeleteTextures(1, &focusTex_[1]);
    if (sgsr2Hist_[0]) glDeleteTextures(1, &sgsr2Hist_[0]);
    if (sgsr2Hist_[1]) glDeleteTextures(1, &sgsr2Hist_[1]);
    if (fbo_)          glDeleteFramebuffers(1, &fbo_);
    if (vao_)          glDeleteVertexArrays(1, &vao_);
    aoProg_ = focusProg_ = sceneProg_ = sgsr2Prog_ = 0;
    aoTex_ = focusTex_[0] = focusTex_[1] = sgsr2Hist_[0] = sgsr2Hist_[1] = 0;
    fbo_ = vao_ = 0;
    depthReady_ = false;
    depthAttempted_ = false;
    focusValid_ = false;
    sgsr2Ready_ = false;
    sgsr2Attempted_ = false;
    sgsr2HistValid_ = false;
    depthW_ = depthH_ = sgsr2W_ = sgsr2H_ = 0;
}

bool Engine::ensureCommon() {
    if (!vao_) glGenVertexArrays(1, &vao_);
    if (!fbo_) glGenFramebuffers(1, &fbo_);
    return vao_ != 0 && fbo_ != 0;
}

bool Engine::ensureDepthProgs(uint32_t w, uint32_t h) {
    if (depthReady_ && depthW_ == w && depthH_ == h) return true;
    if (depthAttempted_ && !depthReady_) return false;
    depthAttempted_ = true;

    if (!ensureCommon()) return false;
    while (glGetError() != GL_NO_ERROR) {}

    if (!aoProg_ || !focusProg_ || !sceneProg_) {
        GLuint vs = compileGlShader(GL_VERTEX_SHADER, kFullVertSrc, "depth-vert");
        if (!vs) return false;
        aoProg_    = linkGlProg(vs, kDepthAoFragSrc,    "depth-ao");
        focusProg_ = linkGlProg(vs, kFocusFragSrc,      "depth-focus");
        sceneProg_ = linkGlProg(vs, kDepthSceneFragSrc, "depth-scene");
        glDeleteShader(vs);
        if (!aoProg_ || !focusProg_ || !sceneProg_) return false;

        aoParams_    = glGetUniformLocation(aoProg_,    "uP");
        sceneParams_ = glGetUniformLocation(sceneProg_, "uP");

        glUseProgram(aoProg_);
        glUniform1i(glGetUniformLocation(aoProg_, "uDepth24"), 0);

        glUseProgram(focusProg_);
        glUniform1i(glGetUniformLocation(focusProg_, "uDepth24"), 0);
        glUniform1i(glGetUniformLocation(focusProg_, "uPrevFocus"), 1);

        glUseProgram(sceneProg_);
        glUniform1i(glGetUniformLocation(sceneProg_, "uSrc"), 0);
        glUniform1i(glGetUniformLocation(sceneProg_, "uDepth24"), 1);
        glUniform1i(glGetUniformLocation(sceneProg_, "uAo"), 2);
        glUniform1i(glGetUniformLocation(sceneProg_, "uFocus"), 3);
        glUseProgram(0);
    }

    if (aoTex_)       { glDeleteTextures(1, &aoTex_); aoTex_ = 0; }
    if (focusTex_[0]) { glDeleteTextures(1, &focusTex_[0]); focusTex_[0] = 0; }
    if (focusTex_[1]) { glDeleteTextures(1, &focusTex_[1]); focusTex_[1] = 0; }

    const GLsizei hw = static_cast<GLsizei>(std::max(1u, w / 2u));
    const GLsizei hh = static_cast<GLsizei>(std::max(1u, h / 2u));
    aoTex_       = makeTex(GL_R8,      hw, hh, GL_LINEAR);
    focusTex_[0] = makeTex(GL_RGBA16F, 1,  1,  GL_NEAREST);
    focusTex_[1] = makeTex(GL_RGBA16F, 1,  1,  GL_NEAREST);

    GLenum err = glGetError();
    if (!aoTex_ || !focusTex_[0] || !focusTex_[1] || err != GL_NO_ERROR) {
        ALOGW("AFME-DEPTH: GL Depth FX init failed (err=0x%x)", err);
        return false;
    }

    depthW_ = w;
    depthH_ = h;
    focusCur_ = 0;
    focusValid_ = false;
    depthReady_ = true;
    ALOGI("AFME-DEPTH: Depth-Aware Kelir ready (%ux%u, AO %dx%d + Auto-Focus + Fog + Outlines)",
          w, h, hw, hh);
    return true;
}

bool Engine::ensureSgsr2Prog(uint32_t w, uint32_t h) {
    if (sgsr2Ready_ && sgsr2W_ == w && sgsr2H_ == h) return true;
    if (sgsr2Attempted_ && !sgsr2Ready_) return false;
    sgsr2Attempted_ = true;

    if (!ensureCommon()) return false;
    while (glGetError() != GL_NO_ERROR) {}

    if (!sgsr2Prog_) {
        GLuint vs = compileGlShader(GL_VERTEX_SHADER, kFullVertSrc, "sgsr2-vert");
        if (!vs) return false;
        sgsr2Prog_ = linkGlProg(vs, kSgsr2TemporalFragSrc, "sgsr2-temporal");
        glDeleteShader(vs);
        if (!sgsr2Prog_) return false;

        sgsr2Params_ = glGetUniformLocation(sgsr2Prog_, "uP");
        glUseProgram(sgsr2Prog_);
        glUniform1i(glGetUniformLocation(sgsr2Prog_, "uCurr"), 0);
        glUniform1i(glGetUniformLocation(sgsr2Prog_, "uHistory"), 1);
        glUniform1i(glGetUniformLocation(sgsr2Prog_, "uMotion"), 2);
        glUniform1i(glGetUniformLocation(sgsr2Prog_, "uDepth24"), 3);
        glUseProgram(0);
    }

    if (sgsr2Hist_[0]) { glDeleteTextures(1, &sgsr2Hist_[0]); sgsr2Hist_[0] = 0; }
    if (sgsr2Hist_[1]) { glDeleteTextures(1, &sgsr2Hist_[1]); sgsr2Hist_[1] = 0; }
    sgsr2Hist_[0] = makeTex(GL_RGBA8, static_cast<GLsizei>(w), static_cast<GLsizei>(h), GL_LINEAR);
    sgsr2Hist_[1] = makeTex(GL_RGBA8, static_cast<GLsizei>(w), static_cast<GLsizei>(h), GL_LINEAR);

    GLenum err = glGetError();
    if (!sgsr2Hist_[0] || !sgsr2Hist_[1] || err != GL_NO_ERROR) {
        ALOGW("AFME-SGSR2: GL init failed (err=0x%x)", err);
        return false;
    }

    sgsr2W_ = w;
    sgsr2H_ = h;
    sgsr2Cur_ = 0;
    sgsr2HistValid_ = false;
    sgsr2Ready_ = true;
    ALOGI("AFME-SGSR2: SGSR 2 Temporal ready (%ux%u, 2-MRT history + variance clamp)", w, h);
    return true;
}

bool Engine::applyDepthFx(GLuint srcTex, GLuint depthTex, GLuint dstTex,
                          uint32_t w, uint32_t h,
                          int mode, float strength, float param, float splitX) {
    if (mode <= kDepthOff || mode > kDepthOutlines || strength <= 1e-4f ||
        !srcTex || !depthTex || !dstTex || w == 0 || h == 0) {
        return false;
    }
    if (!ensureDepthProgs(w, h)) return false;

    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_SCISSOR_TEST);
    glBindVertexArray(vao_);

    // Ensure 24-bit packed depth texture uses NEAREST sampling (never blend MSB/LSB bytes)
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, depthTex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    const GLenum att0 = GL_COLOR_ATTACHMENT0;

    if (mode == kDepthAo) {
        const GLsizei hw = static_cast<GLsizei>(std::max(1u, w / 2u));
        const GLsizei hh = static_cast<GLsizei>(std::max(1u, h / 2u));
        const float aspect = static_cast<float>(w) / static_cast<float>(std::max(1u, h));
        const float radius = 0.6f + 2.2f * std::clamp(param, 0.0f, 1.0f);
        const float focalY = 1.40f;
        const float focalX = focalY / std::max(aspect, 0.25f);
        const float p[16] = {
            static_cast<float>(hw), static_cast<float>(hh),
            1.0f / static_cast<float>(hw), 1.0f / static_cast<float>(hh),
            radius, focalX, focalY, 0.0f,
            0, 0, 0, 0,  0, 0, 0, 0
        };
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo_);
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, aoTex_, 0);
        glDrawBuffers(1, &att0);
        glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 1, &att0);
        glViewport(0, 0, hw, hh);
        glUseProgram(aoProg_);
        glUniform4fv(aoParams_, 4, p);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    } else if (mode == kDepthDof) {
        const int cur = focusCur_;
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo_);
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                               GL_TEXTURE_2D, focusTex_[cur], 0);
        glDrawBuffers(1, &att0);
        glViewport(0, 0, 1, 1);
        glUseProgram(focusProg_);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, focusTex_[1 - cur]);
        glUniform1f(glGetUniformLocation(focusProg_, "uValid"), focusValid_ ? 1.0f : 0.0f);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        focusCur_ = 1 - cur;
        focusValid_ = true;
    }

    // Full-res apply pass
    const float sp[16] = {
        static_cast<float>(w), static_cast<float>(h),
        1.0f / static_cast<float>(w), 1.0f / static_cast<float>(h),
        static_cast<float>(mode), strength, param, splitX,
        0, 0, 0, 0,  0, 0, 0, 0
    };
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo_);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dstTex, 0);
    glDrawBuffers(1, &att0);
    glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 1, &att0);
    glViewport(0, 0, static_cast<GLsizei>(w), static_cast<GLsizei>(h));
    glUseProgram(sceneProg_);
    glUniform4fv(sceneParams_, 4, sp);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, srcTex);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, depthTex);
    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, aoTex_);
    glActiveTexture(GL_TEXTURE3);
    glBindTexture(GL_TEXTURE_2D, focusTex_[1 - focusCur_]);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glBindVertexArray(0);
    glUseProgram(0);
    glActiveTexture(GL_TEXTURE0);
    return true;
}

bool Engine::applySgsr2Temporal(GLuint currTex, GLuint dstTex,
                                uint32_t w, uint32_t h,
                                GLuint mvTex, float mvUvScaleX, float mvUvScaleY,
                                float mvUvLimitX, float mvUvLimitY,
                                GLuint depthTex, float splitX, bool resetHist) {
    if (!currTex || !dstTex || w == 0 || h == 0) return false;
    if (!ensureSgsr2Prog(w, h)) return false;

    const int cur = sgsr2Cur_;
    const bool doReset = resetHist || !sgsr2HistValid_;

    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_SCISSOR_TEST);

    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo_);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, sgsr2Hist_[cur], 0);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT1,
                           GL_TEXTURE_2D, dstTex, 0);
    const GLenum bufs[2] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1 };
    glDrawBuffers(2, bufs);
    glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 2, bufs);
    glViewport(0, 0, static_cast<GLsizei>(w), static_cast<GLsizei>(h));

    const float p[16] = {
        static_cast<float>(w), static_cast<float>(h),
        1.0f / static_cast<float>(w), 1.0f / static_cast<float>(h),
        mvUvScaleX, mvUvScaleY,
        (mvUvLimitX > 0.0f) ? mvUvLimitX : 1.0f,
        (mvUvLimitY > 0.0f) ? mvUvLimitY : 1.0f,
        (mvTex != 0) ? 1.0f : 0.0f,
        (depthTex != 0) ? 1.0f : 0.0f,
        doReset ? 1.0f : 0.0f,
        splitX,
        0, 0, 0, 0
    };

    glUseProgram(sgsr2Prog_);
    glUniform4fv(sgsr2Params_, 4, p);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, currTex);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, sgsr2Hist_[1 - cur]);
    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, mvTex ? mvTex : currTex);
    glActiveTexture(GL_TEXTURE3);
    glBindTexture(GL_TEXTURE_2D, depthTex ? depthTex : currTex);
    if (depthTex) {
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    }

    glBindVertexArray(vao_);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    // Detach COLOR_ATTACHMENT1 so single-target passes sharing fbo_ stay clean
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, 0, 0);
    const GLenum att0 = GL_COLOR_ATTACHMENT0;
    glDrawBuffers(1, &att0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glBindVertexArray(0);
    glUseProgram(0);
    glActiveTexture(GL_TEXTURE0);

    sgsr2Cur_ = 1 - cur;
    sgsr2HistValid_ = true;
    return true;
}

}  // namespace depth_sgsr
}  // namespace shark
