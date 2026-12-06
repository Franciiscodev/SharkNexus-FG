/*
 * Copyright (C) 2025-2026 IRedDragonICY
 * SPDX-License-Identifier: Apache-2.0
 *
 * AFME core — see afme_core.h.
 *
 * Every constant in the control law below was measured on device (onyx,
 * Adreno 840, 120Hz) rather than chosen. Where a value looks arbitrary the
 * comment says what it was tuned against; please do not "clean them up".
 */
#include "afme_core.h"

#include <cmath>
#include <cstdlib>
#include <ctime>
#ifdef SHARK_HYPEROS_PORT
// [SHARK-PATCH] Headers for /proc/self/cmdline + UID marker gate
#include <cstdio>
#include <cstring>
#include <unistd.h>
#endif

#include <android/log.h>
#include <cutils/properties.h>

#ifndef LOG_TAG
#define LOG_TAG "AFME"
#endif
#define ALOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define ALOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)

namespace afme {
namespace {

/** Sub-millisecond intervals are measurement noise; 200ms+ is a hitch. */
bool plausibleIntervalMs(float ms) { return ms > 0.05f && ms < 200.0f; }

/** Standard EMA used for every smoothed quantity here (alpha = 0.1). */
void feedEma(float& ema, float sample) {
    ema = (ema <= 0.0f) ? sample : ema * 0.9f + sample * 0.1f;
}

bool propBool(const char* name, const char* def) {
    char value[PROPERTY_VALUE_MAX];
    property_get(name, value, def);
    return value[0] == '1';
}

int propInt(const char* name, const char* def) {
    char value[PROPERTY_VALUE_MAX];
    property_get(name, value, def);
    return atoi(value);
}

}  // namespace

// ─── Clock ──────────────────────────────────────────────────────────────────

int64_t nowNs() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

bool sleepNs(int64_t ns, int64_t maxNs) {
    if (ns <= 300000LL || ns >= maxNs) return false;
    struct timespec req = { (time_t)(ns / 1000000000LL),
                            (long)(ns % 1000000000LL) };
    nanosleep(&req, nullptr);
    return true;
}

// ─── Configuration ──────────────────────────────────────────────────────────

Config& config() {
    static Config instance;
    return instance;
}

#ifdef SHARK_HYPEROS_PORT
// [SHARK-PATCH] Stock HyperOS loads Vulkan layers globally when debug.vulkan.layers is set.
// Match /proc/self/cmdline against persist.sys.afme.app (comma-separated packages) so
// non-target apps (SystemUI, HWUI, Launcher, etc.) always run in pure zero-overhead passthrough.
const char* processName() {
    static char sName[256] = {};
    static bool sLoaded = false;
    if (!sLoaded) {
        sLoaded = true;
        FILE* f = fopen("/proc/self/cmdline", "rb");
        if (f) {
            size_t n = fread(sName, 1, sizeof(sName) - 1, f);
            fclose(f);
            sName[n] = '\0';
            // cmdline is NUL-delimited; keep argv[0] only
            char* nul = static_cast<char*>(memchr(sName, '\0', n));
            if (nul) *nul = '\0';
        }
    }
    return sName;
}

bool isProcessArmed() {
    // [SHARK-PATCH] Fast path: optional UID marker (/data/misc/framefx/armed/<uid>)
    char marker[96];
    snprintf(marker, sizeof(marker), "/data/misc/framefx/armed/%u",
             static_cast<unsigned>(getuid()));
    if (access(marker, F_OK) == 0) return true;

    const char* proc = processName();
    if (!proc || proc[0] == '\0') return false;

    char allow[PROPERTY_VALUE_MAX];
    property_get("persist.sys.afme.app", allow, "");
    if (allow[0] == '\0') return false;

    const char* p = allow;
    while (*p) {
        while (*p == ',' || *p == ';' || *p == ' ' || *p == '\t') p++;
        if (!*p) break;
        const char* start = p;
        while (*p && *p != ',' && *p != ';' && *p != ' ' && *p != '\t') p++;
        const size_t len = static_cast<size_t>(p - start);
        if (len == 0) continue;
        if (strncmp(proc, start, len) == 0 &&
            (proc[len] == '\0' || proc[len] == ':')) {
            return true;
        }
    }
    return false;
}
#endif

void Config::poll() {
#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Original: enabled.store(propBool("persist.sys.afme.enable", "0"));
    const bool armed = isProcessArmed();
    enabled.store(armed && propBool("persist.sys.afme.enable", "0"));
    if (!armed) {
        af.store(0);
        lodBias.store(0.0f);
        gameVrs.store(0);
        lutMode.store(0);
        hudClean.store(false);
        depthFx.store(0);
        return;
    }
#else
    enabled.store(propBool("persist.sys.afme.enable", "0"));
#endif
    // Defaults ON so an existing setup, which only ever sets .enable when a
    // multiplier is configured, keeps generating exactly as before.
    fg.store(propBool("persist.sys.afme.fg", "1"));

    // Invalid values keep the previous setting rather than snapping to a
    // default: a transiently empty property during a GameSpace write must not
    // drop a running 4x session to 2x for a frame.
    //
    // This is also why `fg` exists rather than multiplier==0 meaning off: a
    // rejected value leaves the LAST GOOD one in force, so writing 0 for "off"
    // left the layer generating at whatever the previous session chose while
    // the panel showed Off. Both writers now publish only 2..4 and use `fg`.
    const int m = propInt("persist.sys.afme.multiplier", "2");
    if (m >= 2 && m <= kMaxMultiplier) multiplier.store(m);

    // AF taps. Unlike the multiplier, an unrecognised value here means "off"
    // rather than "keep": nothing is mid-flight in a sampler, and a bogus value
    // must not leave every texture in the game overridden.
    const int afTaps = propInt("persist.sys.afme.af", "0");
    af.store((afTaps == 2 || afTaps == 4 || afTaps == 8 || afTaps == 16)
                 ? afTaps : 0);

    // Anything unrecognised means extrapolation, which needs no shaders and so
    // can never fail to initialize.
#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Original: method.store(propInt("persist.sys.afme.method", "0") == kMotion ? kMotion : kExtrapolate);
    const int meth = propInt("persist.sys.afme.method", "0");
    method.store((meth == kMotion || meth == kLuwesFlow) ? meth : kExtrapolate);
#else
    method.store(propInt("persist.sys.afme.method", "0") == kMotion
                     ? kMotion : kExtrapolate);
#endif

    // Empty or out of range means auto — compute the phase from the multiplier.
    char value[PROPERTY_VALUE_MAX];
    property_get("persist.sys.afme.factor", value, "");
    const float f = strtof(value, nullptr);
    factorOverride.store((f > 0.0f && f <= 2.0f) ? f : 0.0f);

    const int hz = propInt("persist.sys.afme.display_hz", "120");
    if (hz >= 30 && hz <= 240) displayHz.store(hz);

    const int sgsr = propInt("persist.sys.sgsr.mode", "0");
    if (sgsr >= 0 && sgsr <= 3) sgsrMode.store(sgsr);

    spacing.store(propBool("persist.sys.afme.spacing", "1"));
    limiter.store(propBool("persist.sys.afme.limiter", "1"));
    vrsFg.store(propBool("persist.sys.afme.vrs_fg", "1"));
    hudMask.store(propBool("persist.sys.afme.hud_mask", "1"));
    antiGhost.store(propBool("persist.sys.afme.anti_ghost", "1"));
    smoothMotion.store(propBool("persist.sys.afme.smooth_motion", "1"));
#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Phase 14 (v0.5) runtime properties
    property_get("persist.sys.afme.lod_bias", value, "");
    if (value[0] != '\0') {
        float lb = strtof(value, nullptr);
        if (lb < -4.0f) lb = -4.0f;
        if (lb >  4.0f) lb =  4.0f;
        lodBias.store(lb);
    } else {
        lodBias.store(0.0f);
    }
    const int gvrs = propInt("persist.sys.afme.game_vrs", "0");
    gameVrs.store((gvrs >= 1 && gvrs <= 3) ? gvrs : 0);
    glUnthrottle.store(propBool("persist.sys.afme.gl_unthrottle", "1"));
    property_get("persist.sys.afme.swap_interval", value, "-1");
    const int si = atoi(value);
    swapInterval.store((si == 0 || si == 1) ? si : -1);
    glPrivateCtx.store(propBool("persist.sys.afme.gl_private_ctx", "1"));
    interpolate.store(propBool("persist.sys.afme.interpolate", "0"));
    // [SHARK-PATCH] Phase 16 (v0.7-beta): Lapis HUD-Clean control (+ optional LUT/DepthFX disabled in standalone FG build)
    hudClean.store(propBool("persist.sys.afme.hud_clean", "0"));
#ifdef SHARK_DISABLE_LIVE_FILTERS
    lutMode.store(0);
    depthFx.store(0);
#else
    const int lm = propInt("persist.sys.afme.lut", "0");
    lutMode.store((lm >= 0 && lm <= 5) ? lm : 0);
    property_get("persist.sys.afme.lut_strength", value, "0.85");
    if (value[0] != '\0') {
        float ls = strtof(value, nullptr);
        if (ls < 0.0f) ls = 0.0f;
        if (ls > 1.0f) ls = 1.0f;
        lutStrength.store(ls);
    } else {
        lutStrength.store(0.85f);
    }
    const int dfx = propInt("persist.sys.afme.depth_fx", "0");
    depthFx.store((dfx >= 0 && dfx <= 4) ? dfx : 0);
    property_get("persist.sys.afme.depth_strength", value, "0.70");
    if (value[0] != '\0') {
        float ds = strtof(value, nullptr);
        if (ds < 0.0f) ds = 0.0f;
        if (ds > 1.0f) ds = 1.0f;
        depthStrength.store(ds);
    } else {
        depthStrength.store(0.70f);
    }
    property_get("persist.sys.afme.depth_param", value, "0.50");
    if (value[0] != '\0') {
        float dp = strtof(value, nullptr);
        if (dp < 0.0f) dp = 0.0f;
        if (dp > 1.0f) dp = 1.0f;
        depthParam.store(dp);
    } else {
        depthParam.store(0.50f);
    }
#endif
#endif
}

bool Config::wantMotion() const {
    // sgsr.mode==3 is the legacy spelling of the same request; existing
    // per-game configs still carry it.
    return method.load() == kMotion || sgsrMode.load() == 3;
}

// ─── Engagement gate ────────────────────────────────────────────────────────

bool EngagementGate::check(int64_t now, int w, int h) {
    if (engaged_) return true;

    if (lastNs_ > 0) {
        const float ms = (float)(now - lastNs_) / 1e6f;
        if (ms > 0.05f && ms < kMaxIntervalMs) {
            run_++;
            emaMs_ = (emaMs_ <= 0.0f) ? ms : emaMs_ * 0.8f + ms * 0.2f;
        } else {
            run_ = 0;
            emaMs_ = 0.0f;
        }
    }
    lastNs_ = now;

    if (run_ >= kRunFrames) {
        engaged_ = true;
        ALOGI("AFME: engaged on %dx%d target (%.1ffps sustained over %d frames)",
              w, h, emaMs_ > 0.0f ? 1000.0f / emaMs_ : 0.0f, run_);
    }
    return engaged_;
}

void EngagementGate::reset() {
    engaged_ = false;
    run_     = 0;
    lastNs_  = 0;
    emaMs_   = 0.0f;
}

// ─── Pacer ──────────────────────────────────────────────────────────────────

Pacer::Tier Pacer::selectTier(int mult, int hz) const {
    Tier t;
    // Until a capability estimate exists, honour the requested multiplier and
    // stay unpaceable — the limiter must not sleep a game we know nothing about.
    t.numGen   = mult - 1;
    t.paceable = false;

    const float capFps = (emaWorkMs_ > 0.1f) ? 1000.0f / emaWorkMs_ : 0.0f;
    if (capFps <= 1.0f) return t;

    // Smallest sustainable n wins: highest base rate, lowest latency, fewest
    // artifacts, and total presents still fill every vsync slot.
    //
    // "Smallest" is not a preference, it is a hard requirement: a deeper tier
    // has a LOWER base, and the limiter enforces that base by sleeping the
    // game. Choosing n=3 for a game that free-runs at 56fps drags it down to 30
    // — the user loses half their real frame rate and all of the input
    // responsiveness that goes with it, in exchange for synthetic frames. Never
    // trade real frames for generated ones.
    int chosen = -1;
#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] v2.6-nexus Rev.4: On GPU-bound Vulkan/GLES games, gameWorkMs_ only sees
    // CPU submit time (~5ms -> capFps=190fps) while GPU backpressure happens inside present/fence.
    // Never enter passthrough (n==0) before realFps is measured or when realFps is well below
    // panel Hz — prevents 60fps-capped games on 90/120/144Hz from oscillating 1 <-> 0 every 90 frames.
    const float realFps = (emaFrameMs_ > 0.1f) ? (1000.0f / emaFrameMs_) : 0.0f;
    const bool allowPassthrough =
        (emaFrameMs_ > 0.1f) && (realFps >= (float)hz * 0.90f);
    for (int n = 0; n <= mult - 1; n++) {
        if (n == 0 && !allowPassthrough) continue;
        const float base = (float)hz / (float)(n + 1);
        if (capFps >= base * 1.02f) { chosen = n; break; }
    }
#else
    for (int n = 0; n <= mult - 1; n++) {
        const float base = (float)hz / (float)(n + 1);
        if (capFps >= base * 1.02f) { chosen = n; break; }
    }
#endif

    if (chosen < 0) {
        // No tier is fully sustainable, but a FRAME-RATE-CAPPED game still
        // belongs on the panel grid — the limiter locks it to the tier's base
        // and total presents == panel Hz. Snap to the first tier within a 15%
        // pull-out margin: a 60fps cap on 120Hz picks n=1 (60+60), not n=3
        // (which would force it down to 30).
        //
        // The previous best-effort fallback mapped a capability flickering by
        // +/-1fps around a tier boundary onto DIFFERENT gen counts every few
        // frames; measured on a steady 30fps game the total oscillated
        // 120<->60<->85, so generation "worked" but was invisible.
        // [SHARK-PATCH] v2.6-nexus: Support 144Hz/165Hz panels (72Hz/36Hz vs 60fps/30fps game caps):
        // pull-out margin of 0.78 when hz >= 135 lets 60fps -> n=1 (56.16+) & 30fps -> n=3 (28.08+)
        // cleanly hold cadence without dropping to unpaced or slower 48Hz tiers.
        for (int n = 0; n <= mult - 1; n++) {
#ifdef SHARK_HYPEROS_PORT
            if (n == 0 && !allowPassthrough) continue;
#endif
            const float pullOut = (hz >= 135 && n >= 1) ? 0.78f : 0.85f;
            const float base = (float)hz / (float)(n + 1);
            if (capFps >= base * pullOut) { chosen = n; break; }
        }
    }

    if (chosen >= 0) {
        t.paceable = true;
        t.numGen   = chosen;
        return t;
    }

    // Genuinely slower than the deepest tier's reach: best-effort generation at
    // whatever still fits the panel, unpaced.
    const int slots  = (int)(((float)hz * 1.02f) / capFps);
    int       maxGen = slots - 1;
    if (maxGen < 0) maxGen = 0;
    t.numGen = (maxGen < mult - 1) ? maxGen : (mult - 1);
    return t;
}

int Pacer::applyHysteresis(int want, int mult) {
    // A capability straddling a tier boundary would flip the display cadence
    // every few seconds, which is worse than either steady state. MORE
    // generation means a LOWER paced base, i.e. the safer direction — so
    // respond to capability drops fast (12 frames) and to gains slowly
    // (90 frames, about 2s).
    if (stableGen_ < 0) stableGen_ = want;

    if (want > stableGen_) {
        genDown_ = 0;
        if (++genUp_ >= 12) { stableGen_ = want; genUp_ = 0; }
    } else if (want < stableGen_) {
        genUp_ = 0;
        if (++genDown_ >= 90) { stableGen_ = want; genDown_ = 0; }
    } else {
        genUp_   = 0;
        genDown_ = 0;
    }

    // If the multiplier was lowered mid-session the committed tier can exceed
    // what is now allocated; keep the fresh value until it catches up.
    return (stableGen_ <= mult - 1) ? stableGen_ : want;
}

void Pacer::updateSpacingGovernor(int hz) {
    // A spacing sleep takes wall-clock time from the game thread. That is free
    // when the game is capped below the panel — the usual frame-generation
    // case, where its own limiter simply sleeps less — and expensive when the
    // game is work-bound, where it directly costs real frames. Both look
    // identical in any single measurement (a 30fps cap and a 30fps GPU limit
    // have the same interval), so instead of trying to classify, regulate on
    // the quantity that must not be damaged: the real frame rate.
    if (emaFrameMs_ <= 0.0f) return;

    const float realFps = 1000.0f / emaFrameMs_;

    bestRealFps_ = (realFps > bestRealFps_) ? realFps
                                            : bestRealFps_ * 0.9995f;

    if (lastPaceable_ && stableGen_ >= 0 && hz > 0) {
        // While the limiter is engaged the real rate is DELIBERATELY held at
        // Hz/(n+1). Regulating that against a free-run high-water mark makes
        // the governor read our own limiter as damage and drive the scale to
        // zero — which removes the spacing sleeps, which puts every synthetic
        // frame in the vsync slot immediately after its real frame. That is
        // precisely the strobe this governor exists to prevent, manufactured by
        // the governor itself. Measured on onyx: a ~100fps loading screen sets
        // the mark, the limiter then locks 60, and spacing stays off for the
        // ~500 frames the 0.999/frame decay needs to catch up — long enough to
        // cover most of a combat encounter. Against the paced target instead,
        // holding the target IS success.
        //
        // [SHARK-PATCH] v2.6-nexus: On non-divisor panels (e.g. 60fps-capped game
        // on a 144Hz panel where n=1 target=72fps), comparing against 72*0.94=67.7
        // drove spacingScale_ to 0.0. Track bestRealFps_ as ceiling when the game
        // is steady below target so 60+60 spacing holds at 1.00.
        const float target = (float)hz / (float)(stableGen_ + 1);
        float effectiveTarget = target;
        if (hz >= 135 && bestRealFps_ > 20.0f && bestRealFps_ < target * 0.92f) {
            effectiveTarget = bestRealFps_;
        }
        if (realFps >= effectiveTarget * 0.94f) spacingScale_ += 0.02f;
        else                                    spacingScale_ -= 0.08f;
    } else {
        // Unpaced best-effort: there is no target to hold to, so protect the
        // real rate against its own recent best. Decay the reference so a
        // genuine scene-complexity drop re-baselines instead of pinning the
        // scale at zero forever.
        if (bestRealFps_ > 1.0f && realFps < bestRealFps_ * 0.94f) {
            spacingScale_ -= 0.08f;   // back off fast: we are costing frames
        } else {
            spacingScale_ += 0.02f;   // creep up: 50 frames to full
        }
    }

    if (spacingScale_ < 0.0f) spacingScale_ = 0.0f;
    if (spacingScale_ > 1.0f) spacingScale_ = 1.0f;
}

Pacer::Tier Pacer::beginPresent(int64_t now, int mult, int hz) {
    if (lastPresentNs_ > 0) {
        const float ms = (float)(now - lastPresentNs_) / 1e6f;
        if (plausibleIntervalMs(ms)) feedEma(emaFrameMs_, ms);
    }
    lastPresentNs_ = now;

    updateSpacingGovernor(hz);

    // The game's own work for this frame. AFME's share is folded in at
    // endPresent, once it is known — see emaWorkMs_.
    gameWorkMs_ = (lastReturnNs_ > 0) ? (float)(now - lastReturnNs_) / 1e6f
                                      : 0.0f;
    if (!plausibleIntervalMs(gameWorkMs_)) gameWorkMs_ = 0.0f;

    Tier t = selectTier(mult, hz);
#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Original: if (t.numGen > 0) t.numGen = applyHysteresis(t.numGen, mult);
    // Apply hysteresis for t.numGen == 0 too so games hovering near displayHz do not
    // oscillate 1 <-> 0 every few frames and wipe ctx.hasPrevFrame.
    t.numGen = applyHysteresis(t.numGen, mult);
#else
    if (t.numGen > 0) t.numGen = applyHysteresis(t.numGen, mult);
#endif
    lastPaceable_ = t.paceable;
    return t;
}

void Pacer::abortPresent(int64_t now) {
#ifdef SHARK_HYPEROS_PORT
    // [SHARK-PATCH] Feed gameWorkMs_ into emaWorkMs_ during passthrough too!
    // Otherwise a fast loading screen latches capFps > displayHz (e.g. 299fps),
    // entering passthrough where endPresent() is never called and emaWorkMs_
    // stays frozen forever even after 3D gameplay drops far below panel Hz.
    if (gameWorkMs_ > 0.0f) feedEma(emaWorkMs_, gameWorkMs_);
#endif
    nextDeadlineNs_ = 0;
    lastReturnNs_   = now;  // a passthrough adds no work of its own
    gameWorkMs_     = 0.0f;
}

void Pacer::holdSlot(int slotIndex, int numGen) {
    if (!config().spacing.load(std::memory_order_relaxed)) return;
    if (spacingScale_ <= 0.01f || emaFrameMs_ <= 0.0f) return;
    if (realPresentNs_ <= 0 || slotIndex <= 0) return;

    const int64_t intervalNs = (int64_t)(emaFrameMs_ * 1e6f);
    const int64_t slotNs     = intervalNs / (int64_t)(numGen + 1);
    const int64_t offsetNs   = (int64_t)((float)(slotNs * (int64_t)slotIndex)
                                         * spacingScale_);

    // 50ms ceiling: past that the interval estimate is wrong and sleeping on it
    // would stall the render thread outright.
    sleepNs((realPresentNs_ + offsetNs) - nowNs(), 50000000LL);
}

void Pacer::spaceSynth(int index, int numGen, bool realFirst) {
    holdSlot(realFirst ? index + 1 : index, numGen);
}

void Pacer::spaceRealTail(int numGen) {
    holdSlot(numGen, numGen);
}

int64_t Pacer::endPresent(int64_t end, int numGen, bool paceable,
                          int64_t vsyncNs) {
    // Capability is the GAME's work per frame, excluding both our sleeps and
    // our generation cost.
    //
    // Folding AFME's own cost in here was tried and is wrong: that cost is
    // measured at the CURRENTLY committed tier and then used to judge every
    // other tier, where it would be a different number. Measuring the ~3-synth
    // cost and concluding "only the 3-synth tier is affordable" is circular,
    // and on device it drove a 56fps-capable game to the n=3 tier, whose base
    // is 30 — the limiter then held it there. The tier must be chosen from what
    // the game can do; whether the resulting cadence actually holds is the
    // limiter's problem, not the capability estimate's.
    if (gameWorkMs_ > 0.0f) feedEma(emaWorkMs_, gameWorkMs_);
    gameWorkMs_ = 0.0f;

    if (!config().limiter.load(std::memory_order_relaxed) || numGen <= 0 ||
        !paceable) {
        nextDeadlineNs_ = 0;
        lastReturnNs_   = end;
        return end;
    }

    const int64_t targetNs = (int64_t)(numGen + 1) * vsyncNs;

    if (nextDeadlineNs_ <= 0) {
        nextDeadlineNs_ = end + targetNs;
    } else {
        // 100ms ceiling here rather than 50ms: a deep tier at a low panel rate
        // legitimately asks for a longer hold than a spacing slot ever does.
        if (sleepNs(nextDeadlineNs_ - end, 100000000LL)) end = nowNs();
        nextDeadlineNs_ += targetNs;
        // Fell behind — resync instead of rushing to catch up, which would
        // bunch presents together. Deliberately does NOT deepen the tier:
        // missing the deadline means the game is already slower than this base,
        // so a deeper tier would only sleep it further below a rate it was
        // never reaching. Generation must never cost real frames.
        if (nextDeadlineNs_ < end) nextDeadlineNs_ = end + targetNs;
    }

    lastReturnNs_ = end;
    return end;
}

void Pacer::reset() {
    lastPresentNs_  = 0;
    emaFrameMs_     = 0.0f;
    emaWorkMs_      = 0.0f;
    lastReturnNs_   = 0;
    stableGen_      = -1;
    genUp_          = 0;
    genDown_        = 0;
    realPresentNs_  = 0;
    spacingScale_   = 0.0f;
    bestRealFps_    = 0.0f;
    nextDeadlineNs_ = 0;
    gameWorkMs_     = 0.0f;
    lastPaceable_   = false;
}

// ─── Stats ──────────────────────────────────────────────────────────────────

void Stats::publish(int64_t now) {
    if (baseNs_ == 0) {
        baseNs_   = now;
        baseReal_ = real_;
        baseGen_  = gen_;
        return;
    }

    const double elapsed = (double)(now - baseNs_) / 1e9;
    if (elapsed < 1.0) return;

    const int realFps = (int)((double)(real_ - baseReal_) / elapsed + 0.5);
    const int genFps  = (int)((double)(gen_ - baseGen_) / elapsed + 0.5);

#ifdef SHARK_HYPEROS_PORT
    if (lapisState_ == 3) {
        ALOGI("AFME-STATS real=%d gen=%d total=%d lapis=depth",
              realFps, genFps, realFps + genFps);
    } else if (lapisState_ == 2) {
        ALOGI("AFME-STATS real=%d gen=%d total=%d lapis=scene",
              realFps, genFps, realFps + genFps);
    } else if (lapisState_ == 1) {
        ALOGI("AFME-STATS real=%d gen=%d total=%d lapis=search",
              realFps, genFps, realFps + genFps);
    } else {
        ALOGI("AFME-STATS real=%d gen=%d total=%d", realFps, genFps,
              realFps + genFps);
    }
#else
    ALOGI("AFME-STATS real=%d gen=%d total=%d", realFps, genFps,
          realFps + genFps);
#endif

    baseNs_   = now;
    baseReal_ = real_;
    baseGen_  = gen_;
}

void Stats::reset() {
    baseNs_   = 0;
    baseReal_ = 0;
    baseGen_  = 0;
    real_     = 0;
    gen_      = 0;
}

}  // namespace afme
