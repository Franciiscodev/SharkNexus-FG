/*
 * SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */
package com.sharknexus.fgcompanion;

import android.content.Context;
import android.content.pm.ApplicationInfo;
import android.content.pm.PackageManager;
import android.text.TextUtils;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStreamReader;

public final class StateBridge {
    public static final String ACTION_SESSION_START = "com.sharknexus.fgcompanion.ACTION_SESSION_START";
    public static final String ACTION_SESSION_STOP = "com.sharknexus.fgcompanion.ACTION_SESSION_STOP";
    public static final String ACTION_TOGGLE_FG = "com.sharknexus.fgcompanion.ACTION_TOGGLE_FG";
    public static final String ACTION_DISARM_ACTIVE = "com.sharknexus.fgcompanion.ACTION_DISARM_ACTIVE";

    public static final class State {
        public String version = "1.0.0";
        public int daemonPid = 0;
        public long updatedTs = 0L;
        public boolean vkReady = false;
        public boolean glReady = false;
        public boolean afme2Hw = false;
        public String gpuModel = "";
        public int panelHz = 120;
        public int armedCount = 0;
        public boolean sessionActive = false;
        public String activePkg = "";
        public int activePid = 0;
        public boolean fgPaused = false;
        public boolean gpuFloorActive = false;
        public int mult = 2;
        public int method = 0;
        public boolean interp = false;
        public boolean hudClean = false;
        public int sgsr = 0;
        public int af = 0;
        public boolean companionEnabled = true;
        public String companionMode = "active";
        public int realFps = 0;
        public int genFps = 0;
        public int totalFps = 0;
        public String lapisState = "off";
        public boolean alive = false;
    }

    private StateBridge() {}

    public static State readState(Context ctx) {
        State st = new State();
        File f = new File(ctx.getFilesDir(), "gfx_state");
        if (!f.exists() || !f.canRead()) return st;

        BufferedReader br = null;
        try {
            br = new BufferedReader(new InputStreamReader(new FileInputStream(f), "UTF-8"));
            String line;
            while ((line = br.readLine()) != null) {
                int eq = line.indexOf('=');
                if (eq <= 0) continue;
                String k = line.substring(0, eq).trim();
                String v = line.substring(eq + 1).trim();
                if ("version".equals(k)) st.version = v;
                else if ("daemon_pid".equals(k)) st.daemonPid = parseInt(v, 0);
                else if ("updated_ts".equals(k)) st.updatedTs = parseLong(v, 0L);
                else if ("vk_ready".equals(k)) st.vkReady = "1".equals(v);
                else if ("gl_ready".equals(k)) st.glReady = "1".equals(v);
                else if ("afme2_hw".equals(k)) st.afme2Hw = "1".equals(v);
                else if ("gpu_model".equals(k)) st.gpuModel = v;
                else if ("panel_hz".equals(k)) st.panelHz = parseInt(v, 120);
                else if ("armed_count".equals(k)) st.armedCount = parseInt(v, 0);
                else if ("session_active".equals(k)) st.sessionActive = "1".equals(v);
                else if ("active_pkg".equals(k)) st.activePkg = v;
                else if ("active_pid".equals(k)) st.activePid = parseInt(v, 0);
                else if ("fg_paused".equals(k)) st.fgPaused = "1".equals(v);
                else if ("gpu_floor_active".equals(k)) st.gpuFloorActive = "1".equals(v);
                else if ("mult".equals(k)) st.mult = parseInt(v, 2);
                else if ("method".equals(k)) st.method = parseInt(v, 0);
                else if ("interp".equals(k)) st.interp = "1".equals(v);
                else if ("hud_clean".equals(k)) st.hudClean = "1".equals(v);
                else if ("sgsr".equals(k)) st.sgsr = parseInt(v, 0);
                else if ("af".equals(k)) st.af = parseInt(v, 0);
                else if ("companion_enabled".equals(k)) st.companionEnabled = !"0".equals(v);
                else if ("companion_mode".equals(k)) st.companionMode = TextUtils.isEmpty(v) ? "active" : v;
                else if ("real_fps".equals(k)) st.realFps = parseInt(v, 0);
                else if ("gen_fps".equals(k)) st.genFps = parseInt(v, 0);
                else if ("total_fps".equals(k)) st.totalFps = parseInt(v, 0);
                else if ("lapis_state".equals(k)) st.lapisState = TextUtils.isEmpty(v) ? "off" : v;
            }
            long nowSec = System.currentTimeMillis() / 1000L;
            st.alive = st.daemonPid > 0 && st.updatedTs > 0 && Math.abs(nowSec - st.updatedTs) <= 30L;
        } catch (Throwable ignored) {
        } finally {
            if (br != null) {
                try { br.close(); } catch (Throwable ignored) {}
            }
        }
        return st;
    }

    public static void sendCommand(Context ctx, String cmd) {
        if (TextUtils.isEmpty(cmd)) return;
        File dir = ctx.getFilesDir();
        if (!dir.exists()) dir.mkdirs();
        File tmp = new File(dir, "gfx_cmd.tmp");
        File dst = new File(dir, "gfx_cmd");
        FileOutputStream fos = null;
        try {
            fos = new FileOutputStream(tmp, false);
            fos.write((cmd + "\n").getBytes("UTF-8"));
            fos.flush();
            fos.close();
            fos = null;
            tmp.renameTo(dst);
        } catch (Throwable ignored) {
        } finally {
            if (fos != null) {
                try { fos.close(); } catch (Throwable ignored) {}
            }
        }
    }

    public static String resolveAppLabel(Context ctx, String pkg) {
        if (TextUtils.isEmpty(pkg)) return "Standby";
        try {
            PackageManager pm = ctx.getPackageManager();
            ApplicationInfo ai = pm.getApplicationInfo(pkg, 0);
            CharSequence label = pm.getApplicationLabel(ai);
            if (!TextUtils.isEmpty(label)) return label.toString();
        } catch (Throwable ignored) {}
        int dot = pkg.lastIndexOf('.');
        return (dot > 0 && dot + 1 < pkg.length()) ? pkg.substring(dot + 1) : pkg;
    }

    public static String methodLabel(int method, boolean interp) {
        if (method == 1) return "Motion";
        if (method == 2) return interp ? "Luwes Interp" : "Luwes Flow";
        return "Extrapolate";
    }

    private static int parseInt(String s, int defVal) {
        try { return Integer.parseInt(s); } catch (Throwable t) { return defVal; }
    }

    private static long parseLong(String s, long defVal) {
        try { return Long.parseLong(s); } catch (Throwable t) { return defVal; }
    }
}
