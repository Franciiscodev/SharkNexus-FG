/*
 * SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */
package com.sharknexus.fgcompanion;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.util.Locale;

public class StatusActivity extends Activity {
    private static final int COL_BG = 0xFF191B1E;
    private static final int COL_CARD = 0xFF282E32;
    private static final int COL_L3 = 0xFF30373C;
    private static final int COL_ACCENT = 0xFF00D766;
    private static final int COL_CYAN = 0xFF26C6DA;
    private static final int COL_RED = 0xFFFF5252;
    private static final int COL_TEXT_SUB = 0x80FFFFFF;

    private final Handler mHandler = new Handler(Looper.getMainLooper());
    private TextView mStatusBadge;
    private TextView mFpsHero;
    private TextView mSubInfo;
    private TextView mDetailInfo;
    private TextView mBtnToggle;

    private final Runnable mTick = new Runnable() {
        @Override
        public void run() {
            refreshUi();
            mHandler.postDelayed(this, 1000L);
        }
    };

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        if (Build.VERSION.SDK_INT >= 33) {
            try {
                requestPermissions(new String[] { "android.permission.POST_NOTIFICATIONS" }, 1);
            } catch (Throwable ignored) {}
        }

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(COL_BG);
        root.setPadding(dp(20), dp(42), dp(20), dp(24));

        // Header
        LinearLayout head = new LinearLayout(this);
        head.setOrientation(LinearLayout.HORIZONTAL);
        head.setGravity(Gravity.CENTER_VERTICAL);
        TextView title = new TextView(this);
        title.setText("SHARK NEXUS FG");
        title.setTextColor(Color.WHITE);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18f);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        head.addView(title, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        mStatusBadge = new TextView(this);
        mStatusBadge.setTextColor(COL_ACCENT);
        mStatusBadge.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
        mStatusBadge.setTypeface(Typeface.DEFAULT_BOLD);
        mStatusBadge.setPadding(dp(10), dp(4), dp(10), dp(4));
        GradientDrawable bBg = new GradientDrawable();
        bBg.setColor(0x2600D766);
        bBg.setCornerRadius(dp(4));
        mStatusBadge.setBackground(bBg);
        head.addView(mStatusBadge);
        root.addView(head);

        // Hero Stats Card
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setPadding(dp(18), dp(18), dp(18), dp(18));
        GradientDrawable cBg = new GradientDrawable();
        cBg.setColor(COL_CARD);
        cBg.setStroke(dp(1), 0x33FFFFFF);
        cBg.setCornerRadius(dp(6));
        card.setBackground(cBg);
        LinearLayout.LayoutParams cLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        cLp.topMargin = dp(18);

        mFpsHero = new TextView(this);
        mFpsHero.setTextColor(COL_ACCENT);
        mFpsHero.setTextSize(TypedValue.COMPLEX_UNIT_SP, 30f);
        mFpsHero.setTypeface(Typeface.DEFAULT_BOLD);
        card.addView(mFpsHero);

        mSubInfo = new TextView(this);
        mSubInfo.setTextColor(Color.WHITE);
        mSubInfo.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        mSubInfo.setPadding(0, dp(6), 0, 0);
        card.addView(mSubInfo);

        mDetailInfo = new TextView(this);
        mDetailInfo.setTextColor(COL_TEXT_SUB);
        mDetailInfo.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        mDetailInfo.setPadding(0, dp(8), 0, 0);
        card.addView(mDetailInfo);

        // Quick Actions
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams rLp = new LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        rLp.topMargin = dp(16);

        mBtnToggle = makeBtn("PAUSE FG", COL_L3, Color.WHITE);
        mBtnToggle.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                StateBridge.sendCommand(StatusActivity.this, "TOGGLE_FG");
            }
        });
        LinearLayout.LayoutParams b1 = new LinearLayout.LayoutParams(0, dp(44), 1f);
        b1.rightMargin = dp(10);
        row.addView(mBtnToggle, b1);

        TextView btnDisarm = makeBtn("DISARM", 0x33FF5252, COL_RED);
        btnDisarm.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                StateBridge.sendCommand(StatusActivity.this, "DISARM_ACTIVE");
            }
        });
        row.addView(btnDisarm, new LinearLayout.LayoutParams(0, dp(44), 1f));
        card.addView(row, rLp);
        root.addView(card, cLp);

        TextView hint = new TextView(this);
        hint.setText("Configure armed games and AFME settings inside the KernelSU / Magisk WebUI.\n" +
                     "This lightweight companion only runs its persistent stats notification while an armed game is active.");
        hint.setTextColor(COL_TEXT_SUB);
        hint.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        hint.setPadding(0, dp(18), 0, 0);
        root.addView(hint);

        setContentView(root);
    }

    private TextView makeBtn(String label, int bg, int fg) {
        TextView tv = new TextView(this);
        tv.setText(label);
        tv.setTextColor(fg);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        tv.setGravity(Gravity.CENTER);
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(bg);
        gd.setCornerRadius(dp(4));
        tv.setBackground(gd);
        return tv;
    }

    @Override
    protected void onResume() {
        super.onResume();
        refreshUi();
        mHandler.postDelayed(mTick, 1000L);
    }

    @Override
    protected void onPause() {
        mHandler.removeCallbacks(mTick);
        super.onPause();
    }

    private void refreshUi() {
        StateBridge.State st = StateBridge.readState(this);
        if (!st.alive) {
            mStatusBadge.setText("OFFLINE");
            mStatusBadge.setTextColor(COL_RED);
            mFpsHero.setText("Daemon Standby");
            mSubInfo.setText("snge_daemon is not running");
            mDetailInfo.setText("Ensure the Shark Nexus FG Magisk/KSU module is enabled.");
            mBtnToggle.setEnabled(false);
            return;
        }
        mStatusBadge.setText(st.sessionActive ? "LIVE" : "READY");
        mStatusBadge.setTextColor(st.sessionActive ? COL_ACCENT : COL_CYAN);
        if (st.sessionActive) {
            String appName = StateBridge.resolveAppLabel(this, st.activePkg);
            mFpsHero.setText(st.fgPaused
                ? "FG PAUSED"
                : String.format(Locale.US, "%d FPS  (%d+%d)", st.totalFps, st.realFps, st.genFps));
            mSubInfo.setText(appName + " · " + st.mult + "\u00D7 " + StateBridge.methodLabel(st.method, st.interp));
            mDetailInfo.setText("Lapis: " + st.lapisState.toUpperCase(Locale.US) +
                " · Panel: " + st.panelHz + " Hz · GPU: " + st.gpuModel);
            mBtnToggle.setEnabled(true);
            mBtnToggle.setText(st.fgPaused ? "RESUME FG" : "PAUSE FG");
            if (st.companionEnabled) {
                try { startForegroundService(new Intent(this, GfxStatsService.class)); } catch (Throwable ignored) {}
            }
        } else {
            mFpsHero.setText("Standby");
            mSubInfo.setText(st.armedCount + " armed game(s) ready");
            mDetailInfo.setText("VK OEM: " + (st.vkReady ? "READY" : "OFF") +
                " · GLES Zygisk: " + (st.glReady ? "READY" : "OFF") +
                " · GPU: " + st.gpuModel);
            mBtnToggle.setEnabled(false);
            if (st.companionEnabled && "always".equals(st.companionMode)) {
                try { startForegroundService(new Intent(this, GfxStatsService.class)); } catch (Throwable ignored) {}
            }
        }
    }
}
