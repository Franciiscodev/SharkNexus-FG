/*
 * SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */
package com.sharknexus.fgcompanion;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;

import java.util.Locale;

public class GfxStatsService extends Service {
    private static final String CHANNEL_ID = "shark_nexus_fg_stats";
    private static final int NOTIF_ID = 4107;
    private static final long POLL_MS = 1000L;

    private final Handler mHandler = new Handler(Looper.getMainLooper());
    private NotificationManager mNm;
    private String mCachedPkg = "";
    private String mCachedLabel = "";
    private boolean mRunning = false;

    private final Runnable mPollTask = new Runnable() {
        @Override
        public void run() {
            if (!mRunning) return;
            StateBridge.State st = StateBridge.readState(GfxStatsService.this);
            boolean shouldKeep = st.alive && st.companionEnabled &&
                (st.sessionActive || "always".equals(st.companionMode));
            if (!shouldKeep) {
                stopSelf();
                return;
            }
            if (mNm != null) {
                mNm.notify(NOTIF_ID, buildNotification(st));
            }
            mHandler.postDelayed(this, POLL_MS);
        }
    };

    @Override
    public void onCreate() {
        super.onCreate();
        mNm = (NotificationManager) getSystemService(NOTIFICATION_SERVICE);
        ensureChannel();
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        StateBridge.State st = StateBridge.readState(this);
        Notification n = buildNotification(st);
        if (Build.VERSION.SDK_INT >= 34) {
            startForeground(NOTIF_ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE);
        } else {
            startForeground(NOTIF_ID, n);
        }
        mRunning = true;
        mHandler.removeCallbacks(mPollTask);
        mHandler.postDelayed(mPollTask, POLL_MS);
        return START_NOT_STICKY;
    }

    @Override
    public void onDestroy() {
        mRunning = false;
        mHandler.removeCallbacks(mPollTask);
        stopForeground(true);
        super.onDestroy();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }

    private void ensureChannel() {
        if (mNm == null) return;
        NotificationChannel ch = new NotificationChannel(
            CHANNEL_ID, "AFME Live Stats", NotificationManager.IMPORTANCE_LOW);
        ch.setDescription("Persistent live Frame Generation FPS and Lapis telemetry");
        ch.setShowBadge(false);
        ch.enableVibration(false);
        ch.setSound(null, null);
        mNm.createNotificationChannel(ch);
    }

    private Notification buildNotification(StateBridge.State st) {
        Intent openIntent = new Intent(this, StatusActivity.class);
        openIntent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_SINGLE_TOP);
        int piFlags = PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE;
        PendingIntent contentPi = PendingIntent.getActivity(this, 0, openIntent, piFlags);

        String title;
        String sub;
        String big;
        if (st.sessionActive) {
            if (!st.activePkg.equals(mCachedPkg)) {
                mCachedPkg = st.activePkg;
                mCachedLabel = StateBridge.resolveAppLabel(this, st.activePkg);
            }
            String method = StateBridge.methodLabel(st.method, st.interp);
            String lapis = st.lapisState.toUpperCase(Locale.US);
            if (st.fgPaused) {
                title = "Shark Nexus FG · PAUSED";
                sub = mCachedLabel + " · Frame Generation paused";
            } else if (st.totalFps > 0) {
                title = String.format(Locale.US, "%d FPS (%d Real + %d Gen)",
                    st.totalFps, st.realFps, st.genFps);
                sub = String.format(Locale.US, "%s · %d\u00D7 %s · Lapis: %s",
                    mCachedLabel, st.mult, method, lapis);
            } else {
                title = String.format(Locale.US, "Shark Nexus FG · %d\u00D7 Armed", st.mult);
                sub = String.format(Locale.US, "%s · Waiting for game render loop...", mCachedLabel);
            }
            String sgsrTxt = st.sgsr == 2 ? "SGSR 2" : (st.sgsr == 1 ? "SGSR 1" : "Off");
            String afTxt = st.af > 0 ? (st.af + "\u00D7") : "Off";
            big = sub + "\nSGSR: " + sgsrTxt + " · AF: " + afTxt +
                " · GPU Floor: " + (st.gpuFloorActive ? "ON" : "Off") +
                " · Panel: " + st.panelHz + " Hz";
        } else {
            title = "Shark Nexus FG · Standby";
            sub = st.armedCount + " armed game(s) · " +
                (st.vkReady ? "VK OEM" : "VK Off") + " + " + (st.glReady ? "GLES" : "GLES Off");
            big = sub + "\nGPU: " + (st.gpuModel.isEmpty() ? "Adreno" : st.gpuModel) +
                " · Daemon PID " + st.daemonPid;
        }

        Notification.Builder b = new Notification.Builder(this, CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_snge_hex)
            .setColor(0xFF00D766)
            .setContentTitle(title)
            .setContentText(sub)
            .setStyle(new Notification.BigTextStyle().bigText(big))
            .setContentIntent(contentPi)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setShowWhen(false);

        if (st.sessionActive) {
            Intent toggleIntent = new Intent(this, StateWakeReceiver.class);
            toggleIntent.setAction(StateBridge.ACTION_TOGGLE_FG);
            PendingIntent togglePi = PendingIntent.getBroadcast(this, 1, toggleIntent, piFlags);
            b.addAction(new Notification.Action.Builder(
                null, st.fgPaused ? "Resume FG" : "Pause FG", togglePi).build());

            Intent disarmIntent = new Intent(this, StateWakeReceiver.class);
            disarmIntent.setAction(StateBridge.ACTION_DISARM_ACTIVE);
            PendingIntent disarmPi = PendingIntent.getBroadcast(this, 2, disarmIntent, piFlags);
            b.addAction(new Notification.Action.Builder(null, "Disarm", disarmPi).build());
        }

        return b.build();
    }
}
