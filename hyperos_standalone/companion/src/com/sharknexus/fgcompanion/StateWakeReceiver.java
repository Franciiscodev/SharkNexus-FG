/*
 * SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 */
package com.sharknexus.fgcompanion;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.util.Log;

public class StateWakeReceiver extends BroadcastReceiver {
    private static final String TAG = "SharkGfxCompanion";

    @Override
    public void onReceive(Context context, Intent intent) {
        if (intent == null || intent.getAction() == null) return;
        String action = intent.getAction();
        if (StateBridge.ACTION_SESSION_START.equals(action)) {
            Intent svc = new Intent(context, GfxStatsService.class);
            try {
                context.startForegroundService(svc);
            } catch (Throwable t) {
                Log.w(TAG, "startForegroundService via receiver failed: " + t.getMessage());
            }
        } else if (StateBridge.ACTION_SESSION_STOP.equals(action)) {
            context.stopService(new Intent(context, GfxStatsService.class));
        } else if (StateBridge.ACTION_TOGGLE_FG.equals(action)) {
            StateBridge.sendCommand(context, "TOGGLE_FG");
        } else if (StateBridge.ACTION_DISARM_ACTIVE.equals(action)) {
            StateBridge.sendCommand(context, "DISARM_ACTIVE");
        }
    }
}
