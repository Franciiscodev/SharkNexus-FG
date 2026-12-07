/*
 * SPDX-FileCopyrightText: 2026 Shark Nexus FG - HyperOS Contributors
 * SPDX-License-Identifier: LicenseRef-IRedDragonICY-NC-1.0
 *
 * KernelSU / SukiSU / Magisk WebUI Controller for Shark Nexus FG - HyperOS
 */
(() => {
  'use strict';

  const CFG_DIR = '/data/adb/shark_gfx';
  const GAMES_CONF = `${CFG_DIR}/games.conf`;
  const GLOBAL_CONF = `${CFG_DIR}/global.conf`;
  const STATUS_JSON = '/dev/.snge/status.json';
  const CMD_FILE = '/dev/.snge/cmd';
  const PID_FILE = '/dev/.snge/snge_daemon.pid';
  const MOD_DIR = '/data/adb/modules/shark_nexus_fg';

  const METHOD_NAMES = ['Auto', 'Motion', 'Luwes'];
  const SGSR_NAMES = ['Off', 'SGSR 1', 'SGSR 2'];

  let cbSeq = 0;
  const hasKsu = () => typeof window.ksu !== 'undefined' && typeof window.ksu.exec === 'function';

  function execRoot(cmd) {
    if (!hasKsu()) {
      return Promise.resolve({ errno: 0, stdout: mockExec(cmd), stderr: '' });
    }
    return new Promise((resolve) => {
      const cbName = `__snge_cb_${Date.now()}_${++cbSeq}`;
      window[cbName] = (errno, stdout, stderr) => {
        delete window[cbName];
        resolve({ errno: Number(errno) || 0, stdout: String(stdout || ''), stderr: String(stderr || '') });
      };
      try {
        window.ksu.exec(cmd, '{}', cbName);
      } catch (e) {
        delete window[cbName];
        resolve({ errno: 1, stdout: '', stderr: String(e) });
      }
    });
  }

  // Offline desktop preview mock (never runs when inside KernelSU/MMRL)
  let mockGames = {
    'com.miHoYo.GenshinImpact': defaultProfile('com.miHoYo.GenshinImpact', { armed: 1, mult: 2, method: 2, interp: 1, hud_clean: 1, sgsr: 2, af: 8, gpu_floor: 1 }),
    'com.kurogame.wutheringwaves.global': defaultProfile('com.kurogame.wutheringwaves.global', { armed: 1, mult: 2, method: 0, hud_clean: 1 }),
  };
  let mockGlobal = { companion_enabled: 1, companion_mode: 'active', display_hz_override: 0 };

  function mockExec(cmd) {
    if (cmd.includes('status.json')) {
      return JSON.stringify({
        version: '1.0.0', daemon_pid: 4201, updated_ts: Math.floor(Date.now() / 1000),
        vk_ready: 1, gl_ready: 1, afme2_hw: 0, gpu_vendor: 'adreno', gpu_model: 'Adreno735 (Preview)',
        panel_hz: 120, screen_on: 1, armed_count: Object.values(mockGames).filter(g => g.armed).length,
        session_active: true, active_pkg: 'com.miHoYo.GenshinImpact', active_pid: 14819,
        fg_paused: 0, gpu_floor_active: 1, mult: 2, method: 2, interp: 1, hud_clean: 1, sgsr: 2, af: 8,
        companion_enabled: mockGlobal.companion_enabled, companion_mode: mockGlobal.companion_mode,
        real_fps: 60, gen_fps: 60, total_fps: 120, lapis_state: 'depth',
      });
    }
    if (cmd.includes('pm list packages')) {
      return [
        'package:com.miHoYo.GenshinImpact',
        'package:com.kurogame.wutheringwaves.global',
        'package:com.tencent.tmgp.pubgmhd',
        'package:com.futuremark.dmandroid.application',
      ].join('\n');
    }
    if (cmd.includes('games.conf')) return Object.values(mockGames).map(serializeProfile).join('\n');
    if (cmd.includes('global.conf')) return `companion_enabled=${mockGlobal.companion_enabled}\ncompanion_mode=${mockGlobal.companion_mode}\ndisplay_hz_override=${mockGlobal.display_hz_override}\n`;
    if (cmd.includes('pm path com.sharknexus.fgcompanion')) return 'package:/system/priv-app/SharkGfxCompanion/SharkGfxCompanion.apk';
    return '';
  }

  function defaultProfile(pkg, overrides = {}) {
    return Object.assign({
      pkg, armed: 0, fg: 1, mult: 2, method: 1, interp: 0,
      hud_clean: 0, hud_mask: 1, anti_ghost: 1, vrs_fg: 1,
      sgsr: 0, af: 0, lod_bias: '0.00', game_vrs: 0, gpu_floor: 1,
    }, overrides);
  }

  function isSafePkg(s) {
    return /^[a-zA-Z0-9_]+(\.[a-zA-Z0-9_]+)+$/.test(s) && s.length <= 128;
  }

  function parseGamesConf(text) {
    const map = {};
    for (const raw of text.split('\n')) {
      const line = raw.trim();
      if (!line || line.startsWith('#')) continue;
      const p = line.split('|');
      if (p.length < 2 || !isSafePkg(p[0])) continue;
      map[p[0]] = defaultProfile(p[0], {
        armed: Number(p[1]) ? 1 : 0,
        fg: p[2] !== undefined ? (Number(p[2]) ? 1 : 0) : 1,
        mult: Math.min(4, Math.max(2, Number(p[3]) || 2)),
        method: p[4] !== undefined && p[4] !== '' ? Math.min(2, Math.max(0, Number(p[4]))) : 1,
        interp: Number(p[5]) ? 1 : 0,
        hud_clean: Number(p[6]) ? 1 : 0,
        hud_mask: p[7] !== undefined ? (Number(p[7]) ? 1 : 0) : 1,
        anti_ghost: p[8] !== undefined ? (Number(p[8]) ? 1 : 0) : 1,
        vrs_fg: p[9] !== undefined ? (Number(p[9]) ? 1 : 0) : 1,
        sgsr: Math.min(2, Math.max(0, Number(p[10]) || 0)),
        af: [0, 2, 4, 8, 16].includes(Number(p[11])) ? Number(p[11]) : 0,
        lod_bias: Number.isFinite(Number(p[12])) ? Number(p[12]).toFixed(2) : '0.00',
        game_vrs: Math.min(3, Math.max(0, Number(p[13]) || 0)),
        gpu_floor: p[14] !== undefined && p[14] !== '' ? (Number(p[14]) ? 1 : 0) : 1,
      });
    }
    return map;
  }

  function serializeProfile(g) {
    return [
      g.pkg, g.armed, g.fg, g.mult, g.method, g.interp,
      g.hud_clean, g.hud_mask, g.anti_ghost, g.vrs_fg,
      g.sgsr, g.af, g.lod_bias, g.game_vrs, g.gpu_floor,
    ].join('|');
  }

  // App state
  let profiles = {};
  let installedPkgs = [];
  let globalCfg = { companion_enabled: 1, companion_mode: 'active', display_hz_override: 0 };
  let activeFilter = 'all';
  let editingPkg = null;
  let lastStatus = null;

  const $ = (id) => document.getElementById(id);

  let toastTimer = null;
  function showToast(msg) {
    const t = $('toast');
    t.textContent = msg;
    t.classList.remove('hidden');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.add('hidden'), 2400);
  }

  async function signalDaemonReload() {
    if (!hasKsu()) return;
    await execRoot(`[ -f "${PID_FILE}" ] && kill -USR1 "$(cat "${PID_FILE}")" 2>/dev/null || true`);
  }

  async function sendDaemonCmd(cmd) {
    if (!hasKsu()) {
      showToast(`Preview: sent ${cmd}`);
      return;
    }
    await execRoot(`mkdir -p /dev/.snge && printf '%s\\n' '${cmd}' >> "${CMD_FILE}" && [ -f "${PID_FILE}" ] && kill -USR1 "$(cat "${PID_FILE}")" 2>/dev/null || true`);
  }

  async function persistGamesConf() {
    const lines = ['# pkg|armed|fg|mult|method|interp|hud_clean|hud_mask|anti_ghost|vrs_fg|sgsr|af|lod|gvrs|gpu_floor'];
    for (const pkg of Object.keys(profiles).sort()) {
      const g = profiles[pkg];
      if (!isSafePkg(g.pkg)) continue;
      lines.push(serializeProfile(g));
    }
    if (!hasKsu()) {
      mockGames = { ...profiles };
      return;
    }
    const payload = lines.join('\n') + '\n';
    const cmd = `mkdir -p "${CFG_DIR}" && chmod 0700 "${CFG_DIR}" && cat <<'SNGE_EOF' > "${GAMES_CONF}.tmp"\n${payload}SNGE_EOF\nmv -f "${GAMES_CONF}.tmp" "${GAMES_CONF}"`;
    await execRoot(cmd);
    await signalDaemonReload();
  }

  async function persistGlobalConf() {
    if (!hasKsu()) {
      mockGlobal = { ...globalCfg };
      return;
    }
    const payload =
      `companion_enabled=${globalCfg.companion_enabled}\n` +
      `companion_mode=${globalCfg.companion_mode}\n` +
      `display_hz_override=${globalCfg.display_hz_override}\n`;
    const cmd = `mkdir -p "${CFG_DIR}" && chmod 0700 "${CFG_DIR}" && cat <<'SNGE_EOF' > "${GLOBAL_CONF}.tmp"\n${payload}SNGE_EOF\nmv -f "${GLOBAL_CONF}.tmp" "${GLOBAL_CONF}"`;
    await execRoot(cmd);
    await signalDaemonReload();
  }

  async function refreshStatus() {
    const cmd = hasKsu()
      ? `dp=""; [ -f "${PID_FILE}" ] && dp="$(cat "${PID_FILE}" 2>/dev/null)"; if [ -n "$dp" ] && [ -d "/proc/$dp" ]; then echo "PROC_ALIVE=1"; else echo "PROC_ALIVE=0"; fi; cat "${STATUS_JSON}" 2>/dev/null`
      : `cat "${STATUS_JSON}" 2>/dev/null`;
    const res = await execRoot(cmd);
    let rawOut = res.stdout || '';
    let procAlive = !hasKsu();
    if (rawOut.startsWith('PROC_ALIVE=')) {
      const nl = rawOut.indexOf('\n');
      const hdr = nl >= 0 ? rawOut.slice(0, nl).trim() : rawOut.trim();
      procAlive = hdr === 'PROC_ALIVE=1';
      rawOut = nl >= 0 ? rawOut.slice(nl + 1) : '';
    }
    let st = null;
    try { st = JSON.parse(rawOut); } catch (_) { st = null; }
    lastStatus = st;

    const nowSec = Math.floor(Date.now() / 1000);
    const freshTs = st && st.daemon_pid > 0 && Math.abs(nowSec - st.updated_ts) <= 30;
    const alive = !!(st && st.daemon_pid > 0 && (procAlive || freshTs));
    if (alive && procAlive && !freshTs) {
      signalDaemonReload();
    }

    const db = $('daemonBadge');
    if (!alive) {
      db.className = 'badge badge-red';
      db.textContent = 'DAEMON OFFLINE';
      return;
    }
    if (st.session_active) {
      db.className = 'badge badge-green';
      db.textContent = st.total_fps > 0 ? `LIVE · ${st.total_fps} FPS` : 'SESSION ACTIVE';
    } else {
      db.className = 'badge badge-green';
      db.textContent = `ONLINE · v${st.version}`;
    }

    $('armedCountPill').textContent = String(st.armed_count || 0);
    $('sessionCard').classList.toggle('session-live', !!st.session_active);
    $('valRealFps').textContent = String(st.real_fps || 0);
    $('valGenFps').textContent = String(st.gen_fps || 0);
    $('valTotalFps').textContent = String(st.total_fps || 0);

    const lb = $('lapisBadge');
    const lState = (st.lapis_state || 'off').toUpperCase();
    lb.textContent = `LAPIS: ${lState}`;
    lb.className = 'badge ' + (lState === 'DEPTH' ? 'badge-green' : lState === 'SCENE' ? 'badge-cyan' : lState === 'SEARCH' ? 'badge-amber' : 'badge-dim');

    $('valActivePkg').textContent = st.session_active ? st.active_pkg : 'Idle (waiting for armed game)';
    if (st.session_active) {
      const mName = METHOD_NAMES[st.method] || 'Motion';
      const sName = SGSR_NAMES[st.sgsr] || 'Off';
      const pauseTxt = st.fg_paused ? ' [PAUSED]' : '';
      $('valPipeline').textContent = `${st.mult}× ${mName} · SGSR: ${sName} · AF: ${st.af ? st.af + '×' : 'Off'}${pauseTxt}`;
    } else {
      $('valPipeline').textContent = st.armed_count > 0 ? `${st.armed_count} game(s) armed · Ready` : 'No games armed';
    }

    const tBtn = $('btnToggleFg');
    tBtn.disabled = !st.session_active;
    tBtn.textContent = st.fg_paused ? 'RESUME FG' : 'PAUSE FG';

    const bVk = $('badgeVk');
    bVk.textContent = st.vk_ready ? 'READY' : 'MISSING';
    bVk.className = 'badge ' + (st.vk_ready ? 'badge-green' : 'badge-red');

    const bGl = $('badgeGl');
    bGl.textContent = st.gl_ready ? 'READY' : 'MISSING';
    bGl.className = 'badge ' + (st.gl_ready ? 'badge-green' : 'badge-red');

    $('valGpuSub').textContent = st.gpu_model ? `${st.gpu_model} (${st.gpu_vendor})` : `GPU vendor: ${st.gpu_vendor}`;
    const bHw = $('badgeHwGen');
    bHw.textContent = st.afme2_hw ? 'AFME 2.0 HW' : 'AFME 1.0 HW';
    bHw.className = 'badge ' + (st.afme2_hw ? 'badge-green' : 'badge-cyan');

    $('valDaemonSub').textContent = `PID ${st.daemon_pid} · ${st.armed_count} armed · ${st.gpu_floor_active ? 'GPU Floor ON' : 'GPU Floor idle'}`;
    $('badgePanelHz').textContent = `${st.panel_hz || 120} Hz`;
  }

  async function loadGamesAndPackages() {
    const [gRes, pRes] = await Promise.all([
      execRoot(`cat "${GAMES_CONF}" 2>/dev/null`),
      execRoot('pm list packages -3 2>/dev/null | sed "s/^package://" | sort'),
    ]);
    profiles = parseGamesConf(gRes.stdout);
    const pkgs = pRes.stdout.split('\n').map(s => s.trim()).filter(isSafePkg);
    for (const p of Object.keys(profiles)) {
      if (!pkgs.includes(p)) pkgs.push(p);
    }
    installedPkgs = pkgs.sort((a, b) => {
      const aa = profiles[a] && profiles[a].armed ? 1 : 0;
      const bb = profiles[b] && profiles[b].armed ? 1 : 0;
      if (aa !== bb) return bb - aa;
      return a.localeCompare(b);
    });
    $('armedCountPill').textContent = String(Object.values(profiles).filter(g => g.armed).length);
    renderGamesList();
  }

  function renderGamesList() {
    const list = $('gamesList');
    const q = ($('gameSearch').value || '').trim().toLowerCase();
    const filtered = installedPkgs.filter((pkg) => {
      const armed = profiles[pkg] && profiles[pkg].armed === 1;
      if (activeFilter === 'armed' && !armed) return false;
      if (q && !pkg.toLowerCase().includes(q)) return false;
      return true;
    });

    if (filtered.length === 0) {
      list.innerHTML = `<div class="empty-msg">${activeFilter === 'armed' ? 'No armed games yet. Switch to ALL to arm a game.' : 'No matching packages found.'}</div>`;
      return;
    }

    list.innerHTML = '';
    for (const pkg of filtered) {
      const g = profiles[pkg] || defaultProfile(pkg);
      const item = document.createElement('div');
      item.className = 'game-item' + (g.armed ? ' is-armed' : '');

      const info = document.createElement('div');
      info.className = 'game-info';
      const title = document.createElement('div');
      title.className = 'game-pkg mono';
      title.textContent = pkg;
      const tags = document.createElement('div');
      tags.className = 'game-tags';
      tags.innerHTML = g.armed
        ? `<span class="tag-on">ARMED</span> · ${g.fg ? g.mult + '×' : 'FG Off'} ${METHOD_NAMES[g.method]} · SGSR: ${SGSR_NAMES[g.sgsr]}`
        : 'Not armed';
      info.append(title, tags);

      const acts = document.createElement('div');
      acts.className = 'game-actions';

      const cfgBtn = document.createElement('button');
      cfgBtn.className = 'btn-mini';
      cfgBtn.textContent = 'CONFIG ▸';
      cfgBtn.addEventListener('click', () => openGameModal(pkg));

      const sw = document.createElement('label');
      sw.className = 'shark-switch';
      const chk = document.createElement('input');
      chk.type = 'checkbox';
      chk.checked = g.armed === 1;
      chk.addEventListener('change', async () => {
        const cur = profiles[pkg] ? { ...profiles[pkg] } : defaultProfile(pkg);
        cur.armed = chk.checked ? 1 : 0;
        profiles[pkg] = cur;
        await persistGamesConf();
        showToast(cur.armed ? `Armed ${pkg}` : `Disarmed ${pkg}`);
        renderGamesList();
        refreshStatus();
      });
      sw.innerHTML = '';
      sw.append(chk);
      const track = document.createElement('span');
      track.className = 'sw-track';
      track.innerHTML = '<span class="sw-thumb"></span>';
      sw.append(track);

      acts.append(cfgBtn, sw);
      item.append(info, acts);
      list.append(item);
    }
  }

  function setSegValue(container, val) {
    for (const btn of container.querySelectorAll('.seg-opt')) {
      btn.classList.toggle('active', btn.dataset.val === String(val));
    }
  }

  function getSegValue(container, fallback) {
    const act = container.querySelector('.seg-opt.active');
    return act ? act.dataset.val : String(fallback);
  }

  function openGameModal(pkg) {
    editingPkg = pkg;
    const g = profiles[pkg] ? { ...profiles[pkg] } : defaultProfile(pkg, { armed: 1 });
    $('modalPkgTitle').textContent = pkg;
    $('mArmed').checked = g.armed === 1;
    setSegValue($('mMultSeg'), g.fg ? g.mult : 0);
    setSegValue($('mMethodSeg'), g.method);
    $('mInterp').checked = g.interp === 1;
    $('mHudClean').checked = g.hud_clean === 1;
    $('mHudMask').checked = g.hud_mask === 1;
    $('mAntiGhost').checked = g.anti_ghost === 1;
    $('mVrsFg').checked = g.vrs_fg === 1;
    $('mGpuFloor').checked = g.gpu_floor === 1;
    setSegValue($('mSgsrSeg'), g.sgsr);
    setSegValue($('mAfSeg'), g.af);
    setSegValue($('mGameVrsSeg'), g.game_vrs);
    $('mLodSlider').value = g.lod_bias;
    $('mLodVal').textContent = Number(g.lod_bias).toFixed(2);
    $('cfgModal').classList.remove('hidden');
  }

  async function loadSettings() {
    const [gRes, cRes] = await Promise.all([
      execRoot(`cat "${GLOBAL_CONF}" 2>/dev/null`),
      execRoot('pm path com.sharknexus.fgcompanion 2>/dev/null'),
    ]);
    for (const raw of gRes.stdout.split('\n')) {
      const idx = raw.indexOf('=');
      if (idx <= 0) continue;
      const k = raw.slice(0, idx).trim();
      const v = raw.slice(idx + 1).trim();
      if (k === 'companion_enabled') globalCfg.companion_enabled = v === '0' ? 0 : 1;
      else if (k === 'companion_mode') globalCfg.companion_mode = v === 'always' ? 'always' : 'active';
      else if (k === 'display_hz_override') globalCfg.display_hz_override = Number(v) || 0;
    }
    $('chkCompanionEnabled').checked = globalCfg.companion_enabled === 1;
    setSegValue(document.querySelector('[data-setting="companion_mode"]'), globalCfg.companion_mode);
    setSegValue(document.querySelector('[data-setting="display_hz_override"]'), globalCfg.display_hz_override);

    const installed = cRes.stdout.includes('package:');
    const cb = $('badgeCompanion');
    cb.textContent = installed ? 'INSTALLED' : 'NOT INSTALLED';
    cb.className = 'badge ' + (installed ? 'badge-green' : 'badge-amber');
  }

  function wireEvents() {
    // Primary tabs
    document.querySelectorAll('.seg-tab').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.seg-tab').forEach((b) => b.classList.remove('active'));
        document.querySelectorAll('.tab-pane').forEach((p) => p.classList.remove('active'));
        btn.classList.add('active');
        $(`tab-${btn.dataset.tab}`).classList.add('active');
      });
    });

    // Generic segmented controls
    document.querySelectorAll('.seg-ctrl').forEach((ctrl) => {
      ctrl.querySelectorAll('.seg-opt').forEach((opt) => {
        opt.addEventListener('click', async () => {
          setSegValue(ctrl, opt.dataset.val);
          const key = ctrl.dataset.setting;
          if (key === 'companion_mode') {
            globalCfg.companion_mode = opt.dataset.val;
            await persistGlobalConf();
            showToast(`Companion mode: ${opt.dataset.val.toUpperCase()}`);
          } else if (key === 'display_hz_override') {
            globalCfg.display_hz_override = Number(opt.dataset.val) || 0;
            await persistGlobalConf();
            showToast(globalCfg.display_hz_override ? `Panel Hz forced: ${globalCfg.display_hz_override} Hz` : 'Panel Hz: AUTO');
          }
        });
      });
    });

    $('btnRefreshStatus').addEventListener('click', () => refreshStatus());
    $('btnToggleFg').addEventListener('click', async () => {
      await sendDaemonCmd('TOGGLE_FG');
      setTimeout(refreshStatus, 250);
    });
    $('btnDisarmAll').addEventListener('click', async () => {
      await sendDaemonCmd('DISARM_ALL');
      Object.values(profiles).forEach((g) => { g.armed = 0; });
      renderGamesList();
      showToast('All games disarmed');
      setTimeout(refreshStatus, 300);
    });

    $('gameSearch').addEventListener('input', renderGamesList);
    $('btnReloadApps').addEventListener('click', () => {
      loadGamesAndPackages();
      showToast('Package list refreshed');
    });
    document.querySelectorAll('.f-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.f-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        activeFilter = btn.dataset.flt;
        renderGamesList();
      });
    });

    $('mLodSlider').addEventListener('input', () => {
      $('mLodVal').textContent = Number($('mLodSlider').value).toFixed(2);
    });
    $('btnCloseModal').addEventListener('click', () => $('cfgModal').classList.add('hidden'));
    $('cfgModal').addEventListener('click', (e) => {
      if (e.target === $('cfgModal')) $('cfgModal').classList.add('hidden');
    });

    $('btnSaveGame').addEventListener('click', async () => {
      if (!editingPkg) return;
      const mVal = Number(getSegValue($('mMultSeg'), 2));
      profiles[editingPkg] = defaultProfile(editingPkg, {
        armed: $('mArmed').checked ? 1 : 0,
        fg: mVal > 0 ? 1 : 0,
        mult: mVal > 0 ? mVal : 2,
        method: Number(getSegValue($('mMethodSeg'), 1)),
        interp: $('mInterp').checked ? 1 : 0,
        hud_clean: $('mHudClean').checked ? 1 : 0,
        hud_mask: $('mHudMask').checked ? 1 : 0,
        anti_ghost: $('mAntiGhost').checked ? 1 : 0,
        vrs_fg: $('mVrsFg').checked ? 1 : 0,
        gpu_floor: $('mGpuFloor').checked ? 1 : 0,
        sgsr: Number(getSegValue($('mSgsrSeg'), 0)),
        af: Number(getSegValue($('mAfSeg'), 0)),
        game_vrs: Number(getSegValue($('mGameVrsSeg'), 0)),
        lod_bias: Number($('mLodSlider').value).toFixed(2),
      });
      await persistGamesConf();
      $('cfgModal').classList.add('hidden');
      renderGamesList();
      refreshStatus();
      showToast(`Saved profile for ${editingPkg}`);
    });

    $('btnDeleteGame').addEventListener('click', async () => {
      if (!editingPkg) return;
      delete profiles[editingPkg];
      await persistGamesConf();
      $('cfgModal').classList.add('hidden');
      renderGamesList();
      refreshStatus();
      showToast(`Removed ${editingPkg}`);
    });

    $('chkCompanionEnabled').addEventListener('change', async () => {
      globalCfg.companion_enabled = $('chkCompanionEnabled').checked ? 1 : 0;
      await persistGlobalConf();
      showToast(globalCfg.companion_enabled ? 'Companion notification enabled' : 'Companion notification disabled');
    });

    $('btnExportDiag').addEventListener('click', async () => {
      await execRoot(`{ echo "=== Shark Nexus FG Diag ==="; cat "${STATUS_JSON}" 2>/dev/null; echo "--- AFME LOG ---"; logcat -d -t 250 -s AFME:* AFME-Zygisk:* SharkNexusFG:* SharkGfxCompanion:* 2>/dev/null; } > /sdcard/Download/snge_diag.log`);
      showToast('Saved /sdcard/Download/snge_diag.log');
    });

    $('btnRestartDaemon').addEventListener('click', async () => {
      await execRoot(`[ -f "${PID_FILE}" ] && kill -TERM "$(cat "${PID_FILE}")" 2>/dev/null; sleep 1; "${MOD_DIR}/bin/snge_daemon" </dev/null >/dev/null 2>&1 &`);
      showToast('Restarting snge_daemon...');
      setTimeout(refreshStatus, 1000);
    });
  }

  async function init() {
    wireEvents();
    await Promise.all([refreshStatus(), loadGamesAndPackages(), loadSettings()]);
    setInterval(() => {
      if (!document.hidden) refreshStatus();
    }, 1500);
  }

  document.addEventListener('DOMContentLoaded', init);
})();
