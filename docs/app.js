'use strict';

const byId = id => document.getElementById(id);

let active = false;
let startTime = 0;
let events = [];
let pressed = new Map();
let keyIds = new Map();
let holds = [];
let moves = 0;
let timer = null;
let previous = null;

let activeSession = null; // { username, sessionToken }
let monitorTimer = null;
let monitorWindowStart = 0;
let countdownTimer = null;
let countdownRemaining = 0;

const canvas = byId('path');
const ctx = canvas.getContext('2d');

function defaultApiUrl() {
  const host = window.location.hostname;
  const proto = window.location.protocol;
  if (proto.startsWith('http') && host && !host.endsWith('github.io')) {
    return window.location.origin;
  }
  return 'http://127.0.0.1:8000';
}

function getApiBase() {
  return (byId('apiUrl').value || defaultApiUrl()).replace(/\/+$/, '');
}

function now() {
  return (performance.now() - startTime) / 1000;
}

function refresh() {
  byId('keys').textContent = holds.length;
  byId('moves').textContent = moves;
  byId('hold').textContent = holds.length
    ? Math.round((1000 * holds.reduce((a, b) => a + b, 0)) / holds.length)
    : '—';
  if (active) byId('elapsed').textContent = Math.floor(now());
  byId('export').disabled = !events.length;
}

function stopRecording() {
  active = false;
  pressed.clear();
  previous = null;
  clearInterval(timer);
  byId('stop').disabled = true;
  byId('start').disabled = false;
  byId('status').textContent = 'Recording stopped. Ready to enroll or verify.';
  refresh();
}

function clearSession() {
  stopRecording();
  events = [];
  holds = [];
  moves = 0;
  keyIds.clear();
  monitorWindowStart = 0;
  byId('typing').value = '';
  byId('elapsed').textContent = '0';
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  byId('status').textContent = 'Session cleared. Click "Start recording" to capture new input.';
  refresh();
}

function startRecording() {
  if (!byId('consent').checked) {
    byId('status').textContent = 'Please give consent before recording.';
    return;
  }
  clearSession();
  startTime = performance.now();
  active = true;
  byId('start').disabled = true;
  byId('stop').disabled = false;
  byId('status').textContent = 'Recording typing & mouse dynamics inside this panel…';
  timer = setInterval(refresh, 250);
  byId('typing').focus();
}

function record(e) {
  if (events.length >= 50000) {
    stopRecording();
    byId('status').textContent = 'Session limit reached. Export or clear to continue.';
    return;
  }
  events.push(e);
}

async function api(path, options = {}) {
  const url = `${getApiBase()}${path}`;
  const resp = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  const body = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(body.detail || `HTTP ${resp.status}`);
  }
  return body;
}

function renderShutdownState(shutdown) {
  if (!shutdown) return;
  byId('safeModeToggle').checked = Boolean(shutdown.safe_mode);
  byId('safeModeLabel').textContent = shutdown.safe_mode
    ? 'Safe/Test Mode (Simulated Shutdown)'
    : 'ARMED: Real Windows Shutdown (15s)';

  if (shutdown.pending) {
    startCountdownUi(shutdown.remaining_seconds || shutdown.countdown_seconds || 15, shutdown.safe_mode);
  } else {
    stopCountdownUi();
  }
}

function startCountdownUi(seconds, safeMode) {
  clearInterval(countdownTimer);
  countdownRemaining = seconds;
  byId('countdownArea').style.display = 'block';
  const updateText = () => {
    const modeTag = safeMode ? 'SIMULATED' : 'WINDOWS SHUTDOWN';
    byId('countdownText').textContent = `${modeTag} in ${countdownRemaining}s`;
  };
  updateText();
  countdownTimer = setInterval(() => {
    countdownRemaining = Math.max(0, countdownRemaining - 1);
    updateText();
    if (countdownRemaining <= 0) {
      clearInterval(countdownTimer);
      byId('countdownText').textContent = safeMode
        ? 'Simulated shutdown complete (Safe Mode)'
        : 'Windows shutdown executed';
    }
  }, 1000);
}

function stopCountdownUi() {
  clearInterval(countdownTimer);
  byId('countdownArea').style.display = 'none';
}

function renderFeatures(scores) {
  const box = byId('featureScores');
  const entries = Object.entries(scores || {});
  if (!entries.length) {
    box.innerHTML = '<span>No feature details</span><span>—</span>';
    return;
  }
  box.innerHTML = entries
    .map(([k, v]) => `<span>${k}</span><strong>${Number(v).toFixed(3)}</strong>`)
    .join('');
}

function setVerdict(kind, title, desc) {
  const box = byId('verdictBox');
  box.className = `verdict ${kind || ''}`.trim();
  byId('verdictTitle').textContent = title;
  byId('verdictDesc').textContent = desc;
}

async function refreshHealthAndUsers() {
  const badge = byId('connBadge');
  try {
    const health = await api('/api/health');
    badge.className = 'badge ok';
    badge.textContent = `Connected · ${health.model_mode} · ${health.enrolled_users} user(s)`;
    renderShutdownState(health.shutdown);
    const data = await api('/api/users');
    const pills = byId('userPills');
    if (!data.users.length) {
      pills.innerHTML = '<small>No enrolled users yet.</small>';
    } else {
      pills.innerHTML = data.users
        .map(u => `<button type="button" class="user-pill" data-user="${u.username}">${u.username}</button>`)
        .join('');
      pills.querySelectorAll('.user-pill').forEach(btn => {
        btn.onclick = () => {
          byId('username').value = btn.dataset.user;
        };
      });
    }
  } catch (err) {
    badge.className = 'badge danger';
    badge.textContent = `Backend offline (${err.message})`;
  }
}

function stopContinuousGuard() {
  activeSession = null;
  clearInterval(monitorTimer);
  byId('continuousBar').style.display = 'none';
}

function startContinuousGuard(username, sessionToken) {
  stopContinuousGuard();
  activeSession = { username, sessionToken };
  monitorWindowStart = events.length;
  byId('continuousBar').style.display = 'block';
  byId('continuousBadge').className = 'badge ok';
  byId('continuousBadge').textContent = `Continuous Guard Active (${username})`;
  byId('continuousStatus').textContent = 'Monitoring rolling activity every 12s…';

  if (!active) startRecording();

  monitorTimer = setInterval(async () => {
    if (!activeSession) return;
    const slice = events.slice(monitorWindowStart);
    monitorWindowStart = events.length;
    if (slice.length < 4) return;
    try {
      const res = await api('/api/monitor', {
        method: 'POST',
        body: JSON.stringify({
          username: activeSession.username,
          session_token: activeSession.sessionToken,
          events: slice,
        }),
      });
      renderShutdownState(res.shutdown);
      renderFeatures(res.feature_scores);
      if (res.decision === 'step_up_authentication') {
        byId('continuousBadge').className = 'badge danger';
        byId('continuousBadge').textContent = 'Suspicious Activity Detected!';
        setVerdict(
          'suspicious',
          'SUSPICIOUS SESSION — SYSTEM SHUTDOWN TRIGGERED',
          `Continuous guard flagged anomalous behavior (similarity ${res.similarity} < ${res.threshold}).`
        );
        stopContinuousGuard();
      } else if (res.decision === 'continue_monitoring') {
        byId('continuousBadge').className = 'badge ok';
        byId('continuousStatus').textContent = `Verified window (similarity ${res.similarity} ≥ ${res.threshold})`;
      } else {
        byId('continuousStatus').textContent = 'Waiting for more typing/mouse activity…';
      }
    } catch (err) {
      byId('continuousStatus').textContent = `Monitor warning: ${err.message}`;
    }
  }, 12000);
}

async function handleEnroll() {
  const username = byId('username').value.trim();
  const passphrase = byId('passphrase').value || null;
  if (!username) {
    setVerdict('warning', 'Username required', 'Enter a username before enrolling.');
    return;
  }
  try {
    const res = await api('/api/enroll', {
      method: 'POST',
      body: JSON.stringify({ username, passphrase, events }),
    });
    setVerdict(
      'authorized',
      `Enrolled '${res.username}'`,
      `Captured ${res.key_events} keystrokes and ${res.mouse_events} mouse events (${res.model_mode} model). Now test Login & Verify!`
    );
    await refreshHealthAndUsers();
  } catch (err) {
    setVerdict('warning', 'Enrollment needs more data', err.message);
  }
}

async function submitLogin(customEvents) {
  const username = byId('username').value.trim();
  const passphrase = byId('passphrase').value || null;
  if (!username) {
    setVerdict('warning', 'Username required', 'Enter an enrolled username to log in.');
    return;
  }
  try {
    const res = await api('/api/login', {
      method: 'POST',
      body: JSON.stringify({ username, passphrase, events: customEvents || events }),
    });
    renderShutdownState(res.shutdown);
    renderFeatures(res.feature_scores);

    if (res.status === 'authorized') {
      setVerdict(
        'authorized',
        `Welcome, ${username}! System Unlocked`,
        `Similarity ${res.similarity} ≥ threshold ${res.threshold}. You can use your system happily.`
      );
      startContinuousGuard(username, res.session_token);
    } else if (res.status === 'suspicious') {
      stopContinuousGuard();
      setVerdict(
        'suspicious',
        'SUSPICIOUS USER DETECTED — SHUTTING DOWN',
        res.reason
      );
    } else {
      setVerdict('warning', 'More behavioral input needed', res.reason);
    }
  } catch (err) {
    setVerdict('warning', 'Login failed', err.message);
  }
}

function buildSyntheticSuspiciousEvents() {
  // Robotic/anomalous cadence (2ms holds, huge erratic mouse jumps) to verify suspicious shutdown flow.
  const out = [];
  let t = 0.0;
  for (let i = 1; i <= 10; i++) {
    out.push({ time: t, event: 'keydown', key_id: i });
    out.push({ time: t + 0.002, event: 'keyup', key_id: i });
    t += 1.4;
  }
  for (let i = 0; i < 12; i++) {
    out.push({ time: i * 0.5, event: 'mousemove', x: (i % 2) * 650, y: (i % 3) * 280 });
  }
  return out;
}

byId('connectBtn').onclick = () => {
  localStorage.setItem('behaviorlab_api_url', getApiBase());
  refreshHealthAndUsers();
};

byId('safeModeToggle').onchange = async () => {
  try {
    const res = await api('/api/settings/safe-mode', {
      method: 'POST',
      body: JSON.stringify({ safe_mode: byId('safeModeToggle').checked }),
    });
    renderShutdownState(res.shutdown);
  } catch (err) {
    setVerdict('warning', 'Could not update Safe Mode', err.message);
  }
};

byId('abortShutdownBtn').onclick = async () => {
  try {
    const res = await api('/api/shutdown/abort', { method: 'POST' });
    renderShutdownState(res.shutdown);
    setVerdict('warning', 'Shutdown Aborted', res.shutdown.last_action || 'Countdown cancelled.');
  } catch (err) {
    setVerdict('warning', 'Abort failed', err.message);
  }
};

byId('start').onclick = startRecording;
byId('stop').onclick = stopRecording;
byId('reset').onclick = () => {
  stopContinuousGuard();
  clearSession();
};
byId('enrollBtn').onclick = handleEnroll;
byId('loginBtn').onclick = () => submitLogin(null);
byId('simSuspiciousBtn').onclick = () => submitLogin(buildSyntheticSuspiciousEvents());

byId('consent').onchange = () => {
  if (!byId('consent').checked) stopRecording();
};

byId('typing').addEventListener('keydown', e => {
  if (!active || e.repeat) return;
  if (!keyIds.has(e.code)) keyIds.set(e.code, keyIds.size + 1);
  const id = keyIds.get(e.code);
  const t = now();
  pressed.set(e.code, t);
  record({ time: t, event: 'keydown', key_id: id });
});

byId('typing').addEventListener('keyup', e => {
  if (!active || !pressed.has(e.code)) return;
  const t = now();
  holds.push(t - pressed.get(e.code));
  pressed.delete(e.code);
  record({ time: t, event: 'keyup', key_id: keyIds.get(e.code) });
});

byId('typing').addEventListener('blur', () => pressed.clear());

for (const type of ['mousemove', 'mousedown', 'mouseup']) {
  byId('panel').addEventListener(type, e => {
    if (!active) return;
    const rect = byId('panel').getBoundingClientRect();
    record({
      time: now(),
      event: type,
      x: e.clientX - rect.left,
      y: e.clientY - rect.top,
    });
    if (type === 'mousemove') moves++;
    if (e.target === canvas && type === 'mousemove') {
      const r = canvas.getBoundingClientRect();
      const x = ((e.clientX - r.left) * canvas.width) / r.width;
      const y = ((e.clientY - r.top) * canvas.height) / r.height;
      if (previous) {
        ctx.beginPath();
        ctx.moveTo(...previous);
        ctx.lineTo(x, y);
        ctx.strokeStyle = '#8dddc8';
        ctx.lineWidth = 2;
        ctx.stroke();
      }
      previous = [x, y];
    } else {
      previous = null;
    }
  });
}

canvas.addEventListener('mouseleave', () => {
  previous = null;
});

byId('export').onclick = () => {
  const blob = new Blob(
    [
      JSON.stringify(
        {
          schema: 'behaviorlab-demo-v1',
          units: { time: 'seconds', coordinates: 'panel pixels' },
          not_training_dataset: true,
          events,
        },
        null,
        2
      ),
    ],
    { type: 'application/json' }
  );
  const u = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = u;
  a.download = 'behavior-session.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(u), 1000);
};

// Initialize API URL & check backend on load.
const savedUrl = localStorage.getItem('behaviorlab_api_url');
byId('apiUrl').value = savedUrl && !window.location.origin.includes('127.0.0.1') ? savedUrl : defaultApiUrl();
refreshHealthAndUsers();
