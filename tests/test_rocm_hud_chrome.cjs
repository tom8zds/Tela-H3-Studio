// Real local Chrome + loopback simulated engine through the normal Studio
// HTTP/queue/worker/SSE execution path (no real models, GPU or network).
const { test } = require('node:test');
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const http = require('node:http');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawn } = require('node:child_process');

const root = path.resolve(__dirname, '..');
const HARNESS = path.join(root, 'tools', 'hud_loopback_studio.py');
const SHOT_DIR = process.env.HUD_SCREENSHOT_DIR || '';
const RUST_FIXTURE = process.env.HUD_RUST_FIXTURE || '';
const RUST_FIXTURE_SHA256 = 'e50ee4ab81885b91579d2175474d81d07c397ed540599d5a1329967beb046826';
const RUST_FIXTURE_SIZE = 149194;

function findChrome() {
  const candidates = [
    process.env.CHROME_PATH,
    '/usr/bin/google-chrome',
    '/usr/bin/google-chrome-stable',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ].filter(Boolean);
  for (const p of candidates) if (fs.existsSync(p)) return p;
  return null;
}
const CHROME = findChrome();

function findPython() {
  // Prefer an explicit HUD_PYTHON (e.g. a uv cache interpreter), otherwise
  // resolve the normal system Python instead of hard-coding a local cache path.
  return process.env.HUD_PYTHON || 'python3';
}

async function startHarness(engine, scenario, delayMs, extra = []) {
  const proc = spawn(findPython(), [
    HARNESS, '--engine', engine, '--scenario', scenario, '--delay-ms', String(delayMs), ...extra,
  ], { cwd: root, stdio: ['ignore', 'pipe', 'pipe'] });
  let stderr = '';
  proc.stderr.on('data', d => { stderr += d; });
  const info = await new Promise((resolve, reject) => {
    let buf = '';
    const timer = setTimeout(() => reject(new Error('harness start timeout: ' + stderr.slice(-1000))), 20000);
    proc.stdout.on('data', d => {
      buf += d;
      const nl = buf.indexOf('\n');
      if (nl >= 0) {
        clearTimeout(timer);
        try { resolve(JSON.parse(buf.slice(0, nl))); }
        catch (err) { reject(err); }
      }
    });
    proc.once('exit', code => {
      clearTimeout(timer);
      reject(new Error(`harness exited ${code}: ${stderr.slice(-1000)}`));
    });
  });
  return {
    proc, info,
    async stop() {
      if (proc.exitCode !== null) return;
      proc.kill('SIGTERM');
      await new Promise(r => {
        const timer = setTimeout(() => { try { proc.kill('SIGKILL'); } catch {} r(); }, 6000);
        proc.once('exit', () => { clearTimeout(timer); r(); });
      });
      try { if (info.root && !fs.existsSync(info.root)) { /* cleaned by harness */ } } catch {}
    },
  };
}

async function startChrome(baseUrl) {
  // Ticket-isolated short profile path (Chrome unix socket path limit);
  // only the mkdtemp result is ever removed, never any shared cache dir.
  const shortParent = fs.existsSync(path.join(os.homedir(), '.cache'))
    ? path.join(os.homedir(), '.cache')
    : os.tmpdir();
  const profile = fs.mkdtempSync(path.join(shortParent, 'tr-hud-d89b-'));
  const chrome = spawn(CHROME, [
    '--headless=new', '--no-sandbox', '--disable-gpu', '--remote-debugging-port=0',
    `--user-data-dir=${profile}`, '--no-first-run', '--disable-extensions',
    '--disable-background-networking', '--disable-component-update', '--disable-sync',
    '--disable-default-apps', '--disable-features=Translate,MediaRouter',
    'about:blank',
  ], {
    cwd: root,
    env: { ...process.env, HOME: profile, TMPDIR: profile },
    stdio: ['ignore', 'ignore', 'pipe'],
    detached: true,
  });
  let chromeErr = '';
  chrome.stderr.on('data', d => { chromeErr += d; });
  const dportFile = path.join(profile, 'DevToolsActivePort');
  for (let i = 0; i < 150 && !fs.existsSync(dportFile); i++) await new Promise(r => setTimeout(r, 100));
  if (!fs.existsSync(dportFile)) {
    try { process.kill(-chrome.pid, 'SIGKILL'); } catch {}
    try { fs.rmSync(profile, { recursive: true, force: true }); } catch {}
    throw new Error('Chrome did not start: ' + chromeErr.slice(-500));
  }
  const [dport] = fs.readFileSync(dportFile, 'utf8').trim().split('\n');
  const target = await (await fetch(`http://127.0.0.1:${dport}/json/new?about:blank`, { method: 'PUT' })).json();
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  let id = 0;
  const pending = new Map();
  const exceptions = [];
  const consoleErrors = [];
  ws.onmessage = ev => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) {
      const { res, rej } = pending.get(m.id); pending.delete(m.id);
      if (m.error) rej(new Error(JSON.stringify(m.error))); else res(m.result);
    } else if (m.method === 'Runtime.exceptionThrown') {
      exceptions.push(m.params.exceptionDetails);
    } else if (m.method === 'Runtime.consoleAPICalled' && m.params.type === 'error') {
      consoleErrors.push(m.params.args.map(a => a.value ?? a.description).join(' '));
    }
  };
  await new Promise(r => ws.onopen = r);
  const send = (method, params = {}) => new Promise((res, rej) => {
    const i = ++id; pending.set(i, { res, rej });
    ws.send(JSON.stringify({ id: i, method, params }));
  });
  await send('Runtime.enable');
  await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride', { width: 1440, height: 1400, deviceScaleFactor: 1, mobile: false });
  const evalExpr = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) {
      throw new Error('eval failed: ' + (r.exceptionDetails.exception?.description || r.exceptionDetails.text) + '\nExpr: ' + expression.slice(0, 400));
    }
    return r.result.value;
  };
  const screenshot = async (name) => {
    if (!SHOT_DIR) return;
    const shot = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
    fs.mkdirSync(SHOT_DIR, { recursive: true });
    fs.writeFileSync(path.join(SHOT_DIR, name), Buffer.from(shot.data, 'base64'));
  };
  await send('Page.navigate', { url: baseUrl + '/' });
  let booted = false;
  for (let i = 0; i < 250; i++) {
    await new Promise(r => setTimeout(r, 100));
    booted = await evalExpr("!!(window._booted && window._studioBootStarted && document.getElementById('topGpuTxt') && document.getElementById('topGpuTxt').textContent !== '正在检测显卡与内存...')").catch(() => false);
    if (booted) break;
  }
  if (!booted) {
    const html = await evalExpr("document.body ? document.body.innerText.slice(0, 1000) : ''").catch(() => '');
    await close();
    throw new Error('Studio did not boot: ' + chromeErr.slice(-800) + '\nPage: ' + html);
  }
  await evalExpr(`(() => {
    const modal = document.getElementById('officialNoticeModal');
    if (modal && modal.classList.contains('open') && typeof ackOfficialNoticeModal === 'function') {
      ackOfficialNoticeModal();
    }
    return true;
  })()`).catch(() => {});
  await new Promise(r => setTimeout(r, 400));
  const close = async () => {
    try { ws.close(); } catch {}
    try { process.kill(-chrome.pid, 'SIGKILL'); } catch { try { chrome.kill('SIGKILL'); } catch {} }
    await new Promise(r => {
      let done = false;
      const fin = () => { if (!done) { done = true; r(); } };
      chrome.once('exit', fin);
      setTimeout(fin, 1500);
    });
    try { fs.rmSync(profile, { recursive: true, force: true }); } catch {}
  };
  return { send, eval: evalExpr, screenshot, close, exceptions, consoleErrors, profile };
}

function swapPayload(info) {  return {
    swap_engine: 'viggle_swap', checkpoint: 'auto',
    lora: 'none', lora_strength: 1.0, extra_loras: [],
    dit_quant: 'auto', attn_quant: 'auto', vae_dec_quant: 'int8',
    text_encoder: '', ref_tokens: 'full', use_codecopsd: false,
    ref_cache: 'off', pins: '', keyframe_until: 0.9, ref_mask: '',
    role_image: info.role_path, extra_ref_images: [], refmods: [],
    guide_video: info.guide_path, role_desc: 'a woman in a red dress',
    target_desc: '', custom_prompt: 'A woman in a red dress walks with a bright smile.',
    char_type: 'realistic', prompt_style: 'concise',
    is_turnaround: false, keep_bg: true, blur_mode: 'none',
    guide_mp: 'auto', duration_mode: 'preview_5s', start_sec: 0,
    aspect: 'auto', mp: '0.98', size: 'auto',
    sampler: 'auto', steps: 0, cfg: 1.0, shift: '', knots: '',
    spark_mode: 'off', spark_reblock_reuse: 'off',
    step_cache: 'off', window_mode: 'auto', window_frames: 141,
    window_overlap: 39, audio_mode: 'auto', frames: 39,
    seed: 12345, out_name: '',
    upscaler: 'off', latent_upscaler: 'off', controlnet: 'off',
    dials: [], extra_args: '', expert_override: false,
  };
}

async function prepareUiSwap(h, info) {
  return h.eval(`(async () => {
    setTask('swap');
    try { setSwapEngine('viggle_swap', { silent: true }); } catch {}
    state.swap.engine = 'viggle_swap';
    state.swap.rolePath = ${JSON.stringify(info.role_path)};
    state.swap.roleUrl = '/outputs/uploads/role.png';
    state.swap.roleName = 'role.png';
    state.swap.vidPath = ${JSON.stringify(info.guide_path)};
    state.swap.vidUrl = '/outputs/uploads/guide.mp4';
    state.swap.vidName = 'guide.mp4';
    state.swap.vidMeta = { width: 736, height: 1312, nb_frames: 107, duration: 107 / 24, has_audio: true };
    state.swap.roleDesc = 'a woman in a red dress';
    state.swap.customPrompt = 'A woman in a red dress walks with a bright smile.';
    state.swap.durMode = 'preview_5s';
    state.swap.frames = 39;
    if (typeof renderSwapDrops === 'function') renderSwapDrops();
    if (typeof updateCli === 'function') updateCli();
    if (typeof schedulePreview === 'function') schedulePreview(true);
    if (typeof runLivePreview === 'function') await runLivePreview();
    return {
      ready: !document.getElementById('bCta').disabled,
      modelText: document.getElementById('bModelReadiness')?.textContent || '',
      payload: buildTaskPayload(true),
    };
  })()`);
}

async function submitUiSwap(h) {
  return h.eval(`(async () => {
    await submitGeneration(true);
    await new Promise(r => setTimeout(r, 80));
    if (!store.sseSource && typeof startTaskWatch === 'function') startTaskWatch(false);
    return { hasSse: !!store.sseSource, logHidden: document.getElementById('logPanel').classList.contains('hidden') };
  })()`);
}

async function domState(h) {
  return h.eval(`(() => {
    const hud = document.getElementById('hudPre');
    const st = document.getElementById('hudStatusBar');
    return {
      title: document.getElementById('taskTitle')?.textContent || '',
      prog: document.getElementById('taskProg')?.textContent || '',
      hudHidden: hud?.classList.contains('hidden') ?? true,
      hudHtml: hud?.innerHTML || '',
      hudText: hud?.textContent || '',
      statusHidden: st?.classList.contains('hidden') ?? true,
      statusText: st?.textContent || '',
      logHidden: document.getElementById('logPanel')?.classList.contains('hidden') ?? true,
      termText: document.getElementById('termBox')?.textContent || '',
      spinHidden: document.getElementById('taskSpin')?.classList.contains('hidden') ?? true,
    };
  })()`);
}

async function waitFor(fn, timeoutMs = 15000, intervalMs = 80) {
  const deadline = Date.now() + timeoutMs;
  let last;
  while (Date.now() < deadline) {
    last = await fn();
    if (last) return last;
    await new Promise(r => setTimeout(r, intervalMs));
  }
  throw new Error('waitFor timeout; last=' + JSON.stringify(last));
}

test('real Chrome + loopback new engine streams original ANSI HUD preview through Studio SSE', { skip: !CHROME ? 'Chrome not found' : false, timeout: 90000 }, async () => {
  const harness = await startHarness('new', 'new', 280);
  let h;
  try {
    // Settings must not advertise TAEH3 neural preview on linear-only ROCm.
    h = await startChrome(harness.info.base);
    const settings = await h.eval(`(() => {
      openModal('settingsModal');
      const pm = document.getElementById('cfgPreviewMode');
      const out = {
        value: pm.value,
        disabled: [...pm.options].filter(o => o.disabled).map(o => o.value),
        enabled: [...pm.options].filter(o => !o.disabled).map(o => o.value),
      };
      closeModal('settingsModal');
      return out;
    })()`);
    assert.equal(settings.value, 'auto');
    assert.ok(settings.disabled.includes('taeh3_12'));
    assert.ok(settings.disabled.includes('taeh3_24'));
    assert.ok(settings.enabled.includes('auto'));
    assert.ok(settings.enabled.includes('linear'));
    assert.ok(settings.enabled.includes('off'));

    const prepared = await prepareUiSwap(h, harness.info);
    assert.equal(prepared.ready, true, prepared.modelText);
    const payload = prepared.payload;

    // Preflight check command never carries --preview; render will.
    const preResp = await fetch(harness.info.base + '/api/preview-cmd', {
      method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ task: 'swap', mode: 'beginner', fresh: true, params: payload }),
    });
    const pre = await preResp.json();
    assert.equal(preResp.status, 200);
    assert.deepEqual(pre.conflicts || [], []);
    assert.match(pre.cmd_display || '', /remake-swap --stage check/);
    assert.ok(!/--preview/.test(pre.cmd_display || ''), pre.cmd_display);
    assert.equal(pre.effective?.preview, 'on');

    const submitted = await submitUiSwap(h);
    assert.equal(submitted.hasSse, true);

    // Live HUD: ANSI preview half-blocks + 5-line HUD progress/speed/elapsed/ETA.
    let live = null;
    await waitFor(async () => {
      const d = await domState(h);
      if (!d.hudHidden && d.hudText.includes('▀') && /step\s+\d\/6/.test(d.hudText)
          && /s\/step/.test(d.hudText) && /\/ ~\s*\d+\s*s/.test(d.hudText)) {
        live = d;
        return true;
      }
      return false;
    }, 20000, 60);
    assert.equal(live.hudHidden, false);
    assert.match(live.hudHtml, /rgb\(/);
    assert.ok(live.hudText.includes('▀'));
    assert.match(live.hudText, /vram\s+7\.0 \/ 24\.0 GB/);
    assert.match(live.hudText, /compute\s+spark 20%/);
    assert.match(live.hudText, /step\s+\d\/6/);
    assert.match(live.prog, /step\s+\d\/6\s+\d+%|采样/);
    assert.match(live.prog, /s\/step/);
    assert.match(live.prog, /已用\s+\d+\.\d+ s/);
    assert.match(live.prog, /预计采样 ~\d+ s/);
    assert.equal(live.logHidden, false);
    await h.screenshot('hud_new_execution.png');

    // Reconnect while running: close SSE and reopen watch; server snapshot must
    // restore the current HUD in-place without flipping to fake completion.
    await h.eval(`(() => {
      try { store.sseSource?.close(); } catch {}
      store.sseSource = null;
      startTaskWatch(true);
      return true;
    })()`);
    let reconnected = null;
    await waitFor(async () => {
      const d = await domState(h);
      if (!d.hudHidden && d.hudText.includes('▀') && /step\s+\d\/6/.test(d.hudText)) {
        reconnected = d;
        return true;
      }
      return false;
    }, 8000, 60);
    assert.ok(reconnected.hudText.includes('▀'));
    assert.ok(!reconnected.title.includes('❌'));

    // Completion uses real history/result, not HUD text.
    await waitFor(async () => {
      const d = await domState(h);
      return /✅|❌/.test(d.title) || d.spinHidden;
    }, 30000, 100);
    const hist = await (await fetch(harness.info.base + '/api/history?kind=swap')).json();
    const item = (hist.items || []).find(x => x.status === 'done');
    assert.ok(item, JSON.stringify(hist.items));
    assert.ok(item.result && item.result.url);
    const logs = await (await fetch(harness.info.base + '/api/logs/full')).json();
    const logText = (logs.lines || []).join('\n');
    assert.ok(/\bstep 1\/6\b/.test(logText));
    assert.ok(logText.includes('encode'));
    assert.ok(logText.includes('decode'));
    assert.ok(!logText.includes('▀'), 'preview must not leak into logs');
    assert.ok(!logText.includes('\x1b['), 'raw ANSI must not leak into logs');
    const capture = JSON.parse(fs.readFileSync(harness.info.capture_path, 'utf8'));
    assert.equal(capture.stage, 'render');
    assert.equal(capture.preview, 'on');
    const pIdx = capture.argv.indexOf('--preview');
    assert.ok(pIdx > 0 && capture.argv[pIdx + 1] === 'on', JSON.stringify(capture.argv));
    assert.deepEqual(h.exceptions, []);
  } finally {
    try { await h?.close(); } catch {}
    try { await harness.stop(); } catch {}
  }
});

test('real Chrome + loopback old engine shows plain-text logs with explicit legacy limits and no fake HUD', { skip: !CHROME ? 'Chrome not found' : false, timeout: 90000 }, async () => {
  const harness = await startHarness('legacy', 'legacy', 160);
  let h;
  try {
    h = await startChrome(harness.info.base);
    const prepared = await prepareUiSwap(h, harness.info);
    assert.equal(prepared.ready, true, prepared.modelText);
    const payload = prepared.payload;
    const pre = await (await fetch(harness.info.base + '/api/preview-cmd', {
      method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ task: 'swap', mode: 'beginner', fresh: true, params: payload }),
    })).json();
    assert.deepEqual(pre.conflicts || [], []);
    assert.match(pre.cmd_display || '', /remake-swap --stage check/);
    assert.ok(!/--preview/.test(pre.cmd_display || ''));

    await submitUiSwap(h);
    let live = null;
    await waitFor(async () => {
      const d = await domState(h);
      if (!d.statusHidden && /旧版/.test(d.statusText) && /(Swap|block)/.test(d.statusText)
          && /旧版引擎纯文本进度/.test(d.termText) && /Swap 2\/6/.test(d.termText)) {
        live = d;
        return true;
      }
      return false;
    }, 20000, 60);
    assert.equal(live.hudHidden, true, 'legacy plain text must not render fake HUD preview');
    assert.ok(!live.hudHtml.includes('▀'));
    assert.match(live.statusText, /旧版/);
    assert.match(live.statusText, /(Swap|block)/);
    assert.match(live.prog, /旧版|Swap|block/);
    assert.ok(!/s\/step/.test(live.prog));
    assert.ok(!/~\s*\d/.test(live.prog));

    const taskSnap = await (await fetch(harness.info.base + '/api/task')).json();
    assert.equal(taskSnap.hud_meta?.kind, 'legacy_text');
    assert.equal(taskSnap.hud_meta?.legacy_limited, true);
    assert.equal(taskSnap.hud_meta?.preview, false);
    assert.equal(taskSnap.hud_meta?.speed_s_per_step, null);
    assert.equal(taskSnap.hud_meta?.eta_s, null);
    assert.equal(taskSnap.last_result, null);
    await h.screenshot('hud_legacy_execution.png');

    await waitFor(async () => {
      const d = await domState(h);
      return /✅|❌/.test(d.title) || d.spinHidden;
    }, 30000, 100);
    const hist = await (await fetch(harness.info.base + '/api/history?kind=swap')).json();
    const item = (hist.items || []).find(x => x.status === 'done');
    assert.ok(item);
    const logs = await (await fetch(harness.info.base + '/api/logs/full')).json();
    const logText = (logs.lines || []).join('\n');
    for (const line of [
      'Swap 2/6 sigma=0.990476 block 10/50',
      'Swap 2/6 sigma=0.990476 block 40/50',
      'Swap 2/6 sigma=0.990476 block 50/50',
      'Swap 6/6 done 6/6',
    ]) assert.ok(logText.includes(line), line);
    assert.equal((logText.match(/旧版引擎纯文本进度/g) || []).length, 1);
    assert.ok(!logText.includes('▀'));
    const capture = JSON.parse(fs.readFileSync(harness.info.capture_path, 'utf8'));
    assert.equal(capture.stage, 'render');
    assert.equal(capture.preview, null);
    assert.ok(!capture.argv.includes('--preview'), JSON.stringify(capture.argv));
    assert.deepEqual(h.exceptions, []);
  } finally {
    try { await h?.close(); } catch {}
    try { await harness.stop(); } catch {}
  }
});

function rustFixtureSkip() {
  if (!RUST_FIXTURE) return 'HUD_RUST_FIXTURE not provided';
  try {
    const buf = fs.readFileSync(RUST_FIXTURE);
    if (buf.length !== RUST_FIXTURE_SIZE
        || crypto.createHash('sha256').update(buf).digest('hex') !== RUST_FIXTURE_SHA256) {
      return 'HUD_RUST_FIXTURE does not match accepted SHA-256';
    }
  } catch {
    return 'HUD_RUST_FIXTURE unreadable';
  }
  return false;
}

const RUST_SAMPLE_EXPECT = {
  1: { pct: 16, speed: '5.8', elapsed: '8.0', eta: 29 },
  2: { pct: 33, speed: '9.5', elapsed: '17.5', eta: 31 },
  3: { pct: 50, speed: '8.5', elapsed: '26.0', eta: 24 },
  4: { pct: 66, speed: '7.0', elapsed: '33.0', eta: 15 },
  5: { pct: 83, speed: '6.0', elapsed: '39.0', eta: 7 },
};

test('real Chrome + loopback new engine streams accepted Rust ANSI fixture through Studio SSE', { skip: !CHROME ? 'Chrome not found' : rustFixtureSkip(), timeout: 120000 }, async () => {
  const harness = await startHarness('new', 'rust', 420, ['--rust-fixture', RUST_FIXTURE]);
  let h;
  try {
    h = await startChrome(harness.info.base);
    const prepared = await prepareUiSwap(h, harness.info);
    assert.equal(prepared.ready, true, prepared.modelText);
    await submitUiSwap(h);

    // First step (0/6) is not complete yet: 0%, no speed, no ETA.
    let stepZero = null;
    await waitFor(async () => {
      const d = await domState(h);
      if (d.hudHidden || !d.hudText.includes('▀') || !/step\s+0\/6/.test(d.hudText)
          || !/\b0%/.test(d.hudText) || /\/~\d+s left/.test(d.hudText)) return false;
      const st = await (await fetch(harness.info.base + '/api/task')).json();
      const m = st.hud_meta || {};
      if (m.kind !== 'tela_hud' || m.stage !== 'sample' || m.step !== 0
          || m.percent !== 0 || m.speed_s_per_step !== null || m.eta_s !== null) return false;
      if (!d.prog.includes('采样 step 0/6 0%')
          || d.prog.includes('s/step') || d.prog.includes('~')) return false;
      stepZero = { d, m };
      return true;
    }, 10000, 40);
    assert.equal(stepZero.m.preview, true);
    assert.equal(stepZero.m.elapsed_s > 0, true);

    // Live HUD from the actual Rust HudCore bytes: preview half-blocks,
    // non-zero step percentage, s/step, elapsed, `/~Ns left`, VRAM, output.
    let snap = null;
    await waitFor(async () => {
      const d = await domState(h);
      if (d.hudHidden || !d.hudText.includes('▀')
          || !/\/~\d+s left/.test(d.hudText) || !/s\/step/.test(d.hudText)
          || !d.hudText.includes('studio_replay.mp4')) return false;
      const st = await (await fetch(harness.info.base + '/api/task')).json();
      const m = st.hud_meta || {};
      const exp = RUST_SAMPLE_EXPECT[m.step];
      if (!exp || m.kind !== 'tela_hud' || m.stage !== 'sample' || m.preview !== true
          || m.percent !== exp.pct) return false;
      if (!d.hudText.includes(`step ${m.step}/6`)
          || !d.hudText.includes(`${exp.pct}%`)
          || !d.hudText.includes(`${exp.elapsed} s/~${exp.eta}s left`)
          || !d.hudText.includes(`${exp.speed} s/step`)) return false;
      if (!d.prog.includes(`采样 step ${m.step}/6 ${exp.pct}%`)
          || !d.prog.includes(`${exp.speed} s/step`)
          || !d.prog.includes(`已用 ${exp.elapsed} s`)
          || !d.prog.includes(`预计采样 ~${exp.eta} s`)) return false;
      snap = { d, m, exp };
      return true;
    }, 25000, 50);
    const live = snap.d;
    const meta = snap.m;
    assert.equal(live.hudHidden, false);
    assert.match(live.hudHtml, /rgb\(/);
    assert.ok(live.hudText.includes('tela  0.90 MP'));
    assert.ok(live.hudText.includes('Radeon RX 7900 XTX (gfx1100)'));
    assert.match(live.hudText, /vram\s+6\.0 \/ 24\.0 GB/);
    assert.match(live.hudText, /50\/50 res/);
    assert.match(live.hudText, /compute\s+dense/);
    assert.match(live.hudText, /→ studio_replay\.mp4/);
    assert.equal(live.logHidden, false);
    assert.equal(meta.vram_used_gb, 6.0);
    assert.equal(meta.vram_total_gb, 24.0);
    assert.equal(meta.resident_blocks, 50);
    assert.equal(meta.total_blocks, 50);
    assert.ok(meta.elapsed_s > 0);
    assert.ok(meta.eta_s > 0);
    assert.ok(!live.hudText.includes('#'));
    await h.screenshot('hud_rust_v1_live.png');

    // Reconnect mid-sampling restores the real Rust frame via SSE snapshot.
    await h.eval(`(() => {
      try { store.sseSource?.close(); } catch {}
      store.sseSource = null;
      startTaskWatch(true);
      return true;
    })()`);
    let reconnected = null;
    await waitFor(async () => {
      const d = await domState(h);
      if (!d.hudHidden && d.hudText.includes('▀') && d.hudText.includes('studio_replay.mp4')
          && !d.title.includes('❌')) {
        reconnected = d;
        return true;
      }
      return false;
    }, 8000, 50);
    const reSnap = await (await fetch(harness.info.base + '/api/task')).json();
    assert.equal(reSnap.hud_meta?.kind, 'tela_hud');
    assert.ok(['sample', 'decode', 'done'].includes(reSnap.hud_meta?.stage), JSON.stringify(reSnap.hud_meta));
    assert.ok(reconnected.hudText.includes('▀'));
    assert.ok(reconnected.hudText.includes('tela  0.90 MP'));

    // Completion uses real history/result, not HUD text.
    await waitFor(async () => {
      const d = await domState(h);
      return /✅|❌/.test(d.title) || d.spinHidden;
    }, 30000, 100);
    const hist = await (await fetch(harness.info.base + '/api/history?kind=swap')).json();
    const item = (hist.items || []).find(x => x.status === 'done');
    assert.ok(item, JSON.stringify(hist.items));
    assert.ok(item.result && item.result.url);
    const logs = await (await fetch(harness.info.base + '/api/logs/full')).json();
    const logText = (logs.lines || []).join('\n');
    for (const expected of [
      'step 1/6 16% 8.0 s/~29s left',
      'step 2/6 33% 17.5 s/~31s left',
      'step 6/6 100% 44.0 s',
      'decode 45.5 s',
      'done 6/6 52.0 s',
    ]) assert.ok(logText.includes(expected), expected);
    assert.ok(!logText.includes('▀'), 'preview must not leak into logs');
    assert.ok(!logText.includes('\x1b['), 'raw ANSI must not leak into logs');

    // Copy Logs uses the same /api/logs/full snapshot.
    const copied = await h.eval(`(async () => {
      window.__copied = '';
      try {
        Object.defineProperty(navigator, 'clipboard', {
          configurable: true,
          value: { writeText: async (text) => { window.__copied = String(text); } },
        });
      } catch (e) {}
      await copyTaskLogs();
      for (let i = 0; i < 100 && !window.__copied; i++) await new Promise(r => setTimeout(r, 20));
      return window.__copied || '';
    })()`);
    assert.ok(copied.includes('step 1/6 16% 8.0 s/~29s left'), copied.slice(0, 500));
    assert.ok(copied.includes('done 6/6 52.0 s'));
    assert.ok(copied.includes('decode 45.5 s'));
    assert.ok(!copied.includes('▀'));
    assert.ok(!copied.includes('\x1b['));

    const capture = JSON.parse(fs.readFileSync(harness.info.capture_path, 'utf8'));
    assert.equal(capture.stage, 'render');
    assert.equal(capture.preview, 'on');
    const pIdx = capture.argv.indexOf('--preview');
    assert.ok(pIdx > 0 && capture.argv[pIdx + 1] === 'on', JSON.stringify(capture.argv));
    assert.deepEqual(h.exceptions, []);
  } finally {
    try { await h?.close(); } catch {}
    try { await harness.stop(); } catch {}
  }
});

test('real Chrome + loopback accepts Rust fixture with Windows CRLF and partial packets', { skip: !CHROME ? 'Chrome not found' : rustFixtureSkip(), timeout: 120000 }, async () => {
  const harness = await startHarness('new', 'rust', 160, ['--rust-fixture', RUST_FIXTURE, '--crlf', '--chunk-size', '31']);
  let h;
  try {
    h = await startChrome(harness.info.base);
    const prepared = await prepareUiSwap(h, harness.info);
    assert.equal(prepared.ready, true, prepared.modelText);
    await submitUiSwap(h);
    let live = null;
    await waitFor(async () => {
      const d = await domState(h);
      if (!d.hudHidden && d.hudText.includes('▀') && /\/~\d+s left/.test(d.hudText)
          && /step\s+[1-5]\/6/.test(d.hudText) && /\b\d+%/.test(d.hudText)) {
        live = d;
        return true;
      }
      return false;
    }, 25000, 50);
    assert.ok(live.hudText.includes('studio_replay.mp4'));
    await waitFor(async () => {
      const d = await domState(h);
      return /✅|❌/.test(d.title) || d.spinHidden;
    }, 30000, 100);
    const st = await (await fetch(harness.info.base + '/api/task')).json();
    assert.equal(st.last_error || '', '');
    assert.equal(st.hud_meta?.stage, 'done');
    assert.equal(st.hud_meta?.done_marker, true);
    assert.equal(st.hud_meta?.percent, 100);
    assert.equal(st.hud_meta?.output, 'studio_replay.mp4');
    const hist = await (await fetch(harness.info.base + '/api/history?kind=swap')).json();
    assert.ok((hist.items || []).some(x => x.status === 'done'));
    const capture = JSON.parse(fs.readFileSync(harness.info.capture_path, 'utf8'));
    assert.equal(capture.preview, 'on');
    assert.deepEqual(h.exceptions, []);
    await h.screenshot('hud_rust_crlf_chunk.png');
  } finally {
    try { await h?.close(); } catch {}
    try { await harness.stop(); } catch {}
  }
});

test('real Chrome + loopback new engine with HUD preview off stays plain without ANSI HUD', { skip: !CHROME ? 'Chrome not found' : false, timeout: 90000 }, async () => {
  const harness = await startHarness('new', 'new', 220, ['--preview-mode', 'off']);
  let h;
  try {
    h = await startChrome(harness.info.base);
    const prepared = await prepareUiSwap(h, harness.info);
    assert.equal(prepared.ready, true, prepared.modelText);
    const pre = await (await fetch(harness.info.base + '/api/preview-cmd', {
      method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ task: 'swap', mode: 'beginner', fresh: true, params: prepared.payload }),
    })).json();
    assert.equal(pre.effective?.preview, 'off');
    await submitUiSwap(h);
    let live = null;
    await waitFor(async () => {
      const d = await domState(h);
      if (d.termText.includes('Step 2/6') || d.termText.includes('Step 3/6')) {
        live = d;
        return true;
      }
      return false;
    }, 20000, 60);
    assert.equal(live.hudHidden, true, 'HUD must stay hidden when preview is off');
    assert.ok(!live.hudHtml.includes('rgb('));
    assert.ok(!live.hudText.includes('▀'));
    assert.equal(live.statusHidden, true);
    const taskSnap = await (await fetch(harness.info.base + '/api/task')).json();
    assert.equal(taskSnap.hud_meta?.kind, undefined);
    assert.match(taskSnap.progress_text || '', /Step \d\/6/);
    await h.screenshot('hud_preview_off_plain.png');
    await waitFor(async () => {
      const d = await domState(h);
      return /✅|❌/.test(d.title) || d.spinHidden;
    }, 30000, 100);
    const hist = await (await fetch(harness.info.base + '/api/history?kind=swap')).json();
    assert.ok((hist.items || []).some(x => x.status === 'done'));
    const logs = await (await fetch(harness.info.base + '/api/logs/full')).json();
    const logText = (logs.lines || []).join('\n');
    assert.ok(logText.includes('Step 1/6'));
    assert.ok(logText.includes('steps/s'));
    assert.ok(!logText.includes('▀'));
    assert.ok(!logText.includes('\x1b['));
    const capture = JSON.parse(fs.readFileSync(harness.info.capture_path, 'utf8'));
    assert.equal(capture.stage, 'render');
    assert.equal(capture.preview, 'off');
    const pIdx = capture.argv.indexOf('--preview');
    assert.ok(pIdx > 0 && capture.argv[pIdx + 1] === 'off', JSON.stringify(capture.argv));
    assert.deepEqual(h.exceptions, []);
  } finally {
    try { await h?.close(); } catch {}
    try { await harness.stop(); } catch {}
  }
});

test('real Chrome + loopback Rust fixture failure clears HUD and never fakes completion', { skip: !CHROME ? 'Chrome not found' : rustFixtureSkip(), timeout: 120000 }, async () => {
  const harness = await startHarness('new', 'rust_failure', 180, ['--rust-fixture', RUST_FIXTURE]);
  let h;
  try {
    h = await startChrome(harness.info.base);
    const prepared = await prepareUiSwap(h, harness.info);
    assert.equal(prepared.ready, true, prepared.modelText);
    await submitUiSwap(h);
    await waitFor(async () => {
      const d = await domState(h);
      return !d.hudHidden && d.hudText.includes('▀') && /\b\d+%/.test(d.hudText);
    }, 20000, 60);
    await waitFor(async () => {
      const d = await domState(h);
      return d.spinHidden && /❌/.test(d.title);
    }, 30000, 100);
    const d = await domState(h);
    assert.equal(d.hudHidden, true, 'failed task must clear stale HUD');
    assert.equal(d.hudText, '');
    assert.equal(d.statusHidden, true);
    assert.match(d.title, /❌/);
    const st = await (await fetch(harness.info.base + '/api/task')).json();
    assert.equal(st.running, false);
    assert.match(st.last_error || '', /render failed|渲染失败/);
    assert.equal(st.last_result, null);
    assert.deepEqual(st.hud_meta || {}, {});
    const hist = await (await fetch(harness.info.base + '/api/history?kind=swap')).json();
    assert.ok(!(hist.items || []).some(x => x.status === 'done'), JSON.stringify(hist.items));
    const logs = await (await fetch(harness.info.base + '/api/logs/full')).json();
    const logText = (logs.lines || []).join('\n');
    assert.ok(!logText.includes('▀'));
    assert.ok(!logText.includes('\x1b['));
    assert.deepEqual(h.exceptions, []);
    await h.screenshot('hud_rust_failure.png');
  } finally {
    try { await h?.close(); } catch {}
    try { await harness.stop(); } catch {}
  }
});

test('real Chrome + loopback Rust fixture cancel clears HUD and records canceled task', { skip: !CHROME ? 'Chrome not found' : rustFixtureSkip(), timeout: 120000 }, async () => {
  const harness = await startHarness('new', 'rust', 450, ['--rust-fixture', RUST_FIXTURE]);
  let h;
  try {
    h = await startChrome(harness.info.base);
    const prepared = await prepareUiSwap(h, harness.info);
    assert.equal(prepared.ready, true, prepared.modelText);
    await submitUiSwap(h);
    await waitFor(async () => {
      const d = await domState(h);
      return !d.hudHidden && d.hudText.includes('▀') && /\/~\d+s left/.test(d.hudText);
    }, 20000, 60);
    await h.eval(`cancelTask()`);
    await waitFor(async () => {
      const d = await domState(h);
      return d.spinHidden && /❌/.test(d.title);
    }, 30000, 100);
    const d = await domState(h);
    assert.equal(d.hudHidden, true, 'canceled task must clear stale HUD');
    assert.equal(d.hudText, '');
    assert.equal(d.statusHidden, true);
    const st = await (await fetch(harness.info.base + '/api/task')).json();
    assert.equal(st.running, false);
    assert.match(st.last_error || '', /取消/);
    assert.equal(st.last_result, null);
    assert.deepEqual(st.hud_meta || {}, {});
    const hist = await (await fetch(harness.info.base + '/api/history?kind=swap')).json();
    assert.ok(!(hist.items || []).some(x => x.status === 'done'), JSON.stringify(hist.items));
    assert.ok((hist.items || []).some(x => x.status === 'canceled'), JSON.stringify(hist.items));
    const logs = await (await fetch(harness.info.base + '/api/logs/full')).json();
    const logText = (logs.lines || []).join('\n');
    assert.ok(!logText.includes('▀'));
    assert.ok(!logText.includes('\x1b['));
    assert.deepEqual(h.exceptions, []);
  } finally {
    try { await h?.close(); } catch {}
    try { await harness.stop(); } catch {}
  }
});
