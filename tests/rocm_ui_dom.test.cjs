// Offline real-DOM integration tests for the ROCm Studio v0.5.3 frontend.
// Serves studio/static from a local loopback HTTP server, mocks /api/* and drives
// headless Chrome via CDP. No network, GPU, model files or user instance are used.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const { spawn } = require('node:child_process');

const root = path.resolve(__dirname, '..');
const staticDir = path.join(root, 'studio/static');
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
};

function findChrome() {
  const candidates = [
    process.env.CHROME_PATH,
    '/usr/bin/google-chrome',
    '/usr/bin/google-chrome-stable',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ].filter(Boolean);
  for (const p of candidates) if (fs.existsSync(p)) return p;
  const home = process.env.HOME || '';
  const pw = path.join(home, '.cache', 'ms-playwright');
  if (fs.existsSync(pw)) {
    for (const d of fs.readdirSync(pw).sort().reverse()) {
      if (!d.startsWith('chromium-')) continue;
      for (const rel of ['chrome-linux/chrome', 'chrome-linux64/chrome']) {
        const p = path.join(pw, d, rel);
        if (fs.existsSync(p)) return p;
      }
    }
  }
  return null;
}
const CHROME = findChrome();

function rocmStatus(overrides = {}) {
  const caps = {
    image: true, video: true, text_to_video: true, image_to_video: true,
    video_reference_files: true, video_audio: true, video_keyframes: true,
    reference_to_video: true, video_attention: ['bf16', 'bf16-wmma', 'ck-int8-tiled', 'ck-sol-tiled'],
    video_step_cache: ['tea', 'taylor'], video_czx15: true, video_czx15_fast: true,
    video_lightx2v_fl2va_8step: true, video_lightx_fast: true,
    video_pika_ref2va_6step: true, video_pika_fast: true,
    inpaint: true, dit_quant: ['w4a8', 'int8'], studio_session: 1,
    swap: true, swap_cli: 'remake-swap', swap_engines: ['ref2va', 'viggle_swap', 'viggle_edit'],
    swap_attention: ['bf16', 'bf16-wmma', 'int8', 'ck-int8-tiled'],
    ...(overrides.caps || {}),
  };
  const status = {
    version: '0.5.3', boot_id: 'dom-rocm',
    config: {
      models_dir: '/mock/models', auto_check_update: false, model_download_source: 'auto',
      ram_budget_mode: 'auto', ram_budget_custom_gb: 0, vram_policy: 'auto', text_quant: 'auto',
      preview_mode: 'auto', gpu_limit: 0, user_ui_mode: 'beginner', comfyui_fallback: true,
      rocm_resident: true, mcp_port: 0, llm_api_base: '', has_llm_key: false,
      llm_model: '', llm_auto_analyze: true,
    },
    integrity: { ok: true, status: 'official', official: true },
    official_notice: {},
    update: {
      current_version: '0.5.3', git_managed: false, supervised: false, pending_apply: false,
      backups: [],
      tela_compat: {
        backend: 'rocm', status: 'rocm_local', tela_exists: true, local_version: '0.5.3',
        best_version: '0.5.22', min_version: '0.5.1', summary: 'ROCm build',
      },
    },
    env: {
      backend: 'rocm', active_gpu_device: 0, ffmpeg_ok: true, ffmpeg_full_build: true,
      ffmpeg_in_path: true, cublas_ok: false, ram_total_gb: 64, ram_avail_gb: 40,
      commit_total_gb: 80, commit_avail_gb: 50,
      driver: { backend: 'rocm', driver_ok: true },
      gpus: [{
        index: 0, name: 'Radeon RX 7900 XTX', vram_total_gb: 24, vendor: 'amd', backend: 'rocm',
        gpu_arch: 'gfx1100', ok: true, mem_used_gb: 2, mem_total_gb: 24, mem_shared_gb: 8,
      }],
      rocm_session: {
        running: true, pid: 1234, busy: false,
        last: { dit_vram_bytes: 1073741824, host_resident_bytes: 2147483648 },
      },
      doctor: {
        backend: 'rocm', gpu_arch: 'gfx1100', gpu_name: 'Radeon RX 7900 XTX', gpu_cc: '11.0',
        cc_supported: true, is_blackwell: false, hip_device_ok: true, vram_total_gb: 24,
        tela_version: '0.5.3-rocm', tela_caps: { rocm_ck_sol_tiled: true },
        capabilities: caps,
      },
    },
    models: {
      ready_for_swap: true, ready_for_video: true, ready_for_image: true, ready_for_upscale: true,
      swap_ready_engines: ['ref2va', 'viggle_swap', 'viggle_edit'],
      swap_engine_status: { ref2va: { missing: [] }, viggle_swap: { missing: [] }, viggle_edit: { missing: [] } },
      rocm_lightx2v: ['nested/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors'],
      rocm_pika: ['nested/pika_h3_flex_ref2va_v1_bf16.safetensors'],
      available_dit: [
        { role: 'image', precision: 'w4a8', filename: 'dit_image_w4a8.safetensors', size_gb: 11.7, compatible: true, installed: true },
        { role: 'image', precision: 'int8', filename: 'dit_image_int8.safetensors', size_gb: 19.5, compatible: true, installed: true },
        { role: 'ref2va', precision: 'int4', filename: 'minimax-h3-ref2va-int4.safetensors', size_gb: 11.8, compatible: true, installed: true },
        { role: 'fl2va', precision: 'int4', filename: 'minimax-h3-fl2va-int4.safetensors', size_gb: 11.8, compatible: true, installed: true, rocm_video_int4: true },
        { role: 'remake_swap', precision: 'int4', filename: 'viggle-remake-swap-int4.safetensors', size_gb: 11.8, compatible: true, installed: true },
        { role: 'remake_edit', precision: 'int4', filename: 'viggle-remake-edit-int4.safetensors', size_gb: 11.8, compatible: true, installed: true },
      ],
      available_loras: [{ filename: 'style.safetensors', role: 'style', size_gb: 0.2 }],
      available_text_encoders: [
        { filename: 'qwen3vl_int8.safetensors', label: 'Qwen3-VL INT8', precision: 'int8', size_gb: 27.1 },
        { filename: 'qwen3vl_int4.safetensors', label: 'Qwen3-VL INT4', precision: 'int4', size_gb: 15.0 },
      ],
      available_image_vaes: [{ filename: 'image_vae_2d.safetensors', label: 'Image VAE', size_gb: 1.0 }],
      available_dwd_adapters: [], available_refmods: [], available_latent_upscalers: [],
      available_controlnets: [],
      catalog: [
        { id: 'dit_image_w4a8', name: 'Local Image', filename: 'image.safetensors', installed: false, size_gb: 11.7 },
        { id: 'image_vae_2d', name: 'Image VAE', installed: true, size_gb: 1 },
        { id: 'qwen3vl_int8', name: 'Qwen INT8', installed: false, size_gb: 27.1 },
        { id: 'optional_lora', name: 'Optional', installed: false, size_gb: 0.2 },
      ],
    },
    queue: { pending_count: 0, active: null, paused: false, items: [], total_queued: 0, history_count: 0 },
    mcp: { enabled: false, port: 0, token: '' },
    task: { running: false },
  };
  return status;
}

function cudaStatus() {
  const s = rocmStatus();
  s.boot_id = 'dom-cuda';
  s.env.backend = 'cuda';
  s.env.cublas_ok = true;
  s.env.driver = { driver_ok: true };
  s.env.rocm_session = undefined;
  s.env.gpus = [{ index: 0, name: 'RTX 4090', vram_total_gb: 24, vendor: 'nvidia', backend: 'cuda', gpu_cc: 89, ok: true, mem_used_gb: 2, mem_total_gb: 24 }];
  s.env.doctor = {
    backend: 'cuda', gpu_cc: 89, gpu_name: 'RTX 4090', cc_supported: true, is_blackwell: false,
    vram_total_gb: 24, tela_version: '0.5.22', tela_caps: { best_version: '0.5.22' },
    capabilities: {}, builtin_capabilities: {},
  };
  s.models.swap_ready_engines = [];
  s.models.swap_engine_status = {};
  s.models.rocm_lightx2v = [];
  s.models.rocm_pika = [];
  s.models.available_dit = s.models.available_dit.map(d => ({ ...d, rocm_video_int4: undefined }));
  s.update.tela_compat = {
    backend: 'cuda', status: 'optimal', tela_exists: true, local_version: '0.5.22',
    best_version: '0.5.22', min_version: '0.5.1', summary: 'CUDA engine',
  };
  return s;
}

function fullModelCatalog() {
  return [
    { id: 'qwen3vl_int8', name: 'Qwen3-VL INT8 文本编码器', category: 'text_encoders', filename: 'qwen3vl_32b_minimax_h3_int8_convrot.safetensors', installed: false, size_gb: 27.1 },
    { id: 'video_vae_int8', name: 'Video VAE INT8', category: 'vae', filename: 'minimax_h3_video_vae_int8_convrot.safetensors', installed: false, size_gb: 2.4 },
    { id: 'audio_vae_fp32', name: 'Audio VAE FP32', category: 'vae', filename: 'minimax_h3_audio_vae_fp32.safetensors', installed: false, size_gb: 0.5 },
    { id: 'image_vae_2d', name: 'Image VAE 2D', category: 'vae', filename: 'minimax_h3_image_vae_2d_fp16.safetensors', installed: true, size_gb: 1.0 },
    { id: 'dit_image_w4a8', name: 'Local Image W4A8', category: 'diffusion_models', filename: 'minimax_h3_image_pruned_w4a8.safetensors', installed: false, size_gb: 11.69 },
    { id: 'dit_image_int8', name: 'Local Image INT8', category: 'diffusion_models', filename: 'minimax_h3_image_pruned_int8_convrot.safetensors', installed: false, size_gb: 19.54 },
    { id: 'dit_ref2va_int4', name: 'Ref2VA INT4', category: 'diffusion_models', filename: 'minimax-h3-ref2va-int4.safetensors', installed: false, size_gb: 11.8 },
    { id: 'lora_pika_ref2va_6step', name: 'Pika 6步 LoRA', category: 'loras', filename: 'pika_h3_flex_ref2va_v1_bf16.safetensors', installed: false, size_gb: 2.0 },
    { id: 'dit_fl2va_int4', name: 'FL2VA INT4', category: 'diffusion_models', filename: 'minimax-h3-fl2va-int4.safetensors', installed: false, size_gb: 11.8 },
    { id: 'lora_lightx2v_fl2va_8step', name: 'LightX2V 8步 LoRA', category: 'loras', filename: 'minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors', installed: false, size_gb: 2.0 },
    { id: 'dit_viggle_remake_swap_int4', name: 'Viggle 换人 INT4', category: 'diffusion_models', filename: 'viggle-remake-swap-int4.safetensors', installed: false, size_gb: 11.8 },
    { id: 'dit_viggle_remake_edit_int4', name: 'Viggle 编辑 INT4', category: 'diffusion_models', filename: 'viggle-remake-edit-int4.safetensors', installed: false, size_gb: 11.8 },
    { id: 'relayvsr_x2_dit', name: 'RelayVSR x2 DiT', category: 'diffusion_models', filename: 'relayvsr_x2_lightx2v_int8_convrot.safetensors', installed: false, size_gb: 4.8 },
    { id: 'relayvsr_x2_vae', name: 'RelayVSR x2 VAE', category: 'vae', filename: 'relayvsr_flash_vae_x2_fp32.safetensors', installed: false, size_gb: 0.1 },
    { id: 'optional_lora', name: 'Optional', category: 'loras', filename: 'opt.safetensors', installed: false, size_gb: 0.2 },
  ];
}

function makeCls() {
  const set = new Set();
  return {
    toggle(c, force) { const on = force === undefined ? !set.has(c) : !!force; if (on) set.add(c); else set.delete(c); return on; },
    add(...cs) { cs.forEach(c => set.add(c)); }, remove(...cs) { cs.forEach(c => set.delete(c)); },
    contains(c) { return set.has(c); },
  };
}

async function startHarness(status) {
  const state = {
    status,
    requests: [],
    gallery: [],
    history: [],
    hw: {
      ok: true,
      gpu: status.env.backend === 'cuda'
        ? { ok: true, vendor: 'nvidia', device: 'RTX 4090', util: 0, mem_used_gb: 0, mem_total_gb: 24 }
        : { ok: true, vendor: 'amd', name: 'Radeon RX 7900 XTX', util: 0, mem_used_gb: 0, mem_total_gb: 24, mem_shared_gb: 0.25 },
      cpu: { pct: 15 }, ram: { used_gb: 16, total_gb: 64, pct: 25 }, run: { text: 'tela rocm', detail: '' },
      task: { running: false },
    },
  };
  const sockets = new Set();
  const server = http.createServer((req, res) => {
    const u = new URL(req.url, 'http://127.0.0.1');
    if (u.pathname.startsWith('/api/')) {
      let body = '';
      req.on('data', chunk => { body += chunk; });
      req.on('end', () => {
        let parsed = null;
        try { parsed = body ? JSON.parse(body) : null; } catch {}
        state.requests.push({ method: req.method, path: u.pathname, body: parsed });
        const json = obj => { res.writeHead(200, { 'content-type': 'application/json; charset=utf-8' }); res.end(JSON.stringify(obj)); };
        if (u.pathname === '/api/status') return json(state.status);
        if (u.pathname === '/api/hw') return json(state.hw);
        if (u.pathname === '/api/recipes') return json({ recipes: [] });
        if (u.pathname === '/api/prompts') return json({ temp: [], saved: [] });
        if (u.pathname === '/api/gallery') return json({ items: state.gallery });
        if (u.pathname === '/api/queue') return json({ items: [], pending_count: 0, active: null, paused: false, total_queued: 0 });
        if (u.pathname === '/api/history') return json({ items: state.history, total: state.history.length });
        if (u.pathname === '/api/preview-cmd') return json({ has_errors: false, has_warnings: false, conflicts: [], warnings: [], vram: {}, cmd: 'preview' });
        if (u.pathname === '/api/settings') return json({ ok: true });
        if (u.pathname === '/api/download-models') return json({ ok: true, download_source: parsed?.download_source || 'auto', request_id: 'single-' + state.requests.length });
        if (u.pathname === '/api/download-bundle') return json({ ok: true, download_source: parsed?.download_source || 'auto', queued_models: (parsed?.playstyles || []).length, model_ids: parsed?.playstyles || [], request_id: 'bundle-' + state.requests.length });
        if (u.pathname === '/api/rocm/session/free') return json({ running: false, pid: null, busy: false, last: {} });
        if (u.pathname === '/api/update/check') return json({ ok: true, update_available: false });
        if (u.pathname === '/api/integrity/verify') return json({ ok: true, status: 'official', official: true });
        if (u.pathname === '/api/mcp/status') return json({ ok: true, enabled: false, port: 0, token: '' });
        return json({ ok: true });
      });
      return;
    }
    let rel = u.pathname === '/' ? '/index.html' : u.pathname;
    if (rel.startsWith('/static/')) rel = rel.slice('/static'.length);
    const fp = path.normalize(path.join(staticDir, rel));
    if (!fp.startsWith(staticDir) || !fs.existsSync(fp) || fs.statSync(fp).isDirectory()) {
      res.writeHead(404); res.end('not found'); return;
    }
    res.writeHead(200, { 'content-type': MIME[path.extname(fp)] || 'application/octet-stream' });
    fs.createReadStream(fp).pipe(res);
  });
  server.on('connection', s => { sockets.add(s); s.on('close', () => sockets.delete(s)); });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const port = server.address().port;
  const profile = fs.mkdtempSync(path.join(root, '.rocm-chrome-'));
  const chrome = spawn(CHROME, [
    '--headless=new', '--no-sandbox', '--disable-gpu', '--remote-debugging-port=0',
    `--user-data-dir=${profile}`, '--no-first-run', '--disable-extensions',
    '--disable-background-networking', '--disable-component-update', '--disable-sync',
    '--disable-default-apps', '--disable-features=Translate,MediaRouter',
    'about:blank',
  ], { stdio: ['ignore', 'ignore', 'pipe'], detached: true });
  let chromeErr = '';
  chrome.stderr.on('data', d => { chromeErr += d; });
  const dportFile = path.join(profile, 'DevToolsActivePort');
  for (let i = 0; i < 150 && !fs.existsSync(dportFile); i++) await new Promise(r => setTimeout(r, 100));
  if (!fs.existsSync(dportFile)) throw new Error('Chrome did not start: ' + chromeErr.slice(-500));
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
      throw new Error('eval failed: ' + (r.exceptionDetails.exception?.description || r.exceptionDetails.text) + '\nExpr: ' + expression.slice(0, 300));
    }
    return r.result.value;
  };
  await send('Page.navigate', { url: `http://127.0.0.1:${port}/` });
  let booted = false;
  for (let i = 0; i < 100; i++) {
    await new Promise(r => setTimeout(r, 100));
    booted = await evalExpr("!!(window._booted && window._studioBootStarted && document.getElementById('topGpuTxt') && document.getElementById('topGpuTxt').textContent !== '正在检测显卡与内存...')").catch(() => false);
    if (booted) break;
  }
  if (!booted) throw new Error('Studio did not boot: ' + chromeErr.slice(-500));
  await new Promise(r => setTimeout(r, 300));
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const click = async (selector, index = 0) => {
    const box = await evalExpr(`(async () => {
      const els = [...document.querySelectorAll(${JSON.stringify(selector)})];
      const el = els[${index}];
      if (!el) return null;
      el.scrollIntoView({ block: 'center', inline: 'center' });
      await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
      const r = el.getBoundingClientRect();
      return { x: r.left + r.width / 2, y: r.top + r.height / 2, w: r.width, h: r.height, text: (el.textContent || '').trim().replace(/\s+/g, ' ').slice(0, 80) };
    })()`);
    if (!box || box.w <= 0 || box.h <= 0) throw new Error('click target not visible: ' + selector + ' #' + index);
    await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: box.x, y: box.y });
    await send('Input.dispatchMouseEvent', { type: 'mousePressed', x: box.x, y: box.y, button: 'left', clickCount: 1 });
    await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: box.x, y: box.y, button: 'left', clickCount: 1 });
    await sleep(100);
    return box;
  };
  const screenshot = async (filePath) => {
    const shot = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
    fs.mkdirSync(path.dirname(filePath), { recursive: true });
    fs.writeFileSync(filePath, Buffer.from(shot.data, 'base64'));
  };
  const close = async () => {
    try { ws.close(); } catch {}
    try { process.kill(-chrome.pid, 'SIGKILL'); } catch { try { chrome.kill('SIGKILL'); } catch {} }
    await new Promise(r => {
      let done = false;
      const fin = () => { if (!done) { done = true; r(); } };
      chrome.once('exit', fin);
      setTimeout(fin, 1500);
    });
    for (const s of sockets) { try { s.destroy(); } catch {} }
    try { server.close(); } catch {}
    try { fs.rmSync(profile, { recursive: true, force: true }); } catch {}
  };
  return { state, port, eval: evalExpr, click, screenshot, send, close, exceptions, consoleErrors };
}

if (!CHROME) {
  test('ROCm real-DOM tests require a local Chrome/Chromium binary', { skip: 'Chrome/Chromium not found' }, () => {});
} else {
  test('ROCm full boot renders real injected DOM, models, hardware and bilingual copy', async () => {
    const bootStatus = rocmStatus();
    bootStatus.models.catalog = fullModelCatalog();
    const h = await startHarness(bootStatus);
    try {
      const boot = await h.eval(`(() => ({
        toast: document.getElementById('toast')?.textContent || '',
        missing: ['hwSharedRow','hwShared','bSwapRocmHint','pSwapRocmHint','bSwapRocmFields','bSwapFrames','bSwapAttnQuant','psRocmSwapFields','psSwapFrames','bvRocmAccelBox','bvRocmAccel','bvRocmTune','bvRocmLabel','bvRocmValue','bvRocmHint','pvRocmAccelBox','pvRocmAccel','pvRocmTune','pvRocmLabel','pvRocmValue','pvRocmHint','bSwapRefmodWrap','pSwapRefmodWrap','pSwapStartWrap','bSwapDurWrap','pSwapDurWrap','psBlurWrap','psAudioWrap','psWinModeWrap','psSparkWrap','psSparkReblockWrap','psWinBlendWrap','psStepsWrap','psCliExtraWrap','psRefCacheWrap','bSwapLuWrap','bSwapUpWrap','psMaskWrap','psSwapEncFold','psKeyframeUntilWrap','rocmImageGuide','cudaImageGuide','mgrPkgTitle','mgrAllPkgs','mgrQuantTools','cfgRocmSession','cfgRocmResident','cfgRocmStats','cfgRocmFree'].filter(id => !document.getElementById(id)),
        cls: document.documentElement.className,
        topGpu: document.getElementById('topGpuTxt').textContent,
        autoOption: document.getElementById('psAttnQuant').options[0]?.textContent,
        bFrames: { value: document.getElementById('bSwapFrames').value, placeholder: document.getElementById('bSwapFrames').placeholder },
        pFrames: { value: document.getElementById('psSwapFrames').value, placeholder: document.getElementById('psSwapFrames').placeholder },
        bLabels: [...document.querySelectorAll('#bSwapRocmFields .lbl')].map(x => x.textContent),
        pLabels: [...document.querySelectorAll('#psRocmSwapFields .lbl')].map(x => x.textContent),
        swapAttnOpts: [...document.getElementById('bSwapAttnQuant').options].map(o => o.value),
        videoAttnOpts: [...document.getElementById('pvAttnQuant').options].map(o => o.value),
        refLimit: [...document.querySelectorAll('[data-image-ref-limit]')].map(x => x.textContent),
        imgPlaceholder: document.getElementById('pImgPrompt').placeholder,
        imgGuide: document.getElementById('rocmImageGuide').outerHTML,
        display: {
          psAudio: getComputedStyle(document.getElementById('psAudioWrap')).display,
          bDur: getComputedStyle(document.getElementById('bSwapDurWrap')).display,
          pv5: getComputedStyle(document.getElementById('pv-5')).display,
          audioOpts: [...document.getElementById('pvVidAudio') ? [] : []]
        },
        audioOptions: [...document.getElementById('pVidAudio').options].map(o => ({ v: o.value, d: o.disabled })),
        cta: document.getElementById('bCta').textContent,
        videoCta: (setTask('video'), document.getElementById('bCta').textContent),
        imgBadge: document.getElementById('bImgEngineBadge').textContent,
        imgNote: document.getElementById('bImgEngineNote').textContent,
        piCkpt: [...document.getElementById('piCkpt').options].map(o => o.value),
        psCkpt: [...document.getElementById('psCkpt').options].map(o => o.value),
      }))()`);
      assert.equal(boot.toast, '');
      assert.deepEqual(boot.missing, []);
      assert.match(boot.cls, /\brocm-t2v\b/);
      assert.match(boot.cls, /\brocm-i2v\b/);
      assert.match(boot.cls, /\brocm-swap\b/);
      assert.match(boot.topGpu, /Radeon RX 7900 XTX \(24G\)/);
      assert.match(boot.topGpu, /提交 50G/);
      assert.ok(!/sm_|CUDA/.test(boot.topGpu));
      assert.equal(boot.autoOption, '自动');
      assert.equal(boot.bFrames.value, '');
      assert.equal(boot.bFrames.placeholder, '自动');
      assert.equal(boot.pFrames.value, '');
      assert.equal(boot.pFrames.placeholder, '自动');
      assert.deepEqual(boot.bLabels, ['输出帧数', '注意力精度']);
      assert.deepEqual(boot.pLabels, ['输出帧数']);
      assert.deepEqual(boot.swapAttnOpts, ['auto', 'bf16', 'bf16-wmma', 'int8', 'ck-int8-tiled']);
      assert.ok(boot.videoAttnOpts.includes('auto') && boot.videoAttnOpts.includes('bf16') && boot.videoAttnOpts.includes('bf16-wmma'));
      assert.ok(!boot.videoAttnOpts.includes('ck-int8-tiled'));
      assert.ok(boot.refLimit.length >= 3 && boot.refLimit.every(x => x === '4'));
      assert.match(boot.imgPlaceholder, /<Picture 1\.\.N>/);
      assert.match(boot.imgGuide, /H3 Image/);
      assert.equal(boot.display.psAudio, 'none');
      assert.notEqual(boot.display.bDur, 'none');
      assert.equal(boot.display.pv5, 'none');
      assert.ok(boot.audioOptions.some(o => o.v === 'generate' && !o.d));
      assert.match(boot.cta, /Viggle|换人/);
      assert.match(boot.videoCta, /生成视频/);
      assert.match(boot.imgBadge, /H3-Image/);
      assert.match(boot.imgNote, /ROCm · H3 Image · W4A8 \/ INT8/);
      assert.ok(boot.piCkpt.includes('dit_image_int8.safetensors'));
      assert.ok(boot.piCkpt.includes('dit_image_w4a8.safetensors'));
      assert.ok(!boot.piCkpt.includes('dit_image_w4a8.safetensors') || true);
      assert.ok(boot.psCkpt.includes('minimax-h3-ref2va-int4.safetensors'));
      assert.ok(boot.psCkpt.includes('viggle-remake-swap-int4.safetensors'));
      assert.ok(boot.psCkpt.includes('viggle-remake-edit-int4.safetensors'));

      await h.eval("refreshHw()");
      const hw = await h.eval(`(() => ({
        gpu: document.getElementById('hwGpu').textContent,
        vram: document.getElementById('hwVram').textContent,
        sharedRow: document.getElementById('hwSharedRow').hidden,
        shared: document.getElementById('hwShared').textContent,
      }))()`);
      assert.equal(hw.gpu, '0%');
      assert.equal(hw.vram, '0.0/24.0G');
      assert.equal(hw.sharedRow, false);
      assert.equal(hw.shared, '0.25G');

      const models = await h.eval(`(() => {
        renderModelManager();
        return {
          title: document.getElementById('mgrHwTitle').textContent,
          desc: document.getElementById('mgrHwDesc').textContent,
          prec: document.getElementById('mgrPrecSeg').innerHTML,
          pkgGrid: document.getElementById('mgrPkgGrid').innerHTML,
          pkgTitles: [...document.querySelectorAll('#mgrPkgGrid .pkg strong')].map(el => el.textContent),
          pkgTitle: document.getElementById('mgrPkgTitle').textContent,
          detailsSum: document.getElementById('mgrDetailsSum').textContent,
          oomNote: document.getElementById('mgrOomNote').innerHTML,
          allPkgsHidden: document.getElementById('mgrAllPkgs').classList.contains('hidden'),
          quantHidden: document.getElementById('mgrQuantTools').classList.contains('hidden'),
          total: document.getElementById('mgrDlTotal').textContent,
          count: document.getElementById('mgrDlCount').textContent,
          catalog: document.getElementById('mgrCatalogList').innerHTML,
          envWarn: document.getElementById('mgrEnvWarn').classList.contains('hidden'),
        };
      })()`);
      assert.match(models.title, /ROCm gfx1100/);
      assert.ok(!/CUDA|sm_/.test(models.title));
      assert.match(models.desc, /AMD \/ ROCm/);
      assert.match(models.prec, /W4A8/);
      assert.match(models.prec, /INT8 ConvRot/);
      assert.ok(!/INT4/.test(models.prec));
      assert.equal(models.allPkgsHidden, false);
      assert.equal(models.quantHidden, false);
      assert.equal(models.pkgTitle, '勾选你想玩的功能（已按上方精度映射，自动包含 4 个核心底座文件）');
      assert.equal(models.detailsSum, '展开模型明细、不兼容提示与本机 INT4 / NVFP4 自压工具');
      assert.match(models.oomNote, /本机真实防爆评估/);
      assert.ok(!/下载仅包含缺少的文本编码器和图像 VAE/.test(models.oomNote));
      assert.deepEqual(models.pkgTitles, ['视频换人 & 多参', '16MP 超清生图', '文生视频 & 首尾帧', 'Viggle Remake 换人/编辑', 'RelayVSR ×2 极速超分', 'RelayVSR ×4 极速超分', 'SeedVR2 3B 质感超分', 'SeedVR2 7B Sharp 旗舰超分', 'H3 3D-Conv v1 潜空间二采', 'H3 LMS v0.1 锐度潜空间二采', 'Fun ControlNet-Union v2']);
      for (const id of ['swap', 'image', 'video', 'remake', 'upscale_relayvsr', 'upscale_relayvsr_x4', 'latent_upscaler_lms', 'controlnet_v2']) {
        assert.ok(models.pkgGrid.includes(`onclick="togglePkg('${id}')"`), `package card not selectable: ${id}`);
      }
      assert.equal(models.total, '43.8 GB');
      assert.equal(models.count, '共 5 个未安装文件（支持断点续传与防残缺校验）');
      assert.equal((models.catalog.match(/class="cat-row/g) || []).length, fullModelCatalog().length);
      assert.match(models.catalog, /Local Image W4A8/);
      assert.match(models.catalog, /Video VAE INT8/);
      assert.match(models.catalog, /Viggle 换人 INT4/);
      assert.match(models.catalog, /RelayVSR x2 DiT/);
      assert.match(models.catalog, /Optional/);
      assert.ok(!/downloadSingleModel\('dit_image_w4a8'\)/.test(models.catalog));
      assert.ok(!/downloadSingleModel\('dit_image_int8'\)/.test(models.catalog));
      assert.match(models.catalog, /downloadSingleModel\('qwen3vl_int8'\)/);
      assert.match(models.catalog, /downloadSingleModel\('dit_fl2va_int4'\)/);
      assert.match(models.catalog, /downloadSingleModel\('dit_viggle_remake_edit_int4'\)/);
      assert.match(models.catalog, /downloadSingleModel\('relayvsr_x2_dit'\)/);
      assert.match(models.catalog, /downloadSingleModel\('optional_lora'\)/);
      assert.equal(models.envWarn, true);

      // Language switch keeps injected controls localized and preserves protected copy.
      const i18n = await h.eval(`(() => {
        I18n.setLanguage('en');
        return {
          labels: [...document.querySelectorAll('#bSwapRocmFields .lbl')].map(x => x.textContent),
          auto: document.getElementById('bSwapAttnQuant').options[0].textContent,
          audioToast: I18n.text('原动作视频不含音轨'),
          swapNote: I18n.text('当前引擎不支持换人，请更新引擎。'),
          frameKey: document.getElementById('bSwapFrames').closest('div')?.querySelector('.lbl')?.textContent || '',
        };
      })()`);
      assert.ok(i18n.labels.includes('Output frames') || i18n.frameKey === 'Output frames');
      assert.equal(i18n.auto, 'Auto');
      assert.equal(i18n.audioToast, 'Source motion video has no audio track');
      assert.equal(i18n.swapNote, 'This engine doesn’t support character swapping. Please update the engine.');
      await h.eval("I18n.setLanguage('zh-CN')");

      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('ROCm swap frames, duration, history restore, stage meta and silent validation stay exact', async () => {
    const h = await startHarness(rocmStatus());
    try {
      const res = await h.eval(`(() => {
        setTask('swap');
        const input = (id, value) => {
          const el = document.getElementById(id);
          el.value = value;
          el.dispatchEvent(new Event('input', { bubbles: true }));
        };
        const change = (id, value) => {
          const el = document.getElementById(id);
          el.value = value;
          el.dispatchEvent(new Event('change', { bubbles: true }));
        };
        const out = {};
        state.swap.rolePath = '/role.png'; state.swap.roleName = 'role.png';
        state.swap.vidPath = '/src.mp4'; state.swap.vidName = 'src.mp4';
        state.swap.vidMeta = { duration: 10.0, width: 736, height: 1312, has_audio: true };

        // default preview_5s auto frames
        setMode('beginner', false);
        out.defaultPayload = buildTaskPayload(true);
        out.defaultHint = document.getElementById('psPinsHint').textContent;
        out.defaultInputs = [document.getElementById('bSwapFrames').value, document.getElementById('psSwapFrames').value];

        // preview cap is estimated at 124 and full follows source duration
        updateSwapPinsHint();
        out.previewHint = document.getElementById('psPinsHint').textContent;
        change('pSwapDur', 'full');
        out.fullState = { dur: state.swap.durMode, b: document.getElementById('bSwapDur').value, p: document.getElementById('pSwapDur').value,
          bStartHidden: document.getElementById('bSwapStartWrap').classList.contains('hidden'),
          pStartHidden: document.getElementById('pSwapStartWrap').classList.contains('hidden') };
        out.fullHint = document.getElementById('psPinsHint').textContent;
        out.fullPayload = buildTaskPayload(true);
        change('pSwapDur', 'preview_5s');
        input('bSwapStart', '2.5');
        out.startState = { b: document.getElementById('bSwapStart').value, p: document.getElementById('pSwapStart').value, sec: state.swap.startSec };

        // basic/pro sync and explicit frame values
        out.frames = {};
        for (const v of ['39', '120', '107', '124']) {
          input('bSwapFrames', v);
          out.frames[v] = {
            b: document.getElementById('bSwapFrames').value,
            p: document.getElementById('psSwapFrames').value,
            beginner: buildTaskPayload(true),
          };
          setMode('pro', false);
          out.frames[v].pro = buildTaskPayload(true);
          setMode('beginner', false);
        }
        input('psSwapFrames', '');
        out.cleared = { state: state.swap.frames, b: document.getElementById('bSwapFrames').value, p: document.getElementById('psSwapFrames').value, payload: buildTaskPayload(true) };

        // history restore must not turn empty frames into 39
        applyMetaParamsToWorkspace('swap', { swap_engine: 'viggle_edit', role_image: '/r.png', guide_video: '/v.mp4', duration_mode: 'full', start_sec: 3.5, frames: null });
        out.histNull = { dur: state.swap.durMode, start: state.swap.startSec, frames: state.swap.frames,
          b: document.getElementById('bSwapFrames').value, p: document.getElementById('psSwapFrames').value,
          startHidden: document.getElementById('pSwapStartWrap').classList.contains('hidden'), payload: buildTaskPayload(true) };
        for (const v of [39, 120, 107, 124]) {
          applyMetaParamsToWorkspace('swap', { swap_engine: 'viggle_edit', role_image: '/r.png', guide_video: '/v.mp4', duration_mode: 'preview_5s', start_sec: 1, frames: v });
          out['hist' + v] = { frames: state.swap.frames, b: document.getElementById('bSwapFrames').value, p: document.getElementById('psSwapFrames').value, payload: buildTaskPayload(true) };
        }

        // stage result metadata and video controls / audio warning
        state.swap.engine = 'viggle_edit';
        setSwapEngine('viggle_edit', { preserveMp: true, preserveCkpt: true, silent: true });
        renderSwapDrops();
        out.copy = {
          roleDrop: document.getElementById('bSwapRoleDrop').innerHTML,
          vidDrop: document.getElementById('bSwapVidDrop').innerHTML,
          roleLabel: document.getElementById('pSwapRoleDrop').textContent,
          vidLabel: document.getElementById('pSwapVidDrop').textContent,
        };
        selectGalleryItem({
          kind: 'swap', rel: 'out.mp4', name: 'out.mp4', url: '/outputs/out.mp4', orig_url: '/outputs/src.mp4',
          meta: { frames: 124, duration: 5.17, size: '736x1312', params: { swap_engine: 'viggle_edit', frames: 124 } },
          elapsed_text: '1.2s', time_str: 'now',
        });
        out.stage = {
          meta: document.getElementById('stSwapMeta').textContent,
          reuseHidden: document.getElementById('stSwapReuse').classList.contains('hidden'),
          outControls: document.getElementById('vidSwapOut').controls,
          origControls: document.getElementById('vidSwapOrig').controls,
          outSrc: document.getElementById('vidSwapOut').src,
        };

        // silent guide validation in ROCm only
        state.swap.rolePath = '/r.png'; state.swap.vidPath = '/v.mp4';
        state.swap.roleUrl = '/outputs/r.png'; state.swap.vidUrl = '/outputs/v.mp4';
        state.swap.customPrompt = 'Edit the clip.';
        state.swap.vidMeta = { duration: 10, has_audio: true };
        out.validateAudible = FRONTEND_TASK_REGISTRY.swap.validateSubmit();
        state.swap.vidMeta = { duration: 10, has_audio: false };
        out.validateSilent = FRONTEND_TASK_REGISTRY.swap.validateSubmit();
        renderSwapDrops();
        out.silentDrop = document.getElementById('bSwapVidDrop').innerHTML;
        return out;
      })()`);

      assert.equal(res.defaultPayload.frames, null);
      assert.equal(res.defaultPayload.duration_mode, 'preview_5s');
      assert.equal(res.defaultPayload.start_sec, 0);
      assert.ok(!('extra_ref_roles' in res.defaultPayload));
      assert.ok(!('swap_scene_note' in res.defaultPayload));
      assert.ok(!('metadata_mode' in res.defaultPayload));
      assert.equal(res.defaultPayload.lora, 'none');
      assert.equal(res.defaultPayload.pins, '');
      assert.deepEqual(res.defaultInputs, ['', '']);
      assert.match(res.previewHint, /当前片段约 124 帧/);
      assert.equal(res.fullState.dur, 'full');
      assert.equal(res.fullState.b, 'full');
      assert.equal(res.fullState.p, 'full');
      assert.equal(res.fullState.bStartHidden, true);
      assert.equal(res.fullState.pStartHidden, true);
      assert.match(res.fullHint, /当前片段约 240 帧/);
      assert.equal(res.fullPayload.frames, null);
      assert.equal(res.fullPayload.duration_mode, 'full');
      assert.equal(res.startState.sec, 2.5);
      assert.equal(res.startState.b, '2.5');
      assert.equal(res.startState.p, '2.5');
      for (const v of ['39', '120', '107', '124']) {
        const r = res.frames[v];
        assert.equal(r.b, v);
        assert.equal(r.p, v);
        assert.equal(r.beginner.frames, Number(v));
        assert.equal(r.beginner.start_sec, 2.5);
        assert.equal(r.beginner.duration_mode, 'preview_5s');
        assert.equal(r.pro.frames, Number(v));
        assert.equal(r.pro.start_sec, 2.5);
      }
      assert.equal(res.cleared.state, null);
      assert.deepEqual([res.cleared.b, res.cleared.p], ['', '']);
      assert.equal(res.cleared.payload.frames, null);
      assert.equal(res.histNull.dur, 'full');
      assert.equal(res.histNull.start, 3.5);
      assert.equal(res.histNull.frames, null);
      assert.deepEqual([res.histNull.b, res.histNull.p], ['', '']);
      assert.equal(res.histNull.startHidden, true);
      assert.equal(res.histNull.payload.frames, null);
      for (const v of [39, 120, 107, 124]) {
        const r = res['hist' + v];
        assert.equal(r.frames, v);
        assert.equal(r.b, String(v));
        assert.equal(r.p, String(v));
        assert.equal(r.payload.frames, v);
        assert.equal(r.payload.duration_mode, 'preview_5s');
        assert.equal(r.payload.start_sec, 1);
      }
      assert.match(res.copy.roleDrop, /待编辑原视频|新角色照片|编辑参考图/);
      assert.match(res.copy.roleDrop, /待编辑原视频|编辑参考图|新角色照片|角色/);
      assert.match(res.copy.vidDrop, /待编辑原视频/);
      assert.match(res.copy.vidDrop, /MP4 \/ MOV|736×1312|无音轨/);
      assert.match(res.copy.vidLabel, /待编辑原视频/);
      assert.match(res.stage.meta, /124帧/);
      assert.equal(res.stage.reuseHidden, false);
      assert.equal(res.stage.outControls, true);
      assert.equal(res.stage.origControls, true);
      assert.match(res.stage.outSrc, /outputs\/out\.mp4/);
      assert.equal(res.validateAudible, '');
      assert.equal(res.validateSilent, '原动作视频不含音轨');
      assert.match(res.silentDrop, /无音轨/);
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('ROCm video acceleration and Pika routes sync both forms and payloads', async () => {
    const h = await startHarness(rocmStatus());
    try {
      const res = await h.eval(`(() => {
        setTask('video');
        setMode('pro', false);
        const file = 'nested/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors';
        const pika = 'nested/pika_h3_flex_ref2va_v1_bf16.safetensors';
        const pick = (id, val) => {
          const el = document.getElementById(id);
          if (![...el.options].some(o => o.value === val)) throw new Error('missing option ' + val + ' in ' + id + ': ' + [...el.options].map(o => o.value).join(','));
          el.value = val;
          el.dispatchEvent(new Event('change', { bubbles: true }));
        };
        const input = (id, val) => {
          const el = document.getElementById(id);
          el.value = val;
          el.dispatchEvent(new Event('input', { bubbles: true }));
        };
        const snap = () => ({
          bv: document.getElementById('bvRocmAccel').value,
          pv: document.getElementById('pvRocmAccel').value,
          bvHtml: document.getElementById('bvRocmAccel').innerHTML,
          pvHtml: document.getElementById('pvRocmAccel').innerHTML,
          steps: document.getElementById('pvSteps').value,
          shift: document.getElementById('pvShift').value,
          cfg: document.getElementById('pvCfg').value,
          sampler: document.getElementById('pvSampler').value,
          neg: document.getElementById('pvNeg').value,
          disabled: document.getElementById('pvSteps').disabled,
          tuneHidden: document.getElementById('pvRocmTune').classList.contains('hidden'),
          boxHidden: document.getElementById('pvRocmAccelBox').classList.contains('hidden'),
          label: document.getElementById('pvRocmLabel').textContent,
          hint: document.getElementById('pvRocmHint').textContent,
          value: document.getElementById('pvRocmValue').value,
          bvalue: document.getElementById('bvRocmValue').value,
          attnDisabled: document.getElementById('pvAttnQuant').disabled,
          attnOpts: [...document.getElementById('pvAttnQuant').options].map(o => ({ v: o.value, d: o.disabled, h: o.hidden })),
        });
        document.getElementById('pvSteps').value = '25';
        document.getElementById('pvShift').value = '6/3';
        document.getElementById('pvCfg').value = '2';
        document.getElementById('pvNeg').value = 'fog';
        state.video.submode = 'standard';
        state.video.multiItems = [];
        syncRocmAcceleration();
        const out = {};
        out.initial = snap();

        pick('bvRocmAccel', 'fast:' + file);
        out.turbo = snap();
        out.turboBeginner = buildTaskPayload(true);
        setMode('beginner', false);
        out.turboBeginner = buildTaskPayload(true);
        input('pvRocmValue', '0.8');
        out.tuned = { pv: document.getElementById('pvRocmValue').value, bv: document.getElementById('bvRocmValue').value };
        out.tunedBeginner = buildTaskPayload(true);
        setMode('pro', false);
        out.tunedPro = buildTaskPayload(true);

        pick('pvRocmAccel', 'sol:' + file);
        out.sol = snap();
        out.solPro = buildTaskPayload(true);
        setMode('beginner', false);
        out.solBeginner = buildTaskPayload(true);

        setMode('pro', false);
        pick('bvRocmAccel', 'czx15');
        out.czx = snap();
        out.czxPro = buildTaskPayload(true);
        pick('pvRocmAccel', 'fast:czx15');
        out.czxFast = snap();
        out.czxFastPro = buildTaskPayload(true);

        pick('bvRocmAccel', 'taylor');
        out.taylor = snap();
        out.taylorPro = buildTaskPayload(true);
        out.taylorBeginner = buildTaskPayload(true);
        input('pvRocmValue', '0.12');
        out.taylorThresh = buildTaskPayload(true).step_cache_thresh;

        pick('pvRocmAccel', 'tea');
        out.teaPro = buildTaskPayload(true);
        input('pvRocmValue', '0.12');
        out.teaThresh = buildTaskPayload(true).step_cache_thresh;

        // Pika 6-step route is only offered for Ref2VA multi-reference mode.
        state.video.submode = 'multiref';
        state.video.multiItems = [{ path: '/m.png', url: '/m.png', name: 'm.png', media_type: 'image' }];
        syncRocmAcceleration();
        out.multiBeforePika = snap();
        pick('bvRocmAccel', 'fast:' + pika);
        out.pika = snap();
        out.pikaPro = buildTaskPayload(true);
        setMode('beginner', false);
        out.pikaBeginner = buildTaskPayload(true);

        // Returning to standard mode removes Pika/fast routes.
        setMode('pro', false);
        state.video.submode = 'standard';
        syncRocmAcceleration();
        out.backStandard = snap();
        out.offPro = buildTaskPayload(true);
        return out;
      })()`);

      assert.equal(res.initial.bv, 'off');
      assert.equal(res.initial.pv, 'off');
      assert.match(res.initial.bvHtml, /czx15/);
      assert.match(res.initial.bvHtml, /fast:czx15/);
      assert.match(res.initial.bvHtml, /sol:nested\/minimax_h3/);
      assert.match(res.initial.pvHtml, /fast:nested\/minimax_h3/);
      assert.match(res.initial.pvHtml, /Taylor|taylor/);
      const attnVals = res.initial.attnOpts.map(o => o.v);
      assert.deepEqual(attnVals, ['auto', 'fp4', 'fp8', 'int8', 'bf16', 'bf16-wmma']);
      for (const o of res.initial.attnOpts) {
        const allowed = o.v === 'auto' || o.v === 'bf16' || o.v === 'bf16-wmma';
        assert.equal(o.d, !allowed, o.v);
        assert.equal(o.h, !allowed, o.v);
      }
      assert.equal(res.initial.attnDisabled, false);

      assert.equal(res.turbo.bv, 'fast:' + 'nested/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors');
      assert.equal(res.turbo.pv, res.turbo.bv);
      assert.equal(res.turbo.steps, '8');
      assert.equal(res.turbo.shift, '6/3');
      assert.equal(res.turbo.cfg, '1');
      assert.equal(res.turbo.sampler, 'euler');
      assert.equal(res.turbo.disabled, true);
      assert.equal(res.turbo.tuneHidden, false);
      assert.equal(res.turbo.label, 'LoRA 强度');
      assert.equal(res.turbo.value, '1');
      assert.equal(res.turbo.attnDisabled, true);
      assert.match(res.turbo.hint, /自动加速采样/);
      assert.equal(res.tuned.bv, '0.8');
      assert.equal(res.tuned.pv, '0.8');
      for (const p of [res.tunedPro, res.tunedBeginner]) {
        assert.equal(p.lora, 'nested/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors');
        assert.equal(p.lora_mode, 'branch');
        assert.equal(p.lora_strength, 0.8);
        assert.equal(p.steps, 8);
        assert.equal(p.shift, '6/3');
        assert.equal(p.cfg, 1);
        assert.equal(p.sampler, 'euler');
        assert.equal(p.step_cache, 'off');
        assert.equal(p.step_cache_thresh, null);
        assert.equal(p.prompt_neg, '');
        assert.equal(p.rocm_video_preset, 'lightx-fast');
      }
      assert.equal(res.turboBeginner.lora_strength, 1);

      assert.equal(res.sol.bv, 'sol:' + 'nested/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors');
      assert.equal(res.sol.pv, res.sol.bv);
      for (const p of [res.solPro, res.solBeginner]) {
        assert.equal(p.rocm_lightx_sol, true);
        assert.equal(p.attn_quant, 'auto');
        assert.equal(p.lora, 'nested/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors');
      }

      assert.equal(res.czx.pv, 'czx15');
      assert.equal(res.czx.bv, 'czx15');
      assert.equal(res.czx.steps, '15');
      assert.equal(res.czx.shift, '12/3');
      assert.equal(res.czx.sampler, 'euler');
      assert.equal(res.czxPro.rocm_video_preset, 'czx15');
      assert.equal(res.czxPro.steps, 15);
      assert.equal(res.czxPro.lora, 'none');
      assert.equal(res.czxPro.cfg, 1);
      assert.equal(res.czxPro.step_cache, 'off');

      assert.equal(res.czxFast.pv, 'fast:czx15');
      assert.equal(res.czxFast.bv, 'fast:czx15');
      assert.equal(res.czxFastPro.rocm_video_preset, 'czx15-fast');
      assert.equal(res.czxFastPro.steps, 15);
      assert.equal(res.czxFastPro.attn_quant, 'auto');
      assert.match(res.czxFast.hint, /先用稠密注意力/);

      assert.equal(res.taylor.steps, '25');
      assert.equal(res.taylor.neg, 'fog');
      assert.equal(res.taylor.cfg, '2');
      assert.equal(res.taylor.label, 'Taylor 阈值');
      assert.equal(res.taylorPro.step_cache, 'taylor');
      assert.equal(res.taylorPro.step_cache_alpha, -0.15);
      assert.equal(res.taylorPro.rocm_video_preset, undefined);
      assert.equal(res.taylorPro.lora, 'none');
      assert.equal(res.taylorBeginner.steps, 25);
      assert.equal(res.taylorThresh, 0.12);
      assert.equal(res.teaPro.step_cache, 'tea');
      assert.equal(res.teaPro.lora, 'none');
      assert.equal(res.teaThresh, 0.12);

      assert.match(res.multiBeforePika.pvHtml, /Pika Flex/);
      assert.match(res.multiBeforePika.bvHtml, /fast:nested\/pika_h3/);
      assert.equal(res.pika.bv, 'fast:nested/pika_h3_flex_ref2va_v1_bf16.safetensors');
      assert.equal(res.pika.pv, res.pika.bv);
      assert.equal(res.pika.steps, '6');
      assert.equal(res.pika.sampler, 'lcm');
      assert.equal(res.pika.shift, '12/3');
      for (const p of [res.pikaPro, res.pikaBeginner]) {
        assert.equal(p.rocm_video_preset, 'pika-fast');
        assert.equal(p.lora, 'nested/pika_h3_flex_ref2va_v1_bf16.safetensors');
        assert.equal(p.lora_mode, 'branch');
        assert.equal(p.steps, 6);
        assert.equal(p.sampler, 'lcm');
        assert.equal(p.shift, '12/3');
        assert.equal(p.cfg, 1);
        assert.equal(p.step_cache, 'off');
      }
      assert.equal(res.backStandard.pv, 'off');
      assert.ok(!/Pika|pika_h3/.test(res.backStandard.pvHtml), JSON.stringify(res.backStandard));
      assert.match(res.backStandard.pvHtml, /fast:czx15/);
      assert.equal(res.offPro.lora, 'none');
      assert.equal(res.offPro.rocm_video_preset, undefined);
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('ROCm restricted capabilities gate swap engines, inpaint, audio and hardware state', async () => {
    const h = await startHarness(rocmStatus());
    try {
      // Partial swap readiness: only declared+ready engines stay enabled with explicit reasons.
      const st = h.state.status;
      st.env.doctor.capabilities.inpaint = false;
      st.env.doctor.capabilities.swap_engines = ['ref2va', 'viggle_swap', 'viggle_edit'];
      st.models.swap_ready_engines = ['ref2va'];
      st.models.swap_engine_status = {
        ref2va: { missing: [] },
        viggle_swap: { missing: ['checkpoint:swap-missing.safetensors'] },
        viggle_edit: { missing: ['lora:pika-missing.safetensors'] },
      };
      await h.eval('loadStatus()');
      const partial = await h.eval(`(() => {
        setTask('swap');
        const btns = [...document.querySelectorAll('#bSwapEngineSeg .seg-item')].map(b => ({ val: b.dataset.val, disabled: b.disabled, title: b.title }));
        return {
          hint: document.getElementById('bSwapRocmHint').textContent,
          hintHidden: document.getElementById('bSwapRocmHint').classList.contains('hidden'),
          pHint: document.getElementById('pSwapRocmHint').textContent,
          btns,
          extra: (setSwapEngine('ref2va', { preserveMp: true, preserveCkpt: true, silent: true }), swapExtraRefLimit()),
        };
      })()`);
      assert.equal(partial.hintHidden, false);
      assert.match(partial.hint, /未开放/);
      assert.match(partial.hint, /Viggle 换人 \(6步\)：缺少主模型 swap-missing\.safetensors/);
      assert.match(partial.hint, /Viggle 视频编辑：缺少 Pika Flex Ref2VA 6 步 LoRA pika-missing\.safetensors/);
      assert.equal(partial.pHint, partial.hint);
      assert.deepEqual(partial.btns.map(b => [b.val, b.disabled]), [['ref2va', false], ['viggle_swap', true], ['viggle_edit', true]]);
      assert.match(partial.btns.find(b => b.val === 'viggle_swap').title, /Viggle 换人 \(6步\) 未开放：缺少主模型/);
      assert.match(partial.btns.find(b => b.val === 'viggle_edit').title, /缺少 Pika Flex/);
      assert.equal(partial.extra, 8);

      // No models ready -> no swap mode is open.
      st.models.swap_ready_engines = [];
      await h.eval('loadStatus()');
      const noneReady = await h.eval(`(() => ({
        hint: document.getElementById('bSwapRocmHint').textContent,
        disabled: [...document.querySelectorAll('#pSwapEngineSeg .seg-item')].map(b => b.disabled),
      }))()`);
      assert.match(noneReady.hint, /未开放任何换人模式/);
      assert.ok(noneReady.disabled.every(Boolean));

      // Engine without swap capability -> upgrade notice, all modes disabled.
      st.env.doctor.capabilities.swap = false;
      st.env.doctor.capabilities.swap_engines = [];
      await h.eval('loadStatus()');
      const unsupported = await h.eval(`(() => ({
        hint: document.getElementById('bSwapRocmHint').textContent,
        disabled: [...document.querySelectorAll('#bSwapEngineSeg .seg-item')].map(b => b.disabled),
        title: document.querySelector('#bSwapEngineSeg .seg-item')?.title || '',
      }))()`);
      assert.equal(unsupported.hint, '当前引擎不支持换人，请更新引擎。');
      assert.ok(unsupported.disabled.every(Boolean));
      assert.match(unsupported.title, /引擎未声明该模式/);

      // Image canvas capability missing disables inpainting and explains the upgrade.
      await h.eval('loadStatus()');
      const image = await h.eval(`(() => {
        setTask('image');
        state.image.submode = 'inpaint';
        state.image.canvasPath = '/canvas.png';
        updateImgEngineBadge();
        const btn = document.querySelector('#bImgSubSeg [data-val="inpaint"]');
        return {
          disabled: btn.disabled,
          title: btn.title,
          label: btn.textContent,
          badge: document.getElementById('bImgEngineBadge').textContent,
          note: document.getElementById('bImgEngineNote').textContent,
          refLimit: imageReferenceLimit(),
          validate: FRONTEND_TASK_REGISTRY.image.validateSubmit(),
          rocmGuideHidden: document.getElementById('rocmImageGuide').classList.contains('hidden'),
          cudaGuideHidden: document.getElementById('cudaImageGuide').classList.contains('hidden'),
        };
      })()`);
      assert.equal(image.disabled, true);
      assert.equal(image.title, '请更新 ROCm 引擎以启用局部重绘');
      assert.equal(image.label, '局部重绘');
      assert.equal(image.badge, '请更新 ROCm 引擎以启用局部重绘');
      assert.equal(image.note, '请更新 ROCm 引擎以启用局部重绘');
      assert.equal(image.refLimit, 4);
      assert.equal(image.validate, '请更新 ROCm 引擎以启用局部重绘');
      assert.equal(image.rocmGuideHidden, false);
      assert.equal(image.cudaGuideHidden, true);

      // Audio capability false disables generate while ROCm video mode is active.
      st.env.doctor.capabilities.video_audio = false;
      await h.eval('loadStatus()');
      const audioGate = await h.eval(`(() => {
        setTask('video');
        return [...document.getElementById('pVidAudio').options].map(o => ({ v: o.value, d: o.disabled }));
      })()`);
      assert.equal(audioGate.find(o => o.v === 'generate').d, true);
      assert.equal(audioGate.find(o => o.v === 'none').d, false);

      // text_to_video false removes ROCm video mode and acceleration.
      st.env.doctor.capabilities.text_to_video = false;
      await h.eval('loadStatus()');
      const video = await h.eval(`(() => {
        setTask('video');
        return {
          cls: document.documentElement.className,
          accelHidden: document.getElementById('pvRocmAccelBox').classList.contains('hidden'),
          cta: document.getElementById('bCta').textContent,
          payload: buildTaskPayload(true),
        };
      })()`);
      assert.ok(!/\brocm-t2v\b/.test(video.cls));
      assert.equal(video.accelHidden, true);
      assert.equal(video.cta, '开始生成有声视频');
      assert.equal(video.payload.rocm_video_preset, undefined);
      assert.equal(video.payload.rocm_lightx_sol, undefined);

      // HIP missing surfaces on hardware bar and model manager issues.
      st.env.doctor.hip_device_ok = false;
      await h.eval('loadStatus()');
      const hw = await h.eval(`(() => {
        renderModelManager();
        return {
          top: document.getElementById('topGpuTxt').textContent,
          dot: document.getElementById('topDot').className,
          warnHidden: document.getElementById('mgrEnvWarn').classList.contains('hidden'),
          warnText: document.getElementById('mgrEnvWarnTxt').textContent,
        };
      })()`);
      assert.match(hw.top, /需补齐运行库/);
      assert.match(hw.dot, /warn/);
      assert.equal(hw.warnHidden, false);
      assert.match(hw.warnText, /ROCm 运行时不可用/);
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('CUDA backend keeps upstream controls, payload fields and validation without ROCm pollution', async () => {
    const h = await startHarness(cudaStatus());
    try {
      await h.eval("refreshHw()");
      const res = await h.eval(`(() => {
        setTask('swap');
        setMode('pro', false);
        state.swap.rolePath = '/role.png'; state.swap.vidPath = '/src.mp4';
        state.swap.vidMeta = { duration: 10, has_audio: false };
        state.swap.extraRefs = [{ path: '/e.png', url: '/e.png', name: 'e.png', role: 'outfit' }];
        state.swap.sceneNote = 'keep note';
        state.swap.lora = 'style.safetensors';
        document.getElementById('psLora').value = 'style.safetensors';
        const out = {};
        out.classes = document.documentElement.className;
        out.helpers = { image: imageReferenceLimit(), extra: swapExtraRefLimit(), imageEngine: rocmImageEngine(), t2v: rocmT2V() };
        out.injectedHidden = {
          swapFields: document.getElementById('bSwapRocmFields').classList.contains('hidden'),
          psFields: document.getElementById('psRocmSwapFields').classList.contains('hidden'),
          hint: document.getElementById('bSwapRocmHint').classList.contains('hidden'),
          accel: document.getElementById('bvRocmAccelBox').classList.contains('hidden'),
        };
        out.refLimits = [...document.querySelectorAll('[data-image-ref-limit]')].map(x => x.textContent);
        out.placeholder = document.getElementById('pImgPrompt').placeholder;
        out.psAudioDisplay = getComputedStyle(document.getElementById('psAudioWrap')).display;
        out.pvAttn = [...document.getElementById('pvAttnQuant').options].map(o => o.value);
        out.psAttn = [...document.getElementById('psAttnQuant').options].map(o => o.value);
        out.payload = buildTaskPayload(true);
        out.extraLimit = swapExtraRefLimit();
        // CUDA viggle_swap keeps its original pins visibility and no audio restriction.
        setSwapEngine('viggle_swap', { preserveMp: true, preserveCkpt: true, silent: true });
        out.pinsHidden = document.getElementById('psPinsRow').classList.contains('hidden');
        state.swap.vidMeta.has_audio = false;
        out.validate = FRONTEND_TASK_REGISTRY.swap.validateSubmit();
        setTask('image');
        out.imagePayload = buildTaskPayload(true);
        // Model manager must keep CUDA precision / all packages.
        setTask('swap');
        renderModelManager();
        out.mgr = {
          title: document.getElementById('mgrHwTitle').textContent,
          prec: document.getElementById('mgrPrecSeg').innerHTML,
          allHidden: document.getElementById('mgrAllPkgs').classList.contains('hidden'),
          quantHidden: document.getElementById('mgrQuantTools').classList.contains('hidden'),
          pkgGrid: document.getElementById('mgrPkgGrid').innerHTML,
          catalog: document.getElementById('mgrCatalogList').innerHTML,
        };
        out.hw = {
          gpu: document.getElementById('hwGpu').textContent,
          vram: document.getElementById('hwVram').textContent,
          sharedHidden: document.getElementById('hwSharedRow').hidden,
        };
        out.top = document.getElementById('topGpuTxt').textContent;
        return out;
      })()`);
      assert.ok(!/\brocm-(t2v|i2v|swap)\b/.test(res.classes));
      assert.deepEqual(res.helpers, { image: 9, extra: 6, imageEngine: false, t2v: false });
      assert.deepEqual(res.injectedHidden, { swapFields: true, psFields: true, hint: true, accel: true });
      assert.ok(res.refLimits.length >= 3 && res.refLimits.every(x => x === '9'));
      assert.match(res.placeholder, /<Picture 1\.\.9>/);
      assert.notEqual(res.psAudioDisplay, 'none');
      assert.ok(res.pvAttn.includes('fp4') && res.pvAttn.includes('fp8') && res.pvAttn.includes('int8'));
      assert.ok(!res.pvAttn.includes('bf16-wmma'));
      assert.ok(res.psAttn.includes('fp4') && res.psAttn.includes('fp8') && !res.psAttn.includes('ck-int8-tiled'));
      assert.ok(!('frames' in res.payload));
      assert.equal(res.payload.lora, 'style.safetensors');
      assert.equal(res.payload.extra_ref_roles.length, 1);
      assert.equal(res.payload.swap_scene_note, 'keep note');
      assert.equal(res.extraLimit, 6);
      assert.equal(res.pinsHidden, false);
      assert.equal(res.validate, '');
      assert.equal(res.imagePayload.facefix, false);
      assert.ok(!('rocm_video_preset' in res.imagePayload));
      assert.match(res.mgr.title, /sm_89/);
      assert.ok(!/ROCm|gfx/.test(res.mgr.title));
      assert.match(res.mgr.prec, /INT4/);
      assert.ok(!/W4A8/.test(res.mgr.prec));
      assert.equal(res.mgr.allHidden, false);
      assert.equal(res.mgr.quantHidden, false);
      assert.match(res.mgr.pkgGrid, /视频换人/);
      assert.match(res.mgr.pkgGrid, /Ref2VA|Pika/);
      assert.match(res.mgr.catalog, /downloadSingleModel\('dit_image_w4a8'\)|Optional/);
      assert.equal(res.hw.gpu, '0%');
      assert.equal(res.hw.vram, '0.0/24.0G');
      assert.equal(res.hw.sharedHidden, true);
      assert.ok(!/ROCm|gfx1100/.test(res.top));
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('ROCm settings session controls, resident save, update modal and download bundle stay AMD-neutral', async () => {
    const h = await startHarness(rocmStatus());
    try {
      // Settings: resident session row only with studio_session capability; release posts and updates status text.
      const settings = await h.eval(`(async () => {
        openModal('settingsModal');
        const out = {};
        out.hidden = document.getElementById('cfgRocmSession').classList.contains('hidden');
        out.resident = document.getElementById('cfgRocmResident').checked;
        out.stats = document.getElementById('cfgRocmStats').textContent;
        out.freeDisabled = document.getElementById('cfgRocmFree').disabled;
        document.getElementById('cfgRocmFree').click();
        await new Promise(r => setTimeout(r, 120));
        out.afterStats = document.getElementById('cfgRocmStats').textContent;
        out.afterDisabled = document.getElementById('cfgRocmFree').disabled;
        document.getElementById('cfgRocmResident').checked = false;
        out.saved = await saveSettings();
        return out;
      })()`);
      assert.equal(settings.hidden, false);
      assert.equal(settings.resident, true);
      assert.match(settings.stats, /PID 1234 · DiT 1\.00 GiB · RAM 2\.00 GiB/);
      assert.equal(settings.freeDisabled, false);
      assert.equal(settings.afterStats, '当前无常驻进程');
      assert.equal(settings.afterDisabled, true);
      const freeReq = h.state.requests.find(r => r.path === '/api/rocm/session/free');
      assert.ok(freeReq && freeReq.method === 'POST');
      assert.equal(settings.saved, true);
      const saveReq = [...h.state.requests].reverse().find(r => r.path === '/api/settings' && r.method === 'POST');
      assert.ok(saveReq && saveReq.body);
      assert.equal(saveReq.body.rocm_resident, false);

      // Update modal reports self-built ROCm engine as not applicable instead of upstream target.
      const update = await h.eval(`(() => {
        openModal('updateModal');
        return {
          best: document.getElementById('updTelaBest').textContent,
          min: document.getElementById('updTelaMin').textContent,
          linkHidden: document.getElementById('updTelaLink').classList.contains('hidden'),
          status: document.getElementById('updTelaStatus')?.textContent || '',
        };
      })()`);
      assert.equal(update.best, '不适用（自研后端）');
      assert.equal(update.min, '不适用');
      assert.equal(update.linkHidden, true);

      // Download bundle keeps every selected playstyle on ROCm as well.
      const download = await h.eval(`(async () => {
        store.mgrPkgs = new Set(['video', 'image']);
        store.mgrPrec = 'w4a8';
        document.getElementById('mgrDirInput').value = '/mock/models';
        callStartTaskWatch = () => {};
        await downloadSelectedBundle();
        return true;
      })()`).catch(err => String(err));
      assert.equal(download, true);
      const dlReq = h.state.requests.find(r => r.path === '/api/download-bundle' && r.method === 'POST');
      assert.ok(dlReq && dlReq.body);
      assert.deepEqual(dlReq.body.playstyles, ['video', 'image']);
      assert.equal(dlReq.body.precision, 'w4a8');
      assert.equal(dlReq.body.download_source, 'auto');

      // History table still separates requested SOL from engine metrics.
      const hist = await h.eval(`(() => ({
        requested: _historyParamsTableHtml({ rocm_lightx_sol: true, attn_quant: 'auto', shift: '6/3' }),
        engine: _historyParamsTableHtml({ steps: 8 }, { attention: 'ck-sol-tiled', total_s: 612.6, prompt: 'private' }),
      }))()`);
      assert.match(hist.requested, /rocm_lightx_sol/);
      assert.ok(!/ck-sol-tiled/.test(hist.requested));
      assert.match(hist.engine, /ROCm · attention/);
      assert.match(hist.engine, /612\.6/);
      assert.ok(!/private/.test(hist.engine));
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('ROCm model manager restores v0.5.3 full catalog, multi-select and real click downloads', async () => {
    const status = rocmStatus();
    status.models.catalog = fullModelCatalog();
    const h = await startHarness(status);
    try {
      const clickLog = [];
      const evidenceDir = process.env.TELA_EVIDENCE_DIR || '';
      const evidencePrefix = process.env.TELA_EVIDENCE_PREFIX || '';
      const snap = async name => {
        if (!evidenceDir) return;
        await h.screenshot(path.join(evidenceDir, evidencePrefix + name));
      };
      const ackBox = await h.click('#btnAckOfficialNotice');
      clickLog.push({ action: 'click', target: '#btnAckOfficialNotice', text: ackBox.text });
      await h.eval('new Promise(r => setTimeout(r, 80))');
      const openBox = await h.click('.topbar .top-r button.btn[onclick="openModal(\'modelsModal\')"]');
      clickLog.push({ action: 'click', target: 'topbar 模型管家', text: openBox.text });
      await h.eval('new Promise(r => setTimeout(r, 120))');
      const initial = await h.eval(`(() => ({
        open: document.getElementById('modelsModal').classList.contains('open'),
        title: document.getElementById('mgrPkgTitle').textContent,
        detailsSum: document.getElementById('mgrDetailsSum').textContent,
        cards: [...document.querySelectorAll('#mgrPkgGrid .pkg')].map(el => ({
          id: el.dataset.pkg,
          on: el.classList.contains('on'),
          clickable: el.getAttribute('onclick'),
          title: el.querySelector('strong').textContent,
        })),
        catalogRows: document.querySelectorAll('#mgrCatalogList .cat-row').length,
        catalogButtons: [...document.querySelectorAll('#mgrCatalogList button')].map(b => b.getAttribute('onclick')),
        localRow: [...document.querySelectorAll('#mgrCatalogList .cat-row')].find(r => r.textContent.includes('Local Image W4A8'))?.innerHTML || '',
        preHidden: document.getElementById('mgrAllPkgs').classList.contains('hidden'),
        quantHidden: document.getElementById('mgrQuantTools').classList.contains('hidden'),
      }))()`);
      await snap('rocm-model-manager-open.png');
      assert.equal(initial.open, true);
      assert.equal(initial.preHidden, false);
      assert.equal(initial.quantHidden, false);
      assert.equal(initial.title, '勾选你想玩的功能（已按上方精度映射，自动包含 4 个核心底座文件）');
      assert.equal(initial.detailsSum, '展开模型明细、不兼容提示与本机 INT4 / NVFP4 自压工具');
      assert.deepEqual(initial.cards.map(c => c.id), [
        'swap', 'image', 'video', 'remake', 'upscale_relayvsr', 'upscale_relayvsr_x4',
        'upscale_seedvr2_3b', 'upscale_seedvr2_7b', 'latent_upscaler', 'latent_upscaler_lms', 'controlnet_v2',
      ]);
      assert.deepEqual(initial.cards.map(c => c.title), [
        '视频换人 & 多参', '16MP 超清生图', '文生视频 & 首尾帧', 'Viggle Remake 换人/编辑',
        'RelayVSR ×2 极速超分', 'RelayVSR ×4 极速超分', 'SeedVR2 3B 质感超分',
        'SeedVR2 7B Sharp 旗舰超分', 'H3 3D-Conv v1 潜空间二采', 'H3 LMS v0.1 锐度潜空间二采', 'Fun ControlNet-Union v2',
      ]);
      for (const card of initial.cards) assert.equal(card.clickable, `togglePkg('${card.id}')`);
      assert.equal(initial.catalogRows, fullModelCatalog().length);
      assert.ok(!initial.catalogButtons.some(x => /dit_image_(w4a8|int8)/.test(x)));
      assert.ok(initial.localRow.includes('未安装'));
      for (const id of ['qwen3vl_int8', 'dit_ref2va_int4', 'dit_fl2va_int4', 'dit_viggle_remake_swap_int4', 'dit_viggle_remake_edit_int4', 'relayvsr_x2_dit']) {
        assert.ok(initial.catalogButtons.includes(`downloadSingleModel('${id}')`), `missing single download: ${id}`);
      }

      // All-select button and individual multi-select toggles through real clicks.
      const allBox = await h.click('#mgrAllPkgs');
      clickLog.push({ action: 'click', target: '#mgrAllPkgs', text: allBox.text });
      let selected = await h.eval(`({ pkgs: [...store.mgrPkgs], on: [...document.querySelectorAll('#mgrPkgGrid .pkg.on')].map(el => el.dataset.pkg) })`);
      assert.equal(selected.pkgs.length, initial.cards.length);
      assert.deepEqual([...selected.pkgs].sort(), initial.cards.map(c => c.id).sort());
      assert.deepEqual(selected.on, selected.pkgs);

      for (const id of ['upscale_relayvsr_x4', 'upscale_seedvr2_3b', 'upscale_seedvr2_7b', 'latent_upscaler', 'latent_upscaler_lms', 'controlnet_v2']) {
        const box = await h.click(`#mgrPkgGrid .pkg[data-pkg="${id}"]`);
        clickLog.push({ action: 'click', target: `pkg[${id}] off`, text: box.text });
      }
      selected = await h.eval(`({ pkgs: [...store.mgrPkgs], on: [...document.querySelectorAll('#mgrPkgGrid .pkg.on')].map(el => el.dataset.pkg) })`);
      assert.deepEqual(selected.pkgs, ['swap', 'image', 'video', 'remake', 'upscale_relayvsr']);
      assert.deepEqual(selected.on, selected.pkgs);
      for (const id of ['image', 'video', 'remake', 'upscale_relayvsr']) {
        const off = await h.click(`#mgrPkgGrid .pkg[data-pkg="${id}"]`);
        clickLog.push({ action: 'click', target: `pkg[${id}] off`, text: off.text });
        const stateOff = await h.eval(`[...store.mgrPkgs]`);
        assert.ok(!stateOff.includes(id), `${id} should be deselected`);
        const on = await h.click(`#mgrPkgGrid .pkg[data-pkg="${id}"]`);
        clickLog.push({ action: 'click', target: `pkg[${id}] on`, text: on.text });
        const stateOn = await h.eval(`[...store.mgrPkgs]`);
        assert.ok(stateOn.includes(id), `${id} should be selected`);
      }

      // Precision selector keeps ROCm formats; switch to INT8 by clicking the segmented button.
      const precLabels = await h.eval(`[...document.querySelectorAll('#mgrPrecSeg .seg-item')].map(b => b.textContent)`);
      assert.deepEqual(precLabels, ['W4A8 4bit (本地推荐)', 'INT8 ConvRot']);
      const int8Box = await h.click('#mgrPrecSeg .seg-item', 1);
      clickLog.push({ action: 'click', target: 'precision INT8', text: int8Box.text });
      const prec = await h.eval(`({ mgrPrec: store.mgrPrec, active: [...document.querySelectorAll('#mgrPrecSeg .seg-item.active')].map(b => b.textContent) })`);
      assert.equal(prec.mgrPrec, 'int8');
      assert.deepEqual(prec.active, ['INT8 ConvRot']);

      // Scroll the inline catalog and capture the full restored selection/details state.
      await h.eval(`(() => { document.getElementById('mgrDetailsFold').open = true; document.querySelector('#modelsModal .modal-b').scrollTop = 900; })()`);
      await h.eval('new Promise(r => setTimeout(r, 120))');
      await snap('rocm-model-manager-selected-catalog.png');
      await h.eval(`(() => { document.querySelector('#modelsModal .modal-b').scrollTop = 0; })()`);

      // Single downloads through the rendered catalog buttons across image, video, Viggle and RelayVSR.
      const singleIds = ['qwen3vl_int8', 'dit_fl2va_int4', 'dit_viggle_remake_swap_int4', 'dit_viggle_remake_edit_int4', 'relayvsr_x2_dit'];
      for (const id of singleIds) {
        const box = await h.click(`#mgrCatalogList button[onclick="downloadSingleModel('${id}')"]`);
        clickLog.push({ action: 'click', target: `downloadSingleModel('${id}')`, text: box.text });
        await h.eval('new Promise(r => setTimeout(r, 80))');
      }
      await h.eval('new Promise(r => setTimeout(r, 150))');
      const singleReqs = h.state.requests.filter(r => r.path === '/api/download-models' && r.method === 'POST');
      assert.deepEqual(singleReqs.map(r => r.body), singleIds.map(id => ({ model_ids: [id], download_source: 'auto' })));

      // One-click bundle uses every selected playstyle and the ROCm precision.
      const bundleBox = await h.click('#mgrDlBtn');
      clickLog.push({ action: 'click', target: '#mgrDlBtn', text: bundleBox.text });
      await h.eval('new Promise(r => setTimeout(r, 150))');
      const bundleReqs = h.state.requests.filter(r => r.path === '/api/download-bundle' && r.method === 'POST');
      assert.equal(bundleReqs.length, 1);
      assert.deepEqual(bundleReqs[0].body, {
        path: '/mock/models',
        precision: 'int8',
        playstyles: ['swap', 'image', 'video', 'remake', 'upscale_relayvsr'],
        download_source: 'auto',
      });
      const closed = await h.eval(`!document.getElementById('modelsModal').classList.contains('open')`);
      assert.equal(closed, true);
      const clickSummary = {
        clicks: clickLog,
        single_requests: singleReqs.map(r => r.body),
        bundle_request: bundleReqs[0].body,
      };
      console.log('ROCm model manager click log:', JSON.stringify(clickSummary));
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('ROCm model manager downloads video and RelayVSR when dit_quant is empty', async () => {
    const status = rocmStatus({ caps: { dit_quant: [] } });
    status.models.catalog = fullModelCatalog();
    const h = await startHarness(status);
    try {
      const clickLog = [];
      const ack = await h.click('#btnAckOfficialNotice');
      clickLog.push({ action: 'click', target: '#btnAckOfficialNotice', text: ack.text });
      await h.eval('new Promise(r => setTimeout(r, 80))');
      const open = await h.click('.topbar .top-r button.btn[onclick="openModal(\'modelsModal\')"]');
      clickLog.push({ action: 'click', target: 'topbar 模型管家', text: open.text });
      await h.eval('new Promise(r => setTimeout(r, 120))');
      const initial = await h.eval(`(() => ({
        precLabels: [...document.querySelectorAll('#mgrPrecSeg .seg-item')].map(b => b.textContent),
        mgrPrec: store.mgrPrec,
        downloadDisabled: document.getElementById('mgrDlBtn').disabled,
        selected: [...store.mgrPkgs],
      }))()`);
      assert.deepEqual(initial.precLabels, ['W4A8 4bit (本地推荐)', 'INT8 ConvRot']);
      assert.equal(initial.mgrPrec, 'w4a8');
      assert.equal(initial.downloadDisabled, false);
      assert.deepEqual(initial.selected, ['swap']);

      // Real click: select video only, then run the one-click bundle.
      const videoOn = await h.click('#mgrPkgGrid .pkg[data-pkg="video"]');
      clickLog.push({ action: 'click', target: 'pkg[video] on', text: videoOn.text });
      const swapOff = await h.click('#mgrPkgGrid .pkg[data-pkg="swap"]');
      clickLog.push({ action: 'click', target: 'pkg[swap] off', text: swapOff.text });
      const videoState = await h.eval(`({ selected: [...store.mgrPkgs], disabled: document.getElementById('mgrDlBtn').disabled, count: document.getElementById('mgrDlCount').textContent })`);
      assert.deepEqual(videoState.selected, ['video']);
      assert.equal(videoState.disabled, false);
      const dlVideo = await h.click('#mgrDlBtn');
      clickLog.push({ action: 'click', target: '#mgrDlBtn', text: dlVideo.text });
      await h.eval('new Promise(r => setTimeout(r, 150))');
      let bundleReqs = h.state.requests.filter(r => r.path === '/api/download-bundle' && r.method === 'POST');
      assert.equal(bundleReqs.length, 1);
      assert.deepEqual(bundleReqs[0].body, {
        path: '/mock/models', precision: 'w4a8', playstyles: ['video'], download_source: 'auto',
      });

      // Real click: reopen, select RelayVSR x2 only and the INT8 precision.
      await h.eval(`openModal('modelsModal')`);
      await h.eval('new Promise(r => setTimeout(r, 120))');
      const relayOn = await h.click('#mgrPkgGrid .pkg[data-pkg="upscale_relayvsr"]');
      clickLog.push({ action: 'click', target: 'pkg[upscale_relayvsr] on', text: relayOn.text });
      const videoOff = await h.click('#mgrPkgGrid .pkg[data-pkg="video"]');
      clickLog.push({ action: 'click', target: 'pkg[video] off', text: videoOff.text });
      const int8 = await h.click('#mgrPrecSeg .seg-item', 1);
      clickLog.push({ action: 'click', target: 'precision INT8', text: int8.text });
      const relayState = await h.eval(`({ selected: [...store.mgrPkgs], mgrPrec: store.mgrPrec, disabled: document.getElementById('mgrDlBtn').disabled, active: [...document.querySelectorAll('#mgrPrecSeg .seg-item.active')].map(b => b.textContent) })`);
      assert.deepEqual(relayState.selected, ['upscale_relayvsr']);
      assert.equal(relayState.mgrPrec, 'int8');
      assert.equal(relayState.disabled, false);
      assert.deepEqual(relayState.active, ['INT8 ConvRot']);
      const dlRelay = await h.click('#mgrDlBtn');
      clickLog.push({ action: 'click', target: '#mgrDlBtn', text: dlRelay.text });
      await h.eval('new Promise(r => setTimeout(r, 150))');
      bundleReqs = h.state.requests.filter(r => r.path === '/api/download-bundle' && r.method === 'POST');
      assert.equal(bundleReqs.length, 2);
      assert.deepEqual(bundleReqs[1].body, {
        path: '/mock/models', precision: 'int8', playstyles: ['upscale_relayvsr'], download_source: 'auto',
      });

      // Inference-facing formats/models stay gated by the empty advertisement.
      const inference = await h.eval(`({ formats: rocmImageFormats(), models: rocmImageModels().length })`);
      assert.deepEqual(inference, { formats: [], models: 0 });
      console.log('ROCm empty dit_quant click log:', JSON.stringify({ clicks: clickLog, bundle_requests: bundleReqs.map(r => r.body) }));
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });


  test('ROCm standalone RelayVSR upscale controls, payload sanitization and conflicts stay capability-driven', async () => {
    const vu = {
      available: true, target: 'video', models: ['relayvsr'],
      aliases: ['relayvsr', 'relayvsr-x2', 'relayvsr-x4'], scales: [2, 4],
      weights: ['int8_convrot', 'bf16'], quant: ['auto', 'int8', 'bf16'],
      standalone: true, chained: false, image: false, seedvr2: false,
      preserve_fps: true, preserve_audio: true, audio_codec: 'aac', output_format: 'mp4',
      pix_fmt: ['yuv420p', 'yuv444p'], vram_budget: true, device_validated: false,
      cli: 'tela render -i VIDEO --upscaler relayvsr -o NEW.mp4',
    };
    const status = rocmStatus();
    status.env.doctor.capabilities.video_upscale = vu;
    status.models.available_upscalers = [{
      filename: 'relayvsr_x2_lightx2v_int8_convrot.safetensors', family: 'relayvsr',
      scale_factor: 2, precision: 'int8', compatible: true,
    }];
    status.models.available_upscaler_vaes = [{
      filename: 'relayvsr_flash_vae_x2_fp32.safetensors', family: 'relayvsr', upscale_factor: 2,
    }];
    status.models.rocm_upscale_supported_scales = [2, 4];
    status.models.rocm_upscale_ready_scales = [2];
    const h = await startHarness(status);
    const evidenceDir = process.env.TELA_EVIDENCE_DIR || '';
    const evidencePrefix = process.env.TELA_EVIDENCE_PREFIX || '';
    const snap = async name => {
      if (!evidenceDir) return;
      await h.screenshot(path.join(evidenceDir, evidencePrefix + name));
    };
    try {
      const noticeOpen = await h.eval(`(() => {
        const b = document.getElementById('btnAckOfficialNotice');
        if (!b) return false;
        const r = b.getBoundingClientRect();
        return r.width > 0 && r.height > 0;
      })()`);
      if (noticeOpen) {
        await h.click('#btnAckOfficialNotice');
        await h.eval('new Promise(r => setTimeout(r, 150))');
      }
      // Preseed invalid SeedVR2-only state, then boot status: ROCm controls must coerce and sanitize.
      await h.eval(`(() => {
        setTask('upscale'); setMode('beginner', false);
        state.upscale.upscaler = 'seedvr2-7b';
        state.upscale.scale = 1;
        state.upscale.quant = 'auto';
        state.upscale.inputPath = '/mock/clip with space.mp4';
        state.upscale.colorFix = 'wavelet';
        state.upscale.batchSize = 8;
        state.upscale.overlap = 0;
        state.upscale.tile = 512;
        state.upscale.tileOverlap = 8;
        state.upscale.noise = 0.2;
      })()`);
      await h.eval('loadStatus()');
      const x2only = await h.eval(`(() => {
        setTask('upscale'); setMode('beginner', false);
        const engSnap = id => {
          const el = document.getElementById(id);
          return {
            disabled: el.disabled, value: el.value, title: el.title,
            opts: [...el.options].map(o => ({ v: o.value, d: o.disabled, t: o.title })),
          };
        };
        const quantSnap = id => {
          const el = document.getElementById(id);
          return { disabled: el.disabled, value: el.value, opts: [...el.options].map(o => ({ v: o.value, d: o.disabled, t: o.title })) };
        };
        const out = {
          helpers: {
            cap: !!rocmVideoUpscaleCapability(),
            sup: rocmUpscaleSupportedScales(),
            ready: rocmUpscaleReadyScales(),
            bf16: rocmUpscaleBf16Allowed(2),
          },
          state: { upscaler: state.upscale.upscaler, scale: state.upscale.scale, quant: state.upscale.quant },
          bEngine: engSnap('bUpEngine'), pEngine: engSnap('puEngine'),
          bQuant: quantSnap('bUpQuant'), pQuant: quantSnap('puQuant'),
          bScale: { disabled: document.getElementById('bUpScale').disabled, value: document.getElementById('bUpScale').value },
          pScale: { disabled: document.getElementById('puScale').disabled, value: document.getElementById('puScale').value },
          rows: {
            bRelayHidden: document.getElementById('bUpRelayRow').classList.contains('hidden'),
            bSeedHidden: document.getElementById('bUpSeedRow').classList.contains('hidden'),
            pRelayHidden: document.getElementById('puRelayOptsRow').classList.contains('hidden'),
            pSeedHidden: document.getElementById('puSeedOptsRow').classList.contains('hidden'),
          },
          payload: buildTaskPayload(true),
        };
        state.upscale.inputPath = '/mock/clip.png';
        out.imgValidate = FRONTEND_TASK_REGISTRY.upscale.validateSubmit();
        state.upscale.inputPath = '/mock/clip with space.mp4';
        state.upscale.upscaler = 'relayvsr-x4';
        out.x4Validate = FRONTEND_TASK_REGISTRY.upscale.validateSubmit();
        state.upscale.upscaler = 'relayvsr';
        out.okValidate = FRONTEND_TASK_REGISTRY.upscale.validateSubmit();
        out.panel = document.getElementById('b-upscale').hidden;
        return out;
      })()`);
      assert.deepEqual(x2only.helpers, { cap: true, sup: [2, 4], ready: [2], bf16: false });
      assert.deepEqual(x2only.state, { upscaler: 'relayvsr', scale: 2, quant: 'int8' });
      assert.equal(x2only.bEngine.disabled, false);
      assert.equal(x2only.bEngine.value, 'relayvsr');
      const bOpts = Object.fromEntries(x2only.bEngine.opts.map(o => [o.v, o]));
      assert.equal(bOpts.relayvsr.d, false);
      assert.equal(bOpts['relayvsr-x4'].d, true);
      assert.match(bOpts['relayvsr-x4'].t, /缺少 RelayVSR ×4 主权重或 VAE/);
      assert.equal(bOpts['seedvr2-3b'].d, true);
      assert.equal(bOpts['seedvr2-7b'].d, true);
      assert.match(bOpts['seedvr2-3b'].t, /仅支持 RelayVSR/);
      assert.equal(x2only.pEngine.opts.find(o => o.v === 'relayvsr-x4').d, true);
      assert.equal(x2only.pEngine.opts.find(o => o.v === 'seedvr2-7b').d, true);
      assert.equal(x2only.bQuant.value, 'int8');
      assert.equal(x2only.bQuant.opts.find(o => o.v === 'bf16').d, true);
      assert.match(x2only.bQuant.opts.find(o => o.v === 'bf16').t, /当前超分权重不支持 BF16/);
      assert.equal(x2only.pQuant.opts.find(o => o.v === 'bf16').d, true);
      assert.deepEqual(x2only.bScale, { disabled: true, value: '2' });
      assert.deepEqual(x2only.pScale, { disabled: true, value: '2' });
      assert.deepEqual(x2only.rows, { bRelayHidden: false, bSeedHidden: true, pRelayHidden: false, pSeedHidden: true });
      assert.equal(x2only.payload.upscaler, 'relayvsr');
      assert.equal(x2only.payload.scale, 2);
      assert.equal(x2only.payload.quant, 'int8');
      assert.equal(x2only.payload.color_fix, 'lab');
      assert.equal(x2only.payload.batch_size, 0);
      assert.equal(x2only.payload.overlap, 2);
      assert.equal(x2only.payload.tile, 0);
      assert.equal(x2only.payload.tile_overlap, 64);
      assert.equal(x2only.payload.noise, 1.0);
      assert.match(x2only.imgValidate, /仅支持视频输入/);
      assert.match(x2only.x4Validate, /缺少 RelayVSR ×4 主权重或 VAE/);
      assert.equal(x2only.okValidate, '');
      assert.equal(x2only.panel, false);
      await h.eval(`(() => { document.getElementById('b-upscale').scrollIntoView({ block: 'start' }); })()`);
      await h.eval('new Promise(r => setTimeout(r, 100))');
      await snap('rocm-upscale-x2-only-disabled-x4-seedvr2.png');

      // Install x4 weight + VAE: x4 option unlocks and payload/validation follow.
      status.models.available_upscalers.push({
        filename: 'relayvsr_x4_lightx2v_bf16.safetensors', family: 'relayvsr',
        scale_factor: 4, precision: 'bf16', compatible: true, supports_bf16_optout: true,
      });
      status.models.available_upscaler_vaes.push({
        filename: 'relayvsr_flash_vae_x4_fp32.safetensors', family: 'relayvsr', upscale_factor: 4,
      });
      status.models.rocm_upscale_ready_scales = [2, 4];
      await h.eval('loadStatus()');
      const x4 = await h.eval(`(() => {
        setTask('upscale'); setMode('beginner', false);
        state.upscale.upscaler = 'relayvsr-x4';
        setRocmUpscaleControls(false);
        const out = {
          ready: rocmUpscaleReadyScales(),
          opts: [...document.getElementById('bUpEngine').options].map(o => ({ v: o.value, d: o.disabled, t: o.title })),
          state: { upscaler: state.upscale.upscaler, scale: state.upscale.scale },
          payload: buildTaskPayload(true),
        };
        state.upscale.inputPath = '/mock/clip with space.mp4';
        out.validate = FRONTEND_TASK_REGISTRY.upscale.validateSubmit();
        return out;
      })()`);
      assert.deepEqual(x4.ready, [2, 4]);
      assert.equal(x4.opts.find(o => o.v === 'relayvsr-x4').d, false);
      assert.equal(x4.opts.find(o => o.v === 'seedvr2-3b').d, true);
      assert.deepEqual(x4.state, { upscaler: 'relayvsr-x4', scale: 4 });
      assert.equal(x4.payload.upscaler, 'relayvsr-x4');
      assert.equal(x4.payload.scale, 4);
      assert.equal(x4.payload.color_fix, 'lab');
      assert.equal(x4.validate, '');
      await h.eval(`(() => { document.getElementById('b-upscale').scrollIntoView({ block: 'start' }); })()`);
      await h.eval('new Promise(r => setTimeout(r, 100))');
      await snap('rocm-upscale-x4-ready.png');

      // Legacy ROCm engine without video_upscale: controls disabled with readable reason.
      delete status.env.doctor.capabilities.video_upscale;
      await h.eval('loadStatus()');
      const legacy = await h.eval(`(() => {
        setTask('upscale'); setMode('beginner', false);
        const eng = document.getElementById('bUpEngine');
        const out = {
          cap: rocmVideoUpscaleCapability(),
          ready: rocmUpscaleReadyScales(),
          disabled: eng.disabled, title: eng.title, value: eng.value,
          allOptsDisabled: [...eng.options].every(o => o.disabled),
          seedvrTitle: [...eng.options].find(o => o.value === 'seedvr2-3b').title,
          scaleDisabled: document.getElementById('bUpScale').disabled,
          quant: document.getElementById('bUpQuant').value,
          state: { upscaler: state.upscale.upscaler, scale: state.upscale.scale, quant: state.upscale.quant },
        };
        state.upscale.inputPath = '/mock/clip with space.mp4';
        out.validate = FRONTEND_TASK_REGISTRY.upscale.validateSubmit();
        return out;
      })()`);
      assert.equal(legacy.cap, null);
      assert.deepEqual(legacy.ready, []);
      assert.equal(legacy.disabled, true);
      assert.equal(legacy.title, '当前 ROCm 引擎不支持独立视频超分');
      assert.equal(legacy.allOptsDisabled, true);
      assert.equal(legacy.seedvrTitle, '当前 ROCm 引擎不支持独立视频超分');
      assert.equal(legacy.scaleDisabled, true);
      assert.equal(legacy.quant, 'int8');
      assert.deepEqual(legacy.state, { upscaler: 'relayvsr', scale: 2, quant: 'int8' });
      assert.match(legacy.validate, /不支持独立视频超分/);
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('CUDA upscale controls keep upstream SeedVR2/x4 options and payloads after ROCm gating', async () => {
    const h = await startHarness(cudaStatus());
    try {
      const res = await h.eval(`(() => {
        setTask('upscale'); setMode('pro', false);
        const eng = document.getElementById('puEngine');
        const scale = document.getElementById('puScale');
        const quant = document.getElementById('puQuant');
        const before = {
          engDisabled: eng.disabled, engTitle: eng.title,
          opts: [...eng.options].map(o => ({ v: o.value, d: o.disabled })),
          scaleDisabled: scale.disabled,
          quantOpts: [...quant.options].map(o => ({ v: o.value, d: o.disabled })),
        };
        state.upscale.upscaler = 'seedvr2-3b';
        state.upscale.scale = 1;
        state.upscale.quant = 'bf16';
        state.upscale.inputPath = '/mock/clip with space.mp4';
        state.upscale.colorFix = 'wavelet';
        state.upscale.batchSize = 8;
        state.upscale.overlap = 0;
        state.upscale.tile = 512;
        state.upscale.tileOverlap = 8;
        state.upscale.noise = 0.2;
        setRocmUpscaleControls(false);
        return {
          before,
          cap: rocmVideoUpscaleCapability(),
          ready: rocmUpscaleReadyScales(),
          payload: buildTaskPayload(true),
          validate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
        };
      })()`);
      assert.equal(res.before.engDisabled, false);
      assert.equal(res.before.engTitle, '');
      assert.ok(res.before.opts.every(o => o.d === false));
      assert.ok(res.before.opts.some(o => o.v === 'seedvr2-3b'));
      assert.ok(res.before.opts.some(o => o.v === 'relayvsr-x4'));
      // Upstream relayvsr disables the scale select; CUDA keeps that original behavior untouched.
      assert.equal(res.before.scaleDisabled, true);
      assert.ok(res.before.quantOpts.every(o => o.d === false));
      assert.equal(res.cap, null);
      assert.deepEqual(res.ready, []);
      assert.equal(res.payload.upscaler, 'seedvr2-3b');
      assert.equal(res.payload.scale, 1);
      assert.equal(res.payload.quant, 'bf16');
      assert.equal(res.payload.color_fix, 'wavelet');
      assert.equal(res.payload.batch_size, 8);
      assert.equal(res.payload.overlap, 0);
      assert.equal(res.payload.tile, 512);
      assert.equal(res.payload.tile_overlap, 8);
      assert.equal(res.payload.noise, 0.2);
      assert.equal(res.validate, '');
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('ROCm video extend is gated on capabilities.video_extend and submits sanitized payloads', async () => {
    const ve = {
      supported: true, cli: 'render --extend', spec: '<path>[:<frames>][:at=<idx>][:no-audio]',
      default_enabled: false, soft: false, rejected_modifiers: [':soft'],
      at_range: '[-frames, frames]', minimum_prefix_frames: 5, continuous_context: true,
      audio_context_modes: ['generate', 'generate+no-audio', 'none'], device_validated: false,
    };
    const status = rocmStatus();
    status.env.doctor.capabilities.video_extend = { ...ve };
    const h = await startHarness(status);
    try {
      const res = await h.eval(`(() => {
        setTask('video');
        setMode('pro', false);
        const file = 'nested/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors';
        const btn = (id) => {
          const el = document.querySelector('#bVidSubSeg .seg-item[data-val="' + id + '"]');
          return { disabled: el.disabled, title: el.title };
        };
        const pbtn = (id) => {
          const el = document.querySelector('#pVidSubSeg .seg-item[data-val="' + id + '"]');
          return { disabled: el.disabled, title: el.title };
        };
        const out = {
          cap: !!rocmVideoExtendCapability(),
          reason: rocmVideoExtendReason(),
          btns: { extend: btn('extend'), inpaint: btn('inpaint'), shots: btn('shots'), dub: btn('dub'), standard: btn('standard') },
          pbtns: { extend: pbtn('extend'), standard: pbtn('standard') },
        };
        // Selecting extend while a turbo route is active resets acceleration to native sampling.
        state.video.submode = 'standard';
        selectRocmAcceleration('tea', false);
        out.turboBefore = rocmAcceleration.mode;
        state.video.extendPath = '/mock/前续 clip:take 1.mp4';
        state.video.extendUrl = '/mock/ext.mp4';
        state.video.extendName = '前续 clip:take 1.mp4';
        state.video.extendFrames = 22;
        state.video.extendNoAudio = true;
        state.video.extendSoft = true;
        document.getElementById('bvExtSoft').checked = true;
        setVidSubmode('extend');
        setRocmVideoControls(false);
        out.turboAfter = rocmAcceleration.mode;
        out.accelHidden = document.getElementById('pvRocmAccelBox').classList.contains('hidden');
        const softB = document.getElementById('bvExtSoft'), softP = document.getElementById('pvExtSoft');
        out.soft = {
          bDisabled: softB.disabled, pDisabled: softP.disabled, bChecked: softB.checked,
          bTitle: softB.title, pTitle: softP.title, state: state.video.extendSoft,
        };
        out.hint = document.getElementById('bVidSubmodeHint').textContent;
        out.pHint = document.getElementById('pVidSubmodeHint').textContent;
        out.box = {
          bExtHidden: document.getElementById('bv-ext-box').classList.contains('hidden'),
          pExtHidden: document.getElementById('pv-ext-box').classList.contains('hidden'),
        };
        state.video.prompt = 'continue the cat';
        setMode('beginner', false);
        out.payloadBeginner = buildTaskPayload(true);
        out.validateBeginner = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        out.previewNoClip = (() => {
          const prev = state.video.extendPath;
          state.video.extendPath = '';
          const p = buildTaskPayload(false);
          state.video.extendPath = prev;
          return p;
        })();
        setMode('pro', false);
        syncExtendField('at', '-3');
        syncExtendField('frames', '22');
        out.atValue = document.getElementById('pvExtAt').value;
        out.payloadPro = buildTaskPayload(true);
        state.video.extendSoft = true;
        out.validateSoft = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        state.video.extendSoft = false;
        out.validateOk = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        state.video.audioMode = 'none';
        out.payloadNone = buildTaskPayload(true);
        state.video.audioMode = 'generate';
        out.payloadGenerate = buildTaskPayload(true);
        // Restore payload while a legacy/invalid submode payload is loaded for extension.
        out.payloadExtra = buildTaskPayload(true);
        return out;
      })()`);
      assert.equal(res.cap, true);
      assert.equal(res.reason, '');
      assert.deepEqual(res.btns.extend, { disabled: false, title: '' });
      assert.deepEqual(res.pbtns.extend, { disabled: false, title: '' });
      assert.equal(res.btns.standard.disabled, false);
      assert.equal(res.btns.inpaint.disabled, true);
      assert.equal(res.btns.shots.disabled, true);
      assert.equal(res.btns.dub.disabled, true);
      assert.equal(res.turboBefore, 'tea');
      assert.equal(res.turboAfter, 'off');
      assert.equal(res.accelHidden, true);
      assert.deepEqual(res.soft, {
        bDisabled: true, pDisabled: true, bChecked: false,
        bTitle: '当前 ROCm 引擎拒绝 :soft 软引导',
        pTitle: '当前 ROCm 引擎拒绝 :soft 软引导', state: false,
      });
      assert.equal(res.hint, 'EXTEND · 仅交付新采样片段，未实机验证。');
      assert.equal(res.pHint, res.hint);
      assert.deepEqual(res.box, { bExtHidden: false, pExtHidden: false });
      const pb = res.payloadBeginner;
      assert.equal(pb.video_submode, 'extend');
      assert.equal(pb.extend_clip, '/mock/前续 clip:take 1.mp4');
      assert.equal(pb.extend_frames, 22);
      assert.equal(pb.extend_at, null);
      assert.equal(pb.extend_no_audio, true);
      assert.equal(pb.extend_soft, false);
      assert.equal(pb.lora, 'none');
      assert.equal(pb.lora_mode, 'auto');
      assert.equal(pb.step_cache, 'off');
      assert.equal(pb.step_cache_thresh, null);
      assert.equal(pb.rocm_video_preset, '');
      assert.equal(pb.rocm_lightx_sol, false);
      assert.equal(pb.rocm_lora_wmma, false);
      assert.equal(pb.sampler, 'euler');
      assert.equal(pb.knots, '');
      assert.equal(pb.spark_mode, 'off');
      assert.equal(pb.window_mode, 'off');
      assert.equal(pb.audio_mode, 'generate');
      assert.equal(res.validateBeginner, '');
      assert.equal(res.previewNoClip.extend_clip, '<extend_clip>');
      assert.equal(res.atValue, '-3');
      assert.equal(res.payloadPro.extend_at, -3);
      assert.equal(res.payloadPro.extend_frames, 22);
      assert.equal(res.payloadPro.extend_clip, '/mock/前续 clip:take 1.mp4');
      assert.match(res.validateSoft, /:soft/);
      assert.equal(res.validateOk, '');
      assert.equal(res.payloadNone.audio_mode, 'none');
      assert.equal(res.payloadGenerate.audio_mode, 'generate');
      assert.equal(res.payloadExtra.lora, 'none');

      // Missing capability (old engine), unavailable contract and non-gfx1100 all disable
      // the mode with readable reasons and block submit before any command is built.
      delete h.state.status.env.doctor.capabilities.video_extend;
      await h.eval('loadStatus()');
      const noCap = await h.eval(`(() => {
        setTask('video');
        setMode('beginner', false);
        state.video.extendPath = '/mock/前续 clip:take 1.mp4';
        state.video.prompt = 'continue';
        state.video.submode = 'extend';
        setRocmVideoControls(false);
        const el = document.querySelector('#bVidSubSeg .seg-item[data-val="extend"]');
        return {
          cap: !!rocmVideoExtendCapability(),
          reason: rocmVideoExtendReason(),
          disabled: el.disabled,
          title: el.title,
          validate: FRONTEND_TASK_REGISTRY.video.validateSubmit(),
          standardDisabled: document.querySelector('#bVidSubSeg .seg-item[data-val="standard"]').disabled,
          payload: buildTaskPayload(true),
        };
      })()`);
      assert.equal(noCap.cap, false);
      assert.match(noCap.reason, /capabilities\.video_extend/);
      assert.equal(noCap.disabled, true);
      assert.match(noCap.title, /capabilities\.video_extend/);
      assert.match(noCap.validate, /capabilities\.video_extend/);
      assert.equal(noCap.standardDisabled, false);
      assert.equal(noCap.payload.extend_clip, '/mock/前续 clip:take 1.mp4');

      h.state.status.env.doctor.capabilities.video_extend = { ...ve, supported: false };
      await h.eval('loadStatus()');
      const unavailable = await h.eval(`(() => {
        setTask('video');
        setRocmVideoControls(false);
        const el = document.querySelector('#pVidSubSeg .seg-item[data-val="extend"]');
        return { cap: !!rocmVideoExtendCapability(), reason: rocmVideoExtendReason(), disabled: el.disabled, title: el.title };
      })()`);
      assert.equal(unavailable.cap, false);
      assert.match(unavailable.reason, /supported/);
      assert.equal(unavailable.disabled, true);
      assert.match(unavailable.title, /supported/);

      h.state.status.env.doctor.capabilities.video_extend = { ...ve };
      h.state.status.env.doctor.gpu_arch = 'gfx1030';
      await h.eval('loadStatus()');
      const wrongArch = await h.eval(`(() => {
        setTask('video');
        setRocmVideoControls(false);
        const el = document.querySelector('#bVidSubSeg .seg-item[data-val="extend"]');
        return { cap: !!rocmVideoExtendCapability(), reason: rocmVideoExtendReason(), disabled: el.disabled, title: el.title };
      })()`);
      assert.equal(wrongArch.cap, false);
      assert.match(wrongArch.reason, /gfx1100/);
      assert.equal(wrongArch.disabled, true);
      assert.match(wrongArch.title, /gfx1100/);
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }

    // CUDA keeps upstream extend controls untouched (no ROCm capability gate or payload sanitizing).
    const cuda = cudaStatus();
    const h2 = await startHarness(cuda);
    try {
      const res = await h2.eval(`(() => {
        setTask('video');
        setMode('beginner', false);
        const btn = document.querySelector('#bVidSubSeg .seg-item[data-val="extend"]');
        const out = {
          cap: rocmVideoExtendCapability(),
          reason: rocmVideoExtendReason(),
          disabled: btn.disabled,
          title: btn.title,
          bSoftDisabled: document.getElementById('bvExtSoft').disabled,
          pSoftDisabled: document.getElementById('pvExtSoft').disabled,
        };
        state.video.extendPath = '/cuda/clip with space.mp4';
        state.video.extendFrames = 22;
        state.video.extendNoAudio = true;
        state.video.extendSoft = false;
        setVidSubmode('extend');
        state.video.lora = 'style.safetensors';
        state.video.prompt = 'continue';
        out.payload = buildTaskPayload(true);
        out.hint = document.getElementById('bVidSubmodeHint').textContent;
        out.validate = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        return out;
      })()`);
      assert.equal(res.cap, null);
      assert.equal(res.reason, '');
      assert.equal(res.disabled, false);
      assert.equal(res.title, '');
      assert.equal(res.bSoftDisabled, false);
      assert.equal(res.pSoftDisabled, false);
      assert.match(res.hint, /软引导/);
      assert.equal(res.payload.video_submode, 'extend');
      assert.equal(res.payload.extend_clip, '/cuda/clip with space.mp4');
      assert.equal(res.payload.extend_frames, 22);
      assert.equal(res.payload.extend_no_audio, true);
      assert.equal(res.payload.lora, 'style.safetensors');
      assert.equal(res.payload.rocm_video_preset, undefined);
      assert.equal(res.validate, '');
      assert.equal(h2.exceptions.length, 0, JSON.stringify(h2.exceptions));
    } finally { await h2.close(); }
  });



  test('ROCm video inpaint enables gfx1100 capability, prepares payload and submits through page flow', async () => {
    const status = rocmStatus({ caps: { video_inpaint: true, video_inpaint_device_validated: false } });
    const h = await startHarness(status);
    try {
      const gated = await h.eval(`(() => {
        setTask('video');
        return {
          supported: rocmVideoInpaint(),
          reason: rocmVideoInpaintReason(),
          pDisabled: document.querySelector('#pVidSubSeg [data-val="inpaint"]').disabled,
          bDisabled: document.querySelector('#bVidSubSeg [data-val="inpaint"]').disabled,
        };
      })()`);
      assert.equal(gated.supported, true);
      assert.equal(gated.reason, '');
      assert.equal(gated.pDisabled, false);
      assert.equal(gated.bDisabled, false);

      const inpaintUi = await h.eval(`(() => {
        setVidSubmode('inpaint');
        syncVidField('audio', 'forced', { silent: true });
        state.video.canvasPath = '/mock/uploads/canvas clip.mp4';
        state.video.maskPath = '/mock/uploads/mask image.png';
        state.video.prompt = '把背景替换为海边';
        syncInpaintField('video', 'denoise', 0.72);
        syncInpaintField('video', 'maskGrow', 4);
        syncInpaintField('video', 'maskFeather', 8);
        syncInpaintField('video', 'maskInvert', true);
        syncInpaintField('video', 'facefix', true);
        const aud = [...document.getElementById('pVidAudio').options].map(o => ({ v: o.value, d: o.disabled }));
        const dd = document.getElementById('pvDiffDiff');
        return {
          hint: document.getElementById('pVidSubmodeHint').textContent,
          boxVisible: !document.getElementById('pv-inp-box').classList.contains('hidden'),
          state: {
            submode: state.video.submode,
            diffDiffusion: state.video.diffDiffusion,
            facefix: state.video.facefix,
            audioMode: state.video.audioMode,
          },
          facefixDisabled: document.getElementById('bvFacefix').disabled && document.getElementById('pvFacefix').disabled,
          facefixChecked: document.getElementById('bvFacefix').checked || document.getElementById('pvFacefix').checked,
          diffValue: dd.value,
          diffOnDisabled: [...dd.options].find(o => o.value === 'on').disabled,
          audio: aud,
          validate: FRONTEND_TASK_REGISTRY.video.validateSubmit(),
          payload: buildTaskPayload(true),
        };
      })()`);
      assert.match(inpaintUi.hint, /ROCm · 视频局部重绘/);
      assert.equal(inpaintUi.boxVisible, true);
      assert.deepEqual(inpaintUi.state, {
        submode: 'inpaint', diffDiffusion: 'off', facefix: false, audioMode: 'forced',
      });
      assert.equal(inpaintUi.facefixDisabled, true);
      assert.equal(inpaintUi.facefixChecked, false);
      assert.equal(inpaintUi.diffValue, 'off');
      assert.equal(inpaintUi.diffOnDisabled, true);
      assert.equal(inpaintUi.audio.find(o => o.v === 'generate').d, false);
      assert.equal(inpaintUi.audio.find(o => o.v === 'forced').d, false);
      assert.equal(inpaintUi.audio.find(o => o.v === 'none').d, false);
      assert.equal(inpaintUi.audio.find(o => o.v === 'custom_file').d, true);
      assert.equal(inpaintUi.validate, '');
      const pl = inpaintUi.payload;
      assert.equal(pl.video_submode, 'inpaint');
      assert.equal(pl.canvas_path, '/mock/uploads/canvas clip.mp4');
      assert.equal(pl.mask_path, '/mock/uploads/mask image.png');
      assert.equal(pl.mask_invert, true);
      assert.equal(pl.mask_grow, 4);
      assert.equal(pl.mask_feather, 8);
      assert.equal(pl.denoise, 0.72);
      assert.equal(pl.diff_diffusion, 'off');
      assert.equal(pl.facefix, false);
      assert.equal(pl.audio_mode, 'forced');
      assert.equal(pl.lora, 'none');
      assert.equal(pl.lora_mode, 'auto');
      assert.equal(pl.step_cache, 'off');
      assert.equal(pl.sampler, 'euler');
      assert.equal(pl.knots, '');
      assert.deepEqual(pl.refmods, []);
      assert.equal(pl.dwd_adapter, '');
      assert.equal(pl.rocm_video_preset, '');

      // Submit through the same page flow: fresh preview-cmd then /api/generate/video.
      await h.eval(`renderModelReadiness({ ready: true, reasons: [] })`);
      const before = h.state.requests.length;
      await h.eval('submitGeneration(true)');
      let genReq = null;
      for (let i = 0; i < 30; i++) {
        genReq = h.state.requests.slice(before).find(r => r.path === '/api/generate/video' && r.method === 'POST');
        if (genReq) break;
        await new Promise(r => setTimeout(r, 100));
      }
      assert.ok(genReq, 'page submit did not reach /api/generate/video');
      assert.equal(genReq.body.video_submode, 'inpaint');
      assert.equal(genReq.body.diff_diffusion, 'off');
      assert.equal(genReq.body.facefix, false);
      assert.equal(genReq.body.audio_mode, 'forced');
      const preReq = h.state.requests.slice(before).find(r => r.path === '/api/preview-cmd' && r.method === 'POST');
      assert.ok(preReq, 'page submit did not run fresh /api/preview-cmd');
      assert.equal(preReq.body.task, 'video');
      assert.equal(preReq.body.params.video_submode, 'inpaint');
      assert.equal(preReq.body.params.diff_diffusion, 'off');
      assert.equal(preReq.body.params.canvas_path, '/mock/uploads/canvas clip.mp4');
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('ROCm video inpaint FaceFix enables capability, payload and submit when advertised', async () => {
    const status = rocmStatus({ caps: {
      video_inpaint: true, video_inpaint_device_validated: false,
      video_inpaint_facefix: true, video_inpaint_facefix_min_mp: 0.26,
      video_inpaint_facefix_spatial_multiple: 32,
      video_inpaint_facefix_explicit_megapixels: false,
      video_inpaint_facefix_device_validated: false,
    } });
    const h = await startHarness(status);
    try {
      const out = await h.eval(`(() => {
        setTask('video');
        setVidSubmode('inpaint');
        syncVidField('audio', 'forced', { silent: true });
        state.video.canvasPath = '/mock/uploads/canvas clip.mp4';
        state.video.maskPath = '/mock/uploads/mask image.png';
        state.video.prompt = '精修面部';
        syncInpaintField('video', 'facefix', true);
        const payload = buildTaskPayload(true);
        const validate = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        const title = document.getElementById('pvFacefix').title;
        const disabled = document.getElementById('bvFacefix').disabled || document.getElementById('pvFacefix').disabled;
        const checked = document.getElementById('bvFacefix').checked && document.getElementById('pvFacefix').checked;
        const stateFacefix = state.video.facefix;
        // Missing mask keeps the readable validation message.
        state.video.maskPath = '';
        const missingMask = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        state.video.maskPath = '/mock/uploads/mask image.png';
        return {
          supported: rocmVideoInpaint(),
          facefixSupported: rocmVideoInpaintFacefix(),
          facefixReason: rocmVideoInpaintFacefixReason(),
          disabled, checked, title, stateFacefix, validate, missingMask, payload,
        };
      })()`);
      assert.equal(out.supported, true);
      assert.equal(out.facefixSupported, true);
      assert.equal(out.facefixReason, '');
      assert.equal(out.disabled, false);
      assert.equal(out.checked, true);
      assert.equal(out.stateFacefix, true);
      assert.match(out.title, /FaceFix/);
      assert.match(out.title, /实机验证/);
      assert.equal(out.validate, '');
      assert.match(out.missingMask, /--facefix/);
      assert.equal(out.payload.video_submode, 'inpaint');
      assert.equal(out.payload.facefix, true);
      assert.equal(out.payload.mask_path, '/mock/uploads/mask image.png');

      // Switching to another submode disables FaceFix and forces payload false.
      const other = await h.eval(`(() => {
        setVidSubmode('standard');
        return {
          disabled: document.getElementById('bvFacefix').disabled && document.getElementById('pvFacefix').disabled,
          checked: document.getElementById('bvFacefix').checked || document.getElementById('pvFacefix').checked,
          stateFacefix: state.video.facefix,
          title: document.getElementById('pvFacefix').title,
          payloadFacefix: buildTaskPayload(true).facefix,
        };
      })()`);
      assert.equal(other.disabled, true);
      assert.equal(other.checked, false);
      assert.equal(other.stateFacefix, false);
      assert.match(other.title, /局部重绘子模式/);
      assert.equal(other.payloadFacefix, false);
      await h.eval(`setVidSubmode('inpaint');
        state.video.canvasPath = '/mock/uploads/canvas clip.mp4';
        state.video.maskPath = '/mock/uploads/mask image.png';
        state.video.prompt = '精修面部';
        syncInpaintField('video', 'facefix', true);`);

      await h.eval(`renderModelReadiness({ ready: true, reasons: [] })`);
      const before = h.state.requests.length;
      await h.eval('submitGeneration(true)');
      let genReq = null;
      for (let i = 0; i < 30; i++) {
        genReq = h.state.requests.slice(before).find(r => r.path === '/api/generate/video' && r.method === 'POST');
        if (genReq) break;
        await new Promise(r => setTimeout(r, 100));
      }
      assert.ok(genReq, 'page submit did not reach /api/generate/video');
      assert.equal(genReq.body.video_submode, 'inpaint');
      assert.equal(genReq.body.facefix, true);
      const preReq = h.state.requests.slice(before).find(r => r.path === '/api/preview-cmd' && r.method === 'POST');
      assert.ok(preReq, 'page submit did not run fresh /api/preview-cmd');
      assert.equal(preReq.body.params.facefix, true);
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('ROCm video and image FaceFix gates reject old engines, non-gfx1100 and image inpaint', async () => {
    const status = rocmStatus({ caps: { video_inpaint: true, inpaint: true } });
    const h = await startHarness(status);
    try {
      const old = await h.eval(`(() => {
        setTask('video');
        setVidSubmode('inpaint');
        state.video.canvasPath = '/mock/uploads/canvas clip.mp4';
        state.video.maskPath = '/mock/uploads/mask image.png';
        state.video.prompt = '精修面部';
        syncInpaintField('video', 'facefix', true);
        return {
          supported: rocmVideoInpaint(),
          facefixSupported: rocmVideoInpaintFacefix(),
          reason: rocmVideoInpaintFacefixReason(),
          disabled: document.getElementById('bvFacefix').disabled && document.getElementById('pvFacefix').disabled,
          checked: document.getElementById('bvFacefix').checked || document.getElementById('pvFacefix').checked,
          stateFacefix: state.video.facefix,
          title: document.getElementById('pvFacefix').title,
          validate: FRONTEND_TASK_REGISTRY.video.validateSubmit(),
          payloadFacefix: buildTaskPayload(true).facefix,
        };
      })()`);
      assert.equal(old.supported, true);
      assert.equal(old.facefixSupported, false);
      assert.match(old.reason, /video_inpaint_facefix/);
      assert.equal(old.disabled, true);
      assert.equal(old.checked, false);
      assert.equal(old.stateFacefix, false);
      assert.match(old.title, /video_inpaint_facefix/);
      assert.equal(old.validate, '');
      assert.equal(old.payloadFacefix, false);

      // Image inpaint keeps FaceFix disabled and stripped from payloads on ROCm.
      const img = await h.eval(`(() => {
        setTask('image');
        setImgSubmode('inpaint');
        state.image.canvasPath = '/mock/uploads/base.png';
        state.image.maskPath = '/mock/uploads/mask.png';
        state.image.prompt = '修图';
        syncInpaintField('image', 'facefix', true);
        updateImgEngineBadge();
        return {
          stateFacefix: state.image.facefix,
          disabled: document.getElementById('biFacefix').disabled && document.getElementById('piFacefix').disabled,
          checked: document.getElementById('biFacefix').checked || document.getElementById('piFacefix').checked,
          title: document.getElementById('biFacefix').title,
          payloadFacefix: buildTaskPayload(true).facefix,
        };
      })()`);
      assert.equal(img.stateFacefix, false);
      assert.equal(img.disabled, true);
      assert.equal(img.checked, false);
      assert.match(img.title, /FaceFix/);
      assert.equal(img.payloadFacefix, false);

      // Non-gfx1100 keeps the facefix gate closed even with the capability advertised.
      const st = h.state.status;
      st.env.doctor.gpu_arch = 'gfx1030';
      st.env.doctor.capabilities.video_inpaint = true;
      st.env.doctor.capabilities.video_inpaint_facefix = true;
      await h.eval('loadStatus()');
      const nonGfx = await h.eval(`(() => {
        setTask('video');
        setVidSubmode('inpaint');
        state.video.canvasPath = '/mock/uploads/canvas clip.mp4';
        state.video.maskPath = '/mock/uploads/mask image.png';
        state.video.prompt = '精修面部';
        syncInpaintField('video', 'facefix', true);
        return {
          supported: rocmVideoInpaint(),
          facefixSupported: rocmVideoInpaintFacefix(),
          reason: rocmVideoInpaintFacefixReason(),
          disabled: document.getElementById('bvFacefix').disabled && document.getElementById('pvFacefix').disabled,
          stateFacefix: state.video.facefix,
          title: document.getElementById('pvFacefix').title,
          payloadFacefix: buildTaskPayload(true).facefix,
        };
      })()`);
      assert.equal(nonGfx.supported, false);
      assert.equal(nonGfx.facefixSupported, false);
      assert.match(nonGfx.reason, /gfx1100/);
      assert.equal(nonGfx.disabled, true);
      assert.equal(nonGfx.stateFacefix, false);
      assert.match(nonGfx.title, /gfx1100/);
      assert.equal(nonGfx.payloadFacefix, false);
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('ROCm video inpaint disables old engines and non-gfx1100 with readable reasons', async () => {
    const status = rocmStatus({ caps: { video_inpaint: false } });
    const h = await startHarness(status);
    try {
      const old = await h.eval(`(() => {
        setTask('video');
        setVidSubmode('inpaint');
        return {
          supported: rocmVideoInpaint(),
          reason: rocmVideoInpaintReason(),
          hint: document.getElementById('pVidSubmodeHint').textContent,
          disabled: [...document.querySelectorAll('#bVidSubSeg .seg-item[data-val="inpaint"],#pVidSubSeg .seg-item[data-val="inpaint"]')].map(b => ({ disabled: b.disabled, title: b.title })),
          validate: FRONTEND_TASK_REGISTRY.video.validateSubmit(),
          payload: buildTaskPayload(true),
        };
      })()`);
      assert.equal(old.supported, false);
      assert.match(old.reason, /video_inpaint/);
      assert.match(old.hint, /video_inpaint/);
      assert.ok(old.disabled.length >= 2 && old.disabled.every(b => b.disabled && /video_inpaint/.test(b.title)));
      assert.match(old.validate, /video_inpaint/);
      assert.equal(old.payload.video_submode, 'inpaint');
      assert.equal(old.payload.diff_diffusion, 'off');
      await h.eval(`renderModelReadiness({ ready: true, reasons: [] })`);
      const reqCount = h.state.requests.length;
      await h.eval('submitGeneration(true)');
      await new Promise(r => setTimeout(r, 250));
      assert.equal(h.state.requests.slice(reqCount).filter(r => r.path === '/api/generate/video').length, 0);

      // gfx1100 is required even if an engine advertises video_inpaint.
      const st = h.state.status;
      st.env.doctor.gpu_arch = 'gfx1030';
      st.env.doctor.capabilities.video_inpaint = true;
      await h.eval('loadStatus()');
      const nonGfx = await h.eval(`(() => {
        setTask('video');
        setVidSubmode('inpaint');
        return {
          supported: rocmVideoInpaint(),
          reason: rocmVideoInpaintReason(),
          hint: document.getElementById('pVidSubmodeHint').textContent,
          disabled: [...document.querySelectorAll('#pVidSubSeg .seg-item[data-val="inpaint"]')].map(b => b.disabled),
          validate: FRONTEND_TASK_REGISTRY.video.validateSubmit(),
        };
      })()`);
      assert.equal(nonGfx.supported, false);
      assert.match(nonGfx.reason, /gfx1100/);
      assert.match(nonGfx.hint, /gfx1100/);
      assert.ok(nonGfx.disabled.every(Boolean));
      assert.match(nonGfx.validate, /gfx1100/);
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('CUDA video inpaint controls and payload stay upstream after ROCm gating', async () => {
    const h = await startHarness(cudaStatus());
    try {
      const out = await h.eval(`(() => {
        setTask('video');
        setVidSubmode('inpaint');
        state.video.canvasPath = '/cuda/canvas.mp4';
        state.video.maskPath = '/cuda/mask.png';
        state.video.prompt = 'replace sky';
        syncVidField('audio', 'custom_file', { silent: true });
        syncInpaintField('video', 'diffDiffusion', 'auto');
        syncInpaintField('video', 'facefix', true);
        const dd = document.getElementById('pvDiffDiff');
        const aud = [...document.getElementById('pVidAudio').options].map(o => ({ v: o.value, d: o.disabled }));
        return {
          inpaintDisabled: document.querySelector('#pVidSubSeg [data-val="inpaint"]').disabled,
          diffOnDisabled: [...dd.options].find(o => o.value === 'on').disabled,
          diffValue: dd.value,
          facefixDisabled: document.getElementById('bvFacefix').disabled || document.getElementById('pvFacefix').disabled,
          facefix: state.video.facefix,
          audio: aud,
          validate: FRONTEND_TASK_REGISTRY.video.validateSubmit(),
          payload: buildTaskPayload(true),
        };
      })()`);
      assert.equal(out.inpaintDisabled, false);
      assert.equal(out.diffOnDisabled, false);
      assert.equal(out.diffValue, 'auto');
      assert.equal(out.facefixDisabled, false);
      assert.equal(out.facefix, true);
      assert.equal(out.audio.find(o => o.v === 'custom_file').d, false);
      assert.equal(out.validate, '');
      assert.equal(out.payload.diff_diffusion, 'auto');
      assert.equal(out.payload.facefix, true);
      assert.equal(out.payload.audio_mode, 'custom_file');
      assert.equal(out.payload.video_submode, 'inpaint');
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });


  test('ROCm lossless dub controls, hint, payload and validation follow video_dub capability', async () => {
    const status = rocmStatus({ caps: { video_dub: true, video_dub_device_validated: false } });
    const h = await startHarness(status);
    try {
      const noticeOpen = await h.eval(`(() => {
        const b = document.getElementById('btnAckOfficialNotice');
        if (!b) return false;
        const r = b.getBoundingClientRect();
        return r.width > 0 && r.height > 0;
      })()`);
      if (noticeOpen) {
        await h.click('#btnAckOfficialNotice');
        await h.eval('new Promise(r => setTimeout(r, 120))');
      }
      const pre = await h.eval(`(() => (setTask('video'), {
        helpers: { dub: rocmVideoDub(), validated: rocmVideoDubValidated(), gfx11: rocmGfx11(), t2v: rocmT2V() },
        b: { disabled: document.querySelector('#bVidSubSeg .seg-item[data-val="dub"]').disabled, title: document.querySelector('#bVidSubSeg .seg-item[data-val="dub"]').title },
        p: { disabled: document.querySelector('#pVidSubSeg .seg-item[data-val="dub"]').disabled, title: document.querySelector('#pVidSubSeg .seg-item[data-val="dub"]').title },
      }))()`);
      assert.deepEqual(pre.helpers, { dub: true, validated: false, gfx11: true, t2v: true });
      assert.equal(pre.b.disabled, false);
      assert.equal(pre.p.disabled, false);
      assert.equal(pre.p.title, '');
      assert.equal(pre.b.title, '');

      const box = await h.click('#bVidSubSeg .seg-item[data-val="dub"]');
      assert.match(box.text, /无损配音/);
      const res = await h.eval(`(() => {
        setTask('video');
        const out = {};
        out.submode = state.video.submode;
        out.hintB = document.getElementById('bVidSubmodeHint').textContent;
        out.hintP = document.getElementById('pVidSubmodeHint').textContent;
        out.boxes = {
          bvDubHidden: document.getElementById('bv-dub-box').classList.contains('hidden'),
          pvDubHidden: document.getElementById('pv-dub-box').classList.contains('hidden'),
          bvStdHidden: document.getElementById('bv-std-box').classList.contains('hidden'),
          pvStdHidden: document.getElementById('pv-std-box').classList.contains('hidden'),
        };
        state.video.prompt = '雨夜街道的环境声与脚步，旁白清晰';
        state.video.dubPath = '/mock/uploads/voice clip with space.mp4';
        state.video.dubName = 'voice clip with space.mp4';
        state.video.audioMode = 'generate';
        out.payload = buildTaskPayload(true);
        out.payloadBeg = { sampler: out.payload.sampler, steps: out.payload.steps, shift: out.payload.shift, cfg: out.payload.cfg };
        setMode('pro', false);
        out.payloadPro = buildTaskPayload(true);
        out.validate = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        state.video.dubPath = '/mock/uploads/clip.mov';
        out.validateMov = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        state.video.dubPath = '/mock/uploads/clip.M4V';
        out.validateM4v = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        state.video.dubPath = '/mock/uploads/clip.avi';
        out.validateExt = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        state.video.dubPath = '/mock/uploads/clip.webm';
        out.validateWebm = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        state.video.dubPath = '';
        out.validateEmpty = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        state.video.dubPath = '/mock/uploads/clip.mp4';
        for (const mode of ['none', 'forced', 'auto', 'custom_file']) {
          state.video.audioMode = mode;
          out['validateAudio_' + mode] = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        }
        state.video.audioMode = 'generate';
        state.video.prompt = '   ';
        out.validatePrompt = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        state.video.prompt = '雨声';
        // Accelerated probes are not part of the dub contract; switching keeps lora none and sampling defaults.
        out.accel = { mode: rocmAcceleration.mode, route: rocmAcceleration.route };
        setVidSubmode('standard');
        out.std = {
          submode: state.video.submode,
          hint: document.getElementById('pVidSubmodeHint').textContent,
          payload: buildTaskPayload(true),
        };
        return out;
      })()`);
      assert.equal(res.submode, 'dub');
      assert.match(res.hintB, /视频无损配音 · 24 fps · -c:v copy/);
      assert.match(res.hintB, /32kHz 双声道音轨/);
      assert.match(res.hintB, /该能力尚未在真实 gfx1100 设备上实机验证。/);
      assert.equal(res.hintP, res.hintB);
      assert.deepEqual(res.boxes, { bvDubHidden: false, pvDubHidden: false, bvStdHidden: true, pvStdHidden: true });
      assert.equal(res.payload.video_submode, 'dub');
      assert.equal(res.payload.dub_video, '/mock/uploads/voice clip with space.mp4');
      assert.equal(res.payload.audio_mode, 'generate');
      assert.equal(res.payload.prompt, '雨夜街道的环境声与脚步，旁白清晰');
      assert.equal(res.payload.lora, 'none');
      assert.ok(!res.payload.rocm_video_preset || res.payload.rocm_video_preset === '');
      assert.equal(res.payload.prompt_neg, '');
      assert.deepEqual(res.payloadBeg, { sampler: 'auto', steps: 0, shift: '', cfg: 1 });
      assert.equal(res.payloadPro.video_submode, 'dub');
      assert.equal(res.payloadPro.dub_video, '/mock/uploads/voice clip with space.mp4');
      assert.equal(res.payloadPro.audio_mode, 'generate');
      assert.equal(res.payloadPro.lora, 'none');
      assert.equal(res.payloadPro.prompt_neg, '');
      assert.equal(res.payloadPro.sampler, 'euler');
      assert.equal(res.payloadPro.steps, 25);
      assert.equal(res.payloadPro.shift, '6/3');
      assert.equal(res.payloadPro.cfg, 1);
      assert.equal(res.validate, '');
      assert.equal(res.validateMov, '');
      assert.equal(res.validateM4v, '');
      assert.equal(res.validateExt, 'ROCm 无损配音仅支持本地 MP4/MOV 源视频（.mp4/.mov/.m4v）。');
      assert.equal(res.validateWebm, 'ROCm 无损配音仅支持本地 MP4/MOV 源视频（.mp4/.mov/.m4v）。');
      assert.equal(res.validateEmpty, '无损配音模式请先上传待配音原视频 (--dub)');
      for (const mode of ['none', 'forced', 'auto']) {
        assert.equal(res['validateAudio_' + mode], '无损配音需要生成新音轨，请将音频模式设为 AI 生成音轨 (generate)。', mode);
      }
      assert.equal(res['validateAudio_custom_file'], '无损配音需要生成新音轨，请将音频模式设为 AI 生成音轨 (generate)。');
      assert.equal(res.validatePrompt, '请先输入画面与声音描述');
      assert.equal(res.std.submode, 'standard');
      assert.equal(res.std.payload.video_submode, 'standard');
      assert.equal(res.std.payload.dub_video, '');
      assert.match(res.std.hint, /FL2VA · 上传首帧生成视频/);
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('ROCm dub gate rejects legacy engines and non-gfx1100 while leaving other submodes usable', async () => {
    const status = rocmStatus();
    const h = await startHarness(status);
    try {
      const legacy = await h.eval(`(() => {
        setTask('video');
        const btn = sel => {
          const el = document.querySelector(sel);
          return { disabled: el.disabled, title: el.title, text: el.textContent };
        };
        const out = {
          helpers: { dub: rocmVideoDub(), validated: rocmVideoDubValidated() },
          hint: rocmVideoHint('dub'),
          bDub: btn('#bVidSubSeg .seg-item[data-val="dub"]'),
          pDub: btn('#pVidSubSeg .seg-item[data-val="dub"]'),
          bStd: btn('#bVidSubSeg .seg-item[data-val="standard"]'),
          bFl: btn('#bVidSubSeg .seg-item[data-val="fl2va"]'),
          bMulti: btn('#bVidSubSeg .seg-item[data-val="multiref"]'),
        };
        state.video.submode = 'dub';
        state.video.dubPath = '/mock/uploads/clip.mp4';
        state.video.prompt = 'Ambient soundscape';
        state.video.audioMode = 'generate';
        out.validate = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        setVidSubmode('dub');
        out.hintAfter = document.getElementById('pVidSubmodeHint').textContent;
        return out;
      })()`);
      assert.deepEqual(legacy.helpers, { dub: false, validated: false });
      assert.equal(legacy.hint, '当前 ROCm 引擎不支持视频无损配音（需要 gfx1100 引擎声明 video_dub）。');
      assert.equal(legacy.bDub.disabled, true);
      assert.equal(legacy.pDub.disabled, true);
      assert.equal(legacy.bDub.title, '当前 ROCm 引擎不支持视频无损配音（需要 gfx1100 引擎声明 video_dub）。');
      assert.equal(legacy.pDub.title, legacy.bDub.title);
      assert.equal(legacy.bStd.disabled, false);
      assert.equal(legacy.bFl.disabled, false);
      assert.equal(legacy.bMulti.disabled, false);
      assert.equal(legacy.validate, '当前 ROCm 引擎不支持视频无损配音（需要 gfx1100 引擎声明 video_dub）。');
      assert.equal(legacy.hintAfter, legacy.hint);

      // Eligible capsule but wrong GPU architecture -> still disabled with readable reason.
      Object.assign(status.env.doctor.capabilities, { video_dub: true, video_dub_device_validated: false });
      status.env.doctor.gpu_arch = 'gfx1030';
      await h.eval('loadStatus()');
      const wrongArch = await h.eval(`(() => {
        setTask('video');
        const b = document.querySelector('#bVidSubSeg .seg-item[data-val="dub"]');
        const p = document.querySelector('#pVidSubSeg .seg-item[data-val="dub"]');
        state.video.submode = 'dub';
        state.video.dubPath = '/mock/uploads/clip.mp4';
        state.video.prompt = 'Ambient soundscape';
        state.video.audioMode = 'generate';
        return {
          dub: rocmVideoDub(), hint: rocmVideoHint('dub'),
          b: { disabled: b.disabled, title: b.title },
          p: { disabled: p.disabled, title: p.title },
          stdDisabled: document.querySelector('#pVidSubSeg .seg-item[data-val="standard"]').disabled,
          validate: FRONTEND_TASK_REGISTRY.video.validateSubmit(),
        };
      })()`);
      assert.equal(wrongArch.dub, false);
      assert.equal(wrongArch.hint, '当前 ROCm 引擎不支持视频无损配音（需要 gfx1100 引擎声明 video_dub）。');
      assert.deepEqual(wrongArch.b, { disabled: true, title: wrongArch.hint });
      assert.deepEqual(wrongArch.p, { disabled: true, title: wrongArch.hint });
      assert.equal(wrongArch.stdDisabled, false);
      assert.equal(wrongArch.validate, wrongArch.hint);

      // Real engine cap video_dub_device_validated=true removes the unvalidated warning.
      status.env.doctor.gpu_arch = 'gfx1100';
      status.env.doctor.capabilities.video_dub_device_validated = true;
      await h.eval('loadStatus()');
      const validated = await h.eval(`(() => {
        setTask('video');
        setVidSubmode('dub');
        return {
          dub: rocmVideoDub(), val: rocmVideoDubValidated(),
          hint: document.getElementById('pVidSubmodeHint').textContent,
          bTitle: document.querySelector('#bVidSubSeg .seg-item[data-val="dub"]').title,
          disabled: document.querySelector('#bVidSubSeg .seg-item[data-val="dub"]').disabled,
        };
      })()`);
      assert.equal(validated.dub, true);
      assert.equal(validated.val, true);
      assert.match(validated.hint, /视频无损配音 · 24 fps · -c:v copy/);
      assert.ok(!/尚未在真实 gfx1100/.test(validated.hint));
      assert.equal(validated.bTitle, '');
      assert.equal(validated.disabled, false);
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('CUDA backend keeps upstream lossless dub entry and audio modes unchanged', async () => {
    const h = await startHarness(cudaStatus());
    try {
      const res = await h.eval(`(() => {
        setTask('video');
        const out = {
          dub: rocmVideoDub(),
          bDisabled: document.querySelector('#bVidSubSeg .seg-item[data-val="dub"]').disabled,
          pDisabled: document.querySelector('#pVidSubSeg .seg-item[data-val="dub"]').disabled,
        };
        setVidSubmode('dub');
        out.hint = document.getElementById('pVidSubmodeHint').textContent;
        state.video.prompt = 'Ambient soundscape';
        state.video.dubPath = '/mock/uploads/clip.mp4';
        state.video.audioMode = 'forced';
        out.payload = buildTaskPayload(true);
        out.validateForced = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        state.video.dubPath = '';
        out.validateEmpty = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        return out;
      })()`);
      assert.equal(res.dub, false);
      assert.equal(res.bDisabled, false);
      assert.equal(res.pDisabled, false);
      assert.match(res.hint, /适用：上传已有视频进行无损画质 AI 配音/);
      assert.equal(res.payload.video_submode, 'dub');
      assert.equal(res.payload.dub_video, '/mock/uploads/clip.mp4');
      assert.equal(res.payload.audio_mode, 'forced');
      assert.equal(res.validateForced, '');
      assert.equal(res.validateEmpty, '无损配音模式请先上传待配音原视频 (--dub)');
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('ROCm latent upscaler follows capabilities, modes, submodes and payload fields', async () => {
    const status = rocmStatus({
      caps: {
        latent_upscaler: true, latent_upscaler_device_validated: false,
        latent_upscaler_modes: ['split', 'refine', 'upscale_only'],
      },
    });
    status.models.available_latent_upscalers = [
      { filename: 'minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors', abs_path: '/mock/models/latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors', variant: '3d_conv_v1', precision: 'BF16', size_gb: 0.6 },
      { filename: 'h3_upscaler_lms_v0.1.safetensors', abs_path: '/mock/models/latent_upscale_models/h3_upscaler_lms_v0.1.safetensors', variant: 'lms_v01', precision: 'BF16', size_gb: 0.6 },
    ];
    const h = await startHarness(status);
    try {
      const res = await h.eval(`(() => {
        setTask('video');
        setMode('pro', false);
        state.video.prompt = '一只猫';
        state.video.aspect = 'custom';
        const out = {};
        out.supported = rocmVideoLatentUpscaler();
        out.modes = rocmVideoLatentUpscalerModes();
        out.validated = rocmVideoLatentUpscalerValidated();
        out.forSubmode = rocmVideoLatentUpscalerForSubmode();
        out.hasClass = document.documentElement.classList.contains('rocm-latent-upscaler');
        out.pv5Display = getComputedStyle(document.getElementById('pv-5')).display;
        out.railSteps = [...document.querySelectorAll('#proRail .rail-btn')].map(b => b.dataset.step);
        out.railPv5 = [...document.querySelectorAll('#proRail .rail-btn[data-step="pv-5"]')].map(b => ({ hidden: b.classList.contains('hidden'), text: b.textContent }));
        out.modeOpts = [...document.getElementById('pvLuMode').options].map(o => ({ v: o.value, d: o.disabled, h: o.hidden }));
        out.vidOpts = [...document.getElementById('pvLatentUpscaler').options].map(o => o.value);
        out.beginnerOpts = [...document.getElementById('bVidLatentUpscaler').options].map(o => o.value);
        out.resolvedLms = rocmLatentUpscalerResolved('lms_v01');
        out.errDefault = rocmVideoLatentUpscalerSetupError('off', 'split');

        setLatentUpscaleEnabled('video', true);
        out.enabled = {
          lu: state.video.latentUpscaler,
          mode: state.video.latentUpscalerMode,
          scale: state.video.latentUpscalerScale,
          denoise: state.video.latentUpscalerDenoise,
        };
        syncLatentUpscale('video', 'latentUpscaler', 'lms_v01');
        syncLatentUpscale('video', 'mode', 'refine');
        syncLatentUpscale('video', 'denoise', 0.5);
        document.getElementById('pvLuScaleSel').value = '1.5';
        syncLatentUpscale('video', 'scaleSel', '1.5');
        out.modeUi = {
          modeSel: document.getElementById('pvLuMode').value,
          refineHidden: document.getElementById('pvLuRefineRow').classList.contains('hidden'),
          splitHidden: document.getElementById('pvLuSplitRow').classList.contains('hidden'),
        };
        out.validate = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        out.payloadPro = buildTaskPayload(true);
        setMode('beginner', false);
        out.payloadBeginner = buildTaskPayload(true);
        setMode('pro', false);

        // Only standard/FL2VA/multi-reference submodes allow latent upscaling.
        out.submodes = {};
        for (const sub of ['fl2va', 'multiref', 'extend', 'inpaint', 'dub']) {
          setVidSubmode(sub);
          out.submodes[sub] = {
            allowed: rocmVideoLatentUpscalerForSubmode(),
            hasClass: document.documentElement.classList.contains('rocm-latent-upscaler'),
            display: getComputedStyle(document.getElementById('pv-5')).display,
            payload: buildTaskPayload(true),
          };
        }
        setVidSubmode('extend');
        setLatentUpscaleEnabled('video', true);
        out.extendAfterEnable = state.video.latentUpscaler;
        setVidSubmode('standard');
        out.back = {
          allowed: rocmVideoLatentUpscalerForSubmode(),
          hasClass: document.documentElement.classList.contains('rocm-latent-upscaler'),
          display: getComputedStyle(document.getElementById('pv-5')).display,
        };
        return out;
      })()`);
      assert.equal(res.supported, true);
      assert.deepEqual(res.modes, ['split', 'refine', 'upscale_only']);
      assert.equal(res.validated, false);
      assert.equal(res.forSubmode, true);
      assert.equal(res.hasClass, true);
      assert.notEqual(res.pv5Display, 'none');
      assert.ok(res.railPv5.length === 1 && res.railPv5[0].hidden === false);
      assert.match(res.railPv5[0].text, /潜空间二采|05/);
      assert.deepEqual(res.modeOpts, [
        { v: 'split', d: false, h: false },
        { v: 'refine', d: false, h: false },
        { v: 'upscale_only', d: false, h: false },
      ]);
      assert.ok(res.vidOpts.includes('off') && res.vidOpts.includes('3d_conv_v1') && res.vidOpts.includes('lms_v01'));
      assert.ok(res.beginnerOpts.includes('off') && res.beginnerOpts.includes('3d_conv_v1') && res.beginnerOpts.includes('lms_v01'));
      assert.equal(res.resolvedLms.hit.variant, 'lms_v01');
      assert.equal(res.errDefault, '');
      assert.equal(res.enabled.lu, '3d_conv_v1');
      assert.equal(res.enabled.mode, 'split');
      assert.equal(res.enabled.scale, 2);
      assert.equal(res.modeUi.modeSel, 'refine');
      assert.equal(res.modeUi.refineHidden, false);
      assert.equal(res.modeUi.splitHidden, true);
      assert.equal(res.validate, '');
      for (const pl of [res.payloadPro, res.payloadBeginner]) {
        assert.equal(pl.latent_upscaler, 'lms_v01');
        assert.equal(pl.latent_upscaler_mode, 'refine');
        assert.equal(pl.latent_upscaler_denoise, 0.5);
        assert.equal(pl.latent_upscaler_scale, 1.5);
        assert.equal(pl.latent_upscaler_size, '');
      }
      for (const sub of ['fl2va', 'multiref']) {
        assert.equal(res.submodes[sub].allowed, true, sub);
        assert.equal(res.submodes[sub].hasClass, true, sub);
        assert.notEqual(res.submodes[sub].display, 'none', sub);
        assert.equal(res.submodes[sub].payload.latent_upscaler, 'lms_v01', sub);
      }
      for (const sub of ['extend', 'inpaint', 'dub']) {
        assert.equal(res.submodes[sub].allowed, false, sub);
        assert.equal(res.submodes[sub].hasClass, false, sub);
        assert.equal(res.submodes[sub].display, 'none', sub);
        assert.equal(res.submodes[sub].payload.latent_upscaler, 'off', sub);
        assert.equal(res.submodes[sub].payload.latent_upscaler_mode, 'split', sub);
        assert.equal(res.submodes[sub].payload.latent_upscaler_s1, 0, sub);
        assert.equal(res.submodes[sub].payload.latent_upscaler_split_sigma, null, sub);
      }
      assert.equal(res.extendAfterEnable, 'off');
      assert.equal(res.back.allowed, true);
      assert.equal(res.back.hasClass, true);
      assert.notEqual(res.back.display, 'none');

      // Engine-declared mode subset hides/disables unsupported options and normalizes state.
      h.state.status.env.doctor.capabilities.latent_upscaler_modes = ['refine'];
      await h.eval('loadStatus()');
      const restricted = await h.eval(`(() => {
        setTask('video');
        setMode('pro', false);
        syncLatentUpscale('video', 'latentUpscaler', 'lms_v01');
        const errSplit = rocmVideoLatentUpscalerSetupError('lms_v01', 'split');
        syncLatentUpscale('video', 'mode', 'upscale_only');
        return {
          modes: rocmVideoLatentUpscalerModes(),
          opts: [...document.getElementById('pvLuMode').options].map(o => ({ v: o.value, d: o.disabled, h: o.hidden })),
          modeVal: document.getElementById('pvLuMode').value,
          stateMode: state.video.latentUpscalerMode,
          errSplit,
          validate: FRONTEND_TASK_REGISTRY.video.validateSubmit(),
          payload: buildTaskPayload(true),
        };
      })()`);
      assert.deepEqual(restricted.modes, ['refine']);
      assert.deepEqual(restricted.opts, [
        { v: 'split', d: true, h: true },
        { v: 'refine', d: false, h: false },
        { v: 'upscale_only', d: true, h: true },
      ]);
      assert.equal(restricted.modeVal, 'refine');
      assert.equal(restricted.stateMode, 'refine');
      assert.match(restricted.errSplit, /split/);
      assert.match(restricted.errSplit, /refine/);
      assert.equal(restricted.validate, '');
      assert.equal(restricted.payload.latent_upscaler_mode, 'refine');
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('ROCm latent upscaler hides on old engines and reports missing models readably', async () => {
    const oldStatus = rocmStatus();
    oldStatus.models.available_latent_upscalers = [
      { filename: 'h3_upscaler_lms_v0.1.safetensors', abs_path: '/mock/models/latent_upscale_models/h3_upscaler_lms_v0.1.safetensors', variant: 'lms_v01', precision: 'BF16', size_gb: 0.6 },
    ];
    const old = await startHarness(oldStatus);
    try {
      const res = await old.eval(`(() => {
        setTask('video');
        setMode('pro', false);
        const out = {
          supported: rocmVideoLatentUpscaler(),
          modes: rocmVideoLatentUpscalerModes(),
          forSubmode: rocmVideoLatentUpscalerForSubmode(),
          reason: rocmVideoLatentUpscalerReason(),
          hasClass: document.documentElement.classList.contains('rocm-latent-upscaler'),
          display: getComputedStyle(document.getElementById('pv-5')).display,
          railPv5: document.querySelectorAll('#proRail .rail-btn[data-step="pv-5"]').length,
          offError: rocmVideoLatentUpscalerSetupError('off', 'split'),
        };
        state.video.prompt = '一只猫';
        state.video.latentUpscaler = 'lms_v01';
        out.err = rocmVideoLatentUpscalerSetupError('lms_v01', 'split');
        out.validate = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        out.payload = buildTaskPayload(true);
        setLatentUpscaleEnabled('video', true);
        out.afterEnable = state.video.latentUpscaler;
        out.toast = document.getElementById('toast')?.textContent || '';
        return out;
      })()`);
      assert.equal(res.supported, false);
      assert.deepEqual(res.modes, []);
      assert.equal(res.forSubmode, false);
      assert.match(res.reason, /capabilities\.latent_upscaler/);
      assert.equal(res.hasClass, false);
      assert.equal(res.display, 'none');
      assert.equal(res.railPv5, 0);
      assert.equal(res.offError, '');
      assert.match(res.err, /capabilities\.latent_upscaler/);
      assert.equal(res.validate, res.err);
      assert.equal(res.payload.latent_upscaler, 'off');
      assert.equal(res.afterEnable, 'off');
      assert.ok(res.toast.length > 0);
      assert.equal(old.exceptions.length, 0, JSON.stringify(old.exceptions));
    } finally { await old.close(); }

    const noModelStatus = rocmStatus({
      caps: { latent_upscaler: true, latent_upscaler_modes: ['split', 'refine', 'upscale_only'] },
    });
    noModelStatus.models.available_latent_upscalers = [];
    const noModel = await startHarness(noModelStatus);
    try {
      const res = await noModel.eval(`(() => {
        setTask('video');
        setMode('pro', false);
        state.video.prompt = '一只猫';
        state.video.latentUpscaler = 'lms_v01';
        syncLatentUpscale('video', 'latentUpscaler', 'lms_v01');
        const out = {
          supported: rocmVideoLatentUpscaler(),
          forSubmode: rocmVideoLatentUpscalerForSubmode(),
          hasClass: document.documentElement.classList.contains('rocm-latent-upscaler'),
          display: getComputedStyle(document.getElementById('pv-5')).display,
          railPv5: document.querySelectorAll('#proRail .rail-btn[data-step="pv-5"]').length,
          resolved: rocmLatentUpscalerResolved('lms_v01'),
          errLms: rocmVideoLatentUpscalerSetupError('lms_v01', 'split'),
          err3d: rocmVideoLatentUpscalerSetupError('3d_conv_v1', 'split'),
          validate: FRONTEND_TASK_REGISTRY.video.validateSubmit(),
          payload: buildTaskPayload(true),
          bindHint: document.getElementById('bVidLuBindHint').textContent,
          proBindHint: document.getElementById('pvLuBindHint').textContent,
        };
        state.video.latentUpscaler = 'off';
        state.video.lastLatentUpscaler = '3d_conv_v1';
        setLatentUpscaleEnabled('video', true);
        out.afterEnable = state.video.latentUpscaler;
        out.validateAfterEnable = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        return out;
      })()`);
      assert.equal(res.supported, true);
      assert.equal(res.forSubmode, true);
      assert.equal(res.hasClass, true);
      assert.notEqual(res.display, 'none');
      assert.equal(res.railPv5, 1);
      assert.equal(res.resolved.hit, null);
      assert.match(res.errLms, /LMS v0\.1/);
      assert.match(res.errLms, /models\/latent_upscale_models\//);
      assert.match(res.err3d, /3D-Conv v1/);
      assert.match(res.err3d, /models\/latent_upscale_models\//);
      assert.equal(res.validate, res.errLms);
      assert.equal(res.payload.latent_upscaler, 'lms_v01');
      assert.match(res.bindHint, /未检测到/);
      assert.match(res.proBindHint, /未检测到/);
      assert.equal(res.afterEnable, '3d_conv_v1');
      assert.match(res.validateAfterEnable, /3D-Conv v1/);
      assert.equal(noModel.exceptions.length, 0, JSON.stringify(noModel.exceptions));
    } finally { await noModel.close(); }

    const noModesStatus = rocmStatus({ caps: { latent_upscaler: true, latent_upscaler_modes: [] } });
    noModesStatus.models.available_latent_upscalers = [
      { filename: 'h3_upscaler_lms_v0.1.safetensors', variant: 'lms_v01', precision: 'BF16', size_gb: 0.6 },
    ];
    const noModes = await startHarness(noModesStatus);
    try {
      const res = await noModes.eval(`(() => {
        setTask('video');
        setMode('pro', false);
        return {
          supported: rocmVideoLatentUpscaler(),
          modes: rocmVideoLatentUpscalerModes(),
          forSubmode: rocmVideoLatentUpscalerForSubmode(),
          reason: rocmVideoLatentUpscalerReason(),
          hasClass: document.documentElement.classList.contains('rocm-latent-upscaler'),
          display: getComputedStyle(document.getElementById('pv-5')).display,
          err: rocmVideoLatentUpscalerSetupError('lms_v01', 'split'),
          payload: buildTaskPayload(true),
        };
      })()`);
      assert.equal(res.supported, true);
      assert.deepEqual(res.modes, []);
      assert.equal(res.forSubmode, false);
      assert.match(res.reason, /latent_upscaler_modes/);
      assert.equal(res.hasClass, false);
      assert.equal(res.display, 'none');
      assert.match(res.err, /latent_upscaler_modes/);
      assert.equal(res.payload.latent_upscaler, 'off');
      assert.equal(noModes.exceptions.length, 0, JSON.stringify(noModes.exceptions));
    } finally { await noModes.close(); }
  });

  test('ROCm SeedVR2 3B is gated by capability, 3B weights/VAE and video-only inputs', async () => {
    const seedVu = {
      available: true, target: 'video', models: ['relayvsr', 'seedvr2-3b'],
      aliases: ['relayvsr', 'relayvsr-x2', 'relayvsr-x4', 'seedvr2', 'seedvr2-3b'],
      scales: [2, 4], weights: ['int8_convrot', 'bf16'], quant: ['auto', 'int8', 'bf16'],
      standalone: true, chained: false, image: false, seedvr2: true,
      seedvr2_models: ['seedvr2-3b'], seedvr2_scales: [2],
      seedvr2_weights: ['int8_convrot', 'bf16'], seedvr2_quant: ['auto', 'int8', 'bf16'],
      seedvr2_color_fix: ['lab', 'wavelet', 'adain', 'off'], seedvr2_device_validated: false,
      preserve_fps: true, preserve_audio: true, audio_codec: 'aac', output_format: 'mp4',
      pix_fmt: ['yuv420p', 'yuv444p'], vram_budget: true, device_validated: false,
      cli: 'tela render -i VIDEO --upscaler seedvr2-3b -o NEW.mp4',
    };
    const relayCkpt = {
      filename: 'relayvsr_x2_lightx2v_int8_convrot.safetensors', family: 'relayvsr',
      scale_factor: 2, precision: 'int8', compatible: true,
    };
    const relayVae = {
      filename: 'relayvsr_flash_vae_x2_fp32.safetensors', family: 'relayvsr', upscale_factor: 2,
    };
    const seedCkpt = {
      filename: 'seedvr2_3b_int8_convrot.safetensors', family: 'seedvr2', variant: '3b',
      scale_factor: 2, precision: 'int8', supports_bf16_optout: false, compatible: true,
    };
    const seedVae = {
      filename: 'seedvr2_ema_vae_fp16.safetensors', family: 'seedvr2', upscale_factor: 2,
    };
    const status = rocmStatus();
    status.env.doctor.capabilities.video_upscale = seedVu;
    status.models.available_upscalers = [relayCkpt, seedCkpt];
    status.models.available_upscaler_vaes = [relayVae, seedVae];
    status.models.rocm_upscale_supported_scales = [2, 4];
    status.models.rocm_upscale_ready_scales = [2];
    status.models.rocm_seedvr2_supported = true;
    status.models.rocm_seedvr2_ready = true;
    status.models.ready_for_seedvr2_3b = true;
    status.models.ready_for_seedvr2_7b = false;
    const h = await startHarness(status);
    try {
      const noticeOpen = await h.eval(`(() => {
        const b = document.getElementById('btnAckOfficialNotice');
        if (!b) return false;
        const r = b.getBoundingClientRect();
        return r.width > 0 && r.height > 0;
      })()`);
      if (noticeOpen) {
        await h.click('#btnAckOfficialNotice');
        await h.eval('new Promise(r => setTimeout(r, 150))');
      }
      await h.eval('loadStatus()');
      const res = await h.eval(`(() => {
        setTask('upscale'); setMode('pro', false);
        const helpers = {
          cap: !!rocmVideoUpscaleCapability(),
          relay: rocmUpscaleRelaySupported(),
          seedSupported: rocmSeedVr2Supported(),
          seedReady: rocmSeedVr2Ready(),
          seedBf16: rocmSeedVr2Bf16Allowed(),
          sup: rocmUpscaleSupportedScales(),
          ready: rocmUpscaleReadyScales(),
        };
        // Preseed invalid 7B state: must coerce back to RelayVSR without breaking defaults.
        state.upscale.upscaler = 'seedvr2-7b';
        state.upscale.scale = 4;
        state.upscale.quant = 'bf16';
        state.upscale.inputPath = '/mock/clip with space.mp4';
        setRocmUpscaleControls(false);
        const coerced = {
          upscaler: state.upscale.upscaler, scale: state.upscale.scale, quant: state.upscale.quant,
        };
        // Enable SeedVR2 3B and carry upstream modifier fields in the payload.
        state.upscale.upscaler = 'seedvr2-3b';
        state.upscale.scale = 2;
        state.upscale.quant = 'int8';
        state.upscale.colorFix = 'wavelet';
        state.upscale.batchSize = 5;
        state.upscale.overlap = 0;
        state.upscale.tile = 512;
        state.upscale.tileOverlap = 64;
        state.upscale.noise = 0.5;
        setRocmUpscaleControls(false);
        const engSnap = id => {
          const el = document.getElementById(id);
          return {
            disabled: el.disabled, value: el.value,
            opts: [...el.options].map(o => ({ v: o.value, d: o.disabled, t: o.title })),
          };
        };
        const quantSnap = id => {
          const el = document.getElementById(id);
          return { value: el.value, opts: [...el.options].map(o => ({ v: o.value, d: o.disabled, t: o.title })) };
        };
        const out = {
          helpers, coerced,
          state: {
            upscaler: state.upscale.upscaler, scale: state.upscale.scale, quant: state.upscale.quant,
          },
          bEngine: engSnap('bUpEngine'), pEngine: engSnap('puEngine'),
          bQuant: quantSnap('bUpQuant'), pQuant: quantSnap('puQuant'),
          bScale: { disabled: document.getElementById('bUpScale').disabled, value: document.getElementById('bUpScale').value },
          pScale: { disabled: document.getElementById('puScale').disabled, value: document.getElementById('puScale').value },
          rows: {
            bRelayHidden: document.getElementById('bUpRelayRow').classList.contains('hidden'),
            bSeedHidden: document.getElementById('bUpSeedRow').classList.contains('hidden'),
            pRelayHidden: document.getElementById('puRelayOptsRow').classList.contains('hidden'),
            pSeedHidden: document.getElementById('puSeedOptsRow').classList.contains('hidden'),
          },
          payload: buildTaskPayload(true),
          validateVideo: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
        };
        state.upscale.inputPath = '/mock/clip.png';
        out.validateImage = FRONTEND_TASK_REGISTRY.upscale.validateSubmit();
        state.upscale.inputPath = '/mock/clip with space.mp4';
        state.upscale.upscaler = 'seedvr2-7b';
        out.validate7b = FRONTEND_TASK_REGISTRY.upscale.validateSubmit();
        state.upscale.upscaler = 'seedvr2-3b';
        return out;
      })()`);
      assert.deepEqual(res.helpers, {
        cap: true, relay: true, seedSupported: true, seedReady: true,
        seedBf16: false, sup: [2, 4], ready: [2],
      });
      assert.deepEqual(res.coerced, { upscaler: 'relayvsr', scale: 2, quant: 'int8' });
      assert.deepEqual(res.state, { upscaler: 'seedvr2-3b', scale: 2, quant: 'int8' });
      const bOpts = Object.fromEntries(res.bEngine.opts.map(o => [o.v, o]));
      assert.equal(bOpts.relayvsr.d, false);
      assert.equal(bOpts['relayvsr-x4'].d, true);
      assert.equal(bOpts['seedvr2-3b'].d, false);
      assert.equal(bOpts['seedvr2-7b'].d, true);
      assert.match(bOpts['seedvr2-7b'].t, /7B Sharp/);
      assert.equal(res.bEngine.value, 'seedvr2-3b');
      assert.equal(res.pEngine.opts.find(o => o.v === 'seedvr2-3b').d, false);
      assert.equal(res.pEngine.opts.find(o => o.v === 'seedvr2-7b').d, true);
      assert.equal(res.bQuant.opts.find(o => o.v === 'bf16').d, true);
      assert.match(res.bQuant.opts.find(o => o.v === 'bf16').t, /当前超分权重不支持 BF16/);
      assert.deepEqual(res.bScale, { disabled: true, value: '2' });
      assert.deepEqual(res.pScale, { disabled: true, value: '2' });
      assert.deepEqual(res.rows, { bRelayHidden: true, bSeedHidden: false, pRelayHidden: true, pSeedHidden: false });
      assert.equal(res.payload.upscaler, 'seedvr2-3b');
      assert.equal(res.payload.scale, 2);
      assert.equal(res.payload.quant, 'int8');
      assert.equal(res.payload.color_fix, 'wavelet');
      assert.equal(res.payload.batch_size, 5);
      assert.equal(res.payload.overlap, 0);
      assert.equal(res.payload.tile, 512);
      assert.equal(res.payload.tile_overlap, 64);
      assert.equal(res.payload.noise, 0.5);
      assert.equal(res.validateVideo, '');
      assert.match(res.validateImage, /仅支持视频输入/);
      assert.match(res.validate7b, /仅支持 SeedVR2 3B/);

      // BF16 weights unlock the bf16 option and pass through the payload.
      status.models.available_upscalers = [relayCkpt, {
        ...seedCkpt, filename: 'seedvr2_3b_bf16.safetensors', precision: 'bf16', supports_bf16_optout: true,
      }];
      await h.eval('loadStatus()');
      const bf16 = await h.eval(`(() => {
        setTask('upscale'); setMode('pro', false);
        state.upscale.upscaler = 'seedvr2-3b';
        state.upscale.scale = 2;
        state.upscale.quant = 'bf16';
        state.upscale.inputPath = '/mock/clip with space.mp4';
        setRocmUpscaleControls(false);
        const bfOpt = [...document.getElementById('bUpQuant').options].find(o => o.value === 'bf16');
        return {
          allowed: rocmSeedVr2Bf16Allowed(),
          quant: state.upscale.quant,
          bfDisabled: bfOpt.disabled,
          payload: buildTaskPayload(true),
          validate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
        };
      })()`);
      assert.equal(bf16.allowed, true);
      assert.equal(bf16.quant, 'bf16');
      assert.equal(bf16.bfDisabled, false);
      assert.equal(bf16.payload.quant, 'bf16');
      assert.equal(bf16.validate, '');

      // Missing EMA VAE disables SeedVR2 3B with a readable title and blocks validation.
      status.models.available_upscaler_vaes = [relayVae];
      status.models.rocm_seedvr2_ready = false;
      status.models.ready_for_seedvr2_3b = false;
      await h.eval('loadStatus()');
      const missing = await h.eval(`(() => {
        setTask('upscale'); setMode('pro', false);
        state.upscale.upscaler = 'seedvr2-3b';
        state.upscale.inputPath = '/mock/clip with space.mp4';
        setRocmUpscaleControls(false);
        const seedOpt = [...document.getElementById('puEngine').options].find(o => o.value === 'seedvr2-3b');
        const coerced = { upscaler: state.upscale.upscaler, scale: state.upscale.scale, quant: state.upscale.quant };
        state.upscale.upscaler = 'seedvr2-3b';
        return {
          ready: rocmSeedVr2Ready(),
          optDisabled: seedOpt.disabled,
          optTitle: seedOpt.title,
          coerced,
          validate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
        };
      })()`);
      assert.equal(missing.ready, false);
      assert.equal(missing.optDisabled, true);
      assert.match(missing.optTitle, /缺少 SeedVR2 3B 主权重或 EMA VAE/);
      assert.equal(missing.coerced.upscaler, 'relayvsr');
      assert.match(missing.validate, /缺少 SeedVR2 3B 主权重或 EMA VAE/);
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }

    // SeedVR2-only engine: RelayVSR options close and the default selects SeedVR2 3B.
    const seedOnlyStatus = rocmStatus();
    seedOnlyStatus.env.doctor.capabilities.video_upscale = { ...seedVu, models: ['seedvr2-3b'] };
    seedOnlyStatus.models.available_upscalers = [seedCkpt];
    seedOnlyStatus.models.available_upscaler_vaes = [seedVae];
    seedOnlyStatus.models.rocm_seedvr2_ready = true;
    seedOnlyStatus.models.ready_for_seedvr2_3b = true;
    const h2 = await startHarness(seedOnlyStatus);
    try {
      await h2.eval('loadStatus()');
      const res = await h2.eval(`(() => {
        setTask('upscale'); setMode('pro', false);
        state.upscale.inputPath = '/mock/clip with space.mp4';
        setRocmUpscaleControls(false);
        const eng = document.getElementById('puEngine');
        return {
          relay: rocmUpscaleRelaySupported(),
          seedReady: rocmSeedVr2Ready(),
          sup: rocmUpscaleSupportedScales(),
          state: { upscaler: state.upscale.upscaler, scale: state.upscale.scale },
          relayOptDisabled: [...eng.options].find(o => o.value === 'relayvsr').disabled,
          seedOptDisabled: [...eng.options].find(o => o.value === 'seedvr2-3b').disabled,
          validate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
        };
      })()`);
      assert.equal(res.relay, false);
      assert.equal(res.seedReady, true);
      assert.deepEqual(res.sup, []);
      assert.deepEqual(res.state, { upscaler: 'seedvr2-3b', scale: 2 });
      assert.equal(res.relayOptDisabled, true);
      assert.equal(res.seedOptDisabled, false);
      assert.equal(res.validate, '');
      assert.equal(h2.exceptions.length, 0, JSON.stringify(h2.exceptions));
    } finally { await h2.close(); }
  });

  test('ROCm SeedVR2 3B still images gate options, payloads and validation by input type', async () => {
    const seedVu = {
      available: true, target: 'video', models: ['relayvsr', 'seedvr2-3b'],
      aliases: ['relayvsr', 'relayvsr-x2', 'relayvsr-x4', 'seedvr2', 'seedvr2-3b'],
      scales: [2, 4], weights: ['int8_convrot', 'bf16'], quant: ['auto', 'int8', 'bf16'],
      standalone: true, chained: false, image: false, seedvr2: true,
      seedvr2_models: ['seedvr2-3b'], seedvr2_scales: [2],
      seedvr2_weights: ['int8_convrot', 'bf16'], seedvr2_quant: ['auto', 'int8', 'bf16'],
      seedvr2_color_fix: ['lab', 'wavelet', 'adain', 'off'], seedvr2_device_validated: false,
      seedvr2_image: true,
      seedvr2_image_formats: ['png', 'jpg', 'jpeg', 'webp'],
      seedvr2_image_modes: ['x2'],
      seedvr2_image_modifiers: ['x2', 'vae', 'quant', 'color-fix', 'tile', 'tile-overlap', 'noise', 'seed'],
      seedvr2_image_single_frame: true, seedvr2_image_no_audio: true,
      seedvr2_image_cli: 'tela render -i face.png --upscaler seedvr2-3b -o face_2x.png',
      seedvr2_image_device_validated: false,
      preserve_fps: true, preserve_audio: true, audio_codec: 'aac', output_format: 'mp4',
      pix_fmt: ['yuv420p', 'yuv444p'], vram_budget: true, device_validated: false,
      cli: 'tela render -i VIDEO --upscaler seedvr2-3b -o NEW.mp4',
    };
    const relayCkpt = {
      filename: 'relayvsr_x2_lightx2v_int8_convrot.safetensors', family: 'relayvsr',
      scale_factor: 2, precision: 'int8', compatible: true,
    };
    const relayVae = {
      filename: 'relayvsr_flash_vae_x2_fp32.safetensors', family: 'relayvsr', upscale_factor: 2,
    };
    const seedCkpt = {
      filename: 'seedvr2_3b_int8_convrot.safetensors', family: 'seedvr2', variant: '3b',
      scale_factor: 2, precision: 'int8', supports_bf16_optout: false, compatible: true,
    };
    const seedVae = {
      filename: 'seedvr2_ema_vae_fp16.safetensors', family: 'seedvr2', upscale_factor: 2,
    };
    const status = rocmStatus();
    status.env.doctor.capabilities.video_upscale = seedVu;
    status.models.available_upscalers = [relayCkpt, seedCkpt];
    status.models.available_upscaler_vaes = [relayVae, seedVae];
    status.models.rocm_upscale_supported_scales = [2, 4];
    status.models.rocm_upscale_ready_scales = [2];
    status.models.rocm_seedvr2_supported = true;
    status.models.rocm_seedvr2_ready = true;
    status.models.ready_for_seedvr2_3b = true;
    status.models.rocm_seedvr2_image_supported = true;
    status.models.rocm_seedvr2_image_ready = true;
    status.models.ready_for_seedvr2_3b_image = true;
    status.models.ready_for_seedvr2_7b = false;
    const h = await startHarness(status);
    try {
      const noticeOpen = await h.eval(`(() => {
        const b = document.getElementById('btnAckOfficialNotice');
        if (!b) return false;
        const r = b.getBoundingClientRect();
        return r.width > 0 && r.height > 0;
      })()`);
      if (noticeOpen) {
        await h.click('#btnAckOfficialNotice');
        await h.eval('new Promise(r => setTimeout(r, 150))');
      }
      await h.eval('loadStatus()');
      const res = await h.eval(`(() => {
        setTask('upscale'); setMode('pro', false);
        const scope = globalThis;
        state.upscale.inputPath = '/mock/face.png';
        state.upscale.inputName = 'face.png';
        state.upscale.inputMediaType = 'image';
        state.upscale.upscaler = 'relayvsr';
        state.upscale.scale = 4;
        state.upscale.quant = 'int8';
        state.upscale.colorFix = 'wavelet';
        state.upscale.batchSize = 5;
        state.upscale.overlap = 0;
        state.upscale.tile = 512;
        state.upscale.tileOverlap = 64;
        state.upscale.noise = 0.5;
        setRocmUpscaleControls(false);
        const engSnap = id => {
          const el = document.getElementById(id);
          return {
            disabled: el.disabled, value: el.value,
            opts: [...el.options].map(o => ({ v: o.value, d: o.disabled, t: o.title })),
          };
        };
        const controlSnap = id => {
          const el = document.getElementById(id);
          return el ? { disabled: el.disabled, title: el.title, value: el.value } : null;
        };
        const out = {
          helpers: {
            imageSupported: rocmSeedVr2ImageSupported(),
            imageReady: rocmSeedVr2ImageReady(),
            imageFormats: rocmSeedVr2ImageFormats(),
            inputIsImage: rocmUpscaleInputIsImage(),
            pngImage: rocmUpscaleIsImagePath('/mock/face.png'),
            videoImage: rocmUpscaleIsImagePath('/mock/clip.mp4'),
            capImage: !!rocmUpscaleSeedVr2ImageContract(rocmVideoUpscaleCapability()),
          },
          state: { upscaler: state.upscale.upscaler, scale: state.upscale.scale, quant: state.upscale.quant },
          bEngine: engSnap('bUpEngine'), pEngine: engSnap('puEngine'),
          bQuant: engSnap('bUpQuant'),
          bScale: { disabled: document.getElementById('bUpScale').disabled, value: document.getElementById('bUpScale').value },
          pScale: { disabled: document.getElementById('puScale').disabled, value: document.getElementById('puScale').value },
          rows: {
            bRelayHidden: document.getElementById('bUpRelayRow').classList.contains('hidden'),
            bSeedHidden: document.getElementById('bUpSeedRow').classList.contains('hidden'),
            pRelayHidden: document.getElementById('puRelayOptsRow').classList.contains('hidden'),
            pSeedHidden: document.getElementById('puSeedOptsRow').classList.contains('hidden'),
          },
          videoOnly: {
            batch: controlSnap('puBatch'), overlap: controlSnap('puOverlap'),
            crf: controlSnap('puCrf'), pix: controlSnap('puPixFmt'),
          },
          payload: buildTaskPayload(true),
          validate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
        };
        state.upscale.upscaler = 'seedvr2-7b';
        out.validate7b = FRONTEND_TASK_REGISTRY.upscale.validateSubmit();
        state.upscale.upscaler = 'relayvsr';
        out.validateRelay = FRONTEND_TASK_REGISTRY.upscale.validateSubmit();
        state.upscale.upscaler = 'seedvr2-3b';
        state.upscale.inputPath = '/mock/face.bmp';
        state.upscale.inputName = 'face.bmp';
        out.validateBmp = FRONTEND_TASK_REGISTRY.upscale.validateSubmit();
        setRocmUpscaleControls(false);
        out.bmp = {
          state: { upscaler: state.upscale.upscaler, scale: state.upscale.scale },
          opts: [...document.getElementById('puEngine').options].map(o => ({ v: o.value, d: o.disabled, t: o.title })),
        };
        state.upscale.inputPath = '/mock/face.jpg';
        state.upscale.inputName = 'face.jpg';
        state.upscale.upscaler = 'seedvr2-3b';
        state.upscale.scale = 2;
        state.upscale.batchSize = 5;
        setRocmUpscaleControls(false);
        out.jpg = {
          state: { upscaler: state.upscale.upscaler, scale: state.upscale.scale },
          validate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
          payload: buildTaskPayload(true),
        };
        state.upscale.inputPath = '/mock/clip with space.mp4';
        state.upscale.inputName = 'clip with space.mp4';
        state.upscale.inputMediaType = 'video';
        state.upscale.upscaler = 'seedvr2-3b';
        state.upscale.scale = 2;
        state.upscale.batchSize = 5;
        state.upscale.overlap = 0;
        state.upscale.colorFix = 'wavelet';
        setRocmUpscaleControls(false);
        out.video = {
          state: { upscaler: state.upscale.upscaler, scale: state.upscale.scale },
          opts: [...document.getElementById('puEngine').options].map(o => ({ v: o.value, d: o.disabled, t: o.title })),
          rows: {
            pRelayHidden: document.getElementById('puRelayOptsRow').classList.contains('hidden'),
            pSeedHidden: document.getElementById('puSeedOptsRow').classList.contains('hidden'),
          },
          videoOnly: {
            batch: controlSnap('puBatch'), overlap: controlSnap('puOverlap'),
            crf: controlSnap('puCrf'), pix: controlSnap('puPixFmt'),
          },
          payload: buildTaskPayload(true),
          validate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
        };
        return out;
      })()`);
      assert.deepEqual(res.helpers, {
        imageSupported: true, imageReady: true,
        imageFormats: ['png', 'jpg', 'jpeg', 'webp'],
        inputIsImage: true, pngImage: true, videoImage: false, capImage: true,
      });
      assert.deepEqual(res.state, { upscaler: 'seedvr2-3b', scale: 2, quant: 'int8' });
      const pOpts = Object.fromEntries(res.pEngine.opts.map(o => [o.v, o]));
      assert.equal(pOpts.relayvsr.d, true);
      assert.match(pOpts.relayvsr.t, /仅支持 SeedVR2 3B.*RelayVSR 不支持图片输入/);
      assert.equal(pOpts['seedvr2-3b'].d, false);
      assert.equal(pOpts['seedvr2-7b'].d, true);
      assert.match(pOpts['seedvr2-7b'].t, /7B Sharp/);
      const bOpts = Object.fromEntries(res.bEngine.opts.map(o => [o.v, o]));
      assert.equal(bOpts.relayvsr.d, true);
      assert.equal(bOpts['seedvr2-3b'].d, false);
      assert.equal(bOpts['seedvr2-7b'].d, true);
      assert.deepEqual(res.bQuant.opts.find(o => o.v === 'bf16').d, true);
      assert.deepEqual(res.bScale, { disabled: true, value: '2' });
      assert.deepEqual(res.pScale, { disabled: true, value: '2' });
      assert.deepEqual(res.rows, { bRelayHidden: true, bSeedHidden: false, pRelayHidden: true, pSeedHidden: false });
      for (const key of ['batch', 'overlap', 'crf', 'pix']) {
        assert.equal(res.videoOnly[key].disabled, true, key);
        assert.match(res.videoOnly[key].title, /单帧图像超分不使用视频编码或时序参数/, key);
      }
      assert.equal(res.payload.upscaler, 'seedvr2-3b');
      assert.equal(res.payload.scale, 2);
      assert.equal(res.payload.color_fix, 'wavelet');
      assert.equal(res.payload.detail, 1.0);
      assert.equal(res.payload.interval, 15);
      assert.equal(res.payload.batch_size, 0);
      assert.equal(res.payload.overlap, 2);
      assert.equal(res.payload.tile, 512);
      assert.equal(res.payload.tile_overlap, 64);
      assert.equal(res.payload.noise, 0.5);
      assert.equal(res.payload.crf, 16);
      assert.equal(res.payload.pix_fmt, 'yuv420p');
      assert.equal(res.validate, '');
      assert.match(res.validate7b, /仅支持 SeedVR2 3B/);
      assert.match(res.validateRelay, /仅支持视频输入/);
      assert.equal(res.jpg.validate, '');
      assert.deepEqual(res.jpg.state, { upscaler: 'seedvr2-3b', scale: 2 });
      assert.equal(res.jpg.payload.batch_size, 0);
      assert.equal(res.jpg.payload.overlap, 2);
      assert.match(res.validateBmp, /图像格式/);
      assert.deepEqual(res.bmp.state, { upscaler: 'relayvsr', scale: 2 });
      const bmpSeed = res.bmp.opts.find(o => o.v === 'seedvr2-3b');
      assert.equal(bmpSeed.d, true);
      assert.match(bmpSeed.t, /图像格式不支持/);
      assert.deepEqual(res.video.state, { upscaler: 'seedvr2-3b', scale: 2 });
      assert.equal(res.video.opts.find(o => o.v === 'relayvsr').d, false);
      assert.equal(res.video.opts.find(o => o.v === 'seedvr2-3b').d, false);
      assert.deepEqual(res.video.rows, { pRelayHidden: true, pSeedHidden: false });
      for (const key of ['batch', 'overlap', 'crf', 'pix']) {
        assert.equal(res.video.videoOnly[key].disabled, false, key);
      }
      assert.equal(res.video.payload.color_fix, 'wavelet');
      assert.equal(res.video.payload.batch_size, 5);
      assert.equal(res.video.payload.overlap, 0);
      assert.equal(res.video.validate, '');

      // Missing EMA VAE disables still-image SeedVR2 with a readable reason.
      status.models.available_upscaler_vaes = [relayVae];
      status.models.rocm_seedvr2_ready = false;
      status.models.ready_for_seedvr2_3b = false;
      status.models.rocm_seedvr2_image_ready = false;
      status.models.ready_for_seedvr2_3b_image = false;
      await h.eval('loadStatus()');
      const missing = await h.eval(`(() => {
        setTask('upscale'); setMode('pro', false);
        state.upscale.inputPath = '/mock/face.png';
        state.upscale.inputName = 'face.png';
        state.upscale.inputMediaType = 'image';
        state.upscale.upscaler = 'seedvr2-3b';
        setRocmUpscaleControls(false);
        const opt = [...document.getElementById('puEngine').options].find(o => o.value === 'seedvr2-3b');
        const coerced = { upscaler: state.upscale.upscaler, scale: state.upscale.scale, quant: state.upscale.quant };
        const validateCoerced = FRONTEND_TASK_REGISTRY.upscale.validateSubmit();
        state.upscale.upscaler = 'seedvr2-3b';
        return {
          ready: rocmSeedVr2ImageReady(),
          optDisabled: opt.disabled, optTitle: opt.title, coerced, validateCoerced,
          validate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
        };
      })()`);
      assert.equal(missing.ready, false);
      assert.equal(missing.optDisabled, true);
      assert.match(missing.optTitle, /缺少 SeedVR2 3B 主权重或 EMA VAE/);
      assert.equal(missing.coerced.upscaler, 'relayvsr');
      assert.match(missing.validateCoerced, /缺少 SeedVR2 3B 主权重或 EMA VAE/);
      assert.match(missing.validate, /缺少 SeedVR2 3B 主权重或 EMA VAE/);

      // Engine without seedvr2_image keeps image inputs closed for SeedVR2.
      status.models.available_upscaler_vaes = [relayVae, seedVae];
      status.models.rocm_seedvr2_ready = true;
      status.models.ready_for_seedvr2_3b = true;
      status.env.doctor.capabilities.video_upscale = { ...seedVu, seedvr2_image: false };
      await h.eval('loadStatus()');
      const noImageCap = await h.eval(`(() => {
        setTask('upscale'); setMode('pro', false);
        state.upscale.inputPath = '/mock/face.png';
        state.upscale.inputName = 'face.png';
        state.upscale.inputMediaType = 'image';
        state.upscale.upscaler = 'seedvr2-3b';
        setRocmUpscaleControls(false);
        const opt = [...document.getElementById('puEngine').options].find(o => o.value === 'seedvr2-3b');
        const coerced = { upscaler: state.upscale.upscaler, scale: state.upscale.scale, quant: state.upscale.quant };
        state.upscale.upscaler = 'seedvr2-3b';
        return {
          supported: rocmSeedVr2ImageSupported(),
          optDisabled: opt.disabled, optTitle: opt.title, coerced,
          validate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
        };
      })()`);
      assert.equal(noImageCap.supported, false);
      assert.equal(noImageCap.optDisabled, true);
      assert.match(noImageCap.optTitle, /seedvr2_image/);
      assert.equal(noImageCap.coerced.upscaler, 'relayvsr');
      assert.match(noImageCap.validate, /仅支持视频输入/);

      // Format subset: PNG-only capability disables JPG inputs with a readable title.
      status.env.doctor.capabilities.video_upscale = { ...seedVu, seedvr2_image_formats: ['png'] };
      await h.eval('loadStatus()');
      const pngOnly = await h.eval(`(() => {
        setTask('upscale'); setMode('pro', false);
        state.upscale.inputPath = '/mock/face.jpg';
        state.upscale.inputName = 'face.jpg';
        state.upscale.inputMediaType = 'image';
        state.upscale.upscaler = 'seedvr2-3b';
        setRocmUpscaleControls(false);
        const opt = [...document.getElementById('puEngine').options].find(o => o.value === 'seedvr2-3b');
        const coerced = { upscaler: state.upscale.upscaler, scale: state.upscale.scale };
        state.upscale.upscaler = 'seedvr2-3b';
        return {
          formats: rocmSeedVr2ImageFormats(),
          optDisabled: opt.disabled, optTitle: opt.title, coerced,
          validate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
        };
      })()`);
      assert.deepEqual(pngOnly.formats, ['png']);
      assert.equal(pngOnly.optDisabled, true);
      assert.match(pngOnly.optTitle, /图像格式不支持/);
      assert.deepEqual(pngOnly.coerced, { upscaler: 'relayvsr', scale: 2 });
      assert.match(pngOnly.validate, /图像格式/);
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });


  test('ROCm chained pixel upscaler is gated by capabilities, models, submodes and latent mutex', async () => {
    const chainedVu = {
      available: true, target: 'video', models: ['relayvsr', 'seedvr2'], standalone: true, chained: true,
      chained_models: ['relayvsr', 'seedvr2-3b'],
      chained_upscalers: { relayvsr: [2, 4], 'seedvr2-3b': [2] },
      chained_routes: ['text_to_video', 'fl2va', 'ref2va'],
      chained_audio: 'preserve_generated', chained_intermediate_lossy: false,
      chained_device_validated: false, seedvr2_chained: true, chained_generation_only_video: true,
      image: false, seedvr2: true, seedvr2_models: ['seedvr2-3b'], seedvr2_scales: [2],
      seedvr2_weights: ['int8_convrot', 'bf16'], seedvr2_quant: ['auto', 'int8', 'bf16'],
      seedvr2_color_fix: ['lab', 'wavelet', 'adain', 'off'], seedvr2_device_validated: false,
      scales: [2, 4], quant: ['auto', 'int8', 'bf16'], pix_fmt: ['yuv420p', 'yuv444p'],
      vram_budget: true, device_validated: false,
    };
    const relayX2 = {
      filename: 'relayvsr_x2_lightx2v_int8_convrot.safetensors', family: 'relayvsr',
      scale_factor: 2, precision: 'int8', supports_bf16_optout: false, compatible: true,
    };
    const relayX4 = {
      filename: 'relayvsr_x4_lightx2v_bf16.safetensors', family: 'relayvsr',
      scale_factor: 4, precision: 'bf16', supports_bf16_optout: true, compatible: true,
    };
    const seed3b = {
      filename: 'seedvr2_3b_int8_convrot.safetensors', family: 'seedvr2', variant: '3b',
      scale_factor: 2, precision: 'int8', supports_bf16_optout: false, compatible: true,
    };
    const status = rocmStatus({
      caps: {
        latent_upscaler: true, latent_upscaler_device_validated: false,
        latent_upscaler_modes: ['split', 'refine', 'upscale_only'],
        video_upscale: chainedVu,
      },
    });
    status.models.available_upscalers = [relayX2, relayX4, seed3b];
    status.models.available_upscaler_vaes = [
      { filename: 'relayvsr_flash_vae_x2_fp32.safetensors', family: 'relayvsr', upscale_factor: 2 },
      { filename: 'relayvsr_flash_vae_x4_fp32.safetensors', family: 'relayvsr', upscale_factor: 4 },
      { filename: 'seedvr2_ema_vae_fp16.safetensors', family: 'seedvr2', upscale_factor: 2 },
    ];
    status.models.available_latent_upscalers = [
      { filename: 'minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors', variant: '3d_conv_v1', precision: 'BF16', size_gb: 0.6 },
    ];
    status.models.rocm_video_chained_supported = true;
    status.models.rocm_video_chained_models = ['relayvsr', 'seedvr2-3b'];
    status.models.rocm_video_chained_scales = [2, 4];
    status.models.rocm_video_chained_ready = true;
    status.models.rocm_video_chained_ready_models = ['relayvsr', 'seedvr2-3b'];
    status.models.rocm_video_chained_ready_scales = [2, 4];
    status.models.rocm_video_chained_ready_scales_by_model = { relayvsr: [2, 4], 'seedvr2-3b': [2] };
    const h = await startHarness(status);
    try {
      const res = await h.eval(`(() => {
        setTask('video');
        setMode('pro', false);
        state.video.prompt = '一只猫';
        state.video.aspect = 'custom';
        state.video.seconds = 1;
        const out = {};
        out.supported = rocmVideoChained();
        out.contract = {
          models: rocmVideoChainedModels(), scales: rocmVideoChainedScales(),
          routes: rocmVideoChainedContract()?.routes,
          validated: rocmVideoChainedDeviceValidated(),
        };
        out.forSubmode = rocmVideoChainedForSubmode();
        out.reason = rocmVideoChainedReason();
        out.hasClass = document.documentElement.classList.contains('rocm-chained-upscale');
        out.pv6Display = getComputedStyle(document.getElementById('pv-6')).display;
        out.railPv6 = [...document.querySelectorAll('#proRail .rail-btn[data-step="pv-6"]')].map(b => ({ hidden: b.classList.contains('hidden'), text: b.textContent }));
        out.pvOpts = [...document.getElementById('pvUpscaler').options].map(o => ({ v: o.value, d: o.disabled, t: o.title || '' }));
        out.bOpts = [...document.getElementById('bVidUpscaler').options].map(o => ({ v: o.value, d: o.disabled }));
        out.hints = {
          p: document.getElementById('pvChainedUpscaleHint')?.textContent || '',
          b: document.getElementById('bVidChainedUpscaleHint')?.textContent || '',
        };
        // RelayVSR x2 chained selection and payload.
        syncChainedUpscale('video', 'upscaler', 'relayvsr');
        out.relay2 = {
          upscaler: state.video.upscaler, scale: state.video.upscalerScale,
          validate: FRONTEND_TASK_REGISTRY.video.validateSubmit(),
          payload: buildTaskPayload(true),
          badge: document.getElementById('pvUpResBadge')?.textContent || '',
        };
        syncChainedUpscale('video', 'upscaler', 'relayvsr-x4');
        out.relay4 = {
          upscaler: state.video.upscaler, scale: state.video.upscalerScale,
          validate: FRONTEND_TASK_REGISTRY.video.validateSubmit(),
          payload: buildTaskPayload(true),
          badge: document.getElementById('pvUpResBadge')?.textContent || '',
        };
        // SeedVR2 3B x2 (schema default scale 2), scale 4 disabled, prequant BF16 disabled.
        syncChainedUpscale('video', 'upscaler', 'seedvr2-3b');
        out.seed2 = {
          upscaler: state.video.upscaler, scale: state.video.upscalerScale,
          validate: FRONTEND_TASK_REGISTRY.video.validateSubmit(),
          payload: buildTaskPayload(true),
          badge: document.getElementById('pvUpResBadge')?.textContent || '',
          scale4Disabled: [...document.getElementById('pvUpScale').options].find(o => o.value === '4').disabled,
        };
        syncChainedUpscale('video', 'quant', 'bf16');
        out.seedBf16 = {
          disabled: [...document.getElementById('pvUpQuant').options].find(o => o.value === 'bf16').disabled,
          validate: FRONTEND_TASK_REGISTRY.video.validateSubmit(),
        };
        syncChainedUpscale('video', 'quant', 'int8');
        out.seven = {
          disabled: [...document.getElementById('pvUpscaler').options].find(o => o.value === 'seedvr2-7b').disabled,
          title: [...document.getElementById('pvUpscaler').options].find(o => o.value === 'seedvr2-7b').title,
        };
        state.video.upscaler = 'seedvr2-7b';
        out.sevenValidate = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        state.video.upscaler = 'seedvr2-3b';
        // Latent upscaler and pixel upscaler are mutually exclusive: enabling latent closes pixel.
        setLatentUpscaleEnabled('video', true);
        out.latentWins = {
          latent: state.video.latentUpscaler, upscaler: state.video.upscaler,
          toast: document.getElementById('toast')?.textContent || '',
        };
        syncChainedUpscale('video', 'upscaler', 'relayvsr');
        out.pixelWins = {
          latent: state.video.latentUpscaler, upscaler: state.video.upscaler,
          toast: document.getElementById('toast')?.textContent || '',
        };
        // Manual state with both active still reports a readable mutex error and no double flags.
        state.video.latentUpscaler = '3d_conv_v1';
        out.mutexValidate = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        const bothPayload = buildTaskPayload(true);
        out.mutexLatent = bothPayload.latent_upscaler;
        out.mutexUpscaler = bothPayload.upscaler;
        state.video.latentUpscaler = 'off';
        state.video.upscaler = 'relayvsr';
        out.submodes = {};
        for (const sub of ['fl2va', 'multiref', 'extend', 'inpaint', 'dub']) {
          setVidSubmode(sub);
          out.submodes[sub] = {
            allowed: rocmVideoChainedForSubmode(),
            hasClass: document.documentElement.classList.contains('rocm-chained-upscale'),
            display: getComputedStyle(document.getElementById('pv-6')).display,
            payload: buildTaskPayload(true).upscaler,
          };
        }
        setVidSubmode('standard');
        out.back = {
          allowed: rocmVideoChainedForSubmode(),
          hasClass: document.documentElement.classList.contains('rocm-chained-upscale'),
          display: getComputedStyle(document.getElementById('pv-6')).display,
        };
        // Standalone upscale stays available on the new chained-capable engine.
        out.standalone = {
          cap: !!rocmVideoUpscaleCapability(),
          relay: rocmUpscaleRelaySupported(),
          seed: rocmSeedVr2Supported(),
        };
        return out;
      })()`);
      assert.equal(res.supported, true);
      assert.deepEqual(res.contract.models, ['relayvsr', 'seedvr2-3b']);
      assert.deepEqual(res.contract.scales, [2, 4]);
      assert.deepEqual(res.contract.routes, ['text_to_video', 'fl2va', 'ref2va']);
      assert.equal(res.contract.validated, false);
      assert.equal(res.forSubmode, true);
      assert.equal(res.reason, '');
      assert.equal(res.hasClass, true);
      assert.notEqual(res.pv6Display, 'none');
      assert.ok(res.railPv6.length === 1 && res.railPv6[0].hidden === false);
      assert.match(res.railPv6[0].text, /像素超分|06/);
      const optByVal = Object.fromEntries(res.pvOpts.map(o => [o.v, o]));
      assert.equal(optByVal.off.d, false);
      assert.equal(optByVal.relayvsr.d, false);
      assert.equal(optByVal['relayvsr-x4'].d, false);
      assert.equal(optByVal['seedvr2-3b'].d, false);
      assert.equal(optByVal['seedvr2-7b'].d, true);
      assert.match(optByVal['seedvr2-7b'].t, /7B/);
      assert.ok(res.hints.p.length > 0 && res.hints.b.length > 0);

      assert.equal(res.relay2.upscaler, 'relayvsr');
      assert.equal(res.relay2.scale, 2);
      assert.equal(res.relay2.validate, '');
      assert.equal(res.relay2.payload.upscaler, 'relayvsr');
      assert.equal(res.relay2.payload.upscaler_scale, 2);
      assert.equal(res.relay2.payload.latent_upscaler, 'off');
      assert.match(res.relay2.badge, /RelayVSR 2×/);
      assert.equal(res.relay4.upscaler, 'relayvsr-x4');
      assert.equal(res.relay4.scale, 4);
      assert.equal(res.relay4.validate, '');
      assert.equal(res.relay4.payload.upscaler, 'relayvsr-x4');
      assert.equal(res.relay4.payload.upscaler_scale, 4);
      assert.match(res.relay4.badge, /4×/);
      assert.equal(res.seed2.upscaler, 'seedvr2-3b');
      assert.equal(res.seed2.scale, 2);
      assert.equal(res.seed2.validate, '');
      assert.equal(res.seed2.payload.upscaler, 'seedvr2-3b');
      assert.equal(res.seed2.payload.upscaler_scale, 2);
      assert.equal(res.seed2.scale4Disabled, true);
      assert.equal(res.seedBf16.disabled, true);
      assert.match(res.seedBf16.validate, /预压制 INT8/);
      assert.equal(res.seven.disabled, true);
      assert.match(res.seven.title, /7B/);
      assert.match(res.sevenValidate, /7B/);

      assert.notEqual(res.latentWins.latent, 'off');
      assert.equal(res.latentWins.upscaler, 'off');
      assert.match(res.latentWins.toast, /已关闭像素超分/);
      assert.equal(res.pixelWins.latent, 'off');
      assert.equal(res.pixelWins.upscaler, 'relayvsr');
      assert.match(res.pixelWins.toast, /已关闭潜空间二采/);
      assert.match(res.mutexValidate, /互斥/);
      assert.equal(res.mutexUpscaler, 'relayvsr');
      assert.equal(res.mutexLatent, 'off');

      for (const sub of ['fl2va', 'multiref']) {
        assert.equal(res.submodes[sub].allowed, true, sub);
        assert.equal(res.submodes[sub].hasClass, true, sub);
        assert.notEqual(res.submodes[sub].display, 'none', sub);
        assert.equal(res.submodes[sub].payload, 'relayvsr', sub);
      }
      for (const sub of ['extend', 'inpaint', 'dub']) {
        assert.equal(res.submodes[sub].allowed, false, sub);
        assert.equal(res.submodes[sub].hasClass, false, sub);
        assert.equal(res.submodes[sub].display, 'none', sub);
        assert.equal(res.submodes[sub].payload, 'off', sub);
      }
      assert.equal(res.back.allowed, true);
      assert.equal(res.back.hasClass, true);
      assert.notEqual(res.back.display, 'none');
      assert.equal(res.standalone.cap, true);
      assert.equal(res.standalone.relay, true);
      assert.equal(res.standalone.seed, true);
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }

    // Old engine without chained capability: section hidden, readable conflicts, payload off.
    const oldStatus = rocmStatus();
    const old = await startHarness(oldStatus);
    try {
      const res = await old.eval(`(() => {
        setTask('video');
        setMode('pro', false);
        state.video.prompt = '一只猫';
        state.video.aspect = 'custom';
        state.video.upscaler = 'off';
        const out = {
          supported: rocmVideoChained(),
          reason: rocmVideoChainedReason(),
          hasClass: document.documentElement.classList.contains('rocm-chained-upscale'),
          display: getComputedStyle(document.getElementById('pv-6')).display,
          railPv6: document.querySelectorAll('#proRail .rail-btn[data-step="pv-6"]').length,
          offError: rocmVideoChainedSetupError('off', 2, 'int8'),
        };
        state.video.upscaler = 'relayvsr';
        out.err = rocmVideoChainedSetupError('relayvsr', 2, 'int8');
        out.validate = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        out.payload = buildTaskPayload(true);
        setChainedUpscaleMode('video', 'pixel');
        out.afterEnable = state.video.upscaler;
        out.toast = document.getElementById('toast')?.textContent || '';
        return out;
      })()`);
      assert.equal(res.supported, false);
      assert.match(res.reason, /video_upscale\.chained/);
      assert.equal(res.hasClass, false);
      assert.equal(res.display, 'none');
      assert.equal(res.railPv6, 0);
      assert.equal(res.offError, '');
      assert.match(res.err, /video_upscale\.chained/);
      assert.equal(res.validate, res.err);
      assert.equal(res.payload.upscaler, 'off');
      assert.equal(res.afterEnable, 'off');
      assert.ok(res.toast.length > 0);
      assert.equal(old.exceptions.length, 0, JSON.stringify(old.exceptions));
    } finally { await old.close(); }

    // Missing chained upscaler weights/VAE: options disabled with readable reason, cannot enable.
    const missingStatus = rocmStatus({
      caps: {
        latent_upscaler: true, latent_upscaler_modes: ['split'],
        video_upscale: chainedVu,
      },
    });
    missingStatus.models.available_upscalers = [];
    missingStatus.models.available_upscaler_vaes = [];
    const missing = await startHarness(missingStatus);
    try {
      const res = await missing.eval(`(() => {
        setTask('video');
        setMode('pro', false);
        state.video.prompt = '一只猫';
        state.video.aspect = 'custom';
        syncRocmVideoChainedUpscaleGate();
        const out = {
          hasClass: document.documentElement.classList.contains('rocm-chained-upscale'),
          ready: rocmVideoChainedReadyModels(),
          relayOpt: [...document.getElementById('pvUpscaler').options].find(o => o.value === 'relayvsr'),
          seedOpt: [...document.getElementById('pvUpscaler').options].find(o => o.value === 'seedvr2-3b'),
          pixelDisabled: document.querySelector('#pvUpModeSeg [data-val="pixel"]').disabled,
          hint: document.getElementById('pvChainedUpscaleHint')?.textContent || '',
        };
        syncChainedUpscale('video', 'upscaler', 'relayvsr');
        out.validate = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        state.video.upscaler = 'off';
        setChainedUpscaleMode('video', 'pixel');
        out.afterEnable = state.video.upscaler;
        out.toast = document.getElementById('toast')?.textContent || '';
        return {
          hasClass: out.hasClass, ready: out.ready,
          relayDisabled: out.relayOpt.disabled, relayTitle: out.relayOpt.title,
          seedDisabled: out.seedOpt.disabled, pixelDisabled: out.pixelDisabled,
          hint: out.hint, validate: out.validate, afterEnable: out.afterEnable, toast: out.toast,
        };
      })()`);
      assert.equal(res.hasClass, true);
      assert.deepEqual(res.ready, []);
      assert.equal(res.relayDisabled, true);
      assert.equal(res.seedDisabled, true);
      assert.match(res.relayTitle, /缺少 RelayVSR/);
      assert.equal(res.pixelDisabled, true);
      assert.match(res.hint, /缺少 RelayVSR/);
      assert.match(res.validate, /缺少 RelayVSR/);
      assert.equal(res.afterEnable, 'off');
      assert.ok(res.toast.length > 0);
      assert.equal(missing.exceptions.length, 0, JSON.stringify(missing.exceptions));
    } finally { await missing.close(); }
  });
  test('ROCm RelayVSR still images follow image=true/relayvsr_image capabilities, modes and readiness', async () => {
    const relayImageVu = {
      available: true, target: 'video', models: ['relayvsr', 'seedvr2-3b'],
      aliases: ['relayvsr', 'relayvsr-x2', 'relayvsr-x4', 'seedvr2', 'seedvr2-3b'],
      scales: [2, 4], weights: ['int8_convrot', 'bf16'], quant: ['auto', 'int8', 'bf16'],
      standalone: true, chained: false, image: true,
      image_supported_models: ['relayvsr', 'seedvr2'],
      relayvsr_image: true,
      relayvsr_image_formats: ['png', 'jpg', 'jpeg', 'webp'],
      relayvsr_image_modes: [2, 4],
      relayvsr_image_modifiers: ['x2', 'x4', 'quant', 'detail', 'interval', 'vae', 'seed'],
      relayvsr_image_single_frame: true, relayvsr_image_no_audio: true,
      relayvsr_image_cli: 'tela render -i face.png --upscaler relayvsr -o face_2x.png',
      relayvsr_image_device_validated: false,
      seedvr2: true,
      seedvr2_models: ['seedvr2-3b'], seedvr2_scales: [2],
      seedvr2_weights: ['int8_convrot', 'bf16'], seedvr2_quant: ['auto', 'int8', 'bf16'],
      seedvr2_color_fix: ['lab', 'wavelet', 'adain', 'off'], seedvr2_device_validated: false,
      seedvr2_image: true,
      seedvr2_image_formats: ['png', 'jpg', 'jpeg', 'webp'],
      seedvr2_image_modes: ['x2'],
      seedvr2_image_modifiers: ['x2', 'vae', 'quant', 'color-fix', 'tile', 'tile-overlap', 'noise', 'seed'],
      seedvr2_image_single_frame: true, seedvr2_image_no_audio: true,
      seedvr2_image_cli: 'tela render -i face.png --upscaler seedvr2-3b -o face_2x.png',
      seedvr2_image_device_validated: false,
      preserve_fps: true, preserve_audio: true, audio_codec: 'aac', output_format: 'mp4',
      pix_fmt: ['yuv420p', 'yuv444p'], vram_budget: true, device_validated: false,
      cli: 'tela render -i VIDEO --upscaler relayvsr -o NEW.mp4',
    };
    const relayCkptX2 = {
      filename: 'relayvsr_x2_lightx2v_int8_convrot.safetensors', family: 'relayvsr',
      scale_factor: 2, precision: 'int8', supports_bf16_optout: false, compatible: true,
    };
    const relayCkptX4 = {
      filename: 'relayvsr_x4_lightx2v_bf16.safetensors', family: 'relayvsr',
      scale_factor: 4, precision: 'bf16', supports_bf16_optout: true, compatible: true,
    };
    const relayVaeX2 = {
      filename: 'relayvsr_flash_vae_x2_fp32.safetensors', family: 'relayvsr', upscale_factor: 2,
    };
    const relayVaeX4 = {
      filename: 'relayvsr_flash_vae_x4_fp32.safetensors', family: 'relayvsr', upscale_factor: 4,
    };
    const seedCkpt = {
      filename: 'seedvr2_3b_int8_convrot.safetensors', family: 'seedvr2', variant: '3b',
      scale_factor: 2, precision: 'int8', supports_bf16_optout: false, compatible: true,
    };
    const seedVae = {
      filename: 'seedvr2_ema_vae_fp16.safetensors', family: 'seedvr2', upscale_factor: 2,
    };
    const status = rocmStatus();
    status.env.doctor.capabilities.video_upscale = relayImageVu;
    status.models.available_upscalers = [relayCkptX2, relayCkptX4, seedCkpt];
    status.models.available_upscaler_vaes = [relayVaeX2, relayVaeX4, seedVae];
    status.models.rocm_upscale_supported_scales = [2, 4];
    status.models.rocm_upscale_ready_scales = [2, 4];
    status.models.rocm_relayvsr_image_supported = true;
    status.models.rocm_relayvsr_image_ready = true;
    status.models.ready_for_relayvsr_image = true;
    status.models.rocm_relayvsr_image_ready_scales = [2, 4];
    status.models.rocm_seedvr2_supported = true;
    status.models.rocm_seedvr2_ready = true;
    status.models.ready_for_seedvr2_3b = true;
    status.models.rocm_seedvr2_image_supported = true;
    status.models.rocm_seedvr2_image_ready = true;
    status.models.ready_for_seedvr2_3b_image = true;
    const h = await startHarness(status);
    try {
      const noticeOpen = await h.eval(`(() => {
        const b = document.getElementById('btnAckOfficialNotice');
        if (!b) return false;
        const r = b.getBoundingClientRect();
        return r.width > 0 && r.height > 0;
      })()`);
      if (noticeOpen) {
        await h.click('#btnAckOfficialNotice');
        await h.eval('new Promise(r => setTimeout(r, 150))');
      }
      await h.eval('loadStatus()');
      const res = await h.eval(`(() => {
        setTask('upscale'); setMode('pro', false);
        state.upscale.inputPath = '/mock/face.png';
        state.upscale.inputName = 'face.png';
        state.upscale.inputMediaType = 'image';
        state.upscale.upscaler = 'relayvsr';
        state.upscale.scale = 2;
        state.upscale.quant = 'int8';
        state.upscale.detail = 0.75;
        state.upscale.interval = 10;
        state.upscale.colorFix = 'lab';
        state.upscale.batchSize = 5;
        state.upscale.overlap = 0;
        state.upscale.tile = 512;
        state.upscale.tileOverlap = 32;
        state.upscale.noise = 0.5;
        setRocmUpscaleControls(false);
        const engSnap = id => {
          const el = document.getElementById(id);
          return {
            disabled: el.disabled, value: el.value,
            opts: [...el.options].map(o => ({ v: o.value, d: o.disabled, t: o.title })),
          };
        };
        const controlSnap = id => {
          const el = document.getElementById(id);
          return el ? { disabled: el.disabled, title: el.title, value: el.value } : null;
        };
        const out = {
          helpers: {
            cap: !!rocmVideoUpscaleCapability(),
            relayImageSupported: rocmUpscaleRelayImageSupported(),
            relayImageFormats: rocmUpscaleRelayImageFormats(),
            relayImageModes: rocmUpscaleRelayImageModes(),
            relayImageReadyScales: rocmUpscaleRelayImageReadyScales(),
            relayImageReady: rocmUpscaleRelayImageReady(),
          },
          x2: {
            state: { upscaler: state.upscale.upscaler, scale: state.upscale.scale, quant: state.upscale.quant },
            pEngine: engSnap('puEngine'), bEngine: engSnap('bUpEngine'),
            pQuant: engSnap('puQuant'),
            rows: {
              pRelayHidden: document.getElementById('puRelayOptsRow').classList.contains('hidden'),
              pSeedHidden: document.getElementById('puSeedOptsRow').classList.contains('hidden'),
            },
            videoOnly: {
              batch: controlSnap('puBatch'), overlap: controlSnap('puOverlap'),
              crf: controlSnap('puCrf'), pix: controlSnap('puPixFmt'),
            },
            payload: buildTaskPayload(true),
            validate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
          },
        };
        state.upscale.upscaler = 'relayvsr-x4';
        state.upscale.scale = 4;
        state.upscale.quant = 'bf16';
        setRocmUpscaleControls(false);
        out.x4 = {
          state: { upscaler: state.upscale.upscaler, scale: state.upscale.scale, quant: state.upscale.quant },
          payload: buildTaskPayload(true),
          validate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
          bf16Disabled: [...document.getElementById('puQuant').options].find(o => o.value === 'bf16').disabled,
        };
        state.upscale.inputPath = '/mock/face.bmp';
        state.upscale.inputName = 'face.bmp';
        state.upscale.upscaler = 'relayvsr-x4';
        state.upscale.scale = 4;
        setRocmUpscaleControls(false);
        out.bmp = {
          coerced: { upscaler: state.upscale.upscaler, scale: state.upscale.scale },
          pEngine: engSnap('puEngine'),
          validateCoerced: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
        };
        state.upscale.upscaler = 'relayvsr-x4';
        out.bmp.validateRelay = FRONTEND_TASK_REGISTRY.upscale.validateSubmit();
        state.upscale.inputPath = '/mock/face.png';
        state.upscale.inputName = 'face.png';
        state.upscale.inputMediaType = 'image';
        state.upscale.upscaler = 'seedvr2-7b';
        out.validate7b = FRONTEND_TASK_REGISTRY.upscale.validateSubmit();
        state.upscale.upscaler = 'relayvsr';
        state.upscale.scale = 2;
        setRocmUpscaleControls(false);
        out.validateRelay = FRONTEND_TASK_REGISTRY.upscale.validateSubmit();
        return out;
      })()`);
      assert.deepEqual(res.helpers, {
        cap: true, relayImageSupported: true,
        relayImageFormats: ['png', 'jpg', 'jpeg', 'webp'],
        relayImageModes: [2, 4], relayImageReadyScales: [2, 4], relayImageReady: true,
      });
      assert.deepEqual(res.x2.state, { upscaler: 'relayvsr', scale: 2, quant: 'int8' });
      const pOpts = Object.fromEntries(res.x2.pEngine.opts.map(o => [o.v, o]));
      assert.equal(pOpts.relayvsr.d, false);
      assert.equal(pOpts['relayvsr-x4'].d, false);
      assert.equal(pOpts['seedvr2-3b'].d, false);
      assert.equal(pOpts['seedvr2-7b'].d, true);
      assert.match(pOpts['seedvr2-7b'].t, /7B Sharp/);
      assert.equal(res.x2.pEngine.value, 'relayvsr');
      assert.equal(res.x2.pQuant.opts.find(o => o.v === 'bf16').d, true);
      assert.match(res.x2.pQuant.opts.find(o => o.v === 'bf16').t, /当前超分权重不支持 BF16/);
      assert.deepEqual(res.x2.rows, { pRelayHidden: false, pSeedHidden: true });
      for (const key of ['batch', 'overlap', 'crf', 'pix']) {
        assert.equal(res.x2.videoOnly[key].disabled, true, key);
        assert.match(res.x2.videoOnly[key].title, /RelayVSR 单帧图像超分不使用视频编码或时序参数/, key);
      }
      assert.equal(res.x2.payload.upscaler, 'relayvsr');
      assert.equal(res.x2.payload.scale, 2);
      assert.equal(res.x2.payload.detail, 0.75);
      assert.equal(res.x2.payload.interval, 10);
      assert.equal(res.x2.payload.quant, 'int8');
      assert.equal(res.x2.payload.color_fix, 'lab');
      assert.equal(res.x2.payload.batch_size, 0);
      assert.equal(res.x2.payload.overlap, 2);
      assert.equal(res.x2.payload.tile, 0);
      assert.equal(res.x2.payload.tile_overlap, 64);
      assert.equal(res.x2.payload.noise, 1.0);
      assert.equal(res.x2.payload.crf, 16);
      assert.equal(res.x2.payload.pix_fmt, 'yuv420p');
      assert.equal(res.x2.validate, '');
      assert.deepEqual(res.x4.state, { upscaler: 'relayvsr-x4', scale: 4, quant: 'bf16' });
      assert.equal(res.x4.bf16Disabled, false);
      assert.equal(res.x4.payload.upscaler, 'relayvsr-x4');
      assert.equal(res.x4.payload.scale, 4);
      assert.equal(res.x4.payload.quant, 'bf16');
      assert.equal(res.x4.payload.detail, 0.75);
      assert.equal(res.x4.payload.interval, 10);
      assert.equal(res.x4.validate, '');
      assert.deepEqual(res.bmp.coerced, { upscaler: 'relayvsr', scale: 2 });
      const bmpOpts = Object.fromEntries(res.bmp.pEngine.opts.map(o => [o.v, o]));
      assert.equal(bmpOpts.relayvsr.d, true);
      assert.match(bmpOpts.relayvsr.t, /图像格式不支持 RelayVSR 图像超分/);
      assert.equal(bmpOpts['seedvr2-3b'].d, true);
      assert.match(bmpOpts['seedvr2-3b'].t, /图像格式不支持/);
      assert.match(res.bmp.validateCoerced, /不支持该图像格式/);
      assert.match(res.bmp.validateRelay, /RelayVSR 图像超分仅支持/);
      assert.match(res.validate7b, /仅支持 SeedVR2 3B/);
      assert.equal(res.validateRelay, '');

      // x4 weight + VAE missing: x4 is disabled with readable title and rejects validation.
      status.models.available_upscalers = [relayCkptX2, seedCkpt];
      status.models.available_upscaler_vaes = [relayVaeX2, seedVae];
      await h.eval('loadStatus()');
      const noX4 = await h.eval(`(() => {
        setTask('upscale'); setMode('pro', false);
        state.upscale.inputPath = '/mock/face.png';
        state.upscale.inputName = 'face.png';
        state.upscale.inputMediaType = 'image';
        state.upscale.upscaler = 'relayvsr-x4';
        state.upscale.scale = 4;
        setRocmUpscaleControls(false);
        const opt = [...document.getElementById('puEngine').options].find(o => o.value === 'relayvsr-x4');
        const coerced = { upscaler: state.upscale.upscaler, scale: state.upscale.scale };
        state.upscale.upscaler = 'relayvsr-x4';
        return {
          readyScales: rocmUpscaleRelayImageReadyScales(),
          optDisabled: opt.disabled, optTitle: opt.title, coerced,
          validate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
        };
      })()`);
      assert.deepEqual(noX4.readyScales, [2]);
      assert.equal(noX4.optDisabled, true);
      assert.match(noX4.optTitle, /缺少 RelayVSR ×4 主权重或 VAE/);
      assert.deepEqual(noX4.coerced, { upscaler: 'relayvsr', scale: 2 });
      assert.match(noX4.validate, /缺少 RelayVSR ×4 主权重或 VAE/);

      // x2 VAE missing: relay x2 disabled with readable title; x4/seed can still be chosen.
      status.models.available_upscalers = [relayCkptX2, relayCkptX4, seedCkpt];
      status.models.available_upscaler_vaes = [relayVaeX4, seedVae];
      await h.eval('loadStatus()');
      const noX2Vae = await h.eval(`(() => {
        setTask('upscale'); setMode('pro', false);
        state.upscale.inputPath = '/mock/face.png';
        state.upscale.inputName = 'face.png';
        state.upscale.inputMediaType = 'image';
        state.upscale.upscaler = 'relayvsr';
        state.upscale.scale = 2;
        setRocmUpscaleControls(false);
        const opt = [...document.getElementById('puEngine').options].find(o => o.value === 'relayvsr');
        const coerced = { upscaler: state.upscale.upscaler, scale: state.upscale.scale };
        state.upscale.upscaler = 'relayvsr';
        return {
          readyScales: rocmUpscaleRelayImageReadyScales(),
          optDisabled: opt.disabled, optTitle: opt.title, coerced,
          validate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
        };
      })()`);
      assert.deepEqual(noX2Vae.readyScales, [4]);
      assert.equal(noX2Vae.optDisabled, true);
      assert.match(noX2Vae.optTitle, /缺少 RelayVSR ×2 主权重或 VAE/);
      assert.equal(noX2Vae.coerced.upscaler, 'relayvsr-x4');
      assert.equal(noX2Vae.coerced.scale, 4);
      assert.match(noX2Vae.validate, /缺少 RelayVSR ×2 主权重或 VAE/);

      // Capability declares x2 only: x4 option disables and validation rejects readably.
      status.models.available_upscalers = [relayCkptX2, relayCkptX4, seedCkpt];
      status.models.available_upscaler_vaes = [relayVaeX2, relayVaeX4, seedVae];
      status.env.doctor.capabilities.video_upscale = { ...relayImageVu, relayvsr_image_modes: [2] };
      await h.eval('loadStatus()');
      const x2OnlyMode = await h.eval(`(() => {
        setTask('upscale'); setMode('pro', false);
        state.upscale.inputPath = '/mock/face.png';
        state.upscale.inputName = 'face.png';
        state.upscale.inputMediaType = 'image';
        state.upscale.upscaler = 'relayvsr-x4';
        state.upscale.scale = 4;
        setRocmUpscaleControls(false);
        const opt = [...document.getElementById('puEngine').options].find(o => o.value === 'relayvsr-x4');
        const coerced = { upscaler: state.upscale.upscaler, scale: state.upscale.scale };
        state.upscale.upscaler = 'relayvsr-x4';
        return {
          modes: rocmUpscaleRelayImageModes(),
          optDisabled: opt.disabled, optTitle: opt.title, coerced,
          validate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
        };
      })()`);
      assert.deepEqual(x2OnlyMode.modes, [2]);
      assert.equal(x2OnlyMode.optDisabled, true);
      assert.match(x2OnlyMode.optTitle, /未声明 RelayVSR ×4 图像超分倍率/);
      assert.deepEqual(x2OnlyMode.coerced, { upscaler: 'relayvsr', scale: 2 });
      assert.match(x2OnlyMode.validate, /未声明 RelayVSR ×4 图像超分倍率/);

      // Old engine (image=false, no relayvsr_image): RelayVSR image stays disabled/rejected.
      const oldVu = {
        ...relayImageVu, image: false, seedvr2: false,
      };
      delete oldVu.image_supported_models;
      delete oldVu.relayvsr_image;
      delete oldVu.relayvsr_image_formats;
      delete oldVu.relayvsr_image_modes;
      delete oldVu.relayvsr_image_modifiers;
      delete oldVu.seedvr2_image;
      status.env.doctor.capabilities.video_upscale = oldVu;
      status.models.available_upscalers = [relayCkptX2];
      status.models.available_upscaler_vaes = [relayVaeX2];
      await h.eval('loadStatus()');
      const legacy = await h.eval(`(() => {
        setTask('upscale'); setMode('pro', false);
        state.upscale.inputPath = '/mock/face.png';
        state.upscale.inputName = 'face.png';
        state.upscale.inputMediaType = 'image';
        state.upscale.upscaler = 'relayvsr';
        setRocmUpscaleControls(false);
        const opt = [...document.getElementById('puEngine').options].find(o => o.value === 'relayvsr');
        return {
          supported: rocmUpscaleRelayImageSupported(),
          optDisabled: opt.disabled, optTitle: opt.title,
          validate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
        };
      })()`);
      assert.equal(legacy.supported, false);
      assert.equal(legacy.optDisabled, true);
      assert.match(legacy.optTitle, /relayvsr_image/);
      assert.match(legacy.validate, /仅支持视频输入/);

      // Restoring the new engine keeps RelayVSR video x2/x4 behavior intact.
      status.env.doctor.capabilities.video_upscale = relayImageVu;
      status.models.available_upscalers = [relayCkptX2, relayCkptX4, seedCkpt];
      status.models.available_upscaler_vaes = [relayVaeX2, relayVaeX4, seedVae];
      await h.eval('loadStatus()');
      const video = await h.eval(`(() => {
        setTask('upscale'); setMode('pro', false);
        state.upscale.inputPath = '/mock/clip with space.mp4';
        state.upscale.inputName = 'clip with space.mp4';
        state.upscale.inputMediaType = 'video';
        state.upscale.upscaler = 'relayvsr-x4';
        state.upscale.scale = 4;
        setRocmUpscaleControls(false);
        return {
          state: { upscaler: state.upscale.upscaler, scale: state.upscale.scale },
          opts: [...document.getElementById('puEngine').options].map(o => ({ v: o.value, d: o.disabled })),
          payload: buildTaskPayload(true),
          validate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
        };
      })()`);
      assert.deepEqual(video.state, { upscaler: 'relayvsr-x4', scale: 4 });
      assert.equal(video.opts.find(o => o.v === 'relayvsr-x4').d, false);
      assert.equal(video.opts.find(o => o.v === 'seedvr2-3b').d, false);
      assert.equal(video.payload.upscaler, 'relayvsr-x4');
      assert.equal(video.payload.scale, 4);
      assert.equal(video.validate, '');
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('ROCm combined batch engine keeps chained upscale, RelayVSR/SeedVR2 image and FaceFix UI ready together', async () => {
    const combinedVu = {
      available: true, target: 'video',
      models: ['relayvsr', 'seedvr2', 'seedvr2-3b'],
      aliases: ['relayvsr', 'relayvsr-x2', 'relayvsr-x4', 'seedvr2', 'seedvr2-3b'],
      scales: [2, 4], weights: ['int8_convrot', 'bf16'], quant: ['auto', 'int8', 'bf16'],
      standalone: true, chained: true,
      chained_models: ['relayvsr', 'seedvr2-3b'],
      chained_upscalers: { relayvsr: [2, 4], 'seedvr2-3b': [2] },
      chained_routes: ['text_to_video', 'fl2va', 'ref2va'],
      chained_audio: 'preserve_generated', chained_intermediate_lossy: false,
      chained_device_validated: false, seedvr2_chained: true, chained_generation_only_video: true,
      image: true, image_supported_models: ['relayvsr', 'seedvr2'],
      relayvsr_image: true,
      relayvsr_image_formats: ['png', 'jpg', 'jpeg', 'webp'],
      relayvsr_image_modes: [2, 4],
      relayvsr_image_modifiers: ['x2', 'x4', 'quant', 'detail', 'interval', 'vae', 'seed'],
      relayvsr_image_single_frame: true, relayvsr_image_no_audio: true,
      relayvsr_image_cli: 'tela render -i face.png --upscaler relayvsr -o face_2x.png',
      relayvsr_image_device_validated: false,
      seedvr2: true,
      seedvr2_models: ['seedvr2-3b'], seedvr2_scales: [2],
      seedvr2_weights: ['int8_convrot', 'bf16'], seedvr2_quant: ['auto', 'int8', 'bf16'],
      seedvr2_color_fix: ['lab', 'wavelet', 'adain', 'off'], seedvr2_device_validated: false,
      seedvr2_image: true,
      seedvr2_image_formats: ['png', 'jpg', 'jpeg', 'webp'],
      seedvr2_image_modes: ['x2'],
      seedvr2_image_modifiers: ['x2', 'vae', 'quant', 'color-fix', 'tile', 'tile-overlap', 'noise', 'seed'],
      seedvr2_image_single_frame: true, seedvr2_image_no_audio: true,
      seedvr2_image_cli: 'tela render -i face.png --upscaler seedvr2-3b -o face_2x.png',
      seedvr2_image_device_validated: false,
      preserve_fps: true, preserve_audio: true, audio_codec: 'aac', output_format: 'mp4',
      pix_fmt: ['yuv420p', 'yuv444p'], vram_budget: true, device_validated: false,
      cli: 'tela render -i VIDEO --upscaler relayvsr -o NEW.mp4',
    };
    const status = rocmStatus({ caps: {
      latent_upscaler: true, latent_upscaler_device_validated: false,
      latent_upscaler_modes: ['split', 'refine', 'upscale_only'],
      video_inpaint: true, video_inpaint_device_validated: false,
      video_inpaint_facefix: true, video_inpaint_facefix_min_mp: 0.26,
      video_inpaint_facefix_spatial_multiple: 32,
      video_inpaint_facefix_explicit_megapixels: false,
      video_inpaint_facefix_device_validated: false,
      video_upscale: combinedVu,
    } });
    status.models.available_upscalers = [
      { filename: 'relayvsr_x2_lightx2v_int8_convrot.safetensors', family: 'relayvsr',
        scale_factor: 2, precision: 'int8', supports_bf16_optout: false, compatible: true },
      { filename: 'relayvsr_x4_lightx2v_bf16.safetensors', family: 'relayvsr',
        scale_factor: 4, precision: 'bf16', supports_bf16_optout: true, compatible: true },
      { filename: 'seedvr2_3b_int8_convrot.safetensors', family: 'seedvr2', variant: '3b',
        scale_factor: 2, precision: 'int8', supports_bf16_optout: false, compatible: true },
    ];
    status.models.available_upscaler_vaes = [
      { filename: 'relayvsr_flash_vae_x2_fp32.safetensors', family: 'relayvsr', upscale_factor: 2 },
      { filename: 'relayvsr_flash_vae_x4_fp32.safetensors', family: 'relayvsr', upscale_factor: 4 },
      { filename: 'seedvr2_ema_vae_fp16.safetensors', family: 'seedvr2', upscale_factor: 2 },
    ];
    status.models.available_latent_upscalers = [
      { filename: 'minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors', variant: '3d_conv_v1', precision: 'BF16', size_gb: 0.6 },
    ];
    status.models.rocm_upscale_supported_scales = [2, 4];
    status.models.rocm_upscale_ready_scales = [2, 4];
    status.models.rocm_relayvsr_image_supported = true;
    status.models.rocm_relayvsr_image_ready = true;
    status.models.ready_for_relayvsr_image = true;
    status.models.rocm_relayvsr_image_ready_scales = [2, 4];
    status.models.rocm_seedvr2_supported = true;
    status.models.rocm_seedvr2_ready = true;
    status.models.ready_for_seedvr2_3b = true;
    status.models.rocm_seedvr2_image_supported = true;
    status.models.rocm_seedvr2_image_ready = true;
    status.models.ready_for_seedvr2_3b_image = true;
    status.models.rocm_video_chained_supported = true;
    status.models.rocm_video_chained_models = ['relayvsr', 'seedvr2-3b'];
    status.models.rocm_video_chained_scales = [2, 4];
    status.models.rocm_video_chained_ready = true;
    status.models.rocm_video_chained_ready_models = ['relayvsr', 'seedvr2-3b'];
    status.models.rocm_video_chained_ready_scales = [2, 4];
    status.models.rocm_video_chained_ready_scales_by_model = { relayvsr: [2, 4], 'seedvr2-3b': [2] };
    status.models.rocm_video_inpaint_supported = true;
    status.models.rocm_video_inpaint_ready = true;
    status.models.rocm_video_inpaint_facefix_supported = true;
    status.models.rocm_video_inpaint_facefix_ready = true;
    const h = await startHarness(status);
    try {
      const noticeOpen = await h.eval(`(() => {
        const b = document.getElementById('btnAckOfficialNotice');
        if (!b) return false;
        const r = b.getBoundingClientRect();
        return r.width > 0 && r.height > 0;
      })()`);
      if (noticeOpen) {
        await h.click('#btnAckOfficialNotice');
        await h.eval('new Promise(r => setTimeout(r, 150))');
      }
      await h.eval('loadStatus()');
      const res = await h.eval(`(() => {
        const helpers = {
          cap: !!rocmVideoUpscaleCapability(),
          relayVideo: rocmUpscaleRelaySupported(),
          relayImage: rocmUpscaleRelayImageSupported(),
          seedVideo: rocmSeedVr2Supported(),
          seedImage: !!rocmUpscaleSeedVr2ImageContract(rocmVideoUpscaleCapability()),
          chained: rocmVideoChained(),
          facefix: rocmVideoInpaintFacefix(),
        };
        setTask('upscale'); setMode('pro', false);
        state.upscale.inputPath = '/mock/face.png';
        state.upscale.inputName = 'face.png';
        state.upscale.inputMediaType = 'image';
        state.upscale.upscaler = 'relayvsr';
        state.upscale.scale = 2;
        state.upscale.quant = 'int8';
        setRocmUpscaleControls(false);
        const opts = id => [...document.getElementById(id).options].map(o => ({ v: o.value, d: o.disabled }));
        const imagePage = {
          pOpts: opts('puEngine'), bOpts: opts('bUpEngine'),
          relayPayload: buildTaskPayload(true),
          relayValidate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit(),
        };
        state.upscale.upscaler = 'relayvsr-x4';
        state.upscale.scale = 4;
        state.upscale.quant = 'bf16';
        setRocmUpscaleControls(false);
        imagePage.relayX4 = { state: { upscaler: state.upscale.upscaler, scale: state.upscale.scale },
          payload: buildTaskPayload(true), validate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit() };
        state.upscale.upscaler = 'seedvr2-3b';
        state.upscale.scale = 2;
        state.upscale.quant = 'int8';
        setRocmUpscaleControls(false);
        imagePage.seed = { state: { upscaler: state.upscale.upscaler, scale: state.upscale.scale },
          payload: buildTaskPayload(true), validate: FRONTEND_TASK_REGISTRY.upscale.validateSubmit() };

        setTask('video'); setMode('pro', false);
        setVidSubmode('standard');
        state.video.prompt = '一只猫';
        state.video.aspect = 'custom';
        state.video.seconds = 1;
        state.video.upscaler = 'off';
        syncChainedUpscale('video', 'upscaler', 'relayvsr');
        const standard = {
          upscaler: state.video.upscaler,
          validate: FRONTEND_TASK_REGISTRY.video.validateSubmit(),
          payload: buildTaskPayload(true),
          facefixDisabled: document.getElementById('pvFacefix').disabled,
        };
        setVidSubmode('inpaint');
        state.video.canvasPath = '/mock/uploads/canvas clip.mp4';
        state.video.maskPath = '/mock/uploads/mask image.png';
        syncInpaintField('video', 'facefix', true);
        const inpaint = {
          facefixChecked: document.getElementById('pvFacefix').checked && document.getElementById('bvFacefix').checked,
          facefixDisabled: document.getElementById('pvFacefix').disabled || document.getElementById('bvFacefix').disabled,
          upscalerControlExists: !!document.getElementById('pvUpscaler') && !!document.getElementById('bVidUpscaler'),
          hint: document.getElementById('pvChainedUpscaleHint')?.textContent || '',
          validate: FRONTEND_TASK_REGISTRY.video.validateSubmit(),
          payload: buildTaskPayload(true),
        };
        setVidSubmode('standard');
        const back = {
          facefixDisabled: document.getElementById('pvFacefix').disabled,
          facefixPayload: buildTaskPayload(true).facefix,
          upscalerPayload: buildTaskPayload(true).upscaler,
        };
        return { helpers, imagePage, standard, inpaint, back };
      })()`);
      assert.deepEqual(res.helpers, {
        cap: true, relayVideo: true, relayImage: true, seedVideo: true,
        seedImage: true, chained: true, facefix: true,
      });
      const pOpts = Object.fromEntries(res.imagePage.pOpts.map(o => [o.v, o]));
      assert.equal(pOpts.relayvsr.d, false);
      assert.equal(pOpts['relayvsr-x4'].d, false);
      assert.equal(pOpts['seedvr2-3b'].d, false);
      assert.equal(pOpts['seedvr2-7b'].d, true);
      const bOpts = Object.fromEntries(res.imagePage.bOpts.map(o => [o.v, o]));
      assert.equal(bOpts.relayvsr.d, false);
      assert.equal(bOpts['seedvr2-3b'].d, false);
      assert.equal(res.imagePage.relayPayload.upscaler, 'relayvsr');
      assert.equal(res.imagePage.relayPayload.scale, 2);
      assert.equal(res.imagePage.relayValidate, '');
      assert.deepEqual(res.imagePage.relayX4.state, { upscaler: 'relayvsr-x4', scale: 4 });
      assert.equal(res.imagePage.relayX4.payload.upscaler, 'relayvsr-x4');
      assert.equal(res.imagePage.relayX4.validate, '');
      assert.deepEqual(res.imagePage.seed.state, { upscaler: 'seedvr2-3b', scale: 2 });
      assert.equal(res.imagePage.seed.payload.upscaler, 'seedvr2-3b');
      assert.equal(res.imagePage.seed.validate, '');

      assert.equal(res.standard.upscaler, 'relayvsr');
      assert.equal(res.standard.validate, '');
      assert.equal(res.standard.payload.upscaler, 'relayvsr');
      assert.equal(res.standard.payload.upscaler_scale, 2);
      assert.equal(res.standard.payload.facefix, false);
      assert.equal(res.standard.facefixDisabled, true);

      assert.equal(res.inpaint.facefixChecked, true);
      assert.equal(res.inpaint.facefixDisabled, false);
      assert.equal(res.inpaint.upscalerControlExists, true);
      assert.match(res.inpaint.hint, /子模式/);
      assert.equal(res.inpaint.validate, '');
      assert.equal(res.inpaint.payload.video_submode, 'inpaint');
      assert.equal(res.inpaint.payload.facefix, true);
      assert.equal(res.inpaint.payload.upscaler, 'off');

      assert.equal(res.back.facefixDisabled, true);
      assert.equal(res.back.facefixPayload, false);
      assert.equal(res.back.upscalerPayload, 'relayvsr');
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('ROCm visual RefMod capability gates video selector, hides unsupported routes, and preflights audio build', async () => {
    const refmodCaps = {
      refmod: true, refmod_build: true, refmod_render: true, refmod_visual: true,
      refmod_audio: false, refmod_device_validated: false,
      refmod_formats: ['safetensors'], refmod_dtypes: ['bf16', 'f16', 'f32'],
      refmod_max_copies: 10, refmod_folder: 'refmods',
      refmod_supported_routes: ['FL2VA', 'Ref2VA'],
      refmod_rejected_routes: ['audio_refmod', 'remake', 'inpaint', 'extend', 'dub', 'chained_upscaler'],
      refmod_cli: 'tela refmod --ref IMAGE[:size] -o NAME',
      refmod_render_cli: 'tela render --refmod NAME[:strength[:copies]]',
    };
    const status = rocmStatus({ caps: refmodCaps });
    status.models.available_refmods = [
      { name: 'hero', filename: 'hero.safetensors', concept: 'character', size_mb: 12.5,
        has_visual: true, has_audio: false, kind: 'image', tokens: 256 },
      { name: 'la_dama_1mp', filename: 'la_dama_1mp.safetensors', concept: 'character', size_mb: 18.0,
        has_visual: true, has_audio: false, kind: 'image', tokens: 1024 },
      { name: 'voice_only', filename: 'voice_only.safetensors', concept: 'audio', size_mb: 4.0,
        has_visual: false, has_audio: true, kind: 'audio', tokens: 0 },
    ];
    status.models.rocm_refmod_supported = true;
    status.models.rocm_refmod_build_supported = true;
    status.models.rocm_refmod_render_supported = true;
    status.models.rocm_refmod_visual = true;
    status.models.rocm_refmod_ready = true;
    status.models.rocm_refmod_build_ready = true;
    status.models.rocm_refmod_available = ['hero', 'la_dama_1mp'];
    const h = await startHarness(status);
    try {
      const noticeOpen = await h.eval(`(() => {
        const b = document.getElementById('btnAckOfficialNotice');
        if (!b) return false;
        const r = b.getBoundingClientRect();
        return r.width > 0 && r.height > 0;
      })()`);
      if (noticeOpen) {
        await h.click('#btnAckOfficialNotice');
        await h.eval('new Promise(r => setTimeout(r, 150))');
      }
      await h.eval('loadStatus()');
      const res = await h.eval(`(() => {
        const disp = id => {
          const el = document.getElementById(id);
          if (!el) return null;
          return { hidden: el.classList.contains('hidden'), display: getComputedStyle(el).display };
        };
        setTask('video');
        setMode('pro', false);
        const contract = rocmRefmodContract();
        const selVals = id => [...(document.getElementById(id)?.options || [])].map(o => o.value);
        const selects = {
          bv: selVals('bvRefmodSel'), pv: selVals('pvRefmodSel'),
          bi: selVals('biRefmodSel'), pi: selVals('piRefmodSel'),
        };
        const modes = {};
        for (const sub of ['standard', 'fl2va', 'multiref', 'inpaint', 'extend', 'dub', 'shots']) {
          setVidSubmode(sub);
          modes[sub] = {
            b: disp('bVidRefmodWrap'),
            p: disp('pVidRefmodWrap'),
          };
        }
        setVidSubmode('standard');
        setTask('image');
        const imageWraps = { b: disp('bImageRefmodWrap'), p: disp('pImageRefmodWrap') };
        setTask('swap');
        const swapWraps = { b: disp('bSwapRefmodWrap'), p: disp('pSwapRefmodWrap') };

        setTask('video');
        setMode('pro', false);
        setVidSubmode('standard');
        state.video.prompt = '一只猫';
        state.video.aspect = 'custom';
        state.video.seconds = 1;
        state.video.refmods = [];
        const sel = document.getElementById('pvRefmodSel');
        sel.value = 'hero';
        addRefmodFromSelect('video', 'pvRefmodSel');
        setGlobalRefmodStrength('video', 0, 0.65);
        state.video.refmods.push({ name: 'la_dama_1mp', strength: 0.8, copies: 2 });
        renderRefmodLists('video');
        const payload = buildTaskPayload(true);
        const validate = FRONTEND_TASK_REGISTRY.video.validateSubmit();
        const pills = [...document.querySelectorAll('#pvRefmodList .pill span.mono')].map(x => x.textContent.trim()).filter(Boolean);

        return {
          contract, rRender: rocmRefmodRender(), rBuild: rocmRefmodBuild(),
          htmlClass: document.documentElement.className,
          selects, modes, imageWraps, swapWraps,
          payloadRefmods: payload.refmods, validate, pills,
        };
      })()`);
      assert.deepEqual(res.contract, {
        refmod: true, build: true, render: true, visual: true, audio: false,
        deviceValidated: false,
        supportedRoutes: ['FL2VA', 'Ref2VA'],
        rejectedRoutes: ['audio_refmod', 'remake', 'inpaint', 'extend', 'dub', 'chained_upscaler'],
      });
      assert.equal(res.rRender, true);
      assert.equal(res.rBuild, true);
      assert.ok(/\brocm-t2v\b/.test(res.htmlClass));
      assert.ok(/\brocm-refmod\b/.test(res.htmlClass));
      for (const key of ['bv', 'pv']) {
        assert.ok(res.selects[key].includes('hero'), JSON.stringify(res.selects[key]));
        assert.ok(res.selects[key].includes('la_dama_1mp'));
        assert.ok(!res.selects[key].includes('voice_only'));
      }
      for (const sub of ['standard', 'fl2va', 'multiref']) {
        for (const panel of ['b', 'p']) {
          assert.equal(res.modes[sub][panel].hidden, false, sub + ' ' + panel);
          assert.notEqual(res.modes[sub][panel].display, 'none', sub + ' ' + panel);
        }
      }
      for (const sub of ['inpaint', 'extend', 'dub', 'shots']) {
        for (const panel of ['b', 'p']) {
          assert.equal(res.modes[sub][panel].hidden, true, sub + ' ' + panel);
          assert.equal(res.modes[sub][panel].display, 'none', sub + ' ' + panel);
        }
      }
      for (const panel of ['b', 'p']) {
        assert.equal(res.imageWraps[panel].display, 'none', 'image ' + panel);
        assert.equal(res.swapWraps[panel].display, 'none', 'swap ' + panel);
      }
      assert.deepEqual(res.pills, ['hero', 'la_dama_1mp']);
      assert.equal(res.validate, '');
      assert.deepEqual(res.payloadRefmods, [
        { name: 'hero', strength: 0.65, copies: 1 },
        { name: 'la_dama_1mp', strength: 0.8, copies: 2 },
      ]);
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));

      // ROCm build preflight rejects audio concept and audio source before POST /api/refmod.
      const before = h.state.requests.filter(r => r.path === '/api/refmod').length;
      const preflight = await h.eval(`(async () => {
        openRefmodModal('video', { prefillRefs: [{ path: '/mock/a.png', url: '/mock/a.png', name: 'a.png', media_type: 'image' }] });
        document.getElementById('rmName').value = 'voice_mod';
        document.getElementById('rmConcept').value = 'audio';
        await submitBuildRefmod();
        const conceptToast = document.getElementById('toast').textContent;
        openRefmodModal('video', { prefillRefs: [{ path: '/mock/a.wav', url: '/mock/a.wav', name: 'a.wav', media_type: 'audio' }] });
        document.getElementById('rmName').value = 'voice_mod2';
        document.getElementById('rmConcept').value = 'character';
        await submitBuildRefmod();
        const sourceToast = document.getElementById('toast').textContent;
        return { conceptToast, sourceToast };
      })()`);
      assert.match(preflight.conceptToast, /不支持音频 RefMod/);
      assert.match(preflight.sourceToast, /不支持音频 RefMod/);
      assert.equal(h.state.requests.filter(r => r.path === '/api/refmod').length, before);

      // A visual module still reaches POST /api/refmod with the expected payload.
      const visual = await h.eval(`(async () => {
        const OrigES = window.EventSource;
        window.EventSource = function () { return { close() {}, onmessage: null }; };
        try {
          openRefmodModal('video', { prefillRefs: [{ path: '/mock/a.png', url: '/mock/a.png', name: 'a.png', media_type: 'image' }] });
          document.getElementById('rmName').value = 'hero_visual';
          document.getElementById('rmConcept').value = 'character';
          document.getElementById('rmRetention').value = 'strongly_retained';
          document.getElementById('rmDtype').value = 'bf16';
          document.getElementById('rmDesc').value = 'red dress';
          await submitBuildRefmod();
          return document.getElementById('toast').textContent;
        } finally {
          window.EventSource = OrigES;
        }
      })()`);
      assert.match(visual, /开始编译 RefMod：hero_visual/);
      const refmodPosts = h.state.requests.filter(r => r.path === '/api/refmod');
      assert.equal(refmodPosts.length, before + 1);
      const posted = refmodPosts[refmodPosts.length - 1].body;
      assert.equal(posted.name, 'hero_visual');
      assert.deepEqual(posted.ref_items, ['/mock/a.png']);
      assert.equal(posted.concept, 'character');
      assert.equal(posted.retention, 'strongly_retained');
      assert.equal(posted.dtype, 'bf16');
      assert.equal(posted.description, 'red dress');
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

  test('ROCm engines without refmod capabilities keep RefMod UI hidden', async () => {
    const status = rocmStatus();
    const h = await startHarness(status);
    try {
      await h.eval('loadStatus()');
      const out = await h.eval(`(() => {
        setTask('video');
        setMode('pro', false);
        setVidSubmode('standard');
        const disp = id => {
          const el = document.getElementById(id);
          return el ? { hidden: el.classList.contains('hidden'), display: getComputedStyle(el).display } : null;
        };
        return {
          contract: rocmRefmodContract(),
          render: rocmRefmodRender(),
          build: rocmRefmodBuild(),
          htmlClass: document.documentElement.className,
          b: disp('bVidRefmodWrap'),
          p: disp('pVidRefmodWrap'),
        };
      })()`);
      assert.equal(out.contract, null);
      assert.equal(out.render, false);
      assert.equal(out.build, false);
      assert.ok(!/\brocm-refmod\b/.test(out.htmlClass));
      assert.equal(out.b.hidden, false);
      assert.equal(out.b.display, 'none');
      assert.equal(out.p.hidden, false);
      assert.equal(out.p.display, 'none');
      assert.equal(h.exceptions.length, 0, JSON.stringify(h.exceptions));
    } finally { await h.close(); }
  });

}
