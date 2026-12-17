/* ============================================================================
 * Tela Studio Image Gen & Standalone Native Upscaler Workspaces
 * ========================================================================== */

import { state, rocmImageEngine, rocmCanvas, rocmVideoInpaint, rocmVideoInpaintFacefix, imageReferenceLimit } from '../core/store-schema.js';
import {
  esc,
  numOr,
  toast,
  registerActions,
  invokeAction,
  getActiveCanvasSize,
  refreshResolutionLabels,
  _refreshCustomSizeUi,
  buildThumbUrl,
} from '../core/binding-actions.js';
import { callApiJson } from '../core/api-stream.js';
import {
  _refreshChainedUpscaleUi,
  refreshCompatibilitySelects,
  syncSearchSelect,
  updateImgEngineBadge,
  updateStepSummaries,
} from '../components/shared-panels.js';
import {
  _refChipOrdHtml,
  attachRefReorderHandlers,
  captureDraftPrompt,
  thumbAttrs,
} from '../components/media-prompt.js';

function _iuGetI18n() {
  return typeof I18n !== 'undefined' ? I18n : globalThis.I18n;
}

/* ================= IMAGE GEN WORKSPACE ================= */

export function setImgSubmode(sub) {
  state.image.submode = sub === 'inpaint' ? 'inpaint' : 'standard';
  document.querySelectorAll('#bImgSubSeg .seg-item, #pImgSubSeg .seg-item').forEach(b => b.classList.toggle('active', b.dataset.val === state.image.submode));
  document.getElementById('bi-inp-box')?.classList.toggle('hidden', state.image.submode !== 'inpaint');
  document.getElementById('pi-inp-box')?.classList.toggle('hidden', state.image.submode !== 'inpaint');
  if (rocmImageEngine()) state.image.lora = 'none';
  else if (state.image.submode === 'inpaint' && state.image.lora === 'none') state.image.lora = 'auto';
  else if (state.image.submode === 'standard' && state.image.lora === 'auto') state.image.lora = 'none';
  updateImgEngineBadge();
  refreshCompatibilitySelects();
  invokeAction('schedulePreview');
}

export function syncImgField(field, val) {
  if (field === 'prompt') {
    const txt = String(val ?? '');
    state.image.prompt = txt;
    ['bImgPrompt', 'pImgPrompt'].forEach(id => {
      const el = document.getElementById(id);
      if (el && el.value !== txt) el.value = txt;
    });
  }
  if (field === 'aspect') {
    state.image.aspect = val;
    ['bImgAspect', 'pImgAspect'].forEach(id => { const el = document.getElementById(id); if (el && el.value !== val) el.value = val; });
  }
  if (field === 'mp') {
    state.image.mp = val;
    ['bImgMp', 'pImgMp'].forEach(id => { const el = document.getElementById(id); if (el && el.value !== val) el.value = val; });
  }
  if (field === 'lora') {
    state.image.lora = val;
    const bL = document.getElementById('bImgLora'); if (bL) bL.value = val;
    const pL = document.getElementById('piLora'); if (pL) pL.value = val;
    syncSearchSelect('bImgLora');
    syncSearchSelect('piLora');
    document.getElementById('bImgLoraStr')?.classList?.toggle('hidden', val === 'none');
  }
  if (field === 'loraStr') {
    const raw = String(val ?? '').trim();
    if (raw === '' || raw.endsWith('.') || raw === '-') return;
    state.image.loraStr = numOr(raw, 0.8);
    const bEl = document.getElementById('bImgLoraStr');
    const pEl = document.getElementById('piLoraStr');
    if (bEl && document.activeElement !== bEl) bEl.value = val;
    if (pEl && document.activeElement !== pEl) pEl.value = val;
  }
  if (field === 'colorMatch') {
    const cm = val === 'reinhard' && !(state.image.submode === 'inpaint' && rocmCanvas()) ? 'reinhard' : 'off';
    state.image.colorMatch = cm;
    const bCm = document.getElementById('bImgColorMatch');
    const pCm = document.getElementById('piColorMatch');
    if (bCm && bCm.value !== cm) bCm.value = cm;
    if (pCm && pCm.value !== cm) pCm.value = cm;
  }

  const isSource = state.image.aspect === 'source' || state.image.mp === 'source';
  const sz = getActiveCanvasSize('image');
  const bPill = document.getElementById('bImgSizePill');
  const pPill = document.getElementById('pImgSizePill');
  if (bPill) bPill.textContent = sz;
  if (pPill) {
    if (state.image.aspect === 'custom') pPill.textContent = `自定义 (${sz})`;
    else if (isSource) {
      const aLbl = state.image.aspect === 'source' ? '原图比例' : state.image.aspect;
      const mLbl = state.image.mp === 'source' ? '原图像素' : String(state.image.mp || '4mp').toUpperCase();
      pPill.textContent = `${aLbl} · ${mLbl} (${sz})`;
    } else {
      pPill.textContent = `${state.image.aspect} · ${String(state.image.mp || '4mp').toUpperCase()} (${sz})`;
    }
  }
  refreshResolutionLabels();
  _refreshCustomSizeUi('image');
  _refreshChainedUpscaleUi('image');
  invokeAction('schedulePreview');
}

export function renderImgRefList() {
  const len = state.image.refs.length;
  const html = state.image.refs.map((x, i) => `
    <div class="ref-chip" draggable="true" data-ref-group="imgRef" data-ref-idx="${i}" title="可拖动调整参考顺序">
      <div style="display:flex;align-items:center;gap:8px;min-width:0;">
        <span class="ref-drag-handle" data-i18n-skip>⋮⋮</span>
        <img ${thumbAttrs(x.url, x.name, x.thumbUrl)} /><span class="badge b-blue mono">&lt;Picture ${i + 1}&gt;</span>
        <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" data-i18n-skip>${esc(x.name)}</span>
      </div>
      <div style="display:flex;align-items:center;gap:4px;flex-shrink:0;">
        <select style="width:auto;min-width:66px;padding:2px 4px;font-size:11px;" onchange="setRefItemMod('imgRef',${i},'sizeMode',this.value)"><option value="">Auto</option><option value="match"${x.sizeMode === 'match' ? ' selected' : ''} data-i18n-skip>:match</option><option value="max"${x.sizeMode === 'max' ? ' selected' : ''} data-i18n-skip>:max</option></select>
        <button type="button" class="btn btn-sm${x.promptOnly ? ' btn-blue' : ''}" style="padding:1px 6px;font-size:11px;" title="纯语义读入提示词（不编码潜空间）" onclick="event.stopPropagation();toggleRefPromptOnly('imgRef',${i})" data-i18n-skip>:prompt</button>
        ${_refChipOrdHtml('imgRef', i, len)}
        <button class="btn btn-sm" onclick="event.stopPropagation();state.image.refs.splice(${i},1);renderImgRefList();updateCli()">×</button>
      </div>
    </div>`).join('');
  document.getElementById('bImgRefList').innerHTML = html;
  document.getElementById('pImgRefList').innerHTML = html;
  attachRefReorderHandlers(['bImgRefList', 'pImgRefList'], 'imgRef');
  updateStepSummaries();
}

export function syncInpaintField(kind, field, val) {
  const st = state[kind];
  if (!st) return;
  if (field === 'denoise') st.denoise = Math.max(0.05, Math.min(1.0, Number(val) || 0.75));
  else if (field === 'maskGrow') st.maskGrow = Math.max(0, Math.min(128, Math.round(Number(val) || 0)));
  else if (field === 'maskFeather') st.maskFeather = Math.max(0, Math.min(128, Math.round(Number(val) || 0)));
  else if (field === 'maskInvert') st.maskInvert = !!val;
  else if (field === 'facefix') {
    if (rocmImageEngine()) {
      if (kind !== 'video') st.facefix = false;
      else {
        const allowed = (state.video?.submode || '') === 'inpaint' && rocmVideoInpaint() && rocmVideoInpaintFacefix();
        st.facefix = allowed ? !!val : false;
      }
    } else st.facefix = !!val;
  }
  else if (field === 'diffDiffusion') st.diffDiffusion = val || 'auto';

  const px = kind === 'video' ? ['bv', 'pv'] : ['bi', 'pi'];
  px.forEach(p => {
    const syncNum = (s, v) => { const el = document.getElementById(p + s); if (el && document.activeElement !== el) el.value = String(v); };
    const syncChk = (s, v) => { const el = document.getElementById(p + s); if (el) el.checked = !!v; };
    syncNum('Denoise', st.denoise);
    syncNum('MaskGrow', st.maskGrow);
    syncNum('MaskFeather', st.maskFeather);
    syncChk('MaskInv', st.maskInvert);
    syncChk('Facefix', st.facefix);
    const ddEl = document.getElementById(p + 'DiffDiff');
    if (ddEl) ddEl.value = st.diffDiffusion || 'auto';
  });
  invokeAction('schedulePreview');
}

export function renderInpaintDrops(kind) {
  const st = state[kind];
  if (!st) return;
  const isVid = kind === 'video';
  const cIds = isVid ? ['bVidCanvasDrop', 'pVidCanvasDrop'] : ['bImgCanvasDrop', 'pImgCanvasDrop'];
  const mIds = isVid ? ['bVidMaskDrop', 'pVidMaskDrop'] : ['bImgMaskDrop', 'pImgMaskDrop'];
  const cThumb = st.canvasThumbUrl || buildThumbUrl(st.canvasUrl, '', 360);
  const mThumb = st.maskThumbUrl || buildThumbUrl(st.maskUrl, '', 360);
  const cHtml = st.canvasUrl
    ? `${isVid && st.canvasName.match(/\.(mp4|mov|mkv|webm)$/i) ? `<img class="drop-thumb" loading="lazy" src="${esc(cThumb)}" data-fallback-src="${esc(st.canvasUrl)}" onerror="onThumbImgError(this)" />` : `<img class="drop-thumb" ${thumbAttrs(st.canvasUrl, st.canvasName, cThumb)} />`}<span class="drop-replace" onclick="event.stopPropagation();pickFile('${isVid ? 'vidCanvas' : 'imgCanvas'}')">更换</span><div style="display:flex;gap:6px;width:100%;justify-content:space-between;align-items:center;"><span style="font-size:12px;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" data-i18n-skip>${esc(st.canvasName)}</span><button type="button" class="btn btn-sm" onclick="event.stopPropagation();state['${kind}'].canvasPath='';state['${kind}'].canvasUrl='';state['${kind}'].canvasThumbUrl='';state['${kind}'].canvasName='';renderInpaintDrops('${kind}');schedulePreview()">清除</button></div>`
    : `<div style="font-weight:600;">${isVid ? '原视频底板 (--canvas)' : '待修改底图 (--canvas)'}</div><div class="sub">${isVid ? '自动保留原视频音轨' : 'PNG / JPG'}</div>`;
  const mHtml = st.maskUrl
    ? `${st.maskName.match(/\.(mp4|mov|mkv|webm)$/i) ? `<img class="drop-thumb" loading="lazy" src="${esc(mThumb)}" data-fallback-src="${esc(st.maskUrl)}" onerror="onThumbImgError(this)" />` : `<img class="drop-thumb" ${thumbAttrs(st.maskUrl, st.maskName, mThumb)} />`}<span class="drop-replace" onclick="event.stopPropagation();pickFile('${isVid ? 'vidMask' : 'imgMask'}')">更换</span><div style="display:flex;gap:6px;width:100%;justify-content:space-between;align-items:center;"><span style="font-size:11.5px;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" data-i18n-skip>${esc(st.maskName)}</span><button type="button" class="btn btn-sm" onclick="event.stopPropagation();state['${kind}'].maskPath='';state['${kind}'].maskUrl='';state['${kind}'].maskThumbUrl='';state['${kind}'].maskName='';renderInpaintDrops('${kind}');schedulePreview()">清除</button></div>`
    : `<div style="font-weight:600;">黑白遮罩 (--mask)</div><div class="sub">白=重绘 · 黑=保留</div>`;
  cIds.forEach(id => { const el = document.getElementById(id); if (el) { el.innerHTML = cHtml; el.classList.toggle('filled', !!st.canvasUrl); } });
  mIds.forEach(id => { const el = document.getElementById(id); if (el) { el.innerHTML = mHtml; el.classList.toggle('filled', !!st.maskUrl); } });
}

export async function aiImagePrompt(btn) {
  const i18n = _iuGetI18n();
  const orig = i18n.sourceText(btn);
  btn.disabled = true; btn.textContent = '生成中...';
  try {
    const submode = state.image.submode || 'standard';
    const facefix = !!state.image.facefix;
    const aspect = state.image.aspect || '';
    const lang = i18n?.language || '';
    const res = state.image.refs.length > 0
      ? await callApiJson('/api/ai-write-prompt', {
          method: 'POST',
          body: JSON.stringify({ mode: 'image', images: state.image.refs.map(x => x.path), user_text: state.image.prompt, image_submode: submode, facefix, aspect, language: lang })
        })
      : await callApiJson('/api/polish-prompt', {
          method: 'POST',
          body: JSON.stringify({ mode: 'image', raw_text: state.image.prompt, image_submode: submode, facefix, aspect, language: lang })
        });
    syncImgField('prompt', res.prompt);
    captureDraftPrompt('image', res.prompt);
    toast('AI 摄影提示词已写入');
  } catch (err) { toast(err.message); }
  finally { btn.disabled = false; btn.textContent = orig; }
}

export function fillImgTemplate() {
  const sub = state.image.submode || 'standard';
  const refsN = Array.isArray(state.image.refs) ? Math.min(imageReferenceLimit(), state.image.refs.length) : 0;
  if (sub === 'inpaint' && state.image.facefix) {
    syncImgField('prompt', 'Restore sharp natural facial features, clear eyes, and authentic skin pores inside the masked area, seamlessly matching the surrounding skin tone, directional lighting, and subtle film grain.');
    return;
  }
  if (sub === 'inpaint') {
    const msg = refsN > 0
      ? 'Seamlessly blend the clothing and surface details from <Picture 1> into the masked area, matching the surrounding perspective, ambient lighting, shadows, and natural film grain.'
      : 'Restore crisp, seamless visual details inside the masked area so the new surface matches surrounding perspective, directional lighting, color grading, and natural texture.';
    syncImgField('prompt', msg);
    return;
  }
  if (refsN >= 2) {
    const picTags = Array.from({ length: refsN }, (_, i) => `<Picture ${i + 1}>`).join(' and ');
    syncImgField('prompt', `Front three-quarter medium shot combining ${picTags} in one unified still photograph, preserving each subject's exact identity, garment fabrics, and proportions, lit by soft directional window light with shallow depth of field and crisp natural skin texture.`);
    return;
  }
  if (refsN === 1) {
    syncImgField('prompt', 'Front three-quarter medium close-up editorial portrait of the character from <Picture 1>, keeping exact facial structure, hairstyle, and outfit fabric weave, illuminated by soft natural side window light against an uncluttered neutral backdrop, captured on a 50mm lens f/1.8 with subtle fine film grain.');
    return;
  }
  syncImgField('prompt', 'Front three-quarter medium close-up studio editorial portrait, shot on 50mm lens f/1.8, soft natural window side lighting illuminating crisp woven wool fabric and authentic skin texture, calm uncluttered warm gray backdrop, subtle fine film grain.');
}

/* ================= STANDALONE NATIVE UPSCALER WORKSPACE ================= */

export function syncUpscaleField(field, val) {
  const u = state.upscale;
  if (field === 'upscaler') u.upscaler = String(val || 'relayvsr');
  else if (field === 'scale') u.scale = Number(val) || 2;
  else if (field === 'quant') u.quant = String(val || 'int8');
  else if (field === 'detail') u.detail = Math.max(0, Math.min(1, numOr(val, 1.0)));
  else if (field === 'interval') u.interval = Math.max(1, Math.round(numOr(val, 15)));
  else if (field === 'colorFix') u.colorFix = String(val || 'lab');
  else if (field === 'batchSize') u.batchSize = Math.max(0, Math.round(numOr(val, 0)));
  else if (field === 'overlap') u.overlap = Math.max(0, Math.round(numOr(val, 2)));
  else if (field === 'tile') u.tile = Math.max(0, Math.round(numOr(val, 0)));
  else if (field === 'tileOverlap') u.tileOverlap = Math.max(0, Math.round(numOr(val, 64)));
  else if (field === 'noise') u.noise = Math.max(0, Math.min(2, numOr(val, 1.0)));

  const upLow = String(u.upscaler || '').toLowerCase();
  const isRelay = !upLow.includes('seedvr2');
  const isRelayX4 = isRelay && (upLow.includes('relayvsr-x4') || upLow.includes('relayvsr_x4'));
  if (isRelay) u.scale = isRelayX4 ? 4 : 2;
  else if (rocmImageEngine()) u.scale = 2;
  [['bUpEngine', 'puEngine', u.upscaler], ['bUpScale', 'puScale', String(u.scale)], ['bUpQuant', 'puQuant', u.quant]].forEach(([a, b, v]) => {
    const ea = document.getElementById(a), eb = document.getElementById(b);
    if (ea) ea.value = v;
    if (eb) eb.value = v;
  });
  ['bUpScale', 'puScale'].forEach(id => { const el = document.getElementById(id); if (el) el.disabled = isRelay; });
  [
    ['Detail', u.detail], ['Interval', u.interval], ['Batch', u.batchSize],
    ['Overlap', u.overlap], ['Tile', u.tile], ['TileOverlap', u.tileOverlap], ['Noise', u.noise],
  ].forEach(([sfx, v]) => {
    ['bUp' + sfx, 'pu' + sfx].forEach(id => {
      const el = document.getElementById(id);
      if (el && document.activeElement !== el) el.value = v;
    });
  });
  ['bUpColorFix', 'puColorFix'].forEach(id => { const el = document.getElementById(id); if (el) el.value = u.colorFix; });
  document.getElementById('bUpRelayRow')?.classList.toggle('hidden', !isRelay);
  document.getElementById('bUpSeedRow')?.classList.toggle('hidden', isRelay);
  document.getElementById('puRelayOptsRow')?.classList.toggle('hidden', !isRelay);
  document.getElementById('puSeedOptsRow')?.classList.toggle('hidden', isRelay);
  if (rocmImageEngine() && typeof setRocmUpscaleControls === 'function') setRocmUpscaleControls(false);
  invokeAction('schedulePreview');
}

function _iuUpscaleAppStatus() {
  return (typeof globalThis !== 'undefined' ? globalThis.appStatus : null);
}

function _rocmStrList(raw, fallback) {
  if (Array.isArray(raw)) {
    const out = raw.map(v => String(v ?? '').trim().toLowerCase()).filter(Boolean);
    if (out.length) return out;
  }
  return [...fallback];
}

export function rocmUpscaleSeedVr2Contract(vu) {
  if (!vu || vu.seedvr2 !== true) return null;
  const models = _rocmStrList(vu.seedvr2_models, []);
  if (!models.includes('seedvr2-3b')) return null;
  const scales = [];
  for (const raw of (Array.isArray(vu.seedvr2_scales) ? vu.seedvr2_scales : [])) {
    if (typeof raw === 'boolean') continue;
    const n = Number(raw);
    if (n === 2 && !scales.includes(n)) scales.push(n);
  }
  if (!scales.includes(2)) return null;
  return {
    models,
    scales,
    weights: _rocmStrList(vu.seedvr2_weights, ['int8_convrot', 'bf16']),
    quant: _rocmStrList(vu.seedvr2_quant, ['auto', 'int8', 'bf16']),
    color_fix: _rocmStrList(vu.seedvr2_color_fix, ['lab', 'wavelet', 'adain', 'off']),
    device_validated: vu.seedvr2_device_validated === true,
  };
}

const _ROCM_SEEDVR2_IMAGE_FORMATS = ['png', 'jpg', 'jpeg', 'webp'];
const _ROCM_SEEDVR2_IMAGE_MODIFIERS = ['x2', 'vae', 'quant', 'color-fix', 'tile', 'tile-overlap', 'noise', 'seed'];
const _ROCM_IMAGE_INPUT_EXTS = ['png', 'jpg', 'jpeg', 'webp', 'bmp', 'tif', 'tiff', 'gif', 'ppm', 'pgm', 'pbm', 'avif'];
const _ROCM_RELAYVSR_IMAGE_FORMATS = ['png', 'jpg', 'jpeg', 'webp'];
const _ROCM_RELAYVSR_IMAGE_MODES = [2, 4];
const _ROCM_RELAYVSR_IMAGE_MODIFIER_KEYS = ['quant', 'detail', 'interval', 'vae', 'seed'];
const _ROCM_RELAYVSR_IMAGE_MODIFIERS = ['x2', 'x4', 'quant', 'detail', 'interval', 'vae', 'seed'];

export function rocmUpscaleRelayImageContract(vu) {
  if (!vu || vu.image !== true || vu.relayvsr_image !== true) return null;
  if (Array.isArray(vu.models)) {
    const models = vu.models.map(v => String(v ?? '').trim().toLowerCase()).filter(Boolean);
    if (!models.includes('relayvsr')) return null;
  }
  if (Array.isArray(vu.image_supported_models)) {
    const models = vu.image_supported_models.map(v => String(v ?? '').trim().toLowerCase()).filter(Boolean);
    if (!models.includes('relayvsr')) return null;
  }
  const formats = [];
  for (const raw of (Array.isArray(vu.relayvsr_image_formats) ? vu.relayvsr_image_formats : [])) {
    if (typeof raw !== 'string') continue;
    const fmt = raw.trim().toLowerCase().replace(/^\./, '');
    if (_ROCM_RELAYVSR_IMAGE_FORMATS.includes(fmt) && !formats.includes(fmt)) formats.push(fmt);
  }
  if (!formats.length) return null;
  const modes = [];
  for (const raw of (Array.isArray(vu.relayvsr_image_modes) ? vu.relayvsr_image_modes : [])) {
    if (typeof raw === 'boolean') continue;
    if (typeof raw === 'number' && _ROCM_RELAYVSR_IMAGE_MODES.includes(raw)) {
      if (!modes.includes(raw)) modes.push(raw);
      continue;
    }
    if (typeof raw === 'string') {
      const token = raw.trim().toLowerCase();
      if (token === 'x2' || token === '2') { if (!modes.includes(2)) modes.push(2); continue; }
      if (token === 'x4' || token === '4') { if (!modes.includes(4)) modes.push(4); }
    }
  }
  if (!modes.length) return null;
  modes.sort((a, b) => a - b);
  const modifiers = [];
  if (Array.isArray(vu.relayvsr_image_modifiers)) {
    for (const raw of vu.relayvsr_image_modifiers) {
      if (typeof raw !== 'string') continue;
      const mod = raw.trim().toLowerCase().replace(/_/g, '-');
      if (_ROCM_RELAYVSR_IMAGE_MODIFIERS.includes(mod) && !modifiers.includes(mod)) modifiers.push(mod);
    }
    if (!modifiers.length) modifiers.push(..._ROCM_RELAYVSR_IMAGE_MODIFIERS);
  } else {
    modifiers.push(..._ROCM_RELAYVSR_IMAGE_MODIFIERS);
  }
  return {
    formats,
    modes,
    modifiers,
    modifier_keys: modifiers.filter(m => _ROCM_RELAYVSR_IMAGE_MODIFIER_KEYS.includes(m)),
    device_validated: vu.relayvsr_image_device_validated === true,
    single_frame: vu.relayvsr_image_single_frame !== false,
    no_audio: vu.relayvsr_image_no_audio !== false,
    cli: String(vu.relayvsr_image_cli || ''),
  };
}

export function rocmUpscaleSeedVr2ImageContract(vu) {
  if (!rocmUpscaleSeedVr2Contract(vu)) return null;
  if (!vu || vu.seedvr2_image !== true) return null;
  const formats = [];
  for (const raw of (Array.isArray(vu.seedvr2_image_formats) ? vu.seedvr2_image_formats : [])) {
    if (typeof raw !== 'string') continue;
    const fmt = raw.trim().toLowerCase().replace(/^\./, '');
    if (_ROCM_SEEDVR2_IMAGE_FORMATS.includes(fmt) && !formats.includes(fmt)) formats.push(fmt);
  }
  if (!formats.length) return null;
  const modes = [];
  for (const raw of (Array.isArray(vu.seedvr2_image_modes) ? vu.seedvr2_image_modes : [])) {
    if (typeof raw === 'boolean') continue;
    if (raw === 2 || raw === '2') { if (!modes.includes(2)) modes.push(2); continue; }
    if (typeof raw === 'string' && raw.trim().toLowerCase() === 'x2' && !modes.includes(2)) modes.push(2);
  }
  if (!modes.includes(2)) return null;
  const modifiers = [];
  for (const raw of (Array.isArray(vu.seedvr2_image_modifiers) ? vu.seedvr2_image_modifiers : [])) {
    if (typeof raw !== 'string') continue;
    const mod = raw.trim().toLowerCase().replace(/_/g, '-');
    if (_ROCM_SEEDVR2_IMAGE_MODIFIERS.includes(mod) && !modifiers.includes(mod)) modifiers.push(mod);
  }
  if (!modifiers.length) modifiers.push(..._ROCM_SEEDVR2_IMAGE_MODIFIERS);
  return {
    formats,
    modes,
    modifiers,
    device_validated: vu.seedvr2_image_device_validated === true,
    single_frame: vu.seedvr2_image_single_frame !== false,
    cli: String(vu.seedvr2_image_cli || ''),
  };
}

function _iuChainedContractValid(vu) {
  if (!vu || typeof vu !== 'object' || vu.chained !== true) return false;
  if (!Array.isArray(vu.chained_models) || !vu.chained_upscalers || typeof vu.chained_upscalers !== 'object') return false;
  const allowed = { relayvsr: [2, 4], 'seedvr2-3b': [2] };
  for (const model of ['relayvsr', 'seedvr2-3b']) {
    if (!vu.chained_models.includes(model)) continue;
    if (model === 'seedvr2-3b' && vu.seedvr2_chained === false) continue;
    const scales = vu.chained_upscalers[model];
    if (!Array.isArray(scales)) continue;
    if (scales.some(raw => {
      if (typeof raw === 'boolean') return false;
      const n = Number(raw);
      return Number.isFinite(n) && Math.trunc(n) === n && allowed[model].includes(n);
    })) return true;
  }
  return false;
}
export function rocmVideoUpscaleCapability() {
  if (!rocmImageEngine()) return null;
  const vu = _iuUpscaleAppStatus()?.env?.doctor?.capabilities?.video_upscale;
  const chainedOk = vu && (vu.chained === false || (vu.chained === true && _iuChainedContractValid(vu)));
  if (!vu || vu.available !== true || vu.target !== 'video'
      || vu.standalone !== true || !chainedOk) return null;
  if (vu.image === true) {
    if (!rocmUpscaleRelayImageContract(vu)) {
      // Keep a valid SeedVR2 contract usable on a mixed engine with incomplete relayvsr_image.
      if (vu.seedvr2 !== true || !rocmUpscaleSeedVr2Contract(vu)) return null;
    }
  } else if (vu.image !== false) {
    return null;
  }
  if (vu.seedvr2 === true) return rocmUpscaleSeedVr2Contract(vu) ? vu : null;
  if (vu.seedvr2 !== false) return null;
  if (!Array.isArray(vu.models) || !vu.models.includes('relayvsr')) return null;
  return vu;
}
export function rocmUpscaleRelaySupported() {
  const vu = rocmVideoUpscaleCapability();
  if (!vu || vu.seedvr2 !== false && vu.seedvr2 !== true) return false;
  return Array.isArray(vu.models) && vu.models.includes('relayvsr');
}
export function rocmSeedVr2Supported() {
  return !!rocmUpscaleSeedVr2Contract(rocmVideoUpscaleCapability());
}
function _rocmSeedVr2Variant(rec) {
  const v = String(rec?.variant || '').trim().toLowerCase();
  if (v === '3b' || v === '7b') return v;
  const fn = String(rec?.filename || '').toLowerCase();
  if (fn.includes('7b')) return '7b';
  if (fn.includes('3b') || fn.includes('seedvr2')) return '3b';
  return '';
}
function _rocmSeedVr2AssetStatus() {
  const m = _iuUpscaleAppStatus()?.models || {};
  const ckpts = (m.available_upscalers || []).filter(u => String(u?.family || '').toLowerCase() === 'seedvr2'
    && u?.compatible !== false && _rocmSeedVr2Variant(u) === '3b');
  const vaes = (m.available_upscaler_vaes || []).filter(v => String(v?.family || '').toLowerCase() === 'seedvr2');
  return { ckpts, vaes };
}
export function rocmSeedVr2Ready() {
  const contract = rocmUpscaleSeedVr2Contract(rocmVideoUpscaleCapability());
  if (!contract || !contract.scales.includes(2)) return false;
  const m = _iuUpscaleAppStatus()?.models || {};
  if (Array.isArray(m.available_upscalers) || Array.isArray(m.available_upscaler_vaes)) {
    const st = _rocmSeedVr2AssetStatus();
    return st.ckpts.length > 0 && st.vaes.length > 0;
  }
  if (typeof m.rocm_seedvr2_ready === 'boolean') return m.rocm_seedvr2_ready;
  if (typeof m.ready_for_seedvr2_3b === 'boolean') return m.ready_for_seedvr2_3b;
  return false;
}
export function rocmSeedVr2Bf16Allowed() {
  const contract = rocmUpscaleSeedVr2Contract(rocmVideoUpscaleCapability());
  if (!contract) return false;
  if (!contract.quant.includes('bf16') || !contract.weights.includes('bf16')) return false;
  const rec = _rocmSeedVr2AssetStatus().ckpts[0];
  if (!rec) return false;
  const prec = String(rec.precision || '').toLowerCase();
  if (prec === 'int8') return false;
  if (prec === 'bf16' || prec === 'fp16') return true;
  return rec.supports_bf16_optout === true;
}
export function rocmSeedVr2ImageSupported() {
  return !!rocmUpscaleSeedVr2ImageContract(rocmVideoUpscaleCapability());
}
export function rocmSeedVr2ImageFormats() {
  const contract = rocmUpscaleSeedVr2ImageContract(rocmVideoUpscaleCapability());
  return contract ? [...contract.formats] : [];
}
export function rocmSeedVr2ImageReady() {
  const contract = rocmUpscaleSeedVr2ImageContract(rocmVideoUpscaleCapability());
  if (!contract || !contract.modes.includes(2)) return false;
  const m = _iuUpscaleAppStatus()?.models || {};
  if (Array.isArray(m.available_upscalers) || Array.isArray(m.available_upscaler_vaes)) {
    const st = _rocmSeedVr2AssetStatus();
    return st.ckpts.length > 0 && st.vaes.length > 0;
  }
  if (typeof m.rocm_seedvr2_image_ready === 'boolean') return m.rocm_seedvr2_image_ready;
  if (typeof m.ready_for_seedvr2_3b_image === 'boolean') return m.ready_for_seedvr2_3b_image;
  return rocmSeedVr2Ready();
}
export function rocmUpscaleImageExt(path) {
  const s = String(path || '').trim();
  if (!s) return '';
  const m = s.match(/\.([A-Za-z0-9]+)$/);
  if (!m) return '';
  const ext = m[1].toLowerCase();
  return _ROCM_IMAGE_INPUT_EXTS.includes(ext) ? ext : '';
}
export function rocmUpscaleIsImagePath(path) {
  const s = String(path || '').trim();
  if (!s) return false;
  if (/\.(mp4|mov|mkv|webm|avi)$/i.test(s)) return false;
  return !!rocmUpscaleImageExt(s);
}
export function rocmUpscaleInputIsImage() {
  const u = state?.upscale || {};
  const mediaType = String(u.inputMediaType || '').trim().toLowerCase();
  if (mediaType === 'image') return true;
  if (mediaType === 'video') return false;
  return rocmUpscaleIsImagePath(u.inputPath) || rocmUpscaleIsImagePath(u.inputName);
}
function _rocmUpscaleCapScales(vu) {
  const out = [];
  for (const raw of (Array.isArray(vu?.scales) ? vu.scales : [])) {
    if (typeof raw === 'boolean') continue;
    const n = Number(raw);
    if ((n === 2 || n === 4) && !out.includes(n)) out.push(n);
  }
  return out;
}
export function rocmUpscaleSupportedScales() {
  return rocmUpscaleRelaySupported() ? _rocmUpscaleCapScales(rocmVideoUpscaleCapability()) : [];
}
export function rocmUpscaleRelayImageSupported() {
  return !!rocmUpscaleRelayImageContract(rocmVideoUpscaleCapability());
}
export function rocmUpscaleRelayImageFormats() {
  const contract = rocmUpscaleRelayImageContract(rocmVideoUpscaleCapability());
  return contract ? [...contract.formats] : [];
}
export function rocmUpscaleRelayImageModes() {
  const contract = rocmUpscaleRelayImageContract(rocmVideoUpscaleCapability());
  return contract ? [...contract.modes] : [];
}
function _rocmUpscaleScaleOf(rec, key) {
  const n = Number(rec?.[key]);
  if (n === 2 || n === 4) return n;
  const fn = String(rec?.filename || '').toLowerCase();
  return /(?:x4|_4x)/.test(fn) ? 4 : 2;
}
function _rocmUpscaleAssetStatus(scale) {
  const m = _iuUpscaleAppStatus()?.models || {};
  const ckpts = (m.available_upscalers || []).filter(u => String(u?.family || '').toLowerCase() === 'relayvsr'
    && u?.compatible !== false && _rocmUpscaleScaleOf(u, 'scale_factor') === scale);
  const vaes = (m.available_upscaler_vaes || []).filter(v => String(v?.family || '').toLowerCase() === 'relayvsr'
    && _rocmUpscaleScaleOf(v, v?.upscale_factor != null ? 'upscale_factor' : 'scale_factor') === scale);
  return { ckpts, vaes };
}
export function rocmUpscaleReadyScales() {
  const sup = rocmUpscaleSupportedScales();
  if (!sup.length) return [];
  const m = _iuUpscaleAppStatus()?.models || {};
  if (Array.isArray(m.available_upscalers) || Array.isArray(m.available_upscaler_vaes)) {
    return sup.filter(scale => {
      const st = _rocmUpscaleAssetStatus(scale);
      return st.ckpts.length > 0 && st.vaes.length > 0;
    });
  }
  if (Array.isArray(m.rocm_upscale_ready_scales)) {
    const declared = m.rocm_upscale_ready_scales.map(Number);
    return sup.filter(scale => declared.includes(scale));
  }
  return [];
}
export function rocmUpscaleRelayImageReadyScales() {
  const contract = rocmUpscaleRelayImageContract(rocmVideoUpscaleCapability());
  if (!contract) return [];
  const m = _iuUpscaleAppStatus()?.models || {};
  if (Array.isArray(m.available_upscalers) || Array.isArray(m.available_upscaler_vaes)) {
    return contract.modes.filter(scale => {
      const st = _rocmUpscaleAssetStatus(scale);
      return st.ckpts.length > 0 && st.vaes.length > 0;
    });
  }
  if (Array.isArray(m.rocm_relayvsr_image_ready_scales)) {
    const declared = m.rocm_relayvsr_image_ready_scales.map(Number);
    return contract.modes.filter(scale => declared.includes(scale));
  }
  if (m.relayvsr_image_ready === true) return [...contract.modes];
  return [];
}
export function rocmUpscaleRelayImageReady() {
  return rocmUpscaleRelayImageReadyScales().length > 0;
}
export function rocmUpscaleBf16Allowed(scale) {
  const vu = rocmVideoUpscaleCapability();
  if (!vu) return false;
  const allowed = Array.isArray(vu.quant) ? vu.quant.map(v => String(v).toLowerCase()) : ['auto', 'int8', 'bf16'];
  if (!allowed.includes('bf16')) return false;
  const rec = _rocmUpscaleAssetStatus(scale).ckpts[0];
  if (!rec) return false;
  const prec = String(rec.precision || '').toLowerCase();
  if (prec === 'int8') return false;
  if (prec === 'bf16' || prec === 'fp16') return true;
  return rec.supports_bf16_optout === true;
}
const _rocmUpscaleOrig = new WeakMap();
function _rocmUpscaleSaveOrig(el) {
  if (!el || _rocmUpscaleOrig.has(el)) return;
  _rocmUpscaleOrig.set(el, { disabled: !!el.disabled, title: el.title || '' });
}
function _rocmUpscaleRestoreOrig(el) {
  const orig = el && _rocmUpscaleOrig.get(el);
  if (!orig) return;
  el.disabled = orig.disabled;
  el.title = orig.title;
}
export function setRocmUpscaleControls(initial) {
  if (typeof document === 'undefined' || !document.getElementById) return;
  const active = rocmImageEngine();
  const vu = active ? rocmVideoUpscaleCapability() : null;
  const relaySupported = !!vu && rocmUpscaleRelaySupported();
  const seedContract = vu ? rocmUpscaleSeedVr2Contract(vu) : null;
  const seedSupported = !!seedContract;
  const seedReady = seedSupported && rocmSeedVr2Ready();
  const seedImageContract = vu ? rocmUpscaleSeedVr2ImageContract(vu) : null;
  const seedImageSupported = !!seedImageContract;
  const seedImageReady = seedImageSupported && rocmSeedVr2ImageReady();
  const sup = vu ? rocmUpscaleSupportedScales() : [];
  const ready = vu ? rocmUpscaleReadyScales() : [];
  const x4Ready = ready.includes(4);
  const u = state.upscale;
  const inputIsImage = active && rocmUpscaleInputIsImage();
  const inputExt = rocmUpscaleImageExt(u.inputPath || u.inputName || '');
  const seedImageFormatOk = seedImageSupported && (!inputExt || seedImageContract.formats.includes(inputExt));
  const seedImageUsable = seedImageSupported && seedImageReady && seedImageFormatOk;
  const relayImageContract = vu ? rocmUpscaleRelayImageContract(vu) : null;
  const relayImageSupported = !!relayImageContract;
  const relayImageModes = relayImageSupported ? relayImageContract.modes : [];
  const relayImageReadyScales = relayImageSupported ? rocmUpscaleRelayImageReadyScales() : [];
  const relayImageFormatOk = relayImageSupported && (!inputExt || relayImageContract.formats.includes(inputExt));
  const relayImageScaleUsable = scale => relayImageFormatOk
    && relayImageModes.includes(scale) && relayImageReadyScales.includes(scale);
  const engineIds = ['bUpEngine', 'puEngine'];
  const scaleIds = ['bUpScale', 'puScale'];
  const quantIds = ['bUpQuant', 'puQuant'];
  const videoOnlyIds = ['puBatch', 'puOverlap', 'puCrf', 'puPixFmt'];
  if (!active) {
    for (const id of [...engineIds, ...scaleIds, ...quantIds, ...videoOnlyIds]) {
      const el = document.getElementById(id);
      if (!el) continue;
      _rocmUpscaleRestoreOrig(el);
      for (const opt of [...(el.options || [])]) _rocmUpscaleRestoreOrig(opt);
    }
    return;
  }
  if (vu) {
    let target = String(u.upscaler || 'relayvsr').trim().toLowerCase();
    if (inputIsImage) {
      if (target === 'relayvsr-x2' || target === 'relayvsr_x2') target = 'relayvsr';
      if (target === 'seedvr2' || target === 'seedvr2_3b') target = 'seedvr2-3b';
      const canSeedImage = seedImageUsable;
      const canRelayX2 = relayImageScaleUsable(2);
      const canRelayX4 = relayImageScaleUsable(4);
      const seedRequested = target.includes('seedvr2');
      const keepSeed = target === 'seedvr2-3b' && canSeedImage;
      const keepRelayX4 = target === 'relayvsr-x4' && canRelayX4;
      const keepRelayX2 = target === 'relayvsr' && canRelayX2;
      if (keepSeed) target = 'seedvr2-3b';
      else if (keepRelayX4) target = 'relayvsr-x4';
      else if (keepRelayX2) target = 'relayvsr';
      else if (seedRequested) {
        if (canRelayX2) target = 'relayvsr';
        else if (canRelayX4) target = 'relayvsr-x4';
        else if (canSeedImage) target = 'seedvr2-3b';
        else target = 'relayvsr';
      } else if (target === 'relayvsr-x4') {
        if (canRelayX2) target = 'relayvsr';
        else if (canRelayX4) target = 'relayvsr-x4';
        else if (canSeedImage) target = 'seedvr2-3b';
        else target = 'relayvsr';
      } else {
        if (canRelayX2) target = 'relayvsr';
        else if (canRelayX4) target = 'relayvsr-x4';
        else if (canSeedImage) target = 'seedvr2-3b';
        else target = 'relayvsr';
      }
      u.upscaler = target;
      u.scale = target === 'relayvsr-x4' ? 4 : 2;
    } else {
      if (target === 'relayvsr-x2' || target === 'relayvsr_x2') target = 'relayvsr';
      if (target === 'seedvr2' || target === 'seedvr2_3b') target = 'seedvr2-3b';
      if (target.includes('seedvr2')) {
        if (!(target === 'seedvr2-3b' && seedSupported && seedReady)) {
          target = relaySupported ? 'relayvsr' : (seedReady ? 'seedvr2-3b' : 'relayvsr');
        }
      } else if (!['relayvsr', 'relayvsr-x4'].includes(target)) {
        target = relaySupported ? 'relayvsr' : (seedReady ? 'seedvr2-3b' : 'relayvsr');
      }
      if (target === 'relayvsr-x4' && (!relaySupported || !x4Ready)) target = sup.includes(2) ? 'relayvsr' : (seedReady ? 'seedvr2-3b' : 'relayvsr');
      if (target === 'relayvsr' && !relaySupported) target = seedReady ? 'seedvr2-3b' : 'relayvsr';
      if (target === 'relayvsr' && relaySupported && !sup.includes(2) && x4Ready) target = 'relayvsr-x4';
      if (target === 'seedvr2-3b' && !(seedSupported && seedReady)) target = 'relayvsr';
      u.upscaler = target;
      u.scale = target === 'seedvr2-3b' ? 2 : (target === 'relayvsr-x4' ? 4 : 2);
    }
    const isSeed = target === 'seedvr2-3b';
    const allowedQuant = isSeed
      ? (seedContract?.quant?.length ? seedContract.quant : ['auto', 'int8', 'bf16'])
      : (Array.isArray(vu.quant) ? vu.quant.map(v => String(v).toLowerCase()) : ['auto', 'int8', 'bf16']);
    const q = String(u.quant || 'int8').toLowerCase();
    const bf16Ok = isSeed ? rocmSeedVr2Bf16Allowed() : rocmUpscaleBf16Allowed(u.scale);
    // The select exposes int8/bf16 only; capability-only "auto" normalizes to the
    // executable default while the compiler still accepts explicit auto overrides.
    if (q === 'bf16' && allowedQuant.includes('bf16') && bf16Ok) u.quant = 'bf16';
    else if (q !== 'int8' && !allowedQuant.includes('int8') && allowedQuant.includes('bf16') && bf16Ok) u.quant = 'bf16';
    else u.quant = 'int8';
  } else {
    u.upscaler = 'relayvsr';
    u.scale = 2;
    u.quant = 'int8';
  }
  for (const id of engineIds) {
    const sel = document.getElementById(id);
    if (!sel) continue;
    _rocmUpscaleSaveOrig(sel);
    for (const opt of [...(sel.options || [])]) {
      _rocmUpscaleSaveOrig(opt);
      const v = String(opt.value || '').toLowerCase();
      let dis = false;
      let title = '';
      if (!vu) {
        dis = true;
        title = '当前 ROCm 引擎不支持独立视频超分';
      } else if (inputIsImage) {
        if (v.includes('7b')) {
          dis = true;
          if (relayImageSupported) title = 'ROCm 独立图像超分仅支持 RelayVSR 与 SeedVR2 3B，不支持 7B Sharp';
          else title = seedSupported
            ? 'ROCm 独立超分仅支持 SeedVR2 3B，不支持 7B Sharp'
            : 'ROCm 独立超分仅支持 SeedVR2 3B';
        } else if (v.includes('seedvr2')) {
          dis = !seedImageUsable;
          if (dis) {
            if (!seedImageSupported) title = '当前 ROCm 引擎未声明 SeedVR2 3B 静态图像超分能力（seedvr2_image）';
            else if (!seedImageFormatOk) title = '当前输入图像格式不支持 SeedVR2 3B 图像超分（仅支持 PNG / JPG / JPEG / WebP）';
            else title = '缺少 SeedVR2 3B 主权重或 EMA VAE，未下载前不可用';
          }
        } else if (v === 'relayvsr-x4' || v === 'relayvsr' || v === 'relayvsr-x2') {
          if (!relayImageSupported) {
            dis = true;
            title = seedImageSupported
              ? 'ROCm 图像超分仅支持 SeedVR2 3B，RelayVSR 不支持图片输入'
              : '当前 ROCm 引擎未声明 RelayVSR 静态图像超分能力（relayvsr_image）';
          } else if (!relayImageFormatOk) {
            dis = true;
            title = `当前输入图像格式不支持 RelayVSR 图像超分（仅支持 ${relayImageContract.formats.map(f => f.toUpperCase()).join(' / ')}）`;
          } else {
            const needScale = v === 'relayvsr-x4' ? 4 : 2;
            if (!relayImageModes.includes(needScale)) {
              dis = true;
              title = `当前 ROCm 引擎未声明 RelayVSR ×${needScale} 图像超分倍率`;
            } else if (!relayImageReadyScales.includes(needScale)) {
              dis = true;
              title = `缺少 RelayVSR ×${needScale} 主权重或 VAE，未下载前不可用`;
            }
          }
        }
      } else if (v.includes('7b')) {
        dis = true;
        title = seedSupported
          ? 'ROCm 独立视频超分仅支持 SeedVR2 3B，不支持 7B Sharp'
          : (relaySupported ? 'ROCm 独立超分仅支持 RelayVSR' : 'ROCm 独立视频超分仅支持 SeedVR2 3B');
      } else if (v.includes('seedvr2')) {
        dis = !(seedSupported && seedReady);
        if (dis) {
          if (!seedSupported) title = relaySupported ? 'ROCm 独立超分仅支持 RelayVSR' : '当前 ROCm 引擎未声明 SeedVR2 3B 超分能力';
          else title = '缺少 SeedVR2 3B 主权重或 EMA VAE，未下载前不可用';
        }
      } else if (v === 'relayvsr-x4') {
        dis = !relaySupported || !sup.includes(4) || !x4Ready;
        if (dis) {
          title = !relaySupported
            ? '当前 ROCm 引擎未声明 RelayVSR 超分能力'
            : (!sup.includes(4) ? '当前 ROCm 引擎未声明 ×4 倍率' : '缺少 RelayVSR ×4 主权重或 VAE，未下载前不可用');
        }
      } else if (v === 'relayvsr' || v === 'relayvsr-x2') {
        dis = !relaySupported || !sup.includes(2);
        if (dis) title = !relaySupported ? '当前 ROCm 引擎未声明 RelayVSR 超分能力' : '当前 ROCm 引擎未声明 ×2 倍率';
      }
      const orig = _rocmUpscaleOrig.get(opt) || { title: '' };
      opt.disabled = dis;
      opt.title = dis ? title : (orig.title || '');
    }
    sel.disabled = !vu;
    sel.title = vu ? '' : '当前 ROCm 引擎不支持独立视频超分';
    sel.value = u.upscaler;
  }
  for (const id of quantIds) {
    const sel = document.getElementById(id);
    if (!sel) continue;
    _rocmUpscaleSaveOrig(sel);
    const isSeed = String(u.upscaler || '').toLowerCase().includes('seedvr2');
    const allowedAllowed = vu
      ? (isSeed
        ? (seedContract?.quant?.length ? seedContract.quant : ['auto', 'int8', 'bf16'])
        : (Array.isArray(vu.quant) ? vu.quant.map(v => String(v).toLowerCase()) : ['auto', 'int8', 'bf16']))
      : ['auto', 'int8', 'bf16'];
    const bf16Ok = vu ? (isSeed ? rocmSeedVr2Bf16Allowed() : rocmUpscaleBf16Allowed(u.scale)) : false;
    for (const opt of [...(sel.options || [])]) {
      _rocmUpscaleSaveOrig(opt);
      const v = String(opt.value || '').toLowerCase();
      let dis = false;
      let title = '';
      if (v === 'bf16') {
        dis = !bf16Ok;
        if (dis) title = vu ? '当前超分权重不支持 BF16，请使用 INT8' : '当前 ROCm 引擎不支持独立视频超分';
      } else if (!allowedAllowed.includes(v)) {
        dis = true;
        title = '当前 ROCm 引擎不支持该权重精度';
      }
      const orig = _rocmUpscaleOrig.get(opt) || { title: '' };
      opt.disabled = dis;
      opt.title = dis ? title : (orig.title || '');
    }
    sel.disabled = false;
    sel.value = u.quant;
  }
  for (const id of scaleIds) {
    const sel = document.getElementById(id);
    if (!sel) continue;
    _rocmUpscaleSaveOrig(sel);
    sel.value = String(u.scale);
    sel.disabled = true;
  }
  for (const id of videoOnlyIds) {
    const el = document.getElementById(id);
    if (!el) continue;
    _rocmUpscaleSaveOrig(el);
    if (inputIsImage) {
      el.disabled = true;
      const isSeedActive = String(u.upscaler || '').toLowerCase().includes('seedvr2');
      el.title = isSeedActive
        ? 'SeedVR2 单帧图像超分不使用视频编码或时序参数'
        : 'RelayVSR 单帧图像超分不使用视频编码或时序参数';
    } else {
      _rocmUpscaleRestoreOrig(el);
    }
  }
  const isRelay = !String(u.upscaler || '').toLowerCase().includes('seedvr2');
  document.getElementById('bUpRelayRow')?.classList?.toggle('hidden', !isRelay);
  document.getElementById('bUpSeedRow')?.classList?.toggle('hidden', isRelay);
  document.getElementById('puRelayOptsRow')?.classList?.toggle('hidden', !isRelay);
  document.getElementById('puSeedOptsRow')?.classList?.toggle('hidden', isRelay);
}
export function renderUpscaleDrops() {
  const u = state.upscale;
  const isVid = u.inputMediaType === 'video' || /\.(mp4|mov|mkv|webm|avi)$/i.test(u.inputName || '');
  const metaTxt = (u.inputMeta?.width && u.inputMeta?.height) ? `${u.inputMeta.width}×${u.inputMeta.height}` : '';
  const uThumb = u.inputThumbUrl || buildThumbUrl(u.inputUrl, '', 360);
  const html = u.inputUrl
    ? `${isVid ? `<img class="drop-thumb" loading="lazy" src="${esc(uThumb)}" data-fallback-src="${esc(u.inputUrl)}" onerror="onThumbImgError(this)" />` : `<img class="drop-thumb" ${thumbAttrs(u.inputUrl, u.inputName, uThumb)} />`}<span class="drop-replace" onclick="event.stopPropagation();pickFile('upscaleInput')">更换</span>${metaTxt ? `<span class="drop-meta-pill">${metaTxt}</span>` : ''}<div style="display:flex;align-items:center;gap:6px;width:100%;justify-content:space-between;"><span style="font-size:12px;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" data-i18n-skip>${esc(u.inputName)}</span><button type="button" class="btn btn-sm" onclick="event.stopPropagation();clearUpscaleInput()">清除</button></div>`
    : `<div style="font-size:13px;font-weight:600;">拖入 MP4 / MOV 视频或 PNG / JPG 图片</div><div class="sub">原生 RelayVSR / SeedVR2（自动保留原片 FPS 与音轨）</div>`;
  ['bUpDrop', 'pUpDrop'].forEach(id => {
    const el = document.getElementById(id);
    if (el) { el.innerHTML = html; el.classList.toggle('filled', !!u.inputUrl); }
  });
  if (rocmImageEngine() && typeof setRocmUpscaleControls === 'function') setRocmUpscaleControls(false);
  updateStepSummaries();
}

export function clearUpscaleInput() {
  state.upscale.inputPath = '';
  state.upscale.inputUrl = '';
  state.upscale.inputName = '';
  state.upscale.inputMediaType = '';
  state.upscale.inputMeta = null;
  renderUpscaleDrops();
  invokeAction('schedulePreview');
}

registerActions({
  setImgSubmode,
  syncImgField,
  renderImgRefList,
  syncInpaintField,
  renderInpaintDrops,
  aiImagePrompt,
  fillImgTemplate,
  syncUpscaleField,
  renderUpscaleDrops,
  clearUpscaleInput,
});

if (typeof globalThis !== 'undefined') {
  Object.assign(globalThis, {
    rocmVideoUpscaleCapability,
    rocmUpscaleRelaySupported,
    rocmUpscaleSeedVr2Contract,
    rocmUpscaleSeedVr2ImageContract,
    rocmUpscaleRelayImageContract,
    rocmUpscaleRelayImageSupported,
    rocmUpscaleRelayImageFormats,
    rocmUpscaleRelayImageModes,
    rocmUpscaleRelayImageReadyScales,
    rocmUpscaleRelayImageReady,
    rocmSeedVr2Supported,
    rocmSeedVr2Ready,
    rocmSeedVr2Bf16Allowed,
    rocmSeedVr2ImageSupported,
    rocmSeedVr2ImageReady,
    rocmSeedVr2ImageFormats,
    rocmUpscaleImageExt,
    rocmUpscaleIsImagePath,
    rocmUpscaleInputIsImage,
    rocmUpscaleSupportedScales,
    rocmUpscaleReadyScales,
    rocmUpscaleBf16Allowed,
    setRocmUpscaleControls,
  });
}
