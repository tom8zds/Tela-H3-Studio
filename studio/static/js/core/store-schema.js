/* ============================================================================
 * Tela Studio Core Store, Constants, Field Schema & Workspace Prefs Migrator
 * ========================================================================== */

export const VIDEO_SIZES = {
  '0.1':  { '16:9':'448x256',  '21:9':'512x224', '9:16':'256x448',  '4:3':'384x288',  '3:4':'288x384',  '1:1':'320x320' },
  '0.38': { '16:9':'832x480',  '21:9':'928x416',  '9:16':'480x832',  '4:3':'704x544',  '3:4':'544x704',  '1:1':'608x608' },
  '0.4':  { '16:9':'832x480',  '21:9':'960x416',  '9:16':'480x832',  '4:3':'736x544',  '3:4':'544x736',  '1:1':'640x640' },
  '0.5':  { '16:9':'928x544',  '21:9':'1088x448', '9:16':'544x928',  '4:3':'832x608',  '3:4':'608x832',  '1:1':'704x704' },
  '0.57': { '16:9':'1024x576', '21:9':'1120x480', '9:16':'576x1024', '4:3':'864x640',  '3:4':'640x864',  '1:1':'768x768' },
  '0.7':  { '16:9':'1120x640', '21:9':'1280x544', '9:16':'640x1120', '4:3':'960x736',  '3:4':'736x960',  '1:1':'832x832' },
  '0.98': { '16:9':'1312x736', '21:9':'1504x640', '9:16':'736x1312', '4:3':'1152x864', '3:4':'864x1152', '1:1':'992x992' },
  '1.5':  { '16:9':'1632x928', '21:9':'1856x800', '9:16':'928x1632', '4:3':'1408x1056','3:4':'1056x1408','1:1':'1216x1216' },
  '2.0':  { '16:9':'1888x1056','21:9':'2144x928', '9:16':'1056x1888','4:3':'1632x1216','3:4':'1216x1632','1:1':'1408x1408' },
};

export const IMAGE_SIZES = {
  '9:16|1mp':'736x1312',  '9:16|2mp':'1088x1920', '9:16|4mp':'1536x2720', '9:16|6mp':'1856x3296', '9:16|8mp':'2144x3808', '9:16|12mp':'2592x4608', '9:16|16mp':'3072x5440',
  '3:4|1mp':'864x1152',   '3:4|2mp':'1248x1664',  '3:4|4mp':'1728x2304',  '3:4|6mp':'2112x2816',  '3:4|8mp':'2432x3264',  '3:4|12mp':'3008x4000',  '3:4|16mp':'3456x4608',
  '4:3|1mp':'1152x864',   '4:3|2mp':'1664x1248',  '4:3|4mp':'2304x1728',  '4:3|6mp':'2816x2112',  '4:3|8mp':'3264x2432',  '4:3|12mp':'4000x3008',  '4:3|16mp':'4608x3456',
  '16:9|1mp':'1312x736',  '16:9|2mp':'1920x1088', '16:9|4mp':'2560x1440', '16:9|6mp':'3296x1856', '16:9|8mp':'3840x2176', '16:9|12mp':'4608x2592', '16:9|16mp':'5120x2880',
  '21:9|1mp':'1536x672',  '21:9|2mp':'2176x928',  '21:9|4mp':'3040x1312', '21:9|6mp':'3744x1600', '21:9|8mp':'4320x1856', '21:9|12mp':'5280x2272', '21:9|16mp':'6112x2624',
  '1:1|1mp':'1024x1024',  '1:1|2mp':'1408x1408',  '1:1|4mp':'2048x2048',  '1:1|6mp':'2464x2464',  '1:1|8mp':'2816x2816',  '1:1|12mp':'3456x3456',  '1:1|16mp':'4096x4096',
};

export const PIKA_6STEP_KNOTS = '1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0';
export const GAL_PAGE_SIZE = 8;
export const MAX_TERM_LINES = 2000;
export const DEFAULT_STEP = { swap: 'ps-2', video: 'pv-2', image: 'pi-2', upscale: 'pu-1' };
export const HW_DOCK_STORAGE_KEY = 'tela.ui.hwDockCollapsed';
export const TELA_REF_DRAG_MIME = 'application/x-tela-ref-idx';
export const ANSI_16 = [
  '#1e293b', '#ef4444', '#22c55e', '#eab308', '#3b82f6', '#a855f7', '#06b6d4', '#e2e8f0',
  '#64748b', '#f87171', '#4ade80', '#facc15', '#60a5fa', '#c084fc', '#22d3ee', '#ffffff'
];
export const downloadStateLabels = {
  pending: '未开始', downloading: '下载中', verifying: '校验并入库中',
  installed: '已入库', failed: '失败', cancelled: '已取消'
};
export const MODEL_DOWNLOAD_SOURCE_NAMES = {
  auto: '自动智能',
  hf_mirror: 'HF-Mirror 国内镜像',
  huggingface: 'HuggingFace 官方直连',
  modelscope: 'ModelScope 魔搭直连'
};
export const WORKSPACE_PREFS_KEY = 'tela.ui.workspace_prefs.v1';

export const lastDraftSent = { video: '', swap: '', image: '' };
export const refPopState = { el: null, at: 0, items: [], idx: 0 };

export const state = {
  swap: {
    engine: 'ref2va',
    rolePath: '', roleUrl: '', roleName: '',
    vidPath: '', vidUrl: '', vidName: '', vidMeta: null,
    extraRefs: [], refmods: [], maskPath: '', maskName: '',
    pins: '', keyframeUntil: 0.9,
    target: '', roleDesc: '', charType: 'realistic', isTurnaround: false, blurMode: 'none',
    aspect: 'auto', mp: '0.98', customW: 736, customH: 1312, durMode: 'preview_5s', startSec: 0,
    frames: null, attnQuant: 'auto',
    lora: 'auto', loraStr: 1.0, extraLoras: [], customPrompt: '', sceneNote: '',
    sparkReblockReuse: 'on',
    upscaleMode: 'off',
    upscaler: 'off', upscalerScale: 2, upscalerQuant: 'int8',
    upscalerDetail: 1.0, upscalerInterval: 15, upscalerColorFix: 'lab', upscalerTile: 0, lastUpscaler: 'relayvsr',
    latentUpscaler: 'off', lastLatentUpscaler: '3d_conv_v1', latentUpscalerMode: 'split',
    latentUpscalerS1: 0, latentUpscalerS2: 0, latentUpscalerSplitSigma: '',
    latentUpscalerDenoise: 0.45, latentUpscalerScale: 2, latentUpscalerSize: '',
    controlnet: 'off', controlMedia: '', controlName: '', controlStrength: 1.0, controlStart: 0.0, controlEnd: 1.0,
    dials: [],
    outName: '', batchCount: 1, batchSeedMode: 'random'
  },
  video: {
    submode: 'standard',
    singlePath: '', singleUrl: '', singleName: '',
    multiItems: [], // {path, url, name, media_type, sizeMode, promptOnly}
    firstPath: '', firstUrl: '', firstName: '',
    lastPath: '', lastUrl: '', lastName: '',
    audioPath: '', audioName: '',
    canvasPath: '', canvasUrl: '', canvasName: '',
    maskPath: '', maskUrl: '', maskName: '',
    dubPath: '', dubName: '', dubUrl: '', dubMeta: null,
    extendPath: '', extendName: '', extendUrl: '', extendMeta: null,
    extendFrames: 0, extendAt: '', extendNoAudio: false, extendSoft: false,
    maskInvert: false, maskGrow: 0, maskFeather: 8, denoise: 0.85, diffDiffusion: 'auto', facefix: false,
    refmods: [],
    shotsMode: 'frames', // frames | refmod
    shotsFollowFirst: true,
    shotsSplitExport: false,
    shotsRefs: [], // {path, url, name, media_type, sizeMode, promptOnly}
    shots: [{ prompt: '', seconds: 5, chain: true }, { prompt: '', seconds: 5, chain: true }],
    prompt: '', aspect: '16:9', mp: '0.98', customW: 1280, customH: 736, seconds: 5, durCustomMode: false,
    audioMode: 'generate', lora: 'auto', loraStr: 1.0, extraLoras: [],
    sparkReblockReuse: 'on',
    upscaleMode: 'off',
    upscaler: 'off', upscalerScale: 2, upscalerQuant: 'int8',
    upscalerDetail: 1.0, upscalerInterval: 15, upscalerColorFix: 'lab', upscalerTile: 0, lastUpscaler: 'relayvsr',
    latentUpscaler: 'off', lastLatentUpscaler: '3d_conv_v1', latentUpscalerMode: 'split',
    latentUpscalerS1: 0, latentUpscalerS2: 0, latentUpscalerSplitSigma: '',
    latentUpscalerDenoise: 0.45, latentUpscalerScale: 2, latentUpscalerSize: '',
    controlnet: 'off', controlMedia: '', controlName: '', controlStrength: 1.0, controlStart: 0.0, controlEnd: 1.0,
    dials: [],
    proCustomized: false,
    outName: '', batchCount: 1, batchSeedMode: 'random'
  },
  image: {
    submode: 'standard',
    refs: [], // {path, url, name, sizeMode, promptOnly}
    canvasPath: '', canvasUrl: '', canvasName: '',
    maskPath: '', maskUrl: '', maskName: '',
    maskInvert: false, maskGrow: 0, maskFeather: 12, denoise: 0.75, diffDiffusion: 'auto', facefix: false,
    refmods: [],
    prompt: '', aspect: '9:16', mp: '4mp', customW: 1536, customH: 2720, lora: 'none', loraStr: 0.8, extraLoras: [],
    colorMatch: 'off', upscaler: 'off', upscalerScale: 2, upscalerQuant: 'int8',
    upscalerDetail: 1.0, upscalerInterval: 15, upscalerColorFix: 'lab', upscalerTile: 0, lastUpscaler: 'relayvsr',
    dials: [],
    outName: '', batchCount: 1, batchSeedMode: 'random'
  },
  upscale: {
    inputPath: '', inputUrl: '', inputName: '', inputMediaType: '', inputMeta: null,
    upscaler: 'relayvsr', scale: 2, quant: 'int8',
    detail: 1.0, interval: 15, colorFix: 'lab', batchSize: 0, overlap: 2, tile: 0, tileOverlap: 64, noise: 1.0,
    outName: '', batchCount: 1, batchSeedMode: 'random'
  }
};

export class EventBus {
  constructor() {
    this._listeners = new Map();
  }
  on(event, fn) {
    if (typeof fn !== 'function') return () => {};
    let set = this._listeners.get(event);
    if (!set) {
      set = new Set();
      this._listeners.set(event, set);
    }
    set.add(fn);
    return () => this.off(event, fn);
  }
  off(event, fn) {
    this._listeners.get(event)?.delete(fn);
  }
  emit(event, payload) {
    const set = this._listeners.get(event);
    if (!set || !set.size) return;
    for (const fn of [...set]) {
      try { fn(payload); } catch {}
    }
  }
}

const MUTABLE_STORE_DEFAULTS = {
  appStatus: () => null,
  recipes: () => [],
  promptBank: () => ({ temp: [], saved: [] }),
  galleryItems: () => [],
  galPageByTask: () => ({ swap: 1, video: 1, image: 1, upscale: 1 }),
  galStarredOnly: () => false,
  autoShutdownSnap: () => ({ enabled: false, delay_sec: 180, countdown_active: false, remaining_sec: 0, shutdown_at_epoch: null, reason: '' }),
  _autoShutdownTimer: () => null,
  _shutdownPromptedOnce: () => false,
  activeStageItem: () => null,
  mode: () => 'beginner',
  task: () => 'swap',
  activeRecipeId: () => '',
  expertOverride: () => false,
  lastPreviewPlan: () => null,
  previewTimer: () => null,
  previewSeq: () => 0,
  mgrPrec: () => 'int4',
  mgrPkgs: () => new Set(['swap']),
  parsedComfyCache: () => null,
  filePickTarget: () => '',
  sseSource: () => null,
  taskPollTimer: () => null,
  taskLogText: () => '',
  logAutoScroll: () => true,
  _logScrollRaf: () => 0,
  _logProgrammaticScroll: () => false,
  _logProgTimer: () => null,
  taskLogRawLines: () => [],
  refmodDraftRefs: () => [],
  pendingShotRefmodAttach: () => null,
  pendingSingleShotIdx: () => -1,
  queueSnap: () => ({ paused: false, active: null, pending: [], pending_count: 0, total_queued: 0, history_count: 0, system_busy: false, system_title: '' }),
  historyItems: () => [],
  historySelected: () => new Set(),
  historySearchTimer: () => null,
  taskDrawerTab: () => 'queue',
  mcpStatus: () => null,
  pendingQueueMode: () => false,
  lastSeenCompletionSeq: () => 0,
  _galleryReloadPromise: () => null,
  _submittingGen: () => false,
  aiVidPromptFailed: () => false,
  _promptExpandTarget: () => null,
  _promptExpandShotIdx: () => -1,
  _promptExpandNoCut: () => false,
  _layoutStickyObserver: () => null,
  _hwTimer: () => null,
  activeRefDrag: () => null,
  readinessKey: () => '',
  modelReadiness: () => null,
  preflightPlan: () => null,
  userCollapsedLog: () => false,
  modelDownloadTask: () => null,
  _swapPipState: () => null,
  cfgVramBudgetMode: () => 'recommended',
  activeSettingsTab: () => 'models',
  _settingsSnapshot: () => null,
  _settingsAutoSaving: () => false,
  updateInfo: () => null,
  updateChecking: () => false,
  _integrityLocked: () => false,
  _ackedBootId: () => '',
  _workspacePrefsReady: () => false,
  _wsSaveTimer: () => null,
};

export class StudioStore {
  constructor() {
    this.bus = new EventBus();
    this._batchDepth = 0;
    this._batchChanged = new Set();
    this._data = {
      state,
      lastDraftSent,
      refPopState,
    };
    for (const [k, init] of Object.entries(MUTABLE_STORE_DEFAULTS)) {
      this._data[k] = init();
      Object.defineProperty(this, k, {
        configurable: true,
        enumerable: true,
        get: () => this._data[k],
        set: (val) => {
          if (Object.is(this._data[k], val)) return;
          this._data[k] = val;
          if (this._batchDepth > 0) {
            this._batchChanged.add(k);
          } else {
            this.bus.emit(`change:${k}`, val);
            this.bus.emit('change', { keys: [k] });
          }
        },
      });
    }
    ['state', 'lastDraftSent', 'refPopState'].forEach(refKey => {
      Object.defineProperty(this, refKey, {
        configurable: true,
        enumerable: true,
        get: () => this._data[refKey],
      });
    });
  }

  get(key) {
    return this._data[key];
  }

  set(key, val) {
    if (key in MUTABLE_STORE_DEFAULTS) {
      this[key] = val;
    } else {
      if (Object.is(this._data[key], val)) return;
      this._data[key] = val;
      if (this._batchDepth > 0) this._batchChanged.add(key);
      else {
        this.bus.emit(`change:${key}`, val);
        this.bus.emit('change', { keys: [key] });
      }
    }
  }

  batch(fn) {
    this._batchDepth += 1;
    try {
      return fn(this);
    } finally {
      this._batchDepth -= 1;
      if (this._batchDepth === 0 && this._batchChanged.size > 0) {
        const keys = [...this._batchChanged];
        this._batchChanged.clear();
        for (const k of keys) this.bus.emit(`change:${k}`, this._data[k]);
        this.bus.emit('change', { keys });
      }
    }
  }

  on(event, fn) { return this.bus.on(event, fn); }
  off(event, fn) { return this.bus.off(event, fn); }
  emit(event, payload) { return this.bus.emit(event, payload); }
}

export const store = new StudioStore();

// Install configurable live globalThis getters/setters forwarding directly to store.<key>
// so both ESM modules and Node VM / CJS harness evaluations share identical mutable state.
const _globalDescriptors = {};
for (const k of Object.keys(MUTABLE_STORE_DEFAULTS)) {
  _globalDescriptors[k] = {
    configurable: true,
    enumerable: true,
    get() { return store._data[k]; },
    set(val) { store[k] = val; },
  };
}
Object.defineProperties(globalThis, _globalDescriptors);
Object.assign(globalThis, {
  VIDEO_SIZES,
  IMAGE_SIZES,
  PIKA_6STEP_KNOTS,
  GAL_PAGE_SIZE,
  MAX_TERM_LINES,
  DEFAULT_STEP,
  HW_DOCK_STORAGE_KEY,
  TELA_REF_DRAG_MIME,
  ANSI_16,
  downloadStateLabels,
  MODEL_DOWNLOAD_SOURCE_NAMES,
  WORKSPACE_PREFS_KEY,
  lastDraftSent,
  refPopState,
  state,
  EventBus,
  StudioStore,
  store,
});


/* ================= ROCm / AMD compatibility layer (v0.5.3 ESM port) ================= */

function _rocmI18nText(s) {
  const i18n = (typeof I18n !== 'undefined' && I18n) || (typeof globalThis !== 'undefined' ? globalThis.I18n : null);
  return i18n && typeof i18n.text === 'function' ? i18n.text(s) : String(s ?? '');
}

function _rocmEsc(s) {
  const fn = (typeof globalThis !== 'undefined' && typeof globalThis.esc === 'function')
    ? globalThis.esc
    : (typeof esc === 'function' ? esc : null);
  if (fn) return fn(s);
  return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function _rocmAppStatus() {
  return (typeof globalThis !== 'undefined' ? globalThis.appStatus : null);
}

export function rocmImageEngine() {
  return _rocmAppStatus()?.env?.doctor?.backend === 'rocm';
}
export function rocmCanvas() {
  return rocmImageEngine() && _rocmAppStatus()?.env?.doctor?.capabilities?.inpaint === true;
}

export function rocmT2V() {
  const caps = _rocmAppStatus()?.env?.doctor?.capabilities;
  return rocmImageEngine() && caps?.video === true && caps?.text_to_video === true;
}
export function rocmVideoGuide() {
  return rocmT2V() && _rocmAppStatus()?.env?.doctor?.capabilities?.video_reference_files === true;
}
export function rocmVideoExtendCapability() {
  if (!rocmImageEngine()) return null;
  const doctor = _rocmAppStatus()?.env?.doctor;
  const ve = doctor?.capabilities?.video_extend;
  if (!ve || typeof ve !== 'object' || ve.supported !== true) return null;
  if (ve.cli != null && ve.cli !== 'render --extend') return null;
  if (String(doctor?.gpu_arch || '').split(':')[0] !== 'gfx1100') return null;
  return ve;
}
export function rocmVideoExtendReason() {
  if (!rocmImageEngine()) return '';
  const doctor = _rocmAppStatus()?.env?.doctor;
  const ve = doctor?.capabilities?.video_extend;
  if (!ve || typeof ve !== 'object') return '当前 ROCm 引擎未声明视频续写能力（capabilities.video_extend），请更新引擎。';
  if (ve.supported !== true) return '当前 ROCm 引擎声明视频续写不可用（video_extend.supported 不为 true）。';
  if (ve.cli != null && ve.cli !== 'render --extend') return '当前 ROCm 引擎的 video_extend.cli 不受支持：' + String(ve.cli) + '。';
  const arch = String(doctor?.gpu_arch || '').split(':')[0];
  if (arch !== 'gfx1100') return 'ROCm 视频续写仅支持 gfx1100，当前设备：' + (arch || '未知') + '。';
  return '';
}
export function rocmVideoDub() {
  const caps = _rocmAppStatus()?.env?.doctor?.capabilities;
  return rocmT2V() && caps?.video_dub === true && rocmGfx11();
}
export function rocmRefmodContract() {
  if (!rocmImageEngine()) return null;
  const caps = _rocmAppStatus()?.env?.doctor?.capabilities || {};
  if (caps.refmod !== true || caps.refmod_render !== true || caps.refmod_visual === false) return null;
  return {
    refmod: true,
    build: caps.refmod_build === true,
    render: true,
    visual: true,
    audio: caps.refmod_audio === true,
    deviceValidated: caps.refmod_device_validated === true,
    supportedRoutes: Array.isArray(caps.refmod_supported_routes) ? caps.refmod_supported_routes : ['FL2VA', 'Ref2VA'],
    rejectedRoutes: Array.isArray(caps.refmod_rejected_routes)
      ? caps.refmod_rejected_routes
      : ['audio_refmod', 'remake', 'inpaint', 'extend', 'dub', 'chained_upscaler'],
  };
}
export function rocmRefmodRender() {
  return !!rocmRefmodContract();
}
export function rocmRefmodBuild() {
  const contract = rocmRefmodContract();
  return !!(contract && contract.build);
}
export function rocmVideoDubValidated() {
  return _rocmAppStatus()?.env?.doctor?.capabilities?.video_dub_device_validated === true;
}
export const ROCM_LATENT_UPSCALER_MODES = ['split', 'refine', 'upscale_only'];
export function rocmVideoLatentUpscaler() {
  const caps = _rocmAppStatus()?.env?.doctor?.capabilities;
  return rocmT2V() && caps?.latent_upscaler === true;
}
export function rocmVideoLatentUpscalerModes() {
  if (!rocmVideoLatentUpscaler()) return [];
  const caps = _rocmAppStatus()?.env?.doctor?.capabilities;
  const declared = Array.isArray(caps?.latent_upscaler_modes) ? caps.latent_upscaler_modes : null;
  if (!declared) return [...ROCM_LATENT_UPSCALER_MODES];
  return ROCM_LATENT_UPSCALER_MODES.filter(m => declared.includes(m));
}
export function rocmVideoLatentUpscalerValidated() {
  return _rocmAppStatus()?.env?.doctor?.capabilities?.latent_upscaler_device_validated === true;
}
export function rocmVideoLatentUpscalerForSubmode() {
  const sub = String(state.video?.submode || 'standard').trim().toLowerCase();
  return rocmVideoLatentUpscaler() && rocmVideoLatentUpscalerModes().length > 0
    && ['standard', 'fl2va', 'multiref'].includes(sub);
}
export function rocmVideoLatentUpscalerReason() {
  if (!rocmImageEngine()) return '';
  if (!rocmT2V()) return '当前 ROCm 引擎不支持标准视频生成，潜空间二采不可用。';
  const caps = _rocmAppStatus()?.env?.doctor?.capabilities;
  if (caps?.latent_upscaler !== true) return '当前 ROCm 引擎未声明潜空间二采能力（capabilities.latent_upscaler），请更新引擎。';
  if (!rocmVideoLatentUpscalerModes().length) return '当前 ROCm 引擎未声明可用的潜空间二采模式（latent_upscaler_modes）。';
  return '';
}
export function rocmLatentUpscalerResolved(selVal) {
  const raw = String(selVal || 'off').trim();
  const low = raw.toLowerCase();
  if (!raw || low === 'off' || low === 'none') return { active: false, hit: null };
  const lus = _rocmAppStatus()?.models?.available_latent_upscalers || [];
  let hit = lus.find(u => {
    const fn = String(u.filename || '').toLowerCase();
    const abs = String(u.abs_path || '').toLowerCase();
    return low === fn || low === fn.split('/').pop() || low === abs;
  });
  if (!hit && (low === 'lms_v01' || low === 'lms-v01' || low === 'lms')) {
    hit = lus.find(u => String(u.variant || '').toLowerCase() === 'lms_v01' || String(u.filename || '').toLowerCase().includes('lms'));
  } else if (!hit && (low === '3d_conv_v1' || low === '3dconv_v1' || low === '3d-conv-v1')) {
    hit = lus.find(u => String(u.variant || '').toLowerCase() === '3d_conv_v1' || !String(u.filename || '').toLowerCase().includes('lms'));
  } else if (!hit && (low === 'auto' || low === 'default' || low === '3dconv' || low === '3d-conv')) {
    hit = lus.find(u => String(u.variant || '').toLowerCase() === '3d_conv_v1') || lus[0] || null;
  }
  return { active: true, hit: hit || null };
}
export function rocmVideoLatentUpscalerSetupError(selVal, modeVal) {
  if (!rocmImageEngine()) return '';
  const raw = String(selVal || 'off').trim();
  if (!raw || ['off', 'none'].includes(raw.toLowerCase())) return '';
  if (!rocmT2V()) return '当前 ROCm 引擎不支持标准视频生成，潜空间二采不可用。';
  const caps = _rocmAppStatus()?.env?.doctor?.capabilities;
  if (caps?.latent_upscaler !== true) return '当前 ROCm 引擎未声明潜空间二采能力（capabilities.latent_upscaler），请更新引擎。';
  const modes = rocmVideoLatentUpscalerModes();
  const mode = String(modeVal || 'split').trim().toLowerCase() || 'split';
  if (!modes.length) return '当前 ROCm 引擎未声明可用的潜空间二采模式（latent_upscaler_modes）。';
  if (!modes.includes(mode)) return '当前 ROCm 引擎不支持潜空间二采模式 ' + mode + '；可用：' + modes.join('、') + '。';
  const hit = rocmLatentUpscalerResolved(raw).hit;
  if (!hit) {
    if (String(raw).toLowerCase().includes('lms')) return '未检测到 H3 LMS v0.1 锐度潜空间二采模型，请在「模型管家」下载对应权重（models/latent_upscale_models/）。';
    if (['3d_conv_v1', '3dconv_v1', '3d-conv-v1', 'auto', 'default'].includes(String(raw).toLowerCase())) {
      return '未检测到 H3 3D-Conv v1 潜空间二采模型，请在「模型管家」下载对应权重（models/latent_upscale_models/）。';
    }
    return '未检测到 H3 3D-Conv Latent Upscaler 模型，请在「模型管家」下载对应权重（models/latent_upscale_models/）。';
  }
  if (rocmPika(rocmAcceleration.mode)) return '潜空间二采不支持 Pika Flex 的 LCM 采样路线，请切换到 Euler 采样或关闭潜空间二采。';
  if (rocmCache(rocmAcceleration.mode)) return '潜空间二采要求步间缓存关闭（--step-cache off），请关闭 TeaCache/Taylor 或关闭潜空间二采。';
  return '';
}
export function syncRocmVideoLatentUpscalerGate() {
  if (typeof document === 'undefined' || !document.getElementById) return;
  const active = rocmImageEngine();
  const allowed = active && rocmVideoLatentUpscalerForSubmode();
  document.documentElement?.classList?.toggle('rocm-latent-upscaler', !!allowed);
  const modes = rocmVideoLatentUpscalerModes();
  const modeSel = document.getElementById('pvLuMode');
  if (modeSel && modeSel.options) {
    for (const opt of modeSel.options) {
      const dis = active && !modes.includes(opt.value);
      opt.disabled = dis;
      opt.hidden = dis;
    }
    if (active && modes.length && !modes.includes(modeSel.value)) {
      const next = modes.includes('split') ? 'split' : modes[0];
      modeSel.value = next;
      if (state.video) state.video.latentUpscalerMode = next;
    }
  }
  if (typeof document.querySelectorAll === 'function') {
    document.querySelectorAll('#proRail .rail-btn[data-step="pv-5"]').forEach(btn => btn.classList?.toggle('hidden', !allowed));
  }
  if (active && state.video) {
    const seg = document.getElementById('pvLuSeg');
    const onBtn = seg?.querySelector?.('[data-val="on"]') || null;
    if (onBtn) {
      onBtn.disabled = !allowed;
      onBtn.title = allowed ? '' : _rocmI18nText(rocmVideoLatentUpscalerReason() || '当前 ROCm 视频子模式不支持潜空间二采');
    }
  }
}
export const ROCM_CHAINED_MODEL_SCALES = Object.freeze({
  relayvsr: Object.freeze([2, 4]),
  'seedvr2-3b': Object.freeze([2]),
});
export const ROCM_CHAINED_ROUTES = Object.freeze(['text_to_video', 'fl2va', 'ref2va']);

function _rocmChainedContractFromVu(vu) {
  if (!vu || typeof vu !== 'object' || vu.chained !== true) return null;
  if (vu.available === true && vu.target && vu.target !== 'video') return null;
  if (!Array.isArray(vu.chained_models) || !vu.chained_upscalers || typeof vu.chained_upscalers !== 'object') return null;
  const models = [];
  const upscalers = {};
  for (const model of ['relayvsr', 'seedvr2-3b']) {
    if (!vu.chained_models.includes(model)) continue;
    if (model === 'seedvr2-3b' && vu.seedvr2_chained === false) continue;
    const rawScales = vu.chained_upscalers[model];
    if (!Array.isArray(rawScales)) continue;
    const allowed = ROCM_CHAINED_MODEL_SCALES[model];
    const scales = [];
    for (const raw of rawScales) {
      if (typeof raw === 'boolean') continue;
      const sc = Number(raw);
      if (!Number.isFinite(sc) || Math.trunc(sc) !== sc) continue;
      if (!allowed.includes(sc) || scales.includes(sc)) continue;
      scales.push(sc);
    }
    if (scales.length) {
      models.push(model);
      upscalers[model] = scales.sort((a, b) => a - b);
    }
  }
  if (!models.length) return null;
  let routes = [...ROCM_CHAINED_ROUTES];
  if (Array.isArray(vu.chained_routes)) {
    routes = [];
    for (const raw of vu.chained_routes) {
      const r = String(raw || '').trim().toLowerCase();
      if (ROCM_CHAINED_ROUTES.includes(r) && !routes.includes(r)) routes.push(r);
    }
  }
  const allScales = [...new Set(Object.values(upscalers).flat())].sort((a, b) => a - b);
  return {
    models,
    upscalers,
    scales: allScales,
    routes,
    audio: String(vu.chained_audio || ''),
    intermediateLossy: vu.chained_intermediate_lossy === true,
    deviceValidated: vu.chained_device_validated === true,
    generationOnlyVideo: vu.chained_generation_only_video !== false,
    seedvr2Weights: Array.isArray(vu.seedvr2_weights) ? vu.seedvr2_weights.slice() : [],
    seedvr2Quant: Array.isArray(vu.seedvr2_quant) ? vu.seedvr2_quant.slice() : [],
    raw: vu,
  };
}

export function rocmVideoChainedContract() {
  if (!rocmImageEngine()) return null;
  const vu = _rocmAppStatus()?.env?.doctor?.capabilities?.video_upscale;
  return _rocmChainedContractFromVu(vu);
}
export function rocmVideoChained() {
  return !!rocmVideoChainedContract();
}
export function rocmVideoChainedModels() {
  return rocmVideoChainedContract()?.models || [];
}
export function rocmVideoChainedScales() {
  return rocmVideoChainedContract()?.scales || [];
}
export function rocmVideoChainedDeviceValidated() {
  return rocmVideoChainedContract()?.deviceValidated === true;
}
export function rocmVideoChainedRouteForSubmode() {
  const sub = String(state.video?.submode || 'standard').trim().toLowerCase();
  if (sub === 'fl2va') return 'fl2va';
  if (sub === 'multiref') return 'ref2va';
  if (sub === 'standard') {
    return (String(state.video?.singlePath || '').trim() || String(state.video?.singleName || '').trim())
      ? 'fl2va' : 'text_to_video';
  }
  return '';
}
export function rocmVideoChainedForSubmode() {
  const contract = rocmVideoChainedContract();
  if (!contract || !rocmT2V()) return false;
  const route = rocmVideoChainedRouteForSubmode();
  return !!route && contract.routes.includes(route);
}
export function rocmVideoChainedReason() {
  if (!rocmImageEngine()) return '';
  if (!rocmT2V()) return '当前 ROCm 引擎不支持标准视频生成，像素超分不可用。';
  const vu = _rocmAppStatus()?.env?.doctor?.capabilities?.video_upscale;
  if (!vu || typeof vu !== 'object' || vu.chained !== true) {
    return '当前 ROCm 引擎未声明串联像素超分能力（capabilities.video_upscale.chained），请更新引擎或关闭像素超分。';
  }
  const contract = _rocmChainedContractFromVu(vu);
  if (!contract) {
    return '当前 ROCm 引擎未声明可用的串联超分模型/倍率（chained_models / chained_upscalers），请更新引擎。';
  }
  const sub = String(state.video?.submode || 'standard').trim().toLowerCase();
  if (!['standard', 'fl2va', 'multiref'].includes(sub)) {
    return '当前 ROCm 视频子模式不支持串联像素超分；仅支持标准 T2V / FL2VA / Ref2VA 视频生成。';
  }
  const route = rocmVideoChainedRouteForSubmode();
  if (!route || !contract.routes.includes(route)) {
    return `当前 ROCm 引擎串联像素超分不支持该路线（${route || 'unknown'}，chained_routes=${contract.routes.join('、') || '无'}）。`;
  }
  return '';
}

function _rocmChainedNum(raw) {
  if (raw === null || raw === undefined || raw === '' || typeof raw === 'boolean') return 0;
  const n = Number(raw);
  return Number.isFinite(n) ? n : 0;
}
function _rocmChainedRecordScale(rec) {
  if (!rec || typeof rec !== 'object') return 0;
  for (const key of ['scale_factor', 'upscale_factor', 'scale']) {
    if (rec[key] !== undefined && rec[key] !== null && rec[key] !== '') {
      const n = _rocmChainedNum(rec[key]);
      if (n > 0) return Math.round(n);
    }
  }
  const tags = `${rec.variant || ''} ${rec.filename || ''} ${rec.abs_path || ''}`.toLowerCase();
  if (/(^|[^0-9])x4([^0-9]|$)|_4x|4x_/.test(tags)) return 4;
  if (/(^|[^0-9])x2([^0-9]|$)|_2x|2x_/.test(tags)) return 2;
  return 0;
}
function _rocmSeedVrVariantOf(rec) {
  const v = String(rec?.variant || '').trim().toLowerCase();
  if (v === '3b' || v === '7b') return v;
  const fn = String(rec?.filename || rec?.abs_path || '').toLowerCase();
  if (fn.includes('7b')) return '7b';
  if (fn.includes('3b') || fn.includes('seedvr2')) return '3b';
  return '';
}
export function rocmVideoChainedReadyModels() {
  const contract = rocmVideoChainedContract();
  if (!contract) return [];
  const m = _rocmAppStatus()?.models || {};
  if (Array.isArray(m.rocm_video_chained_ready_models)) {
    return contract.models.filter(x => m.rocm_video_chained_ready_models.includes(x));
  }
  const hasArrays = Array.isArray(m.available_upscalers) || Array.isArray(m.available_upscaler_vaes);
  if (!hasArrays) {
    if (typeof m.rocm_video_chained_ready === 'boolean') {
      return m.rocm_video_chained_ready ? contract.models.slice() : [];
    }
    return contract.models.slice();
  }
  const ckpts = Array.isArray(m.available_upscalers) ? m.available_upscalers : [];
  const vaes = Array.isArray(m.available_upscaler_vaes) ? m.available_upscaler_vaes : [];
  const ready = [];
  for (const model of contract.models) {
    if (model === 'relayvsr') {
      for (const sc of contract.upscalers.relayvsr || []) {
        const ck = ckpts.find(u => String(u?.family || '').toLowerCase() === 'relayvsr'
          && u?.compatible !== false && _rocmChainedRecordScale(u) === sc);
        const vae = vaes.find(v => String(v?.family || '').toLowerCase() === 'relayvsr'
          && _rocmChainedRecordScale(v) === sc);
        if (ck && vae) { ready.push(model); break; }
      }
    } else if (model === 'seedvr2-3b') {
      const ck = ckpts.find(u => String(u?.family || '').toLowerCase() === 'seedvr2'
        && u?.compatible !== false && _rocmSeedVrVariantOf(u) === '3b');
      const vae = vaes.find(v => String(v?.family || '').toLowerCase() === 'seedvr2');
      if (ck && vae) ready.push(model);
    }
  }
  return ready;
}
export function rocmVideoChainedReadyScalesByModel() {
  const contract = rocmVideoChainedContract();
  if (!contract) return {};
  const m = _rocmAppStatus()?.models || {};
  const readyModels = rocmVideoChainedReadyModels();
  const out = {};
  if (m.rocm_video_chained_ready_scales_by_model && typeof m.rocm_video_chained_ready_scales_by_model === 'object') {
    for (const model of contract.models) {
      const raw = m.rocm_video_chained_ready_scales_by_model[model];
      out[model] = readyModels.includes(model) && Array.isArray(raw)
        ? raw.map(Number).filter(sc => (contract.upscalers[model] || []).includes(sc))
        : [];
    }
    return out;
  }
  const hasArrays = Array.isArray(m.available_upscalers) || Array.isArray(m.available_upscaler_vaes);
  if (!hasArrays && Array.isArray(m.rocm_video_chained_ready_scales)) {
    const flat = m.rocm_video_chained_ready_scales.map(Number);
    for (const model of contract.models) {
      out[model] = readyModels.includes(model)
        ? (contract.upscalers[model] || []).filter(sc => flat.includes(sc))
        : [];
    }
    return out;
  }
  if (!hasArrays) {
    for (const model of contract.models) {
      out[model] = readyModels.includes(model) ? (contract.upscalers[model] || []).slice() : [];
    }
    return out;
  }
  const ckpts = Array.isArray(m.available_upscalers) ? m.available_upscalers : [];
  const vaes = Array.isArray(m.available_upscaler_vaes) ? m.available_upscaler_vaes : [];
  for (const model of contract.models) {
    if (!readyModels.includes(model)) { out[model] = []; continue; }
    if (model === 'relayvsr') {
      out[model] = (contract.upscalers.relayvsr || []).filter(sc =>
        ckpts.some(u => String(u?.family || '').toLowerCase() === 'relayvsr'
          && u?.compatible !== false && _rocmChainedRecordScale(u) === sc)
        && vaes.some(v => String(v?.family || '').toLowerCase() === 'relayvsr'
          && _rocmChainedRecordScale(v) === sc));
    } else if (model === 'seedvr2-3b') {
      const ck = ckpts.find(u => String(u?.family || '').toLowerCase() === 'seedvr2'
        && u?.compatible !== false && _rocmSeedVrVariantOf(u) === '3b');
      const vae = vaes.find(v => String(v?.family || '').toLowerCase() === 'seedvr2');
      out[model] = ck && vae ? (contract.upscalers['seedvr2-3b'] || []).slice() : [];
    } else {
      out[model] = [];
    }
  }
  return out;
}
function _rocmChainedSplitSpec(raw) {
  const text = String(raw || '').trim();
  if (!text) return { base: '', mods: [] };
  const offset = text.length >= 2 && text[1] === ':' && /[A-Za-z]/.test(text[0]) ? 2 : 0;
  const tail = text.slice(offset);
  if (!tail.includes(':')) return { base: text, mods: [] };
  const merged = [];
  for (const part of tail.split(':')) {
    if (merged.length && /=[A-Za-z]$/.test(merged[merged.length - 1]) && /^[\\/]/.test(part)) {
      merged[merged.length - 1] = merged[merged.length - 1] + ':' + part;
    } else {
      merged.push(part);
    }
  }
  if (merged.length === 1) return { base: text, mods: [] };
  return { base: text.slice(0, offset) + merged[0], mods: merged.slice(1) };
}
export function rocmVideoChainedModelInfo(raw) {
  const text = String(raw || '').trim();
  const low = text.toLowerCase();
  if (!text || low === 'off' || low === 'none') return { model: '', active: false, scale: 0, scaleConflict: false, alias7b: false };
  const split = _rocmChainedSplitSpec(text);
  const base = split.base;
  const baseNorm = base.replace(/\\/g, '/');
  const baseLow = baseNorm.toLowerCase();
  const baseName = baseLow.split('/').pop() || baseLow;
  let modScale = 0;
  let scaleConflict = false;
  for (const tok of split.mods) {
    const t = String(tok || '').trim();
    if (!t) continue;
    if (!t.includes('=') && /^x[0-9]/i.test(t)) {
      const n = Number(t.slice(1));
      const sc = Number.isFinite(n) && Math.trunc(n) === n ? n : 0;
      if (modScale && modScale !== sc) scaleConflict = true;
      if (sc) modScale = sc;
    }
  }
  const isSeven = (baseLow.includes('seedvr2') || baseLow.includes('seedvr2-7b') || baseLow.includes('seedvr2_7b'))
    && (baseName.includes('7b') || baseLow.includes('seedvr2-7b') || baseLow.includes('seedvr2_7b'));
  let model = '';
  let active = true;
  if (isSeven) model = 'seedvr2-7b';
  else if (baseLow.includes('seedvr2')) model = 'seedvr2-3b';
  else if (baseLow.includes('relayvsr')) model = 'relayvsr';
  else if (baseNorm.includes('/') || baseLow.endsWith('.safetensors')) model = 'relayvsr';
  else { model = 'unsupported'; active = true; }
  let fixedScale = 0;
  if (model === 'relayvsr') {
    if (baseLow.includes('relayvsr-x4') || baseLow.includes('relayvsr_x4')) fixedScale = 4;
    else if (baseLow.includes('relayvsr-x2') || baseLow.includes('relayvsr_x2')) fixedScale = 2;
    else if (/(^|[_\-/])x4([^0-9]|$)|_4x|4x_/.test(baseName)) fixedScale = 4;
    else if (/(^|[_\-/])x2([^0-9]|$)|_2x|2x_/.test(baseName)) fixedScale = 2;
  } else if (model === 'seedvr2-3b') {
    fixedScale = 2;
  }
  return {
    model, active, base: baseNorm, mods: split.mods, modScale, fixedScale,
    scaleConflict: scaleConflict || (!!modScale && !!fixedScale && modScale !== fixedScale),
    alias7b: model === 'seedvr2-7b',
  };
}
export function rocmVideoChainedBf16Allowed(model, raw = '') {
  const contract = rocmVideoChainedContract();
  if (!contract) return false;
  if (model === 'seedvr2-3b') {
    if (contract.seedvr2Weights.length && !contract.seedvr2Weights.includes('bf16')) return false;
    if (contract.seedvr2Quant.length && !contract.seedvr2Quant.includes('bf16')) return false;
  }
  const m = _rocmAppStatus()?.models || {};
  const ckpts = Array.isArray(m.available_upscalers) ? m.available_upscalers : [];
  const info = rocmVideoChainedModelInfo(raw || model);
  const scale = info.modScale || info.fixedScale || (Number(state.video?.upscalerScale) || 2);
  let rec = null;
  if (model === 'relayvsr') {
    rec = ckpts.find(u => String(u?.family || '').toLowerCase() === 'relayvsr'
      && u?.compatible !== false && _rocmChainedRecordScale(u) === scale)
      || ckpts.find(u => String(u?.family || '').toLowerCase() === 'relayvsr' && u?.compatible !== false);
  } else if (model === 'seedvr2-3b') {
    rec = ckpts.find(u => String(u?.family || '').toLowerCase() === 'seedvr2'
      && u?.compatible !== false && _rocmSeedVrVariantOf(u) === '3b');
  }
  if (!rec) return true;
  const prec = String(rec.precision || '').toLowerCase();
  if (prec === 'int8') return false;
  if (prec === 'bf16' || prec === 'fp16') return true;
  return rec.supports_bf16_optout === true;
}
export function rocmVideoChainedSetupError(rawUpscaler, rawScale, rawQuant, opts = {}) {
  if (!rocmImageEngine()) return '';
  const info = rocmVideoChainedModelInfo(rawUpscaler);
  if (!info.active) return '';
  if (!rocmT2V()) return '当前 ROCm 引擎不支持标准视频生成，像素超分不可用。';
  const vu = _rocmAppStatus()?.env?.doctor?.capabilities?.video_upscale;
  if (!vu || typeof vu !== 'object' || vu.chained !== true) {
    return '当前 ROCm 引擎未声明串联像素超分能力（capabilities.video_upscale.chained），请更新引擎或关闭像素超分。';
  }
  const contract = _rocmChainedContractFromVu(vu);
  if (!contract) {
    return '当前 ROCm 引擎未声明可用的串联超分模型/倍率（chained_models / chained_upscalers），请更新引擎。';
  }
  if (!rocmVideoChainedForSubmode()) {
    return rocmVideoChainedReason() || '当前 ROCm 视频子模式不支持串联像素超分；仅支持标准 T2V / FL2VA / Ref2VA 视频生成。';
  }
  if (info.model === 'seedvr2-7b') {
    return 'ROCm 串联像素超分不支持 SeedVR2 7B Sharp（seedvr2-7b），请改用 SeedVR2 3B 或 RelayVSR。';
  }
  if (info.model === 'unsupported' || !contract.models.includes(info.model)) {
    return `当前 ROCm 引擎未声明该串联超分模型：${String(rawUpscaler || '')}；可用：${contract.models.join('、') || '无'}。`;
  }
  const label = info.model === 'seedvr2-3b' ? 'SeedVR2 3B' : 'RelayVSR';
  if (info.scaleConflict) return `${label} 倍率修饰符与所选模型/别名不一致。`;
  let scale = info.modScale || info.fixedScale || Math.round(_rocmChainedNum(rawScale) || 2);
  if (![2, 4].includes(scale)) return `ROCm 串联超分仅支持 2× 或 4× 倍率，当前倍率：${rawScale}。`;
  if (info.model === 'seedvr2-3b' && scale !== 2) {
    return 'ROCm 串联超分 SeedVR2 3B 仅支持 2× 倍率，请设为 2×。';
  }
  const declaredScales = contract.upscalers[info.model] || [];
  if (!declaredScales.includes(scale)) {
    return `当前 ROCm 引擎未声明 ${label} ×${scale} 串联超分倍率（可用：${declaredScales.join('、') || '无'}）。`;
  }
  const readyModels = rocmVideoChainedReadyModels();
  if (!readyModels.includes(info.model)) {
    if (info.model === 'seedvr2-3b') return '缺少 SeedVR2 3B 主权重或 EMA VAE，未下载前不可用。';
    return '缺少 RelayVSR 主权重或配套 Flash VAE，未下载前不可用。';
  }
  const readyScales = rocmVideoChainedReadyScalesByModel()[info.model] || [];
  if (!readyScales.includes(scale)) {
    return `缺少 ${label} ×${scale} 主权重或配套 VAE，未下载前不可用。`;
  }
  const q = String(rawQuant || 'int8').trim().toLowerCase() || 'int8';
  if (!['auto', 'int8', 'bf16'].includes(q)) {
    return `ROCm 串联超分不支持权重精度 ${q}；可用：auto、int8、bf16。`;
  }
  if (q === 'bf16' && !rocmVideoChainedBf16Allowed(info.model, rawUpscaler)) {
    return '预压制 INT8 超分权重不支持 BF16，请使用 INT8。';
  }
  if (!opts.ignoreLatent) {
    const luRaw = String(state.video?.latentUpscaler || 'off').trim().toLowerCase();
    if (luRaw && luRaw !== 'off' && luRaw !== 'none') {
      return '像素超分（--upscaler）与潜空间二采（--latent-upscaler）互斥，请关闭其中一个。';
    }
  }
  return '';
}
export function syncRocmVideoChainedUpscaleGate() {
  if (typeof document === 'undefined' || !document.getElementById) return;
  const active = rocmImageEngine();
  const t2v = rocmT2V();
  const contract = active ? rocmVideoChainedContract() : null;
  const allowed = !!(active && t2v && contract && rocmVideoChainedForSubmode());
  document.documentElement?.classList?.toggle('rocm-chained-upscale', allowed);
  if (typeof document.querySelectorAll === 'function') {
    document.querySelectorAll('#proRail .rail-btn[data-step="pv-6"]').forEach(btn => btn.classList?.toggle('hidden', !allowed));
  }
  let pHint = document.getElementById('pvChainedUpscaleHint');
  if (!pHint && active && document.getElementById('pv-6')) {
    const stack = document.querySelector('#pv-6 .stack');
    if (stack && typeof stack.insertAdjacentHTML === 'function') {
      stack.insertAdjacentHTML('beforeend', '<div id="pvChainedUpscaleHint" class="sub" style="margin-top:-2px;"></div>');
      pHint = document.getElementById('pvChainedUpscaleHint');
    }
  }
  let bHint = document.getElementById('bVidChainedUpscaleHint');
  if (!bHint && active) {
    const bSel = document.getElementById('bVidUpscaler');
    if (bSel && typeof bSel.insertAdjacentHTML === 'function') {
      bSel.insertAdjacentHTML('afterend', '<div id="bVidChainedUpscaleHint" class="sub" style="margin-top:4px;"></div>');
      bHint = document.getElementById('bVidChainedUpscaleHint');
    }
  }
  const readyModels = allowed ? rocmVideoChainedReadyModels() : [];
  const readyScales = allowed ? rocmVideoChainedReadyScalesByModel() : {};
  const reason = active && t2v && !allowed ? (rocmVideoChainedReason() || '当前 ROCm 视频子模式不支持串联像素超分') : '';
  const noReady = !!(allowed && readyModels.length === 0);
  const hintText = !active ? ''
    : (!t2v ? rocmVideoChainedReason()
      : !allowed ? reason
        : noReady ? '缺少 RelayVSR / SeedVR2 3B 超分权重或配套 VAE，请在「模型管家」下载超分模型包。'
          : (() => {
              const st = state.video || {};
              if (!String(st.upscaler || 'off').trim() || ['off', 'none'].includes(String(st.upscaler).trim().toLowerCase())) {
                return contract?.deviceValidated
                  ? 'ROCm 串联超分：生成视频后同一次渲染完成像素超分并保留生成音频（已实机验证）。'
                  : 'ROCm 串联超分：生成视频后同一次渲染完成像素超分并保留生成音频（未实机验证）。';
              }
              return rocmVideoChainedSetupError(st.upscaler, st.upscalerScale, st.upscalerQuant, { ignoreLatent: true });
            })());
  for (const el of [pHint, bHint]) {
    if (!el) continue;
    el.textContent = hintText || '';
    if (el.style) el.style.color = hintText && (noReady || allowed) ? 'var(--amber)' : '';
    el.classList?.toggle('hidden', !hintText);
  }
  const pixelAllowed = active && t2v && allowed && !noReady;
  const blockTitle = active && t2v && !allowed ? reason
    : (noReady ? '缺少 RelayVSR / SeedVR2 3B 超分权重或配套 VAE，请在「模型管家」下载超分模型包。' : '');
  const seg = document.getElementById('pvUpModeSeg');
  if (seg && typeof seg.querySelector === 'function') {
    const pxBtn = seg.querySelector('[data-val="pixel"]') || null;
    if (pxBtn) {
      pxBtn.disabled = active && t2v ? !pixelAllowed : false;
      if (pxBtn.disabled && blockTitle) pxBtn.title = _rocmI18nText(blockTitle);
      else pxBtn.removeAttribute?.('title');
    }
  }
  const toggle = document.getElementById('pvUpToggle');
  if (toggle) toggle.disabled = active && t2v ? !pixelAllowed : false;
  const opts = typeof document.querySelectorAll === 'function'
    ? [...document.querySelectorAll('#pvUpscaler option, #bVidUpscaler option')] : [];
  for (const opt of opts) {
    if (!active) {
      opt.disabled = false;
      opt.removeAttribute?.('title');
      continue;
    }
    const val = String(opt.value || '');
    let dis = false;
    let tip = '';
    if (val === 'off') {
      dis = false;
    } else if (val === 'seedvr2-7b' || (val.toLowerCase().includes('seedvr2') && val.toLowerCase().includes('7b'))) {
      dis = true;
      tip = 'ROCm 串联像素超分不支持 SeedVR2 7B Sharp（seedvr2-7b），请改用 SeedVR2 3B 或 RelayVSR。';
    } else if (!t2v || !allowed) {
      dis = true;
      tip = reason || '当前 ROCm 视频子模式不支持串联像素超分';
    } else {
      const info = rocmVideoChainedModelInfo(val);
      if (info.model === 'unsupported' || !contract.models.includes(info.model)) {
        dis = true;
        tip = `当前 ROCm 引擎未声明该串联超分模型：${val}；可用：${contract.models.join('、') || '无'}。`;
      } else if (!readyModels.includes(info.model)) {
        dis = true;
        tip = info.model === 'seedvr2-3b'
          ? '缺少 SeedVR2 3B 主权重或 EMA VAE，未下载前不可用。'
          : '缺少 RelayVSR 主权重或配套 Flash VAE，未下载前不可用。';
      } else {
        const sc = info.fixedScale || info.modScale || 2;
        const modelScales = readyScales[info.model] || [];
        if (!modelScales.includes(sc)) {
          dis = true;
          tip = `缺少 ${info.model === 'seedvr2-3b' ? 'SeedVR2 3B' : 'RelayVSR'} ×${sc} 主权重或配套 VAE，未下载前不可用。`;
        }
      }
    }
    opt.disabled = dis;
    if (dis && tip) opt.title = _rocmI18nText(tip);
    else opt.removeAttribute?.('title');
  }
  const scaleSel = document.getElementById('pvUpScale');
  if (scaleSel && scaleSel.options) {
    const st = state.video || {};
    const info = active ? rocmVideoChainedModelInfo(st.upscaler) : { model: '' };
    for (const opt of scaleSel.options) {
      if (!active || !allowed) { opt.disabled = false; opt.removeAttribute?.('title'); continue; }
      const sc = Number(opt.value);
      if (!info.model || info.model === 'seedvr2-7b') { opt.disabled = true; continue; }
      const scales = readyScales[info.model] || [];
      const dis = !scales.includes(sc);
      opt.disabled = dis;
      if (dis) opt.title = _rocmI18nText(`缺少 ${info.model === 'seedvr2-3b' ? 'SeedVR2 3B' : 'RelayVSR'} ×${sc} 主权重或配套 VAE，未下载前不可用。`);
      else opt.removeAttribute?.('title');
    }
    if (active && allowed && info.model === 'seedvr2-3b' && Number(st.upscalerScale) !== 2) {
      if (state.video) state.video.upscalerScale = 2;
      scaleSel.value = '2';
    }
  }
  const quantSel = document.getElementById('pvUpQuant');
  if (quantSel && quantSel.options) {
    const st = state.video || {};
    const info = active ? rocmVideoChainedModelInfo(st.upscaler) : { model: '' };
    for (const opt of quantSel.options) {
      if (!active || !allowed) { opt.disabled = false; opt.removeAttribute?.('title'); continue; }
      if (opt.value === 'bf16') {
        const ok = !!info.model && info.model !== 'seedvr2-7b' && rocmVideoChainedBf16Allowed(info.model, st.upscaler);
        opt.disabled = !ok;
        if (!ok) opt.title = _rocmI18nText('预压制 INT8 超分权重不支持 BF16，请使用 INT8。');
        else opt.removeAttribute?.('title');
      } else {
        opt.disabled = false;
        opt.removeAttribute?.('title');
      }
    }
  }
  if (active) {
    const st = state.video || {};
    for (const [id, val] of [['pvUpscaler', st.upscaler || 'off'], ['bVidUpscaler', st.upscaler || 'off']]) {
      const el = document.getElementById(id);
      if (el && document.activeElement !== el && [...(el.options || [])].some(o => o.value === val)) el.value = val;
    }
  }
}
export function rocmSwapAllowedAttention() {
  const caps = _rocmAppStatus()?.env?.doctor?.capabilities;
  const allowed = ['bf16', 'bf16-wmma', 'int8', 'ck-int8-tiled'];
  return rocmImageEngine() && Array.isArray(caps?.swap_attention)
    ? caps.swap_attention.filter(v => allowed.includes(v)) : [];
}
export const ROCM_SWAP_ENGINE_ORDER = ['ref2va', 'viggle_swap', 'viggle_edit'];
export const ROCM_SWAP_ENGINE_LABELS = { ref2va: 'Ref2VA 经典换人', viggle_swap: 'Viggle 换人 (6步)', viggle_edit: 'Viggle 视频编辑' };
export const ROCM_SWAP_ENGINE_CKPTS = {
  ref2va: ['minimax-h3-ref2va-int4.safetensors'],
  viggle_swap: ['viggle-remake-swap-int4.safetensors'],
  viggle_edit: ['viggle-remake-edit-int4.safetensors'],
};
export function rocmSwapDeclaredEngines() {
  const caps = _rocmAppStatus()?.env?.doctor?.capabilities;
  if (!rocmImageEngine() || caps?.swap !== true || caps?.swap_cli !== 'remake-swap'
      || !Array.isArray(caps?.swap_engines)) return [];
  return ROCM_SWAP_ENGINE_ORDER.filter(e => caps.swap_engines.includes(e));
}
export function rocmSwapReadyEngines() {
  const declared = rocmSwapDeclaredEngines();
  const scan = _rocmAppStatus()?.models || {};
  if (Array.isArray(scan.swap_ready_engines)) {
    return declared.filter(e => scan.swap_ready_engines.includes(e));
  }
  return declared.filter(e => e === 'viggle_swap' && scan.ready_for_swap === true);
}
export function rocmSwapEngineMissing(eng) {
  const st = _rocmAppStatus()?.models?.swap_engine_status?.[eng];
  if (st && Array.isArray(st.missing)) return st.missing;
  return rocmSwapDeclaredEngines().includes(eng) ? [] : ['swap_engines:' + eng];
}
export function rocmSwapEngineReason(eng) {
  const missing = rocmSwapEngineMissing(eng);
  if (!missing.length) return _rocmAppStatus()?.models?.ready_for_swap ? '' : '所需模型未就绪';
  return missing.map(raw => {
    const s = String(raw || '');
    if (s.startsWith('swap_engines:')) return '当前引擎未声明该模式';
    if (s.startsWith('checkpoint:')) return '缺少主模型 ' + s.slice('checkpoint:'.length);
    if (s.startsWith('lora:')) return '缺少 Pika Flex Ref2VA 6 步 LoRA ' + s.slice('lora:'.length);
    if (s === 'text_encoder') return '缺少 Qwen3-VL INT8 文本编码器';
    if (s === 'video_vae_int8') return '缺少 INT8 ConvRot 视频 VAE';
    if (s === 'audio_vae_fp32') return '缺少 FP32 音频 VAE';
    if (s === 'qwen_tokenizer') return '缺少 Qwen2.5 tokenizer';
    if (s === 'swap_attention') return '引擎未声明 swap_attention';
    if (s === 'swap_cli') return '引擎缺少 remake-swap 命令';
    if (s === 'capabilities.swap') return '引擎未声明 swap 能力';
    if (s === 'gfx1100') return '当前设备不是 gfx1100';
    if (s === 'ffmpeg') return '缺少 FFmpeg / ffprobe';
    if (s === 'hip_device') return '未找到 HIP 设备';
    return s;
  }).join('；');
}
export function rocmSwapActive() {
  return rocmImageEngine() && rocmSwapDeclaredEngines().length > 0;
}
export function setRocmSwapModeClass(eng) {
  const root = typeof document !== 'undefined' ? document.documentElement : null;
  if (!root?.classList) return;
  for (const e of ROCM_SWAP_ENGINE_ORDER) {
    root.classList.toggle('rocm-swap-' + e, rocmImageEngine() && eng === e);
  }
}
export function syncRocmSwapAttention(sel) {
  if (!sel) return;
  const active = rocmImageEngine();
  if (!active) {
    if (!sel.dataset?.rocmSwap) return;
    if (sel.dataset.rocmOriginal != null && 'innerHTML' in sel) sel.innerHTML = sel.dataset.rocmOriginal;
    if (sel.dataset) {
      delete sel.dataset.rocmSwap;
      delete sel.dataset.rocmOriginal;
    }
    return;
  }
  if (sel.dataset && !sel.dataset.rocmSwap) sel.dataset.rocmOriginal = sel.innerHTML;
  const cur = sel.value;
  const choices = rocmSwapAllowedAttention();
  const opts = [['auto', '自动'], ...choices.map(v => [v, v])];
  sel.innerHTML = opts.map(([v, label]) => `<option value="${_rocmEsc(v)}">${_rocmEsc(_rocmI18nText(label))}</option>`).join('');
  if (sel.dataset) sel.dataset.rocmSwap = '1';
  if ([...(sel.options || [])].some(o => o.value === cur)) sel.value = cur;
  else sel.value = 'auto';
}
export function syncSwapAttn(val) {
  state.swap.attnQuant = val || 'auto';
  for (const id of ['psAttnQuant', 'bSwapAttnQuant']) {
    const el = typeof document !== 'undefined' && document.getElementById ? document.getElementById(id) : null;
    if (el && [...(el.options || [])].some(o => o.value === state.swap.attnQuant)) el.value = state.swap.attnQuant;
  }
  if (typeof globalThis !== 'undefined' && typeof globalThis.schedulePreview === 'function') globalThis.schedulePreview();
}
export function setRocmSwapControls(initial) {
  if (typeof document === 'undefined' || !document.getElementById) return;
  const active = rocmImageEngine();
  document.documentElement?.classList?.toggle('rocm-swap', active);
  const declared = rocmSwapDeclaredEngines();
  const ready = rocmSwapReadyEngines();
  const supported = declared.length > 0;
  let hint = '';
  if (active) {
    if (supported) {
      const missingTexts = ROCM_SWAP_ENGINE_ORDER.filter(e => !ready.includes(e))
        .map(e => `${ROCM_SWAP_ENGINE_LABELS[e]}：${rocmSwapEngineReason(e) || '引擎未声明该模式'}`);
      if (!ready.length) {
        hint = `当前 ROCm 引擎已声明换人能力，但所需模型或环境未就绪，未开放任何换人模式：${missingTexts.join('；')}。`;
      } else if (missingTexts.length) {
        hint = `未开放：${missingTexts.join('；')}。`;
      }
    } else {
      hint = '当前引擎不支持换人，请更新引擎。';
    }
  }
  for (const id of ['bSwapRocmHint', 'pSwapRocmHint']) {
    const el = document.getElementById(id);
    if (!el) continue;
    el.textContent = _rocmI18nText(hint);
    el.classList?.toggle('hidden', !active || !hint);
  }
  for (const id of ['bSwapRocmFields', 'psRocmSwapFields']) {
    document.getElementById(id)?.classList?.toggle('hidden', !active);
  }
  const segBtns = typeof document.querySelectorAll === 'function'
    ? [...document.querySelectorAll('#bSwapEngineSeg .seg-item,#pSwapEngineSeg .seg-item')] : [];
  for (const btn of segBtns) {
    if (!active) { btn.disabled = false; btn.title = ''; continue; }
    const val = btn.dataset?.val;
    const isReady = ready.includes(val);
    btn.disabled = !isReady;
    btn.title = isReady ? '' : _rocmI18nText(`${ROCM_SWAP_ENGINE_LABELS[val] || val} 未开放：${rocmSwapEngineReason(val) || '引擎未声明该模式'}`);
  }
  if (!active) {
    setRocmSwapModeClass('');
    return;
  }
  syncRocmSwapAttention(document.getElementById('psAttnQuant'));
  syncRocmSwapAttention(document.getElementById('bSwapAttnQuant'));
  const gm = document.getElementById('psGuideMp');
  if (gm && gm.options) for (const opt of gm.options) {
    if (opt.value === '1:1' || opt.value === 'full' || opt.value === 'native') opt.disabled = true;
  }
  if (initial) {
    state.swap.attnQuant = 'auto';
    if (typeof globalThis !== 'undefined' && typeof globalThis.syncSwapField === 'function') globalThis.syncSwapField('frames', '');
  }
  const current = state.swap.engine || 'ref2va';
  const fallback = ready.includes('viggle_swap') ? 'viggle_swap'
    : (ready[0] || (declared.includes('viggle_swap') ? 'viggle_swap' : (declared[0] || current)));
  const target = (initial || !declared.includes(current)) ? fallback : current;
  if (target !== current && typeof globalThis !== 'undefined' && typeof globalThis.setSwapEngine === 'function') {
    globalThis.setSwapEngine(target, { preserveMp: true, preserveCkpt: true, silent: true });
  } else {
    setRocmSwapModeClass(target);
  }
}
export function rocmVideoInpaint() {
  const caps = _rocmAppStatus()?.env?.doctor?.capabilities;
  return rocmImageEngine() && rocmGfx11() && caps?.video_inpaint === true;
}
export function rocmVideoInpaintReason() {
  if (!rocmImageEngine()) return '';
  if (!rocmGfx11()) return '当前 ROCm 设备不是 gfx1100，视频局部重绘不可用；其他工作流不受影响。';
  const caps = _rocmAppStatus()?.env?.doctor?.capabilities;
  if (caps?.video_inpaint !== true) return '当前 ROCm 引擎未声明视频局部重绘能力（video_inpaint），请更新 gfx1100 引擎。';
  return '';
}
export function rocmVideoInpaintFacefix() {
  const caps = _rocmAppStatus()?.env?.doctor?.capabilities;
  return rocmVideoInpaint() && caps?.video_inpaint_facefix === true;
}
export function rocmVideoInpaintFacefixReason() {
  if (!rocmImageEngine()) return '';
  if (!rocmGfx11()) return '当前 ROCm 设备不是 gfx1100，视频局部重绘 FaceFix 不可用；其他工作流不受影响。';
  const caps = _rocmAppStatus()?.env?.doctor?.capabilities;
  if (caps?.video_inpaint !== true) return '当前 ROCm 引擎未声明视频局部重绘能力（video_inpaint），请更新 gfx1100 引擎。';
  if (caps?.video_inpaint_facefix !== true) return '当前 ROCm 引擎未声明视频局部重绘 FaceFix 能力（video_inpaint_facefix），请更新 gfx1100 引擎。';
  return '';
}
export function rocmVideoInpaintFacefixValidated() {
  return _rocmAppStatus()?.env?.doctor?.capabilities?.video_inpaint_facefix_device_validated === true;
}
export function rocmVideoHint(sub) {
  if (sub === 'inpaint') {
    if (rocmImageEngine() && !rocmVideoInpaint()) return rocmVideoInpaintReason();
    if (rocmImageEngine()) return 'ROCm · 视频局部重绘：基于原视频底板（--canvas）与遮罩（--mask）局部替换，保留原音轨或选择 AI 生成、静音。';
  }
  if (sub === 'extend') return 'EXTEND · 仅交付新采样片段，未实机验证。';
  if (sub === 'multiref' && rocmVideoGuide()) return 'Ref2VA · 9 张图片和 1 段视频以内。<Video 1> 仅参考画面，输出音频可选生成或静音。';
  if (sub === 'multiref') return 'Ref2VA · 1–9 张图片，按顺序使用 <Picture 1>、<Picture 2> 指定主体。';
  if (sub === 'fl2va') return 'FL2VA · 可单独上传首帧、尾帧，或同时上传两张。图片按目标画幅居中裁切。';
  if (sub === 'dub') {
    if (!rocmVideoDub()) return '当前 ROCm 引擎不支持视频无损配音（需要 gfx1100 引擎声明 video_dub）。';
    const base = '视频无损配音 · 24 fps · -c:v copy 无损复用原视频画面，仅重新生成 32kHz 双声道音轨（替换原音轨）。';
    return rocmVideoDubValidated() ? base : base + '该能力尚未在真实 gfx1100 设备上实机验证。';
  }
  return _rocmAppStatus()?.env?.doctor?.capabilities?.image_to_video
    ? 'FL2VA · 上传首帧生成视频，留空使用文字。支持生成声音或静音。'
    : 'ROCm · FL2VA / Ref2VA INT4 · Euler · 24 fps · H.264';
}
export function syncRocmVideoAttention(sel) {
  if (!sel) return false;
  const active = rocmT2V();
  const choices = _rocmAppStatus()?.env?.doctor?.capabilities?.video_attention;
  const supported = active && Array.isArray(choices) ? ['bf16', 'bf16-wmma'].filter(v => choices.includes(v)) : [];
  if (!active && !sel.dataset?.rocmVideo) return false;
  for (const opt of [...(sel.options || [])]) {
    if (opt.dataset?.rocmVideo && !supported.includes(opt.value)) opt.remove?.();
    else if (opt.value !== 'auto' && !opt.dataset?.rocmVideo) opt.hidden = opt.disabled = active;
  }
  for (const v of supported) {
    if (![...(sel.options || [])].some(o => o.value === v)) {
      const opt = typeof Option === 'function' ? new Option(v === 'bf16' ? 'BF16 Flash' : 'BF16 WMMA', v) : null;
      if (opt) {
        if (opt.dataset) opt.dataset.rocmVideo = '1';
        opt.setAttribute?.('data-rocm-video', '1');
        sel.add?.(opt);
      }
    }
  }
  if (sel.dataset) {
    if (active) sel.dataset.rocmVideo = '1'; else delete sel.dataset.rocmVideo;
  }
  sel.disabled = active && (!supported.length || rocmAcceleration.route !== 'standard');
  if (sel.selectedIndex < 0 || sel.selectedOptions?.[0]?.disabled) sel.value = 'auto';
  return active;
}

// One route owns its sampling settings in both forms. Prefixes are UI
// identifiers only. The CLI always receives the actual installed filename.
export const rocmAcceleration = { mode: 'off', route: 'standard', tea: 0.15, strength: 1, saved: null, alpha: -0.15 };
export function rocmCache(mode) { return mode === 'tea' || mode === 'taylor'; }
export function rocmAdapter(mode) { return mode !== 'off' && mode !== 'czx15' && !rocmCache(mode); }
export function rocmRouteKey(a) { return a.route === 'standard' ? a.mode : a.route + ':' + a.mode; }
export function rocmGfx11() { return String(_rocmAppStatus()?.env?.doctor?.gpu_arch || '').split(':')[0] === 'gfx1100'; }
export function rocmPika(file) {
  return file === 'auto_pika' || /(?:^|[/\\])pika_h3_flex_ref2va_v1_bf16\.safetensors$/i.test(file);
}
export function rocmTurboFields(file) {
  const pika = rocmPika(file), czx = file === 'czx15';
  return { pvSteps: czx ? '15' : pika ? '6' : '8', pvShift: (pika || czx) ? '12/3' : '6/3', pvCfg: '1', pvSampler: pika ? 'lcm' : 'euler', pvNeg: '', pvKnots: '', pvSpark: 'off' };
}
export function selectRocmAcceleration(value, refresh = true) {
  if (typeof document === 'undefined' || !document.getElementById) return;
  const a = rocmAcceleration;
  const rawValue = String(value ?? 'off');
  const route = rawValue.startsWith('fast:') ? 'fast' : rawValue.startsWith('sol:') ? 'sol' : 'standard';
  value = route !== 'standard' ? rawValue.slice(route.length + 1) : rawValue;
  const fields = rocmTurboFields(value);
  const wasTurbo = rocmAdapter(a.mode) || a.mode === 'czx15';
  const turbo = rocmAdapter(value) || value === 'czx15';
  const setVal = (id, v) => { const el = document.getElementById(id); if (el) el.value = v; return el; };
  if (turbo && !wasTurbo) {
    a.saved = Object.fromEntries(Object.keys(fields).map(id => [id, document.getElementById(id)?.value ?? '']));
  }
  if (turbo || wasTurbo) {
    for (const [id, v] of Object.entries(turbo ? fields : (a.saved || {}))) {
      const el = setVal(id, v);
      if (el) el.disabled = turbo || el.dataset?.rocmDisabled === '1';
    }
    const cfgEl = document.getElementById('pvCfg');
    document.getElementById('pvNegWrap')?.classList?.toggle('hidden', Number(cfgEl?.value || 1) <= 1);
    if (!turbo) a.saved = null;
  }
  a.route = route;
  a.mode = value;
  syncRocmAcceleration();
  if (rocmT2V() && document.getElementById('pvSampler')?.options && typeof globalThis.enforceManualFoolproofing === 'function') {
    globalThis.enforceManualFoolproofing();
  }
  if (refresh && typeof globalThis.schedulePreview === 'function') globalThis.schedulePreview(true);
}
export function tuneRocmAcceleration(input) {
  const a = rocmAcceleration;
  a[rocmCache(a.mode) ? 'tea' : 'strength'] = Number(input?.value);
  for (const prefix of ['b', 'p']) {
    const el = document.getElementById(prefix + 'vRocmValue');
    if (el && el !== input) el.value = input.value;
  }
  if (typeof globalThis.schedulePreview === 'function') globalThis.schedulePreview();
}
export function syncRocmAcceleration() {
  if (typeof document === 'undefined' || !document.getElementById) return;
  const a = rocmAcceleration;
  const status = _rocmAppStatus();
  const caps = status?.env?.doctor?.capabilities || {};
  const active = rocmT2V() && state.video.submode !== 'extend';
  if (rocmT2V() && state.video.submode === 'extend' && a.mode !== 'off') selectRocmAcceleration('off', false);
  const tea = active && Array.isArray(caps.video_step_cache) && caps.video_step_cache.includes('tea');
  const inferRole = typeof globalThis.inferVideoTargetRoleJs === 'function' ? globalThis.inferVideoTargetRoleJs() : 'fl2va';
  const inpaintMode = active && state.video.submode === 'inpaint';
  if (inpaintMode && a.mode !== 'off') return selectRocmAcceleration('off', false);
  const fl = active && !inpaintMode && ['standard', 'fl2va'].includes(state.video.submode || 'standard') && inferRole === 'fl2va';
  const ref = active && !inpaintMode && state.video.submode === 'multiref' && (document.getElementById('pvCkpt')?.value === 'auto' || inferRole === 'ref2va');
  const files = fl && caps.video_lightx2v_fl2va_8step ? (status?.models?.rocm_lightx2v || []) : [];
  const turbo = rocmAdapter(a.mode);
  if ((!active && a.mode !== 'off') || ((turbo || a.mode === 'czx15') && !(rocmPika(a.mode) ? ref : fl))) return selectRocmAcceleration('off', false);
  const attention = document.getElementById('pvAttnQuant');
  if (attention?.options) syncRocmVideoAttention(attention);
  const options = [['off', '原生采样']];
  const staged = rocmGfx11() && Array.isArray(caps.video_attention) && ['ck-int8-tiled', 'ck-sol-tiled'].every(v => caps.video_attention.includes(v));
  if (inpaintMode) {
    // Video inpaint runs the default Euler schedule only.
  } else if (fl && caps.video_czx15 === true) {
    options.push(['czx15', 'CZX · FL2VA · 15 步渐进曲线']);
    if (staged && caps.video_czx15_fast === true) options.push(['fast:czx15', 'CZX · 15 步快速版（实验性）']);
  }
  if (!inpaintMode) {
    if (tea) options.push(['tea', 'TeaCache']);
    if (active && Array.isArray(caps.video_step_cache) && caps.video_step_cache.includes('taylor')) options.push(['taylor', 'Taylor']);
    for (const file of files) {
      const suffix = /_768p_/i.test(file) ? ' · 768p' : '';
      options.push([file, 'LightX2V · FL2VA · 8 步' + suffix]);
      if (rocmGfx11() && status?.env?.doctor?.tela_caps?.rocm_ck_sol_tiled === true)
        options.push(['sol:' + file, 'LightX2V · SOL · 8 步' + suffix]);
      if (rocmGfx11() && caps.video_lightx_fast === true)
        options.push(['fast:' + file, 'LightX2V · 8 步快速版（实验性）' + suffix]);
    }
    if (ref && caps.video_pika_ref2va_6step) {
      for (const file of status?.models?.rocm_pika || []) {
        options.push([file, 'Pika Flex · Ref2VA · 6 步']);
        if (staged && caps.video_pika_fast === true) options.push(['fast:' + file, 'Pika Flex · Ref2VA · 6 步快速版（实验性）']);
      }
    }
  }
  // A restored/missing adapter must stay explicit so the compiler can
  // report it and prevent plain Euler steps with a missing adapter.
  const selected = rocmRouteKey(a);
  if (!options.some(([v]) => v === selected)) options.push([selected, '当前加速配置不可用']);
  for (const prefix of ['b', 'p']) {
    const get = suffix => document.getElementById(prefix + 'vRocm' + suffix);
    get('AccelBox')?.classList?.toggle('hidden', !active || options.length === 1);
    const sel = get('Accel');
    if (sel) {
      sel.innerHTML = options.map(([v, label]) => `<option value="${_rocmEsc(v)}">${_rocmEsc(_rocmI18nText(label))}</option>`).join('');
      sel.value = selected;
    }
    get('Tune')?.classList?.toggle('hidden', a.mode === 'off' || a.mode === 'czx15');
    const lblEl = get('Label');
    if (lblEl) lblEl.textContent = _rocmI18nText(turbo ? 'LoRA 强度' : a.mode === 'taylor' ? 'Taylor 阈值' : 'TeaCache 阈值');
    const stagedFast = a.route === 'fast' && (a.mode === 'czx15' || rocmPika(a.mode));
    const hintEl = get('Hint');
    if (hintEl) hintEl.textContent = _rocmI18nText(a.mode === 'off' ? '' : stagedFast ? '先用稠密注意力，长序列后续切换到 CK SOL。未启用 Spark，画质可能变化。' : a.mode === 'czx15' ? '使用原版 15 步渐进曲线，无需额外模型，未启用 Spark。'
      : a.route === 'fast' ? '自动加速采样和解码，可能改变画质。'
      : a.route === 'sol' ? 'SOL 快档（稀疏注意力，可能影响画质）'
      : a.mode === 'taylor' ? '根据最近两次完整预测估计跳过的步骤，可能影响画面和声音。' : rocmPika(a.mode) ? '固定 LCM 6 步、CFG 1、Shift 12/3，关闭步间缓存。' : turbo ? '固定 Euler 8 步、CFG 1、Shift 6/3，关闭步间缓存。' : '阈值越高，越容易复用预测。请留意运动细节和声音变化。');
    const input = get('Value');
    if (input) {
      input.max = turbo ? '2' : '';
      if (document.activeElement !== input) input.value = turbo ? a.strength : a.tea;
    }
  }
}
export function rocmSamplingParams() {
  if (rocmImageEngine() && state.video.submode === 'inpaint' && rocmVideoInpaint()) {
    return { lora: 'none', lora_mode: 'auto', lora_strength: 1, step_cache: 'off', step_cache_thresh: null };
  }
  if (!rocmT2V()) return {};
  if (state.video.submode === 'extend') {
    return { lora: 'none', lora_mode: 'auto', lora_strength: 1, step_cache: 'off', step_cache_thresh: null };
  }
  const a = rocmAcceleration;
  const turbo = rocmAdapter(a.mode);
  const preset = a.mode === 'czx15' ? (a.route === 'fast' ? 'czx15-fast' : 'czx15')
    : a.route === 'fast' ? (rocmPika(a.mode) ? 'pika-fast' : 'lightx-fast') : '';
  return { lora: turbo ? a.mode : 'none', lora_mode: turbo ? 'branch' : 'auto', lora_strength: turbo ? a.strength : 1,
    step_cache: rocmCache(a.mode) ? a.mode : 'off', step_cache_thresh: rocmCache(a.mode) ? a.tea : null,
    ...(a.mode === 'taylor' ? { step_cache_alpha: a.alpha } : {}),
    ...(a.route === 'sol' ? { rocm_lightx_sol: true, attn_quant: 'auto' } : {}),
    ...(preset ? { rocm_video_preset: preset } : {}),
    ...(a.route === 'fast' ? { attn_quant: 'auto' } : {}),
    ...(a.mode === 'czx15' ? { steps: 15, shift: '12/3', cfg: 1, sampler: 'euler', knots: '', prompt_neg: '', spark_mode: 'off' } : {}),
    ...(turbo ? { steps: rocmPika(a.mode) ? 6 : 8, shift: rocmPika(a.mode) ? '12/3' : '6/3', cfg: 1, sampler: rocmPika(a.mode) ? 'lcm' : 'euler', knots: '', prompt_neg: '', spark_mode: 'off' } : {}) };
}
export function restoreRocmAcceleration(p) {
  if (!rocmT2V() || typeof document === 'undefined' || !document.getElementById) return;
  const a = rocmAcceleration;
  const status = _rocmAppStatus();
  a.strength = p.lora_strength ?? 1;
  a.tea = p.step_cache_thresh ?? 0.15;
  let file = p.lora || 'none';
  if (file === 'auto_pika') file = status?.models?.rocm_pika?.[0] || file;
  if (file === 'auto_lightx2v') file = status?.models?.rocm_lightx2v?.[0] || file;
  const turbo = !['auto', 'none'].includes(file);
  const czx = ['czx15', 'czx15-fast'].includes(p.rocm_video_preset);
  if (turbo || czx) {
    for (const [id, val] of Object.entries({ pvSteps: '25', pvShift: '6/3', pvSampler: 'euler', pvKnots: '', pvSpark: 'off' })) {
      const el = document.getElementById(id);
      if (el) el.value = val;
    }
  }
  a.alpha = p.step_cache_alpha ?? -0.15;
  const prefix = ['lightx-fast', 'czx15-fast', 'pika-fast'].includes(p.rocm_video_preset) ? 'fast:' : p.rocm_lightx_sol === true ? 'sol:' : '';
  selectRocmAcceleration(czx ? prefix + 'czx15' : turbo ? prefix + file : rocmCache(p.step_cache) ? p.step_cache : 'off', false);
}
export function syncRocmVideoInpaintGate() {
  if (typeof document === 'undefined' || !document.getElementById) return;
  const active = rocmT2V();
  const rocm = rocmImageEngine();
  const caps = _rocmAppStatus()?.env?.doctor?.capabilities || {};
  const supported = rocmVideoInpaint();
  const reason = rocmVideoInpaintReason();
  const sub = state.video.submode || 'standard';
  const isInp = rocm && sub === 'inpaint';
  const inpaintBlocked = rocm && !supported;
  const facefixAllowed = isInp && supported && rocmVideoInpaintFacefix();
  const facefixReason = rocmVideoInpaintFacefixReason();
  const inpaintBtns = typeof document.querySelectorAll === 'function'
    ? [...document.querySelectorAll('#bVidSubSeg .seg-item[data-val="inpaint"],#pVidSubSeg .seg-item[data-val="inpaint"]')] : [];
  for (const btn of inpaintBtns) {
    btn.disabled = rocm && !supported;
    if (rocm && !supported && reason) btn.title = reason;
    else btn.removeAttribute?.('title');
  }
  if (isInp) {
    if (state.video.diffDiffusion !== 'off') state.video.diffDiffusion = 'off';
    if (!facefixAllowed) state.video.facefix = false;
    if (!['generate', 'forced', 'none', 'auto', 'canvas'].includes(state.video.audioMode)) state.video.audioMode = 'generate';
  }
  if (rocm && !facefixAllowed) state.video.facefix = false;
  const sound = !!caps.video_audio;
  const audioAllowed = new Set(isInp && supported ? ['generate', 'forced', 'none', 'auto', 'canvas'] : ['generate', 'none']);
  for (const id of ['bVidAudio', 'pVidAudio']) {
    const el = document.getElementById(id);
    if (!el || !el.options) continue;
    for (const opt of el.options) {
      if (!rocm || !active) opt.disabled = false;
      else if (!audioAllowed.has(opt.value)) opt.disabled = true;
      else if (opt.value === 'none') opt.disabled = false;
      else if (opt.value === 'generate') opt.disabled = !sound;
      else opt.disabled = false;
    }
  }
  if (rocm && active && !audioAllowed.has(state.video.audioMode)) {
    const fallback = sound ? 'generate' : 'none';
    if (typeof globalThis.syncVidField === 'function') globalThis.syncVidField('audio', fallback, { silent: true });
    else {
      state.video.audioMode = fallback;
      for (const id of ['bVidAudio', 'pVidAudio']) { const el = document.getElementById(id); if (el) el.value = fallback; }
    }
  }
  for (const prefix of ['bv', 'pv']) {
    const cb = document.getElementById(prefix + 'Facefix');
    if (!cb) continue;
    if (rocm) {
      cb.disabled = !facefixAllowed;
      cb.checked = facefixAllowed ? !!state.video.facefix : false;
      if (cb.dataset) cb.dataset.rocmDisabled = facefixAllowed ? '' : '1';
      if (facefixAllowed) {
        cb.title = rocmVideoInpaintFacefixValidated() ? '' : 'FaceFix 局部精修尚未在真实 gfx1100 设备上实机验证。';
      } else {
        cb.title = inpaintBlocked ? reason
          : (sub !== 'inpaint' ? 'FaceFix 局部精修仅在视频局部重绘子模式可用。'
            : (facefixReason || 'FaceFix 局部精修不可用。'));
      }
    } else if (cb.disabled && cb.dataset?.rocmDisabled) {
      cb.disabled = false;
      delete cb.dataset.rocmDisabled;
      cb.removeAttribute?.('title');
    }
  }
  const dd = document.getElementById('pvDiffDiff');
  if (dd) {
    if (rocm) {
      for (const opt of dd.options || []) {
        if (opt.value === 'on') opt.disabled = true;
        else if (dd.dataset?.rocmDiffDisabled) opt.disabled = false;
      }
      if (isInp) { if (dd.value !== 'off') dd.value = 'off'; if (dd.dataset) dd.dataset.rocmDiffDisabled = '1'; }
    } else if (dd.dataset?.rocmDiffDisabled) {
      for (const opt of dd.options || []) opt.disabled = false;
      delete dd.dataset.rocmDiffDisabled;
    }
  }
  for (const id of ['bVidSubmodeHint', 'pVidSubmodeHint']) {
    const el = document.getElementById(id);
    if (el && active && sub === 'inpaint') el.textContent = rocmVideoHint('inpaint');
  }
}
export function setRocmVideoControls(initial) {
  if (typeof document === 'undefined' || !document.getElementById) return;
  const active = rocmT2V();
  const caps = _rocmAppStatus()?.env?.doctor?.capabilities || {};
  document.documentElement?.classList?.toggle('rocm-t2v', active);
  document.documentElement?.classList?.toggle('rocm-i2v', active && caps.image_to_video === true);
  document.documentElement?.classList?.toggle('rocm-refmod', active && rocmRefmodRender());
  syncRocmVideoAttention(document.getElementById('pvAttnQuant'));
  const dubOk = caps.video_dub === true && rocmGfx11();
  const enabled = { standard: true, fl2va: caps.video_keyframes === true, multiref: caps.reference_to_video === true,
    inpaint: rocmVideoInpaint(),
    extend: !!rocmVideoExtendCapability(),
    dub: dubOk };
  const segBtns = typeof document.querySelectorAll === 'function'
    ? [...document.querySelectorAll('#bVidSubSeg .seg-item,#pVidSubSeg .seg-item')] : [];
  for (const btn of segBtns) {
    btn.disabled = active && !enabled[btn.dataset?.val];
    if (btn.dataset?.val === 'extend') btn.title = active && !enabled.extend ? rocmVideoExtendReason() : '';
    if (btn.dataset?.val === 'standard') btn.textContent = active && !caps.image_to_video ? '文生视频' : '文生 / 单图';
    if (btn.dataset?.val === 'dub' && active) btn.title = dubOk ? '' : _rocmI18nText('当前 ROCm 引擎不支持视频无损配音（需要 gfx1100 引擎声明 video_dub）。');
  }
  const extCap = active ? rocmVideoExtendCapability() : null;
  const softRejected = Array.isArray(extCap?.rejected_modifiers) && extCap.rejected_modifiers.includes(':soft');
  const softAllowed = !active || (extCap?.soft === true && !softRejected);
  for (const id of ['bvExtSoft', 'pvExtSoft']) {
    const el = document.getElementById(id);
    if (!el) continue;
    el.disabled = !softAllowed;
    el.title = softAllowed ? '' : '当前 ROCm 引擎拒绝 :soft 软引导';
    if (!softAllowed && el.checked) { el.checked = false; if (typeof globalThis.syncExtendField === 'function') globalThis.syncExtendField('soft', false); }
  }
  const boxes = typeof document.querySelectorAll === 'function'
    ? [...document.querySelectorAll('#bv-multi-box .drop,#pv-multi-box .drop')] : [];
  for (const box of boxes) {
    const label = box.firstElementChild;
    if (!label) continue;
    if (!label.dataset) continue;
    if (!label.dataset.original) label.dataset.original = label.textContent;
    label.textContent = rocmVideoGuide() ? '+ 添加参考图片或视频' : active ? '+ 添加参考图片（最多 9 张）' : label.dataset.original;
    box.querySelector?.('.sub')?.classList?.toggle('hidden', active);
  }
  const sound = !!caps.video_audio;
  for (const id of ['bVidAudio', 'pVidAudio']) {
    const el = document.getElementById(id);
    if (!el || !el.options) continue;
    for (const opt of el.options) opt.disabled = active && opt.value !== 'none' && !(sound && opt.value === 'generate');
  }
  for (const id of ['pvKnots', 'pvSpark', 'pvTau', 'pvWarm', 'pvMinRows', 'pvStepCache', 'pvWinMode', 'pvCudaGraph', 'pvRefCache', 'pvRefVlmDrop', 'pvExtra', 'pvDitQuant']) {
    const el = document.getElementById(id);
    if (el && (active || el.dataset?.rocmDisabled)) {
      el.disabled = active;
      if (el.dataset) { if (active) el.dataset.rocmDisabled = '1'; else delete el.dataset.rocmDisabled; }
    }
  }
  if (!active && rocmAcceleration.mode === 'off') {
    syncRocmVideoInpaintGate();
    syncRocmVideoChainedUpscaleGate();
    for (const prefix of ['b', 'p']) document.getElementById(prefix + 'vRocmAccelBox')?.classList?.add('hidden');
    return;
  }
  syncRocmAcceleration();
  syncRocmVideoInpaintGate();
  syncRocmVideoChainedUpscaleGate();
  if (!active) return;
  if (initial) {
    // Avoid the upstream 36k-token default on the first short-clip render.
    Object.assign(state.video, { customW: 256, customH: 256, lora: 'none' });
    if (typeof globalThis.syncVidField === 'function') {
      globalThis.syncVidField('aspect', 'custom');
      globalThis.syncVidField('seconds', 1, { keepCustom: true });
      globalThis.syncVidField('audio', sound ? 'generate' : 'none');
    }
    for (const [id, val] of Object.entries({ pvSampler: 'euler', pvSteps: '25', pvShift: '6/3', pvSpark: 'off', pvStepCache: 'off', pvWinMode: 'off' })) {
      const el = document.getElementById(id);
      if (el) el.value = val;
    }
  }
  syncRocmVideoInpaintGate();
  syncRocmVideoChainedUpscaleGate();
  for (const id of ['bVidSubmodeHint', 'pVidSubmodeHint']) {
    const el = document.getElementById(id);
    if (el) el.textContent = rocmVideoHint(state.video.submode || 'standard');
  }
}
export function rocmImageFormats() {
  const supported = _rocmAppStatus()?.env?.doctor?.capabilities?.dit_quant ?? ['w4a8', 'int8'];
  return ['w4a8', 'int8'].filter(q => supported.includes(q));
}
export function rocmDownloadFormats() {
  // Download-layer precision follows the actual ROCm catalog weights; inference
  // keeps using the engine's capabilities.dit_quant advertisement.
  const catalog = _rocmAppStatus()?.models?.catalog;
  const declared = new Set();
  let hasPrecision = false;
  for (const item of Array.isArray(catalog) ? catalog : []) {
    if (!item || (item.id !== 'dit_image_w4a8' && item.id !== 'dit_image_int8')) continue;
    const precision = String(item.precision || '').trim().toLowerCase();
    if (!precision) continue;
    hasPrecision = true;
    if (precision === 'w4a8' || precision === 'int8') declared.add(precision);
  }
  if (!hasPrecision) return ['w4a8', 'int8'];
  return ['w4a8', 'int8'].filter(q => declared.has(q));
}
export function imageReferenceLimit() {
  return rocmImageEngine() ? 4 : 9;
}
export function rocmImageModels() {
  const formats = rocmImageFormats();
  return (_rocmAppStatus()?.models?.available_dit || []).filter(d => d.role === 'image' && d.compatible !== false
    && formats.includes(d.precision));
}
export function swapExtraRefLimit() {
  if (!rocmImageEngine()) return 6;
  const eng = state.swap.engine || 'ref2va';
  if (eng === 'ref2va') return 8;
  if (eng === 'viggle_edit') return 15;
  return 0;
}

function _rocmNum(raw, fallback) {
  const n = Number(raw);
  return Number.isFinite(n) ? n : fallback;
}

export function updateSwapPinsHint() {
  let estF;
  if (rocmImageEngine()) {
    const dur = Number(state.swap.vidMeta?.duration || 0);
    const mode = state.swap.durMode || 'preview_5s';
    const explicit = state.swap.frames != null && String(state.swap.frames).trim() !== '';
    if (explicit) {
      estF = Math.max(0, Math.round(_rocmNum(state.swap.frames, 0)));
    } else if (mode === 'full') {
      estF = dur > 0 ? Math.max(0, Math.round(dur * 24)) : 360;
    } else {
      let start = Math.max(0, Number(state.swap.startSec || 0));
      if (dur > 0) {
        if (dur <= 5.5) start = 0;
        else if (start + 5.17 > dur) start = Math.max(0, Math.round((dur - 5.20) * 100) / 100);
        estF = Math.min(124, Math.max(0, Math.round((dur - start) * 24)));
      } else {
        estF = 124;
      }
    }
  } else {
    const clipDur = state.swap.durMode === 'preview_5s' ? 5.0 : (state.swap.vidMeta?.duration || 15.0);
    estF = Math.max(1, Math.round(clipDur * 24));
  }
  estF = Math.max(0, estF);
  const refCnt = Math.max(1, (state.swap.rolePath ? 1 : 0) + state.swap.extraRefs.length);
  const msg = `当前片段约 ${estF} 帧 (0..${Math.max(0, estF - 1)}) · 参考图 ${refCnt} 张（可填帧号或 none,0，留空=不锚定）`;
  ['bSwapPinsHint', 'psPinsHint'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.textContent = msg;
  });
}

export function setSwapCharType(ct) {
  state.swap.charType = ct;
  document.querySelectorAll('#bSwapCharSeg .seg-item').forEach(b => b.classList.toggle('active', b.dataset.val === ct));
  document.getElementById('pSwapCharType').value = ct;
  updateSwapCustomPreview();
  globalThis.invokeAction?.('updateCli');
}

export function updateSwapCustomPreview() {
  // Only show hint placeholder when user has not hand-edited customPrompt
  if (state.swap.customPrompt) return;
  const el = document.getElementById('pSwapCustomPrompt');
  if (!el) return;
  if (state.swap.engine === 'viggle_edit') {
    el.placeholder = '输入视频编辑指令（如：移除山坡上的风力发电机，保持光照与镜头运动不变）...';
  } else {
    el.placeholder = `自动拼装（${document.getElementById('pSwapStyle')?.value === 'h3_6section' ? 'H3六段式' : 'Tela简洁单句'}）：${state.swap.roleDesc || '等待角色描述'}`;
  }
}

export function resetSwapCustomPrompt() {
  state.swap.customPrompt = '';
  const setPair = (bId, pId, val) => {
    const b = document.getElementById(bId);
    const pEl = document.getElementById(pId);
    if (b && b.value !== val) b.value = val;
    if (pEl && pEl.value !== val) pEl.value = val;
  };
  setPair('bSwapEditPrompt', 'pSwapCustomPrompt', '');
  updateSwapCustomPreview();
  globalThis.toast?.('已恢复自动指令拼接');
}


export function ensureRocmDom() {
  if (typeof document === 'undefined' || !document || typeof document.getElementById !== 'function') return;
  const get = id => document.getElementById(id);
  const parentOf = el => el && (el.parentElement || el.parentNode || null);
  const q = sel => { try { return typeof document.querySelector === 'function' ? document.querySelector(sel) : null; } catch { return null; } };
  const qa = sel => { try { return typeof document.querySelectorAll === 'function' ? [...document.querySelectorAll(sel)] : []; } catch { return []; } };
  const html = (el, pos, markup) => {
    if (!el) return;
    try {
      if (typeof el.insertAdjacentHTML === 'function') el.insertAdjacentHTML(pos, markup);
    } catch {}
  };
  const setId = (el, id) => { if (el && !el.id) el.id = id; };

  if (!get('hwSharedRow')) {
    const vram = get('hwVram');
    const meter = (vram && typeof vram.closest === 'function' && vram.closest('.hw-meter')) || parentOf(vram);
    html(meter, 'beforeend', '<div class="hw-m-top" id="hwSharedRow" hidden><span class="hw-k">GPU 共享内存</span><span class="hw-val" id="hwShared">--</span></div>');
  }

  if (!get('bSwapRocmHint')) html(get('bSwapEngineSeg'), 'afterend', '<div id="bSwapRocmHint" class="field-hint hidden" style="margin-bottom:8px;"></div>');
  if (!get('pSwapRocmHint')) html(get('pSwapEngineSeg'), 'afterend', '<div id="pSwapRocmHint" class="field-hint hidden" style="margin-bottom:8px;"></div>');
  if (!get('bSwapRocmFields')) {
    const row = parentOf(get('bSwapStartWrap'));
    html(row, 'afterend', `<div class="g2 hidden" id="bSwapRocmFields">
          <div>
            <div class="lbl">输出帧数</div>
            <input type="number" class="mono" id="bSwapFrames" value="" placeholder="自动" min="5" max="1008" step="1" oninput="syncSwapField('frames', this.value)" />
          </div>
          <div>
            <div class="lbl">注意力精度</div>
            <select id="bSwapAttnQuant" onchange="syncSwapAttn(this.value)">
              <option value="auto">自动</option>
            </select>
          </div>
        </div>`);
  }
  if (!get('psRocmSwapFields')) {
    const row = parentOf(get('psSteps'));
    html(row, 'afterend', `<div id="psRocmSwapFields" class="hidden"><div class="lbl">输出帧数</div><input type="number" class="mono" id="psSwapFrames" value="" placeholder="自动" min="5" max="1008" step="1" oninput="syncSwapField('frames', this.value)" /></div>`);
  }
  const psAttn = get('psAttnQuant');
  if (psAttn && psAttn.dataset && !psAttn.dataset.rocmAttnBound && typeof psAttn.addEventListener === 'function') {
    psAttn.dataset.rocmAttnBound = '1';
    psAttn.addEventListener('change', () => syncSwapAttn(psAttn.value));
  }

  if (!get('bvRocmAccelBox')) {
    const wrap = parentOf(get('bVidRecipe'));
    html(wrap, 'beforebegin', `<div class="hidden" id="bvRocmAccelBox">
          <label class="lbl" for="bvRocmAccel">视频推理路线</label>
          <select id="bvRocmAccel" onchange="selectRocmAcceleration(this.value)"></select>
          <div class="hidden" id="bvRocmTune">
            <label class="lbl" for="bvRocmValue" id="bvRocmLabel"></label>
            <input id="bvRocmValue" type="number" class="mono" step="0.01" min="0.01" oninput="tuneRocmAcceleration(this)" />
          </div>
          <div class="sub" id="bvRocmHint"></div>
        </div>`);
  }
  if (!get('pvRocmAccelBox')) {
    const stack = q('#pv-4 .stack');
    html(stack, 'afterbegin', `<div class="hidden" id="pvRocmAccelBox">
            <label class="lbl" for="pvRocmAccel">视频推理路线</label>
            <select id="pvRocmAccel" onchange="selectRocmAcceleration(this.value)"></select>
            <div class="hidden" id="pvRocmTune">
              <label class="lbl" for="pvRocmValue" id="pvRocmLabel"></label>
              <input id="pvRocmValue" type="number" class="mono" step="0.01" min="0.01" oninput="tuneRocmAcceleration(this)" />
            </div>
            <div class="sub" id="pvRocmHint"></div>
          </div>`);
  }

  // Assign stable IDs to existing upstream wrappers so ROCm CSS rules apply.
  const bRefBar = q('#b-swap .refmod-bar');
  if (bRefBar) setId(parentOf(bRefBar), 'bSwapRefmodWrap');
  const pRefBar = q('#p-swap #ps-2 .refmod-bar');
  if (pRefBar) setId(parentOf(pRefBar), 'pSwapRefmodWrap');
  const bImgRefBar = q('#b-image .refmod-bar');
  if (bImgRefBar) setId(parentOf(bImgRefBar), 'bImageRefmodWrap');
  const pImgRefBar = q('#p-image .refmod-bar');
  if (pImgRefBar) setId(parentOf(pImgRefBar), 'pImageRefmodWrap');
  for (const [id, newId] of [
    ['pSwapStart', 'pSwapStartWrap'], ['bSwapDur', 'bSwapDurWrap'], ['pSwapDur', 'pSwapDurWrap'],
    ['psBlur', 'psBlurWrap'], ['psAudio', 'psAudioWrap'], ['psWinMode', 'psWinModeWrap'],
    ['psSpark', 'psSparkWrap'], ['psSparkReblockReuse', 'psSparkReblockWrap'],
    ['psWinBlend', 'psWinBlendWrap'], ['psSteps', 'psStepsWrap'], ['psExtra', 'psCliExtraWrap'],
    ['psRefCache', 'psRefCacheWrap'], ['bSwapLatentUpscaler', 'bSwapLuWrap'], ['bSwapUpscaler', 'bSwapUpWrap'],
  ]) {
    const el = get(id);
    if (el) setId(parentOf(el), newId);
  }
  const maskBtn = get('psMaskBtn');
  if (maskBtn) setId(parentOf(parentOf(maskBtn)), 'psMaskWrap');
  const crf = get('psCrf');
  if (crf && typeof crf.closest === 'function') setId(crf.closest('details'), 'psSwapEncFold');
  const ku = get('psKeyframeUntil');
  if (ku) setId(parentOf(ku), 'psKeyframeUntilWrap');

  // Image reference limit spans and prompt guide ROCm/CUDA notes.
  if (!qa('[data-image-ref-limit]').length) {
    const step = q('#pi-2 .pipe-hd .step-t');
    if (step) step.innerHTML = step.innerHTML.replace('1–9张', '1–<span data-image-ref-limit>9</span>张');
    for (const drop of qa('#b-image .drop[onclick*="imgRef"], #p-image .drop[onclick*="imgRef"]')) {
      const first = drop.querySelector('div');
      if (first) first.innerHTML = first.innerHTML.replace('1–9 张', '1–<span data-image-ref-limit>9</span> 张');
    }
    const multiLi = qa('#promptGuideBody li').find(li => li.textContent.includes('多图参考'));
    if (multiLi) multiLi.innerHTML = multiLi.innerHTML.replace('1–9 张', '1–<span data-image-ref-limit>9</span> 张');
  }
  if (!get('rocmImageGuide') || !get('cudaImageGuide')) {
    const faceLi = qa('#promptGuideBody li').find(li => li.textContent.includes('局部重绘 / FaceFix'));
    if (faceLi) {
      setId(faceLi, 'cudaImageGuide');
      if (!get('rocmImageGuide')) {
        html(faceLi, 'beforebegin', '<li id="rocmImageGuide" class="hidden"><b>ROCm · H3 Image</b> 白色重绘，黑色保留，灰色渐变。关闭全图调色和 FaceFix。</li>');
      }
    }
  }
  // Model manager IDs.
  if (!get('mgrPkgTitle') || !get('mgrAllPkgs')) {
    const grid = get('mgrPkgGrid');
    const lbl = grid && parentOf(grid)?.querySelector?.('.lbl');
    if (lbl) {
      setId(lbl.querySelector?.('span'), 'mgrPkgTitle');
      setId(lbl.querySelector?.('button'), 'mgrAllPkgs');
    }
  }
  if (!get('mgrQuantTools')) {
    const qsel = get('quantSrcSel');
    if (qsel) setId(parentOf(parentOf(qsel)), 'mgrQuantTools');
  }
  if (!get('cfgRocmSession')) {
    html(get('cfgPane-models'), 'afterbegin', `<div class="cfg-section hidden" id="cfgRocmSession">
        <div class="sw-row">
          <span>ROCm 图像模型常驻</span>
          <label class="sw"><input type="checkbox" id="cfgRocmResident" checked /><span class="sw-bg"></span></label>
        </div>
        <div class="sub">连续出图复用模型和提示词缓存，空闲 5 分钟后自动释放。</div>
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
          <span class="sub mono" id="cfgRocmStats" role="status"></span>
          <button type="button" class="btn btn-sm" id="cfgRocmFree" onclick="freeRocmSession()" disabled>释放缓存</button>
        </div>
      </div>`);
  }
  const durMode = state.swap?.durMode || 'preview_5s';
  get('bSwapStartWrap')?.classList?.toggle('hidden', durMode !== 'preview_5s');
  get('pSwapStartWrap')?.classList?.toggle('hidden', durMode !== 'preview_5s');
}

export function renderRocmSession(session) {
  if (typeof document === 'undefined' || !document.getElementById) return;
  const el = document.getElementById('cfgRocmStats');
  const free = document.getElementById('cfgRocmFree');
  if (!el || !free) return;
  const last = session?.last || {};
  const gib = bytes => (Number(bytes || 0) / 1073741824).toFixed(2);
  el.textContent = !session?.running ? '当前无常驻进程' : session.busy ? '正在生成' :
    `PID ${session.pid} · DiT ${gib(last.dit_vram_bytes)} GiB · RAM ${gib(last.host_resident_bytes)} GiB`;
  free.disabled = !session?.running || !!session.busy;
}

export async function freeRocmSession() {
  try {
    const api = (typeof globalThis !== 'undefined' && (globalThis.apiJson || globalThis.callApiJson)) || null;
    if (typeof api !== 'function') return;
    const session = await api('/api/rocm/session/free', { method: 'POST' });
    if (globalThis.appStatus?.env) globalThis.appStatus.env.rocm_session = session;
    renderRocmSession(session);
  } catch (err) {
    if (typeof globalThis.toast === 'function') globalThis.toast(err?.message || String(err));
  }
}

export const DEPRECATED_UI_ALIASES = {
  root: {
    expert_override: 'expertOverride',
    ui_mode: 'mode',
    active_task: 'task',
  },
  video: {
    video_submode: 'submode',
    shots_mode: 'shotsMode',
    shots_follow_first: 'shotsFollowFirst',
    shots_split_export: 'shotsSplitExport',
    audio_mode: 'audioMode',
    lora_strength: 'loraStr',
    spark_reblock_reuse: 'sparkReblockReuse',
    upscale_mode: 'upscaleMode',
    upscaler_scale: 'upscalerScale',
    upscaler_quant: 'upscalerQuant',
    upscaler_detail: 'upscalerDetail',
    upscaler_interval: 'upscalerInterval',
    upscaler_color_fix: 'upscalerColorFix',
    upscaler_tile: 'upscalerTile',
    latent_upscaler: 'latentUpscaler',
    latent_upscaler_mode: 'latentUpscalerMode',
    latent_upscaler_s1: 'latentUpscalerS1',
    latent_upscaler_s2: 'latentUpscalerS2',
    latent_upscaler_split_sigma: 'latentUpscalerSplitSigma',
    latent_upscaler_denoise: 'latentUpscalerDenoise',
    latent_upscaler_scale: 'latentUpscalerScale',
    latent_upscaler_size: 'latentUpscalerSize',
    controlnet_strength: 'controlStrength',
    controlnet_start: 'controlStart',
    controlnet_end: 'controlEnd',
    diff_diffusion: 'diffDiffusion',
    mask_grow: 'maskGrow',
    mask_feather: 'maskFeather',
    mask_invert: 'maskInvert',
    extend_frames: 'extendFrames',
    extend_at: 'extendAt',
    extend_no_audio: 'extendNoAudio',
    extend_soft: 'extendSoft',
    batch_count: 'batchCount',
    batch_seed_mode: 'batchSeedMode',
  },
  swap: {
    swap_engine: 'engine',
    char_type: 'charType',
    is_turnaround: 'isTurnaround',
    blur_mode: 'blurMode',
    duration_mode: 'durMode',
    start_sec: 'startSec',
    attn_quant: 'attnQuant',
    lora_strength: 'loraStr',
    spark_reblock_reuse: 'sparkReblockReuse',
    upscale_mode: 'upscaleMode',
    upscaler_scale: 'upscalerScale',
    upscaler_quant: 'upscalerQuant',
    upscaler_detail: 'upscalerDetail',
    upscaler_interval: 'upscalerInterval',
    upscaler_color_fix: 'upscalerColorFix',
    upscaler_tile: 'upscalerTile',
    latent_upscaler: 'latentUpscaler',
    latent_upscaler_mode: 'latentUpscalerMode',
    latent_upscaler_s1: 'latentUpscalerS1',
    latent_upscaler_s2: 'latentUpscalerS2',
    latent_upscaler_split_sigma: 'latentUpscalerSplitSigma',
    latent_upscaler_denoise: 'latentUpscalerDenoise',
    latent_upscaler_scale: 'latentUpscalerScale',
    latent_upscaler_size: 'latentUpscalerSize',
    controlnet_strength: 'controlStrength',
    controlnet_start: 'controlStart',
    controlnet_end: 'controlEnd',
    keyframe_until: 'keyframeUntil',
    batch_count: 'batchCount',
    batch_seed_mode: 'batchSeedMode',
  },
  image: {
    image_submode: 'submode',
    lora_strength: 'loraStr',
    color_match: 'colorMatch',
    upscaler_scale: 'upscalerScale',
    upscaler_quant: 'upscalerQuant',
    upscaler_detail: 'upscalerDetail',
    upscaler_interval: 'upscalerInterval',
    upscaler_color_fix: 'upscalerColorFix',
    upscaler_tile: 'upscalerTile',
    diff_diffusion: 'diffDiffusion',
    mask_grow: 'maskGrow',
    mask_feather: 'maskFeather',
    mask_invert: 'maskInvert',
    batch_count: 'batchCount',
    batch_seed_mode: 'batchSeedMode',
  },
  upscale: {
    color_fix: 'colorFix',
    batch_size: 'batchSize',
    tile_overlap: 'tileOverlap',
    batch_count: 'batchCount',
    batch_seed_mode: 'batchSeedMode',
  },
};

const _DISALLOWED_PATH_KEYS = new Set([
  'singlePath', 'singleUrl', 'singleName',
  'firstPath', 'firstUrl', 'firstName',
  'lastPath', 'lastUrl', 'lastName',
  'audioPath', 'audioName',
  'canvasPath', 'canvasUrl', 'canvasName',
  'maskPath', 'maskUrl', 'maskName',
  'dubPath', 'dubUrl', 'dubName', 'dubMeta',
  'extendPath', 'extendUrl', 'extendName', 'extendMeta',
  'rolePath', 'roleUrl', 'roleName',
  'vidPath', 'vidUrl', 'vidName', 'vidMeta',
  'inputPath', 'inputUrl', 'inputName', 'inputMediaType', 'inputMeta',
  'controlMedia', 'controlName',
  'multiItems', 'refs', 'extraRefs', 'shots', 'shotsRefs',
]);

function _sanitizeSection(src, aliasMap) {
  if (!src || typeof src !== 'object') return undefined;
  const out = {};
  for (const [k, v] of Object.entries(src)) {
    if (_DISALLOWED_PATH_KEYS.has(k) || k.endsWith('Path') || k.endsWith('Url')) continue;
    const mapped = aliasMap?.[k] || k;
    if (_DISALLOWED_PATH_KEYS.has(mapped) || mapped.endsWith('Path') || mapped.endsWith('Url')) continue;
    if (!(mapped in out)) out[mapped] = v;
  }
  for (const [k, v] of Object.entries(src)) {
    if (_DISALLOWED_PATH_KEYS.has(k) || k.endsWith('Path') || k.endsWith('Url')) continue;
    if (!aliasMap?.[k]) out[k] = v;
  }
  return out;
}

export const SchemaMigrator = {
  migrateWorkspaceObject(obj) {
    if (!obj || typeof obj !== 'object') return null;
    const out = {};
    for (const [k, v] of Object.entries(obj)) {
      if (k === 'video' || k === 'swap' || k === 'image' || k === 'upscale') continue;
      if (k === 'controls') {
        out.controls = (v && typeof v === 'object') ? { ...v } : {};
        continue;
      }
      const mapped = DEPRECATED_UI_ALIASES.root[k] || k;
      if (!(mapped in out)) out[mapped] = v;
    }
    for (const [k, v] of Object.entries(obj)) {
      if (k === 'video' || k === 'swap' || k === 'image' || k === 'upscale' || k === 'controls') continue;
      if (!DEPRECATED_UI_ALIASES.root[k]) out[k] = v;
    }
    ['video', 'swap', 'image', 'upscale'].forEach(sec => {
      if (obj[sec] && typeof obj[sec] === 'object') {
        out[sec] = _sanitizeSection(obj[sec], DEPRECATED_UI_ALIASES[sec]);
      }
    });
    return out;
  },
};

export const FieldSchema = {
  video: {
    aspect: { scope: 'shared', effectiveWhen: () => true, inactiveFallback: '16:9' },
    mp: { scope: 'shared', effectiveWhen: () => true, inactiveFallback: '0.98' },
    seconds: { scope: 'shared', effectiveWhen: st => st.submode !== 'shots', inactiveFallback: 5 },
    audioMode: { scope: 'shared', effectiveWhen: st => st.submode !== 'inpaint', inactiveFallback: 'generate' },
    lora: { scope: 'recipe_carry', effectiveWhen: () => true, inactiveFallback: 'auto' },
    loraStr: { scope: 'recipe_carry', effectiveWhen: st => st.lora !== 'none', inactiveFallback: 1.0 },
    sparkReblockReuse: { scope: 'pro_only', effectiveWhen: () => store.mode === 'pro', inactiveFallback: 'on' },
    latentUpscaler: { scope: 'shared', effectiveWhen: st => st.submode !== 'inpaint', inactiveFallback: 'off' },
    upscaler: { scope: 'shared', effectiveWhen: () => true, inactiveFallback: 'off' },
    controlnet: { scope: 'pro_only', effectiveWhen: () => store.mode === 'pro', inactiveFallback: 'off' },
    extendFrames: { scope: 'shared', effectiveWhen: st => st.submode === 'extend', inactiveFallback: 0 },
    extendAt: { scope: 'pro_only', effectiveWhen: st => store.mode === 'pro' && st.submode === 'extend', inactiveFallback: '' },
    extendNoAudio: { scope: 'shared', effectiveWhen: st => st.submode === 'extend', inactiveFallback: false },
    extendSoft: { scope: 'shared', effectiveWhen: st => st.submode === 'extend', inactiveFallback: false },
    pvGuidance: { scope: 'pro_only', effectiveWhen: () => store.mode === 'pro', inactiveFallback: '' },
    pvSlg: { scope: 'pro_only', effectiveWhen: () => store.mode === 'pro', inactiveFallback: '' },
    pvRefinerRes: { scope: 'pro_only', effectiveWhen: () => store.mode === 'pro', inactiveFallback: 'auto' },
    pvMetaMode: { scope: 'pro_only', effectiveWhen: () => store.mode === 'pro', inactiveFallback: 'embed' },
  },
  swap: {
    engine: { scope: 'shared', effectiveWhen: () => true, inactiveFallback: 'ref2va' },
    aspect: { scope: 'shared', effectiveWhen: () => true, inactiveFallback: 'auto' },
    mp: { scope: 'shared', effectiveWhen: () => true, inactiveFallback: '0.98' },
    durMode: { scope: 'shared', effectiveWhen: () => true, inactiveFallback: 'preview_5s' },
    blurMode: { scope: 'shared', effectiveWhen: st => st.engine !== 'viggle_edit', inactiveFallback: 'none' },
    lora: { scope: 'recipe_carry', effectiveWhen: () => true, inactiveFallback: 'auto' },
    latentUpscaler: { scope: 'shared', effectiveWhen: () => true, inactiveFallback: 'off' },
    upscaler: { scope: 'shared', effectiveWhen: () => true, inactiveFallback: 'off' },
    psGuidance: { scope: 'pro_only', effectiveWhen: () => store.mode === 'pro', inactiveFallback: '' },
    psSlg: { scope: 'pro_only', effectiveWhen: () => store.mode === 'pro', inactiveFallback: '' },
    psRefinerRes: { scope: 'pro_only', effectiveWhen: () => store.mode === 'pro', inactiveFallback: 'auto' },
    psMetaMode: { scope: 'pro_only', effectiveWhen: () => store.mode === 'pro', inactiveFallback: 'embed' },
  },
  image: {
    aspect: { scope: 'shared', effectiveWhen: () => true, inactiveFallback: '9:16' },
    mp: { scope: 'shared', effectiveWhen: () => true, inactiveFallback: '4mp' },
    lora: { scope: 'recipe_carry', effectiveWhen: () => true, inactiveFallback: 'none' },
    colorMatch: { scope: 'shared', effectiveWhen: () => true, inactiveFallback: 'off' },
    upscaler: { scope: 'shared', effectiveWhen: () => true, inactiveFallback: 'off' },
    piGuidance: { scope: 'pro_only', effectiveWhen: () => store.mode === 'pro', inactiveFallback: '' },
    piSlg: { scope: 'pro_only', effectiveWhen: () => store.mode === 'pro', inactiveFallback: '' },
    piRefinerRes: { scope: 'pro_only', effectiveWhen: () => store.mode === 'pro', inactiveFallback: 'auto' },
    piMetaMode: { scope: 'pro_only', effectiveWhen: () => store.mode === 'pro', inactiveFallback: 'embed' },
  },
  upscale: {
    upscaler: { scope: 'shared', effectiveWhen: () => true, inactiveFallback: 'relayvsr' },
    scale: { scope: 'shared', effectiveWhen: () => true, inactiveFallback: 2 },
    quant: { scope: 'shared', effectiveWhen: () => true, inactiveFallback: 'int8' },
    colorFix: { scope: 'shared', effectiveWhen: () => true, inactiveFallback: 'lab' },
  },
  getMeta(kind, field) {
    return this[kind]?.[field] || null;
  },
  resolveEffectiveValue(kind, field, st) {
    const meta = this.getMeta(kind, field);
    const val = st?.[field];
    if (!meta || typeof meta.effectiveWhen !== 'function') return val;
    return meta.effectiveWhen(st) ? val : meta.inactiveFallback;
  },
};

export function _pickCtrlVals(ids) {
  const out = {};
  ids.forEach(id => {
    const el = document.getElementById(id);
    if (!el) return;
    if (el.type === 'checkbox') out[id] = !!el.checked;
    else out[id] = el.value ?? '';
  });
  return out;
}

export function captureWorkspacePrefs() {
  return {
    v: 1,
    mode: store.mode,
    task: store.task,
    expertOverride: !!store.expertOverride,
    video: {
      submode: state.video.submode,
      shotsMode: state.video.shotsMode,
      shotsFollowFirst: state.video.shotsFollowFirst !== false,
      shotsSplitExport: !!state.video.shotsSplitExport,
      aspect: state.video.aspect,
      mp: state.video.mp,
      customW: state.video.customW,
      customH: state.video.customH,
      seconds: state.video.seconds,
      durCustomMode: !!state.video.durCustomMode,
      audioMode: state.video.audioMode === 'custom_file' ? 'generate' : (state.video.audioMode || 'generate'),
      lora: state.video.lora,
      loraStr: state.video.loraStr,
      sparkReblockReuse: state.video.sparkReblockReuse || 'on',
      upscaleMode: state.video.upscaleMode || 'off',
      upscaler: state.video.upscaler || 'off',
      upscalerScale: state.video.upscalerScale || 2,
      upscalerQuant: state.video.upscalerQuant || 'int8',
      upscalerDetail: state.video.upscalerDetail ?? 1.0,
      upscalerInterval: state.video.upscalerInterval ?? 15,
      upscalerColorFix: state.video.upscalerColorFix || 'lab',
      upscalerTile: state.video.upscalerTile || 0,
      latentUpscaler: state.video.latentUpscaler || 'off',
      latentUpscalerMode: state.video.latentUpscalerMode || 'split',
      latentUpscalerS1: state.video.latentUpscalerS1 || 0,
      latentUpscalerS2: state.video.latentUpscalerS2 || 0,
      latentUpscalerSplitSigma: state.video.latentUpscalerSplitSigma || '',
      latentUpscalerDenoise: state.video.latentUpscalerDenoise ?? 0.45,
      latentUpscalerScale: state.video.latentUpscalerScale || 2,
      latentUpscalerSize: state.video.latentUpscalerSize || '',
      controlnet: state.video.controlnet || 'off',
      controlStrength: state.video.controlStrength ?? 1.0,
      controlStart: state.video.controlStart ?? 0.0,
      controlEnd: state.video.controlEnd ?? 1.0,
      denoise: state.video.denoise ?? 0.85,
      diffDiffusion: state.video.diffDiffusion || 'auto',
      facefix: !!state.video.facefix,
      maskGrow: state.video.maskGrow ?? 0,
      maskFeather: state.video.maskFeather ?? 8,
      maskInvert: !!state.video.maskInvert,
      extendFrames: Math.max(0, Math.round(Number(state.video.extendFrames) || 0)),
      extendAt: state.video.extendAt ?? '',
      extendNoAudio: !!state.video.extendNoAudio,
      extendSoft: !!state.video.extendSoft,
      batchCount: state.video.batchCount || 1,
      batchSeedMode: state.video.batchSeedMode || 'random'
    },
    swap: {
      engine: state.swap.engine || 'ref2va',
      charType: state.swap.charType || 'realistic',
      isTurnaround: !!state.swap.isTurnaround,
      blurMode: state.swap.blurMode || 'none',
      aspect: state.swap.aspect || 'auto',
      mp: state.swap.mp || '0.98',
      customW: state.swap.customW,
      customH: state.swap.customH,
      durMode: state.swap.durMode || 'preview_5s',
      startSec: state.swap.startSec || 0,
      lora: state.swap.lora || 'auto',
      loraStr: state.swap.loraStr ?? 1.0,
      sparkReblockReuse: state.swap.sparkReblockReuse || 'on',
      upscaleMode: state.swap.upscaleMode || 'off',
      upscaler: state.swap.upscaler || 'off',
      upscalerScale: state.swap.upscalerScale || 2,
      upscalerQuant: state.swap.upscalerQuant || 'int8',
      upscalerDetail: state.swap.upscalerDetail ?? 1.0,
      upscalerInterval: state.swap.upscalerInterval ?? 15,
      upscalerColorFix: state.swap.upscalerColorFix || 'lab',
      upscalerTile: state.swap.upscalerTile || 0,
      latentUpscaler: state.swap.latentUpscaler || 'off',
      latentUpscalerMode: state.swap.latentUpscalerMode || 'split',
      latentUpscalerS1: state.swap.latentUpscalerS1 || 0,
      latentUpscalerS2: state.swap.latentUpscalerS2 || 0,
      latentUpscalerSplitSigma: state.swap.latentUpscalerSplitSigma || '',
      latentUpscalerDenoise: state.swap.latentUpscalerDenoise ?? 0.45,
      latentUpscalerScale: state.swap.latentUpscalerScale || 2,
      latentUpscalerSize: state.swap.latentUpscalerSize || '',
      controlnet: state.swap.controlnet || 'off',
      controlStrength: state.swap.controlStrength ?? 1.0,
      controlStart: state.swap.controlStart ?? 0.0,
      controlEnd: state.swap.controlEnd ?? 1.0,
      keyframeUntil: state.swap.keyframeUntil ?? 0.9,
      batchCount: state.swap.batchCount || 1,
      batchSeedMode: state.swap.batchSeedMode || 'random'
    },
    image: {
      submode: state.image.submode || 'standard',
      aspect: state.image.aspect || '9:16',
      mp: state.image.mp || '4mp',
      customW: state.image.customW,
      customH: state.image.customH,
      lora: state.image.lora || 'none',
      loraStr: state.image.loraStr ?? 0.8,
      colorMatch: state.image.colorMatch || 'off',
      upscaler: state.image.upscaler || 'off',
      upscalerScale: state.image.upscalerScale || 2,
      upscalerQuant: state.image.upscalerQuant || 'int8',
      upscalerDetail: state.image.upscalerDetail ?? 1.0,
      upscalerInterval: state.image.upscalerInterval ?? 15,
      upscalerColorFix: state.image.upscalerColorFix || 'lab',
      upscalerTile: state.image.upscalerTile || 0,
      denoise: state.image.denoise ?? 0.75,
      diffDiffusion: state.image.diffDiffusion || 'auto',
      facefix: !!state.image.facefix,
      maskGrow: state.image.maskGrow ?? 0,
      maskFeather: state.image.maskFeather ?? 12,
      maskInvert: !!state.image.maskInvert,
      batchCount: state.image.batchCount || 1,
      batchSeedMode: state.image.batchSeedMode || 'random'
    },
    upscale: {
      upscaler: state.upscale.upscaler || 'relayvsr',
      scale: state.upscale.scale || 2,
      quant: state.upscale.quant || 'int8',
      detail: state.upscale.detail ?? 1.0,
      interval: state.upscale.interval ?? 15,
      colorFix: state.upscale.colorFix || 'lab',
      batchSize: state.upscale.batchSize || 0,
      overlap: state.upscale.overlap ?? 2,
      tile: state.upscale.tile || 0,
      tileOverlap: state.upscale.tileOverlap ?? 64,
      noise: state.upscale.noise ?? 1.0,
      batchCount: state.upscale.batchCount || 1,
      batchSeedMode: state.upscale.batchSeedMode || 'random'
    },
    controls: _pickCtrlVals([
      'pvCkpt', 'pvDitQuant', 'pvAttnQuant', 'pvTextEnc', 'pvLoraMode', 'pvLora2', 'pvLora2Str',
      'pvVaeEnc', 'pvVaeDec', 'pvCudaGraph', 'pvRefVlmDrop', 'pvRefCache', 'pvCrf', 'pvPixFmt',
      'pvSampler', 'pvSteps', 'pvCfg', 'pvShift', 'pvKnots', 'pvScheduler', 'pvSpark',
      'pvTau', 'pvWarm', 'pvMinRows', 'pvStepCache', 'pvWinMode', 'pvWinF', 'pvWinO', 'pvWinBlend', 'pvDwd',
      'pvGuidance', 'pvSlg', 'pvRefinerRes', 'pvMetaMode',
      'psCkpt', 'psDitQuant', 'psAttnQuant', 'psTextEnc', 'psRefTokens', 'psRefCache', 'psVaeDec',
      'psLoraMode', 'psLora2', 'psLora2Str', 'psSampler', 'psSteps', 'psCfg', 'psShift', 'psKnots',
      'psSpark', 'psTau', 'psWarm', 'psMinRows', 'psStepCache', 'psWinMode', 'psWinF', 'psWinO',
      'psWinBlend', 'psAudio', 'psCrf', 'psPixFmt', 'psCudaGraph', 'psGuideMp', 'psStyle', 'psKeepBg',
      'psGuidance', 'psSlg', 'psRefinerRes', 'psMetaMode',
      'piCkpt', 'piDitQuant', 'piAttnQuant', 'piTextEnc', 'piVae', 'piLora2', 'piLora2Str',
      'piSteps', 'piCfg', 'piKeepRaw', 'piGuidance', 'piSlg', 'piRefinerRes', 'piMetaMode',
      'pvKeepRaw', 'puCrf', 'puPixFmt'
    ])
  };
}

export function saveWorkspacePrefs(immediate = false) {
  if (!store._workspacePrefsReady) return;
  const write = () => {
    try { localStorage.setItem(WORKSPACE_PREFS_KEY, JSON.stringify(captureWorkspacePrefs())); } catch {}
  };
  clearTimeout(store._wsSaveTimer);
  if (immediate) write();
  else store._wsSaveTimer = setTimeout(write, 120);
}

export function scheduleSaveWorkspacePrefs() {
  saveWorkspacePrefs(false);
}

export function _applyCtrlVals(map) {
  if (!map || typeof map !== 'object') return;
  Object.entries(map).forEach(([id, val]) => {
    const el = document.getElementById(id);
    if (!el) return;
    if (el.type === 'checkbox') el.checked = !!val;
    else if (el.tagName === 'SELECT') {
      const s = String(val ?? '');
      if ([...(el.options || [])].some(o => o.value === s)) el.value = s;
    } else if (val !== undefined && val !== null) {
      el.value = String(val);
    }
  });
}

export function restoreWorkspacePrefs() {
  try {
    const raw = localStorage.getItem(WORKSPACE_PREFS_KEY);
    if (!raw) return false;
    const parsed = JSON.parse(raw);
    const p = SchemaMigrator.migrateWorkspaceObject(parsed);
    if (!p || typeof p !== 'object') return false;
    const call = (name, ...args) => {
      if (typeof globalThis[name] === 'function') return globalThis[name](...args);
    };
    if (typeof p.expertOverride === 'boolean' && p.expertOverride !== store.expertOverride) {
      call('toggleExpertOverride', p.expertOverride, { skipSave: true });
    }
    if (p.video) {
      const v = p.video;
      if (v.customW) state.video.customW = Number(v.customW);
      if (v.customH) state.video.customH = Number(v.customH);
      if (v.submode) call('setVidSubmode', v.submode);
      if (v.shotsMode) call('setShotsMode', v.shotsMode, { silent: true });
      call('syncShotsFollowFirst', v.shotsFollowFirst !== false);
      call('syncShotsSplitExport', !!v.shotsSplitExport);
      if (v.aspect) call('syncVidField', 'aspect', v.aspect);
      if (v.mp) call('syncVidField', 'mp', v.mp);
      if (v.seconds) call('syncVidField', 'seconds', v.seconds, { keepCustom: !!v.durCustomMode });
      if (v.audioMode) call('syncVidField', 'audio', v.audioMode);
      if (v.lora) call('syncVidField', 'lora', v.lora, { skipAlign: true, silent: true });
      if (v.loraStr != null) call('syncVidField', 'loraStr', v.loraStr);
      if (v.sparkReblockReuse) call('syncSparkReblockReuse', 'video', v.sparkReblockReuse);
      if (v.latentUpscaler) call('syncLatentUpscale', 'video', 'latentUpscaler', v.latentUpscaler);
      if (v.latentUpscalerMode) call('syncLatentUpscale', 'video', 'mode', v.latentUpscalerMode);
      if (v.latentUpscalerDenoise != null) call('syncLatentUpscale', 'video', 'denoise', v.latentUpscalerDenoise);
      if (v.latentUpscalerScale) call('syncLatentUpscale', 'video', 'scaleSel', v.latentUpscalerSize ? 'custom' : v.latentUpscalerScale);
      if (v.latentUpscalerSize) call('syncLatentUpscale', 'video', 'size', v.latentUpscalerSize);
      if (v.upscaler) call('syncChainedUpscale', 'video', 'upscaler', v.upscaler);
      if (v.controlnet) call('syncControlField', 'video', 'controlnet', v.controlnet);
      if (v.extendFrames != null) call('syncExtendField', 'frames', v.extendFrames);
      if (v.extendAt != null) call('syncExtendField', 'at', v.extendAt);
      if (v.extendNoAudio != null) call('syncExtendField', 'noAudio', !!v.extendNoAudio);
      if (v.extendSoft != null) call('syncExtendField', 'soft', !!v.extendSoft);
      state.video.batchCount = Number(v.batchCount) || 1;
      state.video.batchSeedMode = v.batchSeedMode || 'random';
    }
    if (p.swap) {
      const s = p.swap;
      if (s.customW) state.swap.customW = Number(s.customW);
      if (s.customH) state.swap.customH = Number(s.customH);
      if (s.engine) call('setSwapEngine', s.engine, { preserveCkpt: true, preserveMp: true, silent: true });
      if (s.charType) call('setSwapCharType', s.charType);
      if (s.isTurnaround != null) call('syncSwapField', 'turn', !!s.isTurnaround);
      if (s.blurMode) call('syncSwapField', 'blur', s.blurMode);
      if (s.aspect) call('syncSwapField', 'aspect', s.aspect);
      if (s.mp) call('syncSwapField', 'mp', s.mp);
      if (s.durMode) call('syncSwapField', 'dur', s.durMode);
      if (s.startSec != null) call('syncSwapField', 'start', s.startSec);
      if (s.lora) call('syncSwapField', 'lora', s.lora);
      if (s.loraStr != null) call('syncSwapField', 'loraStr', s.loraStr);
      if (s.sparkReblockReuse) call('syncSparkReblockReuse', 'swap', s.sparkReblockReuse);
      if (s.latentUpscaler) call('syncLatentUpscale', 'swap', 'latentUpscaler', s.latentUpscaler);
      if (s.latentUpscalerMode) call('syncLatentUpscale', 'swap', 'mode', s.latentUpscalerMode);
      if (s.upscaler) call('syncChainedUpscale', 'swap', 'upscaler', s.upscaler);
      state.swap.batchCount = Number(s.batchCount) || 1;
      state.swap.batchSeedMode = s.batchSeedMode || 'random';
    }
    if (p.image) {
      const im = p.image;
      if (im.customW) state.image.customW = Number(im.customW);
      if (im.customH) state.image.customH = Number(im.customH);
      if (im.submode) call('setImgSubmode', im.submode);
      if (im.aspect) call('syncImgField', 'aspect', im.aspect);
      if (im.mp) call('syncImgField', 'mp', im.mp);
      if (im.lora) call('syncImgField', 'lora', im.lora);
      if (im.loraStr != null) call('syncImgField', 'loraStr', im.loraStr);
      if (im.colorMatch) call('syncImgField', 'colorMatch', im.colorMatch);
      if (im.upscaler) call('syncChainedUpscale', 'image', 'upscaler', im.upscaler);
      state.image.batchCount = Number(im.batchCount) || 1;
      state.image.batchSeedMode = im.batchSeedMode || 'random';
    }
    if (p.upscale) {
      const u = p.upscale;
      if (u.upscaler) call('syncUpscaleField', 'upscaler', u.upscaler);
      if (u.scale) call('syncUpscaleField', 'scale', u.scale);
      if (u.quant) call('syncUpscaleField', 'quant', u.quant);
      if (u.colorFix) call('syncUpscaleField', 'colorFix', u.colorFix);
      state.upscale.batchCount = Number(u.batchCount) || 1;
      state.upscale.batchSeedMode = u.batchSeedMode || 'random';
    }
    _applyCtrlVals(p.controls);
    document.getElementById('pvNegWrap')?.classList?.toggle('hidden', Number(document.getElementById('pvCfg')?.value || 1) <= 1);
    document.getElementById('pvWinManualRow')?.classList?.toggle('hidden', document.getElementById('pvWinMode')?.value !== 'manual');
    document.getElementById('psWinManualRow')?.classList?.toggle('hidden', document.getElementById('psWinMode')?.value !== 'manual');
    if (p.mode && (p.mode === 'beginner' || p.mode === 'pro') && p.mode !== store.mode) call('setMode', p.mode);
    if (p.task && ['swap', 'video', 'image', 'upscale'].includes(p.task) && p.task !== store.task) call('setTask', p.task);
    call('syncBatchUiFromState');
    return true;
  } catch {
    return false;
  }
}

export function resetWorkspacePrefs() {
  clearTimeout(store._wsSaveTimer);
  store._workspacePrefsReady = false;
  try {
    if (typeof localStorage.removeItem === 'function') localStorage.removeItem(WORKSPACE_PREFS_KEY);
    else localStorage.setItem(WORKSPACE_PREFS_KEY, '');
  } catch {}
  state.video.extendFrames = 0;
  state.video.extendAt = '';
  state.video.extendNoAudio = false;
  state.video.extendSoft = false;
  _applyCtrlVals({
    pvGuidance: '', pvSlg: '', pvRefinerRes: 'auto', pvMetaMode: 'embed',
    psGuidance: '', psSlg: '', psRefinerRes: 'auto', psMetaMode: 'embed',
    piGuidance: '', piSlg: '', piRefinerRes: 'auto', piMetaMode: 'embed',
  });
  if (typeof globalThis.toast === 'function') globalThis.toast('已恢复默认工作区参数');
  if (typeof window !== 'undefined' && window.location && typeof window.location.reload === 'function') {
    setTimeout(() => { try { window.location.reload(); } catch {} }, 180);
  }
}

Object.assign(globalThis, {
  rocmImageEngine,
  rocmCanvas,
  rocmT2V,
  rocmVideoInpaint,
  rocmVideoInpaintReason,
  rocmVideoInpaintFacefix,
  rocmVideoInpaintFacefixReason,
  rocmVideoInpaintFacefixValidated,
  syncRocmVideoInpaintGate,
  rocmVideoGuide,
  rocmVideoExtendCapability,
  rocmVideoExtendReason,
  rocmVideoDub,
  rocmVideoDubValidated,
  rocmRefmodContract,
  rocmRefmodRender,
  rocmRefmodBuild,
  rocmVideoLatentUpscaler,
  rocmVideoLatentUpscalerModes,
  rocmVideoLatentUpscalerValidated,
  rocmVideoLatentUpscalerForSubmode,
  rocmVideoLatentUpscalerReason,
  rocmVideoLatentUpscalerSetupError,
  rocmLatentUpscalerResolved,
  ROCM_LATENT_UPSCALER_MODES,
  syncRocmVideoLatentUpscalerGate,
  ROCM_CHAINED_MODEL_SCALES,
  ROCM_CHAINED_ROUTES,
  rocmVideoChainedContract,
  rocmVideoChained,
  rocmVideoChainedModels,
  rocmVideoChainedScales,
  rocmVideoChainedDeviceValidated,
  rocmVideoChainedRouteForSubmode,
  rocmVideoChainedForSubmode,
  rocmVideoChainedReason,
  rocmVideoChainedReadyModels,
  rocmVideoChainedReadyScalesByModel,
  rocmVideoChainedModelInfo,
  rocmVideoChainedBf16Allowed,
  rocmVideoChainedSetupError,
  syncRocmVideoChainedUpscaleGate,
  rocmSwapAllowedAttention,
  ROCM_SWAP_ENGINE_ORDER,
  ROCM_SWAP_ENGINE_LABELS,
  ROCM_SWAP_ENGINE_CKPTS,
  rocmSwapDeclaredEngines,
  rocmSwapReadyEngines,
  rocmSwapEngineMissing,
  rocmSwapEngineReason,
  rocmSwapActive,
  setRocmSwapModeClass,
  syncRocmSwapAttention,
  syncSwapAttn,
  setRocmSwapControls,
  rocmVideoHint,
  syncRocmVideoAttention,
  rocmAcceleration,
  rocmCache,
  rocmAdapter,
  rocmRouteKey,
  rocmGfx11,
  rocmPika,
  rocmTurboFields,
  selectRocmAcceleration,
  tuneRocmAcceleration,
  syncRocmAcceleration,
  rocmSamplingParams,
  restoreRocmAcceleration,
  setRocmVideoControls,
  rocmImageFormats,
  rocmDownloadFormats,
  imageReferenceLimit,
  rocmImageModels,
  swapExtraRefLimit,
  updateSwapPinsHint,
  setSwapCharType,
  updateSwapCustomPreview,
  resetSwapCustomPrompt,
  ensureRocmDom,
  renderRocmSession,
  freeRocmSession,
  _pickCtrlVals,
  captureWorkspacePrefs,
  saveWorkspacePrefs,
  scheduleSaveWorkspacePrefs,
  _applyCtrlVals,
  restoreWorkspacePrefs,
  resetWorkspacePrefs,
});
