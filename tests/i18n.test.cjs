const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '..');
const read = name => fs.readFileSync(path.join(root, name), 'utf8');
const listFilesSorted = (relDir, ext) => {
  const absDir = path.join(root, relDir);
  if (!fs.existsSync(absDir)) return [];
  const out = [];
  const walk = dir => {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) walk(full);
      else if (entry.isFile() && entry.name.endsWith(ext)) {
        out.push(path.relative(root, full).replace(/\\/g, '/'));
      }
    }
  };
  walk(absDir);
  return out.sort();
};
const readFrontendCorpus = () => {
  const parts = [read('studio/static/index.html')];
  for (const rel of listFilesSorted('studio/static/css', '.css')) parts.push(read(rel));
  for (const rel of listFilesSorted('studio/static/js', '.js')) parts.push(read(rel));
  return parts.join('\n');
};
const stripEsmForVm = src => src
  .replace(/^[ \t]*import[ \t]+['"][^'"]+['"][ \t]*;?(?:[ \t]*\/\/[^\n]*)?[ \t]*$/gm, '')
  .replace(/^[ \t]*import[ \t]+(?:[^;'"()=\n]+|,\s*\{[^}]*\}|\{[^}]*\})*?\bfrom[ \t]+['"][^'"]+['"][ \t]*;?(?:[ \t]*\/\/[^\n]*)?[ \t]*$/gm, '')
  .replace(/^[ \t]*export[ \t]+\*[^;\n]*;?(?:[ \t]*\/\/[^\n]*)?[ \t]*$/gm, '')
  .replace(/^[ \t]*export[ \t]*\{[^}]*\}(?:[ \t]*from[ \t]+['"][^'"]+['"])?[ \t]*;?(?:[ \t]*\/\/[^\n]*)?[ \t]*$/gm, '')
  .replace(/^[ \t]*export[ \t]+async[ \t]+function\b/gm, 'async function')
  .replace(/^[ \t]*export[ \t]+function\b/gm, 'function')
  .replace(/^[ \t]*export[ \t]+const\b/gm, 'const')
  .replace(/^[ \t]*export[ \t]+let\b/gm, 'let')
  .replace(/^[ \t]*export[ \t]+var\b/gm, 'var')
  .replace(/^[ \t]*export[ \t]+class\b/gm, 'class')
  .replace(/^[ \t]*export[ \t]+default[ \t]+/gm, '');
const readFrontendScript = () => {
  const orderAbs = path.join(root, 'studio/static/js/module_order.json');
  const html = read('studio/static/index.html');
  if (!fs.existsSync(orderAbs)) {
    return html.match(/<script>([\s\S]*?)<\/script>/)[1];
  }
  const order = JSON.parse(fs.readFileSync(orderAbs, 'utf8'));
  const chunks = order.map(rel => {
    const norm = rel.startsWith('studio/static/') ? rel : `studio/static/${rel.replace(/^\/+/, '')}`;
    return stripEsmForVm(read(norm));
  });
  for (const m of html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/gi)) {
    const attrs = m[1] || '';
    if (/\bsrc\s*=/i.test(attrs) || /\bdata-theme-init\b/i.test(attrs)) continue;
    if (/\btype\s*=\s*['"]?(?:importmap|module)\b/i.test(attrs)) continue;
    if (m[2] && m[2].trim()) chunks.push(m[2]);
  }
  return chunks.join('\n');
};

// A small DOM fixture exercises the actual localization runtime without browser dependencies.
class TextNode {
  constructor(value) { this.nodeType = 3; this.nodeValue = value; this.childNodes = []; }
  get textContent() { return this.nodeValue; }
}
class Element {
  constructor(tag = 'div', attrs = {}, children = []) {
    this.nodeType = 1; this.tagName = tag.toUpperCase(); this.attrs = { ...attrs };
    this.dataset = { language: attrs['data-language'] }; this.childNodes = children;
    children.forEach(child => { child.parentElement = this; });
    this.value = ''; this.checked = false;
  }
  matches(selectors) {
    return selectors.split(',').some(s => s[0] === '#' ? this.attrs.id === s.slice(1)
      : s[0] === '[' ? Object.hasOwn(this.attrs, s.slice(1,-1)) : this.tagName.toLowerCase() === s);
  }
  closest(selectors) { return this.matches(selectors) ? this : this.parentElement?.closest(selectors); }
  hasAttribute(key) { return Object.hasOwn(this.attrs, key); }
  getAttribute(key) { return this.attrs[key] ?? null; }
  setAttribute(key,value) { this.attrs[key] = value; }
  get textContent() { return this.childNodes.map(c => c.textContent).join(''); }
}
async function fixture(saved, storageBlocked = false) {
  const listeners = {}; const storage = new Map(saved ? [['tela.ui.language', saved]] : []);
  const label = new Element('button', { title: '保存设置' }, [new TextNode('设置')]);
  const prompt = new Element('textarea', { placeholder: '描述画面与声音' }, [new TextNode('视频生成：一只猫')]);
  prompt.value = '视频生成：一只猫';
  const select = new Element('select', {}, [new Element('option', {value:'auto'}, [new TextNode('自动')])]);
  select.value = 'auto';
  const skip = new Element('span', {'data-i18n-skip':''}, [new TextNode('视频生成.png')]);
  const cli = new Element('pre', {id:'pCliOut'}, [new TextNode('--prompt 视频生成')]);
  const close = new Element('button', {'data-i18n-key':'action.close'}, [new TextNode('关闭')]);
  const langButtons = ['zh-CN','zh-TW','en'].map(locale => new Element('button', {'data-language':locale}));
  const body = new Element('body', {}, [label,prompt,select,skip,cli,close,...langButtons]);
  let callback;
  const context = vm.createContext({
    console, window: {}, document: {body,documentElement:{},querySelectorAll:()=>langButtons,
      addEventListener:(name,fn)=>{listeners[name]=fn;}},
    localStorage: {getItem:key=>{if(storageBlocked) throw Error('blocked'); return storage.get(key);},
      setItem:(key,value)=>{if(storageBlocked) throw Error('blocked'); storage.set(key,value);}},
    MutationObserver: class {constructor(fn){callback=fn;} observe(){} disconnect(){}},
    fetch: async url=>({ok:true,json:async()=>JSON.parse(read('studio'+url.replace('/static','/static')))})
  });
  vm.runInContext(read('studio/static/i18n.js'),context);
  await context.window.I18n.ready; await listeners.DOMContentLoaded();
  return {i18n:context.window.I18n,context,storage,label,prompt,select,skip,cli,close,body,
    mutate:changes=>callback(changes)};
}

test('Chinese default, immediate switching, exact restoration, values and identifiers untouched',async()=>{
  const f=await fixture();
  assert.equal(f.i18n.language,'zh-CN'); assert.equal(f.label.textContent,'设置');
  for(let i=0;i<3;i++) {
    f.i18n.setLanguage('en'); assert.equal(f.label.textContent,'Settings');
    assert.equal(f.label.getAttribute('title'),'Save settings');
    assert.equal(f.prompt.getAttribute('placeholder'),'Video Prompt');
    assert.equal(f.close.textContent,'Close');
    assert.equal(f.prompt.value,'视频生成：一只猫'); assert.equal(f.prompt.textContent,'视频生成：一只猫');
    assert.equal(f.select.value,'auto'); assert.equal(f.select.childNodes[0].getAttribute('value'),'auto');
    assert.equal(f.skip.textContent,'视频生成.png'); assert.equal(f.cli.textContent,'--prompt 视频生成');
    f.i18n.setLanguage('zh-CN'); assert.equal(f.label.textContent,'设置');
    assert.equal(f.label.getAttribute('title'),'保存设置'); assert.equal(f.close.textContent,'关闭');
  }
});
test('saved locale survives a new session; invalid or blocked storage has a Chinese fallback',async()=>{
  const f=await fixture(); f.i18n.setLanguage('en');
  assert.equal((await fixture(f.storage.get('tela.ui.language'))).label.textContent,'Settings');
  assert.equal((await fixture('invalid')).i18n.language,'zh-CN');
  const blocked=await fixture('en',true); blocked.i18n.setLanguage('en');
  assert.equal(blocked.label.textContent,'Settings');
});
test('dynamic API messages, attributes and button restoration retain their Chinese source',async()=>{
  const f=await fixture('en');
  f.label.childNodes[0].nodeValue='任务已完成';
  f.mutate([{type:'characterData',target:f.label.childNodes[0]}]);
  assert.equal(f.label.textContent,'Task complete');
  assert.equal(f.i18n.sourceText(f.label),'任务已完成');
  f.label.setAttribute('title','模型管家');
  f.mutate([{type:'attributes',target:f.label}]);
  assert.equal(f.label.getAttribute('title'),'Models');
  const added=new Element('span',{},[new TextNode('请先配置模型目录')]);
  added.parentElement=f.body; f.body.childNodes.push(added);
  f.mutate([{type:'childList',addedNodes:[added]}]);
  assert.equal(added.textContent,'Set a model folder first.');
  f.i18n.setLanguage('zh-CN'); assert.equal(added.textContent,'请先配置模型目录');
  assert.equal(f.label.getAttribute('title'),'模型管家');
});
test('prompts in logs and status, custom names, filenames, paths and model IDs remain verbatim',async()=>{
  const {i18n}=await fixture('en');
  const raw='[12:00:00] [PROMPT UTF-8] 视频生成：一只猫\n设置：English prompt';
  assert.equal(i18n.text(i18n.taskText(raw)),raw);
  assert.equal(i18n.text('已应用流派：'+i18n.protect('视频生成')),'Pipeline applied: 视频生成');
  const name='视频生成.png'; assert.equal(i18n.text(name),name);
  const filePath=String.raw`C:\模型\视频生成.png`;
  assert.equal(i18n.text('找不到角色参考图：'+filePath),'Character reference image not found: '+filePath);
  assert.equal(i18n.text('minimax_h3_ref2va_pruned_int8_convrot.safetensors'),'minimax_h3_ref2va_pruned_int8_convrot.safetensors');
  i18n.setLanguage('zh-CN'); assert.equal(i18n.text(i18n.taskText(raw)),raw);
});
test('missing keys are reported, with visible source fallback',async()=>{
  const {i18n}=await fixture('en'); assert.equal(i18n.text('未登记的翻译'),'未登记的翻译');
  assert.ok(i18n.missing.has('未登记的翻译'));
});
test('English covers Chinese keys and complete source phrases',()=>{
  const en=JSON.parse(read('studio/static/locales/en.json'));
  const zh=JSON.parse(read('studio/static/locales/zh-CN.json'));
  for (const key of Object.keys(zh)) assert.ok(Object.hasOwn(en, key), key);
  // English can override complete phrases without adding duplicate entries to the source dictionary.
  for (const key of Object.keys(en).filter(key => !Object.hasOwn(zh, key))) {
    assert.match(key, /[\u3400-\u9fff]/, key);
  }
  for(const [key,value] of Object.entries(en)) {assert.ok(value.trim(),key);assert.ok(!/[\u3400-\u9fff]/.test(value),key);}
  const html=readFrontendCorpus().replace(/<div class="language-switch"[\s\S]*?<\/div>/,'');
  for(const phrase of html.match(/[\u3400-\u9fff]+/g)||[]) assert.ok(Object.hasOwn(en,phrase),phrase);
});
test('generation payloads stay identical across languages for all tasks and modes',async()=>{
  const f=await fixture(); const forms=new Map();
  f.context.document.getElementById=id=>{
    if(!forms.has(id)) forms.set(id,{value:'auto',checked:true});return forms.get(id);
  };
  f.context.window.addEventListener=()=>{};
  const script=readFrontendScript();
  f.context.I18n=f.i18n; vm.runInContext(script,f.context);
  vm.runInContext("state.video.prompt='视频生成：猫';state.image.prompt='生图：猫';state.swap.customPrompt='换人：猫';state.swap.roleDesc='角色：猫'",f.context);
  for(const mode of ['beginner','pro']) for(const task of ['image','video','swap','upscale']) {
    vm.runInContext(`mode='${mode}';task='${task}'`,f.context);
    f.i18n.setLanguage('zh-CN'); const before=vm.runInContext('JSON.stringify(buildTaskPayload(true))',f.context);
    f.i18n.setLanguage('en'); const after=vm.runInContext('JSON.stringify(buildTaskPayload(true))',f.context);
    assert.equal(after,before,mode+'/'+task);
  }
});

test('Traditional Chinese labels and data survive language changes',async()=>{
  const f=await fixture('zh-TW');
  assert.equal(f.label.textContent,'設定');
  assert.equal(f.label.getAttribute('title'),'儲存設定');
  assert.equal(f.i18n.text('❌ 接口返回错误 (400)：'),'❌ API 回傳錯誤 (400)：');
  assert.equal(f.i18n.text(f.i18n.protect('视频生成：猫')),'视频生成：猫');
  assert.equal(f.i18n.text('猫.png'),'猫.png');
  f.i18n.setLanguage('en'); f.i18n.setLanguage('zh-TW');
  assert.equal(f.prompt.value,'视频生成：一只猫');
  assert.equal(f.close.textContent,'關閉');
  const load=locale=>JSON.parse(read('studio/static/locales/'+locale+'.json'));
  assert.deepEqual(Object.keys(load('zh-TW')).sort(),Object.keys(load('zh-CN')).sort());
});

test('Beginner swap blur_mode syncs and drag-drop prevents navigation while uploading',async()=>{
  const f=await fixture(); const forms=new Map(); const listeners={}; const uploaded=[];
  f.context.document.getElementById=id=>{
    if(!forms.has(id)) forms.set(id,{value:id==='psBlur'||id==='bSwapBlur'?'none':'auto',checked:true,classList:{toggle(){},add(){},remove(){}},querySelector:()=>null,appendChild(){},textContent:''});
    return forms.get(id);
  };
  f.context.document.addEventListener=(type,fn)=>{(listeners[type]=listeners[type]||[]).push(fn);};
  f.context.document.querySelectorAll=()=>[];
  f.context.window.addEventListener=()=>{};
  f.context.setTimeout=()=>{}; f.context.clearTimeout=()=>{};
  f.context.FormData=class{constructor(){this.entries=[];} append(k,v){this.entries.push([k,v]);}};
  f.context.fetch=async(url,opts)=>{
    if(url==='/api/upload'){uploaded.push(opts);return{ok:true,json:async()=>({path:'/up/r.png',url:'/outputs/uploads/r.png',orig_name:'r.png',media_type:'image',meta:{}})};}
    return{ok:true,json:async()=>({})};
  };
  const script=readFrontendScript();
  f.context.I18n=f.i18n; vm.runInContext(script,f.context);

  // 1. Beginner blur_mode sync & payload parity
  vm.runInContext("mode='beginner';task='swap';syncSwapField('blur','head_only')",f.context);
  assert.equal(forms.get('bSwapBlur').value,'head_only');
  assert.equal(forms.get('psBlur').value,'head_only');
  assert.equal(vm.runInContext("buildTaskPayload(true).blur_mode",f.context),'head_only');

  // 2. Global drag-drop handler binds & blocks browser default navigation
  vm.runInContext("bindDropZones()",f.context);
  assert.ok(listeners.dragover?.length && listeners.drop?.length);
  const dropEl={classes:new Set(),classList:{add:c=>dropEl.classes.add(c),remove:c=>dropEl.classes.delete(c)},contains:()=>false,getAttribute:a=>a==='onclick'?"pickFile('swapRole')":null};
  const targetNode={closest:sel=>sel.includes('.drop')?dropEl:null};
  let prevented=0,stopped=0;
  const dt={types:['Files'],dropEffect:'',files:[{name:'role.png',type:'image/png'}]};
  listeners.dragover[0]({target:targetNode,dataTransfer:dt,preventDefault:()=>{prevented++;}});
  assert.equal(prevented,1); assert.equal(dt.dropEffect,'copy'); assert.ok(dropEl.classes.has('dragover'));
  await listeners.drop[0]({target:targetNode,dataTransfer:dt,preventDefault:()=>{prevented++;},stopPropagation:()=>{stopped++;}});
  assert.equal(prevented,2); assert.equal(stopped,1); assert.ok(!dropEl.classes.has('dragover'));
  await new Promise(r=>setTimeout(r,20));
  assert.equal(uploaded.length,1);
  assert.equal(vm.runInContext("state.swap.rolePath",f.context),'/up/r.png');

  // 3. Dropping outside a drop zone still prevents browser file:// navigation
  let outerPrevented=0;
  listeners.drop[0]({target:{closest:()=>null},dataTransfer:{types:['Files'],files:[{name:'x.png',type:'image/png'}]},preventDefault:()=>{outerPrevented++;},stopPropagation:()=>{}});
  assert.equal(outerPrevented,1);
});

test('Storyboard Dual-Mode cleanly separates Frame+Text cuts and RefMod Pack mode plus v0.4.5 UI controls',async()=>{
  const html=readFrontendCorpus();
  assert.ok(html.includes('<title>Tela Studio v0.5.3</title>'));
  assert.ok(html.includes('id="bShotFirstDrop"')&&html.includes('id="bShotLastDrop"'));
  assert.ok(html.includes('id="pShotFirstDrop"')&&html.includes('id="pShotLastDrop"'));
  assert.ok(html.includes('id="bShotsModeSeg"')&&html.includes('id="pShotsModeSeg"'));
  for(const smp of ['euler_ancestral','res_multistep','res_2s','dpmpp_2m','dpmpp_2m_sde','er_sde','dpmpp_3m_sde']){
    assert.ok(html.includes(`value="${smp}"`),`missing sampler option ${smp}`);
  }

  const vm=require('vm');
  const f=await fixture(); const forms=new Map();
  const makeCls=()=>({set:new Set(),toggle(c,force){const on=force===undefined?!this.set.has(c):!!force;if(on)this.set.add(c);else this.set.delete(c);return on;},add(...cs){cs.forEach(c=>this.set.add(c));},remove(...cs){cs.forEach(c=>this.set.delete(c));},contains(c){return this.set.has(c);}});
  f.context.document.getElementById=id=>{
    if(!forms.has(id)) forms.set(id,{id,value:'auto',checked:true,innerHTML:'',textContent:'',options:[],selectedOptions:[],dataset:{},classList:makeCls(),querySelector:()=>null,querySelectorAll:()=>[],appendChild(){},getAttribute:()=>''});
    return forms.get(id);
  };
  f.context.document.querySelectorAll=()=>[];
  f.context.window.addEventListener=()=>{};
  f.context.setTimeout=()=>{}; f.context.clearTimeout=()=>{};
  f.context.FormData=class{};
  f.context.fetch=async()=>({ok:true,json:async()=>({})});
  f.context.I18n=f.i18n;
  vm.runInContext(readFrontendScript(),f.context);

  // Mode 1: Start/End Frames + Text Cuts (hides per-shot & global RefMod clutter)
  vm.runInContext("appStatus={models:{available_refmods:[{name:'alice',concept:'character'}]}};setVidSubmode('shots');setShotsMode('frames');",f.context);
  vm.runInContext("applyUploadedFile('vidFirst',{path:'/up/open.png',url:'/outputs/uploads/open.png',orig_name:'open.png',media_type:'image'});",f.context);
  assert.ok(forms.get('bShotFirstDrop').innerHTML.includes('open.png'));
  assert.ok(forms.get('pShotFirstDrop').innerHTML.includes('open.png'));

  vm.runInContext("applyUploadedFile('shotFirst:1',{path:'/up/shot2.png',url:'/outputs/uploads/shot2.png',orig_name:'shot2.png',media_type:'image'});",f.context);
  assert.equal(vm.runInContext("state.video.shots[1].first_frame",f.context),'/up/shot2.png');
  assert.equal(vm.runInContext("state.video.shots[1].chain",f.context),false);
  assert.ok(forms.get('pVidShotsList').innerHTML.includes("pickFile('shotFirst:0')"));
  assert.ok(forms.get('pVidShotsList').innerHTML.includes('class="shot-mini-name"'));
  assert.ok(!forms.get('bVidShotsList').innerHTML.includes("addShotRefmod"));
  assert.ok(forms.get('bVidRefmodWrap').classList.contains('hidden'));
  assert.ok(!forms.get('bShotsTopFrames').classList.contains('hidden'));

  // Mode 2: Multi-Image Pack (RefMod) (hides per-shot frames & surfaces direct RefMod workflow)
  vm.runInContext("setShotsMode('refmod');addShotRefmod(0,'alice');setShotRefmodStrength(0,0,0.8);",f.context);
  assert.equal(vm.runInContext("state.video.shots[0].refmod[0]",f.context),'alice:0.8');
  assert.ok(forms.get('bVidShotsList').innerHTML.includes("pickFile('shotRefmod:0')"));
  assert.ok(forms.get('bVidShotsList').innerHTML.includes("addShotRefmod(0,this.value)"));
  assert.ok(!forms.get('bVidShotsList').innerHTML.includes("pickFile('shotFirst:0')"));
  assert.ok(forms.get('bShotsTopFrames').classList.contains('hidden'));
  assert.ok(!forms.get('bVidRefmodWrap').classList.contains('hidden'));

  // Ensure fixed renderRefmodLists() runs without ReferenceError and renders pills
  vm.runInContext("state.video.refmods=[{name:'alice',strength:1.0,copies:1}];renderRefmodLists('video');",f.context);
  assert.ok(forms.get('bvRefmodList').innerHTML.includes('alice'));

  // Verify openRefmodModal target shot attachment tracking
  vm.runInContext("openRefmodModal('video',{shotIdx:1,prefillRefs:[{path:'/up/a.png',url:'/up/a.png',name:'a.png',media_type:'image'}]});",f.context);
  assert.equal(vm.runInContext("pendingShotRefmodAttach.shotIdx",f.context),1);
  assert.equal(vm.runInContext("refmodDraftRefs.length",f.context),1);
  assert.ok(!forms.get('rmAutoTargetNote').classList.contains('hidden'));

  assert.ok(html.indexOf('.drop.shot-mini-drop') > html.indexOf('.drop.filled'));
});

test('v0.4.5 multi-ref drag-reorder, Pika follow-shot-1 preservation, RefMod management, and Model Manager sorting',async()=>{
  const f=await fixture(); const forms=new Map();
  const makeCls=()=>({set:new Set(),toggle(c,force){const on=force===undefined?!this.set.has(c):!!force;if(on)this.set.add(c);else this.set.delete(c);return on;},add(...cs){cs.forEach(c=>this.set.add(c));},remove(...cs){cs.forEach(c=>this.set.delete(c));},contains(c){return this.set.has(c);}});
  const getEl=id=>{
    if(!forms.has(id)) forms.set(id,{id,value:'auto',checked:true,open:false,innerHTML:'',textContent:'',options:[],selectedOptions:[],dataset:{},classList:makeCls(),listeners:{},addEventListener(n,fn){(this.listeners[n]=this.listeners[n]||[]).push(fn);},querySelector:()=>null,querySelectorAll:()=>[],appendChild(){},getAttribute:()=>''});
    return forms.get(id);
  };
  f.context.document.getElementById=getEl;
  f.context.document.querySelectorAll=()=>[];
  f.context.window.addEventListener=()=>{};
  f.context.setTimeout=()=>{}; f.context.clearTimeout=()=>{};
  f.context.confirm=()=>true;
  f.context.FormData=class{};
  const calls=[];
  f.context.fetch=async(url,opts)=>{calls.push({url,method:opts?.method||'GET'});return {ok:true,json:async()=>({ok:true,models:{available_refmods:[]},env:{doctor:{}}})};};
  f.context.I18n=f.i18n;
  vm.runInContext(readFrontendScript(),f.context);

  // 1. Multi-ref mouse drag-to-reorder + <Picture N> renumbering across all 4 lists
  vm.runInContext(`
    state.image.refs=[{path:'/a.png',url:'/a.png',name:'first.png'},{path:'/b.png',url:'/b.png',name:'second.png'},{path:'/c.png',url:'/c.png',name:'third.png'}];
    renderImgRefList();
    reorderRefList('imgRef', 2, 0);
    state.video.multiItems=[{path:'/v1.png',url:'/v1.png',name:'p1.png',media_type:'image'},{path:'/v2.png',url:'/v2.png',name:'p2.png',media_type:'image'}];
    renderVidMultiList();
    reorderRefList('vidMulti', 0, 1);
    state.swap.extraRefs=[{path:'/s1.png',url:'/s1.png',name:'s1.png'},{path:'/s2.png',url:'/s2.png',name:'s2.png'}];
    renderSwapExtraList();
    reorderRefList('swapExtra', 1, 0);
    refmodDraftRefs=[{path:'/r1.png',url:'/r1.png',name:'r1.png',media_type:'image'},{path:'/r2.png',url:'/r2.png',name:'r2.png',media_type:'image'}];
    renderRefmodDraftList();
    reorderRefList('refmodDraft', 0, 1);
  `,f.context);
  assert.equal(vm.runInContext("state.image.refs.map(x=>x.name).join(',')",f.context),'third.png,first.png,second.png');
  assert.equal(vm.runInContext("state.video.multiItems.map(x=>x.name).join(',')",f.context),'p2.png,p1.png');
  assert.equal(vm.runInContext("state.swap.extraRefs.map(x=>x.name).join(',')",f.context),'s2.png,s1.png');
  assert.equal(vm.runInContext("refmodDraftRefs.map(x=>x.name).join(',')",f.context),'r2.png,r1.png');
  assert.ok(forms.get('bImgRefList').innerHTML.includes('draggable="true" data-ref-group="imgRef"'));
  assert.ok(forms.get('bImgRefList').innerHTML.includes('Picture 1'));

  // 2. Bug 1: Pika role mapping across fl2va <-> ref2va + shots_follow_first payload
  vm.runInContext(`
    appStatus={models:{available_loras:[
      {filename:'pika_fl2va.safetensors',role:'fl2va',size_gb:0.2},
      {filename:'pika_ref2va.safetensors',role:'ref2va',size_gb:0.2}
    ],available_dit:[],available_text_encoders:[],available_image_vaes:[],available_dwd_adapters:[],available_refmods:[]}};
    task='video'; mode='pro';
    state.video.submode='fl2va';
    state.video.lora='pika_fl2va.safetensors';
    setVidSubmode('shots');
    setShotsMode('refmod');
  `,f.context);
  assert.equal(vm.runInContext("inferVideoTargetRoleJs()",f.context),'ref2va');
  assert.equal(vm.runInContext("_findSameFamilyLoraForRole('pika_fl2va.safetensors','ref2va')",f.context),'pika_ref2va.safetensors');
  assert.equal(vm.runInContext("buildTaskPayload(true).shots_follow_first",f.context),true);
  vm.runInContext("syncShotsFollowFirst(false);",f.context);
  assert.equal(vm.runInContext("buildTaskPayload(true).shots_follow_first",f.context),false);

  // 3. Bug 2: string sh.refmod normalization + DELETE /api/refmods/{name}
  vm.runInContext("state.video.shots=[{prompt:'test',seconds:5,refmod:'hero:0.7, side:0.5'}]; setShotRefmodStrength(0,1,0.9); removeShotRefmod(0,0);",f.context);
  assert.equal(vm.runInContext("state.video.shots[0].refmod.join(',')",f.context),'side:0.9');
  await vm.runInContext("deleteRefmodByName('hero')",f.context);
  assert.ok(calls.some(c=>c.url==='/api/refmods/hero'&&c.method==='DELETE'));

  // 4. Issue #14: Model Manager highlights missing required bundle items at top & opens details fold
  vm.runInContext(`
    appStatus={env:{ram_total_gb:64,ram_avail_gb:40,commit_total_gb:80,commit_avail_gb:50,ffmpeg_ok:true,cublas_ok:true,
      doctor:{gpu_cc:89,is_blackwell:false,cc_supported:true,vram_total_gb:24,tela_version:'0.5.18',tela_caps:{text_nvfp4_ampere:true,best_version:'0.5.18'}}},
      models:{catalog:[
        {id:'optional_lora',name:'Optional',category:'loras',filename:'opt.safetensors',size_gb:0.2,installed:false,badge:'opt'},
        {id:'video_vae_int8',name:'Video VAE',category:'vae',filename:'vvae.safetensors',size_gb:1.2,installed:false,badge:'core'}
      ],available_dit:[],available_text_encoders:[]}};
    mgrPkgs=new Set(['video']);
    renderModelManager();
  `,f.context);
  assert.equal(forms.get('mgrDetailsFold').open,true);
  const catHtml=forms.get('mgrCatalogList').innerHTML;
  assert.ok(catHtml.includes('cat-row cat-req'));
  assert.ok(catHtml.indexOf('Video VAE')<catHtml.indexOf('Optional'));
});

test('multi-item queue refreshes gallery on every intermediate completion and handles trailing failure cleanly',async()=>{
  const f=await fixture(); const forms=new Map();
  const makeCls=()=>({set:new Set(),toggle(c,force){const on=force===undefined?!this.set.has(c):!!force;if(on)this.set.add(c);else this.set.delete(c);return on;},add(...cs){cs.forEach(c=>this.set.add(c));},remove(...cs){cs.forEach(c=>this.set.delete(c));},contains(c){return this.set.has(c);}});
  const getEl=id=>{
    if(!forms.has(id)) forms.set(id,{id,value:'auto',checked:true,open:false,src:'',href:'',innerHTML:'',textContent:'',options:[],selectedOptions:[],dataset:{},classList:makeCls(),addEventListener(){},querySelector:()=>null,querySelectorAll:()=>[],appendChild(){},getAttribute:()=>''});
    return forms.get(id);
  };
  f.context.document.getElementById=getEl;
  f.context.document.querySelectorAll=()=>[];
  f.context.window.addEventListener=()=>{};
  f.context.setTimeout=()=>{}; f.context.clearTimeout=()=>{};
  f.context.setInterval=()=>1; f.context.clearInterval=()=>{};
  let galleryCalls=0;
  let mockGallery=[];
  const sseCtor=function(){ this.close=()=>{}; };
  f.context.EventSource=sseCtor;
  f.context.fetch=async(url)=>{
    if(url==='/api/gallery'){
      galleryCalls++;
      return {ok:true,json:async()=>({items:mockGallery})};
    }
    if(url==='/api/queue/pause'){
      return {ok:true,json:async()=>({ok:true,paused:false,queue:{paused:false,active:{id:'q2',title:'Item 2'},pending:[],pending_count:1,total_queued:2,completion_seq:1}})};
    }
    return {ok:true,json:async()=>({ok:true})};
  };
  f.context.I18n=f.i18n;
  vm.runInContext(readFrontendScript(),f.context);

  // Boot at completion_seq=0 on video tab, then Item 1 finishes while Item 2 is ALREADY active
  vm.runInContext("task='video'; lastSeenCompletionSeq=0;",f.context);
  mockGallery=[{kind:'video',name:'shot1.mp4',rel:'shot1.mp4',url:'/outputs/videos/shot1.mp4',orientation:'landscape',meta:{size:'1312x736',seconds:5},size_mb:4.2}];
  await vm.runInContext(`syncGalleryForCompletedTask({
    active:{id:'q2',title:'Shot 2'},
    pending_count:0,
    total_queued:1,
    completion_seq:1,
    last_completed:{id:'q1',kind:'video',status:'done',output_name:'shot1.mp4',output_rel:'shot1.mp4',result_url:'/outputs/videos/shot1.mp4',result:{kind:'video',name:'shot1.mp4',rel:'shot1.mp4',url:'/outputs/videos/shot1.mp4'}}
  })`,f.context);

  assert.equal(galleryCalls,1);
  assert.ok(forms.get('galRow').innerHTML.includes('shot1.mp4'));
  assert.equal(vm.runInContext("activeStageItem && activeStageItem.name",f.context),'shot1.mp4');

  // If Item 2 later fails (with Item 1 still in gallery), gallery renders failure toast once and keeps Item 1 visible
  mockGallery=[{kind:'video',name:'shot1.mp4',rel:'shot1.mp4',url:'/outputs/videos/shot1.mp4',orientation:'landscape',meta:{size:'1312x736',seconds:5},size_mb:4.2}];
  await vm.runInContext(`syncGalleryForCompletedTask({
    active:{id:'q3',title:'Shot 3'},
    pending_count:0,
    total_queued:1,
    completion_seq:2,
    last_completed:{id:'q2',kind:'video',title:'Shot 2',status:'failed',error:'OOM'}
  })`,f.context);
  assert.equal(galleryCalls,2);
  assert.ok(forms.get('toast').textContent.includes('OOM'));

  // Resuming a paused queue restarts watcher when sseSource is null
  vm.runInContext("sseSource=null; queueSnap={paused:true,pending_count:1};",f.context);
  await vm.runInContext("toggleQueuePause()",f.context);
  assert.ok(vm.runInContext("Boolean(sseSource)",f.context));
});

test('v0.4.7 upscale workspace, res_2s, RAM budget UI, object-fit:contain refs, and submode payload isolation',async()=>{
  const html=readFrontendCorpus();
  for(const tok of [
    'id="tab-upscale"','id="b-upscale"','id="p-upscale"','id="st-upscale"',
    'id="cfgRamBudgetMode"','id="cfgRamCustomGb"','id="cfgSpillDir"',
    'value="4:3"','value="res_2s"',
  ]){
    assert.ok(html.includes(tok),`missing HTML control ${tok}`);
  }
  assert.match(html,/\.ref-chip img\s*\{[^}]*object-fit:\s*contain/);
  assert.match(html,/\.drop\.shot-mini-drop img\s*\{[^}]*object-fit:\s*contain/);
  assert.match(html,/\.td-thumb\s*\{[^}]*object-fit:\s*contain/);

  const vm=require('vm');
  const f=await fixture(); const forms=new Map();
  const makeCls=()=>({set:new Set(),toggle(c,force){const on=force===undefined?!this.set.has(c):!!force;if(on)this.set.add(c);else this.set.delete(c);return on;},add(...cs){cs.forEach(c=>this.set.add(c));},remove(...cs){cs.forEach(c=>this.set.delete(c));},contains(c){return this.set.has(c);}});
  f.context.document.getElementById=id=>{
    if(!forms.has(id)) forms.set(id,{id,value:'auto',checked:true,open:false,innerHTML:'',textContent:'',options:[],selectedOptions:[],dataset:{},classList:makeCls(),querySelector:()=>null,querySelectorAll:()=>[],appendChild(){},getAttribute:()=>''});
    return forms.get(id);
  };
  f.context.document.querySelectorAll=()=>[];
  f.context.window.addEventListener=()=>{};
  f.context.setTimeout=()=>{}; f.context.clearTimeout=()=>{};
  f.context.FormData=class{};
  f.context.fetch=async()=>({ok:true,json:async()=>({})});
  f.context.I18n=f.i18n;
  vm.runInContext(readFrontendScript(),f.context);

  // Submode isolation: leaving inpaint to standard must strip mask_path
  vm.runInContext("task='video';mode='pro';setVidSubmode('inpaint');state.video.maskPath='/tmp/m.png';setVidSubmode('standard');",f.context);
  const stdPay=JSON.parse(vm.runInContext('JSON.stringify(buildTaskPayload(true))',f.context));
  assert.equal(stdPay.video_submode,'standard');
  assert.equal(stdPay.mask_path,'');

  // Shot mode isolation: 'frames' strips per-shot refmod; 'refmod' strips per-shot frames
  vm.runInContext(`
    setVidSubmode('shots');
    state.video.shots=[{prompt:'a',seconds:5,chain:true,first_frame:'/f1.png',last_frame:'/l1.png',refmod:['alice:0.8']}];
    setShotsMode('frames');
  `,f.context);
  const framesPay=JSON.parse(vm.runInContext('JSON.stringify(buildTaskPayload(true))',f.context));
  assert.equal(framesPay.shots[0].first_frame,'/f1.png');
  assert.equal(framesPay.shots[0].refmod,undefined);
  assert.deepEqual(framesPay.refmods,[]);

  vm.runInContext("setShotsMode('refmod');",f.context);
  const rmPay=JSON.parse(vm.runInContext('JSON.stringify(buildTaskPayload(true))',f.context));
  assert.equal(rmPay.shots[0].first_frame,undefined);
  assert.deepEqual(rmPay.shots[0].refmod,['alice:0.8']);

  // Upscale task payload stays structured across languages
  vm.runInContext("task='upscale';state.upscale.inputPath='/outputs/videos/demo.mp4';state.upscale.upscaler='seedvr2-3b';state.upscale.scale=4;",f.context);
  f.i18n.setLanguage('zh-CN'); const upZh=vm.runInContext('JSON.stringify(buildTaskPayload(true))',f.context);
  f.i18n.setLanguage('en'); const upEn=vm.runInContext('JSON.stringify(buildTaskPayload(true))',f.context);
  assert.equal(upEn,upZh);
  const upObj=JSON.parse(upEn);
  assert.equal(upObj.input_path,'/outputs/videos/demo.mp4');
  assert.equal(upObj.upscaler,'seedvr2-3b');
  assert.equal(upObj.scale,4);

  // Pro pipeline SelfLift (#pv-5, #ps-4) & pixel upscaler (#pv-6, #ps-5, #pi-4) + beginner SelfLift parity
  for(const tok of [
    'id="pv-5"','id="pv-6"','id="ps-4"','id="ps-5"','id="pi-4"',
    'id="bVidLatentUpscaler"','id="bSwapLatentUpscaler"','id="pvChainBanner"','id="psChainBanner"',
    'id="pvUpToggle"','id="psUpToggle"','id="piUpToggle"'
  ]){
    assert.ok(html.includes(tok),`missing pipeline upscaler control ${tok}`);
  }
  vm.runInContext("task='video';mode='beginner';syncLatentUpscale('video','latentUpscaler','lms_v01');",f.context);
  const bLuPay=JSON.parse(vm.runInContext('JSON.stringify(buildTaskPayload(true))',f.context));
  assert.equal(bLuPay.latent_upscaler,'lms_v01');
  assert.equal(bLuPay.controlnet,'off');
  assert.deepEqual(bLuPay.dials,[]);

  vm.runInContext("syncLatentUpscale('video','latentUpscaler','off');state.video.lastLatentUpscaler='';task='video';mode='pro';setLatentUpscaleEnabled('video',true);toggleChainedUpscale('video',true);syncChainedUpscale('video','detail',0.85);syncChainedUpscale('video','interval',12);",f.context);
  const vUpPay=JSON.parse(vm.runInContext('JSON.stringify(buildTaskPayload(true))',f.context));
  assert.equal(vUpPay.latent_upscaler,'3d_conv_v1');
  assert.equal(vUpPay.upscaler,'relayvsr');
  assert.equal(vUpPay.upscaler_detail,0.85);
  assert.equal(vUpPay.upscaler_interval,12);
  vm.runInContext("toggleChainedUpscale('video',false);setLatentUpscaleEnabled('video',false);",f.context);
  const vOffPay=JSON.parse(vm.runInContext('JSON.stringify(buildTaskPayload(true))',f.context));
  assert.equal(vOffPay.upscaler,'off');
  assert.equal(vOffPay.latent_upscaler,'off');

  vm.runInContext("task='swap';toggleChainedUpscale('swap',true);syncChainedUpscale('swap','upscaler','seedvr2-7b');syncChainedUpscale('swap','colorFix','wavelet');syncChainedUpscale('swap','tile',768);",f.context);
  const sUpPay=JSON.parse(vm.runInContext('JSON.stringify(buildTaskPayload(true))',f.context));
  assert.equal(sUpPay.upscaler,'seedvr2-7b');
  assert.equal(sUpPay.upscaler_color_fix,'wavelet');
  assert.equal(sUpPay.upscaler_tile,768);

  // SelfLift LMS auto-pick when only LMS is installed + bound-file hint + targeted field highlight
  vm.runInContext(`
    appStatus = {
      models: {
        available_latent_upscalers: [
          { filename: 'h3_upscaler_lms_v0.1_fp32.safetensors', size_gb: 1.29, precision: 'fp32', variant: 'lms_v01' }
        ]
      }
    };
    state.video.latentUpscaler = 'off';
    state.video.lastLatentUpscaler = '';
    setLatentUpscaleEnabled('video', true);
    applyFieldHighlights([{ id: 'latent_upscaler_ckpt_missing', severity: 'error' }]);
  `,f.context);
  assert.equal(vm.runInContext('state.video.latentUpscaler',f.context),'lms_v01');
  assert.ok(forms.get('pvLuBindHint')?.innerHTML.includes('h3_upscaler_lms_v0.1_fp32.safetensors'));
  assert.equal(forms.get('pvLatentUpscaler')?.classList.contains('field-err'),true);
  assert.equal(forms.get('pvLuS1')?.classList.contains('field-err'),false);
  assert.equal(forms.get('pvLuS2')?.classList.contains('field-err'),false);
});

test('v0.4.11 log auto-scroll, scheduler presets, multi-LoRA, storyboard split, and custom recipe fidelity',async()=>{
  const vm=require('vm');
  const f=await fixture();
  const forms=new Map();
  const makeCls=(init=[])=>({
    set:new Set(init),
    toggle(c,force){const on=force===undefined?!this.set.has(c):!!force;if(on)this.set.add(c);else this.set.delete(c);return on;},
    add(...cs){cs.forEach(c=>this.set.add(c));},
    remove(...cs){cs.forEach(c=>this.set.delete(c));},
    contains(c){return this.set.has(c);}
  });
  const getEl=id=>{
    if(!forms.has(id)){
      const listeners={};
      forms.set(id,{
        id,
        value:id==='pvLora2'?'':'auto',
        checked:false,
        innerHTML:'',
        _text:'',
        get textContent(){return this._text;},
        set textContent(v){this._text=String(v??'');if(!this._text)this.childNodes=[];},
        options:[],
        selectedOptions:[],
        dataset:{},
        style:{},
        scrollTop:0,
        scrollHeight:0,
        clientHeight:0,
        childNodes:[],
        classList:makeCls(id==='logPanel'||id==='btnScrollLogBottom'?['hidden']:[]),
        _listeners:listeners,
        addEventListener(ev,fn){(listeners[ev]=listeners[ev]||[]).push(fn);},
        closest:()=>null,
        scrollIntoView:()=>{},
        querySelector:()=>null,
        querySelectorAll:()=>[],
        appendChild(c){this.childNodes.push(c);return c;},
        removeChild(c){const i=this.childNodes.indexOf(c);if(i>=0)this.childNodes.splice(i,1);return c;},
        getAttribute:()=>'',
        focus(){}
      });
    }
    return forms.get(id);
  };
  f.context.document.getElementById=getEl;
  f.context.document.createElement=()=>({className:'',textContent:'',style:{},classList:makeCls(),select(){},remove(){}});
  f.context.document.createDocumentFragment=undefined;
  f.context.document.querySelector=()=>({after(){},classList:makeCls(),dataset:{}});
  f.context.document.querySelectorAll=()=>[];
  f.context.window.addEventListener=()=>{};
  let rafQ=[];
  const flushRaf=()=>{while(rafQ.length){const fn=rafQ.shift();fn();}};
  f.context.requestAnimationFrame=fn=>{rafQ.push(fn);return rafQ.length;};
  f.context.cancelAnimationFrame=()=>{rafQ=[];};
  f.context.setTimeout=()=>1;
  f.context.clearTimeout=()=>{};

  const script=readFrontendScript();
  f.context.I18n=f.i18n;
  vm.runInContext(script,f.context);

  // 1. Log auto-scroll: reveal -> bottom lock -> user scroll up -> jump to bottom -> openLastTaskLog ordering -> 2000 cap
  const termBox=getEl('termBox');
  const logPanel=getEl('logPanel');
  const btnScroll=getEl('btnScrollLogBottom');
  termBox.clientHeight=200;
  termBox.scrollHeight=1000;
  termBox.scrollTop=0;

  vm.runInContext('toggleLogBox()',f.context);
  flushRaf();
  assert.equal(logPanel.classList.contains('hidden'),false);
  assert.equal(termBox.scrollTop,1000);
  assert.equal(btnScroll.classList.contains('hidden'),true);

  // Simulate user scrolling up well away from bottom (> 36px clears programmatic scroll guard)
  termBox.scrollTop=100;
  for(const fn of (termBox._listeners.scroll||[])) fn();
  assert.equal(vm.runInContext('logAutoScroll',f.context),false);
  assert.equal(btnScroll.classList.contains('hidden'),false);

  vm.runInContext('jumpLogToBottom()',f.context);
  flushRaf();
  assert.equal(vm.runInContext('logAutoScroll',f.context),true);
  assert.equal(termBox.scrollTop,1000);
  assert.equal(btnScroll.classList.contains('hidden'),true);

  // Verify openLastTaskLog unhides logPanel BEFORE renderAllTermLines & caps at MAX_TERM_LINES=2000
  logPanel.classList.add('hidden');
  termBox.scrollTop=0;
  vm.runInContext(`
    const _origRenderAll = renderAllTermLines;
    renderAllTermLines = function(lines) {
      globalThis.__panelVisibleDuringRender = !document.getElementById('logPanel').classList.contains('hidden');
      return _origRenderAll(lines);
    };
    apiJson = async (url) => {
      if (url === '/api/logs/full') return { lines: ['line 1', 'line 2'] };
      if (url === '/api/task') return { running: false, title: 'T', elapsed_text: '1.2s' };
      return { ok: true };
    };
  `,f.context);
  await vm.runInContext('openLastTaskLog()',f.context);
  flushRaf();
  assert.equal(f.context.__panelVisibleDuringRender,true);
  assert.equal(termBox.scrollTop,1000);

  const manyLines=Array.from({length:2500},(_,i)=>`row_${i}`);
  f.context.__manyLines=manyLines;
  vm.runInContext('renderAllTermLines(__manyLines)',f.context);
  assert.equal(vm.runInContext('taskLogRawLines.length',f.context),2000);
  assert.equal(termBox.childNodes.length,2000);
  assert.equal(vm.runInContext('taskLogRawLines[0]',f.context),'row_500');

  // 2. Scheduler presets produce 21 strictly decreasing knots in [0, 1]
  for(const preset of ['linear','simple','sgm_uniform','karras','beta']){
    const csv=vm.runInContext(`computeSchedulerKnots('${preset}', 20, '3.0')`,f.context);
    const nums=csv.split(',').map(Number);
    assert.equal(nums.length,21,preset);
    assert.equal(nums[0],1,preset);
    assert.equal(nums[nums.length-1],0,preset);
    for(let i=1;i<nums.length;i++) assert.ok(nums[i]<nums[i-1],`${preset} step ${i}`);
  }

  // 3. Multi-LoRA (#23) & Storyboard split export (#13) payload serialization
  vm.runInContext(`
    mode='pro'; task='video';
    state.video.extraLoras=[];
    addExtraLora('video', { file: 'styleA.safetensors', strength: 0.65, mode: 'branch' });
    addExtraLora('video', { file: 'styleB.safetensors', strength: 0.45, mode: 'auto' });
    setVidSubmode('shots');
    syncShotsSplitExport(true);
  `,f.context);
  const vPay=JSON.parse(vm.runInContext('JSON.stringify(buildTaskPayload(true))',f.context));
  assert.deepEqual(vPay.extra_loras,[
    {file:'styleA.safetensors',strength:0.65,mode:'branch'},
    {file:'styleB.safetensors',strength:0.45,mode:'auto'}
  ]);
  assert.equal(vPay.shots_split_export,true);

  // 4. Custom recipe fidelity (#26)
  getEl('pvCkpt').options=[{value:'auto'},{value:'custom_dit.safetensors'}];
  getEl('pvScheduler').options=[{value:''},{value:'karras'},{value:'custom'}];
  getEl('pvDitQuant').options=[{value:'auto'},{value:'int8'}];
  getEl('pvAttnQuant').options=[{value:'auto'},{value:'fp8'}];
  getEl('pvLoraMode').options=[{value:'auto'},{value:'branch'}];
  getEl('pvLora').options=[{value:'none'},{value:'auto'}];
  vm.runInContext(`
    recipes.push({
      id: 'user_custom_0411',
      name: 'My Custom 0411',
      builtin: false,
      params: {
        expert_override: true,
        checkpoint: 'custom_dit.safetensors',
        dit_quant: 'int8',
        attn_quant: 'fp8',
        lora: 'none',
        lora_mode: 'branch',
        extra_loras: [{ file: 'styleA.safetensors', strength: 0.6, mode: 'branch' }],
        steps: 14,
        scheduler_preset: 'karras',
        knots: '1,0.5,0'
      }
    });
    applyRecipe('user_custom_0411', { preserveCanvas: true });
  `,f.context);
  assert.equal(vm.runInContext('expertOverride',f.context),true);
  assert.equal(getEl('pvCkpt').value,'custom_dit.safetensors');
  assert.equal(getEl('pvSteps').value,14);
  assert.equal(getEl('pvScheduler').value,'karras');
  assert.equal(getEl('pvDitQuant').value,'int8');
  assert.equal(vm.runInContext('state.video.extraLoras.length',f.context),1);
  assert.equal(vm.runInContext('state.video.extraLoras[0].file',f.context),'styleA.safetensors');
});

test('PR #31-#33 audit, extra model dirs, storage dedup, and custom resolution UI/JS flows',async()=>{
  const html=read('studio/static/index.html');
  for(const id of ['mgrExtraDirsList','cfgExtraDirsList','cfgDedupStatus','bSwapCustomSizeRow','pSwapCustomSizeRow','bVidCustomSizeRow','pVidCustomSizeRow','bImgCustomSizeRow','pImgCustomSizeRow']){
    assert.ok(html.includes(`id="${id}"`),`missing ${id}`);
  }

  const vm=require('vm');
  const f=await fixture(); const forms=new Map(); const fetches=[]; let galleryLoaded=0;
  const makeCls=()=>{const set=new Set();return{set,toggle(c,force){const on=force===undefined?!set.has(c):!!force;if(on)set.add(c);else set.delete(c);return on;},add(...cs){cs.forEach(c=>set.add(c));},remove(...cs){cs.forEach(c=>set.delete(c));},contains(c){return set.has(c);}};};
  const makeEl=id=>({id,value:'auto',checked:true,open:false,innerHTML:'',textContent:'',children:[],options:[],selectedOptions:[],dataset:{},style:{},classList:makeCls(),
    querySelector(sel){if(sel==='span') return (this._span=this._span||{textContent:'',classList:makeCls()}); if(sel==='button') return (this._btn=this._btn||{classList:makeCls()}); if(sel==='#xrayOrigRange') return getEl('xrayOrigRange'); if(sel==='#xrayOutRange') return getEl('xrayOutRange'); if(sel==='#vidXrayOrig') return getEl('vidXrayOrig'); if(sel==='#vidXrayOut') return getEl('vidXrayOut'); return null;},
    querySelectorAll:()=>[],closest:sel=>(sel==='#sw-xray-box'?getEl('sw-xray-box'):null),appendChild(){},addEventListener(){},pause(){},getAttribute:()=>'',getBoundingClientRect:()=>({left:0,width:100,bottom:200})});
  const getEl=id=>{if(!forms.has(id)) forms.set(id,makeEl(id)); return forms.get(id);};
  f.context.document.getElementById=getEl;
  f.context.document.querySelectorAll=()=>[];
  f.context.document.querySelector=()=>({after(){}});
  f.context.window.addEventListener=()=>{};
  f.context.setTimeout=()=>{}; f.context.clearTimeout=()=>{};
  f.context.confirm=()=>true;
  f.context.FormData=class{};
  f.context.EventSource=class{close(){}};
  f.context.fetch=async(url,opts)=>{
    fetches.push({url,method:opts?.method||'GET',body:opts?.body?JSON.parse(opts.body):null});
    if(url==='/api/status') return{ok:true,json:async()=>({ok:true,config:{models_dir:'D:\\M',extra_models_dirs:['E:\\Extra\\models']},models:{extra_roots_summary:[{path:'E:\\Extra\\models',exists:true,installed_count:3,checkpoint_count:1}]},env:{doctor:{}}})};
    if(url==='/api/scan-model-directory') return{ok:true,json:async()=>({ok:true,models_dir:'E:\\Scan',installed_count:2,checkpoint_count:1})};
    if(url.startsWith('/api/storage/duplicates')) return{ok:true,json:async()=>({ok:true,uploads_duplicates:2,uploads_reclaim_bytes:1048576,outputs_duplicates:1,outputs_reclaim_bytes:2097152,total_duplicates:3,total_reclaim_bytes:3145728})};
    if(url==='/api/storage/deduplicate') return{ok:true,json:async()=>({ok:true,deleted_count:1,freed_bytes:2097152,skipped_active:1})};
    return{ok:true,json:async()=>({ok:true})};
  };
  f.context.I18n=f.i18n;
  vm.runInContext(readFrontendScript(),f.context);
  f.context.loadGallery=()=>{galleryLoaded++;};

  // 1. PR #31: separate FFmpeg calibrate vs force update, and read-only scan
  await vm.runInContext("configureFfmpeg(false);configureFfmpeg(true);",f.context);
  assert.ok(fetches.some(c=>c.url==='/api/fix-ffmpeg'&&c.method==='POST'));
  assert.ok(fetches.some(c=>c.url==='/api/fix-ffmpeg?force=true'&&c.method==='POST'));
  getEl('mgrDirInput').value='E:\\Scan';
  await vm.runInContext("scanModelDirectory()",f.context);
  assert.ok(fetches.some(c=>c.url==='/api/scan-model-directory'));
  assert.ok(getEl('mgrDirectoryScanResult').textContent.includes('2'));

  // 2. PR #32: readiness UI, null download guard, and readinessKey tracks extra_loras
  vm.runInContext("appStatus={config:{models_dir:'D:\\\\M',extra_models_dirs:['E:\\\\Extra\\\\models']},models:{extra_roots_summary:[{path:'E:\\\\Extra\\\\models',exists:true,installed_count:3,checkpoint_count:1}]},env:{doctor:{}}};",f.context);
  vm.runInContext("renderModelReadiness({ready:false,reasons:['Missing ckpt']})",f.context);
  assert.equal(getEl('bCta').disabled,true);
  assert.ok(getEl('bModelReadiness').classList.contains('is-blocked'));
  vm.runInContext("mode='pro';task='video';state.video.extraLoras=[];schedulePreview(true);const k1=readinessKey;state.video.extraLoras=[{file:'a.safetensors',strength:0.5,mode:'auto'}];schedulePreview(true);const k2=readinessKey;globalThis._kDiff=(k1!==k2);",f.context);
  assert.equal(f.context._kDiff,true);
  vm.runInContext("renderDownloadSummary(null)",f.context);

  // 3. PR #33: X-ray toggle & curtain bottom 54px control strip guard
  vm.runInContext("setSwapStage('xray')",f.context);
  assert.ok(getEl('swm-xray').classList.contains('active'));
  getEl('curtTop').style.clipPath='inset(0 0 0 50%)';
  vm.runInContext("dragCurt({clientX:80,clientY:180})",f.context); // box.bottom(200)-180 = 20 < 54
  assert.equal(getEl('curtTop').style.clipPath,'inset(0 0 0 50%)');
  vm.runInContext("dragCurt({clientX:80,clientY:100})",f.context);
  assert.equal(getEl('curtTop').style.clipPath,'inset(0 0 0 80%)');

  // 4. Issue #34: extra model dirs UI render, add, remove
  vm.runInContext("renderExtraModelDirs()",f.context);
  assert.ok(getEl('mgrExtraDirsList').innerHTML.includes('E:\\Extra\\models'));
  getEl('mgrExtraDirInput').value='F:\\MoreModels';
  await vm.runInContext("addExtraModelDir('mgrExtraDirInput')",f.context);
  const saveAdd=fetches.find(c=>c.url==='/api/settings'&&c.body?.extra_models_dirs?.length===2);
  assert.ok(saveAdd);
  await vm.runInContext("removeExtraModelDir(0)",f.context);
  const saveRm=fetches.find(c=>c.url==='/api/settings'&&c.body?.extra_models_dirs?.length===0);
  assert.ok(saveRm);

  // 5. Issue #30: scan & cleanup storage duplicates
  await vm.runInContext("scanStorageDuplicates()",f.context);
  assert.ok(getEl('cfgDedupStatus').textContent.includes('3.00 MB'));
  await vm.runInContext("runStorageDedup('outputs')",f.context);
  assert.ok(getEl('cfgDedupStatus').textContent.includes('2.00 MB'));
  assert.equal(galleryLoaded,1);

  // 6. Custom Resolution: align32, flip, preserve against media probe, payload, fix patch, meta restore
  vm.runInContext("task='video';syncVidField('aspect','custom');syncCustomSize('video','w',1920,{align:true});syncCustomSize('video','h',1080,{align:true});",f.context);
  assert.equal(vm.runInContext("getActiveCanvasSize('video')",f.context),'1920x1088');
  assert.equal(vm.runInContext("_calcUpscaledSizeLabel('video').outSize",f.context),'1920x1088');
  vm.runInContext("state.video.upscaler='relayvsr';",f.context);
  assert.equal(vm.runInContext("_calcUpscaledSizeLabel('video').outSize",f.context),'3840x2176');
  vm.runInContext("state.video.upscaler='off';flipCustomSize('video');",f.context);
  assert.equal(vm.runInContext("getActiveCanvasSize('video')",f.context),'1088x1920');
  vm.runInContext("applySuggestedMediaAspect('video',{probed:true,width:720,height:1280,suggested_aspect:'9:16'})",f.context);
  assert.equal(vm.runInContext("state.video.aspect",f.context),'custom');
  const vCustomPay=JSON.parse(vm.runInContext("JSON.stringify(buildTaskPayload(true))",f.context));
  assert.equal(vCustomPay.aspect,'custom');
  assert.equal(vCustomPay.size,'1088x1920');

  vm.runInContext("task='image';syncImgField('aspect','custom');syncCustomSize('image','w',4100,{align:true});syncCustomSize('image','h',3000,{align:true});",f.context);
  const iCustomPay=JSON.parse(vm.runInContext("JSON.stringify(buildTaskPayload(true))",f.context));
  assert.equal(iCustomPay.size,'4096x3008');
  await vm.runInContext("applyFixPatch({aspect:'9:16'})",f.context);
  assert.equal(vm.runInContext("state.image.aspect",f.context),'9:16');

  vm.runInContext("applyMetaParamsToWorkspace('swap',{aspect:'custom',size:'1024x576',guide_video:'/v.mp4',role_image:'/r.png'})",f.context);
  assert.equal(vm.runInContext("state.swap.aspect",f.context),'custom');
  assert.equal(vm.runInContext("getActiveCanvasSize('swap')",f.context),'1024x576');
  vm.runInContext("task='swap';",f.context);
  const sCustomPay=JSON.parse(vm.runInContext("JSON.stringify(buildTaskPayload(true))",f.context));
  assert.equal(sCustomPay.size,'1024x576');
});

test('Phase 2 UI layout framework, hwbar, log auto-collapse, watch-prompt, cut-detect, prompt guide modal, and color match',async()=>{
  const i18nCss=read('studio/static/i18n.css');
  const html=read('studio/static/index.html');
  const corpus=readFrontendCorpus();

  // CSS & HTML structure contracts (Plan 1A, A1, A2, B1, B2 + Right-Docked HW Monitor, Centered Tabs, Scroll-Free Rail, Active Header)
  assert.doesNotMatch(i18nCss,/@media \(max-width: 1200px\)\s*\{\s*html\[lang="en"\] \.topbar/);
  assert.doesNotMatch(i18nCss,/html\[lang="en"\] \.topbar\s*\{[^}]*height:\s*auto/);
  for(const tok of [
    '--topbar-h: 54px','--hwbar-h: 0px','--rail-h: 0px',
    'grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr);',
    '#begStageHost, #proStageHost { align-self: stretch; min-width: 0; }',
    '#proView .card:not(.collapsed) > .pipe-hd {',
    'html[data-theme="dark"] #proView .card:not(.collapsed) > .pipe-hd {',
    'overflow: hidden;','max-height: max(400px, calc(100vh - 300px))',
    'class="hw-dock" id="hwDock"','id="hwGpuBar"','id="hwVramBar"','id="hwCpuBar"','id="hwRamBar"',
    'id="btnPromptGuideTop"','class="mask" id="promptGuideModal"',
    'data-pg-topic="image"','id="psFillTplBtn"','overflow: hidden; flex-shrink: 0;',
    'id="bImgColorMatch"','id="piColorMatch"'
  ]){
    assert.ok(corpus.includes(tok),`missing HTML/CSS contract: ${tok}`);
  }
  assert.equal(corpus.split('async function aiWatchSwapPrompt(').length,2,'duplicate aiWatchSwapPrompt definitions must be removed');
  assert.ok(!corpus.includes('overflow-x: auto') || !corpus.slice(corpus.indexOf('.p-rail {'),corpus.indexOf('.rail-cap')).includes('overflow-x: auto'),'.p-rail must not show a horizontal scrollbar');
  // B1 must NOT have preset-fill buttons inside promptGuideModal
  const guideSlice=html.slice(html.indexOf('id="promptGuideModal"'),html.indexOf('<!-- Fullscreen Restart Overlay -->'));
  assert.ok(!guideSlice.includes('fillPrompt')&&!guideSlice.includes('saveCurrentPrompt'),'promptGuideModal must remain reference-only without preset injection');

  const vm=require('vm');
  const f=await fixture();
  const forms=new Map(); const fetches=[]; let pollTick=null;
  const cssVars=new Map();
  const pgFolds=[{open:true},{open:false},{open:false}];
  const makeCls=()=>{const set=new Set();return{set,toggle(c,force){const on=force===undefined?!set.has(c):!!force;if(on)set.add(c);else set.delete(c);return on;},add(...cs){cs.forEach(c=>set.add(c));},remove(...cs){cs.forEach(c=>set.delete(c));},contains(c){return set.has(c);}};};
  const makeEl=id=>({id,value:'auto',checked:true,open:false,innerHTML:'',textContent:'',title:'',childNodes:[],children:[],options:[],selectedOptions:[],dataset:{},style:{},classList:makeCls(),
    querySelector:()=>null,querySelectorAll:()=>[],after(){},appendChild(){},addEventListener(){},pause(){},setAttribute(){},getAttribute:()=>'',
    getBoundingClientRect(){
      if(id==='.topbar') return {height:52};
      if(id==='proRail') return {height:40};
      return {left:0,width:100,height:40,bottom:200};
    }});
  const getEl=id=>{if(!forms.has(id)) forms.set(id,makeEl(id)); return forms.get(id);};
  f.context.document.documentElement={style:{setProperty:(k,v)=>cssVars.set(k,v)}};
  f.context.document.getElementById=getEl;
  f.context.document.querySelector=sel=>(sel==='.topbar'?getEl('.topbar'):{after(){}});
  f.context.document.querySelectorAll=sel=>(sel==='#promptGuideBody details.pg-fold'?pgFolds:[]);
  f.context.getComputedStyle=()=>({position:'sticky'});
  f.context.window.addEventListener=()=>{};
  f.context.setTimeout=()=>{}; f.context.clearTimeout=()=>{};
  f.context.setInterval=(fn)=>{pollTick=fn;return 99;};
  f.context.clearInterval=()=>{};
  f.context.FormData=class{};
  f.context.EventSource=class{close(){}};
  f.context.fetch=async(url,opts)=>{
    fetches.push({url,method:opts?.method||'GET',body:opts?.body?JSON.parse(opts.body):null});
    if(url==='/api/hw') return{ok:true,json:async()=>({ok:true,gpu:{ok:true,device:'RTX 4090',util:64,mem_used_gb:11.2,mem_total_gb:24.0,temp:58,power:210},cpu:{pct:19},ram:{used_gb:18.5,total_gb:64.0,pct:28.9},run:{text:'tela 0.4.12 · 1280x736 · 124帧',detail:'ckpt'},task:{running:false}})};
    if(url==='/api/swap/watch-prompt') return{ok:true,json:async()=>({ok:true,prompt:'subject_definitions:\n<Subject 1>\n\nsummary:\n...\n\nretention_analysis:\n...\n\ndetailed_description:\n[Shot 1]...\n\noverall_soundscape:\n...\n\nnon_diegetic_music:\nN/A',meta:{char_type:'anime',is_turnaround:true,target_desc:'left actor'},lint_warnings:['warn1']})};
    if(url==='/api/video/detect-cuts') return{ok:true,json:async()=>({ok:true,duration:10.0,fps:24.0,cuts:[4.2],segments:[{index:1,start_sec:0,end_sec:4.2,duration:4.2,target_frames:107,avail_frames:101},{index:2,start_sec:4.2,end_sec:10.0,duration:5.8,target_frames:141,avail_frames:139}]})};
    if(url==='/api/task') return{ok:true,json:async()=>({running:false,title:'Gen Video',progress_text:'',elapsed_text:'12s',last_error:'',last_result:null,queue:{completion_seq:0}})};
    return{ok:true,json:async()=>({ok:true})};
  };
  f.context.I18n=f.i18n;
  vm.runInContext(readFrontendScript(),f.context);

  // Plan 1A: syncLayoutStickyOffsets reads topbar & proRail heights with hwbar-h fixed 0px
  vm.runInContext("mode='pro';syncLayoutStickyOffsets();",f.context);
  assert.equal(cssVars.get('--topbar-h'),'52px');
  assert.equal(cssVars.get('--hwbar-h'),'0px');
  assert.equal(cssVars.get('--rail-h'),'40px');

  // A1: refreshHw updates text, 100% color bars, load level thresholds, and dock collapse toggle
  await vm.runInContext("refreshHw()",f.context);
  assert.ok(getEl('hwGpu').textContent.includes('64%'));
  assert.equal(getEl('hwVram').textContent,'11.2/24.0G');
  assert.equal(getEl('hwCpu').textContent,'19%');
  assert.equal(getEl('hwRam').textContent,'18.5/64.0G');
  assert.ok(getEl('hwRun').textContent.includes('1280x736'));
  assert.equal(getEl('hwGpuBar').style.width,'64.0%');
  assert.equal(getEl('hwGpuBar').dataset.lvl,'ok');
  assert.equal(getEl('hwVramBar').style.width,'46.7%');
  assert.equal(getEl('hwCpuBar').style.width,'19.0%');
  assert.equal(getEl('hwRamBar').style.width,'28.9%');
  assert.equal(getEl('hwDockMini').textContent,'64%');
  vm.runInContext("setHwDockCollapsed(false,false);toggleHwDock();",f.context);
  assert.ok(getEl('hwDock').classList.contains('collapsed'));
  assert.equal(getEl('hwDockArrow').textContent,'‹');
  vm.runInContext("toggleHwDock();",f.context);
  assert.ok(!getEl('hwDock').classList.contains('collapsed'));
  assert.equal(getEl('hwDockArrow').textContent,'›');

  const savedFetch=f.context.fetch;
  const amd={ok:true,vendor:'amd',name:'Radeon',util:null,mem_used_gb:null,mem_total_gb:16,mem_shared_gb:null};
  f.context.fetch=async()=>({ok:true,json:async()=>({ok:true,gpu:amd})});
  await vm.runInContext('refreshHw()',f.context);
  assert.equal(getEl('hwGpu').textContent,'--');
  assert.equal(getEl('hwDockMini').textContent,'--');
  assert.equal(getEl('hwVram').textContent,'--/16.0G');
  assert.equal(getEl('hwSharedRow').hidden,false);
  assert.equal(getEl('hwShared').textContent,'--');
  Object.assign(amd,{util:0,mem_used_gb:0,mem_shared_gb:0.25});
  await vm.runInContext('refreshHw()',f.context);
  assert.equal(getEl('hwGpu').textContent,'0%');
  assert.equal(getEl('hwVram').textContent,'0.0/16.0G');
  assert.equal(getEl('hwShared').textContent,'0.25G');
  amd.mem_used_gb=12;
  await vm.runInContext('refreshHw()',f.context);
  assert.equal(getEl('hwVramBar').style.width,'75.0%');
  f.context.fetch=savedFetch;
  await vm.runInContext('refreshHw()',f.context);
  assert.equal(getEl('hwSharedRow').hidden,true);

  // A2: logPanel auto-collapses on non-error completion
  getEl('logPanel').classList.remove('hidden');
  vm.runInContext("startTaskWatch(false);",f.context);
  assert.equal(typeof pollTick,'function');
  await pollTick();
  assert.ok(getEl('logPanel').classList.contains('hidden'));
  assert.equal(vm.runInContext("userCollapsedLog",f.context),true);

  // A3: setSwapEngine hides watch/cut buttons in viggle_edit and aiWatchSwapPrompt switches beginner->pro
  vm.runInContext("setSwapEngine('viggle_edit');",f.context);
  assert.ok(getEl('bSwapWatchPromptBtn').classList.contains('hidden'));
  assert.ok(getEl('psWatchPromptBtn').classList.contains('hidden'));
  assert.ok(getEl('bSwapDetectCutsBtn').classList.contains('hidden'));
  assert.ok(getEl('pSwapDetectCutsBtn').classList.contains('hidden'));
  vm.runInContext("setSwapEngine('ref2va');",f.context);
  assert.ok(!getEl('bSwapWatchPromptBtn').classList.contains('hidden'));
  assert.ok(!getEl('psWatchPromptBtn').classList.contains('hidden'));
  vm.runInContext("mode='beginner';state.swap.rolePath='/r.png';state.swap.vidPath='/v.mp4';",f.context);
  await vm.runInContext("aiWatchSwapPrompt()",f.context);
  assert.equal(vm.runInContext("mode",f.context),'pro');
  assert.equal(vm.runInContext("state.swap.charType",f.context),'anime');
  assert.equal(vm.runInContext("state.swap.isTurnaround",f.context),true);
  assert.ok(vm.runInContext("state.swap.customPrompt",f.context).includes('subject_definitions:'));

  // A5: cut detection populates storyboard shots with target frames & updates swap shot note
  await vm.runInContext("applyDetectedCutsFromVideo('/cut_src.mp4')",f.context);
  assert.equal(vm.runInContext("state.video.submode",f.context),'shots');
  assert.equal(vm.runInContext("state.video.shots.length",f.context),2);
  assert.equal(vm.runInContext("state.video.shots[0].frames",f.context),107);
  await vm.runInContext("detectSwapGuideCuts()",f.context);
  assert.ok(getEl('bSwapShotNote').textContent.includes('4.2s'));
  assert.ok(getEl('pSwapShotNote').textContent.includes('4.2s'));

  // B1: floating modal open & collapse all toggle + context topic filtering & smart templates
  vm.runInContext("openPromptGuideModal();toggleAllPromptGuideSections(true);",f.context);
  assert.ok(getEl('promptGuideModal').classList.contains('open'));
  assert.ok(pgFolds.every(x=>x.open===true));
  vm.runInContext("toggleAllPromptGuideSections(false);",f.context);
  assert.ok(pgFolds.every(x=>x.open===false));
  pgFolds.forEach((d,i)=>{const topics=['core','video,swap','image'];d.getAttribute=k=>(k==='data-pg-topic'?topics[i]:'');});
  vm.runInContext("openPromptGuideModal('image');",f.context);
  assert.equal(pgFolds[0].open,false);
  assert.equal(pgFolds[1].open,false);
  assert.equal(pgFolds[2].open,true);
  vm.runInContext("openPromptGuideModal('swap');",f.context);
  assert.equal(pgFolds[0].open,true);
  assert.equal(pgFolds[1].open,true);
  assert.equal(pgFolds[2].open,false);

  vm.runInContext("state.image.submode='standard';state.image.facefix=false;state.image.refs=[];fillImgTemplate();",f.context);
  const imgT2i=vm.runInContext("state.image.prompt",f.context);
  assert.ok(imgT2i.includes('Front three-quarter')&&!imgT2i.includes('integrated_multimodal_description:'));
  vm.runInContext("state.image.refs=[{path:'/a.png'},{path:'/b.png'}];fillImgTemplate();",f.context);
  assert.ok(vm.runInContext("state.image.prompt",f.context).includes('<Picture 1> and <Picture 2>'));
  vm.runInContext("state.image.submode='inpaint';state.image.facefix=false;state.image.refs=[];fillImgTemplate();",f.context);
  assert.ok(vm.runInContext("state.image.prompt",f.context).includes('masked area'));
  vm.runInContext("state.image.facefix=true;fillImgTemplate();",f.context);
  assert.ok(vm.runInContext("state.image.prompt",f.context).includes('skin pores'));

  vm.runInContext("state.video.submode='standard';state.video.singlePath='';fillVidTemplate();",f.context);
  assert.ok(vm.runInContext("state.video.prompt",f.context).startsWith('integrated_multimodal_description:'));
  vm.runInContext("state.video.singlePath='/s.png';fillVidTemplate();",f.context);
  assert.ok(vm.runInContext("state.video.prompt",f.context).startsWith('For the target video, at 0.00 seconds into the target video, <Picture 1>'));
  vm.runInContext("state.video.submode='fl2va';state.video.firstPath='/f.png';state.video.lastPath='/l.png';state.video.seconds=5;fillVidTemplate();",f.context);
  const vidFl=vm.runInContext("state.video.prompt",f.context);
  assert.ok(vidFl.includes('Picture 1 (from Shot 1)')&&vidFl.includes('Picture 2 (from Shot 1)'));
  vm.runInContext("state.video.submode='multiref';state.video.multiItems=[{media_type:'image',path:'/a.png'},{media_type:'image',path:'/b.png'}];fillVidTemplate();",f.context);
  assert.ok(vm.runInContext("state.video.prompt",f.context).includes('subject_definitions:'));
  vm.runInContext("state.video.submode='inpaint';fillVidTemplate();",f.context);
  assert.ok(vm.runInContext("state.video.prompt",f.context).includes('masked region'));

  vm.runInContext("state.swap.engine='ref2va';",f.context);
  getEl('pSwapStyle').value='concise';
  vm.runInContext("fillSwapTemplate();",f.context);
  assert.ok(vm.runInContext("state.swap.customPrompt",f.context).startsWith('Replace '));
  getEl('pSwapStyle').value='h3_6section';
  vm.runInContext("state.swap.roleDesc='';fillSwapTemplate();",f.context);
  const sw6=vm.runInContext("state.swap.customPrompt",f.context);
  assert.ok(sw6.includes('subject_definitions:')&&sw6.includes('non_diegetic_music:')&&!sw6.includes('the character (the character)'));
  vm.runInContext("state.swap.engine='viggle_edit';fillSwapTemplate();",f.context);
  const vEditTpl=vm.runInContext("state.swap.customPrompt",f.context);
  assert.ok(vEditTpl.includes('<Video 1>')&&!vEditTpl.includes('subject_definitions:'));

  // B2: colorMatch sync, payload, and workspace metadata restore
  vm.runInContext("task='image';syncImgField('colorMatch','reinhard');",f.context);
  assert.equal(getEl('bImgColorMatch').value,'reinhard');
  assert.equal(getEl('piColorMatch').value,'reinhard');
  assert.equal(vm.runInContext("buildTaskPayload(true).color_match",f.context),'reinhard');
  vm.runInContext("applyMetaParamsToWorkspace('image',{color_match:'off',prompt:'hi'});",f.context);
  assert.equal(vm.runInContext("state.image.colorMatch",f.context),'off');

  // Swap default seed = -1, start_sec = 0, and 5s video upload clamps stale startSec -> 0
  for(const tok of [
    'id="bSwapStart" value="0"',
    'id="pSwapStart" value="0"',
    'id="psSeed" value="-1"',
    '<div class="lbl">随机种子 (-1随机)</div><input type="number" class="mono" id="psSeed"',
    '<div class="lbl">随机种子 (-1随机)</div><input type="number" class="mono" id="puSeed"',
  ]){
    assert.ok(html.includes(tok),`missing Swap/Seed HTML fix: ${tok}`);
  }
  assert.equal(vm.runInContext("state.swap.startSec",f.context),0);
  vm.runInContext("task='swap';mode='beginner';syncSwapField('start',0);",f.context);
  const swapBegPay=JSON.parse(vm.runInContext("JSON.stringify(buildTaskPayload(true))",f.context));
  assert.equal(swapBegPay.seed,-1);
  assert.equal(swapBegPay.start_sec,0);
  vm.runInContext("syncSwapField('start',4.0);",f.context);
  assert.equal(vm.runInContext("state.swap.startSec",f.context),4);
  vm.runInContext("applyUploadedFile('swapVid',{path:'/v5.mp4',url:'/u/v5.mp4',orig_name:'v5.mp4',meta:{duration:5.0}});",f.context);
  assert.equal(vm.runInContext("state.swap.startSec",f.context),0);
  assert.equal(getEl('bSwapStart').value,0);
  assert.equal(getEl('pSwapStart').value,0);
  vm.runInContext("syncSwapField('start',8.0);",f.context);
  vm.runInContext("applyUploadedFile('swapVid',{path:'/v10.mp4',url:'/u/v10.mp4',orig_name:'v10.mp4',meta:{duration:10.0}});",f.context);
  assert.equal(vm.runInContext("state.swap.startSec",f.context),4.5);
});

test('model download source route selector persists via /api/settings and syncs download modals',async()=>{
  const f=await fixture();
  const html=read('studio/static/index.html');
  for(const tok of [
    'id="mgrDownloadSource"',
    'id="cfgDownloadSource"',
    'value="auto"',
    'value="hf_mirror"',
    'value="huggingface"',
    'value="modelscope"',
  ]){
    assert.ok(html.includes(tok),`missing download route control: ${tok}`);
  }
  const forms=new Map();
  const getEl=id=>{
    if(!forms.has(id)) forms.set(id,{
      value:'auto',checked:false,textContent:'',innerHTML:'',dataset:{},
      classList:{toggle(){},add(){},remove(){},contains:()=>false},
      querySelector:()=>({before(){}}),querySelectorAll:()=>[],
    });
    return forms.get(id);
  };
  const calls=[];
  f.context.document.getElementById=getEl;
  f.context.document.querySelectorAll=()=>[];
  f.context.document.querySelector=()=>({after(){}});
  f.context.window.addEventListener=()=>{};
  f.context.setTimeout=()=>{}; f.context.clearTimeout=()=>{};
  f.context.fetch=async(url,opts)=>{
    const body=opts?.body?JSON.parse(opts.body):null;
    calls.push({url,body});
    if(url==='/api/settings') return{ok:true,json:async()=>({ok:true,config:{model_download_source:body.model_download_source}})};
    if(url==='/api/download-models') return{ok:true,json:async()=>({ok:true,download_source:body.download_source})};
    if(url==='/api/download-bundle') return{ok:true,json:async()=>({ok:true,queued_models:1,download_source:body.download_source})};
    return{ok:true,json:async()=>({ok:true})};
  };
  const script=readFrontendScript();
  f.context.I18n=f.i18n;
  vm.runInContext(script,f.context);
  vm.runInContext("appStatus={config:{models_dir:'D:/Models',model_download_source:'auto'},env:{}};startTaskWatch=()=>{};",f.context);

  await vm.runInContext("onModelDownloadSourceChange('huggingface')",f.context);
  assert.equal(getEl('mgrDownloadSource').value,'huggingface');
  assert.equal(getEl('cfgDownloadSource').value,'huggingface');
  assert.equal(vm.runInContext("appStatus.config.model_download_source",f.context),'huggingface');
  assert.deepEqual(calls[0],{url:'/api/settings',body:{model_download_source:'huggingface'}});

  await vm.runInContext("downloadSingleModel('dit_singularity_int8')",f.context);
  assert.deepEqual(calls[1],{url:'/api/download-models',body:{model_ids:['dit_singularity_int8'],download_source:'huggingface'}});

  getEl('mgrDirInput').value='D:/Models';
  getEl('mgrDownloadSource').value='hf_mirror';
  await vm.runInContext("downloadSelectedBundle()",f.context);
  assert.equal(calls[2].url,'/api/download-bundle');
  assert.equal(calls[2].body.download_source,'hf_mirror');
  assert.equal(getEl('cfgDownloadSource').value,'hf_mirror');
});

test('v0.4.15 features: gallery paging, clear preview, built-in recipe canvas preservation, refine hint, shots refs, settings auto-save, workspace prefs & prompt expand',async()=>{
  const f=await fixture();
  const html=read('studio/static/index.html');
  assert.ok(html.includes('href="/static/favicon.svg"'));
  assert.ok(html.includes('id="promptExpandModal"'));
  assert.ok(html.includes('id="galPager"'));

  const forms=new Map();
  const makeEl=id=>({
    id,value:'',checked:false,textContent:'',innerHTML:'',href:'',src:'',disabled:false,dataset:{},options:[],selectedOptions:[],
    type:id.includes('Auto')||id==='cfgComfyFallback'||id==='cfgAutoCheckUpdate'||id==='cfgLlmAuto'||id==='bShotsFollowFirst'||id==='bShotsSplitExport'||id==='pShotsFollowFirst'||id==='pShotsSplitExport'||id==='pvKeepRaw'||id==='piKeepRaw'||id==='psKeepBg'?'checkbox':'text',
    tagName:'DIV',
    style:{},
    _classes:new Set(),
    classList:{
      toggle(c,force){if(force===undefined){this._s.has(c)?this._s.delete(c):this._s.add(c);}else if(force){this._s.add(c);}else{this._s.delete(c);}},
      add(c){this._s.add(c);},remove(c){this._s.delete(c);},contains(c){return this._s.has(c);},
    },
    getAttribute(){return null;},querySelector:()=>null,querySelectorAll:()=>[],
    removeAttribute(){},load(){},focus(){},setSelectionRange(){},dispatchEvent(){},
  });
  const getEl=id=>{
    if(!forms.has(id)){
      const el=makeEl(id);
      el.classList._s=el._classes;
      forms.set(id,el);
    }
    return forms.get(id);
  };
  const savedSettingsBodies=[];
  f.context.document.documentElement={classList:{add(){},remove(){},toggle(){},contains:()=>false},setAttribute(){},removeAttribute(){},getAttribute:()=>'light'};
  f.context.document.getElementById=getEl;
  f.context.document.querySelectorAll=()=>[];
  f.context.document.querySelector=()=>({after(){}});
  f.context.document.activeElement=null;
  f.context.window.addEventListener=()=>{};
  f.context.requestAnimationFrame=fn=>{try{fn();}catch{}};
  f.context.setTimeout=fn=>1; f.context.clearTimeout=()=>{};
  f.context.fetch=async(url,opts)=>{
    if(url==='/api/settings'){savedSettingsBodies.push(JSON.parse(opts.body));return{ok:true,json:async()=>({ok:true,config:{}})};}
    return{ok:true,json:async()=>({ok:true,items:[]})};
  };
  const script=readFrontendScript();
  f.context.I18n=f.i18n;
  vm.runInContext(script,f.context);
  vm.runInContext("appStatus={version:'0.4.15',config:{models_dir:'D:/M',vram_policy:'auto',comfyui_fallback:true,llm_auto_analyze:true,auto_check_update:true,model_download_source:'auto'},env:{vram_presets:{min_custom_gb:3,max_custom_gb:96},ram_total_gb:64},models:{available_dit:[{filename:'minimax_h3_fl2va_pruned_int8_convrot.safetensors',role:'fl2va',precision:'int8'}],available_loras:[],available_refmods:[]}};",f.context);

  // 1. Gallery pagination (30 items -> 8 per page -> 4 pages) + clearActiveStage()
  vm.runInContext(`task='video';galleryItems=Array.from({length:30},(_,i)=>({kind:'video',name:'v'+i+'.mp4',rel:'v'+i+'.mp4',url:'/outputs/videos/v'+i+'.mp4',orientation:'landscape',meta:{size:'1312x736',seconds:5},size_mb:1.2}));renderGallery();`,f.context);
  assert.equal(getEl('galPager').classList.contains('hidden'),false);
  assert.equal(getEl('galPageInfo').textContent,'1 / 4 · 共 30 项');
  assert.equal(getEl('galPrevBtn').disabled,true);
  assert.equal(getEl('galNextBtn').disabled,false);
  vm.runInContext("setGalPage(1,true);",f.context);
  assert.equal(getEl('galPageInfo').textContent,'2 / 4 · 共 30 项');
  assert.equal(getEl('galPrevBtn').disabled,false);
  vm.runInContext("selectGalleryItem(galleryItems[0]);",f.context);
  assert.equal(getEl('stVidClear').classList.contains('hidden'),false);
  vm.runInContext("clearActiveStage();",f.context);
  assert.equal(vm.runInContext("activeStageItem",f.context),null);
  assert.equal(getEl('stVidClear').classList.contains('hidden'),true);
  assert.equal(getEl('stVidEmpty').classList.contains('hidden'),false);

  // 2. Built-in recipe preserves user canvas; custom recipe restores saved canvas
  vm.runInContext(`recipes=[{id:'b1',builtin:true,name:'B',params:{aspect:'16:9',mp:'0.98',seconds:10}},{id:'c1',builtin:false,name:'C',params:{aspect:'9:16',mp:'0.5',seconds:3}}];state.video.aspect='21:9';state.video.mp='0.7';state.video.seconds=15;applyRecipe('b1');`,f.context);
  assert.equal(vm.runInContext("state.video.aspect",f.context),'21:9');
  assert.equal(vm.runInContext("state.video.seconds",f.context),15);
  vm.runInContext("applyRecipe('c1');",f.context);
  assert.equal(vm.runInContext("state.video.aspect",f.context),'9:16');
  assert.equal(vm.runInContext("state.video.seconds",f.context),3);

  // 3. VRAM policy bar + refine steps hint
  vm.runInContext("mode='pro';task='video';getElSteps=20;renderConflictsAndVram({vram_plan:{level:'ok',summary:'OK',active_policy_summary:'生效显存策略：--vram-budget 12gb · --qkv-chunk auto · 自动按阶段流式卸载'},latent_upscaler_meta:{refine_base_steps:20,refine_stage2_steps:9},conflicts:[]});",f.context);
  assert.equal(getEl('pOomPolicy').classList.contains('hidden'),false);
  assert.ok(getEl('pOomPolicy').textContent.includes('--vram-budget 12gb'));
  assert.ok(getEl('pvLuRefineStepsHint').textContent.includes('约 9 步'));

  // 4. Storyboard raw global + per-shot references
  vm.runInContext("setVidSubmode('shots');applyUploadedFile('shotsGlobalRef',{path:'/ref_g.png',url:'/u/ref_g.png',orig_name:'hero.png',media_type:'image'});applyUploadedFile('shotRef:0',{path:'/ref_s0.png',url:'/u/ref_s0.png',orig_name:'prop.png',media_type:'image'});",f.context);
  assert.equal(vm.runInContext("inferVideoTargetRoleJs()",f.context),'ref2va');
  const shotPay=JSON.parse(vm.runInContext("JSON.stringify(buildTaskPayload(true))",f.context));
  assert.deepEqual(shotPay.ref_items,['/ref_g.png']);
  assert.deepEqual(shotPay.shots[0].ref,['/ref_s0.png']);

  // 5. Prompt expand modal 2-way sync (static + dynamic shot card)
  vm.runInContext("task='video';setVidSubmode('standard');openPromptExpand('bVidPrompt','视频分镜提示词');",f.context);
  getEl('promptExpandTextarea').value='A sweeping aerial shot || second beat';
  vm.runInContext("onPromptExpandInput();",f.context);
  assert.equal(vm.runInContext("state.video.prompt",f.context),'A sweeping aerial shot || second beat');
  assert.ok(getEl('promptExpandStats').textContent.includes('2 段 ||'));
  vm.runInContext("closeModal('promptExpandModal');setVidSubmode('shots');openPromptExpand({value:''},'Shot 1',{shotIdx:0,noCut:true});",f.context);
  getEl('promptExpandTextarea').value='Close-up portrait';
  vm.runInContext("onPromptExpandInput();",f.context);
  assert.equal(vm.runInContext("state.video.shots[0].prompt",f.context),'Close-up portrait');

  // 6. Settings auto-save on dirty close + skip when discarded
  vm.runInContext("openModal('settingsModal');",f.context);
  getEl('cfgModelsDir').value='E:/NewModels';
  await vm.runInContext("closeModal('settingsModal');",f.context);
  assert.equal(savedSettingsBodies.length,1);
  assert.equal(savedSettingsBodies[0].models_dir,'E:/NewModels');
  vm.runInContext("openModal('settingsModal');",f.context);
  getEl('cfgModelsDir').value='E:/Discarded';
  vm.runInContext("closeModal('settingsModal',{discard:true});",f.context);
  assert.equal(savedSettingsBodies.length,1);

  // 7. Workspace prefs persist reusable tuning (and never file paths) across restore
  vm.runInContext("_workspacePrefsReady=true;state.video.submode='standard';state.video.singlePath='/secret/local.png';syncVidField('aspect','21:9');syncVidField('seconds',15);saveWorkspacePrefs(true);",f.context);
  const rawWs=f.storage.get('tela.ui.workspace_prefs.v1');
  assert.ok(rawWs && !rawWs.includes('/secret/local.png'));
  vm.runInContext("state.video.aspect='16:9';state.video.seconds=5;restoreWorkspacePrefs();",f.context);
  assert.equal(vm.runInContext("state.video.aspect",f.context),'21:9');
  assert.equal(vm.runInContext("state.video.seconds",f.context),15);
  vm.runInContext("resetWorkspacePrefs();",f.context);
  const clearedWs=f.storage.get('tela.ui.workspace_prefs.v1');
  assert.ok(clearedWs===undefined||clearedWs==='');
});

test('v0.5.21 extend/dub submodes, guidance/slg/residency/metadata Pro/Beginner isolation, fixPatch, and prefs',async()=>{
  const f=await fixture();
  const corpus=readFrontendCorpus();
  for(const tok of [
    '#bVidSubSeg, #pVidSubSeg { flex-wrap: wrap;',
    'data-val="extend"','data-val="dub"',
    'id="bv-ext-box"','id="pv-ext-box"','id="bv-dub-box"','id="pv-dub-box"',
    'id="bVidExtendDrop"','id="pVidExtendDrop"','id="bVidDubDrop"','id="pVidDubDrop"',
    'id="h3GuidancePresets"',
    'id="pvGuidance"','id="psGuidance"','id="piGuidance"',
    'id="pvSlg"','id="psSlg"','id="piSlg"',
    'id="pvRefinerRes"','id="psRefinerRes"','id="piRefinerRes"',
    'id="pvMetaMode"','id="psMetaMode"','id="piMetaMode"',
  ]){
    assert.ok(corpus.includes(tok),`missing v0.5.21 UI token: ${tok}`);
  }

  const forms=new Map();
  const makeCls=()=>({set:new Set(),toggle(c,force){const on=force===undefined?!this.set.has(c):!!force;if(on)this.set.add(c);else this.set.delete(c);return on;},add(...cs){cs.forEach(c=>this.set.add(c));},remove(...cs){cs.forEach(c=>this.set.delete(c));},contains(c){return this.set.has(c);}});
  const defaultVal=id=>{
    if(id.endsWith('RefinerRes')) return 'auto';
    if(id.endsWith('MetaMode')) return 'embed';
    if(id==='pvGuidance'||id==='psGuidance'||id==='piGuidance'||id==='pvSlg'||id==='psSlg'||id==='piSlg'||id==='pvExtAt'||id==='pvExtra'||id==='psExtra'||id==='piExtra'||id==='pvKnots'||id==='pvShift'||id==='pvDwd'||id==='pvLora2'||id==='pvTau'||id==='pvWarm'||id==='pvMinRows') return '';
    if(id==='pvCfg'||id==='piCfg') return '1.0';
    if(id==='pvSteps'||id==='psSteps'||id==='piSteps'||id==='bvExtFrames'||id==='pvExtFrames') return '0';
    return 'auto';
  };
  const makeEl=id=>{
    const isSelect=id.endsWith('RefinerRes')||id.endsWith('MetaMode');
    const opts=id.endsWith('RefinerRes')?[{value:'auto'},{value:'host'}]:(id.endsWith('MetaMode')?[{value:'embed'},{value:'sidecar'},{value:'none'}]:[]);
    return {
      id,tagName:isSelect?'SELECT':'INPUT',type:(id.includes('NoAudio')||id.includes('Soft'))?'checkbox':'text',
      value:defaultVal(id),checked:false,open:false,innerHTML:'',textContent:'',options:opts,selectedOptions:[],
      dataset:{},style:{},classList:makeCls(),
      querySelector:()=>null,querySelectorAll:()=>[],appendChild(){},addEventListener(){},getAttribute:()=>''
    };
  };
  const getEl=id=>{if(!forms.has(id)) forms.set(id,makeEl(id)); return forms.get(id);};
  f.context.document.getElementById=getEl;
  f.context.document.querySelectorAll=()=>[];
  f.context.document.querySelector=()=>({after(){}});
  f.context.window.addEventListener=()=>{};
  f.context.setTimeout=()=>{}; f.context.clearTimeout=()=>{};
  f.context.FormData=class{};
  f.context.fetch=async()=>({ok:true,json:async()=>({ok:true})});
  f.context.I18n=f.i18n;
  vm.runInContext(readFrontendScript(),f.context);

  // 1. Extend submode: syncExtendField + preview placeholder + isolation from other submodes
  vm.runInContext(`
    task='video'; mode='pro';
    state.video.singlePath='/stale/s.png';
    state.video.firstPath='/stale/f.png';
    state.video.lastPath='/stale/l.png';
    state.video.canvasPath='/stale/c.mp4';
    state.video.maskPath='/stale/m.png';
    state.video.multiItems=[{path:'/stale/mu.png',media_type:'image'}];
    state.video.dubPath='/stale/d.mp4';
    state.video.prompt='Continue smoothly into twilight';
    setVidSubmode('extend');
    syncExtendField('frames', 39);
    syncExtendField('at', -22);
    syncExtendField('noAudio', true);
    syncExtendField('soft', true);
  `,f.context);
  assert.equal(getEl('bvExtFrames').value,'39');
  assert.equal(getEl('pvExtFrames').value,'39');
  assert.equal(getEl('pvExtAt').value,'-22');
  assert.equal(getEl('bvExtNoAudio').checked,true);
  assert.equal(getEl('pvExtNoAudio').checked,true);
  assert.equal(getEl('bvExtSoft').checked,true);
  assert.equal(getEl('pvExtSoft').checked,true);
  assert.ok(!getEl('bVidRefmodWrap').classList.contains('hidden'));

  const extPrev=JSON.parse(vm.runInContext("JSON.stringify(buildTaskPayload(false))",f.context));
  assert.equal(extPrev.video_submode,'extend');
  assert.equal(extPrev.extend_clip,'<extend_clip>');
  assert.equal(extPrev.extend_frames,39);
  assert.equal(extPrev.extend_at,-22);
  assert.equal(extPrev.extend_no_audio,true);
  assert.equal(extPrev.extend_soft,true);
  assert.equal(extPrev.dub_video,'');
  assert.equal(extPrev.ref_image,'');
  assert.equal(extPrev.first_frame,'');
  assert.equal(extPrev.last_frame,'');
  assert.equal(extPrev.canvas_path,'');
  assert.equal(extPrev.mask_path,'');
  assert.deepEqual(extPrev.ref_items,[]);

  // Beginner mode must isolate Pro-only extend_at
  vm.runInContext("mode='beginner';",f.context);
  const extBeg=JSON.parse(vm.runInContext("JSON.stringify(buildTaskPayload(false))",f.context));
  assert.equal(extBeg.extend_at,null);
  assert.equal(extBeg.extend_frames,39);
  assert.equal(extBeg.extend_soft,true);

  // Upload + clear for vidExtend
  vm.runInContext("applyUploadedFile('vidExtend',{path:'/up/ext.mp4',url:'/outputs/uploads/ext.mp4',orig_name:'ext.mp4',media_type:'video',meta:{probed:true,width:1280,height:720,duration:4.0,suggested_aspect:'16:9'}});",f.context);
  assert.equal(JSON.parse(vm.runInContext("JSON.stringify(buildTaskPayload(true))",f.context)).extend_clip,'/up/ext.mp4');
  assert.ok(getEl('bVidExtendDrop').innerHTML.includes('ext.mp4'));
  vm.runInContext("clearVidExtend();",f.context);
  assert.equal(vm.runInContext("state.video.extendPath",f.context),'');

  // 2. Dub submode: <dub_video> placeholder, RefMod hidden, inferVideoTargetRoleJs, isolation
  vm.runInContext(`
    mode='pro';
    state.video.dubPath='';
    state.video.refmods=[{name:'hero',strength:1.0,copies:1}];
    setVidSubmode('dub');
  `,f.context);
  assert.equal(vm.runInContext("inferVideoTargetRoleJs()",f.context),'any');
  assert.ok(getEl('bVidRefmodWrap').classList.contains('hidden'));
  assert.ok(getEl('pVidRefmodWrap').classList.contains('hidden'));
  const dubPrev=JSON.parse(vm.runInContext("JSON.stringify(buildTaskPayload(false))",f.context));
  assert.equal(dubPrev.video_submode,'dub');
  assert.equal(dubPrev.dub_video,'<dub_video>');
  assert.equal(dubPrev.extend_clip,'');
  assert.deepEqual(dubPrev.refmods,[]);
  assert.deepEqual(dubPrev.ref_items,[]);
  vm.runInContext("applyUploadedFile('vidDub',{path:'/up/dub.mp4',url:'/outputs/uploads/dub.mp4',orig_name:'dub.mp4',media_type:'video',meta:{width:1280,height:720,duration:5.0}});",f.context);
  assert.equal(JSON.parse(vm.runInContext("JSON.stringify(buildTaskPayload(true))",f.context)).dub_video,'/up/dub.mp4');
  vm.runInContext("clearVidDub();",f.context);
  assert.equal(vm.runInContext("state.video.dubPath",f.context),'');

  // 3. Strict Pro vs Beginner scope isolation for guidance/slg/refiner_residency/metadata_mode across video/swap/image
  vm.runInContext(`
    getEl=id=>document.getElementById(id);
    getEl('pvGuidance').value='zero-star,tcfg,norm=1.0'; getEl('pvSlg').value='7,8,9:scale=2.5'; getEl('pvRefinerRes').value='host'; getEl('pvMetaMode').value='sidecar';
    getEl('psGuidance').value='apg'; getEl('psSlg').value='8,9'; getEl('psRefinerRes').value='host'; getEl('psMetaMode').value='none';
    getEl('piGuidance').value='zero-star:zero-init'; getEl('piSlg').value='10,11'; getEl('piRefinerRes').value='host'; getEl('piMetaMode').value='sidecar';
  `,f.context);
  for(const [t,g,s,r,m] of [
    ['video','zero-star,tcfg,norm=1.0','7,8,9:scale=2.5','host','sidecar'],
    ['swap','apg','8,9','host','none'],
    ['image','zero-star:zero-init','10,11','host','sidecar'],
  ]){
    vm.runInContext(`mode='pro';task='${t}';`,f.context);
    const proPay=JSON.parse(vm.runInContext("JSON.stringify(buildTaskPayload(false))",f.context));
    assert.equal(proPay.guidance,g,t+' pro guidance');
    assert.equal(proPay.slg,s,t+' pro slg');
    assert.equal(proPay.refiner_residency,r,t+' pro residency');
    assert.equal(proPay.metadata_mode,m,t+' pro metadata');

    vm.runInContext(`mode='beginner';`,f.context);
    const begPay=JSON.parse(vm.runInContext("JSON.stringify(buildTaskPayload(false))",f.context));
    assert.equal(begPay.guidance,'',t+' beginner guidance must not leak');
    assert.equal(begPay.slg,'',t+' beginner slg must not leak');
    assert.equal(begPay.refiner_residency,'auto',t+' beginner residency must stay auto');
    assert.equal(begPay.metadata_mode,'embed',t+' beginner metadata must stay embed');
  }

  // 4. applyFixPatch + meta replay + workspace prefs never persisting dubPath/extendPath
  vm.runInContext("mode='pro';task='video';setVidSubmode('extend');syncExtendField('soft',false);",f.context);
  await vm.runInContext("applyFixPatch({extend_soft:true,guidance:'off',slg:'',refiner_residency:'auto',metadata_mode:'embed'})",f.context);
  const fixedPay=JSON.parse(vm.runInContext("JSON.stringify(buildTaskPayload(true))",f.context));
  assert.equal(fixedPay.extend_soft,true);
  assert.equal(fixedPay.guidance,'');
  assert.equal(fixedPay.slg,'');
  assert.equal(fixedPay.refiner_residency,'auto');
  assert.equal(fixedPay.metadata_mode,'embed');

  vm.runInContext(`
    applyMetaParamsToWorkspace('video',{
      video_submode:'extend',extend_clip:'/up/replayed.mp4',extend_frames:22,extend_at:-39,
      extend_no_audio:true,extend_soft:true,guidance:'zero-star',slg:'7,8',
      refiner_residency:'host',metadata_mode:'sidecar',prompt:'replay prompt'
    });
  `,f.context);
  assert.equal(vm.runInContext("state.video.submode",f.context),'extend');
  assert.equal(vm.runInContext("state.video.extendPath",f.context),'/up/replayed.mp4');
  assert.equal(vm.runInContext("state.video.extendFrames",f.context),22);
  assert.equal(getEl('pvGuidance').value,'zero-star');
  assert.equal(getEl('pvRefinerRes').value,'host');
  assert.equal(getEl('pvMetaMode').value,'sidecar');

  vm.runInContext(`
    _workspacePrefsReady=true;
    state.video.dubPath='/secret/dub_local.mp4';
    state.video.extendPath='/secret/ext_local.mp4';
    saveWorkspacePrefs(true);
  `,f.context);
  const wsRaw=f.storage.get('tela.ui.workspace_prefs.v1');
  assert.ok(wsRaw && !wsRaw.includes('/secret/dub_local.mp4') && !wsRaw.includes('/secret/ext_local.mp4'));
  vm.runInContext("state.video.extendFrames=0;state.video.extendSoft=false;getEl('pvGuidance').value='';getEl('pvRefinerRes').value='auto';restoreWorkspacePrefs();",f.context);
  assert.equal(vm.runInContext("state.video.extendFrames",f.context),22);
  assert.equal(vm.runInContext("state.video.extendSoft",f.context),true);
  assert.equal(getEl('pvGuidance').value,'zero-star');
  assert.equal(getEl('pvRefinerRes').value,'host');
});

test('ROCm swap labels, complete hints and audio toast use localized copy',async()=>{
  const f=await fixture('en');
  assert.equal(f.i18n.text('输出帧数'),'Output frames');
  assert.equal(f.i18n.text('注意力精度'),'Attention precision');
  assert.equal(f.i18n.text('自动'),'Auto');
  assert.equal(f.i18n.text('原动作视频不含音轨'),'Source motion video has no audio track');
  assert.equal(f.i18n.text('当前引擎不支持换人，请更新引擎。'),
    "This engine doesn’t support character swapping. Please update the engine.");
  const en=JSON.parse(read('studio/static/locales/en.json'));
  // Generic phrase keys are required by the upstream backend i18n completeness gate;
  // only the retired adaptation-only swap copy stays out of the English dictionary.
  assert.equal(Object.hasOwn(en,'需要 remake-swap'),false);
  assert.equal(Object.hasOwn(en,'需要支持 Viggle Remake Swap'),false);
  assert.equal(Object.hasOwn(en,'请上传包含音轨的有声视频'),false);
});

test('ROCm model manager restores the complete v0.5.3 catalog and download entry points',async()=>{
  const f=await fixture(); const forms=new Map();
  const makeCls=()=>{const set=new Set();return{set,toggle(c,force){const on=force===undefined?!set.has(c):!!force;if(on)set.add(c);else set.delete(c);return on;},add(...cs){cs.forEach(c=>set.add(c));},remove(...cs){cs.forEach(c=>set.delete(c));},contains(c){return set.has(c);}};};
  const getEl=id=>{
    if(!forms.has(id)) forms.set(id,{id,value:'',checked:false,open:false,innerHTML:'',textContent:'',title:'',options:[],selectedOptions:[],dataset:{},style:{},childNodes:[],children:[],classList:makeCls(),
      querySelector:()=>null,querySelectorAll:()=>[],addEventListener(){},after(){},appendChild(){},getAttribute:()=>'',setAttribute(){},before(){}});
    return forms.get(id);
  };
  f.context.document.getElementById=getEl;
  f.context.document.querySelector=()=>null;
  f.context.document.querySelectorAll=()=>[];
  f.context.window.addEventListener=()=>{};
  f.context.setTimeout=()=>{}; f.context.clearTimeout=()=>{};
  f.context.I18n=f.i18n;
  const calls=[];
  f.context.fetch=async(url,opts)=>{
    const body=opts?.body?JSON.parse(opts.body):null;
    calls.push({url,body});
    if(url==='/api/download-bundle') return {ok:true,json:async()=>({ok:true,queued_models:1,download_source:body?.download_source||'auto'})};
    if(url==='/api/download-models') return {ok:true,json:async()=>({ok:true,download_source:body?.download_source||'auto'})};
    return {ok:true,json:async()=>({ok:true})};
  };
  vm.runInContext(readFrontendScript(),f.context);
  vm.runInContext(`
    appStatus={version:'0.5.3',config:{models_dir:'/models',model_download_source:'auto'},
      env:{ram_total_gb:64,ram_avail_gb:40,commit_total_gb:80,commit_avail_gb:50,ffmpeg_ok:true,cublas_ok:false,
        doctor:{backend:'rocm',gpu_arch:'gfx1100',cc_supported:true,vram_total_gb:16,
          capabilities:{dit_quant:['w4a8','int8']}}},
      models:{catalog:[
        {id:'dit_image_w4a8',name:'Local Image',category:'diffusion_models',filename:'image.safetensors',installed:false,size_gb:11.7},
        {id:'image_vae_2d',name:'Image VAE',installed:true,size_gb:1},
        {id:'qwen3vl_int8',name:'Qwen INT8',category:'text_encoders',filename:'qwen.safetensors',installed:false,size_gb:27.1},
        {id:'dit_fl2va_int4',name:'FL2VA INT4',category:'diffusion_models',filename:'fl2va.safetensors',installed:false,size_gb:11.8},
        {id:'dit_viggle_remake_edit_int4',name:'Viggle Edit',category:'diffusion_models',filename:'viggle-edit.safetensors',installed:false,size_gb:11.8},
        {id:'relayvsr_x2_dit',name:'RelayVSR',category:'diffusion_models',filename:'relay.safetensors',installed:false,size_gb:4.8}
      ]}};
    mgrPkgs=new Set(['image']);
    mgrPrec='w4a8';
    renderModelManager();
  `,f.context);
  assert.equal(vm.runInContext('imageReferenceLimit()',f.context),4);
  assert.match(forms.get('mgrHwTitle').textContent,/ROCm gfx1100/);
  assert.doesNotMatch(forms.get('mgrHwTitle').textContent,/CUDA|sm_/);
  assert.match(forms.get('mgrPrecSeg').innerHTML,/W4A8/);
  assert.match(forms.get('mgrPrecSeg').innerHTML,/INT8 ConvRot/);
  assert.doesNotMatch(forms.get('mgrPrecSeg').innerHTML,/INT4/);
  assert.equal(forms.get('mgrQuantTools').classList.contains('hidden'),false);
  assert.equal(forms.get('mgrAllPkgs').classList.contains('hidden'),false);
  assert.ok(forms.get('mgrEnvWarn').classList.contains('hidden'));
  vm.runInContext(`appStatus.env.driver={backend:'rocm',driver_ok:false}; renderModelManager();`,f.context);
  assert.ok(!forms.get('mgrEnvWarn').classList.contains('hidden'));
  vm.runInContext(`appStatus.env.driver.driver_ok=true; renderModelManager();`,f.context);
  assert.ok(forms.get('mgrEnvWarn').classList.contains('hidden'));
  const pkgHtml=forms.get('mgrPkgGrid').innerHTML;
  for(const title of ['视频换人 & 多参','16MP 超清生图','文生视频 & 首尾帧','Viggle Remake 换人/编辑','RelayVSR ×2 极速超分','RelayVSR ×4 极速超分','SeedVR2 3B 质感超分','SeedVR2 7B Sharp 旗舰超分','H3 3D-Conv v1 潜空间二采','H3 LMS v0.1 锐度潜空间二采','Fun ControlNet-Union v2']){
    assert.ok(pkgHtml.includes(title),title);
  }
  for(const id of ['swap','image','video','remake','upscale_relayvsr','upscale_relayvsr_x4','latent_upscaler','latent_upscaler_lms','controlnet_v2']){
    assert.ok(pkgHtml.includes(`onclick="togglePkg('${id}')"`),id);
  }
  assert.equal(forms.get('mgrDlTotal').textContent,'27.1 GB');
  assert.equal(forms.get('mgrDlCount').textContent,'共 1 个未安装文件（支持断点续传与防残缺校验）');
  const amdHtml=forms.get('mgrCatalogList').innerHTML;
  for(const name of ['Local Image','Image VAE','Qwen INT8','FL2VA INT4','Viggle Edit','RelayVSR']){
    assert.ok(amdHtml.includes(name),name);
  }
  assert.doesNotMatch(amdHtml,/downloadSingleModel\('dit_image_w4a8'\)/);
  for(const id of ['qwen3vl_int8','dit_fl2va_int4','dit_viggle_remake_edit_int4','relayvsr_x2_dit']){
    assert.ok(amdHtml.includes(`downloadSingleModel('${id}')`),id);
  }
  vm.runInContext('toggleAllPkgs();',f.context);
  assert.deepEqual([...vm.runInContext('[...store.mgrPkgs]',f.context)].sort(),
    ['controlnet_v2','image','latent_upscaler','latent_upscaler_lms','remake','swap','upscale_relayvsr','upscale_relayvsr_x4','upscale_seedvr2_3b','upscale_seedvr2_7b','video']);
  vm.runInContext(`mgrPkgs=new Set(['swap','image','video','remake','upscale_relayvsr']); mgrPrec='w4a8';`,f.context);
  getEl('mgrDirInput').value='/models';
  vm.runInContext('callStartTaskWatch=()=>{};',f.context);
  await vm.runInContext('downloadSelectedBundle()',f.context);
  await vm.runInContext(`downloadSingleModel('dit_viggle_remake_edit_int4')`,f.context);
  const bundleCall=calls.find(c=>c.url==='/api/download-bundle');
  assert.ok(bundleCall);
  assert.deepEqual(bundleCall.body.playstyles,['swap','image','video','remake','upscale_relayvsr']);
  assert.equal(bundleCall.body.precision,'w4a8');
  assert.equal(bundleCall.body.download_source,'auto');
  const singleCall=calls.find(c=>c.url==='/api/download-models');
  assert.deepEqual(singleCall.body,{model_ids:['dit_viggle_remake_edit_int4'],download_source:'auto'});
  // Empty inference advertisement no longer hides download precision/options.
  vm.runInContext(`appStatus.env.doctor.capabilities.dit_quant=[]; mgrPkgs=new Set(['video']); mgrPrec='int4'; renderModelManager();`,f.context);
  assert.equal(vm.runInContext('rocmImageFormats().length',f.context),0);
  assert.match(forms.get('mgrPrecSeg').innerHTML,/W4A8/);
  assert.match(forms.get('mgrPrecSeg').innerHTML,/INT8 ConvRot/);
  assert.equal(vm.runInContext('mgrPrec',f.context),'w4a8');
  assert.equal(forms.get('mgrDlBtn').disabled,false);
});

test('ROCm canvas uses H3 Image and isolates restored FaceFix and color match settings',async()=>{
  const f=await fixture(); const forms=new Map(); const buttons=[{},{}];
  const get=id=>{
    if(!forms.has(id)) forms.set(id,{id,value:'auto',checked:true,innerHTML:'',textContent:'',placeholder:'',options:[],selectedOptions:[],dataset:{},style:{},classList:{toggle(){},add(){},remove(){},contains(){return false;}},querySelector:()=>null,querySelectorAll:()=>[],addEventListener(){},getAttribute:()=>'',setAttribute(){}});
    return forms.get(id);
  };
  f.context.document.getElementById=get;
  f.context.document.documentElement={classList:{toggle(){},add(){},remove(){}}};
  f.context.document.querySelector=()=>null;
  f.context.document.querySelectorAll=s=>s.includes('data-val="inpaint"')?buttons:[];
  f.context.window.addEventListener=()=>{};
  f.context.I18n=f.i18n;
  const run=s=>vm.runInContext(s,f.context);
  run(readFrontendScript());
  run(`task='image'; state.image.submode='inpaint'; schedulePreview=()=>{};
    appStatus={env:{doctor:{backend:'rocm',capabilities:{inpaint:true,dit_quant:['int8']}}},
      models:{available_dit:[{role:'image',precision:'int8'},{role:'image',precision:'w4a8'},{role:'ref2va',precision:'int8'}]}};
    Object.assign(state.image,{submode:'inpaint',canvasPath:'底图.png',maskPath:'遮罩.png',maskGrow:4,
      maskFeather:8,maskInvert:true,diffDiffusion:'on',denoise:0.75,facefix:true,colorMatch:'reinhard',lora:'none'});
    updateImgEngineBadge(); syncInpaintField('image','facefix',true);`);
  assert.equal(run('rocmImageModels().length'),1);
  assert.ok(buttons.every(b=>!b.disabled && !b.textContent.includes('FaceFix')));
  for(const prefix of ['b','p']) {
    assert.match(get(prefix+'ImgEngineBadge').textContent,/H3 Image/);
    assert.equal(get(prefix+'iFacefix').checked,false);
    assert.equal(get(prefix+'iFacefix').disabled,true);
  }
  for(const id of ['bImgColorMatch','piColorMatch']) {
    assert.equal(get(id).value,'off'); assert.equal(get(id).disabled,true);
  }
  for(const ui of ['beginner','pro']) {
    const p=run(`mode='${ui}'; buildTaskPayload(true)`);
    assert.equal(p.facefix,false); assert.equal(p.color_match,'off'); assert.equal(p.lora,'none');
    assert.equal(p.canvas_path,'底图.png'); assert.equal(p.mask_path,'遮罩.png');
    assert.equal(p.mask_invert,true); assert.equal(p.mask_grow,4); assert.equal(p.mask_feather,8);
    assert.equal(p.diff_diffusion,'on'); assert.equal(p.denoise,0.75);
  }
  run(`state.image.submode='standard'; updateImgEngineBadge()`);
  assert.equal(run('buildTaskPayload(true).color_match'),'reinhard');
  assert.equal(run('buildTaskPayload(true).mask_path'),'');
  assert.equal(get('piColorMatch').disabled,false);
  run(`state.image.submode='inpaint'; delete appStatus.env.doctor.capabilities.inpaint; updateImgEngineBadge()`);
  assert.ok(buttons.every(b=>b.disabled));
  assert.doesNotMatch(get('bImgEngineBadge').textContent,/Pika/);
  run(`appStatus.env.doctor.backend='cuda'; updateImgEngineBadge(); syncInpaintField('image','facefix',true)`);
  assert.match(get('pImgEngineBadge').textContent,/Ref2VA/);
  assert.equal(get('piFacefix').disabled,false);
  assert.equal(run('buildTaskPayload(true).facefix'),true);
  assert.equal(run('buildTaskPayload(true).color_match'),'reinhard');
});

test('ROCm swap restores duration and start controls without implicit 39 frames',async()=>{
  const f=await fixture(), forms=new Map();
  const makeCls=()=>{const set=new Set();return{set,toggle(c,force){const on=force===undefined?!set.has(c):!!force;if(on)set.add(c);else set.delete(c);return on;},add(...cs){cs.forEach(c=>set.add(c));},remove(...cs){cs.forEach(c=>set.delete(c));},contains(c){return set.has(c);}};};
  const get=id=>{
    if(!forms.has(id)) forms.set(id,{id,value:'',checked:false,textContent:'',innerHTML:'',placeholder:'',title:'',disabled:false,options:[],selectedOptions:[],dataset:{},style:{},classList:makeCls(),
      querySelector:()=>null,querySelectorAll:()=>[],addEventListener(){},getAttribute:()=>'',setAttribute(){},removeAttribute(){}});
    return forms.get(id);
  };
  f.context.document.getElementById=get;
  f.context.document.documentElement={classList:makeCls()};
  f.context.document.querySelector=()=>({after(){},classList:makeCls(),dataset:{}});
  f.context.document.querySelectorAll=()=>[];
  f.context.window.addEventListener=()=>{};
  f.context.setTimeout=()=>1; f.context.clearTimeout=()=>{};
  f.context.I18n=f.i18n;
  const run=s=>vm.runInContext(s,f.context);
  run(readFrontendScript());
  run(`task='swap';
    ['renderSwapDrops','renderSwapExtraList','refreshCompatibilitySelects','renderExtraLoras','renderRefmodLists','syncLatentUpscale','syncSparkReblockReuse','syncChainedUpscale','syncControlField','renderDialList','schedulePreview','updateSwapCustomPreview','_refreshChainedUpscaleUi','refreshOom','updateCli','setSwapCharType'].forEach(n=>{ globalThis[n]=()=>{}; });
    appStatus={env:{doctor:{backend:'rocm',capabilities:{swap:true,swap_engines:['viggle_swap'],swap_cli:'remake-swap',swap_attention:['ck-int8-tiled']}}}};
    setRocmSwapControls(true);`);

  // Restored original controls stay visible in ROCm mode; injected frame inputs stay auto by default.
  const css=read('studio/static/css/components.css');
  const html=read('studio/static/index.html');
  const schema=read('studio/static/js/core/store-schema.js');
  assert.ok(!css.includes('.rocm-swap #bSwapDurWrap'));
  assert.ok(!css.includes('.rocm-swap #pSwapDurWrap'));
  assert.ok(!css.includes('.rocm-swap #pSwapExtraWrap'));
  assert.ok(!html.includes('id="bSwapFrames" value="39"'));
  assert.ok(!html.includes('id="psSwapFrames" value="39"'));
  assert.ok(html.includes('<option value="preview_5s">先试 5 秒（推荐）</option>'));
  assert.ok(html.includes('<option value="full">完整原视频（不限时长）</option>'));
  assert.ok(schema.includes('id="bSwapFrames" value="" placeholder="自动"'));
  assert.ok(schema.includes('id="psSwapFrames" value="" placeholder="自动"'));
  assert.ok(schema.includes('<div class="lbl">输出帧数</div>'));
  assert.ok(schema.includes('<div class="lbl">注意力精度</div>'));

  // Normal default is auto (null), never the legacy implicit 39.
  assert.equal(run('state.swap.frames'), null);
  assert.equal(get('bSwapFrames').value, '');
  assert.equal(get('psSwapFrames').value, '');
  assert.equal(run('state.swap.durMode'), 'preview_5s');
  assert.equal(run('state.swap.startSec'), 0);
  for(const ui of ['beginner','pro']) {
    const p=run(`task='swap';mode='${ui}';buildTaskPayload(true)`);
    assert.equal(p.frames,null,ui);
    assert.equal(p.duration_mode,'preview_5s',ui);
    assert.equal(p.start_sec,0,ui);
  }

  // Duration and start sync both panels and hide/show the start row together.
  run("syncSwapField('dur','full')");
  assert.equal(get('bSwapDur').value,'full');
  assert.equal(get('pSwapDur').value,'full');
  assert.equal(get('bSwapStartWrap').classList.contains('hidden'),true);
  assert.equal(get('pSwapStartWrap').classList.contains('hidden'),true);
  run("syncSwapField('dur','preview_5s');syncSwapField('start',2.5)");
  assert.equal(get('bSwapStartWrap').classList.contains('hidden'),false);
  assert.equal(get('pSwapStartWrap').classList.contains('hidden'),false);
  assert.equal(get('bSwapStart').value,2.5);
  assert.equal(get('pSwapStart').value,2.5);
  const moved=run("task='swap';buildTaskPayload(true)");
  assert.equal(moved.duration_mode,'preview_5s');
  assert.equal(moved.start_sec,2.5);

  // Manual frames are explicit; clearing returns to auto; old API value 39 stays valid.
  run("syncSwapField('frames','39')");
  assert.equal(get('bSwapFrames').value,'39');
  assert.equal(get('psSwapFrames').value,'39');
  for(const ui of ['beginner','pro']) {
    const p=run(`mode='${ui}';buildTaskPayload(true)`);
    assert.equal(p.frames,39,ui);
    assert.equal(p.start_sec,2.5,ui);
  }
  run("syncSwapField('frames','120')");
  assert.equal(run("buildTaskPayload(true).frames"),120);
  run("syncSwapField('frames','107')");
  assert.equal(run("buildTaskPayload(true).frames"),107);
  run("syncSwapField('frames','124')");
  assert.equal(run("buildTaskPayload(true).frames"),124);
  run("syncSwapField('frames','')");
  assert.equal(run('state.swap.frames'),null);
  assert.equal(get('bSwapFrames').value,'');
  assert.equal(get('psSwapFrames').value,'');
  assert.equal(run("buildTaskPayload(true).frames"),null);

  // ROCm upload uses the same start-second boundary rules as the original page.
  run("syncSwapField('start',4.0);applyUploadedFile('swapVid',{path:'/v5.mp4',url:'/u/v5.mp4',orig_name:'v5.mp4',meta:{duration:5.0}});");
  assert.equal(run('state.swap.startSec'),0);
  run("syncSwapField('start',8.0);applyUploadedFile('swapVid',{path:'/v10.mp4',url:'/u/v10.mp4',orig_name:'v10.mp4',meta:{duration:10.0}});");
  assert.equal(run('state.swap.startSec'),4.5);

  // Preview estimation caps at 124 and full follows the source duration; start offsets clamp.
  run("syncSwapField('frames','');state.swap.vidMeta={duration:10.0};syncSwapField('dur','preview_5s');syncSwapField('start',0);");
  assert.match(get('psPinsHint').textContent,/当前片段约 124 帧/);
  run("syncSwapField('start',2);");
  assert.match(get('psPinsHint').textContent,/当前片段约 124 帧/);
  run("syncSwapField('dur','full');");
  assert.match(get('psPinsHint').textContent,/当前片段约 240 帧/);
  run("syncSwapField('dur','preview_5s');state.swap.vidMeta={duration:12.0};syncSwapField('start',10.5);");
  assert.match(get('psPinsHint').textContent,/当前片段约 \d+ 帧/);
  run("state.swap.vidMeta={duration:10.0};syncSwapField('start',2);");

  // History restore keeps duration/start and clears auto frames instead of forcing 39.
  run("applyMetaParamsToWorkspace('swap',{swap_engine:'viggle_swap',role_image:'/r.png',guide_video:'/v.mp4',duration_mode:'full',start_sec:3.5,frames:null});");
  assert.equal(run('state.swap.durMode'),'full');
  assert.equal(run('state.swap.startSec'),3.5);
  assert.equal(run('state.swap.frames'),null);
  assert.equal(get('bSwapFrames').value,'');
  run("applyMetaParamsToWorkspace('swap',{swap_engine:'viggle_swap',role_image:'/r.png',guide_video:'/v.mp4',duration_mode:'preview_5s',start_sec:1.0,frames:39});");
  assert.equal(run('state.swap.durMode'),'preview_5s');
  assert.equal(run('state.swap.startSec'),1);
  assert.equal(run('state.swap.frames'),39);
  assert.equal(get('bSwapFrames').value,'39');
  assert.equal(get('psSwapFrames').value,'39');
  run("applyMetaParamsToWorkspace('swap',{swap_engine:'viggle_swap',role_image:'/r.png',guide_video:'/v.mp4',duration_mode:'preview_5s',start_sec:1.0,frames:120});");
  assert.equal(run('state.swap.frames'),120);
  run("applyMetaParamsToWorkspace('swap',{swap_engine:'viggle_swap',role_image:'/r.png',guide_video:'/v.mp4',duration_mode:'preview_5s',start_sec:1.0,frames:107});");
  assert.equal(run('state.swap.frames'),107);
  run("applyMetaParamsToWorkspace('swap',{swap_engine:'viggle_swap',role_image:'/r.png',guide_video:'/v.mp4',duration_mode:'preview_5s',start_sec:1.0,frames:124});");
  assert.equal(run('state.swap.frames'),124);

  // Multi-route ROCm limits: Ref2VA 1..9 refs (8 extra), Edit 1..16 (15 extra),
  // Viggle Swap stays single-reference; all share duration/start/frame payload.
  run("appStatus.env.doctor.capabilities.swap_engines=['ref2va','viggle_swap','viggle_edit'];");
  run("syncSwapField('dur','preview_5s');syncSwapField('start',2);syncSwapField('frames','');");
  assert.equal(run("setSwapEngine('ref2va',{preserveMp:true,preserveCkpt:true,silent:true});swapExtraRefLimit()"),8);
  assert.equal(get('pSwapExtraWrap').classList.contains('hidden'),false);
  assert.equal(get('bSwapExtraWrap').classList.contains('hidden'),false);
  assert.equal(get('bSwapPinsRow').classList.contains('hidden'),true);
  assert.equal(get('psPinsRow').classList.contains('hidden'),true);
  run("state.swap.extraRefs=[];for(let i=0;i<10;i++)applyUploadedFile('swapExtra',{path:'/r'+(i+2)+'.png',url:'/u'+(i+2),name:'r'+(i+2)+'.png',orig_name:'r'+(i+2)+'.png'});");
  assert.equal(run('state.swap.extraRefs.length'),8);
  for(const ui of ['beginner','pro']) {
    const p=run(`task='swap';mode='${ui}';buildTaskPayload(true)`);
    assert.equal(p.swap_engine,'ref2va',ui);
    assert.equal(p.extra_ref_images.length,8,ui);
    assert.equal(p.pins,'',ui);
    assert.equal(p.frames,null,ui);
    assert.equal(p.duration_mode,'preview_5s',ui);
    assert.equal(p.start_sec,2,ui);
  }
  run("setSwapEngine('viggle_edit',{preserveMp:true,preserveCkpt:true,silent:true});syncSwapField('pins','0,1');");
  assert.equal(run('swapExtraRefLimit()'),15);
  assert.equal(get('pSwapExtraWrap').classList.contains('hidden'),false);
  assert.equal(get('bSwapExtraWrap').classList.contains('hidden'),false);
  assert.equal(get('bSwapPinsRow').classList.contains('hidden'),false);
  assert.equal(get('psPinsRow').classList.contains('hidden'),false);
  run("state.swap.extraRefs=[];for(let i=0;i<17;i++)applyUploadedFile('swapExtra',{path:'/e'+(i+2)+'.png',url:'/ue'+(i+2),name:'e'+(i+2)+'.png',orig_name:'e'+(i+2)+'.png'});state.swap.customPrompt='Edit the clip.';");
  assert.equal(run('state.swap.extraRefs.length'),15);
  for(const ui of ['beginner','pro']) {
    const p=run(`task='swap';mode='${ui}';buildTaskPayload(true)`);
    assert.equal(p.swap_engine,'viggle_edit',ui);
    assert.equal(p.extra_ref_images.length,15,ui);
    assert.equal(p.pins,'0,1',ui);
    assert.equal(p.frames,null,ui);
    assert.equal(p.duration_mode,'preview_5s',ui);
    assert.equal(p.start_sec,2,ui);
  }
  run("setSwapEngine('viggle_swap',{preserveMp:true,preserveCkpt:true,silent:true});");
  assert.equal(run('swapExtraRefLimit()'),0);
  assert.equal(get('pSwapExtraWrap').classList.contains('hidden'),true);
  assert.equal(get('bSwapExtraWrap').classList.contains('hidden'),true);
  assert.equal(get('bSwapPinsRow').classList.contains('hidden'),true);
  assert.equal(get('psPinsRow').classList.contains('hidden'),true);
  run("state.swap.extraRefs=[];applyUploadedFile('swapExtra',{path:'/s.png',url:'/us.png',name:'s.png',orig_name:'s.png'});");
  assert.equal(run('state.swap.extraRefs.length'),0);
  for(const ui of ['beginner','pro']) {
    const p=run(`task='swap';mode='${ui}';buildTaskPayload(true)`);
    assert.equal(p.swap_engine,'viggle_swap',ui);
    assert.equal(p.extra_ref_images.length,0,ui);
    assert.equal(p.pins,'',ui);
    assert.equal(p.frames,null,ui);
  }
});

test('ROCm video acceleration shares both forms and keeps Turbo separate from TeaCache',async()=>{
  const f=await fixture(), forms=new Map();
  const makeCls=()=>{const set=new Set();return{set,toggle(c,force){const on=force===undefined?!set.has(c):!!force;if(on)set.add(c);else set.delete(c);this.hidden=on;return on;},add(...cs){cs.forEach(c=>set.add(c));},remove(...cs){cs.forEach(c=>set.delete(c));},contains(c){return set.has(c);}};};
  const get=id=>{
    if(!forms.has(id)) forms.set(id,{id,value:'',innerHTML:'',textContent:'',placeholder:'',disabled:false,options:[],selectedOptions:[],dataset:{},style:{},classList:makeCls(),querySelector:()=>null,querySelectorAll:()=>[],addEventListener(){},getAttribute:()=>'',setAttribute(){}});
    return forms.get(id);
  };
  f.context.document.getElementById=get;
  f.context.document.documentElement={classList:makeCls()};
  f.context.document.querySelector=()=>null;
  f.context.document.querySelectorAll=()=>[];
  f.context.window.addEventListener=()=>{};
  f.context.I18n=f.i18n;
  f.context.Option=class{constructor(text,value){this.textContent=text;this.value=value;this.dataset={};this.disabled=false;this.hidden=false;}};
  const run=s=>vm.runInContext(s,f.context);
  run(readFrontendScript());
  const file='nested/minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors';
  get('pvCkpt').value='auto'; get('pvSteps').value='25'; get('pvShift').value='6/3';
  get('pvCfg').value='2'; get('pvNeg').value='fog';
  run(`task='video'; schedulePreview=()=>{}; state.video.submode='standard';
       appStatus={env:{doctor:{backend:'rocm',capabilities:{video:true,text_to_video:true}}},models:{rocm_lightx2v:['${file}']}};
       syncRocmAcceleration()`);
  assert.ok(get('pvRocmAccelBox').classList.hidden);
  run(`Object.assign(appStatus.env.doctor.capabilities,{video_step_cache:['off','tea'],video_lightx2v_fl2va_8step:true});syncRocmAcceleration()`);
  assert.match(get('bvRocmAccel').innerHTML,/768p/);
  assert.equal(run('buildTaskPayload(true).lora'),'none');
  run(`selectRocmAcceleration('${file}')`);
  assert.equal(get('pvSteps').value,'8'); assert.equal(get('pvSteps').disabled,true);
  get('bvRocmValue').value='0.8';run(`tuneRocmAcceleration(document.getElementById('bvRocmValue'))`);
  assert.equal(get('pvRocmValue').value,'0.8');
  for(const ui of ['pro','beginner']) {
    const p=run(`mode='${ui}'; buildTaskPayload(true)`);
    assert.equal(p.lora,file);assert.equal(p.lora_mode,'branch');assert.equal(p.lora_strength,0.8);
    assert.equal(p.steps,8);assert.equal(p.step_cache,'off');assert.equal(p.step_cache_thresh,null);
    assert.equal(p.prompt_neg,'');assert.equal(p.shift,'6/3');assert.equal(p.cfg,1);
  }
  assert.doesNotMatch(get('bvRocmAccel').innerHTML,/sol:/);
  run(`Object.assign(appStatus.env.doctor,{gpu_arch:'gfx1100',tela_caps:{rocm_ck_sol_tiled:true}});syncRocmAcceleration()`);
  assert.match(get('pvRocmAccel').innerHTML,/sol:/);
  run(`selectRocmAcceleration('sol:${file}')`);
  assert.equal(get('pvRocmAccel').value,'sol:'+file);
  for (const ui of ['pro','beginner']) {
    const p=run(`mode='${ui}';buildTaskPayload(true)`);
    assert.equal(p.rocm_lightx_sol,true);assert.equal(p.attn_quant,'auto');
  }
  run(`selectRocmAcceleration('${file}')`);
  assert.equal(run('buildTaskPayload(true).rocm_lightx_sol'),undefined);
  run(`restoreRocmAcceleration({lora:'${file}',rocm_lightx_sol:true})`);
  assert.equal(get('bvRocmAccel').value,'sol:'+file);
  run(`selectRocmAcceleration('tea')`);
  assert.equal(run('buildTaskPayload(true).rocm_lightx_sol'),undefined);
  assert.equal(get('pvSteps').value,'25');assert.equal(get('pvNeg').value,'fog');assert.equal(get('pvCfg').value,'2');
  assert.equal(run('buildTaskPayload(true).step_cache_thresh'),0.15);
  get('pvRocmValue').value='0.12';run(`tuneRocmAcceleration(document.getElementById('pvRocmValue'))`);
  assert.equal(run('buildTaskPayload(true).step_cache_thresh'),0.12);
  assert.equal(run('buildTaskPayload(true).lora'),'none');
  run(`selectRocmAcceleration('${file}');state.video.submode='multiref';syncRocmAcceleration()`);
  assert.equal(get('pvRocmAccel').value,'off');assert.equal(get('pvSteps').value,'25');
  assert.doesNotMatch(get('pvRocmAccel').innerHTML,/768p/);
  const pika='nested/pika_h3_flex_ref2va_v1_bf16.safetensors';
  run(`appStatus.models.rocm_pika=['${pika}']; syncRocmAcceleration()`);
  assert.doesNotMatch(get('pvRocmAccel').innerHTML,/Pika/);
  run(`appStatus.env.doctor.capabilities.video_pika_ref2va_6step=true;syncRocmAcceleration()`);
  assert.match(get('pvRocmAccel').innerHTML,/Pika Flex/);
  run(`selectRocmAcceleration('${pika}')`);
  assert.equal(get('pvSteps').value,'6');assert.equal(get('pvSampler').value,'lcm');
  for(const ui of ['pro','beginner']) {
    const p=run(`mode='${ui}';buildTaskPayload(true)`);
    assert.equal(p.lora,pika);assert.equal(p.steps,6);assert.equal(p.sampler,'lcm');
    assert.equal(p.cfg,1);assert.equal(p.shift,'12/3');assert.equal(p.step_cache,'off');
  }
  run(`state.video.submode='standard';syncRocmAcceleration()`);
  assert.equal(get('pvSteps').value,'25');assert.equal(get('pvRocmAccel').value,'off');
  assert.doesNotMatch(get('pvRocmAccel').innerHTML,/Pika/);
  run(`state.video.submode='multiref';restoreRocmAcceleration({lora:'auto_pika',lora_strength:0.9})`);
  assert.equal(run('buildTaskPayload(true).lora'),pika);
  run(`selectRocmAcceleration('off')`);
  assert.equal(get('pvSampler').value,'euler');assert.equal(get('pvShift').value,'6/3');
  run(`state.video.submode='standard';appStatus.models.rocm_lightx2v=[];restoreRocmAcceleration({lora:'${file}',steps:8})`);
  assert.equal(run('buildTaskPayload(true).lora'),file);
  run(`selectRocmAcceleration('off');appStatus.env.doctor.backend='cuda'`);
  assert.equal(run('Object.keys(rocmSamplingParams()).length'),0);
});

test('video history separates requested SOL and engine metrics without replaying them',async()=>{
  const f=await fixture();
  f.context.document.documentElement={classList:{toggle(){},add(){},remove(){}}};
  f.context.window.addEventListener=()=>{};
  f.context.I18n=f.i18n;
  const run=s=>vm.runInContext(s,f.context);
  run(readFrontendScript());
  const old=run(`_historyParamsTableHtml({rocm_lightx_sol:true,attn_quant:'auto',shift:'6/3'})`);
  assert.match(old,/rocm_lightx_sol/);assert.match(old,/attn_quant/);assert.match(old,/6\/3/);
  assert.doesNotMatch(old,/ck-sol-tiled/);
  const html=run(`_historyParamsTableHtml({steps:8},{attention:'ck-sol-tiled',vae_ck_int8:false,step_s:[52,53],total_s:612.6,prompt:'private',gemm:'<b>'})`);
  assert.match(html,/ROCm · attention/);assert.match(html,/ck-sol-tiled/);assert.match(html,/vae_ck_int8/);
  assert.doesNotMatch(run(`_historyParamsTableHtml({steps:8},{sample_mean_lora_ms:23450})`),/23450/);
  assert.doesNotMatch(run(`_historyParamsTableHtml({steps:8},{gpu_samples_verified:true,sample_mean_lora_ms:78.5})`),/78\.5/);
  assert.match(run(`_historyParamsTableHtml({steps:8},{gpu_event_capture:false})`),/gpu_event_capture.*false/);
  const slot=run(`_historyParamsTableHtml({steps:8},{resident_limit:41,preloaded:42,stream_slot:true,block_loads:71})`);
  assert.match(slot,/resident_limit.*41.*preloaded.*42.*stream_slot.*true.*block_loads.*71/);
  assert.doesNotMatch(old,/stream_slot/);
  assert.match(html,/52, 53/);assert.match(html,/612\.6/);assert.doesNotMatch(html,/private|<b>/);
});

test('ROCm single route configures accelerated LightX, CZX and Taylor without kernel controls',async()=>{
  const f=await fixture(),forms=new Map();
  const makeCls=()=>{const set=new Set();return{set,toggle(c,force){const on=force===undefined?!set.has(c):!!force;if(on)set.add(c);else set.delete(c);this.hidden=on;return on;},add(...cs){cs.forEach(c=>set.add(c));},remove(...cs){cs.forEach(c=>set.delete(c));},contains(c){return set.has(c);}};};
  const get=id=>{
    if(!forms.has(id)) forms.set(id,{id,value:'',innerHTML:'',textContent:'',placeholder:'',disabled:false,options:[],selectedOptions:[],dataset:{},style:{},classList:makeCls(),querySelector:()=>null,querySelectorAll:()=>[],addEventListener(){},getAttribute:()=>'',setAttribute(){}});
    return forms.get(id);
  };
  f.context.document.getElementById=get;
  f.context.document.documentElement={classList:makeCls()};
  f.context.document.querySelector=()=>null;
  f.context.document.querySelectorAll=()=>[];
  f.context.window.addEventListener=()=>{};
  f.context.I18n=f.i18n;
  f.context.Option=class{constructor(text,value){this.textContent=text;this.value=value;this.dataset={};this.disabled=false;this.hidden=false;}};
  const run=s=>vm.runInContext(s,f.context);
  run(readFrontendScript());
  const file='minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors';
  get('pvCkpt').value='auto'; get('pvSteps').value='25';get('pvCfg').value='1';
  run(`task='video';schedulePreview=()=>{};state.video.submode='standard';
    appStatus={env:{doctor:{backend:'rocm',gpu_arch:'gfx1100',tela_caps:{rocm_ck_sol_tiled:true},
    capabilities:{video:true,text_to_video:true,video_lightx2v_fl2va_8step:true,video_step_cache:['off','tea','taylor'],
    video_czx15:true,video_lightx_fast:true}}},models:{rocm_lightx2v:['${file}']}};
    syncRocmAcceleration()`);
  assert.doesNotMatch(read('studio/static/index.html'),/Rocm(?:Vae|Wmma|Sol|Alpha)Box/);
  assert.match(get('pvRocmAccel').innerHTML,/fast:/);
  assert.match(get('bvRocmAccel').innerHTML,/czx15/);
  const pika='pika_h3_flex_ref2va_v1_bf16.safetensors';
  assert.doesNotMatch(get('pvRocmAccel').innerHTML,/fast:czx15/);
  run(`appStatus.models.rocm_pika=['${pika}'];Object.assign(appStatus.env.doctor.capabilities,{
    video_czx15_fast:true,video_pika_ref2va_6step:true,video_pika_fast:true,
    video_attention:['ck-sol-tiled','ck-int8-tiled'],reference_to_video:true});syncRocmAcceleration()`);
  assert.match(get('bvRocmAccel').innerHTML,/fast:czx15/);
  for(const ui of ['pro','beginner']){
    run(`mode='${ui}';selectRocmAcceleration('fast:${file}')`);
    let p=run(`buildTaskPayload(true)`);
    assert.equal(p.rocm_video_preset,'lightx-fast');assert.equal(p.lora,file);
    assert.equal(p.rocm_lora_wmma,undefined);assert.equal(p.rocm_vae_ck,undefined);
    assert.equal(p.step_cache,'off');assert.equal(p.steps,8);assert.equal(p.shift,'6/3');
    run(`selectRocmAcceleration('czx15')`);
    p=run('buildTaskPayload(true)');assert.equal(p.rocm_video_preset,'czx15');
    assert.equal(p.steps,15);assert.equal(p.lora,'none');assert.equal(p.shift,'12/3');
    assert.equal(p.rocm_lightx_sol,undefined);assert.equal(p.cfg,1);assert.equal(p.step_cache,'off');
    run(`selectRocmAcceleration('fast:czx15')`);
    p=run('buildTaskPayload(true)');assert.equal(p.rocm_video_preset,'czx15-fast');
    assert.equal(p.steps,15);assert.equal(p.sampler,'euler');assert.equal(p.lora,'none');assert.equal(p.attn_quant,'auto');
    run(`restoreRocmAcceleration({rocm_video_preset:'czx15-fast',lora:'none'})`);
    assert.equal(get('pvRocmAccel').value,'fast:czx15');
    run(`state.video.submode='multiref';syncRocmAcceleration()`);
    assert.match(get('bvRocmAccel').innerHTML,/fast:pika_h3/);
    run(`selectRocmAcceleration('fast:${pika}')`);
    p=run('buildTaskPayload(true)');assert.equal(p.rocm_video_preset,'pika-fast');
    assert.equal(p.steps,6);assert.equal(p.sampler,'lcm');assert.equal(p.shift,'12/3');assert.equal(p.lora,pika);
    run(`restoreRocmAcceleration({rocm_video_preset:'pika-fast',lora:'auto_pika'})`);
    assert.equal(get('bvRocmAccel').value,'fast:'+pika);
    run(`state.video.submode='standard';syncRocmAcceleration()`);
    assert.equal(get('pvRocmAccel').value,'off');
    run(`selectRocmAcceleration('taylor')`);
    p=run('buildTaskPayload(true)');assert.equal(p.step_cache,'taylor');assert.equal(p.step_cache_alpha,-0.15);
    assert.equal(p.rocm_video_preset,undefined);assert.equal(p.lora,'none');assert.equal(get('pvSteps').value,'25');
  }
  run(`restoreRocmAcceleration({lora:'${file}',rocm_video_preset:'lightx-fast'})`);
  assert.equal(get('pvRocmAccel').value,'fast:'+file);
  run(`restoreRocmAcceleration({lora:'none',rocm_video_preset:'czx15'})`);
  assert.equal(get('bvRocmAccel').value,'czx15');
  run(`state.video.submode='multiref';syncRocmAcceleration()`);
  assert.equal(get('pvRocmAccel').value,'off');assert.doesNotMatch(get('pvRocmAccel').innerHTML,/czx15|fast:minimax/);
  run(`state.video.submode='standard';appStatus.env.doctor.gpu_arch='gfx1030';syncRocmAcceleration()`);
  assert.doesNotMatch(get('pvRocmAccel').innerHTML,/fast:|sol:/);
});


test('video inpaint copy has English and Traditional Chinese entries', async () => {
  const load = locale => JSON.parse(read('studio/static/locales/' + locale + '.json'));
  const en = load('en'), cn = load('zh-CN'), tw = load('zh-TW');
  assert.deepEqual(Object.keys(tw).sort(), Object.keys(cn).sort());
  const keys = [
    '当前 ROCm 设备不是 gfx1100，视频局部重绘不可用；其他工作流不受影响。',
    '当前 ROCm 引擎未声明视频局部重绘能力（video_inpaint），请更新 gfx1100 引擎。',
    'ROCm · 视频局部重绘：基于原视频底板（--canvas）与遮罩（--mask）局部替换，保留原音轨或选择 AI 生成、静音。',
    'ROCm 视频局部重绘不支持 FaceFix，请关闭局部精修。',
  ];
  for (const key of keys) {
    assert.ok(en[key] && !/[㐀-鿿]/.test(en[key]), key);
    assert.equal(cn[key], key);
    assert.ok(tw[key] && tw[key] !== key, key);
  }
  const f = await fixture('en');
  assert.equal(f.i18n.text(keys[1]), en[keys[1]]);
  assert.equal(f.i18n.text(keys[2]), en[keys[2]]);
});

test('video inpaint FaceFix copy has English and Traditional Chinese entries', async () => {
  const load = locale => JSON.parse(read('studio/static/locales/' + locale + '.json'));
  const en = load('en'), cn = load('zh-CN'), tw = load('zh-TW');
  assert.deepEqual(Object.keys(tw).sort(), Object.keys(cn).sort());
  const expected = {
    '当前 ROCm 引擎未声明视频局部重绘 FaceFix 能力（video_inpaint_facefix），请更新 gfx1100 引擎。':
      'The ROCm engine does not advertise video inpaint FaceFix capability (video_inpaint_facefix); update the gfx1100 engine.',
    '当前 ROCm 设备不是 gfx1100，视频局部重绘 FaceFix 不可用；其他工作流不受影响。':
      'The current ROCm device is not gfx1100; video inpaint FaceFix is unavailable. Other workflows are unaffected.',
    'FaceFix 局部精修仅在视频局部重绘子模式可用。':
      'FaceFix is only available in the video inpaint submode.',
    'FaceFix 局部精修尚未在真实 gfx1100 设备上实机验证。':
      'FaceFix has not yet been device-validated on a real gfx1100.',
    'FaceFix 局部精修不可用。': 'FaceFix is unavailable.',
    '当前 ROCm 引擎仅视频局部重绘支持 FaceFix，图像局部重绘不支持。':
      'The current ROCm engine supports FaceFix only for video inpaint; image inpaint does not support it.',
    '当前 ROCm 引擎未声明视频局部重绘 FaceFix 能力（video_inpaint_facefix），请更新 gfx1100 引擎或关闭局部精修。':
      'The ROCm engine does not advertise video inpaint FaceFix capability (video_inpaint_facefix); update the gfx1100 engine or disable FaceFix.',
    '启用 FaceFix 局部精修必须上传显式黑白遮罩 (--mask)，不支持空遮罩或 --mask off/none。':
      'FaceFix requires an explicit B&W mask (--mask); empty masks and --mask off/none are not supported.',
    'ROCm 视频局部重绘 FaceFix 不支持显式 megapixels（引擎固定按 0.26MP 最小重绘网格渲染），请移除该参数。':
      'ROCm video inpaint FaceFix does not support explicit megapixels (the engine uses a fixed 0.26 MP minimum render grid); remove this parameter.',
  };
  for (const [key, value] of Object.entries(expected)) {
    assert.equal(en[key], value, key);
    assert.equal(cn[key], key, key);
    assert.equal(typeof tw[key], 'string', key);
    assert.ok(tw[key] && tw[key] !== key, key);
  }
  const f = await fixture('en');
  assert.equal(f.i18n.text('FaceFix 局部精修仅在视频局部重绘子模式可用。'),
    expected['FaceFix 局部精修仅在视频局部重绘子模式可用。']);
});

test('ROCm lossless dub messages translate in en and stay symmetric across zh-CN/zh-TW',async()=>{
  const f=await fixture('en');
  const en=JSON.parse(read('studio/static/locales/en.json'));
  const zhCn=JSON.parse(read('studio/static/locales/zh-CN.json'));
  const zhTw=JSON.parse(read('studio/static/locales/zh-TW.json'));
  const expected={
    '当前 ROCm 引擎不支持视频无损配音（需要 gfx1100 引擎声明 video_dub）。':
      'The current ROCm engine does not support lossless video dubbing (a gfx1100 engine declaring video_dub is required).',
    '视频无损配音 · 24 fps · -c:v copy 无损复用原视频画面，仅重新生成 32kHz 双声道音轨（替换原音轨）。':
      'Lossless video dubbing · 24 fps · -c:v copy reuses source video frames losslessly and only regenerates a 32kHz stereo audio track (replacing the original audio).',
    '该能力尚未在真实 gfx1100 设备上实机验证。':
      'This capability has not yet been device-validated on a real gfx1100.',
    'ROCm 无损配音仅支持本地 MP4/MOV 源视频（.mp4/.mov/.m4v）。':
      'ROCm lossless dubbing only supports local MP4/MOV source videos (.mp4/.mov/.m4v).',
    '无损配音需要生成新音轨，请将音频模式设为 AI 生成音轨 (generate)。':
      'Lossless dubbing generates a new audio track; set the audio mode to AI-generated audio (generate).',
  };
  for(const [zh,translated] of Object.entries(expected)){
    assert.equal(en[zh],translated);
    assert.ok(Object.hasOwn(zhCn,zh),zh);
    assert.ok(Object.hasOwn(zhTw,zh),zh);
    assert.equal(f.i18n.text(zh),translated,zh);
    assert.equal(zhCn[zh],zh);
    assert.notEqual(zhTw[zh],zh);
  }
  assert.equal(f.i18n.text('视频无损配音'),'Lossless video dubbing');
  assert.equal(f.i18n.text('引擎不支持视频无损配音'),'engine does not support lossless video dubbing');
  assert.equal(f.i18n.text('该能力尚未在真实'),'This capability has not yet been');
  assert.equal(f.i18n.text('请将音频模式设为'),'set the audio mode to');
});

test('ROCm SeedVR2 messages translate in en and stay symmetric across zh-CN/zh-TW',async()=>{
  const f=await fixture('en');
  const en=JSON.parse(read('studio/static/locales/en.json'));
  const zhCn=JSON.parse(read('studio/static/locales/zh-CN.json'));
  const zhTw=JSON.parse(read('studio/static/locales/zh-TW.json'));
  const expected={
    '当前 ROCm 引擎未声明 SeedVR2 3B 独立视频超分能力（video_upscale.seedvr2 / seedvr2_models / seedvr2_scales），请更新引擎或改用 RelayVSR。':
      'The current ROCm engine does not declare SeedVR2 3B standalone video upscaling (video_upscale.seedvr2 / seedvr2_models / seedvr2_scales); update the engine or switch to RelayVSR.',
    'ROCm 独立视频超分仅支持 SeedVR2 3B，不支持 SeedVR2 7B Sharp；请改用 SeedVR2 3B。':
      'ROCm standalone video upscaling only supports SeedVR2 3B, not SeedVR2 7B Sharp; switch to SeedVR2 3B.',
    '缺少 SeedVR2 3B 主权重或 EMA VAE，未下载前不可用。':
      'SeedVR2 3B main weights or EMA VAE are missing; unavailable until downloaded.',
    'ROCm SeedVR2 3B 仅支持 2× 超分倍率，请设为 2×。':
      'ROCm SeedVR2 3B only supports 2× upscaling; set scale to 2×.',
    '预压制 INT8 的 SeedVR2 权重不支持 BF16，请使用 INT8。':
      'Pre-quantized INT8 SeedVR2 weights do not support BF16; use INT8.',
    '当前 ROCm 引擎未声明 RelayVSR 独立视频超分能力（video_upscale.models 需包含 relayvsr）；可改用 SeedVR2 3B 或更新引擎。':
      'The current ROCm engine does not declare standalone RelayVSR video upscaling (video_upscale.models must include relayvsr); switch to SeedVR2 3B or update the engine.',
  };
  for(const [zh,translated] of Object.entries(expected)){
    assert.equal(en[zh],translated);
    assert.ok(Object.hasOwn(zhCn,zh),zh);
    assert.ok(Object.hasOwn(zhTw,zh),zh);
    assert.equal(f.i18n.text(zh),translated,zh);
    assert.equal(zhCn[zh],zh);
    assert.notEqual(zhTw[zh],zh);
  }
});

test('ROCm SeedVR2 still-image messages translate in en and stay symmetric across zh-CN/zh-TW',async()=>{
  const f=await fixture('en');
  const en=JSON.parse(read('studio/static/locales/en.json'));
  const zhCn=JSON.parse(read('studio/static/locales/zh-CN.json'));
  const zhTw=JSON.parse(read('studio/static/locales/zh-TW.json'));
  const expected={
    'ROCm 图像超分仅支持 SeedVR2 3B，RelayVSR 不支持图片输入':
      'ROCm image upscaling only supports SeedVR2 3B; RelayVSR does not support image input',
    'ROCm RelayVSR 独立超分仅支持视频输入（MP4 / MOV / MKV / WEBM / AVI），不支持图片；图片超分请改用 SeedVR2 3B 或 CUDA 版。':
      'ROCm RelayVSR standalone upscaling only supports video input (MP4 / MOV / MKV / WEBM / AVI), not images; use SeedVR2 3B or CUDA for image upscaling.',
    '当前 ROCm 引擎未声明 SeedVR2 3B 静态图像超分能力（seedvr2_image）':
      'The current ROCm engine does not declare SeedVR2 3B still-image upscaling (seedvr2_image)',
    '当前输入图像格式不支持 SeedVR2 3B 图像超分（仅支持 PNG / JPG / JPEG / WebP）':
      'The current input image format is not supported for SeedVR2 3B image upscaling (PNG / JPG / JPEG / WebP only)',
    'ROCm 独立图像超分仅支持 SeedVR2 3B，不支持 SeedVR2 7B Sharp；请改用 SeedVR2 3B。':
      'ROCm standalone image upscaling only supports SeedVR2 3B, not SeedVR2 7B Sharp; switch to SeedVR2 3B.',
    'SeedVR2 单帧图像超分不使用视频编码或时序参数':
      'SeedVR2 single-frame image upscaling does not use video encoding or temporal parameters',
  };
  for(const [zh,translated] of Object.entries(expected)){
    assert.equal(en[zh],translated);
    assert.ok(Object.hasOwn(zhCn,zh),zh);
    assert.ok(Object.hasOwn(zhTw,zh),zh);
    assert.equal(f.i18n.text(zh),translated,zh);
    assert.equal(zhCn[zh],zh);
    assert.notEqual(zhTw[zh],zh);
  }
});

test('ROCm chained upscale messages translate in en and stay symmetric across zh-CN/zh-TW',async()=>{
  const f=await fixture('en');
  const en=JSON.parse(read('studio/static/locales/en.json'));
  const zhCn=JSON.parse(read('studio/static/locales/zh-CN.json'));
  const zhTw=JSON.parse(read('studio/static/locales/zh-TW.json'));
  const expected={
    '当前 ROCm 引擎未声明串联像素超分能力（video_upscale.chained），请更新引擎或关闭 --upscaler。':
      'The current ROCm engine does not declare chained pixel upscaling (video_upscale.chained); update the engine or disable --upscaler.',
    '当前 ROCm 引擎未声明可用的串联超分模型/倍率（chained_models / chained_upscalers），请更新引擎。':
      'The current ROCm engine does not declare an available chained upscaling model/scale (chained_models / chained_upscalers); update the engine.',
    'ROCm 串联超分仅支持 RelayVSR ×2/×4 与 SeedVR2 3B ×2，不支持 SeedVR2 7B Sharp（seedvr2-7b）；请改用 SeedVR2 3B 或 RelayVSR。':
      'ROCm chained upscaling only supports RelayVSR ×2/×4 and SeedVR2 3B ×2, not SeedVR2 7B Sharp (seedvr2-7b); switch to SeedVR2 3B or RelayVSR.',
    '像素超分（--upscaler）与潜空间二采（--latent-upscaler）互斥，请关闭其中一个。':
      'Pixel upscaling (--upscaler) and latent upscaling (--latent-upscaler) are mutually exclusive; disable one of them.',
    'ROCm 视频暂不支持全图调色，请关闭。':
      'ROCm video does not yet support global color matching; disable it.',
    '预压制 INT8 超分权重不支持 BF16，请使用 INT8。':
      'Pre-quantized INT8 upscaling weights do not support BF16; use INT8.',
    '缺少 RelayVSR 主权重或配套 Flash VAE，未下载前不可用。':
      'RelayVSR main weights or matching Flash VAE are missing; unavailable until downloaded.',
    '已关闭像素超分：潜空间二采与像素超分互斥':
      'Pixel upscaling disabled: latent upscaling and pixel upscaling are mutually exclusive'
  };
  for(const [zh,translated] of Object.entries(expected)){
    assert.equal(en[zh],translated);
    assert.ok(Object.hasOwn(zhCn,zh),zh);
    assert.ok(Object.hasOwn(zhTw,zh),zh);
    assert.equal(f.i18n.text(zh),translated,zh);
    assert.equal(zhCn[zh],zh);
    assert.notEqual(zhTw[zh],zh);
  }
  assert.equal(f.i18n.text('串联超分'),'chained upscaling');
  assert.equal(f.i18n.text('像素超分与潜空间二采互斥'),'pixel upscaling and latent upscaling are mutually exclusive');
});

test('ROCm RelayVSR still-image messages translate in en and stay symmetric across zh-CN/zh-TW',async()=>{
  const f=await fixture('en');
  const en=JSON.parse(read('studio/static/locales/en.json'));
  const zhCn=JSON.parse(read('studio/static/locales/zh-CN.json'));
  const zhTw=JSON.parse(read('studio/static/locales/zh-TW.json'));
  const expected={
    '当前 ROCm 引擎仅支持视频输入的超分（未声明 RelayVSR 静态图像超分能力 image/relayvsr_image）；图片超分请更新引擎或改用 SeedVR2 3B / CUDA 版。':
      'The current ROCm engine only supports video input upscaling (RelayVSR still-image capability image/relayvsr_image is not declared); update the engine or use SeedVR2 3B / CUDA for images.',
    '当前输入图像格式不支持 RelayVSR 图像超分（仅支持 PNG / JPG / JPEG / WebP）':
      'The current input image format is not supported by RelayVSR image upscaling (PNG / JPG / JPEG / WebP only)',
    '缺少 RelayVSR ×2 主权重或 VAE，未下载前不可用。':
      'RelayVSR ×2 main weights or VAE are missing; unavailable until downloaded.',
    '缺少 RelayVSR ×4 主权重或 VAE，未下载前不可用。':
      'RelayVSR ×4 main weights or VAE are missing; unavailable until downloaded.',
    '预压制 INT8 的 RelayVSR 权重不支持 BF16，请使用 INT8。':
      'Pre-quantized INT8 RelayVSR weights do not support BF16; use INT8.',
    'RelayVSR 单帧图像超分不使用视频编码或时序参数':
      'RelayVSR single-frame image upscaling does not use video encoding or temporal parameters',
    'ROCm 独立图像超分仅支持 RelayVSR 与 SeedVR2 3B，不支持 7B Sharp':
      'ROCm standalone image upscaling only supports RelayVSR and SeedVR2 3B, not 7B Sharp',
    '当前 ROCm 引擎未声明 RelayVSR 独立图像超分能力（video_upscale.models 需包含 relayvsr）；可改用 SeedVR2 3B 或更新引擎。':
      'The current ROCm engine does not declare standalone RelayVSR image upscaling (video_upscale.models must include relayvsr); switch to SeedVR2 3B or update the engine.'
  };
  for(const [zh,translated] of Object.entries(expected)){
    assert.equal(en[zh],translated);
    assert.ok(Object.hasOwn(zhCn,zh),zh);
    assert.ok(Object.hasOwn(zhTw,zh),zh);
    assert.equal(f.i18n.text(zh),translated,zh);
    assert.equal(zhCn[zh],zh);
    assert.notEqual(zhTw[zh],zh);
  }
  assert.equal(f.i18n.text('图像超分倍率'),'image upscaling scale');
});
