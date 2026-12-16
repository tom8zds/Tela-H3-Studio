# ROCm 图像与视频引擎适配

此分支在 [panxxpan/Tela-H3-Studio](https://github.com/panxxpan/Tela-H3-Studio) v0.4.14（`7f4cb79`）上开发。保留上游的版权声明与 [许可证](../LICENSE)。`main` 跟踪上游，AMD 适配在 `feat/rocm-engine` 独立维护。请使用 Git 管理这个副本，避免将上游发行包直接解压到已适配的目录。

## 运行边界

Studio 提供界面与任务队列，`bin/tela.exe` 提供推理。AMD 路径使用独立构建的 Rust + HIP 程序，Studio 的运行环境不承担模型推理。支持 `capabilities.studio_session=1` 的引擎默认保持一个本地 `tela.exe --studio-session` 子进程。未提供该能力或关闭常驻时沿用单次 `render`。

目标验证环境为 Windows x64、Radeon RX 7900 GRE 和 ROCm 10.2。请将适配的引擎放在独立的测试目录中，保留现有安装和模型。引擎、模型、运行库、用户配置及生成内容均不随此分支分发。

```powershell
.\bin\tela.exe --version
.\bin\tela.exe doctor --json --device 0 --models $env:TELA_MODELS
.\bin\tela.exe render --help
```

`doctor` 应报告 `backend=rocm`、真实设备名称、`gpu.arch`、可用显存与 `capabilities`。`gpus` 列出 HIP 可见设备，`gpu_count` 为设备数，`gpu` 为选中设备。`gpu.arch` 来自运行时，`build.arch` 是编译目标。旧引擎只返回 `gpu` 时按一个已报告设备处理。设备编号为 HIP 可见序号。`gpu.cc=0` 表示没有 CUDA 架构编号。不要用 NVIDIA 的 SM 版本推断 AMD 功能。

Windows 硬件监控约每 3 秒读取一次 `GPU Adapter Memory`。`VRAM` 是所选显卡**全卡**的专用显存使用量/容量；`GPU 共享内存` 是 WDDM 给该卡计入的共享系统内存，不能再加到 VRAM 或 RAM 上。`RAM` 显示整机物理内存。数值按 1024 进制显示，不等同于单个任务的进程峰值。新引擎通过 `doctor.gpus[].adapter_luid` 匹配 Windows 适配器；无标识时只接受 HIP 和系统计数器都仅有一张卡的情形。多卡歧义、缺少计数器或 GPU 利用率读不到时显示 `--`，不把启动时的空闲显存当作实时值。无需安装额外监控程序。


## 模型与验证

- 目前联调 H3 Image 静帧文生图、多参考图编辑和画布局部重绘，配置原始 50 层 Qwen3-VL 32B INT8 ConvRot 文本塔、BF16 视觉塔、H3 Image W4A8 码本或 INT8 ConvRot 图像 DiT、FP16 图像 VAE 和 Qwen 2.5 分词器。
- 模型可按各自的目录或绝对路径选择。若工作流同时发现不同架构或精度的权重，请检查命令预览中的实际文件路径，并与 `doctor` 的模型能力交叉核对。保留其他模型文件。
- 从 512×512、六步 Euler、CFG 1、固定种子开始。普通图通过后再验证单图编辑和多图合成。参考图顺序与提示词中的 Picture 编号对应。
- 目前 Rust 引擎没有提供故事板、视频重绘、FaceFix、通用 LoRA 叠加、RefMod 和超分后端。视频换人仅在引擎报告 `capabilities.swap=true`、`swap_cli="remake-swap"` 且目标为 `gfx1100` 时，按 `capabilities.swap_engines` 与各模式本地权重逐模式开放 `viggle_swap` / `ref2va` / `viggle_edit`；旧引擎（仅声明 `viggle_swap`）继续使用原六步配方，非 `gfx1100` 设备、未声明模式或缺少模型时会给出原因并阻止入队，不会自动替换模型或静默回落。上游界面展示的其他选项不代表当前 AMD 引擎支持执行。

在 ROCm 模式下，模型管家只推荐引擎支持的图像精度。W4A8 与 INT8 ConvRot 图像底座由用户关联本地目录，组合下载只包含缺少的 INT8 文本编码器和 2D 图像 VAE。目录中已有的其他权重仍会保留。下载图像模型不会触发 CUDA 或 FFmpeg 自动安装。视频、换人和超分在引擎尚未提供相应能力时会在入队前提示。

## FL2VA 与 Ref2VA 视频

当引擎报告 `capabilities.video=true` 和 `text_to_video=true` 时，选择「视频生成 → 文生视频」，输入镜头描述后提交。新打开页面时默认 256×256、1 秒，专业模式可修改尺寸、时长、种子和采样参数。优先使用 FL2VA 分组 INT4，也可手动选择 Ref2VA 的纯文本模式。请在已有模型目录中关联以下文件，另配置 Qwen 2.5 分词器和含 libx264、AAC 的 FFmpeg。

| 用途 | 文件 |
|---|---|
| 基础视频底座 | `minimax-h3-fl2va-int4.safetensors` 或 `minimax-h3-ref2va-int4.safetensors` |
| 文本塔 | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` |
| 视频解码 | `minimax_h3_video_vae_int8_convrot.safetensors` |
| 生成音频 | `minimax_h3_audio_vae_fp32.safetensors`，静音可省略 |

基础模型默认 Euler 25 步、偏移 `6/3`、CFG 1，不加载外部加速 LoRA。CFG 大于 1 时须填写负向提示词。视频按 24 fps 输出，内部向上补齐到 `5 + 17n` 帧，再裁至目标帧数。选择「AI 生成 32kHz 立体声」可同时生成音轨，静音仅导出画面。视频任务开始前释放本实例的图像常驻缓存，单个视频的多步采样期间按显存预算保留 DiT 块。引擎声明 `video_preview=true` 时，Studio 会显示每步的中间潜帧缩略图。它只反映画面估计，完整视频在任务结束后由视频 VAE 解码。使用整段注意力，长片和高分辨率需要更多显存与计算时间。建议先验证短片。

### 视频推理路线

新手模式在音频下方、专业模式在「04 采样」选择同一条路线。选项随当前任务、引擎能力和已安装模型变化。选择后自动设置采样器、步数和偏移，无需手动组合底层内核。切到多参考模式会退出不兼容的 FL2VA 配方。旧引擎只显示已支持的路线。

| 路线 | 底座 | 适用场景 |
|---|---|---|
| 原生采样 | FL2VA 或 Ref2VA | 默认 Euler 25 步。恢复进入固定路线前的设置 |
| CZX · 15 步渐进曲线 | FL2VA | 无需额外模型，使用原版固定时间表和 Shift 12/3。未启用原版 Spark |
| CZX · 15 步快速版（实验性） | FL2VA | 保留 CZX 曲线，无 LoRA。长序列前 3 步稠密，其余 12 步 CK SOL |
| TeaCache / Taylor | FL2VA 或 Ref2VA | 使用最近一次完整预测，或根据两次完整预测估计跳过的步骤。阈值默认 0.15，Taylor 系数默认 −0.15 |
| LightX2V · FL2VA · 8 步 | FL2VA | 文字或首尾帧。Euler 8 步、CFG 1、Shift 6/3，强度默认 1 |
| LightX2V · SOL · 8 步 | FL2VA | 之前手动勾选的 SOL 快档。旧历史任务可回填，旧测量仍以这条路线为准 |
| LightX2V · 8 步快速版（实验性） | FL2VA | 同一份八步权重，自动优化采样和批量解码。可能影响画质。7900 GRE 同种子水杯记录为 511.8 秒，旧 SOL 612.6 秒，4060 为 334.6 秒。`f85b9d3` 最新实测 448 秒，种子不同 |
| Pika Flex · Ref2VA · 6 步 | Ref2VA | 多参考图或视觉引导视频。LCM、CFG 1、Shift 12/3 |
| Pika Flex · Ref2VA · 6 步快速版（实验性） | Ref2VA | 使用相同 v1 权重和 LCM 曲线。长序列前 2 步稠密，其余 4 步 CK SOL |

LightX2V 支持文字、首帧、尾帧和首尾帧。可识别 `minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` 及 `minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors`。API 可指定扫描到的文件名或 `lora=auto_lightx2v`。缺少对应文件时请求会被拦截。`lora=auto` 在 ROCm 上保持基础模型。切到多参合拍时退出 LightX2V。

Pika Flex 使用 `pika_h3_flex_ref2va_v1_bf16.safetensors`，API 可传 `lora=auto_pika` 或已扫描的文件名，至少需要一项图片或视觉视频参考。Studio 预览中的 `--knots` 是原版六步曲线，替代 `--steps`。HD 八步别名不在该配方中。离开多参合拍时恢复原采样参数。TeaCache、LightX2V 与 Pika Flex 各自独立选择，均不计入完整 25 步质量基准。LightX2V 的五秒单条实测见下文。Pika 快速版已完成一次双参考跨卡成片测试，标准版尚未测量。

#### 复现 7900 GRE 五秒实测配置

选择「视频生成 → 文生 / 单图」，不添加参考图。在「视频推理路线」中选 **LightX2V · SOL · 8 步**（不带 768p 后缀），强度 1。设置 16:9、0.98 MP（1312×736）、5 秒、生成音频、水杯跨卡对照使用原提示文件和种子 `435040828`（旧行走猫记录的种子为 12345）。命令预览应包含 `--quant attn=ck-sol-tiled`，摘要中应显示 `4096 · Vector128 · Wave`。旧版 SOL 快档的实测数据见下文。

对照新方案时只切换到 **LightX2V · 8 步快速版（实验性）**，命令应含 `--video-preset lightx-fast`。使用相同的输入、种子和模型比较总耗时与画面。旧 SOL 采用有序向量计算和原解码器，快速版使用 BF16 WMMA 适配器分支、按层传输及 CK INT8 批量解码。两者不保证像素相同。API 的 `rocm_video_preset` 可选 `lightx-fast`（需同时指定 LightX2V 文件或 `lora=auto_lightx2v`）、`czx15`、`czx15-fast`（两者均无 LoRA）或 `pika-fast`（需 `lora=auto_pika` 或对应 v1 文件及参考素材）。不传此字段时保持原有行为。

新增的 CZX 和 Pika 快速版需要支持对应预设、CK INT8 Tiled 和 CK SOL Tiled 的 gfx1100 引擎。联合序列少于 12,288 行时全程稠密，较长序列在预热后切换到稀疏注意力。两条路线均使用批量视频解码，未启用原版 Spark。两者已在 7900 GRE 通过稠密、稀疏切换及权重覆盖校验。CZX 完整对照待测，原版 0.4.11 MCP 无法传入固定曲线。

**Pika 快速版双参考成片**。`3fc1f6b` 在 7900 GRE 上用时 420.1 秒（进程），4060 Laptop 原版为 277.9 秒（Studio 任务）。两端提交相同水杯原文、种子 `435040828`、两张有序程序色卡和 1312×736 五秒有声请求。两端各运行一次，AMD 120 帧、原版 124 帧，均全量解码无误且音频非静音。原版 MCP 不返回引擎内部的实际精度或分项。不要将这组双参考时间当作纯文字 LightX2V 的成绩。

用户对 `af88531` 与 `f85b9d3` 的 448 秒验收使用相同水杯提示与分辨率，实际种子 `484233856`。引擎总计 447.058 秒，采样不含预载 333.811 秒，首步 49.65 秒，后七步 40.16–40.63 秒，41 层常驻、42 层预载、329 次命中、71 次换入。严格对照仍须固定种子 `435040828`，避免把异种子实测当作同种子性能差。

历史任务的参数表现在列出 `rocm_lightx_sol`、`attn_quant`、`shift`、`step_cache` 等请求字段。新 ROCm 视频任务还会读取子进程现有的 `TELA_VIDEO_PROFILE_V1`，把执行数据单独存到结果与成片元数据 `rocm_video_profile`，不参与回填或重跑。`ROCm · attention` 是引擎实际使用的 DiT 注意力，和视频解码器的 `vae_ck_int8` 独立；请求中的 `auto` 不代表某种固定内核。`*_s` 单位为秒，`sampling_excluding_preload_s` 不含预载，`step_s` 已包含在采样里；`video_decode_and_mux_s` 包含视频解码和封装。`total_s` 为引擎计时，不含 Studio 排队。Studio 只请求主机画像，子进程不继承诊断专用的 `TELA_VIDEO_GPU_EVENTS`。新引擎用 `gpu_event_capture` 标明实际是否记录细粒度事件。`gpu_intervals_nested` 只表示三层抽样的整层与整步区间通过嵌套检查，不说明分项归因准确。历史任务也不再显示受记录开销影响的均值。`vae_tiles_s` 已计入视频解码和封装。不会在每个算子后强制等待。无有效画像的旧任务不补写推断值。

`slot_policy` 说明显存策略，`free_at_plan_mib` 为规划时 HIP 报告的可用量。`step_attention`、`step_hits`、`step_loads` 分别记录各步实际注意力或预测复用、权重命中与换入。`resident_limit` 是长期驻留的层数，`preloaded` 是首次正向前已装入的层数。`stream_slot=true` 表示引擎将尾部层轮流装入预分配缓冲。以 41 层常驻、提前装入首个尾层为例，预载为 42 层，八次正向共命中 329 次、换入 71 次。用户只需选择推理路线，历史记录中的缓冲状态不参与重跑。旧任务不补写该字段。

### 选择参考素材

- 文生 / 单图支持留空和首帧图。首尾帧模式可只选首帧、只选尾帧或同时选择两张图。这两种模式使用 FL2VA。
- 多参合拍使用 Ref2VA，按顺序传入最多 9 张图片。引擎报告 `video_reference_files=true` 时可加入一段视觉视频，需要 ffprobe。原音轨不参与生成。图片默认按目标面积，视频默认按 0.23 MP 规划。视频参考和首尾帧不能混用。
- 专业模式在「主模型」里提供引擎声明的注意力模式。新版 Windows gfx1100 自动使用 BF16 WMMA。复现旧画面时可选 BF16 Flash，同种子在两种模式下可能产生不同画面。旧版引擎不提供选择时沿用其默认值。
- 直接请求视频 API 时可只指定 `size=256x256`。简易模式和专业模式的上传素材都在命令预览和提交时接受同一套检查。

已在隔离 Studio 队列验证过单尾帧、双参考图和猫图加同主体视频的 256×256 有声短片。后者手动指定 `:0.0625mp`，输入 24 帧取前 22 帧作视觉参考，输出 24 帧。完整五秒高分辨率性能待验证。

## ROCm 换人：Viggle Swap、Ref2VA 经典换人与 Viggle Edit（实验性）

同一个换人页面按引擎声明和本地模型逐模式开放，不复制页面、不切另一版。引擎需报告以下公共契约：

- `doctor`：`backend=rocm`、`gpu.arch=gfx1100`、`capabilities.swap=true`、`swap_cli="remake-swap"`、`swap_engines` 为已声明模式列表（可包含 `ref2va`、`viggle_swap`、`viggle_edit`）、`swap_attention` 包含 `bf16` / `bf16-wmma` / `int8` / `ck-int8-tiled`。
- 公共模型与工具：`qwen3vl_32b_minimax_h3_int8_convrot.safetensors`（INT8 ConvRot 文本编码器）、`video_vae_int8`、`audio_vae_fp32`，包含 `vocab.json` 与 `merges.txt` 的 Qwen2.5 分词器目录（`models/text_encoders/qwen25_tokenizer`、ComfyUI 回退目录或 `TELA_TOKENIZER`），以及现有 `FFmpeg` / `ffprobe` 路径。
- 各模式主模型（均为 INT4，须存在且匹配角色）：`viggle_swap` → `viggle-remake-swap-int4.safetensors`（`remake_swap`）；`ref2va` → 仅 `minimax-h3-ref2va-int4.safetensors`（`ref2va`，真实引擎不接受旧版 v1.3 别名，换人路线会明确拒绝；普通视频底座目录仍保留该别名）；`viggle_edit` → `viggle-remake-edit-int4.safetensors`（`remake_edit`）。

页面状态 `models.swap_engine_status[engine]` 分别给出 `declared`、`ready`、`missing`，`models.swap_declared_engines` / `models.swap_ready_engines` 列出声明与就绪模式。只声明 `viggle_swap` 的旧引擎与 W02 行为完全一致，仍只开放 Viggle 换人（6 步）。缺少某模式权重时仅禁用该模式并在提示/按钮说明缺失项，不会用其他权重重试；所有模式都未就绪时明确提示原因。未声明的模式、未知模式、旧引擎缺少 `remake-swap`、非 `gfx1100` 设备均在入队前阻止（`rocm_swap_engine` / `rocm_workflow_missing` 等）。CUDA 版换人流程不受影响。

预检与执行共用同一编译器，仅 `--stage check` / `--stage render` 不同。`viggle_swap` 保持 W02 原命令（不带 `--swap-engine`）：

```powershell
tela.exe remake-swap --stage check --models <模型目录> --checkpoint viggle-remake-swap-int4.safetensors --text-encoder <Qwen INT8 ConvRot> --video-vae <视频 VAE> --audio-vae <音频 VAE> --tokenizer <qwen25_tokenizer> --guide <本地有声视频> --ref <完整角色设定图> --size 736x1312 --frames 39 --fit exact --seed 12345 --quant attn=ck-int8-tiled --guide-mp 0.28 --ffmpeg <ffmpeg> --ffprobe <ffprobe> --prompt @<utf8 prompt> -o <新mp4>
```

- 默认 9:16、0.98 MP → 输出 `736x1312`；`--guide-mp 0.28` 是引导内部精细度，不是输出尺寸。页面恢复原「换人时长」与「试片起始秒」，三种换人路线共用同一套规则：默认「先试 5 秒（推荐）」按原版规则在 24 fps 下最多取 124 帧（源 ≤5.5s 从 0 起，长片起点靠尾时前移），「完整原视频（不限时长）」从 0 取实际全长；非 24 fps 源按 24 fps 重采样后的实际帧数交付；短片段按实际帧数交付，低于引擎最少 5 帧时预检明确拒绝。显式手动指定输出帧数（含旧 API 明传 `frames: 39`）保持有效，可交付任意 `N`（含非 `5+17k` 网格值）：预处理会为 `N` 帧原片对照与同步原声，引擎收到 `--frames N`，引导输入临时尾帧补齐到网格 `G=5+17k` 供 `guide_filter` 使用，成片精确输出 `N` 帧；超过引擎 1008 帧上限或源素材可用时长时预检直接拒绝，不静默截断也不盲目补帧。
- 页面保留原换人提示词构造与自定义入口（专业模式）。引擎强制保留原声，无音轨素材拒绝；所有模式拒绝 LoRA（`ref2va` 的 Pika Flex 模型由 Studio 内部指定）、RefMod、柔化、像素/潜空间超分、ControlNet、Dial、参考掩码、Spark、分窗、步间缓存、参考 Token 裁剪/缓存、自定义步数/采样器/CFG/Shift/Sigmas、负向提示词、VAE/DiT 精度覆盖、CRF/色彩格式、CUDA Graph 或附加 CLI 参数。
- 子进程仅在本次换人任务中附加 `TELA_SWAP_MEMORY=compact+1536`、`TELA_VIDEO_CHUNK=auto`、`TELA_VIDEO_GEMM=rank4x4`，不写入 Studio 进程环境或其它任务；渲染子进程工作目录为仓库根目录。
- 队列日志与进度会显示 `Swap 1/6`、`block 10/50` 等里程碑（模式名称按实际路线记录）。完成前会核对真实输出文件、尺寸、帧数、原声音轨和队列状态；取消或失败时清理临时引导/成片文件。成片元数据记录实际 `swap_engine` / `rocm_workflow` / `pins` 与实际模型，并标注 `identity_verified=false`，不宣称身份或编辑效果通过，需人工目检。
- 验收例（W02 Viggle Swap，首版保持）：39 帧、24 fps、有声驱动视频、完整单张角色设定图、`736x1312`、seed `12345`。历史实测总耗时约 199.763 秒，人物身份一致性尚未通过验收。`viggle_swap` 不加 `--swap-engine`、`--lora`、`--pins`、`--keyframe-until`，保持原 `--fit exact` 与 Euler 六步、CFG 1。

新路线显式传入 `--swap-engine ref2va` 或 `--swap-engine viggle_edit`，仅走 `--stage check|render`：

```powershell
# Ref2VA 经典换人：1..9 张参考图（主参考图 + 最多 8 张追加，按顺序重复 --ref），Pika Flex 6 步 LCM
tela.exe remake-swap --stage check --swap-engine ref2va --models <模型目录> --checkpoint minimax-h3-ref2va-int4.safetensors --lora <模型目录>\loras\pika_h3_flex_ref2va_v1_bf16.safetensors --text-encoder <Qwen INT8 ConvRot> --video-vae <视频 VAE> --audio-vae <音频 VAE> --tokenizer <qwen25_tokenizer> --guide <本地有声视频> --ref <角色参考图> --ref <追加参考图> --size 736x1312 --frames 39 --seed 12345 --quant attn=ck-int8-tiled --guide-mp 0.28 --ffmpeg <ffmpeg> --ffprobe <ffprobe> --prompt @<utf8 prompt> -o <新mp4>

# Viggle Edit：1..16 张编辑关键帧参考图，可选 --pins（每张参考图对应 1 项帧号或 none）
tela.exe remake-swap --stage check --swap-engine viggle_edit --models <模型目录> --checkpoint viggle-remake-edit-int4.safetensors --text-encoder <Qwen INT8 ConvRot> --video-vae <视频 VAE> --audio-vae <音频 VAE> --tokenizer <qwen25_tokenizer> --guide <待编辑有声原视频> --ref <编辑关键帧> --ref <追加关键帧> --size 736x1312 --frames 39 --fit exact --seed 12345 --quant attn=ck-int8-tiled --guide-mp 0.28 --pins 0,none --ffmpeg <ffmpeg> --ffprobe <ffprobe> --prompt @<utf8 prompt> -o <新mp4>
```

- 路线差异与限制：`ref2va` 必须使用 `--swap-engine ref2va` 与 `--lora` 指向单独存在的 `pika_h3_flex_ref2va_v1_bf16.safetensors`（Pika Flex 六步 LCM，不接受 `--fit`、`--pins`、`--keyframe-until`）；该权重缺失时 Ref2VA 模式不就绪且预检直接拒绝，不回退到 25 步调度。`viggle_edit` 必须使用 `--swap-engine viggle_edit`，接受 `--fit exact` 与 `--pins`，主参考图 + 最多 15 张追加关键帧（合计 1..16 张 `--ref`）；`--pins` 数量须等于参考图总数，帧号不得超过实际有效片段 `N`（按预览 124 上限/起始秒/完整原视频/显式帧数/非 24 fps 重采样后的实际交付帧数校验），不可全部为 `none`，格式错误在入队前以 `invalid_pins` / `pins_count_mismatch` / `pins_all_none` / `pins_out_of_range` 返回。`viggle_swap` 与 `ref2va` 拒绝追加参考图与关键帧锚定；所有模式均拒绝非默认 `keyframe_until`（`rocm_swap_keyframe_until`）。
- 所有模式按 doctor 声明的 `swap` / `swap_cli` / `swap_engines` / `swap_attention` 与本地模型逐项启用：每个模式需要自己的 INT4 主模型，`ref2va` 还需本机存在 Pika Flex 6 步 LoRA。缺模型、缺 LoRA 或未声明该模式只禁用对应模式并给出原因，不会悄悄回落到其它路线。页面默认优先选择已就绪的 Viggle 换人，否则选择已就绪路线；切换为 ROCm 时锁定 0.98 MP / `ck-int8-tiled`，隐藏 CUDA 专用参数但保留基本/专业同步的「换人时长」「试片起始秒」与输出帧数（默认留空按源视频自动推导，不把旧 39 帧当作显式选择，旧历史参数保留时长/起始秒并恢复显式帧数或自动模式）。
- **多模式合同未实机核定**：`ref2va` / `viggle_edit` 的命令参数、参考图数量与 `--pins` 映射已按当前已核定接口实现并通过离线夹具验证；真实 AMD 引擎上的端到端可用性、多参考图与关键帧效果尚未实机验收，不能以离线模拟结果宣称真实可用。

离线回归不加载真实模型或 GPU：`tests/test_rocm_swap.py` 覆盖编译器（三模式命令参数、Ref2VA `--lora`/无 `--fit`/无 `--pins`、Viggle Edit `--fit exact`/`--pins` 与实际有效片段校验）、逐模式模型/能力/设备/缺件（含 Pika 权重缺失不就绪且无 25 步回退）、预检与执行参数一致、参考图 1..9 / 1..16 上限、空格路径、子进程环境隔离、进度、失败/取消与队列状态、前端静态契约、真实 CPU 合成有声素材 + 真实 FFmpeg/ffprobe 预处理（124/107/120/39/非 24fps/长片/短音轨/44.1k AAC 尾包/G 与 N/音频时长/cwd）及 CUDA 不分派回归；`tests/test_rocm_swap_offline.py` 用本机依赖和标准库模拟的 `tela`/`ffmpeg`/`ffprobe` 启动隔离 Studio，走通上传、`/api/status`、`/api/preview-cmd`、`/api/generate/swap`、默认自动帧数与显式 39 帧、路线专属命令与元数据、队列进度、成片与原片段 HTTP 播放、Edit 越界 pins 400、无声拒绝及取消路径；`tests/i18n.test.cjs` 覆盖基本/专业时长与起始秒同步、默认非 39 帧、手动帧数、多路线参考图上限与 payload、上传边界与历史回填。真实 AMD 引擎、真实模型、人物身份/编辑效果和页面人工操作仍由真实 Studio 验收。

## 常驻出图

在「全局设置 → 模型与显存」可以关闭「ROCm 图像模型常驻」或点击「释放缓存」。任务完成后，面板显示 PID、DiT 驻留显存与主机缓存有效载荷。这些数值不包含全部进程内存。连续任务通过本地管道顺序提交，无需另开 HTTP 服务。命令预览仍显示等价的单次 `render` 参数。

- 默认空闲 5 分钟退出。切换模型或设备会重建会话。临时文件、提示词、尺寸、种子、参考图和遮罩按请求读取。
- 任务执行时手动释放返回 409。停止任务会结束对应子进程，下一项自动重新加载。失败的请求不会自动重发。
- `GET /api/rocm/session` 返回上一次任务的耗时、命中数和驻留字节数。`POST /api/rocm/session/free` 只关闭本实例启动的空闲进程。原始图片与模型文件保持原位。

### 连续生成回归

在单独的本机 Studio 测试目录启动服务，模型和 GPU 已就绪时，在同一目录的 Studio 界面环境执行以下命令。将端口替换为本次临时实例端口。测试会提交 9 张图，写入本机画廊和历史，最后释放该会话。无需提供图片或修改现有权重。测试包含种子复现、双图顺序、重绘保护和重新加载，需为主机缓存保留至少 2 GiB。

```powershell
$env:STUDIO_ROCM_TEST_PORT = '17864'
python -m unittest discover -s tests -p test_rocm_generation.py -v
```

## 静帧局部重绘

在简易或专业模式中选择「生图 → 局部重绘」。当 `doctor` 同时报告 `backend=rocm` 和 `capabilities.inpaint=true` 时，Studio 使用 H3 Image，将底图传入 `--canvas`，附加的 0–4 张参考图按顺序传入 `--ref`。旧版 ROCm 引擎需要先更新。CUDA 版本沿用 Ref2VA 与 Pika 流程。

1. 建议先用 512×512 的无损底图和同尺寸遮罩，在自定义分辨率中设为相同尺寸。引擎会按目标尺寸居中裁切并缩放，原图尺寸不同会影响像素对比。目标边长需为 32 的倍数。旧引擎每边不超过 4096，总像素不超过 4,194,304。新版上限见下。
2. 白色区域重绘，黑色区域保留，灰色区域混合。遮罩按亮度读取，先反选，再膨胀和羽化。需要严格保留原始黑色区域时将膨胀和羽化均设为 0。未上传遮罩时整张底图参与编辑。
3. 保留自动步数和 CFG 1。默认强度 0.75 使用六步时间表的最后三个区间，细节变化较小。大幅材质替换可尝试强度 1.0，执行完整六步。专业模式可以设置差分扩散。
4. ROCm 重绘时会禁用 FaceFix 和全图调色，保护最终遮罩中为黑色的 RGB 像素。命令预览应显示 H3 Image 底座、INT8 文本塔和图像 VAE。若显示 Ref2VA 或 Pika，请先核对运行的二进制和分支。

## 静帧注意力

自动模式沿用已安装引擎的选择。新版 Windows gfx1100 引擎默认 BF16 WMMA，`doctor --json` 的 `capabilities.image_attention_default` 可查看。旧进程需要加载新二进制后才能生效。相同种子在不同算子上可能生成不同像素。复现旧版 Flash 图片可在专业模式额外参数中添加 `--quant attn=bf16`，或在请求中指定 `attn_quant=bf16`。选择一种方式即可。视频默认保持不变。

## 原生 8 MP 与 16 MP

简易、专业模式沿用六种宽高比的大图档位。新引擎 `doctor.capabilities` 提供 `image_max_edit_patches=16384`、`image_canvas_max_side=6144` 和 `image_chunking=true`。参考编辑和重绘最多 16,777,216 个目标像素，画布每边 64–6144。仍支持最多 4 张有序参考图。旧版引擎在入队前拒绝明显超过其序列或画布上限的编辑请求，不会静默缩图。

这是 H3 Image 直接在目标尺寸采样，不启用后处理超分。命令预检已覆盖 4、8、16 MP 的标准尺寸，成片速度、显存与画质还要按本机实测。大图需预留更多时间和内存。若安装新引擎后仍显示旧上限，请先释放原常驻会话并确认 Studio 实际调用的 `tela.exe` 和 `doctor` 返回值。

## 对上游文件的修改

本分支相对上游 v0.4.14 的界面集成改动如下，推理代码仍在独立的 Rust 引擎中。

| 文件 | 改动 |
|---|---|
| `studio/app.py` | 检测 ROCm 版本标记，读取引擎声明的能力，识别 AMD 显存，选择图像权重并生成相应命令。 |
| `tests/test_rocm_video.py` | 核对有声与静音命令、时长、旧引擎、混用前缀和未支持参数。 |
| `tests/test_rocm_generation.py` | 通过独立 Studio 实例执行真实队列与画廊回归。 |
| `studio/rocm_session.py` 与 `tests/test_rocm_session.py` | 管理本机推理子进程，验证复用、取消、异常恢复、空闲退出和手动释放。 |
| `studio/model_registry.py` | 添加本地图像 INT8、W4A8 模型条目，区分 W4A8 与其他 INT4 布局。 |
| `studio/static/index.html` 和 `studio/static/locales/` | 根据引擎能力控制图像选项、模型列表、设备提示和重绘说明，补充三语词条。 |
| `tests/test_rocm_image.py` 和 `tests/i18n.test.cjs` | 覆盖引擎切换、模型选择、有序参考图、重绘参数及历史任务恢复。 |
| `requirements.txt` | 列出上游界面已经使用的 Pillow 和 NumPy。 |
| `tests/test_hud_and_gallery.py` | 验证普通日志与 ANSI 预览任务结束后释放子进程输出流。 |
| `tests/test_v051_features.py` 和 `tests/test_v0520_adaptation.py` | 在不同平台隔离 Windows 路径、8.3 文件名和队列测试的可执行文件依赖。 |
| `tests/test_encoding_gbk_utf8.py` | 对 ROCm 版本跳过依赖上游视频故事板后端的检查。 |
| `README.md`、`README.zh-CN.md` | 添加分支说明和本页链接。 |

只有当前界面层仍使用上游运行环境。Rust/HIP 引擎的普通生图、图片编辑和 HTTP 服务均不需要启动该界面。
