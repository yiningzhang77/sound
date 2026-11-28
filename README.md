# Sound v0.2 development preview

Main remains v0.1.0. This branch adds the modern-model inspector and a CI experiment. Inference has NOT yet succeeded in the local ChatGPT environment.

## Quick start (networked Python 3.11 environment)

Install FFmpeg first. Create a virtual environment and install acoustic dependencies, then **one** backend at a time:

```bash
python -m pip install -r requirements-acoustic.txt
python -m pip install pronunciada==1.1.1
python model_inspector.py clip.wav --backend pronunciada --text "I really appreciate your help." --verified-single-speaker --out private_run
```

Use only a single short clip with known actual English text and no overlapping speaker. For OpenPronounce use a separate environment, install openpronounce==1.1.0 and change --backend. Omit --text only for OpenPronounce free mode (unclear candidates, no word scores). Check status.json before reading report.html; failed runs do not produce new scores. Use a fresh output directory per attempt. Raw model scores and timing hypotheses need listening review. The synthetic CI fixture verifies inference/API only, not human pronunciation accuracy. Never commit audio, raw outputs, or embedded-audio reports.

Run tests: python -m unittest -v test_model_inspector test_pipeline test_inspector; python test_engine.py. Consult CHANGELOG.md and the model-smoke workflow for pending verification.

---

# Sound v0.1.0 — Pronunciation Inspector

目标：用固定的 Python 程序生成逐句报告，包括每词模型估计的可接受概率、候选音素替换及时间戳、真实韵律曲线；有同一句参考录音和可靠词级对齐时，绘制红绿双曲线。不是训练新模型，也不是直接用 F0 评分。

## 1. 上游代码考察（2026-11-28）

- [OpenPronounce API](https://raw.githubusercontent.com/OpenPronounce/OpenPronounce/main/openpronounce/__init__.py)、[phones.py](https://raw.githubusercontent.com/OpenPronounce/OpenPronounce/main/openpronounce/phones.py)、[speech.py](https://raw.githubusercontent.com/OpenPronounce/OpenPronounce/main/openpronounce/speech.py)、[result schema](https://openpronounce.github.io/docs/results.html)。源码显示英语 GOP 路径从音素模型后验及对齐构造词/音素拒绝概率；`differences.words` 的 `confidence` 是拒绝概率，不是准确率；无固定文本时 `words` 是 unclear 候选，不能作已证实错音。`speech.py` 的 pYIN 后处理插值无声帧，故本项目不用该绘图曲线。优先调用 API，不复制上游模型实现。当前 main 源码版本字符串 1.1.0；AGPL-3.0 或商业许可，发布或服务化前检查义务。
- [Pronunciada scorer](https://raw.githubusercontent.com/moglearn/pronunciada/main/pronunciada/scorer.py)、[types.py](https://raw.githubusercontent.com/moglearn/pronunciada/main/pronunciada/types.py)。ZIPA ONNX → 文本/音素参考 → lattice evidence → 特征 → 分层校准器；支持 word/phone/syllable 边界、可接受概率、`heard` 和 lexical stress。`SentenceResult.to_dict()` 保留完整字段。源码版本字符串 1.1.1。量化 int8 约 71 MB（项目报告，不是实测下载量）。Apache-2.0 项目，另核查模型和资源许可。默认优先用于已核实英文文本，固定 strictness 0.5；两种引擎的分值不假定可互换。
- [Prosody Lens script](https://raw.githubusercontent.com/jeremyknows/prosody-lens/main/scripts/prosody_analyze.py) / [README](https://github.com/jeremyknows/prosody-lens)：本地解码、帧能量、活动窗口、Praat 与备用追踪器；报告和经人工审核的 pattern library、DTW。借鉴可追溯报告和模式库理念，不把 DTW 相似度当发音正确率。保留上一版 AAE 的 Praat QC 而不是抄写上游代码。
- [WhisperX](https://github.com/m-bain/whisperx)：ASR → 词级对齐 → 可选说话者标记。`draft_transcript.py` 生成待人工复核的 manifest；不是发音诊断。重叠说话不可靠；暂未集成自动 diarization。
- [MFA](https://github.com/MontrealCorpusTools/Montreal-Forced-Aligner)：TextGrid 词/音素边界，可选复核路径，需要独立模型/词典。强制对齐的是假设文本，不是证明发音正确。本版未实现 MFA 导入。
- [TAPA](https://github.com/sarmadchandio/tapa)：学习其分模块的长音频管线；元音 F1/F2、辅音频谱矩和 VOT 为未来局部复核。无 MFA 的比例分配边界不可作精确音素定位；项目自己明确提示部分 VOT 启发式局限。本版未集成。
- [GOPT](https://github.com/YuanGongND/gopt)：多层级、多维度评分研究；其预计算 GOP 特征并不能直接用于任意新录音，完整 Kaldi 特征处理成本高。本版不接入，作为基准研究参考。

## 2. 运行环境

Python 3.10+；建议单独的 Python 3.11 环境，FFmpeg/ffprobe 在 PATH。先执行核心测量，之后按需求安装一套推理后端；首次模型下载需要网络和磁盘，不能假定普通对话可持续缓存。使用外部云环境前确认语音数据隐私。没有调用任何外部 API。

```bash
python -m pip install -r requirements-acoustic.txt
python pipeline.py input.m4a --out run01 --backend none
# 可选一：英文已知文本评分（需要下载模型）
python -m pip install pronunciada==1.1.1
python pipeline.py input.m4a --manifest reviewed.json --out run02 --backend pronunciada
# 可选二：同句或自由口语（在独立环境中；首次模型下载）
python -m pip install openpronounce==1.1.0
python pipeline.py input.m4a --manifest reviewed.json --out run03 --backend openpronounce
# 如 PyPI 尚无指定版本，核查上游 release 后在隔离环境安装可用版本，记录版本和提交；不要静默换模型。
# 可选三：ASR 草稿；建议单独环境避免依赖冲突
python -m pip install whisperx
python draft_transcript.py input.m4a --out draft
python -m unittest -v test_pipeline
```

两个发音库的版本字符串来自所查 main 源码，不代表本环境已安装或 PyPI 已确认可下载。完整推理未验证。优先在联网、持久的环境（本机、Work 支持的运行环境或 Colab）验证官方样本。模型权重、词典及依赖不包含在 ZIP。成功后记录 package lock（pip freeze）、模型文件 hash、设备与推理配置，才可严格纵向比较。

## 3. 固定过程

1. 原始音频哈希和 ffprobe；AAE 保留原采样率解码及各声道，默认选择 channel 0 供报告。声道不是身份。多说话者必须人工确认或另用 diarization；排除重叠。输出 AAE CSV。
2. 无稿时可先运行 WhisperX 得到草稿，人工核对原话、重复、口误、分句和说话者；有中文稿也不能自动反推英文。参照 manifest_example.json，依据真实时间填写。`text_verified=true` 意味着指定目标英文与该次实际要评估的文本一致且已核查；实际漏词、不同词要在另一个文本/流利度分析中保留。`speaker_verified=true` 及 `overlap=false` 必须经核实。未知则保持 false/null。
3. 逐段调用模型；默认 Pronunciada int8 / strictness=.5；OpenPronounce 读稿关闭旧 TTS distance 与插值韵律绘图，启用 phone model；自由口语不提供固定文本，unclear 不算误读。模型原始 JSON 另存。错误不静默降级为猜测数字。
4. 统一数据合同：时间戳是段内秒数，报告加上音频段起始时间；word_accept_prob 0–1、phone_accept_prob / reject_prob 分开；unknown=None；OpenPronounce 读稿 1−拒绝概率只是显示映射，和 Pronunciada 概率不能混同。不是百分比音素正确率。缺词、未验证文本、错误声源、质量警告时隐藏分数。70 为临时可视化分界，不是医学/官方阈值。模型错音只是候选；需听辨确认。
5. 韵律：Praat 10ms 时间步，75–550 Hz 主参数，100–450 Hz 敏感性检查；差异超过3半音/清浊不一致/突变>9半音记 QC，保留原值、保守图使用过滤值；无声不插值。强度来自30ms RMS；pitch 不等于 stress。报告的原始时间图采用各段中位 F0 归一化；保留绝对 Hz 数据。
6. 若 manifest 提供 reference_audio（独立的同句范音，完整文件仅该句）并经核实 reference_verified=true，同一后端对齐双方。只有所有词相同、顺序和时间有效、无缺词、通过质量门槛时显示双轨：每词独立归一化时间，双方各自中位 F0 为0半音。保留真实持续时间，不能从归一化图计算速度、音素重音或准确率。真实参考不是唯一正确语调；无参考不画绿线。
7. 生成 `report.html`、`diagnostics.json`、每句 raw JSON、AAE `frames.csv` 等；未确认句子只叫 window。复测按同一文本/模型/设备/条件比较；不覆盖旧历史。本版未自动更新 Sheets 或 Library。

## 4. 验证记录

- 当前环境 Python 3.13.5，Praat、FFmpeg 和 AAE 依赖可用。Pronunciada、OpenPronounce、WhisperX 未安装；pip index 未返回 Pronunciada 可安装发行版，未取得模型。没有真正的模型推理结果。必须在可下载模型的环境做集成测试。适配器测试使用人工 fixture，只验证字段映射、质量门槛与曲线渲染；不验证发音模型性能。
- A private spontaneous-speech recording was used for acoustic smoke testing. Personal input, measurements and reports are intentionally not published.
- `test_pipeline.py` 3项通过：映射读稿/自由口语、质量警告、对齐词不匹配拒绝画绿线。真实音频测试仅声学路径。

## 5. 完整验收（待联网环境）

- 官方读稿样本：每词字段、音素时间、真实错误与可靠性都存在。正确句、错句、缺词、噪声分别测试。
- 本人短句及同句参考：完整的词级卡、音素候选表、红绿轨，核对至少一个音素与音频。不能只看分数。
- 自由口语：审核 ASR 后再作分句评估；unclear 单列。不能把语言规划问题算发音错。
- 纵向：固定模型与评分版本，用公开人工标注数据（如 SpeechOcean762）和个人经审核样本计算误报/漏报；在真实发音对齐验证后才启用自动报告。

## V1 offline inspector experiment

The earlier pipeline and acoustic core are preserved. `inspector.py` is a separately runnable V1 interaction path using the installed Debian legacy PocketSphinx C ABI (`libpocketsphinx.so.3`, `libsphinxbase.so.3` and `pocketsphinx-en-us` models). It runs independent word and all-phone decodes. No pronunciation accuracy is inferred from these recognizers; the dictionary/phone edit alignment is exploratory and uses midpoint association, not forced alignment. Word/phone times are approximate; unverified speaker and transcript. No green curve without a same-text reference. The browser report embeds the selected 16 kHz WAV, so never commit personal reports or diagnostic JSON to a public repo. On a Debian-like environment with those exact system libraries and `ffmpeg` installed:

```bash
python -m pip install -r requirements-acoustic.txt
python inspector.py input.m4a --out private_run
# Open private_run/report.html in a browser; click word, phone and playback buttons.
python -m unittest -v test_pipeline test_engine test_inspector
```

V1 test: a private recording successfully produced draft word/phone candidates and frame-level pitch data. The controlled eSpeak sentence `I really appreciate your help.` produced only four incorrect/partial word hypotheses, establishing that this fallback is not suitable for pronunciation scoring. Chromium test verified word selection, next-window navigation, audio duration and playback with no JS errors. Original OpenPronounce/Pronunciada adapters remain in pipeline.py; their inference remains untested due to unavailable model downloads (DNS failure). Real model scores and same-text reference comparison remain release blockers. Code package excludes personal audio, raw output, transcripts, and diagnostics. Upstream source links and licensing notes are in the earlier sections. Do not treat this as a complete pronunciation assessment engine.

See [CHANGELOG.md](CHANGELOG.md) for version history. Public repository: never commit private recordings, transcripts, embedded-audio reports, or personal diagnostic results.
