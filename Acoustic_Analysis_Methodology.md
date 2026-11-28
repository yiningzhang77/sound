---
name: acoustic-analysis-engine
version: 1.0.0
status: core-executed-optional-language-adapters-unverified
language: zh-CN
---

# Acoustic Analysis Engine / AAE v1.0

本文件用于在新对话中复现音频声学测量，不是英语教学方案，不含发音评分、课程规则或目标语调。PAAS v1.0 保留为下游教学协议。引擎只回答“信号中有什么、发生在何时、结果是否可信”。适用于任意语言的音频；转写、说话者分段及强制对齐需要相应模型与审核，不能声称适用于所有语言或任意混音。

## 1. 运行合同

输入：原始音频或有音轨的视频文件（FFmpeg 可解码）、可选语言、可选经核对的分段清单、可选逐字稿和本地模型。不得把教材文本当成实际说出的文本。原始文件只读；每个运行独立输出目录。多音轨视频默认选第一音轨，必要时先 ffprobe 检查并调整映射。

执行环境：Python 3、FFmpeg/ffprobe；依赖在 requirements.txt。使用以下命令（代码文件与本说明在同一目录）：

```sh
python -m pip install -r requirements.txt
python acoustic_engine.py input.m4a --out run_001
python test_engine.py
```

仅在环境允许时安装依赖。不联网自动下载模型，不伪造工具存在。任何运行失败都报告。不要只提供脚本然后声称已执行。读取 manifest、参数与 CSV 以核对输出。

## 2. Audio decoding

FFprobe 记录容器、声道、采样率、编解码器；原文件 SHA256 用于复现。先保留原采样率、所有声道的浮点 WAV，再生成 16 kHz 多声道副本，避免二次有损编码。16 kHz 对常见语音 F0 与 VAD 足够，但不能保留所有高频辅音信息；精细频谱/音质任务使用 native WAV。不要在不了解声道关系时自动下混：相位抵消、声源混合及响度变化会改变测量。

```sh
ffprobe -v error -show_streams -show_format -of json input.m4a
ffmpeg -v error -i input.m4a -map 0:a:0 -c:a pcm_f32le native.wav
ffmpeg -v error -i native.wav -ar 16000 -c:a pcm_f32le analysis.wav
```

`acoustic_engine.py` 默认逐声道分析，`--channel mix` 只是用户明确选择的备选。RMS/peak 以数字满幅 dBFS 表示，不是校准声压级；手机自动增益会影响比较。

## 3. Audio segmentation

采用两条独立候选轨道：短时 RMS（30 ms 窗，以 10 ms F0 时间网格为中心）和 WebRTC VAD（30 ms 无重叠 PCM16 帧，模式 2）。RMS 阈值为 P95−30 dB，形态学闭运算9帧、开运算5帧，低能量区间最短0.6秒。阈值是启发式，不是语言学标准；需要根据噪声、距离和动态范围调整。VAD 模式 0–3 越高通常越激进；其输出不是句子、说话者或可靠静音判定。末尾不满帧不伪造标签。两轨分开导出，不用简单交集自动定义真实语句。

核心代码见脚本中的 RMS、`runs()`、`webrtcvad.Vad`、`add_intervals`。从候选区间回听前后0.5–1秒，核对呼吸、笑声、弱音、噪声、重启。无听辨条件就停留在候选级别。10ms 是时间采样步长，不是边界误差或独立分析窗长；0.6秒不是普遍的停顿定义。

## 4. Speaker attribution and separation

逐声道 RMS、峰值、相关系数用于判断录音结构；相关性高不能证明同一说话者，相关性低也不能证明不同人。真正分离重叠说话者是 source separation，diarization 只是“谁在何时说话”，不能恢复独立波形。核心不把任何声道自动标成用户或教师。

`--segments reviewed.csv` 可导入人工核对后的分段，字段：`start_s,end_s,speaker,transcript,reviewed,overlap,track`。track 必须为实际分析轨道（如 ch0）；只有 reviewed=true、overlap=false 且已确认身份的片段才生成该身份的统计。时间边界必须在解码时长内。人工核对需确定选中声道上的主体声音确实来自该说话者。固定20秒窗口永远是 unknown 而非句子。

可选 diarization：`optional_language.py diarize ...` 调用 pyannote.audio 4.x 本地模型，输出匿名标签及重叠候选。模型及其依赖权重需由运行环境预先准备；不能把 SPEAKER_00 直接命名为某人。单通道同时说话不做单人 F0 归属；如果必须分离，使用经验证的独立声轨或单独录音。本版没有实现重叠语音源分离。

## 5. Acoustic feature extraction

Praat/Parselmouth 相关法，默认10ms hop，主搜索75–550 Hz，敏感性100–450 Hz（本录音适用的起始设置，不是普遍音域）。低基频需要更长的相关窗才能看到足够周期；高音、童声、歌唱、低沉声线需调整搜索范围。Praat 输出的0表示无可靠基频，将其转换为 NaN，不在无声辅音或静音间连线插值。

```python
p = sound.to_pitch(time_step=.01, pitch_floor=75, pitch_ceiling=550)
t = p.xs()
f = p.selected_array['frequency'].astype(float)
f[f <= 0] = np.nan
relative_semitones = 12 * np.log2(f / reference_hz)
```

引擎记录真实帧中心、原始及备用 F0、pitch strength、RMS、dBFS、VAD 候选、QC 状态及相邻帧半音差。参考频率为本轨道质控后有声帧中位数；跨录音比较必须使用相同参考或直接比较 Hz/半音跨度，不能把分别归零的曲线当成绝对音高比较。

P10/P50/P90 为有效帧分位数；跨度 = 12 log2(P90/P10)。局部峰/谷仅在连续有效有声段内检测，prominence 1 半音、最短峰间隔 80ms；连续有效段至少10帧时用线性拟合记录音高斜率 ST/s，同时保留净变化。斜率是测量而非重音后下降的语言学判断。不得用这些数据直接认定声带病变、舌位、重音或说话意图。

## 6. Audio–text alignment (optional)

ASR、forced alignment、syllabification 是三件不同的事。ASR 先产生候选文本和词级时间戳；需人工核对改词、漏词、重启、插入语。模型概率不是校准的时间误差。MFA 用确认的逐字稿、对应语言的词典及声学模型寻找词/phone 边界；不能把错误原稿强制套到音频上。MFA phone 不是 syllable，音节必须用相应语言的音系规则或人工边界确认，不能按字数均分。

```sh
# 需要本地 faster-whisper 权重，不自动下载
python optional_language.py asr input.m4a --model /path/to/local/whisper --language en --out asr_run
# 需要本地 pyannote pipeline 配置和所有权重
python optional_language.py diarize input.m4a --model /path/to/local/pipeline --out diar_run
# 需要 MFA CLI、praatio、词典及声学模型，传入已审核清单及对应声道
python optional_language.py align run_001/decoded_16k.wav --manifest reviewed.csv --dictionary /path/to/dictionary.dict --acoustic /path/to/model.zip --channel 0 --out alignment_run
```

适配器提供可执行调用、切片、.lab 文件、TextGrid 导出和绝对时间换算，不包括模型权重。使用新输出目录，避免旧结果混入。对齐清单必须只包含指定声道的已核对段（脚本同时检查 track）。核对输出词序、OOV、遗漏片段、边界是否超出片段、声谱与实际听感。用人工复核边界作为参考时，可以用 median(abs(pred−ref))、P90(abs(pred−ref)) 衡量时间偏差；没有人工边界就不得宣称实际定位误差。以上可选模块在本轮只通过 Python 语法检查，未运行模型，不能视为已验证能力。

## 7. Signal validation

两组 F0 参数在时间中心最近邻匹配，最大距离6ms。标记超过3半音的参数差异、有声/无声判断不一致、相邻帧大于9半音的跃变，以及接近12半音的差异（八度候选）。倍频/半频错误来自相关函数可能选中谐波周期或周期倍数。所有阈值都是检查提示，不是确定错误；原始值保留，保守过滤结果仅供统计辅助。尤其不直接把 F0 除以2/乘以2强行修正，不用平滑掩盖异常。两种参数一致也不能证明准确。用声谱图与回听进一步校验；存在叠音时不得做单人归属。

`test_engine.py` 生成左右声道180/240Hz的已知谐波信号，中间1秒静音，检查中位数误差小于2Hz、静音中部保持 NaN、双声道没有合并。测试不证明复杂自然语音的逐帧准确性；VAD 也可能把谐波测试音判断成语音。

## 8. Structured export

| 输出 | 内容 |
| --- | --- |
| ffprobe.json / provenance.json | 音轨元数据、SHA256、依赖版本、参数及限制 |
| decoded_native.wav / decoded_16k.wav | 保留声道的解码副本（不随共享 ZIP 附上） |
| channel_summary.csv / channel_correlation.csv | 每轨响度、峰值、相关性 |
| frames.csv | 逐帧声学测量及所有 QC 标志 |
| intervals.csv | RMS/VAD候选区间，unknown、未审核 |
| extrema.csv / voiced_run_slopes.csv | 局部峰谷与连续有声段斜率 |
| summary.csv / window_and_reviewed_summary.csv | 轨道统计、时间窗口、可选已审核段 |
| asr_* / diarization_* / alignment_* | 仅相应本地模型运行后才生成，不自动标为已核实 |

## 9. 本轮真实验证记录

A private recording was used for the initial real-audio smoke test. Its metadata, measurements, and outputs are intentionally omitted from the public repository. Synthetic F0 tests passed; no pronunciation score was produced.

## 10. 跨对话执行规则

先检查工具和源文件，再运行代码，再报告成功、失败与参数；无文本也要保留可用的声学数据。若只需要 signal analysis，停在本引擎。需要教学时，再把经审核的数据交给 PAAS。不得用图表代替音频转写、用 ASR 错误推断发音错误，或用文档内的示范参数冒充真实运行结果。

附录：`acoustic_engine.py` 是完整实测核心代码；`optional_language.py` 为可选模型接口；`test_engine.py` 是回归测试。本文件和这三个文件共同组成方法包。