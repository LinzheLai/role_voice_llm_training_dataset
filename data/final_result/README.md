# Green Book Role Voice Dataset

本项目围绕电影《Green Book / 绿皮书》的一个局部片段，构建可追溯的角色语音对话数据集。流程覆盖字幕解析、说话人标注、对话结构化、角色回复样本构建、音频切分和 MEL 特征生成。
注：该片段取自《绿皮书》巡演后段。Tony 和 Doc 在雨夜继续驾车赶往后续演出地点，途中遭遇警察盘查与拘留。该片段包含 Tony、Doc 与警察之间的多角色对话，具有角色多样性与情感多样性，适合用于角色语音对话数据集构建。
## 1. 数据来源

原始素材来自网络下载资源，仅在本地完成处理。
下载链接：https://pan.quark.cn/s/681592ab3d3c#/list/share/83f9aac9a36f4d638f6df20428e9427f
- 视频文件：`data/raw/greenbook.mkv`
- 字幕文件：`data/raw/greenbook.srt`
- 音频片段：`data/raw/source_segment.wav`
- 片段范围：`01:24:35` 到 `01:37:01`
- 音频格式：24 kHz、mono、WAV

## 2. 交付文件

核心结构化文件：

- `README.md`
- `data/processed/dialogues.json`
- `data/processed/train_samples.json`
- `data/processed/mel_manifest.jsonl`

样例说明：
**dialogues.json**
```json
{
  "movie": "Green Book",
    "scene_id": "scene_001",
    "dialogue_id": "dlg_001",
    "messages":[
      {
        "speaker": "TONY",
        "text": "Your mother's ass... piece of shit.",
        "start": 5075.11,
        "end": 5079.61
      },
      {
        "speaker": "TONY",
        "text": "Hell's this guy doing?",
        "start": 5087.24,
        "end": 5089.62
      },
      {
        "speaker": "TONY",
        "text": "Son of a bitch.",
        "start": 5092.25,
        "end": 5094.88
      },
      {
        "speaker": "POLICE_A",
        "text": "License and papers?",
        "start": 5106.75,
        "end": 5109.27
      },
      {
        "speaker": "POLICE_A",
        "text": "Am I glad to see you.",
        "start": 5109.6,
        "end": 5111.74
      }
    ]        
}
```

**train_samples.json**
```json
{
    "sample_id": "sample_000001",
    "task_type": "role_dialogue_tts",
    "prompt_text": "TONY: Your mother's ass... piece of shit.",
    "response_text": "Hell's this guy doing?",
    "target_speaker": "TONY",
    "audio_path": "audio/sample_000001.wav",
    "mel_path": "mel/sample_000001.npy",
    "mel_valid": true,
    "mel_length": 120,
    "duration": 2.38,
    "metadata": {
      "movie": "Green Book",
      "scene_id": "scene_001",
      "dialogue_id": "dlg_001",
      "source_start": 5087.24,
      "source_end": 5089.62,
      "validation_reason": "ok"
    }
  },
  {
    "sample_id": "sample_000002",
    "task_type": "role_dialogue_tts",
    "prompt_text": "TONY: Your mother's ass... piece of shit.\nTONY: Hell's this guy doing?",
    "response_text": "Son of a bitch.",
    "target_speaker": "TONY",
    "audio_path": "audio/sample_000002.wav",
    "mel_path": "mel/sample_000002.npy",
    "mel_valid": true,
    "mel_length": 132,
    "duration": 2.63,
    "metadata": {
      "movie": "Green Book",
      "scene_id": "scene_001",
      "dialogue_id": "dlg_001",
      "source_start": 5092.25,
      "source_end": 5094.88,
      "validation_reason": "ok"
    }
  }
```

**mel_manifest.jsonl**
```json
{"sample_id": "sample_000001", "audio_path": "audio/sample_000001.wav", "mel_path": "mel/sample_000001.npy", "sample_rate": 24000, "num_mels": 100, "mel_frame_rate": 50.0, "mel_length": 120, "duration": 2.38, "mel_valid": true}
{"sample_id": "sample_000002", "audio_path": "audio/sample_000002.wav", "mel_path": "mel/sample_000002.npy", "sample_rate": 24000, "num_mels": 100, "mel_frame_rate": 50.0, "mel_length": 132, "duration": 2.63, "mel_valid": true}
{"sample_id": "sample_000003", "audio_path": "audio/sample_000003.wav", "mel_path": "mel/sample_000003.npy", "sample_rate": 24000, "num_mels": 100, "mel_frame_rate": 50.0, "mel_length": 127, "duration": 2.52, "mel_valid": true}
```

## 3.实现链路

整体链路以“字幕文本 + 片段音频 + 人工角色标注”为核心，生成可训练的数据索引。

1. 素材准备  
   `source_segment.wav` 从本地视频片段中提取，统一为 24 kHz、单声道 WAV。

2. 字幕解析  
   `scripts/transcribe_or_parse_subtitles.py` 读取 `greenbook.srt`，提取英文字幕，输出 `data/processed/subtitles_raw.json`。

3. 说话人标注  
   小数据场景使用人工标注模板 `speaker_annotation_template.csv`，人工填写 `speaker` 后得到 `speaker_annotation_filled.csv`。

4. 对话构建  
   `scripts/build_dialogues.py` 按 `scene_id` 组织多轮对话，输出 `dialogues.json`。

5. 训练样本构建  
   `scripts/build_train_samples.py` 使用前 1-3 句作为上下文，将当前句作为角色回复，输出 `train_samples.json`。

6. 音频切分与 MEL 生成  
   `scripts/cut_audio_and_extract_mel.py` 根据回复时间戳切出短音频，并生成 `.npy` 格式的 MEL 特征，输出 `mel_manifest.jsonl`。

核心参数：

- `sample_rate = 24000`
- `mono = true`
- `num_mels = 100`
- `hop_length = 480`
- `n_fft = 1024`
- `mel_frame_rate = 50.0`

## 4.自动说话人预标注

为了面向更大规模数据，本项目额外实现了“自动预标注 + 人工分类”的轻量流程。

自动流程：

1. `scripts/auto_speaker_label.py` 使用 `pyannote.audio` 对 `source_segment.wav` 做 speaker diarization。
2. diarization 输出 `SPEAKER_00`、`SPEAKER_01` 等声纹簇。
3. 程序将声纹簇与字幕时间戳对齐，生成 `speaker_annotation_auto.csv`。
4. 人工编辑 `configs/speaker_map.yaml`，把声纹簇映射成真实角色名。
5. `scripts/apply_speaker_map.py` 生成 `speaker_annotation_auto_filled.csv`。

注:自动 diarization 只能判断“不同声音簇”，不能知道真实角色名。最终可用数据仍为人工核验。

## 5.标注结果分析

小数据场景中，人工标注最可靠。本片段共得到：

- 人工标注字幕行：171
- 训练样本：170
- 有效 MEL 样本：169
- 平均有效音频时长：2.778s

大数据场景中，自动预标注可以减少人工从零填写的工作量。最佳自动实验使用 `max_speakers: null`，让 pyannote 自动估计说话人数量。

自动标注对比人工标注的结果：

- 匹配字幕行：171 / 171
- 自动识别有效声纹簇：10
- `UNKNOWN / MIXED` 行数：47
- `review_required=true` 行数：96
- 整体准确率：58.48%（100 / 171）
- 已分配声纹簇准确率：80.65%（100 / 124）
- 高置信行准确率：81.33%（61 / 75）

声纹簇到角色的主要映射：

| diar speaker | role | purity |
|---|---:|---:|
| `SPEAKER_00` | `POLICE_C` | 75.0% |
| `SPEAKER_01` | `DOC` | 100.0% |
| `SPEAKER_02` | `DOC` | 100.0% |
| `SPEAKER_03` | `DOC` | 85.4% |
| `SPEAKER_04` | `TONY` | 100.0% |
| `SPEAKER_05` | `POLICE_A` | 57.1% |
| `SPEAKER_06` | `TONY` | 78.3% |
| `SPEAKER_07` | `POLICE_A` | 50.0% |
| `SPEAKER_08` | `POLICE_A` | 60.0% |
| `SPEAKER_09` | `POLICE_C` | 71.4% |

结论：小规模片段更适合人工精标；大规模数据可以先用自动 diarization 生成预标注，再由人工检查低置信样本和混淆簇。

## 6.准确率瓶颈

自动标注准确率较低的主要原因：

- 角色数量多，12分钟片段共有6个角色出现，部分角色发言很短，声纹信息不足。
- 同一角色在不同情绪下声音变化明显，例如愤怒、压低声音、喊叫。
- 电影背景存在雨声、车内环境声、警局环境声等干扰。
- 台词存在重叠说话和快速接话，字幕时间轴难以完全对应真实发声边界。
- 不同角色在短句中可能被合并到同一个声纹簇。
- 字幕时间戳和音频实际发声存在轻微偏移。

## 7.优化方向

可进一步提升自动预标注质量的方向：

- 对不同场景分段 diarization，减少跨场景聚类混淆。
- 对短句、重叠说话、低 confidence 行强制人工复核。
- 使用人工确认的少量样本做声纹原型，再辅助后续自动分类。
- 使用更干净的人声分离或降噪音频作为 diarization 输入。
- 通过主动学习优先抽样最不确定的样本给人工核验。

当前推荐策略：小规模数据使用人工标注作为最终结果；大规模数据使用自动预标注降低初始成本，再通过人工映射和低置信复核保证质量。

## 8.第三方模型与开源依赖

第三方模型：

| 模型 | 版本/标识 | 用途 | 说明 |
|---|---|---|---|
| `pyannote/speaker-diarization-3.1` | Hugging Face model id | 自动说话人分离与声纹簇生成 | 需要 Hugging Face token，并需在模型页面确认使用权限；输出 `SPEAKER_00`、`SPEAKER_01` 等声纹簇，不直接识别真实角色名。 |

开源库与工具：

| 依赖 | 版本约束 | 用途 |
|---|---:|---|
| Python | 3.10+ | 项目运行环境 |
| FFmpeg | 建议 4.x+ | 从视频中提取音频、转换音频格式 |
| `yt-dlp` | `>=2024.8.6` | 仅用于用户提供明确授权 URL 时下载素材 |
| `librosa` | `>=0.10.2` | 读取音频、生成 MEL spectrogram |
| `soundfile` | `>=0.12.1` | 保存 WAV，Windows 下作为 pyannote 音频读取兜底 |
| `numpy` | `>=1.24.0` | 数组处理与 `.npy` MEL 特征保存 |
| `srt` | `>=3.5.3` | 解析 `.srt` 字幕 |
| `pysrt` | `>=1.1.2` | 字幕处理备用库 |
| `tqdm` | `>=4.66.0` | 批处理进度显示 |
| `PyYAML` | `>=6.0.1` | 读取 `config.yaml` 和 `speaker_map.yaml` |
| `pandas` | `>=2.0.0` | 表格数据分析与扩展处理 |
| `torch` | `>=2.0.0` | pyannote 推理与 waveform 张量处理 |
| `torchaudio` | `>=2.0.0` | 加载音频、重采样到 16 kHz |
| `pyannote.audio` | `>=3.1.0` | speaker diarization 自动预标注 |

可选依赖：

| 依赖 | 版本约束 | 用途 |
|---|---:|---|
| `openai-whisper` | `>=20231117` | 无字幕时进行自动语音转写 |
| `faster-whisper` | `>=1.0.0` | Whisper 转写的轻量替代实现 |

## 9.运行方式

建议在项目根目录运行所有命令：

```bash
cd Green_Book_role_voice_dataset
```

安装依赖：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

如果只复现当前人工标注主线，按以下顺序运行：

```bash
python scripts/transcribe_or_parse_subtitles.py
python scripts/manual_speaker_template.py
```

然后人工编辑：

```text
data/processed/speaker_annotation_template.csv
```

另存为：

```text
data/processed/speaker_annotation_filled.csv
```

继续运行：

```bash
python scripts/build_dialogues.py
python scripts/build_train_samples.py
python scripts/cut_audio_and_extract_mel.py
python scripts/validate_outputs.py
```

如果需要重新从视频中提取音频片段，可运行：

```bash
python scripts/extract_audio.py
```

如果需要使用自动说话人预标注，先设置 Hugging Face token：

```powershell
$env:HF_TOKEN="your_token_here"
```

然后运行：

```bash
python scripts/auto_speaker_label.py
```

编辑：

```text
configs/speaker_map.yaml
```

应用映射：

```bash
python scripts/apply_speaker_map.py
```

自动标注结果会输出到：

```text
data/processed/speaker_annotation_auto.csv
data/processed/speaker_annotation_auto_filled.csv
```

当前最终数据主线建议仍使用人工核验文件：

```text
data/processed/speaker_annotation_filled.csv
```
