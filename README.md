# Voice Assistant

兼容 macOS（例如 MacBook Air）和 Linux（例如 Raspberry Pi 4B）的本地语音问答程序。

## 1. 运行流程

1. 等待唤醒词：`你好`、`您好`、`hello`、`哈喽`。
2. 播放提示：`我在，请说出你的问题`。
3. 麦克风等待用户开始说话，开始录音后使用 WebRTC VAD 检测连续静音；达到静音阈值后自动结束。**不再需要说“请回答”。**
4. 本地 ASR 转写成文字。
5. AI 在同一次请求中，结合上下文对明显的同音字、多音字、专有名词和分词错误进行最小修正，然后回答问题。
6. 使用操作系统 TTS 播放答案，返回唤醒监听。

## 2. 项目结构

```text
voice_assistant/
├── voice_assistant.py
├── config.py                 # 唯一配置入口：环境变量 + 代码默认值
├── ai.py                     # Qwen / OpenAI / DeepSeek
├── speaker.py                # macOS say / Linux espeak-ng / Windows SAPI
├── audio_devices.py          # 麦克风和喇叭枚举
├── requirements.txt          # 跨平台公共依赖
├── requirements-whisper.txt  # Mac / faster-whisper
├── requirements-vosk.txt     # Raspberry Pi / Vosk
├── asr/
│   ├── __init__.py
│   ├── base.py
│   ├── audio.py               # sounddevice + WebRTC VAD 录音分段
│   ├── whisper_asr.py
│   └── vosk_asr.py
├── models/whisper/            # Whisper 首次运行时下载的模型缓存
├── vosk-model-cn/             # 放置完整 Vosk 中文模型（不随源码包提供）
└── vosk-model-small-cn/       # 放置 Vosk 小型中文模型（不随源码包提供）
```

旧工程根目录下的 `asr.py`、`base.py`、`vosk_asr.py`、`whisper_asr.py` 已移除，避免和 `asr/` 包重名冲突。

## 3. 配置

所有配置集中在 `config.py`。环境变量优先；未设置或为空时使用 `config.py` 中的默认值。

默认值为：

- AI：`qwen`
- AI 模型：`qwen4-max`
- ASR：`auto`，macOS 自动选择 Whisper，Linux 自动选择 Vosk
- Whisper 模型：`small`
- 输入设备：`None`，即操作系统默认麦克风
- 采样率：`16000 Hz`
- VAD：`mode=2`、`20ms` 帧
- 问题结束：连续静音 `1.1s`

### API Key

推荐环境变量：

```bash
export AI_API_KEY="你的百炼 API Key"
```

也兼容：

```bash
export DASHSCOPE_API_KEY="你的百炼 API Key"
```

也可以直接编辑 `config.py` 顶部的 `DEFAULT_API_KEY`。程序不会把密钥明文打印到终端。

可选环境变量：

```bash
export AI_NAME=qwen                 # qwen / openai / deepseek
export AI_MODEL=qwen4-max
export ASR_ENGINE=auto               # auto / whisper / vosk
export WHISPER_MODEL=small           # tiny / base / small / medium / large-v3 等
export WHISPER_DEVICE=auto           # auto / cpu / cuda
export WHISPER_COMPUTE_TYPE=int8
export INPUT_DEVICE=default          # 默认麦克风；也可填写设备编号或名称片段
export QUESTION_SILENCE_SECONDS=1.1
```

## 4. 安装依赖

先进入项目目录，并确保使用运行程序的同一个 Python 解释器：

```bash
cd voice_assistant
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### macOS：faster-whisper

```bash
python -m pip install -r requirements-whisper.txt
```

如 sounddevice 无法找到 PortAudio：

```bash
brew install portaudio
python -m pip install --force-reinstall sounddevice
```

确认导入使用的是当前虚拟环境：

```bash
python -c "from faster_whisper import WhisperModel; print('faster-whisper OK')"
```

注意：pip 安装名是 `faster-whisper`，Python 导入名是 `faster_whisper`。如果终端显示 `No module named faster_whisper`，通常是尚未安装，或安装到了另一个 Python 环境；使用 `python -m pip` 可以避免 pip/python 不对应。

### Raspberry Pi 4B：Vosk

```bash
sudo apt update
sudo apt install -y libportaudio2 portaudio19-dev espeak-ng
python -m pip install -r requirements-vosk.txt
```

如果系统 Python 启用了 externally-managed 限制，请在项目虚拟环境中安装，不建议使用 `sudo pip`。

## 5. Vosk 模型文件

你原工程中的 `vosk-model-cn` 和 `vosk-model-small-cn` 没有包含在本次上传的 ZIP 中，因为它们属于独立模型资源。本工程会自动在项目根目录检测模型：优先选择 `vosk-model-small-cn`，再选择 `vosk-model-cn`。

请把原工程中的模型文件夹内容原样复制回来，确认目录类似：

```text
voice_assistant/
├── vosk-model-cn/
│   ├── am/
│   ├── conf/
│   ├── graph/
│   └── ivector/
└── vosk-model-small-cn/
    ├── am/
    ├── conf/
    ├── graph/
    └── ivector/
```

如果模型放在其他位置，设置 `VOSK_MODEL_PATH`，例如：

```bash
export VOSK_MODEL_PATH="/home/pi/models/vosk-model-small-cn"
```

## 6. Whisper 模型

macOS 默认使用 `small` 多语言模型。首次启动会检查 Hugging Face 缓存；如果模型文件缺失，会从 `Systran/faster-whisper-small` 下载到 `models/whisper/`。本项目通过 `huggingface_hub.snapshot_download()` 显示文件下载进度，然后把本地模型目录交给 CTranslate2 加载。后续直接使用缓存，不需要重复下载。

建议首次运行前单独下载模型，便于观察下载进度，也避免把模型下载时间和麦克风初始化混在一起：

```bash
python download_whisper_model.py
```

下载成功后再启动：

```bash
python voice_assistant.py
```

日志会明确区分两个阶段：`阶段 1/2` 是模型缓存检查/下载；`阶段 2/2` 是从磁盘加载到 CTranslate2。原先 faster-whisper 内部的自动下载封装会关闭 tqdm 进度条，所以看起来可能长时间停留在初始化日志处；当前实现绕过该封装，直接调用 Hugging Face Hub 的下载接口显示进度。`HF_TOKEN` 是可选项，公开模型通常可以匿名下载；登录主要用于提高请求限额。首次下载需要网络连接和足够磁盘空间。

MacBook Air M 系列当前按 CTranslate2 CPU 路径运行，默认 `int8`。这不是 MLX/Metal 加速。若希望降低延迟，可以把 `WHISPER_MODEL` 改成 `base`；若优先考虑识别效果，可保留 `small`，也可尝试 `medium`（内存和耗时会增加）。

## 7. 启动和诊断

```bash
python voice_assistant.py
```

仅查看所有输入/输出音频设备：

```bash
python voice_assistant.py --list-devices
```

打印有效配置、系统默认麦克风/喇叭和程序实际使用的麦克风，然后退出：

```bash
python voice_assistant.py --check-config
```

默认 `INPUT_DEVICE` 不设置，程序自动使用系统默认麦克风。播放使用系统默认喇叭：macOS `say`、Linux `espeak-ng`、Windows SAPI。

## 8. 调整录音体验

如果用户说话中间停顿较长，误触发结束，可以增大：

```bash
export QUESTION_SILENCE_SECONDS=1.5
```

如果环境噪声导致 VAD 过于容易判定为讲话，可以把 `VAD_MODE` 调高到 `3`；如果轻声容易漏检，可试 `1`。WebRTC VAD 的模式范围是 `0` 到 `3`。

唤醒词识别使用独立的短语音片段，默认连续静音 `0.55s` 后提交 ASR。问题录音默认连续静音 `1.1s` 后结束。

## 9. 重要说明

- Mac 默认 `ASR_ENGINE=whisper`；Linux 默认 `ASR_ENGINE=vosk`。
- 树莓派默认使用 Vosk，避免在 Pi 4B 上强行运行较大的 Whisper 模型。
- 如果选择 Vosk，必须安装 `vosk` 并将模型资源放到项目根目录或设置 `VOSK_MODEL_PATH`。
- 如果选择 Whisper，必须在当前 Python 环境安装 `faster-whisper`。
- AI 语义纠错和最终回答合并为一次模型请求；这不能保证修复所有 ASR 错误。含义不明确时，Prompt 要求 AI 先澄清而不是猜测。
- 当前语音识别器采用“语音段完成后识别”，不是逐字实时字幕；唤醒延迟由 VAD 静音阈值和本地模型推理时间共同决定。
