#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跨平台语音问答助手入口。

流程：等待唤醒词 -> 播放提示 -> 静音检测录制问题 -> ASR -> AI 语义还原并回答 -> TTS。
问题结束不再依赖“请回答”，而是由 WebRTC VAD 检测连续静音。

项目结构：
voice_assistant/
├── voice_assistant.py
├── config.py                 # 唯一配置入口
├── ai.py                     # AI语义修正及问答
├── speaker.py                # 系统语音播放
├── audio_devices.py          # 音频设备检测
├── requirements.txt
├── requirements-whisper.txt
├── requirements-vosk.txt
│
├── asr/
│   ├── __init__.py
│   ├── base.py
│   ├── audio.py              # 完整录音及VAD
│   ├── whisper_asr.py
│   └── vosk_asr.py
│
├── models/
│   └── README.txt
│
├── vosk-model-cn/            # 保留原有模型
└── vosk-model-small-cn/      # 保留原有模型

录音流程：
等待麦克风检测到语音

开始缓存 PCM 音频

持续进行 WebRTC VAD 检测

连续静音达到 1.1 秒

结束录音，交给 ASR

API调用：
Whisper / Vosk
      |
      v
原始语音识别文本
      |
      v
AI Prompt
      |
      +-- 语义纠错
      |
      +-- 多音字纠错
      |
      +-- 专有名词还原
      |
      v
直接回答问题
      |
      v
TTS


"""

from __future__ import annotations

import argparse
import platform
import signal
import threading
import time

import sounddevice as sd

from ai import GeneralAI
from asr.vosk_asr import VoskASR
from asr.whisper_asr import WhisperASR
from audio_devices import print_audio_devices
from config import VoiceAssistantConfig, load_config, print_config
from speaker import SystemSpeaker


class VoiceAssistant:
    def __init__(self, config: VoiceAssistantConfig, stop_event: threading.Event | None = None):
        self.config = config
        self.stop_event = stop_event or threading.Event()
        engine = config.resolved_asr_engine

        print(f"正在初始化 ASR：{engine}")
        if engine == "whisper":
            self.asr = WhisperASR(config, self.stop_event)
        elif engine == "vosk":
            self.asr = VoskASR(config, self.stop_event)
        else:  # 防止 resolved_asr_engine 未来扩展时静默走错分支
            raise ValueError(f"不支持的 ASR 引擎：{engine}")

        self.ai = GeneralAI(config)
        self.speaker = SystemSpeaker(config)

    def run(self) -> None:
        print("\n" + "=" * 72)
        print("语音问答助手已启动")
        print(f"操作系统：{platform.system()} {platform.machine()}")
        print(f"AI：{self.config.ai_name} / {self.config.ai_model}")
        print(f"ASR：{self.config.resolved_asr_engine}")
        print("唤醒词：" + " / ".join(self.config.wake_words))
        print("提问结束方式：停顿片刻，自动结束录音")
        print("按 Ctrl+C 退出")
        print("=" * 72)

        self.speaker.speak(self.config.tts_startup_text)

        while not self.stop_event.is_set():
            try:
                # 1. 等待唤醒词
                if not self.asr.wait_for_wakeup():
                    continue

                # 2. 播放提示并录制完整问题。录音模块会自行等待用户开始说话。
                self.asr.clear_audio_queue()
                self.speaker.speak(self.config.tts_question_prompt)
                question = self.asr.listen_question()

                if not question:
                    if self.stop_event.is_set():
                        break
                    self.speaker.speak(self.config.tts_question_retry)
                    continue

                print("\n" + "-" * 72)
                print(f"语音识别原文：{question}")
                print("AI 正在结合上下文修正可能的语音识别错误并回答……")

                # 3. 单次 LLM 请求：内部进行 ASR 语义还原，然后直接回答。
                answer = self.ai.answer(question)
                if not answer:
                    self.speaker.speak(self.config.tts_ai_error)
                    continue

                print("\nAI 回答：")
                print(answer)
                print("-" * 72)

                # 4. 朗读答案，随后回到唤醒状态。
                self.speaker.speak(answer)
                print("↩️ 已返回唤醒监听状态")

            except KeyboardInterrupt:
                self.stop_event.set()
            except Exception as exc:
                print(f"❌ 本轮执行异常：{type(exc).__name__}: {exc}")
                if not self.stop_event.is_set():
                    try:
                        self.speaker.speak(self.config.tts_runtime_error)
                    except Exception:
                        pass
                    time.sleep(0.5)

        print("\n语音助手已退出")

    def stop(self) -> None:
        self.stop_event.set()
        try:
            self.asr.close()
        except Exception:
            pass


def _print_device_list() -> None:
    try:
        print(sd.query_devices())
    except Exception as exc:
        print(f"查询音频设备失败：{exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="跨平台语音问答助手")
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="仅列出系统音频设备",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="打印有效配置和音频设备后退出",
    )
    args = parser.parse_args()

    if args.list_devices:
        _print_device_list()
        return 0

    config = load_config()
    print_config(config)
    print_audio_devices(config)
    if args.check_config:
        return 0

    if not config.api_key:
        print(
            "⚠️ 尚未配置 AI API Key。请编辑 config.py 中的 DEFAULT_API_KEY，"
            "或设置 AI_API_KEY / DASHSCOPE_API_KEY 环境变量。"
        )
        return 2

    assistant: VoiceAssistant | None = None
    shutdown_event = threading.Event()

    def request_shutdown(signum, frame) -> None:
        print(f"\n收到退出信号 {signum}，正在停止……")
        shutdown_event.set()
        if assistant is not None:
            assistant.stop()

    signal.signal(signal.SIGINT, request_shutdown)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, request_shutdown)

    try:
        assistant = VoiceAssistant(config, shutdown_event)
        assistant.run()
    except KeyboardInterrupt:
        print("\n用户请求退出")
    except Exception as exc:
        print(f"❌ 启动失败：{type(exc).__name__}: {exc}")
        return 1
    finally:
        if assistant is not None:
            assistant.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
