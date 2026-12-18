#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""基于 faster-whisper 的中文语音识别。"""

from __future__ import annotations

import platform
import threading
import time

import numpy as np

from asr.audio import AudioRecorder
from asr.base import BaseASR
from config import VoiceAssistantConfig


class WhisperASR(BaseASR):
    def __init__(self, config: VoiceAssistantConfig, stop_event: threading.Event):
        super().__init__(config, stop_event)

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "当前 Python 环境没有安装 faster-whisper。\n"
                "请在项目虚拟环境中执行：\n"
                "python -m pip install -r requirements-whisper.txt\n"
                "注意：pip 包名是 faster-whisper，Python 导入名才是 faster_whisper。"
            ) from exc

        self.recorder = AudioRecorder(config, stop_event)
        self.model = self._load_model(WhisperModel)

    def _resolve_device(self) -> str:
        configured = self.config.whisper_device.lower()
        if configured != "auto":
            return configured

        # faster-whisper/CTranslate2 在 Apple Silicon 上使用 CPU 路径。
        # 这里不将其误标为 MLX 或 Metal 加速。
        if platform.system() == "Darwin":
            return "cpu"
        return "cpu"

    def _load_model(self, whisper_model_class):
        self.config.whisper_cache_dir.mkdir(parents=True, exist_ok=True)
        device = self._resolve_device()
        compute_type = self.config.whisper_compute_type

        print("=" * 64)
        print("正在加载 faster-whisper")
        print(f"模型           : {self.config.whisper_model}")
        print(f"设备           : {device}")
        print(f"计算精度       : {compute_type}")
        print(f"模型缓存       : {self.config.whisper_cache_dir}")
        print("首次运行可能需要从 Hugging Face 下载模型。")
        print("=" * 64)

        try:
            model = whisper_model_class(
                self.config.whisper_model,
                device=device,
                compute_type=compute_type,
                cpu_threads=self.config.whisper_cpu_threads,
                download_root=str(self.config.whisper_cache_dir),
            )
        except Exception as exc:
            raise RuntimeError(
                "faster-whisper 模型加载失败。请检查模型名称、网络连接、磁盘空间，"
                f"以及 CTranslate2 运行环境。原始错误：{exc}"
            ) from exc

        print("✅ faster-whisper 模型加载完成")
        return model

    def _transcribe(self, audio: np.ndarray) -> str | None:
        if audio.size == 0:
            return None

        # faster-whisper 的 NumPy 输入按 16kHz 解释；若配置了其他 VAD 采样率，先重采样。
        if self.config.sample_rate != 16000:
            target_length = max(1, round(audio.size * 16000 / self.config.sample_rate))
            old_positions = np.arange(audio.size, dtype=np.float64)
            new_positions = np.linspace(0, audio.size - 1, target_length, dtype=np.float64)
            audio = np.interp(new_positions, old_positions, audio).astype(np.float32)

        segments, info = self.model.transcribe(
            audio,
            language=self.config.whisper_language,
            beam_size=self.config.whisper_beam_size,
            temperature=0.0,
            condition_on_previous_text=False,
            vad_filter=False,  # 录音阶段已经使用 WebRTC VAD 分段
            initial_prompt=self.config.whisper_initial_prompt or None,
        )

        # faster-whisper 返回 generator；必须迭代才会真正执行转录。
        text = "".join(segment.text for segment in segments).strip()
        if text:
            language = getattr(info, "language", self.config.whisper_language)
            probability = getattr(info, "language_probability", 0.0)
            print(f"ASR 语言：{language}（置信度 {probability:.2f}）")
            print(f"ASR 原文：{text}")
            return text
        return None

    def wait_for_wakeup(self) -> bool:
        print(f"\n🎤 等待唤醒词：{' / '.join(self.config.wake_words)}")
        next_status_time = time.monotonic() + 30.0

        while not self.stop_event.is_set():
            audio = self.recorder.record_until_silence(
                start_timeout=self.config.wake_poll_seconds,
                silence_duration=self.config.wake_silence_seconds,
                max_duration=self.config.wake_max_record_seconds,
            )
            if audio is None:
                if time.monotonic() >= next_status_time:
                    print("仍在等待唤醒词……")
                    next_status_time = time.monotonic() + 30.0
                continue

            text = self._transcribe(audio)
            if text and self._contains_wake_word(text):
                print("✅ 已唤醒")
                return True

        return False

    def _contains_wake_word(self, text: str) -> bool:
        normalized = self._normalize(text)
        return any(self._normalize(word) in normalized for word in self.config.wake_words)

    @staticmethod
    def _normalize(text: str) -> str:
        return "".join(
            char.lower()
            for char in text
            if char.isalnum() or "\u4e00" <= char <= "\u9fff"
        )

    def listen_question(self) -> str | None:
        print("🎤 请说出你的问题，停顿片刻即可自动结束。")
        audio = self.recorder.record_until_silence(
            start_timeout=self.config.question_start_timeout,
            silence_duration=self.config.question_silence_seconds,
            max_duration=self.config.question_max_record_seconds,
        )
        if audio is None:
            print("⚠️ 没有检测到有效语音，或等待提问超时。")
            return None

        print(f"录音完成：{audio.size / self.config.sample_rate:.1f} 秒，正在识别……")
        return self._transcribe(audio)

    def clear_audio_queue(self) -> None:
        self.recorder.clear_audio_queue()

    def close(self) -> None:
        self.recorder.close()
