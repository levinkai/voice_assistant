#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

from abc import ABC, abstractmethod
import threading

from config import VoiceAssistantConfig


class BaseASR(ABC):
    """语音识别引擎统一接口。"""

    def __init__(self, config: VoiceAssistantConfig, stop_event: threading.Event):
        self.config = config
        self.stop_event = stop_event

    @abstractmethod
    def wait_for_wakeup(self) -> bool:
        """等待配置中的唤醒词；程序停止时返回 False。"""
        raise NotImplementedError

    @abstractmethod
    def listen_question(self) -> str | None:
        """录制用户问题，静音达到阈值后停止并返回识别文本。"""
        raise NotImplementedError

    def clear_audio_queue(self) -> None:
        """清除残留音频；具体实现可以覆盖。"""
        return None

    @abstractmethod
    def close(self) -> None:
        """释放 ASR 资源。"""
        raise NotImplementedError
