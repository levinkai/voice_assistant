#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""枚举输入/输出音频设备并标记系统默认设备和程序选用的麦克风。"""

from __future__ import annotations

from typing import Any

import sounddevice as sd

from config import VoiceAssistantConfig


def _device_name(device_id: int | None, devices: list[Any]) -> str:
    if device_id is None or device_id < 0 or device_id >= len(devices):
        return "未检测到"
    return str(devices[device_id].get("name", "未知设备"))


def _resolve_input_device(
    requested: int | str | None,
    default_id: int | None,
    devices: list[Any],
) -> int | None:
    if requested is None:
        return default_id
    if isinstance(requested, int):
        if not 0 <= requested < len(devices):
            return None
        return requested if int(devices[requested].get("max_input_channels", 0)) > 0 else None
    requested_lower = requested.casefold()
    for index, device in enumerate(devices):
        if (
            requested_lower in str(device.get("name", "")).casefold()
            and int(device.get("max_input_channels", 0)) > 0
        ):
            return index
    return None


def print_audio_devices(config: VoiceAssistantConfig | None = None) -> None:
    print("\n" + "=" * 72)
    print("音频设备")
    print("=" * 72)
    try:
        devices = list(sd.query_devices())
        default_pair = sd.default.device
        default_input = int(default_pair[0]) if default_pair and default_pair[0] is not None else None
        default_output = int(default_pair[1]) if default_pair and default_pair[1] is not None else None

        requested_input = config.input_device if config else None
        selected_input = _resolve_input_device(requested_input, default_input, devices)

        print(f"系统默认麦克风：[{default_input}] {_device_name(default_input, devices)}")
        print(f"程序使用麦克风：[{selected_input}] {_device_name(selected_input, devices)}")
        if requested_input is None:
            print("麦克风选择方式：跟随系统默认输入设备")
        else:
            print(f"麦克风选择方式：配置指定 {requested_input!r}")
        print(f"系统默认喇叭  ：[{default_output}] {_device_name(default_output, devices)}")
        print("喇叭选择方式  ：系统 TTS 使用操作系统当前默认输出设备")
        print("-" * 72)

        for index, device in enumerate(devices):
            max_input = int(device.get("max_input_channels", 0))
            max_output = int(device.get("max_output_channels", 0))
            if max_input and max_output:
                kinds = "麦克风/喇叭"
            elif max_input:
                kinds = "麦克风"
            elif max_output:
                kinds = "喇叭"
            else:
                kinds = "其他"

            markers = []
            if index == default_input:
                markers.append("系统默认麦克风")
            if index == selected_input:
                markers.append("程序使用麦克风")
            if index == default_output:
                markers.append("系统默认喇叭")

            suffix = f"  <{'；'.join(markers)}>" if markers else ""
            print(
                f"[{index:2d}] {kinds:<10} {device.get('name', '未知设备')} "
                f"(输入通道={max_input}, 输出通道={max_output}){suffix}"
            )
    except Exception as exc:
        print(f"无法查询音频设备：{exc}")
    print("=" * 72)
