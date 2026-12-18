#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""通用 AI 问答接口：在一次请求中完成 ASR 语义还原和问题回答。"""

from __future__ import annotations

from dataclasses import replace

from config import (
    DEFAULT_DEEPSEEK_BASE_URL,
    DEFAULT_QWEN_BASE_URL,
    VoiceAssistantConfig,
    load_config,
)


class GeneralAI:
    def __init__(self, config: VoiceAssistantConfig):
        self.config = config
        if not config.api_key:
            raise ValueError(
                "尚未配置 AI API Key。请在 config.py 的 DEFAULT_API_KEY 中填写，"
                "或设置 AI_API_KEY / DASHSCOPE_API_KEY 环境变量。"
            )
        self.client = self._create_client()

    def _create_client(self):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "当前 Python 环境没有安装 openai。请执行：python -m pip install openai"
            ) from exc
        provider = self.config.ai_name.lower()
        base_url = self.config.ai_base_url.strip()

        if provider == "qwen":
            base_url = base_url or DEFAULT_QWEN_BASE_URL
        elif provider == "deepseek":
            base_url = base_url or DEFAULT_DEEPSEEK_BASE_URL
        elif provider != "openai":
            raise ValueError(
                f"不支持的 AI 类型：{provider}。支持 qwen、openai、deepseek。"
            )

        kwargs = {
            "api_key": self.config.api_key,
            "timeout": self.config.ai_timeout_seconds,
        }
        if base_url:
            kwargs["base_url"] = base_url
        return OpenAI(**kwargs)

    def answer(self, raw_question: str) -> str | None:
        """将原始 ASR 文本直接交给 LLM，由 Prompt 内部纠错后回答。"""
        question = raw_question.strip()
        if not question:
            return None

        try:
            response = self.client.chat.completions.create(
                model=self.config.ai_model,
                messages=[
                    {"role": "system", "content": self.config.system_prompt},
                    {"role": "user", "content": question},
                ],
            )
            answer = response.choices[0].message.content
            if isinstance(answer, str) and answer.strip():
                return answer.strip()
            raise RuntimeError("AI 返回了空答案")
        except Exception as exc:
            print(f"❌ AI 调用失败：{exc}")
            return None


def answer_general_question(
    ai_name: str,
    api_key: str,
    question: str,
    model: str | None = None,
) -> str | None:
    """兼容原有函数调用方式的便捷接口。"""
    config = load_config()
    config = replace(
        config,
        ai_name=ai_name.lower(),
        api_key=api_key,
        ai_model=model or config.ai_model,
    )
    return GeneralAI(config).answer(question)
