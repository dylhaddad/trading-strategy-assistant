"""Thin wrapper around the LLM vendor. Everything vendor-specific (request format,
message format) lives in this file so swapping providers is a one-file change."""
import os
from dataclasses import dataclass, field

import anthropic

DEFAULT_MODEL = os.getenv("LLM_MODEL", "claude-sonnet-5-5")


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)


class AnthropicLLM:
    def __init__(self, model: str = DEFAULT_MODEL, max_tokens: int = 2000):
        self.model, self.max_tokens = model, max_tokens
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment

    def generate(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        resp = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens,
            system=system, messages=messages, tools=tools,
        )
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        return LLMResponse(text, calls)


# --- message-format helpers (Anthropic format) -------------------------------------
def user_message(text: str) -> dict:
    return {"role": "user", "content": text}


def assistant_message(resp: LLMResponse) -> dict:
    blocks = []
    if resp.text:
        blocks.append({"type": "text", "text": resp.text})
    blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.input}
               for c in resp.tool_calls]
    return {"role": "assistant", "content": blocks}


def tool_results_message(results: list[tuple[ToolCall, str, bool]]) -> dict:
    """results: (call, content_string, is_error). Errors go back so the model can retry."""
    return {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": c.id, "content": content, "is_error": is_err}
        for c, content, is_err in results
    ]}
