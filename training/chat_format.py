"""Single shared Chat/Coder text format used by Numi-BOLT training examples."""
from __future__ import annotations

from typing import Any

ROLE_NAMES = {
    "system": "System",
    "developer": "Developer",
    "user": "User",
    "assistant": "Assistant",
    "tool": "Tool",
}


def normalize_messages(record: dict[str, Any]) -> tuple[list[dict[str, str]], str]:
    """Return context messages and the final assistant target."""
    messages = record.get("messages") or record.get("conversations")
    if isinstance(messages, list):
        cleaned: list[dict[str, str]] = []
        for item in messages:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or item.get("from") or "").strip().lower()
            content = item.get("content") or item.get("value") or item.get("text")
            if role in ROLE_NAMES and isinstance(content, str) and content.strip():
                cleaned.append({"role": role, "content": content.strip()})
        if not cleaned or cleaned[-1]["role"] != "assistant":
            raise ValueError("Each messages example must end with an assistant message")
        return cleaned[:-1], cleaned[-1]["content"]

    prompt = record.get("prompt") or record.get("instruction") or record.get("question")
    response = record.get("response") or record.get("output") or record.get("answer")
    if isinstance(prompt, str) and isinstance(response, str) and prompt.strip() and response.strip():
        return [{"role": "user", "content": prompt.strip()}], response.strip()
    raise ValueError("Expected messages[] ending in assistant, or prompt/response strings")


def format_assistant_prefix(context: list[dict[str, str]]) -> str:
    parts = []
    for message in context:
        role = ROLE_NAMES[message["role"]]
        parts.append(f"{role}:\n{message['content']}\n")
    parts.append("Assistant:\n")
    return "".join(parts)


def format_full_conversation(messages: list[dict[str, str]]) -> str:
    parts = []
    for message in messages:
        role = ROLE_NAMES.get(message.get("role", ""), "User")
        parts.append(f"{role}:\n{message.get('content', '')}\n")
    return "".join(parts)
