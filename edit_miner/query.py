from __future__ import annotations

import json
import os
import random
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .base5w import content_to_text
from .sft import build_context_messages_for_unit
from .types import FileUnit, JsonDict


DEFAULT_QUERY_SYSTEM_PROMPT = (
    "You write the initial user request for an SFT sample. In the final SFT sample, "
    "this query appears first; after it, the assistant will inspect the "
    "current repository context with source-specific read/view tools and then "
    "perform the provided target_span. "
    "Infer the smallest coherent task that explains the intentional writes in "
    "target_span. Treat target_span as "
    "authoritative and focus on what it changes. Use original_user_query "
    "only as background for domain and language, not as the scope authority. "
    "Do not ask for the whole original app unless target_span itself builds the "
    "whole app, and do not add earlier or later trajectory steps. Keep the "
    "request natural, concise, and close to how a human would ask. Cover the "
    "core semantic units of the target change without broadening beyond the "
    "target_span. Include the core behavior, repair, cleanup, "
    "file/component/API/route scope only when needed to identify the change. "
    "If target_span is mainly a cleanup or lint/import fix, ask for that "
    "cleanup directly; otherwise do not overfocus on incidental implementation "
    "details. Do not mention tool resets, "
    "lost files, target code, exact final contents, hidden constants, or "
    "low-level implementation details. Return JSON with keys query and notes; "
    "notes should briefly state the inferred target intent and any abstraction "
    "used."
)


@dataclass
class LLMConfig:
    base_url: str
    model: str
    api_key_env: str = "OPENAI_API_KEY"
    api_key: str = ""
    api_style: str = "openai_chat"
    auth_header: str = "Authorization"
    auth_prefix: str = ""
    timeout_s: float = 1800.0
    max_retries: int = 5
    max_tokens: Optional[int] = None
    temperature: Optional[float] = 0.2
    top_p: Optional[float] = 0.95
    trust_env_proxy: bool = False


class OpenAICompatibleClient:
    """Minimal LLM client with raw-key auth and chat/messages endpoint support."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.api_key = (config.api_key or os.environ.get(config.api_key_env, "")).strip()
        if not self.api_key:
            raise RuntimeError(
                f"Missing API key: set api_key in config or environment variable {config.api_key_env}"
            )
        self.session = requests.Session()
        self.session.trust_env = bool(config.trust_env_proxy)
        adapter = HTTPAdapter(
            pool_connections=50,
            pool_maxsize=50,
            max_retries=Retry(
                total=0,
                backoff_factor=0,
                status_forcelist=[429, 500, 502, 503, 504],
                allowed_methods=frozenset(["POST"]),
            ),
        )
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

    def create_message(self, messages: List[JsonDict]) -> JsonDict:
        payload = self._build_payload(messages)
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
        if self.config.top_p is not None:
            payload["top_p"] = self.config.top_p
        url = self._request_url()
        attempts = 0
        while True:
            try:
                resp = self.session.post(
                    url,
                    headers={
                        "Content-Type": "application/json",
                        self.config.auth_header: self._auth_value(),
                    },
                    json=payload,
                    timeout=self.config.timeout_s,
                )
                if resp.status_code == 200:
                    return self._normalize_response(resp.json())
                attempts += 1
                if attempts > self.config.max_retries:
                    resp.raise_for_status()
                time.sleep(random.choice([1, 3, 5]))
            except Exception as exc:  # pragma: no cover - network path
                attempts += 1
                if attempts > self.config.max_retries:
                    return {"error": str(exc)}
                time.sleep(random.choice([1, 3, 5]))

    def _auth_value(self) -> str:
        prefix = self.config.auth_prefix.strip()
        if not prefix:
            return self.api_key
        if self.api_key.lower().startswith(prefix.lower() + " "):
            return self.api_key
        return f"{prefix} {self.api_key}"

    def _request_url(self) -> str:
        if self._uses_messages_endpoint():
            return self._messages_url()
        return self._chat_completions_url()

    def _chat_completions_url(self) -> str:
        base = self.config.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def _messages_url(self) -> str:
        base = self.config.base_url.rstrip("/")
        if base.endswith("/messages"):
            return base
        return f"{base}/messages"

    def _uses_messages_endpoint(self) -> bool:
        style = self.config.api_style.strip().lower().replace("-", "_")
        return style in {"messages", "anthropic_messages"} or self.config.base_url.rstrip("/").endswith("/messages")

    def _build_payload(self, messages: List[JsonDict]) -> JsonDict:
        if not self._uses_messages_endpoint():
            return {
                "model": self.config.model,
                "messages": messages,
            }
        system_chunks: List[str] = []
        converted: List[JsonDict] = []
        for msg in messages:
            role = str(msg.get("role") or "user")
            content = message_content_to_text(msg.get("content"))
            if role == "system":
                system_chunks.append(content)
                continue
            if role not in {"user", "assistant"}:
                content = f"{role}: {content}"
                role = "user"
            converted.append({"role": role, "content": content})
        if not converted:
            converted.append({"role": "user", "content": ""})
        payload: JsonDict = {
            "model": self.config.model,
            "messages": converted,
            "max_tokens": int(self.config.max_tokens or 4096),
        }
        if system_chunks:
            payload["system"] = "\n\n".join(chunk for chunk in system_chunks if chunk)
        return payload

    def _normalize_response(self, response: JsonDict) -> JsonDict:
        if not self._uses_messages_endpoint() or "choices" in response:
            return response
        return {
            "choices": [{"message": {"content": messages_response_text(response)}}],
            "raw_response": response,
        }


def load_llm_config(path: str) -> LLMConfig:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base_url_env = str(cfg.get("base_url_env") or "").strip()
    base_url = str(
        cfg.get("base_url")
        or (os.environ.get(base_url_env, "") if base_url_env else "")
    ).strip()
    if not base_url:
        source = f"environment variable {base_url_env}" if base_url_env else "base_url"
        raise RuntimeError(f"Missing API base URL: set {source}")
    return LLMConfig(
        base_url=base_url,
        model=str(cfg["model"]),
        api_key_env=str(cfg.get("api_key_env") or "OPENAI_API_KEY"),
        api_key=str(cfg.get("api_key") or ""),
        api_style=str(cfg.get("api_style") or "openai_chat"),
        auth_header=str(cfg.get("auth_header") or "Authorization"),
        auth_prefix=str(cfg.get("auth_prefix") or ""),
        timeout_s=float(cfg.get("timeout_s") or 1800.0),
        max_retries=int(cfg.get("max_retries") or 5),
        max_tokens=int(cfg["max_tokens"]) if cfg.get("max_tokens") is not None else None,
        temperature=float(cfg.get("temperature") if cfg.get("temperature") is not None else 0.2),
        top_p=float(cfg.get("top_p") if cfg.get("top_p") is not None else 0.95),
        trust_env_proxy=bool(cfg.get("trust_env_proxy", False)),
    )


def generate_query_for_unit(
    unit: FileUnit,
    client: OpenAICompatibleClient,
    *,
    system_prompt: Optional[str] = None,
) -> Tuple[str, str]:
    response = client.create_message(build_constructor_messages(unit, system_prompt=system_prompt))
    if "error" in response:
        raise RuntimeError(str(response["error"]))
    content = _extract_openai_content(response)
    parsed = _parse_query_json(content)
    return parsed.get("query", "").strip(), parsed.get("notes", "").strip()


def build_constructor_messages(unit: FileUnit, *, system_prompt: Optional[str] = None) -> List[JsonDict]:
    context_messages = build_context_messages_for_unit(unit)
    payload = {
        "target_files": unit.target_files,
        "original_user_query": unit.original_user_query,
        "context_snapshot_messages": context_messages,
        "target_span": [_strip_reasoning_content(m) for m in unit.target_messages],
    }
    system = system_prompt or DEFAULT_QUERY_SYSTEM_PROMPT
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def check_query_leakage(query: str, unit: FileUnit) -> List[str]:
    warnings: List[str] = []
    if not query.strip():
        return ["empty_query"]
    target_text = _messages_text(unit.target_messages)
    context_text = "\n".join(unit.context_snapshot.values())
    for value in _iter_string_values(unit.target_messages):
        stripped = value.strip()
        if len(stripped) < 60:
            continue
        if stripped in context_text:
            continue
        if stripped in query:
            warnings.append("contains_target_string_field")
            break
    for line in target_text.splitlines():
        stripped = line.strip()
        if len(stripped) < 60:
            continue
        if stripped in context_text:
            continue
        if stripped in query:
            warnings.append("contains_target_only_line")
            break
    if _max_token_overlap(query, target_text, context_text) >= 14:
        warnings.append("high_target_ngram_overlap")
    return warnings


def _extract_openai_content(response: Mapping[str, Any]) -> str:
    choices = response.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return str(message.get("content") or "")


def message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: List[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, Mapping):
                if item.get("type") == "text" or "text" in item:
                    chunks.append(str(item.get("text") or ""))
                else:
                    chunks.append(json.dumps(item, ensure_ascii=False))
            else:
                chunks.append(str(item))
        return "\n".join(chunk for chunk in chunks if chunk)
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False) if isinstance(content, Mapping) else str(content)


def messages_response_text(response: Mapping[str, Any]) -> str:
    content = response.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: List[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, Mapping):
                if item.get("type") == "text" or "text" in item:
                    chunks.append(str(item.get("text") or ""))
                elif "content" in item:
                    chunks.append(message_content_to_text(item.get("content")))
                else:
                    chunks.append(json.dumps(item, ensure_ascii=False))
            else:
                chunks.append(str(item))
        return "\n".join(chunk for chunk in chunks if chunk)
    if isinstance(response.get("message"), Mapping):
        return message_content_to_text(response["message"].get("content"))
    return ""


def _parse_query_json(text: str) -> Dict[str, str]:
    cleaned = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL)
    if fenced:
        cleaned = fenced.group(1).strip()
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        return {"query": cleaned, "notes": "non_json_response"}
    if not isinstance(obj, Mapping):
        return {"query": cleaned, "notes": "non_object_response"}
    return {"query": str(obj.get("query") or ""), "notes": str(obj.get("notes") or "")}


def _strip_reasoning_content(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(k): _strip_reasoning_content(v)
            for k, v in value.items()
            if k != "reasoning_content"
        }
    if isinstance(value, list):
        return [_strip_reasoning_content(item) for item in value]
    return value


def _first_user(messages: List[Mapping[str, Any]]) -> str:
    for msg in messages:
        if msg.get("role") == "user":
            return content_to_text(msg.get("content"))
    return ""


def _messages_text(messages: List[Mapping[str, Any]]) -> str:
    return json.dumps(messages, ensure_ascii=False, sort_keys=True)


def _max_token_overlap(query: str, target_text: str, context_text: str) -> int:
    q_tokens = _tokens(query)
    target_tokens = _tokens(target_text)
    context_tokens = set(_tokens(context_text))
    target_only = [t for t in target_tokens if t not in context_tokens]
    max_run = 0
    q = " ".join(q_tokens)
    for n in range(14, min(40, len(target_only)) + 1):
        for i in range(0, len(target_only) - n + 1):
            phrase = " ".join(target_only[i : i + n])
            if phrase in q:
                max_run = max(max_run, n)
    return max_run


def _tokens(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9_./:-]+", text)


def _iter_string_values(value: Any) -> List[str]:
    out: List[str] = []
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, Mapping):
        for item in value.values():
            out.extend(_iter_string_values(item))
    elif isinstance(value, list):
        for item in value:
            out.extend(_iter_string_values(item))
    return out
