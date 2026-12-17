"""Centralized AI gateway environment-driven foundation for Batch 2.

This module follows the approved AI gateway environment-driven concept for Batch 2:
- task-based routing policy driven by PROJECT_STATUS (development vs production);
- explicit task contracts for LLM and Embedding routing;
- separate auditable key pools for OpenAI and Dashscope;
- provider-agnostic embedding path fixed to 1536 dimensions;
- intra-provider LLM fallback only for the active profile provider;
- typed gateway errors for exhaustion, provider failure, and validation.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import socket
import threading
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse
from typing import Any

try:
    from langchain_openai import ChatOpenAI
except ImportError:  # pragma: no cover - handled by runtime validation.
    ChatOpenAI = None

try:
    from openai import APIConnectionError, AsyncOpenAI, OpenAI
except ImportError:  # pragma: no cover - handled by runtime validation.
    APIConnectionError = Exception
    AsyncOpenAI = None
    from openai import OpenAI

from app.core.config import get_settings

logger = logging.getLogger(__name__)

EMBEDDING_DIMENSION = 1536

ROUTING_POLICY: dict[str, dict[str, Any]] = {
    "development": {
        "llm_provider": "dashscope",
        "embedding_provider": "dashscope",
        "embeddings": {
            "default": "text-embedding-v4",
        },
        "providers": {
            "openai": {
                "base_url": None,
            },
            "dashscope": {
                "base_url": "https://ws-3zxwxknmp91r3atr.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
            },
            "tukeria": {
                "base_url": "http://localhost:20128/v1"
                # "base_url": "https://api.kelontongai.id/v1",
            },
        },
        "tasks": {
            "chatbot": {
                "models": ["qwen-max", "qwen-plus", "qwen-turbo"],
                "params": {"temperature": 0.3},
            },
            "ingestion": {
                "models": ["qwen-plus", "qwen-turbo"],
                "params": {"temperature": 0.0},
            },
            "edge_reasoning": {
                "provider": "dashscope",
                "models": ["qwen-plus", "qwen-turbo"],
                "response_mode": "json_object",
                "params": {"temperature": 0.2},
            },
            "comparative": {
                "models": ["qwen-turbo"],
                "params": {"temperature": 0.1},
            },
            "synthetic_generator": {
                "models": ["qwen-max", "qwen-plus", "qwen-turbo"],
                "params": {"temperature": 0.0},
            },
            "deepeval_judge": {
                "models": ["qwen-max", "qwen-plus", "qwen-turbo"],
                "params": {"temperature": 0.0},
            },
        },
    },
    "production": {
        "llm_provider": "openai",
        "embedding_provider": "openai",
        "embeddings": {
            "default": "text-embedding-3-small",
        },
        "providers": {
            "openai": {
                "base_url": None,
            },
            "dashscope": {
                "base_url": "https://ws-3zxwxknmp91r3atr.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
            },
            "tukeria": {
                "base_url": "http://localhost:20128/v1"
                # "base_url": "https://api.kelontongai.id/v1",
            },
        },
        "tasks": {
            "chatbot": {
                "models": ["gpt-5-nano", "gpt-5.4-mini", "gpt-5.4-nano"],
                "params": {"temperature": 0.3},
            },
            "ingestion": {
                "models": ["gpt-5-nano", "gpt-5.4-nano"],
                "params": {"temperature": 0.0},
            },
            "edge_reasoning": {
                "provider": "openai",
                "models": ["gpt-5-nano", "gpt-5.4-mini"],
                "response_mode": "json_schema",
                "params": {"temperature": 0.2},
            },
            "comparative": {
                "models": ["gpt-5.4-nano"],
                "params": {"temperature": 0.1},
            },
            "synthetic_generator": {
                "models": ["gpt-5.4-nano", "gpt-5.4-mini", "gpt-5.4-nano"],
                "params": {"temperature": 0.0},
            },
            "deepeval_judge": {
                "provider": "tukeria",
                "models": ["belo/gl/opus-5"],
                "response_mode": "json_object",
                "params": {"temperature": 0.0},
            },
            "synthetic_node_critic": {
                "models": ["gpt-5.4-nano", "gpt-5.4-mini", "gpt-5.4-nano"],
                "params": {"temperature": 0.0},
            },
        },
    },
    "TUKERIA_PROVIDER": {
        "llm_provider": "tukeria",
        "embedding_provider": "openai",
        "embeddings": {
            "default": "text-embedding-3-small",
        },
        "providers": {
            "openai": {
                "base_url": None,
            },
            "dashscope": {
                "base_url": "https://ws-3zxwxknmp91r3atr.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
            },
            "tukeria": {
                "base_url": "http://localhost:20128/v1"
                # "base_url": "https://api.kelontongai.id/v1",
            },
        },
        "tasks": {
            "chatbot": {
                # "models": ["belo/gl/claude-opus-5"],
                # "models": ["hv/gpt-5.6-sol"],
                "models": ["GPT-FAMILY"],
                # "models": ["combo-opus"],
                "params": {"max_tokens": 4096},
            },
            "ingestion": {
                # "models": ["hv/gpt-5.6-sol"],
                "models": ["GPT-FAMILY"],
                "params": {"max_tokens": 4096},
            },
            "edge_reasoning": {
                "provider": "tukeria",
                "models": ["GPT-FAMILY"],
                # "models": ["hv/gpt-5.6-sol"],
                "response_mode": "json_object",
                "params": {"max_tokens": 4096},
            },
            "comparative": {
                # "models": ["hv/gpt-5.6-sol"],
                # "models": ["cx/gpt-5.6-luna"],
                "models": ["GPT-FAMILY"],
                "params": {"max_tokens": 4096},
            },
            "synthetic_generator": {
                # "models": ["hv/gpt-5.6-sol"],
                "models": ["GPT-FAMILY"],
                # "models": ["belo/gl/claude-opus-5"],
                # "models": ["cx/gpt-5.6-luna"],
                "params": {"max_tokens": 4096},
            },
            "deepeval_judge": {
                # "models": ["belo/gl/gpt-5.6-sol"],
                # "models": ["cx/gpt-5.6-luna"],
                # "models": ["gpt-5.6-sol"],
                "models": ["GPT-FAMILY"],
                "params": {"max_tokens": 4096},
            },
            "synthetic_node_critic": {
                # "models": ["belo/gl/gpt-5.6-sol"],
                # "models": ["cx/gpt-5.6-luna"],
                # "models": ["gpt-5.6-sol"],
                "models": ["GPT-FAMILY"],
                "params": {"max_tokens": 4096},
            },
        },
    },
}


def _build_legacy_profiles(
    routing_policy: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Derive the legacy profile view from the task-based routing policy."""
    return {
        profile_name: {
            "llm_provider": profile_config["llm_provider"],
            "embedding_provider": profile_config["embedding_provider"],
            "embedding_model": profile_config["embeddings"]["default"],
        }
        for profile_name, profile_config in routing_policy.items()
    }


def _build_legacy_providers(
    routing_policy: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Derive the legacy provider view from the task-based routing policy."""
    provider_registry: dict[str, dict[str, Any]] = {}
    for profile_config in routing_policy.values():
        tasks = profile_config.get("tasks", {})
        for provider_name, provider_config in profile_config.get("providers", {}).items():
            provider_entry = provider_registry.setdefault(
                provider_name,
                {
                    "llm_models": [],
                    "base_url": provider_config.get("base_url"),
                },
            )
            if provider_entry["base_url"] != provider_config.get("base_url"):
                raise ValueError(
                    f"Provider base_url mismatch detected for '{provider_name}'."
                )

            if provider_name != profile_config["llm_provider"]:
                continue

            for task_config in tasks.values():
                for model_name in task_config.get("models", []):
                    if model_name not in provider_entry["llm_models"]:
                        provider_entry["llm_models"].append(model_name)

    return provider_registry


PROFILES: dict[str, dict[str, Any]] = _build_legacy_profiles(ROUTING_POLICY)


class AIGatewayError(RuntimeError):
    """Base error for gateway-controlled runtime failures."""


class AIGatewayInitializationError(AIGatewayError):
    """Raised when gateway initialization cannot satisfy target-state rules."""


class AIGatewayValidationError(AIGatewayError):
    """Raised when a caller sends an invalid gateway request."""


class ProviderRequestError(AIGatewayError):
    """Raised when an active provider request fails without a retry path."""


class StructuredOutputIncompleteError(AIGatewayError):
    """Raised when a structured task has no complete final answer content."""


class EmbeddingPathExhaustedError(AIGatewayError):
    """Raised when all embedding keys are exhausted for the fixed model path."""


class LLMPathExhaustedError(AIGatewayError):
    """Raised when all keys and models fail in the active provider path."""


class LangChainPathExhaustedError(AIGatewayError):
    """Raised when all LangChain fallback candidates fail."""


STRUCTURED_OUTPUT_CONTRACTS: dict[str, dict[str, Any]] = {
    "pass1_selector": {
        "required_keys": ("selected_parent_ids",),
        "max_root_type": "object",
    },
    "pass2_flat_node": {
        "required_keys": (
            "background",
            "methodology",
            "gap",
            "objective",
            "futurework",
        ),
        "max_root_type": "object",
    },
    "synthetic_node_reference": {
        "required_keys": (
            "title",
            "abstract",
            "keywords",
            "pillars",
            "evidence_snippets",
        ),
        "max_root_type": "object",
        "accepted_shapes": ("nested_pillars",),
    },
    "critic": {
        "required_keys": (),
        "max_root_type": "object",
    },
    "bridge_edge_schema": {
        "required_keys": (
            "domain_compatible",
            "background",
            "methodology",
            "gap",
            "objective",
            "futurework",
        ),
        "max_root_type": "object",
    },
    "repair": {
        "required_keys": (),
        "max_root_type": "object",
        "accepted_shapes": ("flat_pillars", "nested_pillars"),
    },
}

PROVIDER_CAPABILITIES: dict[str, dict[str, Any]] = {
    "openai": {
        "json_object": True,
        "json_schema": True,
        "tool_calling": True,
        "thinking_control": False,
        "content_path": "choices[0].message.content",
        "reasoning_path": "choices[0].message.reasoning_content",
        "finish_reason_path": "choices[0].finish_reason",
        "max_token_parameter": "max_completion_tokens",
    },
    "dashscope": {
        "json_object": True,
        "json_schema": False,
        "tool_calling": True,
        "thinking_control": True,
        "content_path": "choices[0].message.content",
        "reasoning_path": "choices[0].message.reasoning_content",
        "finish_reason_path": "choices[0].finish_reason",
        "max_token_parameter": "max_tokens",
    },
    "tukeria": {
        "json_object": True,
        "json_schema": False,
        "tool_calling": True,
        "thinking_control": True,
        "content_path": "choices[0].message.content",
        "reasoning_path": "choices[0].message.reasoning_content",
        "finish_reason_path": "choices[0].finish_reason",
        "max_token_parameter": "max_tokens",
    },
}

STRUCTURED_MIN_MAX_TOKENS = 8192


@dataclass(frozen=True)
class KeyPoolState:
    """Auditable snapshot of a key pool.

    Attributes:
        pool_name: Logical pool identifier.
        source: Environment contract backing this pool.
        size: Number of keys configured in the pool.
        current_index: Current pointer inside the pool.
        exhausted: Whether all configured keys have been consumed.
    """

    pool_name: str
    source: str
    size: int
    current_index: int
    exhausted: bool


class KeyPoolManager:
    """Explicit, ordered key pool manager for target-state gateway rotation."""

    def __init__(self, pool_name: str, source: str, keys: tuple[str, ...]) -> None:
        """Initialize a key pool from normalized key values.

        Args:
            pool_name: Logical key pool name.
            source: Environment contract source.
            keys: Ordered keys for the pool.
        """
        self._pool_name = pool_name
        self._source = source
        self._keys = keys
        self._current_index = 0

    @property
    def state(self) -> KeyPoolState:
        """Return the current auditable pool state."""
        return KeyPoolState(
            pool_name=self._pool_name,
            source=self._source,
            size=len(self._keys),
            current_index=self._current_index,
            exhausted=self.is_exhausted,
        )

    @property
    def is_empty(self) -> bool:
        """Return whether the pool contains no configured keys."""
        return len(self._keys) == 0

    @property
    def is_exhausted(self) -> bool:
        """Return whether the current index has consumed every key."""
        return self.is_empty or self._current_index >= len(self._keys)

    def current_key(self) -> str:
        """Expose the current key without mutating pool state.

        Returns:
            str: Current key.

        Raises:
            AIGatewayError: If the pool has no remaining keys.
        """
        if self.is_exhausted:
            raise AIGatewayError(f"Key pool '{self._pool_name}' is exhausted.")
        return self._keys[self._current_index]

    def rotate(self) -> bool:
        """Advance to the next key in deterministic order.

        Returns:
            bool: True if a next key exists, otherwise False.
        """
        if self.is_exhausted:
            return False
        self._current_index += 1
        return not self.is_exhausted

    def reset(self) -> None:
        """Reset the pool pointer to the first configured key."""
        self._current_index = 0


@dataclass(frozen=True)
class ProviderOnlySettings:
    """Minimal gateway settings for file-based synthetic generation.

    This intentionally excludes application, Supabase, and database settings.
    """

    project_status: str
    openai_embedding_keys: tuple[str, ...]
    openai_llm_keys: tuple[str, ...]
    dashscope_embedding_keys: tuple[str, ...]
    dashscope_llm_keys: tuple[str, ...]
    tukeria_llm_keys: tuple[str, ...]


def _provider_only_settings(env_file: str | Path | None = None) -> ProviderOnlySettings:
    """Load only provider settings without instantiating application Settings."""
    values: dict[str, Any] = {}
    if env_file is None:
        env_file = Path(__file__).resolve().parents[4] / ".env"
    try:
        from dotenv import dotenv_values

        values.update({key: value for key, value in dotenv_values(env_file).items() if value is not None})
    except (ImportError, OSError):
        pass

    provider_names = {
        "PROJECT_STATUS",
        "OPENAI_EMBEDDING_KEYS",
        "OPENAI_LLM_KEYS",
        "DASHSCOPE_EMBEDDING_KEYS",
        "DASHSCOPE_LLM_KEYS",
        "TUKERIA_LLM_KEYS",
    }
    values.update({key: os.environ[key] for key in provider_names if key in os.environ})

    def key_pool(name: str) -> tuple[str, ...]:
        return tuple(item.strip() for item in str(values.get(name, "")).split(",") if item.strip())

    return ProviderOnlySettings(
        project_status=str(values.get("PROJECT_STATUS") or "development"),
        openai_embedding_keys=key_pool("OPENAI_EMBEDDING_KEYS"),
        openai_llm_keys=key_pool("OPENAI_LLM_KEYS"),
        dashscope_embedding_keys=key_pool("DASHSCOPE_EMBEDDING_KEYS"),
        dashscope_llm_keys=key_pool("DASHSCOPE_LLM_KEYS"),
        tukeria_llm_keys=key_pool("TUKERIA_LLM_KEYS"),
    )


class EmbeddingEngine:
    """Environment-driven embedding engine supporting multiple providers."""

    def __init__(
        self,
        embedding_pool: KeyPoolManager,
        provider_name: str,
        model_name: str,
        base_url: str | None = None,
    ) -> None:
        """Initialize the embedding engine for a specific provider.

        Args:
            embedding_pool: The key pool for the active provider.
            provider_name: The active provider name.
            model_name: The active model name.
            base_url: Optional base URL for API compatibility.

        Raises:
            AIGatewayInitializationError: If the embedding pool is empty.
        """
        if embedding_pool.is_empty:
            raise AIGatewayInitializationError(
                f"Embedding key pool for '{provider_name}' must contain at least one key."
            )
        self._embedding_pool = embedding_pool
        self._provider_name = provider_name
        self._model_name = model_name
        self._base_url = base_url

    @property
    def contract(self) -> dict[str, Any]:
        """Return the embedding contract for diagnostics."""
        return {
            "provider": self._provider_name,
            "model": self._model_name,
            "dimensions": EMBEDDING_DIMENSION,
            "pool": self._embedding_pool.state,
        }

    def embed(self, text: str) -> list[float]:
        """Generate an embedding using the active provider.

        Args:
            text: Text to embed.

        Returns:
            list[float]: 1536-dimension embedding vector.

        Raises:
            AIGatewayValidationError: If the input text is empty.
            EmbeddingPathExhaustedError: If all embedding keys are exhausted.
            ProviderRequestError: If a non-retryable provider failure occurs.
        """
        if not text or not text.strip():
            raise AIGatewayValidationError("Embedding input text must not be empty.")

        last_error: Exception | None = None
        self._embedding_pool.reset()
        while not self._embedding_pool.is_exhausted:
            api_key = self._embedding_pool.current_key()
            
            client_kwargs = {"api_key": api_key}
            if self._base_url:
                client_kwargs["base_url"] = self._base_url
                
            client = OpenAI(**client_kwargs)
            try:
                response = client.embeddings.create(
                    input=text, 
                    model=self._model_name,
                    dimensions=EMBEDDING_DIMENSION
                )
                vector = response.data[0].embedding
                if len(vector) != EMBEDDING_DIMENSION:
                    raise ProviderRequestError(
                        f"Embedding dimension mismatch from provider response (expected {EMBEDDING_DIMENSION}, got {len(vector)})."
                    )
                logger.info(
                    "Embedding generated via AI gateway",
                    extra={
                        "provider": self._provider_name,
                        "model": self._model_name,
                        "dimensions": EMBEDDING_DIMENSION,
                    },
                )
                return vector
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                _log_openai_sdk_error(
                    exc,
                    phase="embedding",
                    provider_name=self._provider_name,
                    model_name=self._model_name,
                )
                if _is_non_retryable_llm_error(exc):
                    raise ProviderRequestError(
                        f"Non-retryable embedding provider failure for '{self._provider_name}'."
                    ) from exc
                if not _is_retryable_provider_error(exc):
                    raise ProviderRequestError(
                        f"Unknown non-retryable embedding provider failure for '{self._provider_name}'."
                    ) from exc
                self._embedding_pool.rotate()

        raise EmbeddingPathExhaustedError(
            f"All keys failed for the embedding path with provider '{self._provider_name}'."
        ) from last_error


class AIGateway:
    """Single runtime control plane for gateway provider policy."""

    def __init__(self, settings: Any | None = None) -> None:
        """Initialize environment-driven gateway pools and provider policy.

        Args:
            settings: Optional provider-settings object. The regular application
                path uses ``get_settings()``; file-based synthetic generation
                supplies ``ProviderOnlySettings`` to avoid DB/Supabase config.

        Raises:
            AIGatewayInitializationError: If project status is invalid or keys are missing.
        """
        settings = settings or get_settings()
        
        project_status = settings.project_status
        if project_status not in PROFILES:
            raise AIGatewayInitializationError(
                f"PROJECT_STATUS '{project_status}' is not a valid profile. "
                f"Allowed profiles: {list(PROFILES.keys())}"
            )

        self.profile = PROFILES[project_status]
        self.routing_policy = ROUTING_POLICY[project_status]
        self.active_llm_provider = self.profile["llm_provider"]
        self.active_embedding_provider = self.profile["embedding_provider"]
        self.active_embedding_model = self.profile["embedding_model"]
        self.provider_configs = dict(self.routing_policy.get("providers", {}))
        
        # Scope the legacy provider view to the active profile only so sibling
        # profiles do not leak disallowed model names into the active runtime.
        self.providers = _build_legacy_providers({project_status: self.routing_policy})
        
        # Initialize all key pools explicitly
        self.openai_embedding_pool = KeyPoolManager(
            pool_name="openai_embedding_pool",
            source="OPENAI_EMBEDDING_KEYS",
            keys=settings.openai_embedding_keys,
        )
        self.openai_llm_pool = KeyPoolManager(
            pool_name="openai_llm_pool",
            source="OPENAI_LLM_KEYS",
            keys=settings.openai_llm_keys,
        )
        self.dashscope_embedding_pool = KeyPoolManager(
            pool_name="dashscope_embedding_pool",
            source="DASHSCOPE_EMBEDDING_KEYS",
            keys=settings.dashscope_embedding_keys,
        )
        self.dashscope_llm_pool = KeyPoolManager(
            pool_name="dashscope_llm_pool",
            source="DASHSCOPE_LLM_KEYS",
            keys=settings.dashscope_llm_keys,
        )
        self.tukeria_llm_pool = KeyPoolManager(
            pool_name="tukeria_llm_pool",
            source="TUKERIA_LLM_KEYS",
            keys=settings.tukeria_llm_keys,
        )

        # Validate that the active LLM provider has at least one key
        if self.active_llm_provider == "openai" and self.openai_llm_pool.is_empty:
            raise AIGatewayInitializationError(
                f"OPENAI_LLM_KEYS must contain at least one key for profile '{project_status}'."
            )
        if self.active_llm_provider == "dashscope" and self.dashscope_llm_pool.is_empty:
            raise AIGatewayInitializationError(
                f"DASHSCOPE_LLM_KEYS must contain at least one key for profile '{project_status}'."
            )
        if self.active_llm_provider == "tukeria" and self.tukeria_llm_pool.is_empty:
            raise AIGatewayInitializationError(
                f"TUKERIA_LLM_KEYS must contain at least one key for profile '{project_status}'."
            )
            
        # Validate that the active Embedding provider has at least one key
        if self.active_embedding_provider == "openai" and self.openai_embedding_pool.is_empty:
            raise AIGatewayInitializationError(
                f"OPENAI_EMBEDDING_KEYS must contain at least one key for profile '{project_status}'."
            )
        if self.active_embedding_provider == "dashscope" and self.dashscope_embedding_pool.is_empty:
            raise AIGatewayInitializationError(
                f"DASHSCOPE_EMBEDDING_KEYS must contain at least one key for profile '{project_status}'."
            )

    def get_langchain_model(
        self,
        task_name: str,
        model_name: str | None = None,
        stream: bool = False,
    ) -> Any:
        """Return a LangChain chat model with task-based fallbacks."""
        provider_name, task_config = self._get_task_runtime(task_name)
        provider_config = self.provider_configs[provider_name]
        pool = self._get_llm_pool_for_provider(provider_name)
        models = list(task_config["models"])
        params = dict(task_config.get("params", {}))

        if ChatOpenAI is None:
            raise RuntimeError("langchain_openai is not installed.")

        if model_name is not None:
            models = [model_name, *[name for name in models if name != model_name]]

        candidates: list[Any] = []
        pool.reset()
        while not pool.is_exhausted:
            api_key = pool.current_key()
            for model_name in models:
                client_kwargs: dict[str, Any] = {
                    "api_key": api_key,
                    "model": model_name,
                    "temperature": params.get("temperature", 0.0),
                    "streaming": stream,
                }
                if provider_config.get("base_url") is not None:
                    client_kwargs["base_url"] = provider_config["base_url"]
                if params.get("max_tokens") is not None:
                    client_kwargs["max_tokens"] = params["max_tokens"]

                candidates.append(ChatOpenAI(**client_kwargs))
            pool.rotate()

        if not candidates:
            raise LangChainPathExhaustedError(
                f"No LangChain candidates are available for task '{task_name}'."
            )
        if len(candidates) == 1:
            return candidates[0]
        return candidates[0].with_fallbacks(candidates[1:])

    async def aget_raw_client(
        self,
        api_key: str | None = None,
        provider_name: str | None = None,
    ) -> AsyncOpenAI:
        """Return an async OpenAI-compatible client for a routed provider."""
        if AsyncOpenAI is None:
            raise RuntimeError("openai.AsyncOpenAI is not installed.")

        provider_name = provider_name or self.active_llm_provider
        if api_key is None:
            pool = self._get_llm_pool_for_provider(provider_name)
            if pool.is_empty:
                raise AIGatewayInitializationError(
                    f"Active provider '{self.active_llm_provider}' must contain at least one key."
                )
            pool.reset()
            api_key = pool.current_key()

        provider_config = self.provider_configs[provider_name]
        client_kwargs: dict[str, Any] = {"api_key": api_key}
        if provider_config.get("base_url") is not None:
            client_kwargs["base_url"] = provider_config["base_url"]
        return AsyncOpenAI(**client_kwargs)

    def _dispatch_chat_completion(
        self,
        client: Any,
        *,
        messages: list[dict[str, Any]],
        generation_kwargs: dict[str, Any],
        provider_name: str,
        model_name: str,
    ) -> Any:
        """Panggil client.chat.completions.create(), beradaptasi SEKALI kalau
        provider menolak salah satu parameter sampling adaptif (misal
        temperature) untuk model spesifik ini. Sukses -> balikin response.
        Gagal lagi (dengan atau tanpa adaptasi) -> lempar exception asli apa
        adanya, sehingga error-handling caller yang SUDAH ADA (curl fallback,
        klasifikasi non-retryable, rotasi key/model) tetap berjalan seperti
        sebelumnya, tanpa perubahan.
        """
        kwargs = _strip_known_unsupported_params(dict(generation_kwargs), provider_name, model_name)
        try:
            return client.chat.completions.create(messages=messages, **kwargs)
        except Exception as exc:  # noqa: BLE001
            rejected_param = _detect_rejected_sampling_param(exc, kwargs)
            if not rejected_param:
                raise
            _remember_unsupported_param(provider_name, model_name, rejected_param)
            kwargs.pop(rejected_param, None)
            return client.chat.completions.create(messages=messages, **kwargs)

    async def _adispatch_chat_completion(
        self,
        client: Any,
        *,
        messages: list[dict[str, Any]],
        generation_kwargs: dict[str, Any],
        provider_name: str,
        model_name: str,
    ) -> Any:
        """Kembaran async dari _dispatch_chat_completion - logika identik,
        cuma panggilannya di-await."""
        kwargs = _strip_known_unsupported_params(dict(generation_kwargs), provider_name, model_name)
        try:
            return await client.chat.completions.create(messages=messages, **kwargs)
        except Exception as exc:  # noqa: BLE001
            rejected_param = _detect_rejected_sampling_param(exc, kwargs)
            if not rejected_param:
                raise
            _remember_unsupported_param(provider_name, model_name, rejected_param)
            kwargs.pop(rejected_param, None)
            return await client.chat.completions.create(messages=messages, **kwargs)

    async def agenerate_llm_response(
        self,
        messages: list[dict[str, Any]],
        task_name: str,
        **kwargs: Any,
    ) -> Any:
        """Generate an async response using task-based routing and provider fallback."""
        if not messages:
            raise AIGatewayValidationError("LLM messages must not be empty.")

        provider_name, task_config = self._get_task_runtime(task_name)
        pool = self._get_llm_pool_for_provider(provider_name)
        models = list(task_config["models"])
        stream = bool(kwargs.get("stream", False))
        override_model = kwargs.get("model")
        if override_model is not None:
            if override_model not in models:
                raise AIGatewayValidationError(
                    "Requested LLM model is outside the active task family."
                )
            models = [override_model]

        last_error: Exception | None = None
        pool.reset()
        response_contract = kwargs.get("response_contract")
        while not pool.is_exhausted:
            api_key = pool.current_key()
            client = await self.aget_raw_client(api_key=api_key, provider_name=provider_name)
            for model_name in models:
                generation_kwargs = self._normalize_generation_kwargs(
                    {**task_config.get("params", {}), **kwargs},
                    provider_name,
                    task_name=task_name,
                    response_contract=response_contract,
                )
                generation_kwargs["model"] = model_name
                generation_kwargs["stream"] = stream
                try:
                    response = await self._adispatch_chat_completion(
                        client,
                        messages=messages,
                        generation_kwargs=generation_kwargs,
                        provider_name=provider_name,
                        model_name=model_name,
                    )
                    logger.info(
                        "Async LLM response generated via AI gateway",
                        extra={
                            "provider": provider_name,
                            "task_name": task_name,
                            "model": model_name,
                        },
                    )
                    return response
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    _log_openai_sdk_error(
                        exc,
                        phase="llm_chat_async",
                        provider_name=provider_name,
                        model_name=model_name,
                    )
                    if _is_non_retryable_llm_error(exc):
                        raise ProviderRequestError(
                            f"Non-retryable async LLM provider failure for '{provider_name}'."
                        ) from exc
                    if not _is_retryable_provider_error(exc):
                        raise ProviderRequestError(
                            f"Unknown non-retryable async LLM provider failure for '{provider_name}'."
                        ) from exc
                    continue
            pool.rotate()

        raise LLMPathExhaustedError(
            f"All keys and models were exhausted for task '{task_name}' on provider '{provider_name}'."
        ) from last_error

    def generate_task_llm_response(
        self,
        messages: list[dict[str, Any]],
        task_name: str,
        **kwargs: Any,
    ) -> Any:
        """Generate a sync response using task-based routing and provider fallback."""
        if not messages:
            raise AIGatewayValidationError("LLM messages must not be empty.")

        provider_name, task_config = self._get_task_runtime(task_name)
        pool = self._get_llm_pool_for_provider(provider_name)
        models = list(task_config["models"])
        override_model = kwargs.get("model")
        if override_model is not None:
            if override_model not in models:
                raise AIGatewayValidationError(
                    "Requested LLM model is outside the active task family."
                )
            models = [override_model]

        last_error: Exception | None = None
        pool.reset()
        # NOTE: a previous hardcoded branch forced provider "tukeria" through the
        # curl-only path for every task_name except {"synthetic_generator",
        # "deepeval_judge"}. That branch predates the current tukeria base_url
        # (a local gateway that always responds with SSE-style streaming chunks,
        # which the curl fallback cannot parse into a single JSON object) and was
        # silently breaking "ingestion"/"comparative"/"chatbot"/
        # "synthetic_node_critic" with LLMPathExhaustedError. The loop below
        # (SDK client first, curl fallback only on a genuine APIConnectionError)
        # already handles this provider correctly for every task_name, so the
        # special case was removed rather than patched with another exception name.

        while not pool.is_exhausted:
            api_key = pool.current_key()
            for model_name in models:
                client = self._build_llm_client(provider_name=provider_name, api_key=api_key)
                generation_kwargs = self._normalize_generation_kwargs(
                    {**task_config.get("params", {}), **kwargs},
                    provider_name,
                    task_name=task_name,
                    response_contract=kwargs.get("response_contract"),
                )
                generation_kwargs["model"] = model_name
                try:
                    response = self._dispatch_chat_completion(
                        client,
                        messages=messages,
                        generation_kwargs=generation_kwargs,
                        provider_name=provider_name,
                        model_name=model_name,
                    )
                    logger.info(
                        "Task LLM response generated via AI gateway",
                        extra={
                            "provider": provider_name,
                            "task_name": task_name,
                            "model": model_name,
                        },
                    )
                    return response
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    if self._should_use_curl_fallback(provider_name=provider_name, exc=exc):
                        try:
                            response = self._generate_task_llm_response_via_curl(
                                provider_name=provider_name,
                                api_key=api_key,
                                task_name=task_name,
                                messages=messages,
                                generation_kwargs=generation_kwargs,
                                model_name=model_name,
                            )
                            logger.info(
                                "Task LLM response generated via curl fallback",
                                extra={
                                    "provider": provider_name,
                                    "task_name": task_name,
                                    "model": model_name,
                                },
                            )
                            return response
                        except Exception as curl_exc:  # noqa: BLE001
                            last_error = curl_exc
                    _log_openai_sdk_error(
                        exc,
                        phase="llm_chat_task_sync",
                        provider_name=provider_name,
                        model_name=model_name,
                    )
                    if _is_non_retryable_llm_error(exc):
                        raise ProviderRequestError(
                            f"Non-retryable task LLM provider failure for '{provider_name}'."
                        ) from exc
                    if not _is_retryable_provider_error(exc):
                        raise ProviderRequestError(
                            f"Unknown non-retryable task LLM provider failure for '{provider_name}'."
                        ) from exc
                    continue
            pool.rotate()

        raise LLMPathExhaustedError(
            f"All keys and models were exhausted for task '{task_name}' on provider '{provider_name}'."
        ) from last_error

    def get_embedding_engine(self) -> EmbeddingEngine:
        """Return the embedding engine mapped to the active profile.

        Returns:
            EmbeddingEngine: Environment-driven embedding engine.
        """
        active_pool = (
            self.openai_embedding_pool
            if self.active_embedding_provider == "openai"
            else self.dashscope_embedding_pool
        )
        base_url = self.provider_configs[self.active_embedding_provider].get("base_url")
        
        return EmbeddingEngine(
            embedding_pool=active_pool,
            provider_name=self.active_embedding_provider,
            model_name=self.active_embedding_model,
            base_url=base_url,
        )

    def get_pool_states(self) -> dict[str, KeyPoolState]:
        """Return auditable state for every explicit key pool."""
        return {
            "openai_embedding_pool": self.openai_embedding_pool.state,
            "openai_llm_pool": self.openai_llm_pool.state,
            "dashscope_embedding_pool": self.dashscope_embedding_pool.state,
            "dashscope_llm_pool": self.dashscope_llm_pool.state,
            "tukeria_llm_pool": self.tukeria_llm_pool.state,
        }

    def generate_llm_response(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
        """Generate a response using the active provider only.

        Args:
            messages: LLM messages payload.
            **kwargs: Provider-specific generation options.

        Returns:
            Any: Raw provider response object.

        Raises:
            AIGatewayValidationError: If the request payload is invalid.
            LLMPathExhaustedError: If all keys and models are exhausted.
            ProviderRequestError: If a non-retryable provider failure occurs.
        """
        if not messages:
            raise AIGatewayValidationError("LLM messages must not be empty.")

        pool = self._get_active_llm_pool()
        provider_name = self.active_llm_provider
        models = list(self.providers[provider_name]["llm_models"])
        override_model = kwargs.get("model")
        if override_model is not None:
            if override_model not in models:
                raise AIGatewayValidationError(
                    "Requested LLM model is outside the active provider family."
                )
            models = [override_model]

        last_error: Exception | None = None
        pool.reset()
        while not pool.is_exhausted:
            api_key = pool.current_key()
            for model in models:
                client = self._build_llm_client(provider_name=provider_name, api_key=api_key)
                try:
                    normalized_kwargs = self._normalize_generation_kwargs(kwargs, provider_name)
                    normalized_kwargs["model"] = model
                    response = self._dispatch_chat_completion(
                        client,
                        messages=messages,
                        generation_kwargs=normalized_kwargs,
                        provider_name=provider_name,
                        model_name=model,
                    )
                    logger.info(
                        "LLM response generated via AI gateway",
                        extra={"provider": provider_name, "model": model},
                    )
                    return response
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    _log_openai_sdk_error(
                        exc,
                        phase="llm_chat",
                        provider_name=provider_name,
                        model_name=model,
                    )
                    logger.warning(
                        "LLM provider failed; advancing to next fallback candidate",
                        extra={
                            "provider": provider_name,
                            "model": model,
                            "error": type(exc).__name__,
                            "error_message": str(exc),
                        },
                    )
                    continue
            pool.rotate()

        raise LLMPathExhaustedError(
            f"All keys and models were exhausted for active provider '{provider_name}'."
        ) from last_error

    def _get_active_llm_pool(self) -> KeyPoolManager:
        """Return the only pool allowed for the active LLM provider."""
        return self._get_llm_pool_for_provider(self.active_llm_provider)

    def _get_llm_pool_for_provider(self, provider_name: str) -> KeyPoolManager:
        """Return the key pool paired with one explicit provider route."""
        if provider_name == "openai":
            return self.openai_llm_pool
        if provider_name == "dashscope":
            return self.dashscope_llm_pool
        if provider_name == "tukeria":
            return self.tukeria_llm_pool
        raise AIGatewayInitializationError(
            f"Provider '{provider_name}' is not recognized by the gateway."
        )

    def _get_task_config(self, task_name: str) -> dict[str, Any]:
        """Return the task contract for the active profile."""
        task_config = self.routing_policy.get("tasks", {}).get(task_name)
        if task_config is None:
            raise AIGatewayValidationError(f"Task '{task_name}' is not recognized.")
        return task_config

    def _get_task_runtime(self, task_name: str) -> tuple[str, dict[str, Any]]:
        """Resolve a task to one provider/model pool without cross-provider mixing."""
        task_config = self._get_task_config(task_name)
        provider_name = str(task_config.get("provider") or self.active_llm_provider)
        if provider_name not in self.provider_configs:
            raise AIGatewayValidationError(
                f"Task '{task_name}' references unknown provider '{provider_name}'."
            )
        models = task_config.get("models") or []
        if not isinstance(models, list) or not all(str(model).strip() for model in models):
            raise AIGatewayValidationError(
                f"Task '{task_name}' must define a non-empty model list."
            )
        return provider_name, task_config

    def get_configured_task_model(self, task_name: str) -> str | None:
        """Return the first model configured for a task in the active profile."""
        _, task_config = self._get_task_runtime(task_name)
        models = task_config.get("models") or []
        return str(models[0]).strip() if models else None

    def _build_llm_client(self, provider_name: str, api_key: str) -> OpenAI:
        """Build a client only for the active provider path.

        Args:
            provider_name: Active provider name.
            api_key: API key selected from the active pool.

        Returns:
            OpenAI: OpenAI-compatible client for the active provider.
        """
        provider_config = self.provider_configs[provider_name]
        base_url = provider_config.get("base_url")
        if base_url is None:
            return OpenAI(api_key=api_key)
        return OpenAI(api_key=api_key, base_url=base_url)

    @staticmethod
    def _should_use_curl_fallback(*, provider_name: str, exc: Exception) -> bool:
        if provider_name != "tukeria":
            return False
        if isinstance(exc, APIConnectionError):
            return True
        cause = exc.__cause__
        while cause is not None:
            if isinstance(cause, APIConnectionError):
                return True
            if cause.__class__.__name__ in {"ConnectError", "gaierror"}:
                return True
            cause = cause.__cause__
        message = str(exc).lower()
        return "connection error" in message or "name resolution" in message

    def _generate_task_llm_response_via_curl(
        self,
        *,
        provider_name: str,
        api_key: str,
        task_name: str,
        messages: list[dict[str, Any]],
        generation_kwargs: dict[str, Any],
        model_name: str,
    ) -> Any:
        if shutil.which("curl") is None:
            raise ProviderRequestError("curl is not available for provider fallback.")

        provider_config = self.provider_configs[provider_name]
        base_url = provider_config.get("base_url")
        if not base_url:
            raise ProviderRequestError("Provider fallback requires an OpenAI-compatible base_url.")

        parsed_base_url = urlparse(str(base_url))
        host = parsed_base_url.hostname
        port = parsed_base_url.port or (443 if parsed_base_url.scheme == "https" else 80)
        resolve_candidates: list[str] = []
        if host:
            resolved_ips: list[str] = []
            try:
                for _, _, _, _, sockaddr in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
                    ip_address = sockaddr[0]
                    if ip_address not in resolved_ips:
                        resolved_ips.append(ip_address)
            except socket.gaierror:
                resolver_code = f"""
import json
import socket

host = {host!r}
port = {port!r}
resolved = []
for res in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
    ip = res[4][0]
    if ip not in resolved:
        resolved.append(ip)
print(json.dumps(resolved))
"""
                resolver_proc = subprocess.run(
                    ["/usr/bin/python3", "-c", resolver_code],
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=10.0,
                )
                if resolver_proc.returncode == 0:
                    try:
                        resolved_ips = [str(item) for item in json.loads(resolver_proc.stdout or "[]") if str(item).strip()]
                    except json.JSONDecodeError:
                        resolved_ips = []
            resolve_candidates.extend(
                next((ip for ip in resolved_ips if ":" not in ip), resolved_ips[0])
                for _ in [0]
                if resolved_ips
            )
            if host == "api.freemodel.dev":
                resolve_candidates.extend(["172.67.163.111", "104.21.57.114"])
            deduped_candidates: list[str] = []
            for candidate in resolve_candidates:
                if candidate and candidate not in deduped_candidates:
                    deduped_candidates.append(candidate)
            resolve_candidates = deduped_candidates

        payload = {"model": model_name, "messages": messages}
        for key, value in generation_kwargs.items():
            if key in {"timeout", "stream"}:
                continue
            payload[key] = value

        request_url = f"{str(base_url).rstrip('/')}/chat/completions"
        completed: subprocess.CompletedProcess[str] | None = None
        last_curl_error: str | None = None
        curl_attempts = resolve_candidates or [None]
        for resolve_target in curl_attempts:
            curl_command = [
                "curl",
                "--silent",
                "--show-error",
                "--fail-with-body",
            ]
            if resolve_target and host:
                curl_command.extend(["--resolve", f"{host}:{port}:{resolve_target}"])
            curl_command.extend(
                [
                    "-X",
                    "POST",
                    request_url,
                    "-H",
                    "Content-Type: application/json",
                    "-H",
                    f"Authorization: Bearer {api_key}",
                    "--data-raw",
                    json.dumps(payload, ensure_ascii=False),
                ]
            )
            candidate_completed = subprocess.run(
                curl_command,
                check=False,
                capture_output=True,
                text=True,
                timeout=float(generation_kwargs.get("timeout", 120.0)),
            )
            if candidate_completed.returncode == 0:
                completed = candidate_completed
                break
            last_curl_error = candidate_completed.stderr.strip() or candidate_completed.stdout.strip()
        if completed is None:
            raise ProviderRequestError(
                f"curl fallback failed for provider '{provider_name}' task '{task_name}': {last_curl_error or 'unknown error'}"
            )

        try:
            response_payload = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise ProviderRequestError(
                f"curl fallback returned invalid JSON for provider '{provider_name}' task '{task_name}'."
            ) from exc

        choices = response_payload.get("choices") or []
        if not choices:
            raise ProviderRequestError(
                f"curl fallback returned no choices for provider '{provider_name}' task '{task_name}'."
            )
        first_choice = choices[0] if isinstance(choices[0], dict) else {}
        message = first_choice.get("message") if isinstance(first_choice, dict) else {}
        content = ""
        if isinstance(message, dict):
            content = str(message.get("content") or "")
        wrapped_choice = SimpleNamespace(
            message=SimpleNamespace(
                content=content,
                reasoning_content=(message.get("reasoning_content") or "")
                if isinstance(message, dict)
                else "",
            ),
            finish_reason=(
                first_choice.get("finish_reason")
                if isinstance(first_choice, dict)
                else None
            ),
        )
        return SimpleNamespace(
            model=response_payload.get("model") or model_name,
            choices=[wrapped_choice],
            usage=response_payload.get("usage") or {},
        )

    @staticmethod
    def _normalize_generation_kwargs(
        kwargs: dict[str, Any],
        provider_name: str,
        *,
        task_name: str | None = None,
        response_contract: str | None = None,
    ) -> dict[str, Any]:
        """Drop gateway-level keys before dispatching the provider request."""
        normalized = dict(kwargs)
        normalized.pop("model", None)
        normalized.pop("task_name", None)
        normalized.pop("response_contract", None)
        normalized.pop("structured_output", None)
        capabilities = PROVIDER_CAPABILITIES.get(provider_name, {})
        is_structured_task = bool(response_contract)

        if provider_name == "openai" and "max_tokens" in normalized:
            normalized["max_completion_tokens"] = normalized.pop("max_tokens")

        if "response_format" in normalized:
            resp_fmt = normalized["response_format"]
            if (
                isinstance(resp_fmt, dict)
                and resp_fmt.get("type") == "json_schema"
                and not capabilities.get("json_schema", False)
            ):
                normalized["response_format"] = {"type": "json_object"}

        if is_structured_task and capabilities.get("thinking_control"):
            max_token_parameter = capabilities.get("max_token_parameter")
            if max_token_parameter:
                normalized[max_token_parameter] = max(
                    int(normalized.get(max_token_parameter) or 0),
                    STRUCTURED_MIN_MAX_TOKENS,
                )
            extra_body = dict(normalized.get("extra_body") or {})
            thinking = dict(extra_body.get("thinking") or {})
            thinking["type"] = "disabled"
            extra_body["thinking"] = thinking
            normalized["extra_body"] = extra_body

        if is_structured_task:
            logger.info(
                "structured_output.request_normalized task=%s provider=%s "
                "model_max_tokens=%s response_contract=%s thinking_control=%s",
                task_name,
                provider_name,
                normalized.get("max_tokens")
                or normalized.get("max_completion_tokens"),
                response_contract,
                bool(capabilities.get("thinking_control")),
            )

        return normalized


# Cache in-memory per-proses: (provider_name, model_name) -> set nama parameter
# yang diketahui DITOLAK provider untuk model itu. Diisi murni reaktif dari
# respons 400 nyata - tidak pernah diisi tebakan di awal. Best-effort: kalau
# proses restart, cache kosong lagi, cukup 1x request tambahan per model untuk
# ditemukan ulang.
_UNSUPPORTED_PARAM_CACHE: dict[tuple[str, str], set[str]] = {}
_unsupported_param_cache_lock = threading.Lock()

# Parameter yang boleh diadaptasi mekanisme ini. Dibatasi eksplisit supaya
# parameter yang memang wajib ada tapi ditolak karena alasan lain (misal tool
# schema salah) tetap muncul sebagai error normal, bukan diam-diam dibuang.
_ADAPTIVE_SAMPLING_PARAMS = frozenset({"temperature", "top_p", "reasoning_effort"})


def _strip_known_unsupported_params(
    generation_kwargs: dict[str, Any], provider_name: str, model_name: str
) -> dict[str, Any]:
    """Buang parameter yang SUDAH diketahui ditolak provider ini untuk model
    ini, sebelum request pertama dikirim - menghindari round-trip gagal yang
    berulang untuk model yang sama."""
    known_bad = _UNSUPPORTED_PARAM_CACHE.get((provider_name, model_name))
    if not known_bad:
        return generation_kwargs
    return {k: v for k, v in generation_kwargs.items() if k not in known_bad}


def _remember_unsupported_param(provider_name: str, model_name: str, param_name: str) -> None:
    with _unsupported_param_cache_lock:
        _UNSUPPORTED_PARAM_CACHE.setdefault((provider_name, model_name), set()).add(param_name)
    logger.warning(
        "Provider rejected sampling parameter; will omit it for future calls to this model | "
        "provider=%s model=%s param=%s",
        provider_name, model_name, param_name,
    )


def _detect_rejected_sampling_param(exc: Exception, generation_kwargs: dict[str, Any]) -> str | None:
    """Kembalikan nama parameter kalau exc adalah penolakan 'unsupported_value'
    terhadap salah satu _ADAPTIVE_SAMPLING_PARAMS yang MEMANG kita kirim -
    selain itu None. Pola ekstraksi (code/param) sama persis dengan yang sudah
    dipakai _log_openai_sdk_error di file ini (terbukti bekerja di log crash
    kemarin), bukan pola baru yang belum teruji.
    """
    code = getattr(exc, "code", None)
    param = getattr(exc, "param", None)
    if code == "unsupported_value" and param in _ADAPTIVE_SAMPLING_PARAMS and param in generation_kwargs:
        return param
    return None


def _is_retryable_provider_error(exc: Exception) -> bool:
    """Return whether a provider failure qualifies for fallback.

    Args:
        exc: Raised provider exception.

    Returns:
        bool: True for auth, quota, and rate-limit categories.
    """
    message = str(exc).lower()
    retryable_markers = (
        "rate limit",
        "quota",
        "insufficient_quota",
        "invalid api key",
        "unauthorized",
        "authentication",
        "401",
        "429",
    )
    return any(marker in message for marker in retryable_markers)


def _is_non_retryable_llm_error(exc: Exception) -> bool:
    """Return whether a provider failure must stop without retrying.

    Args:
        exc: Raised provider exception.

    Returns:
        bool: True for request-shape and validation categories.
    """
    message = str(exc).lower()
    non_retryable_markers = (
        "validation",
        "unsupported",
        "invalid_request_error",
        "bad request",
        "400",
        "tool schema",
        "response format",
    )
    return any(marker in message for marker in non_retryable_markers)


def _log_openai_sdk_error(
    exc: Exception,
    *,
    phase: str,
    provider_name: str,
    model_name: str,
) -> None:
    """Log raw OpenAI SDK error metadata without changing retry behavior.

    The goal is to preserve the SDK-visible failure details so request-shape
    problems can be diagnosed from logs instead of generic wrapper messages.
    """
    response = getattr(exc, "response", None)
    response_text = None
    if response is not None:
        try:
            response_text = response.text
        except Exception:  # noqa: BLE001
            response_text = "<unavailable>"

    status_code = getattr(exc, "status_code", None)
    code = getattr(exc, "code", None)
    param = getattr(exc, "param", None)
    body = getattr(exc, "body", None)
    response_status_code = getattr(response, "status_code", None)

    logger.error(
        "OpenAI SDK error details | phase=%s provider=%s model=%s exception_type=%s "
        "status_code=%s code=%s param=%s response_status_code=%s body=%r response_text=%r "
        "exception_message=%s",
        phase,
        provider_name,
        model_name,
        type(exc).__name__,
        status_code,
        code,
        param,
        response_status_code,
        body,
        response_text,
        str(exc),
    )


def extract_response_model_name(response: Any) -> str | None:
    """Extract the actual model name from an OpenAI-compatible response object."""
    model_name = getattr(response, "model", None)
    if model_name is None and isinstance(response, dict):
        model_name = response.get("model")
    text = str(model_name or "").strip()
    return text or None


def _coerce_response_text_fragment(value: Any) -> str:
    """Normalize provider-specific message fragments into plain text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list)):
        try:
            return json.dumps(value, ensure_ascii=False)
        except TypeError:
            return str(value)
    return str(value)


def _response_choices(response: Any) -> list[Any]:
    choices = getattr(response, "choices", None)
    if choices is None and isinstance(response, dict):
        choices = response.get("choices")
    return list(choices or [])


def _response_field(source: Any, key: str) -> Any:
    if isinstance(source, dict):
        return source.get(key)
    return getattr(source, key, None)


def _response_message(response: Any) -> Any:
    choices = _response_choices(response)
    if not choices:
        return None
    choice = choices[0]
    message = _response_field(choice, "message")
    if message is not None:
        return message
    return _response_field(choice, "delta")


def extract_response_finish_reason(response: Any) -> str | None:
    choices = _response_choices(response)
    if not choices:
        return None
    value = _response_field(choices[0], "finish_reason")
    return str(value) if value is not None else None


def extract_structured_response_envelope(
    response: Any,
    *,
    provider: str,
    task_name: str,
    response_contract: str,
    attempt: int = 1,
) -> dict[str, Any]:
    """Extract only final content and reject incomplete structured responses."""
    contract = STRUCTURED_OUTPUT_CONTRACTS.get(response_contract)
    if contract is None:
        raise AIGatewayValidationError(
            f"Unknown structured response contract '{response_contract}'."
        )

    choices = _response_choices(response)
    message = _response_message(response)
    content = extract_response_text(response, allow_reasoning_fallback=False).strip()
    reasoning_content = _response_field(message, "reasoning_content") if message is not None else ""
    if not isinstance(reasoning_content, str):
        reasoning_content = _coerce_response_text_fragment(reasoning_content)
    finish_reason = extract_response_finish_reason(response)
    response_model = extract_response_model_name(response)
    envelope = {
        "provider": provider,
        "model": response_model,
        "task_name": task_name,
        "response_contract": response_contract,
        "response_format": "json_object",
        "finish_reason": finish_reason,
        "content": content,
        "content_length": len(content),
        "reasoning_length": len(reasoning_content),
        "is_complete": bool(content) and finish_reason not in {"length", "content_filter"},
        "attempt": attempt,
    }
    if not choices:
        envelope["is_complete"] = False
        envelope["failure_reason"] = "missing_choices"
    elif finish_reason in {"length", "content_filter"}:
        envelope["is_complete"] = False
        envelope["failure_reason"] = f"finish_reason_{finish_reason}"
    elif not content:
        envelope["is_complete"] = False
        envelope["failure_reason"] = "empty_final_content"

    if not envelope["is_complete"]:
        raise StructuredOutputIncompleteError(
            "Structured response incomplete: "
            f"provider={provider} model={response_model} task={task_name} "
            f"contract={response_contract} finish_reason={finish_reason} "
            f"content_length={len(content)} reasoning_length={len(reasoning_content)} "
            f"reason={envelope.get('failure_reason', 'unknown')}"
        )
    return envelope


def validate_structured_payload(
    payload: Any,
    *,
    response_contract: str,
) -> dict[str, Any]:
    """Validate the root shape and required keys for a structured task."""
    contract = STRUCTURED_OUTPUT_CONTRACTS.get(response_contract)
    if contract is None:
        raise AIGatewayValidationError(
            f"Unknown structured response contract '{response_contract}'."
        )
    if not isinstance(payload, dict):
        raise StructuredOutputIncompleteError(
            f"Structured response contract '{response_contract}' requires a JSON object."
        )
    missing = [key for key in contract["required_keys"] if key not in payload]
    if missing:
        raise StructuredOutputIncompleteError(
            f"Structured response contract '{response_contract}' missing keys: {missing}"
        )
    if response_contract == "synthetic_node_reference":
        pillar_names = {"background", "methodology", "gap", "objective", "futurework"}
        pillars = payload.get("pillars")
        evidence_snippets = payload.get("evidence_snippets")
        if not isinstance(pillars, dict):
            raise StructuredOutputIncompleteError(
                "Structured response contract 'synthetic_node_reference' requires 'pillars' to be an object."
            )
        missing_pillars = sorted(pillar_names.difference(pillars.keys()))
        if missing_pillars:
            raise StructuredOutputIncompleteError(
                "Structured response contract 'synthetic_node_reference' missing pillar keys: "
                f"{missing_pillars}"
            )
        if not isinstance(evidence_snippets, dict):
            raise StructuredOutputIncompleteError(
                "Structured response contract 'synthetic_node_reference' requires 'evidence_snippets' to be an object."
            )
        missing_evidence = sorted(pillar_names.difference(evidence_snippets.keys()))
        if missing_evidence:
            raise StructuredOutputIncompleteError(
                "Structured response contract 'synthetic_node_reference' missing evidence keys: "
                f"{missing_evidence}"
            )
    if response_contract == "repair":
        flat_pillars = {
            "background",
            "methodology",
            "gap",
            "objective",
            "futurework",
        }
        has_flat_pillars = bool(flat_pillars.intersection(payload.keys()))
        nested_pillars = payload.get("pillars")
        has_nested_pillars = isinstance(nested_pillars, dict) and bool(
            flat_pillars.intersection(nested_pillars.keys())
        )
        if not has_flat_pillars and not has_nested_pillars:
            raise StructuredOutputIncompleteError(
                "Structured response contract 'repair' requires flat or nested pillar fields."
            )
    return payload


def extract_response_text(response: Any, *, allow_reasoning_fallback: bool = True) -> str:
    """Extract the most useful text payload from an OpenAI-compatible response."""
    response_output_text = getattr(response, "output_text", None)
    if isinstance(response_output_text, str) and response_output_text.strip():
        return response_output_text

    response_content = getattr(response, "content", None)
    if isinstance(response_content, str) and response_content.strip():
        return response_content

    choices = getattr(response, "choices", None)
    if not choices and isinstance(response, dict):
        choices = response.get("choices")
    if not choices:
        return ""

    try:
        choice0 = choices[0]
    except Exception:  # noqa: BLE001
        return ""

    message = getattr(choice0, "message", None)
    if message is None and isinstance(choice0, dict):
        message = choice0.get("message")

    def _get(source: Any, key: str) -> Any:
        if isinstance(source, dict):
            return source.get(key)
        return getattr(source, key, None)

    def _extract_fields(source: Any) -> str:
        content = _get(source, "content")
        if isinstance(content, str) and content.strip():
            return content
        if isinstance(content, list):
            fragments: list[str] = []
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") == "text" and part.get("text"):
                        fragments.append(str(part["text"]))
                    elif part.get("content"):
                        fragments.append(_coerce_response_text_fragment(part.get("content")))
                else:
                    fragments.append(_coerce_response_text_fragment(part))
            if fragments:
                return "\n".join(fragment for fragment in fragments if fragment.strip())

        message_extra = _get(source, "model_extra")
        if isinstance(message_extra, dict):
            extra_keys = ("content", "output_text", "text")
            if allow_reasoning_fallback:
                extra_keys = (*extra_keys, "reasoning_content")
            for key in extra_keys:
                extra_value = message_extra.get(key)
                if isinstance(extra_value, str) and extra_value.strip():
                    return extra_value
                if isinstance(extra_value, list):
                    fragments = [
                        _coerce_response_text_fragment(part)
                        for part in extra_value
                        if str(_coerce_response_text_fragment(part)).strip()
                    ]
                    if fragments:
                        return "\n".join(fragments)

        if allow_reasoning_fallback:
            reasoning_content = _get(source, "reasoning_content")
            if isinstance(reasoning_content, str) and reasoning_content.strip():
                return reasoning_content
            if isinstance(reasoning_content, list):
                fragments = [
                    _coerce_response_text_fragment(part)
                    for part in reasoning_content
                    if str(_coerce_response_text_fragment(part)).strip()
                ]
                if fragments:
                    return "\n".join(fragments)

        output_text = _get(source, "output_text")
        if isinstance(output_text, str) and output_text.strip():
            return output_text

        parsed = _get(source, "parsed")
        if parsed is not None:
            return _coerce_response_text_fragment(parsed)

        return ""

    if message is not None:
        extracted = _extract_fields(message)
        if extracted:
            return extracted

    delta = getattr(choice0, "delta", None)
    if delta is None and isinstance(choice0, dict):
        delta = choice0.get("delta")
    if delta is not None:
        extracted = _extract_fields(delta)
        if extracted:
            return extracted

    tool_calls = _get(message, "tool_calls") or []
    fragments = []
    for tool_call in tool_calls if isinstance(tool_calls, list) else []:
        function = tool_call.get("function") if isinstance(tool_call, dict) else getattr(tool_call, "function", None)
        if function is None:
            continue
        arguments = function.get("arguments") if isinstance(function, dict) else getattr(function, "arguments", None)
        fragment = _coerce_response_text_fragment(arguments)
        if fragment.strip():
            fragments.append(fragment)
    if fragments:
        return "\n".join(fragments)

    return ""


def create_ai_gateway() -> AIGateway:
    """Create a new AI gateway instance.

    Returns:
        AIGateway: Runtime gateway aligned to the approved Batch 1 scope.
    """
    return AIGateway()


def create_synthetic_ai_gateway(env_file: str | Path | None = None) -> AIGateway:
    """Create the provider-only gateway used by synthetic node generation.

    The synthetic pipeline is file-based and does not need application,
    Supabase, or database configuration. Only routing and LLM key pools are
    loaded from the environment file/process environment.
    """
    return AIGateway(settings=_provider_only_settings(env_file))
