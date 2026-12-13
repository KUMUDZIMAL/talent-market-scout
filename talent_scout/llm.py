"""LLM helpers: one place for model construction, structured output and retries."""

from __future__ import annotations

from typing import TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from .config import Settings

T = TypeVar("T", bound=BaseModel)


def get_chat_model(settings: Settings, model_name: str | None = None) -> BaseChatModel:
    if not settings.llm_enabled:
        raise RuntimeError("No LLM is configured. Set OPENAI_API_KEY or LLM_BASE_URL.")

    return ChatOpenAI(
        model=model_name or settings.llm_model,
        temperature=settings.llm_temperature,
        base_url=settings.llm_base_url or None,
        timeout=60,
        max_retries=2,
    )


def invoke_structured(
    settings: Settings,
    schema: type[T],
    messages: list[BaseMessage],
    *,
    allow_fallback: bool = True,
) -> tuple[T | None, list[str]]:
    """Ask for a Pydantic object, retrying once and optionally trying a fallback model.

    Returns (result, warnings). A None result means the caller should use its
    deterministic path; the graph never crashes because a model misbehaved.
    """

    warnings: list[str] = []
    models = [settings.llm_model]
    if (
        allow_fallback
        and settings.llm_fallback_model
        and settings.llm_fallback_model != settings.llm_model
    ):
        models.append(settings.llm_fallback_model)

    for model_name in models:
        for attempt in range(2):
            try:
                model = get_chat_model(settings, model_name)
                structured = model.with_structured_output(schema)
                result = structured.invoke(messages)
                if isinstance(result, schema):
                    return result, warnings
                return schema.model_validate(result), warnings
            except Exception as exc:  # noqa: BLE001 - degrade gracefully by design
                warnings.append(f"LLM {model_name} attempt {attempt + 1} failed: {exc}")
                if attempt == 0:
                    messages = messages + [
                        type(messages[0])(
                            content="Your previous response did not match the required schema. "
                            "Return valid structured output only."
                        )
                    ]
    return None, warnings
