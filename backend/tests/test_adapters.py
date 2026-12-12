"""Tests for the execution adapter interface and the stub adapter."""

import pytest

from llm_eval.adapters import (
    AdapterRequest,
    StubAdapter,
    TokenUsage,
    UnknownAdapterError,
    available_adapters,
    get_adapter,
)


def test_registry_resolves_the_stub_adapter() -> None:
    adapter = get_adapter("stub")
    assert isinstance(adapter, StubAdapter)
    assert "stub" in available_adapters()


def test_registry_rejects_unknown_adapters() -> None:
    with pytest.raises(UnknownAdapterError) as excinfo:
        get_adapter("nonexistent")
    assert "nonexistent" in str(excinfo.value)
    assert "stub" in str(excinfo.value)


async def test_stub_adapter_is_deterministic() -> None:
    adapter = StubAdapter()
    request = AdapterRequest(
        user_query="What is the refund policy?",
        retrieved_context=["docs/refunds.md"],
    )

    first = await adapter.execute(request)
    second = await adapter.execute(request)

    assert first.prompt == second.prompt
    assert first.response == second.response
    assert first.usage == second.usage


async def test_stub_adapter_captures_prompt_response_and_usage() -> None:
    adapter = StubAdapter()
    request = AdapterRequest(
        user_query="What is the refund policy?",
        retrieved_context=["docs/refunds.md", "docs/faq.md"],
    )

    response = await adapter.execute(request)

    assert "What is the refund policy?" in response.prompt
    assert "docs/refunds.md" in response.prompt
    assert "docs/faq.md" in response.prompt
    assert response.response == "stub-response: What is the refund policy?"
    assert response.usage is not None
    assert response.usage.prompt_tokens > 0
    assert response.usage.completion_tokens > 0


async def test_stub_adapter_prompt_omits_missing_context() -> None:
    adapter = StubAdapter()
    response = await adapter.execute(
        AdapterRequest(user_query="How do I reset my password?")
    )
    assert "Context:" not in response.prompt


async def test_stub_adapter_config_selects_response_prefix() -> None:
    adapter = StubAdapter()
    request = AdapterRequest(user_query="Explain KV caching.")

    default = await adapter.execute(request)
    configured = await adapter.execute(
        request, {"response_prefix": "golden-echo"}
    )

    assert default.response.startswith("stub-response:")
    assert configured.response == "golden-echo: Explain KV caching."
    # The configuration only changes the response, never the prompt.
    assert configured.prompt == default.prompt


async def test_stub_adapter_rejects_invalid_prefix_config() -> None:
    adapter = StubAdapter()
    request = AdapterRequest(user_query="Hello")
    with pytest.raises(ValueError):
        await adapter.execute(request, {"response_prefix": 42})


def test_token_usage_model() -> None:
    usage = TokenUsage(prompt_tokens=10, completion_tokens=5)
    assert usage.prompt_tokens == 10
    assert usage.completion_tokens == 5
