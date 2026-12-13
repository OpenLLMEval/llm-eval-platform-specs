"""Pluggable execution adapters for invoking LLM applications.

An *execution adapter* knows how to invoke the LLM application under
test for a single dataset entry and report exactly what was sent and
received. The orchestrator (:mod:`llm_eval.orchestrator`) is written
against the abstract :class:`ExecutionAdapter` interface only, so new
adapters — live model providers, vendor SDKs, deployed HTTP services —
plug in without any orchestrator changes: implement the interface,
give the instance a ``name``, and register it in
``_BUILTIN_ADAPTERS``.

The platform ships with the deterministic :class:`StubAdapter`, which
makes the full pipeline (dataset ingestion → execution → captured
runs) testable without a live LLM provider.
"""

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from pydantic import BaseModel, Field

STUB_ADAPTER_NAME = "stub"
"""Registry name of the deterministic adapter shipped with the platform."""

REDACTED_CONFIG_VALUE = "<redacted>"
"""Value stored in place of configuration values that the adapter does
not declare safe to record (see :func:`recordable_config`)."""


class AdapterRequest(BaseModel):
    """The input handed to an adapter for one dataset entry.

    Only the fields the application under test legitimately sees are
    included — the golden dataset's expected answer and evaluation
    criteria stay with the evaluation stage and are never passed to
    the application.
    """

    user_query: str = Field(min_length=1)
    retrieved_context: list[Any] | None = None


class TokenUsage(BaseModel):
    """Token usage of one invocation, when the adapter can report it.

    Live providers report usage from their API; the stub adapter
    derives a deterministic approximation so token capture can be
    exercised without a provider.
    """

    prompt_tokens: int
    completion_tokens: int


class AdapterResponse(BaseModel):
    """What an adapter produced for one dataset entry.

    ``prompt`` records the exact prompt sent to the application — as
    built by the adapter, since only the adapter knows its prompt
    format — so the captured run reflects what was actually sent.
    ``usage`` is ``None`` for adapters that cannot report token usage
    (metadata capture records usage "where available").
    """

    prompt: str
    response: str
    usage: TokenUsage | None = None
    metadata: dict[str, Any] | None = None


class UnknownAdapterError(LookupError):
    """Raised when an adapter name is not in the registry."""

    def __init__(self, name: str, available: list[str]) -> None:
        self.name = name
        self.available = available
        super().__init__(
            f"unknown adapter {name!r}; available adapters: "
            + ", ".join(available)
        )


class ExecutionAdapter(ABC):
    """Interface for invoking the application under test.

    Implementations carry a unique ``name`` (used for adapter
    selection and recorded on every execution run) and execute one
    dataset entry at a time. ``config`` is an adapter-specific mapping
    supplied by the caller (e.g. model name, endpoint URL, generation
    parameters); adapters apply their own defaults for absent keys.

    Configuration may carry provider credentials, so only keys listed
    in ``recordable_config_keys`` are recorded on execution runs —
    other values are redacted before persistence
    (:func:`recordable_config`).
    """

    name: str

    recordable_config_keys: ClassVar[tuple[str, ...]] = ()
    """Configuration keys whose values are safe to record on a run."""

    @abstractmethod
    async def execute(
        self,
        request: AdapterRequest,
        config: dict[str, Any] | None = None,
    ) -> AdapterResponse:
        """Invoke the application for one dataset entry."""

    def validate_config(self, config: dict[str, Any] | None) -> None:
        """Validate caller-supplied adapter configuration.

        Implementations raise :class:`ValueError` for invalid
        configuration so callers can reject it *before* executing (the
        HTTP API maps the error to a ``400`` response instead of
        recording a run full of error captures). The default accepts
        every configuration; adapters that validate override this.
        """


class StubAdapter(ExecutionAdapter):
    """Deterministic adapter used for testing the full pipeline.

    The prompt is a stable rendering of the entry's query and
    retrieved context; the response echoes a configurable prefix plus
    the query, so runs are reproducible without a live provider. Token
    usage approximates tokens as whitespace-delimited words, which is
    deterministic for the same inputs. Configuration:

    - ``response_prefix`` (default ``"stub-response"``) — the string
      prefixed to the stub response.
    """

    name = STUB_ADAPTER_NAME

    recordable_config_keys = ("response_prefix",)

    DEFAULT_RESPONSE_PREFIX = "stub-response"

    def execute_config(
        self, config: dict[str, Any] | None
    ) -> dict[str, Any]:
        """Normalize the caller-supplied stub configuration."""
        cfg = dict(config or {})
        prefix = cfg.get("response_prefix", self.DEFAULT_RESPONSE_PREFIX)
        if not isinstance(prefix, str):
            raise ValueError("response_prefix must be a string")
        cfg["response_prefix"] = prefix
        return cfg

    def validate_config(self, config: dict[str, Any] | None) -> None:
        """Reject stub configuration the adapter cannot execute."""
        self.execute_config(config)

    def build_prompt(self, request: AdapterRequest) -> str:
        """Render the entry into the stub prompt format (stable order)."""
        lines = [f"User query: {request.user_query}"]
        if request.retrieved_context:
            lines.append("Context:")
            lines.extend(f"- {item}" for item in request.retrieved_context)
        return "\n".join(lines)

    async def execute(
        self,
        request: AdapterRequest,
        config: dict[str, Any] | None = None,
    ) -> AdapterResponse:
        cfg = self.execute_config(config)
        prompt = self.build_prompt(request)
        response = f"{cfg['response_prefix']}: {request.user_query}"
        return AdapterResponse(
            prompt=prompt,
            response=response,
            usage=TokenUsage(
                prompt_tokens=max(1, len(prompt.split())),
                completion_tokens=max(1, len(response.split())),
            ),
            metadata={"adapter": self.name},
        )


_BUILTIN_ADAPTERS: tuple[ExecutionAdapter, ...] = (StubAdapter(),)


def recordable_config(
    adapter: ExecutionAdapter, config: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Return the adapter configuration that is safe to record.

    Adapter configuration is a free-form, adapter-specific mapping —
    for a future live-provider adapter it may include endpoint URLs
    or provider credentials. Only keys the adapter declares in
    ``recordable_config_keys`` are recorded verbatim; every other
    value is replaced with :data:`REDACTED_CONFIG_VALUE`, so recorded
    runs — at rest and in API responses — never retain values the
    adapter did not explicitly declare safe.
    """
    if config is None:
        return None
    recordable = set(adapter.recordable_config_keys)
    return {
        key: value if key in recordable else REDACTED_CONFIG_VALUE
        for key, value in config.items()
    }


def get_adapter(name: str) -> ExecutionAdapter:
    """Resolve a registered adapter by name.

    Raises :class:`UnknownAdapterError` for names that are not
    registered, naming the available adapters in the message.
    """
    adapters = {adapter.name: adapter for adapter in _BUILTIN_ADAPTERS}
    try:
        return adapters[name]
    except KeyError:
        raise UnknownAdapterError(name, sorted(adapters)) from None


def available_adapters() -> list[str]:
    """List the names of all registered adapters."""
    return sorted(adapter.name for adapter in _BUILTIN_ADAPTERS)
