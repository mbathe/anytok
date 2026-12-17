from typing import Any, Sequence

__version__: str

def version() -> str: ...
def is_exact_model(model: str = "openai/gpt-4o") -> bool: ...
def count_raw(text: str, model: str = "openai/gpt-4o", special_tokens: bool = False) -> int: ...
def count_batch(
    texts: Sequence[str],
    model: str = "openai/gpt-4o",
    special_tokens: bool = False,
) -> list[int]: ...
def count(
    payload: dict[str, Any] | str,
    model: str | None = None,
    output_tokens: int = 0,
    batch_mode: bool = False,
) -> dict[str, Any]: ...
def xray(
    payload: dict[str, Any] | str,
    model: str | None = None,
    output_tokens: int = 0,
) -> dict[str, Any]: ...
def compare(
    payload: dict[str, Any] | str,
    models: list[str] | None = None,
    all_models: bool = False,
    output_tokens: int = 0,
) -> list[dict[str, Any]]: ...
def audit(directory: str = ".", model: str | None = None) -> dict[str, Any]: ...
def fit(
    payload: dict[str, Any] | str,
    model: str = "openai/gpt-4o",
    max_input_tokens: int | None = None,
    max_cost_usd: float | None = None,
    reserve_output_tokens: int = 0,
) -> dict[str, Any]: ...
def sync() -> None: ...
def list_models() -> list[dict[str, Any]]: ...
