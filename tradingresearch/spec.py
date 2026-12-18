"""Per-strategy specs. Each strategy only has the fields it actually uses, and unknown fields
are rejected (extra="forbid"), so the model can't pass irrelevant parameters.

Use parse_spec(dict) to validate LLM output; STRATEGY_SCHEMA is the tool input schema."""
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")
    commission: float = Field(0.001, ge=0, le=0.02, description="Per-trade cost as a fraction, 0.001 = 0.1%")
    cash: float = Field(10_000, gt=0)


class SmaCross(_Base):
    kind: Literal["sma_cross"]
    fast: int = Field(20, ge=2, le=200, description="Fast SMA length")
    slow: int = Field(50, ge=3, le=400, description="Slow SMA length; must exceed fast")

    @model_validator(mode="after")
    def _fast_below_slow(self):
        if self.fast >= self.slow:
            raise ValueError("fast must be smaller than slow")
        return self


class RsiMeanReversion(_Base):
    kind: Literal["rsi_mean_reversion"]
    rsi_length: int = Field(14, ge=2, le=100)
    rsi_buy: float = Field(30, ge=1, le=50, description="Buy when RSI falls below this")
    rsi_sell: float = Field(70, ge=50, le=99, description="Sell when RSI rises above this")

    @model_validator(mode="after")
    def _buy_below_sell(self):
        if self.rsi_buy >= self.rsi_sell:
            raise ValueError("rsi_buy must be smaller than rsi_sell")
        return self


class BbandsMeanReversion(_Base):
    kind: Literal["bbands_mean_reversion"]
    bb_length: int = Field(20, ge=5, le=200)
    bb_std: float = Field(2.0, gt=0.5, le=4, description="Band width in standard deviations")


StrategySpec = Annotated[Union[SmaCross, RsiMeanReversion, BbandsMeanReversion], Field(discriminator="kind")]
_adapter = TypeAdapter(StrategySpec)


def parse_spec(data: dict) -> SmaCross | RsiMeanReversion | BbandsMeanReversion:
    """Validate a dict into the right strategy model. Raises pydantic.ValidationError."""
    return _adapter.validate_python(data)


def _inline_refs(node: Any, defs: dict) -> Any:
    """Inline $ref pointers and drop the discriminator mapping (which points at $defs);
    the const on each variant's kind already identifies it."""
    if isinstance(node, dict):
        if "$ref" in node:
            return _inline_refs(defs[node["$ref"].split("/")[-1]], defs)
        return {k: _inline_refs(v, defs) for k, v in node.items() if k not in ("$defs", "discriminator")}
    if isinstance(node, list):
        return [_inline_refs(v, defs) for v in node]
    return node


def _build_schema() -> dict:
    raw = _adapter.json_schema()
    return _inline_refs(raw, raw.get("$defs", {}))


STRATEGY_SCHEMA = _build_schema()
