"""Strategy spec: the structured JSON the LLM fills in. Pydantic rejects anything invalid
before it reaches the backtester."""
from typing import Literal
from pydantic import BaseModel, Field


class StrategySpec(BaseModel):
    kind: Literal["sma_cross", "rsi_mean_reversion", "bbands_mean_reversion"]
    # sma_cross
    fast: int = Field(20, ge=2, le=200)
    slow: int = Field(50, ge=3, le=400)
    # rsi_mean_reversion
    rsi_length: int = Field(14, ge=2, le=100)
    rsi_buy: float = Field(30, ge=1, le=50)
    rsi_sell: float = Field(70, ge=50, le=99)
    # bbands_mean_reversion
    bb_length: int = Field(20, ge=5, le=200)
    bb_std: float = Field(2.0, gt=0.5, le=4)
    # shared
    commission: float = Field(0.001, ge=0, le=0.02)  # per-trade, fraction of value
    cash: float = Field(10_000, gt=0)
