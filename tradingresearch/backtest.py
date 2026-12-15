"""Turns a validated StrategySpec into a backtest using backtesting.py."""
import pandas as pd
import pandas_ta as ta
from backtesting import Backtest, Strategy
from backtesting.lib import crossover

from spec import StrategySpec


def _build_strategy(spec: StrategySpec) -> type[Strategy]:
    class Built(Strategy):
        def init(self):
            close = pd.Series(self.data.Close, index=self.data.index)
            if spec.kind == "sma_cross":
                self.fast = self.I(lambda: ta.sma(close, spec.fast).values)
                self.slow = self.I(lambda: ta.sma(close, spec.slow).values)
            elif spec.kind == "rsi_mean_reversion":
                self.rsi = self.I(lambda: ta.rsi(close, spec.rsi_length).values)
            else:
                bb = ta.bbands(close, spec.bb_length, spec.bb_std)
                self.lower = self.I(lambda: bb.iloc[:, 0].values)
                self.upper = self.I(lambda: bb.iloc[:, 2].values)

        # backtesting.py calls next() bar by bar and only exposes data up to the
        # current bar, which avoids look-ahead bias. Trades fill at the next open.
        def next(self):
            if spec.kind == "sma_cross":
                if crossover(self.fast, self.slow):
                    self.buy()
                elif crossover(self.slow, self.fast):
                    self.position.close()
            elif spec.kind == "rsi_mean_reversion":
                if not self.position and self.rsi[-1] < spec.rsi_buy:
                    self.buy()
                elif self.position and self.rsi[-1] > spec.rsi_sell:
                    self.position.close()
            else:
                price = self.data.Close[-1]
                if not self.position and price < self.lower[-1]:
                    self.buy()
                elif self.position and price > self.upper[-1]:
                    self.position.close()

    return Built


def run_backtest(df: pd.DataFrame, spec: StrategySpec) -> dict:
    """Run the backtest and return plain, citable metrics."""
    if spec.kind == "sma_cross" and spec.fast >= spec.slow:
        raise ValueError("fast must be smaller than slow")
    bt = Backtest(df, _build_strategy(spec), cash=spec.cash,
                  commission=spec.commission, finalize_trades=True, exclusive_orders=True)
    s = bt.run()
    n_trades = int(s["# Trades"])
    warnings = []
    if n_trades < 30:
        warnings.append(f"Only {n_trades} trades (< {30}): results are not statistically meaningful.")
    return {
        "strategy": spec.model_dump(),
        "period": f"{df.index[0].date()} to {df.index[-1].date()}",
        "return_pct": round(float(s["Return [%]"]), 2),
        "buy_and_hold_pct": round(float(s["Buy & Hold Return [%]"]), 2),
        "max_drawdown_pct": round(float(s["Max. Drawdown [%]"]), 2),
        "sharpe": None if pd.isna(s["Sharpe Ratio"]) else round(float(s["Sharpe Ratio"]), 2),
        "num_trades": int(s["# Trades"]),
        "win_rate_pct": None if pd.isna(s["Win Rate [%]"]) else round(float(s["Win Rate [%]"]), 2),
        "warnings": warnings,
    }


def run_split_backtest(df: pd.DataFrame, spec: StrategySpec, train_frac: float = 0.7) -> dict:
    """Report in-sample and out-of-sample results side by side to expose overfitting."""
    cut = int(len(df) * train_frac)
    return {"in_sample": run_backtest(df.iloc[:cut], spec),
            "out_of_sample": run_backtest(df.iloc[cut:], spec)}
