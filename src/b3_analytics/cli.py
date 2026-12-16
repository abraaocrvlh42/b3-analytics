"""Command line interface: ``b3 update | forecast | backtest | chart``."""

from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

import pandas as pd

from b3_analytics.backtest.backtester import backtest_forecast
from b3_analytics.config import BCB_SERIES, DEFAULT_DATA_DIR
from b3_analytics.data.pipeline import update_macro, update_quotes
from b3_analytics.data.quotes import drop_zero_volume, is_index, normalize_ticker
from b3_analytics.data.storage import DataStore
from b3_analytics.forecast.bootstrap import simulate_bootstrap
from b3_analytics.forecast.macro import accumulate_cdi, prob_beating_benchmark
from b3_analytics.forecast.monte_carlo import (
    DRIFT_MODES,
    simulate_gbm,
    summarize_paths,
)
from b3_analytics.plots import plot_backtest, plot_projection


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def output_frame(frame: pd.DataFrame, output_format: str, orient: str = "records") -> None:
    if output_format == "json":
        print(frame.to_json(orient=orient, date_format="iso"))
    elif output_format == "csv":
        print(frame.to_csv(index=False), end="")
    else:
        print(frame.to_string())


def _load_close(store: DataStore, ticker: str) -> pd.Series:
    symbol = normalize_ticker(ticker)
    frame = store.load(f"quotes_{symbol}")
    if frame is None or frame.empty:
        raise SystemExit(f"No cached data for {symbol}. Run: b3 update {ticker}")
    if "Volume" in frame and not is_index(symbol):
        frame = drop_zero_volume(frame)  # placeholder bars cached by older versions
    return frame["Close"]


def build_forecaster(args: argparse.Namespace):
    base = simulate_gbm if args.model == "gbm" else simulate_bootstrap
    return partial(base, lookback=args.lookback, drift=args.drift)


def add_model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", choices=("gbm", "bootstrap"), default="gbm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--lookback", type=positive_int, default=None,
        help="use only the last N observations to estimate parameters",
    )
    parser.add_argument(
        "--drift", choices=DRIFT_MODES, default="historical",
        help="'zero' avoids extrapolating the past average return",
    )


def _cdi_benchmark(store: DataStore, last: float, index: pd.DatetimeIndex) -> pd.Series:
    macro = store.load("macro_cdi_daily")
    if macro is None or macro.empty:
        raise ValueError("No cached CDI data. Run: b3 update PETR4 --macro")
    return accumulate_cdi(macro.iloc[:, 0], last, index)


def cmd_update(args: argparse.Namespace) -> int:
    store = DataStore(args.data_dir)
    end = args.end or pd.Timestamp.today().normalize()
    for ticker in args.tickers:
        frame = update_quotes(store, ticker, args.start, end, args.full_refresh)
        print(f"{normalize_ticker(ticker)}: {len(frame)} rows cached")
    if args.macro:
        for name in BCB_SERIES:
            frame = update_macro(store, name, args.start, end, args.full_refresh)
            print(f"{name}: {len(frame)} rows cached")
    return 0


def cmd_forecast(args: argparse.Namespace) -> int:
    store = DataStore(args.data_dir)
    close = _load_close(store, args.ticker)
    paths = build_forecaster(args)(close, horizon=args.horizon, n_sims=args.sims, seed=args.seed)
    bands = summarize_paths(paths)
    last = float(close.iloc[-1])
    benchmark = None
    if args.benchmark == "cdi":
        benchmark = _cdi_benchmark(store, last, bands.index)
    if args.format in {"json", "csv"}:
        end_row = bands.iloc[-1].rename("value").to_frame()
        end_row["change"] = end_row["value"] / last - 1
        if benchmark is not None:
            end_row.loc["cdi_benchmark", "value"] = benchmark.iloc[-1]
            end_row.loc["cdi_benchmark", "change"] = benchmark.iloc[-1] / last - 1
        end_row.index.name = "metric"
        output_frame(end_row.reset_index(), args.format)
        return 0
    print(f"Last close: {last:.2f}")
    print(f"Projection for the next {args.horizon} business days (end of horizon):")
    end_row = bands.iloc[-1]
    for label in ("lower", "median", "upper"):
        print(f"  {label:>6}: {end_row[label]:.2f} ({end_row[label] / last - 1:+.1%})")
    if benchmark is not None:
        print(f"  {'cdi':>6}: {benchmark.iloc[-1]:.2f} ({benchmark.iloc[-1] / last - 1:+.1%})")
        print(f"  P(end above CDI): {prob_beating_benchmark(paths, benchmark):.1%}")
    return 0


def cmd_chart(args: argparse.Namespace) -> int:
    store = DataStore(args.data_dir)
    close = _load_close(store, args.ticker)
    symbol = normalize_ticker(args.ticker)
    paths = build_forecaster(args)(close, horizon=args.horizon, n_sims=args.sims, seed=args.seed)
    bands = summarize_paths(paths)
    benchmark = _cdi_benchmark(store, float(close.iloc[-1]), bands.index)
    probability = prob_beating_benchmark(paths, benchmark)
    model = f"{args.model.upper()}, drift={args.drift}, lookback={args.lookback or 'all'}"
    fig = plot_projection(
        close,
        bands,
        benchmark,
        title=f"{symbol}: {args.horizon}-day projection vs CDI ({model})",
        history_days=args.history,
        prob_beat_cdi=probability,
    )
    output = Path(args.output or f"{symbol}_projection.png")
    fig.savefig(output)
    print(f"Chart saved to {output} | P(end above CDI): {probability:.1%}")
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    close = _load_close(DataStore(args.data_dir), args.ticker)
    result = backtest_forecast(
        close,
        horizon=args.horizon,
        n_windows=args.windows,
        n_sims=args.sims,
        seed=args.seed,
        forecaster=build_forecaster(args),
    )
    if args.plot:
        symbol = normalize_ticker(args.ticker)
        model = f"{args.model.upper()}, drift={args.drift}, lookback={args.lookback or 'all'}"
        title = f"{symbol}: {args.horizon}-day backtest ({model})"
        plot_backtest(result.windows, result.nominal_coverage, title).savefig(args.plot)
    if args.format in {"json", "csv"}:
        payload = result.windows.reset_index()
        payload["mape"] = result.mape
        payload["coverage"] = result.coverage
        payload["nominal_coverage"] = result.nominal_coverage
        payload["naive_mape"] = result.naive_mape
        output_frame(payload, args.format)
        return 0
    print(result.windows.to_string(float_format=lambda x: f"{x:.4f}"))
    print(
        f"\nMAPE: {result.mape:.2%} (naive flat-price baseline: {result.naive_mape:.2%}) | "
        f"coverage: {result.coverage:.1%} (nominal {result.nominal_coverage:.0%})"
    )
    if args.plot:
        print(f"Chart saved to {args.plot}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="b3", description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    sub = parser.add_subparsers(dest="command", required=True)

    update = sub.add_parser("update", help="download or refresh cached data")
    update.add_argument("tickers", nargs="+")
    update.add_argument("--start", default="2018-01-01")
    update.add_argument("--end", default=None)
    update.add_argument("--macro", action="store_true", help="also update BCB series")
    update.add_argument("--full-refresh", action="store_true")
    update.set_defaults(func=cmd_update)

    forecast = sub.add_parser("forecast", help="Monte Carlo projection")
    forecast.add_argument("ticker")
    forecast.add_argument("--horizon", type=positive_int, default=60)
    forecast.add_argument("--sims", type=positive_int, default=2000)
    forecast.add_argument("--format", choices=("table", "json", "csv"), default="table")
    forecast.add_argument("--benchmark", choices=("none", "cdi"), default="none")
    add_model_options(forecast)
    forecast.set_defaults(func=cmd_forecast)

    backtest = sub.add_parser("backtest", help="evaluate the forecast on past data")
    backtest.add_argument("ticker")
    backtest.add_argument("--horizon", type=positive_int, default=60)
    backtest.add_argument("--windows", type=positive_int, default=8)
    backtest.add_argument("--sims", type=positive_int, default=1000)
    backtest.add_argument("--format", choices=("table", "json", "csv"), default="table")
    backtest.add_argument("--plot", default=None, help="save a PNG chart of the backtest")
    add_model_options(backtest)
    backtest.set_defaults(func=cmd_backtest)

    chart = sub.add_parser("chart", help="projection chart with the CDI benchmark (PNG)")
    chart.add_argument("ticker")
    chart.add_argument("--horizon", type=positive_int, default=60)
    chart.add_argument("--sims", type=positive_int, default=2000)
    chart.add_argument("--history", type=positive_int, default=252, help="past days shown")
    chart.add_argument("--output", default=None, help="PNG path")
    add_model_options(chart)
    chart.set_defaults(func=cmd_chart)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (KeyError, ValueError, OSError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
