import argparse
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pandas.plotting import autocorrelation_plot, lag_plot
from scipy import stats
from statsmodels.graphics.gofplots import qqplot
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss


warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Comprehensive time-series EDA with visualizations and decomposition."
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=Path("data/xrp_15m_bitstamp_2017.csv"),
        help="Path to CSV dataset.",
    )
    parser.add_argument(
        "--timestamp-col",
        default="timestamp",
        help="Timestamp column name.",
    )
    parser.add_argument(
        "--value-col",
        default="close",
        help="Primary value column for most analyses.",
    )
    parser.add_argument(
        "--period",
        type=int,
        default=96,
        help="Seasonal period for decomposition (for 15-min data: 96=daily, 672=weekly).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional row cap for very large files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/eda"),
        help="Output folder for charts and summary.",
    )
    return parser.parse_args()


def safe_savefig(output_dir: Path, filename: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=180, bbox_inches="tight")
    plt.close()


def infer_sampling_minutes(index: pd.DatetimeIndex) -> float | None:
    if len(index) < 3:
        return None
    diffs = index.to_series().diff().dropna().dt.total_seconds() / 60
    if diffs.empty:
        return None
    return float(diffs.mode().iloc[0])


def run_stationarity_tests(series: pd.Series) -> dict:
    clean = series.dropna()
    if clean.nunique() < 2:
        return {
            "adf_stat": np.nan,
            "adf_pvalue": np.nan,
            "kpss_stat": np.nan,
            "kpss_pvalue": np.nan,
        }

    adf_stat, adf_pvalue, *_ = adfuller(clean, autolag="AIC")

    try:
        kpss_stat, kpss_pvalue, *_ = kpss(clean, regression="c", nlags="auto")
    except Exception:
        kpss_stat, kpss_pvalue = np.nan, np.nan

    return {
        "adf_stat": float(adf_stat),
        "adf_pvalue": float(adf_pvalue),
        "kpss_stat": float(kpss_stat),
        "kpss_pvalue": float(kpss_pvalue),
    }


def build_time_features(df: pd.DataFrame) -> pd.DataFrame:
    temp = df.copy()
    temp["hour"] = temp.index.hour
    temp["day_of_week"] = temp.index.day_name()
    temp["month"] = temp.index.month_name()
    temp["weekday_num"] = temp.index.weekday
    temp["week"] = temp.index.isocalendar().week.astype(int)
    return temp


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.file)

    if args.max_rows:
        df = df.head(args.max_rows)

    if args.timestamp_col not in df.columns:
        raise ValueError(f"Timestamp column '{args.timestamp_col}' not found.")
    if args.value_col not in df.columns:
        raise ValueError(f"Value column '{args.value_col}' not found.")

    numeric_candidates = ["open", "high", "low", "close", "volume", args.value_col]
    for col in set(numeric_candidates).intersection(df.columns):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[args.timestamp_col] = pd.to_datetime(df[args.timestamp_col], errors="coerce")
    df = df.dropna(subset=[args.timestamp_col]).sort_values(args.timestamp_col)
    df = df.set_index(args.timestamp_col)

    # Keep last value when duplicate timestamps exist.
    df = df[~df.index.duplicated(keep="last")]

    value = df[args.value_col]
    returns = value.pct_change()
    log_returns = np.log(value).diff()

    rolling_window = min(96, max(8, len(df) // 20))

    sampling_minutes = infer_sampling_minutes(df.index)
    seasonal_period = max(2, args.period)

    # 1. Main price chart + moving averages
    plt.figure(figsize=(14, 5))
    plt.plot(df.index, value, label=args.value_col, linewidth=1)
    plt.plot(value.rolling(rolling_window).mean(), label=f"MA({rolling_window})", linewidth=1)
    plt.title(f"{args.value_col.title()} Over Time")
    plt.xlabel("Time")
    plt.ylabel(args.value_col)
    plt.legend()
    safe_savefig(args.output_dir, "01_value_with_ma.png")

    # 2. OHLC panel if available
    has_ohlc = all(c in df.columns for c in ["open", "high", "low", "close"])
    if has_ohlc:
        fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
        axes = axes.ravel()
        for i, col in enumerate(["open", "high", "low", "close"]):
            axes[i].plot(df.index, df[col], linewidth=0.8)
            axes[i].set_title(col.title())
        safe_savefig(args.output_dir, "02_ohlc_small_multiples.png")

    # 3. Distribution and boxplot
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    sns.histplot(value.dropna(), bins=60, kde=True, ax=axes[0])
    axes[0].set_title(f"Distribution: {args.value_col}")
    sns.boxplot(x=value.dropna(), ax=axes[1])
    axes[1].set_title(f"Boxplot: {args.value_col}")
    safe_savefig(args.output_dir, "03_distribution_boxplot.png")

    # 4. Missing values map
    plt.figure(figsize=(14, 2))
    sns.heatmap(df[[args.value_col]].isna().T, cbar=False)
    plt.title("Missing Value Timeline (Primary Series)")
    safe_savefig(args.output_dir, "04_missing_values.png")

    # 5. Returns and rolling volatility
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    axes[0].plot(returns.index, returns, color="tab:blue", linewidth=0.8)
    axes[0].set_title("Simple Returns")
    vol = returns.rolling(rolling_window).std()
    axes[1].plot(vol.index, vol, color="tab:red", linewidth=0.8)
    axes[1].set_title(f"Rolling Volatility (window={rolling_window})")
    safe_savefig(args.output_dir, "05_returns_volatility.png")

    # 6. Resample views
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=False)
    value.resample("H").mean().plot(ax=axes[0], linewidth=0.8)
    axes[0].set_title("Hourly Mean")
    value.resample("D").mean().plot(ax=axes[1], linewidth=0.8)
    axes[1].set_title("Daily Mean")
    value.resample("W").mean().plot(ax=axes[2], linewidth=0.8)
    axes[2].set_title("Weekly Mean")
    safe_savefig(args.output_dir, "06_resample_views.png")

    # 7. Seasonality by hour/day/month
    enriched = build_time_features(df)

    day_order = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    month_order = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ]

    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    sns.boxplot(data=enriched, x="hour", y=args.value_col, ax=axes[0], color="skyblue")
    axes[0].set_title("Intraday Pattern by Hour")

    sns.boxplot(
        data=enriched,
        x="day_of_week",
        y=args.value_col,
        order=day_order,
        ax=axes[1],
        color="lightgreen",
    )
    axes[1].set_title("Day-of-Week Pattern")
    axes[1].tick_params(axis="x", rotation=20)

    present_months = [m for m in month_order if m in enriched["month"].unique()]
    sns.boxplot(
        data=enriched,
        x="month",
        y=args.value_col,
        order=present_months,
        ax=axes[2],
        color="salmon",
    )
    axes[2].set_title("Month-wise Pattern")
    axes[2].tick_params(axis="x", rotation=20)
    safe_savefig(args.output_dir, "07_seasonality_boxplots.png")

    # 8. Hour x weekday heatmap
    pivot = enriched.pivot_table(
        values=args.value_col,
        index="day_of_week",
        columns="hour",
        aggfunc="mean",
    )
    pivot = pivot.reindex(day_order)
    plt.figure(figsize=(14, 4))
    sns.heatmap(pivot, cmap="viridis")
    plt.title("Average Value by Day of Week and Hour")
    safe_savefig(args.output_dir, "08_hour_weekday_heatmap.png")

    # 9. ACF / PACF and autocorrelation plot
    lags = min(120, len(value.dropna()) // 2)
    lags = max(20, lags)
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    plot_acf(returns.dropna(), lags=lags, ax=axes[0])
    axes[0].set_title("ACF: Returns")
    plot_pacf(returns.dropna(), lags=min(60, lags // 2), ax=axes[1], method="ywm")
    axes[1].set_title("PACF: Returns")
    autocorrelation_plot(value.dropna().iloc[: min(5000, len(value))], ax=axes[2])
    axes[2].set_title("Autocorrelation Plot: Value")
    safe_savefig(args.output_dir, "09_acf_pacf_autocorr.png")

    # 10. Lag scatter plots
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    lag_values = [1, 4, 24, 96]
    for ax, lag_n in zip(axes.ravel(), lag_values):
        lag_plot(value.dropna(), lag=lag_n, ax=ax)
        ax.set_title(f"Lag Plot (lag={lag_n})")
    safe_savefig(args.output_dir, "10_lag_plots.png")

    # 11. QQ plot for returns normality
    plt.figure(figsize=(6, 6))
    qqplot(returns.dropna(), line="s")
    plt.title("Q-Q Plot: Returns")
    safe_savefig(args.output_dir, "11_qq_returns.png")

    # 12. Decomposition
    decomp_series = value.dropna()
    decomp_msg = "Decomposition not produced."
    if len(decomp_series) >= seasonal_period * 2:
        try:
            decomposition = seasonal_decompose(
                decomp_series,
                model="additive",
                period=seasonal_period,
                extrapolate_trend="freq",
            )
            fig = decomposition.plot()
            fig.set_size_inches(14, 10)
            plt.suptitle(f"Additive Decomposition (period={seasonal_period})", y=1.02)
            safe_savefig(args.output_dir, "12_decomposition_additive.png")
            decomp_msg = f"Additive decomposition saved with period={seasonal_period}."
        except Exception as ex:
            decomp_msg = f"Decomposition failed: {ex}"
    else:
        decomp_msg = (
            f"Decomposition skipped: need at least {seasonal_period * 2} points, "
            f"found {len(decomp_series)}."
        )

    # 13. Correlation heatmap for numeric columns
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if len(numeric_cols) >= 2:
        plt.figure(figsize=(8, 6))
        sns.heatmap(df[numeric_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
        plt.title("Correlation Heatmap")
        safe_savefig(args.output_dir, "13_correlation_heatmap.png")

    # 14. STL-like diagnostic via differencing view
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    axes[0].plot(value.index, value, linewidth=0.9)
    axes[0].set_title("Original Series")
    diff1 = value.diff()
    axes[1].plot(diff1.index, diff1, linewidth=0.8)
    axes[1].set_title("First Difference")
    if seasonal_period < len(value):
        seas_diff = value.diff(seasonal_period)
        axes[2].plot(seas_diff.index, seas_diff, linewidth=0.8)
        axes[2].set_title(f"Seasonal Difference (lag={seasonal_period})")
    else:
        axes[2].axis("off")
    safe_savefig(args.output_dir, "14_differencing_views.png")

    # Summary text report
    stationarity_value = run_stationarity_tests(value)
    stationarity_returns = run_stationarity_tests(returns)

    summary_lines = [
        "Time Series EDA Summary",
        "=" * 80,
        f"File: {args.file}",
        f"Rows: {len(df):,}",
        f"Date range: {df.index.min()} -> {df.index.max()}",
        f"Sampling interval (minutes, inferred): {sampling_minutes}",
        f"Primary column: {args.value_col}",
        f"Missing values in primary column: {int(value.isna().sum())}",
        f"Decomposition period: {seasonal_period}",
        f"Decomposition status: {decomp_msg}",
        "",
        "Descriptive Stats (Primary Column)",
        "-" * 80,
        value.describe().to_string(),
        "",
        "Stationarity: Primary Series",
        "-" * 80,
        f"ADF statistic: {stationarity_value['adf_stat']:.6f}",
        f"ADF p-value:  {stationarity_value['adf_pvalue']:.6f}",
        f"KPSS statistic: {stationarity_value['kpss_stat']:.6f}",
        f"KPSS p-value:  {stationarity_value['kpss_pvalue']:.6f}",
        "",
        "Stationarity: Returns",
        "-" * 80,
        f"ADF statistic: {stationarity_returns['adf_stat']:.6f}",
        f"ADF p-value:  {stationarity_returns['adf_pvalue']:.6f}",
        f"KPSS statistic: {stationarity_returns['kpss_stat']:.6f}",
        f"KPSS p-value:  {stationarity_returns['kpss_pvalue']:.6f}",
        "",
        "Interpretation Hints",
        "-" * 80,
        "ADF p-value < 0.05 suggests stationarity.",
        "KPSS p-value < 0.05 suggests non-stationarity.",
    ]

    summary_path = args.output_dir / "summary.txt"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    print(f"Saved EDA outputs to: {args.output_dir.resolve()}")
    print(f"Summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
