from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.optimize import minimize


st.set_page_config(
    page_title="ESG Portfolio Optimizer",
    page_icon="ESG",
    layout="wide",
)


DATA_DIR = Path("data")
COMPANY_MASTER_PATH = DATA_DIR / "company_master.csv"
RETURNS_IN_SAMPLE_PATH = DATA_DIR / "returns_in_sample.csv"
RETURNS_OUT_OF_SAMPLE_PATH = DATA_DIR / "returns_out_of_sample.csv"
RETURNS_DAILY_PATH = DATA_DIR / "returns_daily.csv"
FAMA_FRENCH_RF_PATH = DATA_DIR / "fama_french_daily_factors.csv"

TRADING_DAYS_PER_YEAR = 252
DEFAULT_RISK_AVERSION = 4.0
DEFAULT_CONFIDENCE_LEVEL = 0.95
DEFAULT_ANNUAL_RISK_FREE_RATE = 0.0
DEFAULT_MAX_ABSOLUTE_WEIGHT = 0.05
DEFAULT_SHORT_LOWER_BOUND = -0.10
MIN_PERIOD_OBSERVATIONS = 60
HOLDING_DISPLAY_THRESHOLD = 0.0001
WEIGHT_CHANGE_DISPLAY_THRESHOLD = 0.0001


def esg_to_display(internal_score):
    """Convert internal 0-100 ESG percentile to 1-10 display scale."""
    if pd.isna(internal_score):
        return np.nan
    return 1.0 + 9.0 * internal_score / 100.0


def esg_from_display(display_score):
    """Convert 1-10 display ESG score to internal 0-100 percentile."""
    return (display_score - 1.0) / 9.0 * 100.0

REQUIRED_METADATA_COLUMNS = [
    "asset_id",
    "ticker",
    "comnam",
    "sector_name",
    "industry_code",
    "esg_e",
    "esg_s",
    "esg_g",
]

ESG_COMPONENT_COLUMNS = {
    "environmental": "esg_e",
    "social": "esg_s",
    "governance": "esg_g",
}

ESG_SCORE_COLUMNS = {
    "whole_universe": "esg_score_whole_universe",
    "industry_relative": "esg_score_industry_relative",
}

DISPLAY_NAMES = {
    "portfolio": "Portfolio",
    "asset_id": "Asset ID",
    "ticker": "Ticker",
    "company_name": "Company",
    "sector": "Sector",
    "industry_code": "Industry Code",
    "return_column": "Return Column",
    "weight": "Weight",
    "non_esg_weight": "Non-ESG Weight",
    "esg_weight": "ESG Weight",
    "benchmark_weight": "Benchmark Weight",
    "weight_change": "Weight Change",
    "esg_score_whole_universe": "ESG Score",
    "esg_score_industry_relative": "Industry-Relative ESG Score",
    "has_in_sample_returns": "Has In-Sample Returns",
    "has_out_of_sample_returns": "Has Out-of-Sample Returns",
    "has_required_returns": "Has Required Returns",
    "has_esg_data": "Has ESG Data",
    "inclusion_status": "Base Status",
    "exclusion_reason": "Exclusion Reason",
    "current_status": "Current Status",
    "current_exclusion_reason": "Current Exclusion Reason",
    "estimated_annual_return": "In-Sample Annual Return",
    "estimated_annual_volatility": "In-Sample Annual Volatility",
    "estimated_sharpe": "In-Sample Sharpe",
    "realized_annual_return": "Out-of-Sample Annual Return",
    "realized_annual_volatility": "Out-of-Sample Annual Volatility",
    "realized_sharpe": "Out-of-Sample Sharpe",
    "portfolio_esg_score": "ESG Score (1-10)",
    "daily_value_at_risk": "Daily VaR",
    "daily_expected_shortfall": "Daily Expected Shortfall",
    "max_drawdown": "Max Drawdown",
    "out_of_sample_observations": "Out-of-Sample Days",
    "contribution": "Contribution",
    "asset_realized_return": "Asset Realized Return",
    "observations": "Observations",
    "mean_daily": "Mean Daily Return",
    "std_daily": "Daily Std Dev",
    "skewness": "Skewness",
    "kurtosis": "Kurtosis",
    "min": "Minimum",
    "percentile_5": "5th Percentile",
    "median": "Median",
    "percentile_95": "95th Percentile",
    "max": "Maximum",
    "total_weight": "Total Weight",
    "num_stocks": "# Stocks",
    "avg_esg": "Avg ESG (1-10)",
    "w_P": "Portfolio Weight",
    "w_B": "Benchmark Weight",
    "r_P": "Portfolio Return",
    "r_B": "Benchmark Return",
    "delta_w": "Δ Weight",
    "delta_r": "Δ Return",
    "allocation": "Allocation",
    "selection": "Selection",
    "interaction": "Interaction",
    "total": "Total",
}


def find_date_column(dataframe, file_label):
    candidates = [
        column
        for column in dataframe.columns
        if str(column).lower() in {"date", "datadate", "time"}
    ]
    if not candidates:
        raise ValueError(f"{file_label} must contain a date column.")
    return candidates[0]


def prepare_return_file(dataframe, file_label):
    prepared = dataframe.copy()
    date_column = find_date_column(prepared, file_label)
    prepared[date_column] = pd.to_datetime(prepared[date_column], errors="coerce")
    if prepared[date_column].isna().any():
        bad_count = int(prepared[date_column].isna().sum())
        raise ValueError(f"{file_label} has {bad_count} unparseable dates.")
    prepared = prepared.sort_values(date_column).reset_index(drop=True)
    return prepared, date_column


@st.cache_data(show_spinner=False)
def load_required_data():
    required_paths = {
        "company_master.csv": COMPANY_MASTER_PATH,
        "returns_in_sample.csv": RETURNS_IN_SAMPLE_PATH,
        "returns_out_of_sample.csv": RETURNS_OUT_OF_SAMPLE_PATH,
    }
    missing_files = [
        f"{label} ({path})" for label, path in required_paths.items() if not path.exists()
    ]
    if missing_files:
        return None, ["Missing required files: " + ", ".join(missing_files)]

    try:
        company_master = pd.read_csv(COMPANY_MASTER_PATH)
        canonical_in_sample, canonical_in_date = prepare_return_file(
            pd.read_csv(RETURNS_IN_SAMPLE_PATH),
            "returns_in_sample.csv",
        )
        canonical_out_sample, canonical_out_date = prepare_return_file(
            pd.read_csv(RETURNS_OUT_OF_SAMPLE_PATH),
            "returns_out_of_sample.csv",
        )
        daily_returns = None
        daily_date_column = None
        if RETURNS_DAILY_PATH.exists():
            daily_returns, daily_date_column = prepare_return_file(
                pd.read_csv(RETURNS_DAILY_PATH),
                "returns_daily.csv",
            )
    except Exception as error:
        return None, [str(error)]

    return {
        "company_master": company_master,
        "canonical_in_sample": canonical_in_sample,
        "canonical_out_sample": canonical_out_sample,
        "canonical_in_date": canonical_in_date,
        "canonical_out_date": canonical_out_date,
        "daily_returns": daily_returns,
        "daily_date_column": daily_date_column,
        "uses_dynamic_daily_file": daily_returns is not None,
    }, []


def validate_loaded_data(data):
    errors = []
    company_master = data["company_master"]
    missing_columns = [
        column for column in REQUIRED_METADATA_COLUMNS if column not in company_master.columns
    ]
    if missing_columns:
        errors.append("Missing company metadata columns: " + ", ".join(missing_columns))

    return_source = data["daily_returns"] if data["daily_returns"] is not None else data["canonical_in_sample"]
    date_column = data["daily_date_column"] if data["daily_returns"] is not None else data["canonical_in_date"]
    return_columns = [column for column in return_source.columns if column != date_column]
    if not return_columns:
        errors.append("Return data has no asset return columns.")
    return errors


def get_split_defaults(data):
    if data["uses_dynamic_daily_file"]:
        returns = data["daily_returns"]
        date_column = data["daily_date_column"]
        dates = returns[date_column]
        preferred = pd.Timestamp("2022-12-30")
        if preferred < dates.min() or preferred >= dates.max():
            preferred = dates.iloc[int(len(dates) * 0.78)]
        return dates.min(), dates.max(), preferred

    dates = pd.concat(
        [
            data["canonical_in_sample"][data["canonical_in_date"]],
            data["canonical_out_sample"][data["canonical_out_date"]],
        ],
        ignore_index=True,
    )
    return dates.min(), dates.max(), data["canonical_in_sample"][data["canonical_in_date"]].max()


def split_return_data(data, split_date):
    if data["uses_dynamic_daily_file"]:
        returns = data["daily_returns"].copy()
        date_column = data["daily_date_column"]
        in_sample = returns.loc[returns[date_column] <= split_date].copy()
        out_sample = returns.loc[returns[date_column] > split_date].copy()
        return in_sample, out_sample, date_column, date_column

    return (
        data["canonical_in_sample"].copy(),
        data["canonical_out_sample"].copy(),
        data["canonical_in_date"],
        data["canonical_out_date"],
    )


def choose_return_column(row, available_columns):
    asset_id = row["asset_id"]
    ticker = row["ticker"]
    if pd.notna(asset_id) and asset_id in available_columns:
        return asset_id
    if pd.notna(ticker) and ticker in available_columns:
        return ticker
    return pd.NA


def return_column_has_data(column_name, returns_dataframe):
    if pd.isna(column_name) or column_name not in returns_dataframe.columns:
        return False
    return bool(returns_dataframe[column_name].notna().any())


@st.cache_data(show_spinner=False)
def build_project_data(company_master, returns_in_sample, returns_out_sample, in_date_col, out_date_col):
    in_columns = [column for column in returns_in_sample.columns if column != in_date_col]
    out_columns = [column for column in returns_out_sample.columns if column != out_date_col]

    returns_in_sample[in_columns] = returns_in_sample[in_columns].apply(pd.to_numeric, errors="coerce")
    returns_out_sample[out_columns] = returns_out_sample[out_columns].apply(pd.to_numeric, errors="coerce")

    mapped_assets = company_master[
        [
            "asset_id",
            "ticker",
            "comnam",
            "sector_name",
            "industry_code",
            "esg_e",
            "esg_s",
            "esg_g",
        ]
    ].copy()
    mapped_assets["in_sample_return_column"] = mapped_assets.apply(
        choose_return_column,
        axis=1,
        available_columns=set(in_columns),
    )
    mapped_assets["out_of_sample_return_column"] = mapped_assets.apply(
        choose_return_column,
        axis=1,
        available_columns=set(out_columns),
    )

    project_master = mapped_assets.rename(
        columns={"comnam": "company_name", "sector_name": "sector"}
    ).copy()
    project_master["return_column"] = np.where(
        project_master["in_sample_return_column"].notna(),
        project_master["in_sample_return_column"],
        project_master["out_of_sample_return_column"],
    )
    project_master["has_in_sample_returns"] = project_master["in_sample_return_column"].apply(
        return_column_has_data,
        returns_dataframe=returns_in_sample,
    )
    project_master["has_out_of_sample_returns"] = project_master["out_of_sample_return_column"].apply(
        return_column_has_data,
        returns_dataframe=returns_out_sample,
    )
    project_master["has_required_returns"] = (
        project_master["has_in_sample_returns"] & project_master["has_out_of_sample_returns"]
    )
    project_master["has_esg_data"] = project_master[["esg_e", "esg_s", "esg_g"]].notna().all(axis=1)
    project_master["inclusion_status"] = np.where(project_master["has_required_returns"], "included", "excluded")
    project_master["exclusion_reason"] = np.select(
        [
            project_master["has_required_returns"],
            ~project_master["has_in_sample_returns"] & ~project_master["has_out_of_sample_returns"],
            ~project_master["has_in_sample_returns"],
            ~project_master["has_out_of_sample_returns"],
        ],
        [
            "",
            "missing in-sample and out-of-sample return columns",
            "missing in-sample return column",
            "missing out-of-sample return column",
        ],
        default="missing required return data",
    )

    candidates = project_master.loc[project_master["has_required_returns"]].copy()
    observation_counts = returns_in_sample[candidates["return_column"]].notna().sum()
    candidates["in_sample_observations"] = candidates["return_column"].map(observation_counts)
    candidates["usable_for_estimation"] = candidates["in_sample_observations"] >= 2
    excluded_from_estimation = candidates.loc[
        ~candidates["usable_for_estimation"],
        ["asset_id", "ticker", "company_name", "return_column", "in_sample_observations"],
    ].copy()

    aligned_master = candidates.loc[candidates["usable_for_estimation"]].sort_values("return_column").reset_index(drop=True)
    aligned_columns = aligned_master["return_column"].tolist()
    if not aligned_columns:
        raise ValueError("No assets have enough in-sample return data for estimation.")

    aligned_in_returns = returns_in_sample[[in_date_col] + aligned_columns].copy()
    aligned_out_returns = returns_out_sample[[out_date_col] + aligned_columns].copy()
    optimization_matrix = aligned_in_returns[aligned_columns]

    daily_expected_returns = optimization_matrix.mean(skipna=True)
    annual_expected_returns = daily_expected_returns * TRADING_DAYS_PER_YEAR
    daily_covariance = optimization_matrix.cov()
    annual_covariance = daily_covariance * TRADING_DAYS_PER_YEAR

    return {
        "project_master": project_master,
        "aligned_project_master": aligned_master,
        "excluded_from_estimation": excluded_from_estimation,
        "aligned_return_columns": aligned_columns,
        "aligned_in_sample_returns": aligned_in_returns,
        "aligned_out_of_sample_returns": aligned_out_returns,
        "in_sample_date_column": in_date_col,
        "out_of_sample_date_column": out_date_col,
        "daily_expected_returns": daily_expected_returns,
        "annualized_expected_returns": annual_expected_returns,
        "daily_covariance_matrix": daily_covariance,
        "annualized_covariance_matrix": annual_covariance,
    }


def normalize_esg_weights(environmental, social, governance):
    weights = pd.Series(
        {"environmental": environmental, "social": social, "governance": governance},
        dtype="float64",
    )
    if (weights < 0).any():
        raise ValueError("ESG weights must be non-negative.")
    if np.isclose(weights.sum(), 0.0):
        weights[:] = 1 / 3
    else:
        weights = weights / weights.sum()
    return weights


def add_esg_scores(project_master, esg_weights):
    scored = project_master.copy()
    component_data = scored[
        [
            ESG_COMPONENT_COLUMNS["environmental"],
            ESG_COMPONENT_COLUMNS["social"],
            ESG_COMPONENT_COLUMNS["governance"],
        ]
    ]
    weight_vector = esg_weights[["environmental", "social", "governance"]].to_numpy()
    scored["esg_raw_score"] = component_data.dot(weight_vector)
    scored["esg_score_whole_universe"] = scored["esg_raw_score"].rank(method="average", pct=True) * 100
    # Industry-relative scoring uses GICS industry_code (60 groups) as the peer group.
    # Assets missing industry_code receive NaN for the industry-relative score.
    scored["esg_peer_group"] = scored["industry_code"].apply(
        lambda v: str(int(v)) if pd.notna(v) else pd.NA
    )
    scored["esg_score_industry_relative"] = (
        scored.groupby("esg_peer_group")["esg_raw_score"].rank(method="average", pct=True) * 100
    )
    return scored


def resolve_esg_score_column(esg_score_mode):
    return ESG_SCORE_COLUMNS[esg_score_mode]


def load_fama_french_rf(local_path=FAMA_FRENCH_RF_PATH):
    """Load processed Fama-French daily RF from local CSV. Returns (DataFrame, True) or (None, False)."""
    if not local_path.exists():
        return None, False
    try:
        rf_df = pd.read_csv(local_path, parse_dates=["date"])
        if "RF" not in rf_df.columns or "date" not in rf_df.columns:
            return None, False
        return rf_df, True
    except Exception:
        return None, False


def get_fama_french_annual_rf(ff_rf_data, oos_dates):
    """Compute annualized RF from daily FF data aligned to out-of-sample dates."""
    if ff_rf_data is None:
        return DEFAULT_ANNUAL_RISK_FREE_RATE, None
    rf_series = ff_rf_data.set_index("date")["RF"].reindex(oos_dates).fillna(0.0)
    if rf_series.empty:
        return DEFAULT_ANNUAL_RISK_FREE_RATE, None
    annual_rf = float((1 + rf_series).prod() ** (TRADING_DAYS_PER_YEAR / len(rf_series)) - 1)
    return annual_rf, rf_series


def make_optimization_result(
    success,
    message,
    weights=None,
    selected_assets=None,
    excluded_assets=None,
    settings=None,
    objective_value=np.nan,
):
    return {
        "success": bool(success),
        "weights": pd.Series(dtype="float64") if weights is None else weights,
        "selected_assets": pd.DataFrame() if selected_assets is None else selected_assets,
        "excluded_assets": pd.DataFrame() if excluded_assets is None else excluded_assets,
        "settings": {} if settings is None else settings,
        "objective_value": objective_value,
        "message": message,
    }


def add_exclusion(excluded_assets, assets, reason):
    if assets.empty:
        return excluded_assets
    excluded = assets[["asset_id", "ticker", "company_name", "return_column"]].copy()
    excluded["exclusion_reason"] = reason
    return pd.concat([excluded_assets, excluded], ignore_index=True)


def build_weight_bounds(
    number_of_assets,
    allow_short=False,
    short_lower_bound=DEFAULT_SHORT_LOWER_BOUND,
    max_absolute_weight=DEFAULT_MAX_ABSOLUTE_WEIGHT,
    use_max_weight_cap=True,
):
    if number_of_assets <= 0:
        return [], "The usable universe is empty."
    if use_max_weight_cap:
        if max_absolute_weight is None or max_absolute_weight <= 0:
            return [], "Max absolute weight must be positive when the cap is enabled."
        upper_bound = float(max_absolute_weight)
    else:
        upper_bound = None if allow_short else 1.0

    lower_bound = float(short_lower_bound) if allow_short else 0.0
    if allow_short and use_max_weight_cap:
        lower_bound = max(lower_bound, -float(max_absolute_weight))

    if upper_bound is not None and lower_bound > upper_bound:
        return [], "Weight lower bound is greater than the upper bound."
    if upper_bound is not None and number_of_assets * upper_bound < 1 - 1e-10:
        return [], "Max weight cap is too low for weights to sum to 1."
    if number_of_assets * lower_bound > 1 + 1e-10:
        return [], "Lower bounds are too high for weights to sum to 1."
    return [(lower_bound, upper_bound) for _ in range(number_of_assets)], ""


def prepare_optimization_universe(
    metadata,
    expected_returns,
    covariance_matrix,
    esg_score_mode="industry_relative",
    esg_percentile_threshold=None,
    portfolio_esg_threshold=None,
    require_esg_score=False,
):
    selected = metadata.copy()
    excluded = pd.DataFrame(
        columns=["asset_id", "ticker", "company_name", "return_column", "exclusion_reason"]
    )

    input_mask = (
        selected["return_column"].isin(expected_returns.index)
        & selected["return_column"].isin(covariance_matrix.index)
        & selected["return_column"].isin(covariance_matrix.columns)
    )
    excluded = add_exclusion(excluded, selected.loc[~input_mask], "missing optimization input")
    selected = selected.loc[input_mask].copy()
    if selected.empty:
        return selected, excluded, None, "The usable universe is empty after return-data filtering."

    ordered_columns = selected["return_column"].tolist()
    finite_mu = np.isfinite(expected_returns.loc[ordered_columns].to_numpy(dtype="float64"))
    finite_cov = np.isfinite(
        covariance_matrix.loc[ordered_columns, ordered_columns].to_numpy(dtype="float64")
    ).all(axis=1)
    finite_mask = finite_mu & finite_cov
    excluded = add_exclusion(excluded, selected.loc[~finite_mask], "non-finite expected return or covariance input")
    selected = selected.loc[finite_mask].copy()

    esg_column = None
    esg_needed = require_esg_score or esg_percentile_threshold is not None or portfolio_esg_threshold is not None
    if esg_needed:
        esg_column = resolve_esg_score_column(esg_score_mode)
        missing_esg = selected[esg_column].isna()
        excluded = add_exclusion(excluded, selected.loc[missing_esg], f"missing selected ESG score: {esg_column}")
        selected = selected.loc[~missing_esg].copy()
        if esg_percentile_threshold is not None:
            below_screen = selected[esg_column] < esg_percentile_threshold
            excluded = add_exclusion(
                excluded,
                selected.loc[below_screen],
                f"below ESG percentile screen: {esg_percentile_threshold:.1f}",
            )
            selected = selected.loc[~below_screen].copy()

    if selected.empty:
        return selected, excluded, esg_column, "The usable universe is empty after applying selected constraints."
    return selected.reset_index(drop=True), excluded, esg_column, ""


def optimize_mean_variance_portfolio(
    metadata,
    expected_returns,
    covariance_matrix,
    risk_aversion=DEFAULT_RISK_AVERSION,
    allow_short=False,
    short_lower_bound=DEFAULT_SHORT_LOWER_BOUND,
    max_absolute_weight=DEFAULT_MAX_ABSOLUTE_WEIGHT,
    use_max_weight_cap=True,
    esg_score_mode="industry_relative",
    esg_percentile_threshold=None,
    portfolio_esg_threshold=None,
    require_esg_score=False,
):
    settings = {
        "risk_aversion": risk_aversion,
        "allow_short": allow_short,
        "short_lower_bound": short_lower_bound,
        "max_absolute_weight": max_absolute_weight,
        "use_max_weight_cap": use_max_weight_cap,
        "esg_score_mode": esg_score_mode,
        "esg_percentile_threshold": esg_percentile_threshold,
        "portfolio_esg_threshold": portfolio_esg_threshold,
        "require_esg_score": require_esg_score,
    }
    selected, excluded, esg_column, universe_message = prepare_optimization_universe(
        metadata,
        expected_returns,
        covariance_matrix,
        esg_score_mode=esg_score_mode,
        esg_percentile_threshold=esg_percentile_threshold,
        portfolio_esg_threshold=portfolio_esg_threshold,
        require_esg_score=require_esg_score,
    )
    if universe_message:
        return make_optimization_result(False, universe_message, selected_assets=selected, excluded_assets=excluded, settings=settings)

    bounds, bounds_message = build_weight_bounds(
        len(selected),
        allow_short=allow_short,
        short_lower_bound=short_lower_bound,
        max_absolute_weight=max_absolute_weight,
        use_max_weight_cap=use_max_weight_cap,
    )
    if bounds_message:
        return make_optimization_result(False, bounds_message, selected_assets=selected, excluded_assets=excluded, settings=settings)

    selected_columns = selected["return_column"].tolist()
    mu = expected_returns.loc[selected_columns].to_numpy(dtype="float64")
    covariance = covariance_matrix.loc[selected_columns, selected_columns].to_numpy(dtype="float64")

    def negative_utility(weights):
        expected_return = weights @ mu
        portfolio_variance = weights @ covariance @ weights
        utility = expected_return - (risk_aversion / 2) * portfolio_variance
        return -utility

    constraints = [{"type": "eq", "fun": lambda weights: np.sum(weights) - 1}]
    if portfolio_esg_threshold is not None:
        esg_scores = selected[esg_column].to_numpy(dtype="float64")
        if not allow_short and portfolio_esg_threshold > np.nanmax(esg_scores) + 1e-10:
            return make_optimization_result(
                False,
                "Portfolio ESG threshold is higher than every selected asset ESG score.",
                selected_assets=selected,
                excluded_assets=excluded,
                settings=settings,
            )
        constraints.append({"type": "ineq", "fun": lambda weights, scores=esg_scores: weights @ scores - portfolio_esg_threshold})

    initial_weights = np.repeat(1 / len(selected), len(selected))
    try:
        solution = minimize(
            negative_utility,
            initial_weights,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-9, "disp": False},
        )
    except Exception as error:
        return make_optimization_result(False, f"Optimization failed before solving: {error}", selected_assets=selected, excluded_assets=excluded, settings=settings)

    if not solution.success:
        return make_optimization_result(False, f"Optimization did not converge: {solution.message}", selected_assets=selected, excluded_assets=excluded, settings=settings)

    weights = pd.Series(solution.x, index=selected_columns, name="weight")
    if not np.isclose(weights.sum(), 1.0, atol=1e-5):
        return make_optimization_result(False, f"Optimized weights did not sum to 1. Sum was {weights.sum():.6f}.", selected_assets=selected, excluded_assets=excluded, settings=settings)

    return make_optimization_result(True, "Optimization succeeded.", weights=weights, selected_assets=selected, excluded_assets=excluded, settings=settings, objective_value=float(solution.fun))


def make_equal_weight_result(selected_assets, settings):
    if selected_assets.empty:
        return make_optimization_result(False, "No selected assets are available for the equal-weight benchmark.", settings=settings)
    selected_columns = selected_assets["return_column"].tolist()
    weights = pd.Series(1 / len(selected_columns), index=selected_columns, name="weight")
    return make_optimization_result(
        True,
        "Equal-weight benchmark created from the non-ESG investable universe.",
        weights=weights,
        selected_assets=selected_assets,
        excluded_assets=pd.DataFrame(),
        settings=settings,
    )


def calculate_historical_var_and_es(portfolio_returns, confidence_level):
    clean_returns = pd.Series(portfolio_returns).dropna()
    if clean_returns.empty:
        return np.nan, np.nan
    losses = -clean_returns
    value_at_risk = losses.quantile(confidence_level)
    tail_losses = losses.loc[losses >= value_at_risk]
    expected_shortfall = tail_losses.mean() if not tail_losses.empty else np.nan
    return float(value_at_risk), float(expected_shortfall)


def calculate_max_drawdown(portfolio_returns):
    clean_returns = pd.Series(portfolio_returns).dropna()
    if clean_returns.empty:
        return np.nan, pd.Series(dtype="float64")
    wealth = (1 + clean_returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1
    return float(drawdown.min()), drawdown


def calculate_realized_portfolio_returns(result, returns_dataframe, date_column):
    if not result["success"]:
        return pd.Series(dtype="float64"), "Optimization failed, so realized returns were not calculated.", 0
    weights = result["weights"]
    selected_columns = weights.index.tolist()
    missing_columns = [column for column in selected_columns if column not in returns_dataframe.columns]
    if missing_columns:
        return pd.Series(dtype="float64"), "Missing realized return columns: " + ", ".join(missing_columns), 0
    selected_returns = returns_dataframe[selected_columns].copy()
    # Post-exit/missing returns treated as 0% daily return (cash assumption, not a lecture formula)
    nan_cell_count = int(selected_returns.isna().sum().sum())
    selected_returns = selected_returns.fillna(0.0)
    realized_returns = selected_returns.dot(weights.loc[selected_columns])
    realized_returns.index = returns_dataframe[date_column]
    realized_returns.name = "portfolio_return"
    return realized_returns, "", nan_cell_count


def calculate_portfolio_metrics(
    result,
    daily_expected_returns,
    annualized_expected_returns,
    daily_covariance_matrix,
    annualized_covariance_matrix,
    out_of_sample_returns,
    out_of_sample_date_column,
    confidence_level,
    annual_risk_free_rate,
    esg_score_column,
    daily_rf_series=None,
):
    if not result["success"]:
        return {
            "success": False,
            "message": result["message"],
            "estimated": {},
            "realized": {},
            "realized_returns": pd.Series(dtype="float64"),
            "drawdown": pd.Series(dtype="float64"),
        }

    weights = result["weights"]
    selected_columns = weights.index.tolist()
    weight_vector = weights.to_numpy(dtype="float64")

    daily_mu = daily_expected_returns.loc[selected_columns].to_numpy(dtype="float64")
    annual_mu = annualized_expected_returns.loc[selected_columns].to_numpy(dtype="float64")
    daily_cov = daily_covariance_matrix.loc[selected_columns, selected_columns].to_numpy(dtype="float64")
    annual_cov = annualized_covariance_matrix.loc[selected_columns, selected_columns].to_numpy(dtype="float64")

    estimated_daily_return = float(weight_vector @ daily_mu)
    estimated_annual_return = float(weight_vector @ annual_mu)
    estimated_daily_variance = float(weight_vector @ daily_cov @ weight_vector)
    estimated_annual_variance = float(weight_vector @ annual_cov @ weight_vector)
    estimated_daily_volatility = float(np.sqrt(max(estimated_daily_variance, 0.0)))
    estimated_annual_volatility = float(np.sqrt(max(estimated_annual_variance, 0.0)))
    estimated_sharpe = np.nan
    if not np.isclose(estimated_annual_volatility, 0.0):
        estimated_sharpe = (estimated_annual_return - annual_risk_free_rate) / estimated_annual_volatility

    selected_assets = result["selected_assets"].set_index("return_column")
    portfolio_esg_score = np.nan
    if esg_score_column in selected_assets.columns:
        portfolio_esg_score = float(weights @ selected_assets.loc[selected_columns, esg_score_column])

    realized_returns, realized_message, dropped_rows = calculate_realized_portfolio_returns(
        result,
        out_of_sample_returns,
        out_of_sample_date_column,
    )
    if realized_returns.empty:
        realized_annual_return = np.nan
        realized_annual_volatility = np.nan
        realized_sharpe = np.nan
    else:
        cumulative_return = float((1 + realized_returns).prod() - 1)
        realized_annual_return = float((1 + cumulative_return) ** (TRADING_DAYS_PER_YEAR / len(realized_returns)) - 1)
        realized_annual_volatility = float(realized_returns.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
        realized_sharpe = np.nan
        if daily_rf_series is not None and not daily_rf_series.empty:
            rf_aligned = daily_rf_series.reindex(realized_returns.index).fillna(0.0)
            daily_excess = realized_returns - rf_aligned
            excess_std = daily_excess.std(ddof=1)
            if excess_std > 0:
                realized_sharpe = float(daily_excess.mean() / excess_std * np.sqrt(TRADING_DAYS_PER_YEAR))
        elif not np.isclose(realized_annual_volatility, 0.0):
            realized_sharpe = (realized_annual_return - annual_risk_free_rate) / realized_annual_volatility

    value_at_risk, expected_shortfall = calculate_historical_var_and_es(realized_returns, confidence_level)
    max_drawdown, drawdown = calculate_max_drawdown(realized_returns)

    return {
        "success": True,
        "message": "Metrics calculated.",
        "estimated": {
            "estimated_daily_return": estimated_daily_return,
            "estimated_annual_return": estimated_annual_return,
            "estimated_daily_volatility": estimated_daily_volatility,
            "estimated_annual_volatility": estimated_annual_volatility,
            "estimated_sharpe": float(estimated_sharpe),
            "portfolio_esg_score": portfolio_esg_score,
        },
        "realized": {
            "realized_annual_return": realized_annual_return,
            "realized_annual_volatility": realized_annual_volatility,
            "realized_sharpe": float(realized_sharpe),
            "daily_value_at_risk": value_at_risk,
            "daily_expected_shortfall": expected_shortfall,
            "max_drawdown": max_drawdown,
            "out_of_sample_observations": int(realized_returns.shape[0]),
            "dropped_out_of_sample_rows": dropped_rows,
            "realized_message": realized_message,
        },
        "realized_returns": realized_returns,
        "drawdown": drawdown,
    }


def metrics_to_row(label, metric_result):
    row = {"portfolio": label, "success": metric_result["success"]}
    if not metric_result["success"]:
        row["message"] = metric_result["message"]
        return row
    row.update(metric_result["estimated"])
    row.update(metric_result["realized"])
    return row


def build_summary_table(metric_results):
    return pd.DataFrame([metrics_to_row(label, result) for label, result in metric_results.items()])


def build_difference_row(summary_table, first_label, second_label, difference_label):
    if first_label not in summary_table["portfolio"].values or second_label not in summary_table["portfolio"].values:
        return None
    first = summary_table.loc[summary_table["portfolio"] == first_label].iloc[0]
    second = summary_table.loc[summary_table["portfolio"] == second_label].iloc[0]
    difference = {"portfolio": difference_label, "success": True}
    for column in summary_table.select_dtypes(include=["number"]).columns:
        difference[column] = second[column] - first[column]
    return difference


def build_comparison_table(summary_table):
    rows = [summary_table]
    difference = build_difference_row(summary_table, "Non-ESG optimized", "ESG constrained", "ESG minus Non-ESG")
    if difference is not None:
        rows.append(pd.DataFrame([difference]))
    return pd.concat(rows, ignore_index=True)


def build_weight_change_table(non_esg_result, esg_result, metadata):
    if not (non_esg_result["success"] and esg_result["success"]):
        return pd.DataFrame()
    all_columns = sorted(set(non_esg_result["weights"].index) | set(esg_result["weights"].index))
    table = pd.DataFrame(index=all_columns)
    table["non_esg_weight"] = non_esg_result["weights"].reindex(all_columns).fillna(0.0)
    table["esg_weight"] = esg_result["weights"].reindex(all_columns).fillna(0.0)
    table["weight_change"] = table["esg_weight"] - table["non_esg_weight"]
    metadata_lookup = metadata.set_index("return_column")[["asset_id", "ticker", "company_name", "sector"]]
    table = table.join(metadata_lookup, how="left")
    table = table.reset_index().rename(columns={"index": "return_column"})
    return table.sort_values("weight_change", key=lambda values: values.abs(), ascending=False)


def build_holdings_table(results, metadata):
    tables = []
    metadata_columns = [
        "return_column",
        "asset_id",
        "ticker",
        "company_name",
        "sector",
        "industry_code",
        "esg_score_whole_universe",
        "esg_score_industry_relative",
    ]
    for label, result in results.items():
        if not result["success"]:
            continue
        holdings = result["weights"].rename("weight").reset_index().rename(columns={"index": "return_column"})
        holdings = holdings.merge(metadata[metadata_columns], on="return_column", how="left")
        holdings["portfolio"] = label
        tables.append(holdings)
    if not tables:
        return pd.DataFrame()
    return pd.concat(tables, ignore_index=True).sort_values("weight", key=lambda values: values.abs(), ascending=False)


def build_available_universe_table(project_master, current_result):
    universe = project_master[
        [
            "asset_id",
            "ticker",
            "company_name",
            "sector",
            "return_column",
            "has_in_sample_returns",
            "has_out_of_sample_returns",
            "has_required_returns",
            "has_esg_data",
            "inclusion_status",
            "exclusion_reason",
        ]
    ].copy()
    universe["current_status"] = universe["inclusion_status"]
    universe["current_exclusion_reason"] = universe["exclusion_reason"]
    if current_result["success"]:
        selected_columns = set(current_result["weights"].index)
        reason_lookup = {}
        if not current_result["excluded_assets"].empty:
            reason_lookup = dict(zip(current_result["excluded_assets"]["return_column"], current_result["excluded_assets"]["exclusion_reason"]))
        universe["current_status"] = np.where(universe["return_column"].isin(selected_columns), "included", "excluded")
        universe["current_exclusion_reason"] = np.where(
            universe["return_column"].isin(selected_columns),
            "",
            universe["return_column"].map(reason_lookup).fillna(universe["exclusion_reason"]),
        )
    return universe


def brinson_attribution(portfolio_result, aligned_columns, out_returns, metadata):
    """Brinson (accounting-based) attribution: allocation, selection, interaction effects by sector.

    Benchmark = equal-weight portfolio across all aligned assets.
    Single-period arithmetic decomposition over the full OOS period.
    """
    if not portfolio_result["success"]:
        return pd.DataFrame()

    date_cols = [c for c in out_returns.columns if c not in aligned_columns]
    return_cols = [c for c in aligned_columns if c in out_returns.columns]
    if not return_cols:
        return pd.DataFrame()

    oos_returns_only = out_returns[return_cols].copy()
    oos_returns_only = oos_returns_only.fillna(0.0)
    asset_total_returns = (1 + oos_returns_only).prod() - 1

    lookup = metadata.set_index("return_column")[["sector"]].copy()
    lookup["sector"] = lookup["sector"].fillna("Unknown")

    n_assets = len(return_cols)
    benchmark_weights = pd.Series(1.0 / n_assets, index=return_cols)

    portfolio_weights = portfolio_result["weights"].reindex(return_cols).fillna(0.0)

    asset_data = pd.DataFrame({
        "sector": lookup.reindex(return_cols)["sector"],
        "w_P": portfolio_weights,
        "w_B": benchmark_weights,
        "r_i": asset_total_returns.reindex(return_cols).fillna(0.0),
    })

    sector_groups = asset_data.groupby("sector")
    w_P_s = sector_groups["w_P"].sum()
    w_B_s = sector_groups["w_B"].sum()

    asset_data["wr_P"] = asset_data["w_P"] * asset_data["r_i"]
    asset_data["wr_B"] = asset_data["w_B"] * asset_data["r_i"]
    wr_P_s = asset_data.groupby("sector")["wr_P"].sum()
    wr_B_s = asset_data.groupby("sector")["wr_B"].sum()
    r_P_s = (wr_P_s / w_P_s).fillna(0.0)
    r_B_s = (wr_B_s / w_B_s).fillna(0.0)

    brinson = pd.DataFrame({
        "w_P": w_P_s,
        "w_B": w_B_s,
        "r_P": r_P_s,
        "r_B": r_B_s,
    })
    brinson["delta_w"] = brinson["w_P"] - brinson["w_B"]
    brinson["delta_r"] = brinson["r_P"] - brinson["r_B"]
    brinson["allocation"] = brinson["delta_w"] * brinson["r_B"]
    brinson["selection"] = brinson["w_B"] * brinson["delta_r"]
    brinson["interaction"] = brinson["delta_w"] * brinson["delta_r"]
    brinson["total"] = brinson["allocation"] + brinson["selection"] + brinson["interaction"]
    brinson.index.name = "sector"
    return brinson.sort_values("total", key=lambda s: s.abs(), ascending=False)


def build_sector_allocation(result, metadata):
    if not result["success"]:
        return pd.Series(dtype="float64")
    weights = result["weights"]
    lookup = metadata.set_index("return_column")[["sector"]].copy()
    allocation = pd.DataFrame({"weight": weights})
    allocation = allocation.join(lookup, how="left")
    return allocation.groupby("sector")["weight"].sum().sort_values(ascending=False)


def build_sector_comparison(non_esg_result, esg_result, metadata):
    non_esg = build_sector_allocation(non_esg_result, metadata)
    esg = build_sector_allocation(esg_result, metadata)
    all_sectors = sorted(set(non_esg.index) | set(esg.index))
    comparison = pd.DataFrame({
        "non_esg_weight": non_esg.reindex(all_sectors).fillna(0.0),
        "esg_weight": esg.reindex(all_sectors).fillna(0.0),
    })
    comparison["difference"] = comparison["esg_weight"] - comparison["non_esg_weight"]
    return comparison.sort_values("non_esg_weight", ascending=False)


def build_industry_view(result, metadata, esg_col="esg_score_industry_relative"):
    if not result["success"]:
        return pd.DataFrame()
    weights = result["weights"]
    lookup = metadata.set_index("return_column")[["sector", "industry_code", esg_col]].copy()
    allocation = pd.DataFrame({"weight": weights})
    allocation = allocation.join(lookup, how="left")
    return allocation.groupby(["sector", "industry_code"]).agg(
        total_weight=("weight", "sum"),
        num_stocks=("weight", "count"),
        avg_esg=pd.NamedAgg(column=esg_col, aggfunc="mean"),
    ).sort_values("total_weight", ascending=False)


def build_descriptive_stats(metric_results):
    rows = []
    for label, result in metric_results.items():
        returns = result.get("realized_returns", pd.Series(dtype="float64"))
        if returns.empty:
            continue
        rows.append({
            "portfolio": label,
            "observations": len(returns),
            "mean_daily": returns.mean(),
            "std_daily": returns.std(ddof=1),
            "skewness": returns.skew(),
            "kurtosis": returns.kurtosis(),
            "min": returns.min(),
            "percentile_5": returns.quantile(0.05),
            "median": returns.median(),
            "percentile_95": returns.quantile(0.95),
            "max": returns.max(),
        })
    return pd.DataFrame(rows)


def build_frontier_table(
    metadata,
    expected_returns,
    covariance_matrix,
    controls,
    esg_enabled,
):
    risk_grid = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
    rows = []
    for risk_aversion in risk_grid:
        common_kwargs = {
            "risk_aversion": risk_aversion,
            "allow_short": controls["allow_short"],
            "short_lower_bound": controls["short_lower_bound"],
            "max_absolute_weight": controls["max_absolute_weight"],
            "use_max_weight_cap": controls["use_max_weight_cap"],
            "esg_score_mode": controls["esg_score_mode"],
        }
        candidates = {
            "Non-ESG": optimize_mean_variance_portfolio(
                metadata,
                expected_returns,
                covariance_matrix,
                **common_kwargs,
            )
        }
        if esg_enabled:
            candidates["ESG constrained"] = optimize_mean_variance_portfolio(
                metadata,
                expected_returns,
                covariance_matrix,
                esg_percentile_threshold=controls["esg_percentile_threshold"],
                portfolio_esg_threshold=controls["portfolio_esg_threshold"],
                require_esg_score=True,
                **common_kwargs,
            )
        for label, result in candidates.items():
            if not result["success"]:
                continue
            weights = result["weights"]
            cols = weights.index.tolist()
            w = weights.to_numpy(dtype="float64")
            ret = float(w @ expected_returns.loc[cols].to_numpy(dtype="float64"))
            cov = covariance_matrix.loc[cols, cols].to_numpy(dtype="float64")
            vol = float(np.sqrt(max(w @ cov @ w, 0.0)))
            rows.append({"portfolio": label, "risk_aversion": risk_aversion, "annualized_expected_return": ret, "annualized_volatility": vol})
    return pd.DataFrame(rows)


def display_table(dataframe, columns=None, percent_columns=None, number_columns=None):
    if dataframe.empty:
        st.write("No rows to display.")
        return
    shown = dataframe.copy()
    if columns is not None:
        shown = shown[[column for column in columns if column in shown.columns]]
    shown = shown.rename(columns=DISPLAY_NAMES)
    formatters = {}
    for column in percent_columns or []:
        label = DISPLAY_NAMES.get(column, column)
        if label in shown.columns:
            formatters[label] = "{:.4%}"
    for column in number_columns or []:
        label = DISPLAY_NAMES.get(column, column)
        if label in shown.columns:
            formatters[label] = "{:.2f}"
    st.dataframe(shown.style.format(formatters), use_container_width=True)


def format_percent(value):
    if pd.isna(value):
        return "N/A"
    return f"{value:.2%}"


def format_number(value, digits=2):
    if pd.isna(value):
        return "N/A"
    return f"{value:.{digits}f}"


def render_controls(date_min, date_max, default_split, dynamic_available, ff_rf_available=False):
    st.sidebar.header("Controls")
    split_date = st.sidebar.date_input(
        "In-sample end date",
        value=default_split.date(),
        min_value=date_min.date(),
        max_value=(date_max - pd.Timedelta(days=1)).date(),
        disabled=not dynamic_available,
        help="Dates up to and including this date estimate returns and covariance. Later dates evaluate realized performance.",
    )
    st.sidebar.caption("In-sample period estimates μ and Σ. Out-of-sample period evaluates realized performance. This split prevents look-ahead bias.")
    if not dynamic_available:
        st.sidebar.info("Dynamic split is disabled because returns_daily.csv is unavailable.")

    esg_enabled = st.sidebar.toggle("ESG enabled", value=True)
    risk_aversion = st.sidebar.slider("Risk aversion coefficient", 0.0, 20.0, DEFAULT_RISK_AVERSION, 0.1,
                                       help="Low (0-1): aggressive, seeks return. Moderate (1-3): balanced. High (3+): conservative, penalizes risk.")

    st.sidebar.subheader("ESG thresholds")
    apply_esg_screen = st.sidebar.checkbox("Apply ESG percentile screen", value=False)
    esg_percentile_threshold_display = st.sidebar.slider("ESG percentile screen (1-10)", 1.0, 10.0, 7.3, 0.1, disabled=not apply_esg_screen)
    esg_percentile_threshold = esg_from_display(esg_percentile_threshold_display) if apply_esg_screen else None
    apply_portfolio_threshold = st.sidebar.checkbox("Apply portfolio ESG threshold", value=True)
    portfolio_esg_threshold_display = st.sidebar.slider("Portfolio ESG threshold (1-10)", 1.0, 10.0, 7.8, 0.1, disabled=not apply_portfolio_threshold)
    portfolio_esg_threshold = esg_from_display(portfolio_esg_threshold_display)

    with st.sidebar.expander("Advanced settings", expanded=False):
        esg_score_mode_label = st.radio("ESG score mode", ["Whole-universe", "Industry-relative"], index=1)
        environmental_weight = st.slider("Environmental (%)", 0, 100, 33)
        social_weight = st.slider("Social (%)", 0, 100 - environmental_weight, 33)
        governance_weight = 100 - environmental_weight - social_weight
        st.caption(f"E/S/G weights: {environmental_weight}% / {social_weight}% / {governance_weight}%")
        allow_short = st.checkbox("Allow short positions", value=False)
        short_lower_bound = st.slider("Short lower bound", -0.50, 0.0, DEFAULT_SHORT_LOWER_BOUND, 0.01, disabled=not allow_short)
        no_max_weight_cap = st.checkbox("No max-weight cap", value=False)
        max_absolute_weight = st.slider("Max absolute weight per stock", 0.01, 0.50, DEFAULT_MAX_ABSOLUTE_WEIGHT, 0.01, disabled=no_max_weight_cap)
        if ff_rf_available:
            st.caption("RF source: Fama-French daily factors aligned to the selected out-of-sample period.")
            annual_risk_free_rate = DEFAULT_ANNUAL_RISK_FREE_RATE
        else:
            annual_risk_free_rate = st.number_input(
                "Annual risk-free rate",
                value=DEFAULT_ANNUAL_RISK_FREE_RATE,
                step=0.005,
                format="%.4f",
            )
            st.caption("RF source: manual input (Fama-French CSV not found)")
        confidence_level = st.slider("VaR / Expected Shortfall confidence level", 0.80, 0.99, DEFAULT_CONFIDENCE_LEVEL, 0.01)
        show_all_holdings = st.checkbox("Show tiny holdings", value=False)
        show_all_weight_changes = st.checkbox("Show tiny weight changes", value=False)
        show_frontier = st.checkbox("Show risk-aversion frontier", value=True)
        show_rolling_volatility = st.checkbox("Show 63-day rolling volatility", value=False)

    esg_score_mode = "whole_universe" if esg_score_mode_label == "Whole-universe" else "industry_relative"
    esg_weights = normalize_esg_weights(environmental_weight, social_weight, governance_weight)
    return {
        "split_date": pd.Timestamp(split_date),
        "esg_enabled": esg_enabled,
        "risk_aversion": risk_aversion,
        "esg_score_mode": esg_score_mode,
        "esg_percentile_threshold": esg_percentile_threshold if esg_enabled and apply_esg_screen else None,
        "portfolio_esg_threshold": portfolio_esg_threshold if esg_enabled and apply_portfolio_threshold else None,
        "require_esg_score": esg_enabled,
        "esg_weights": esg_weights,
        "allow_short": allow_short,
        "short_lower_bound": short_lower_bound,
        "max_absolute_weight": max_absolute_weight,
        "use_max_weight_cap": not no_max_weight_cap,
        "annual_risk_free_rate": annual_risk_free_rate,
        "confidence_level": confidence_level,
        "show_all_holdings": show_all_holdings,
        "show_all_weight_changes": show_all_weight_changes,
        "show_frontier": show_frontier,
        "show_rolling_volatility": show_rolling_volatility,
    }


def render_metric_cards(summary_table):
    esg_row = summary_table.loc[summary_table["portfolio"] == "ESG constrained"]
    if esg_row.empty:
        esg_row = summary_table.loc[summary_table["portfolio"] == "Non-ESG optimized"]
    if esg_row.empty:
        return
    row = esg_row.iloc[0]
    cols = st.columns(5)
    cols[0].metric("In-sample annual return", format_percent(row.get("estimated_annual_return")))
    cols[1].metric("Out-of-sample annual return", format_percent(row.get("realized_annual_return")))
    cols[2].metric("Out-of-sample Sharpe", format_number(row.get("realized_sharpe"), 2))
    cols[3].metric("Daily VaR", format_percent(row.get("daily_value_at_risk")))
    cols[4].metric("Max drawdown", format_percent(row.get("max_drawdown")))


def make_weight_chart(holdings):
    if holdings.empty:
        return None
    top = holdings.assign(abs_weight=holdings["weight"].abs()).sort_values("abs_weight", ascending=False).head(20)
    portfolio_label = top["portfolio"].iloc[0]
    color_map = {
        "Non-ESG optimized": "#2563eb",
        "ESG constrained": "#16a34a",
        "Equal-weight benchmark": "#9333ea",
    }
    return px.bar(
        top,
        x="ticker",
        y="weight",
        hover_data=["company_name", "sector"],
        title=f"Top Holdings: {portfolio_label}",
        color_discrete_sequence=[color_map.get(portfolio_label, "#2563eb")],
    )


def make_comparison_chart(summary_table):
    plot = summary_table.loc[
        summary_table["portfolio"].isin(["Non-ESG optimized", "ESG constrained", "Equal-weight benchmark"]),
        ["portfolio", "estimated_annual_return", "estimated_annual_volatility", "realized_annual_return", "realized_annual_volatility"],
    ].melt(id_vars="portfolio", var_name="metric", value_name="value")
    plot["metric"] = plot["metric"].map(DISPLAY_NAMES)
    return px.bar(plot, x="metric", y="value", color="portfolio", barmode="group",
                   title="Estimated vs Realized Performance",
                   color_discrete_map={"Non-ESG optimized": "#2563eb", "ESG constrained": "#16a34a", "Equal-weight benchmark": "#9333ea"})


def make_cumulative_return_chart(metric_results):
    frames = []
    for label, result in metric_results.items():
        returns = result.get("realized_returns", pd.Series(dtype="float64"))
        if returns.empty:
            continue
        growth = (1 + returns).cumprod()
        frames.append(pd.DataFrame({"date": growth.index, "growth_of_dollar": growth.values, "portfolio": label}))
    if not frames:
        return None
    fig = px.line(pd.concat(frames, ignore_index=True), x="date", y="growth_of_dollar", color="portfolio",
                   title="Cumulative Out-of-Sample Return: ESG vs Non-ESG",
                   color_discrete_map={"Non-ESG optimized": "#2563eb", "ESG constrained": "#16a34a", "Equal-weight benchmark": "#9333ea"})
    fig.update_yaxes(title_text="Growth of $1", tickprefix="$", tickformat=".2f")
    fig.update_xaxes(title_text="Date")
    return fig


def make_drawdown_chart(metric_results):
    frames = []
    for label, result in metric_results.items():
        drawdown = result.get("drawdown", pd.Series(dtype="float64"))
        if drawdown.empty:
            continue
        frames.append(pd.DataFrame({"date": drawdown.index, "drawdown": drawdown.values, "portfolio": label}))
    if not frames:
        return None
    fig = px.line(pd.concat(frames, ignore_index=True), x="date", y="drawdown", color="portfolio",
                   title="Drawdown Over Time: Peak-to-Trough Decline",
                   color_discrete_map={"Non-ESG optimized": "#2563eb", "ESG constrained": "#16a34a", "Equal-weight benchmark": "#9333ea"})
    fig.update_yaxes(title_text="Drawdown", tickformat=".1%")
    fig.update_xaxes(title_text="Date")
    return fig


def make_rolling_volatility_chart(metric_results, window=63):
    frames = []
    for label, result in metric_results.items():
        returns = result.get("realized_returns", pd.Series(dtype="float64"))
        if returns.shape[0] < window:
            continue
        rolling = returns.rolling(window).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        frames.append(pd.DataFrame({"date": rolling.index, "rolling_volatility": rolling.values, "portfolio": label}))
    if not frames:
        return None
    return px.line(pd.concat(frames, ignore_index=True), x="date", y="rolling_volatility", color="portfolio", title="63-day rolling annualized volatility")


def render_warnings(project_master, aligned_master, esg_enabled, esg_score_mode, results, excluded_from_estimation, in_rows, out_rows):
    # Critical errors stay visible
    for label, result in results.items():
        if not result["success"]:
            msg = result["message"]
            if "too low for weights to sum to 1" in msg:
                st.error(f"{label}: The max weight cap is too restrictive for the number of available stocks. Try increasing the cap or reducing the ESG threshold.")
            elif "higher than every selected asset" in msg:
                st.error(f"{label}: The ESG threshold is higher than every available stock's score. Try lowering the threshold or the percentile screen.")
            elif "empty after" in msg:
                st.error(f"{label}: No stocks remain after applying constraints. Try relaxing the ESG screen or threshold.")
            else:
                st.error(f"{label}: {msg}")

    # Collect non-critical notes into a single collapsed expander
    note_items = []
    base_excluded = project_master.loc[
        project_master["inclusion_status"] == "excluded",
        ["asset_id", "ticker", "company_name", "return_column", "exclusion_reason"],
    ]
    if in_rows < MIN_PERIOD_OBSERVATIONS or out_rows < MIN_PERIOD_OBSERVATIONS:
        note_items.append(f"Selected split has {in_rows} in-sample rows and {out_rows} out-of-sample rows.")
    if not base_excluded.empty:
        note_items.append(f"{len(base_excluded)} stocks are excluded because of missing return data.")
    if not excluded_from_estimation.empty:
        note_items.append(f"{len(excluded_from_estimation)} stocks are excluded because they have too few in-sample observations.")
    for label, result in results.items():
        if result["success"] and not result["excluded_assets"].empty:
            note_items.append(f"{label} excludes {len(result['excluded_assets'])} stocks under the current settings.")

    if note_items:
        with st.expander(f"Data notes ({len(note_items)})"):
            for msg in note_items:
                st.write(f"- {msg}")
            if not base_excluded.empty:
                with st.expander("Return-data exclusions"):
                    display_table(base_excluded)
            if not excluded_from_estimation.empty:
                with st.expander("Estimation exclusions"):
                    display_table(excluded_from_estimation)


def render_cost_section(comparison_table, weight_change_table):
    st.subheader("Cost of Sustainable Investing")
    st.caption("The cost of ESG is the difference in each metric when the sustainability constraint is imposed. A positive value means the ESG portfolio is higher; whether that is good or bad depends on the metric.")
    if "ESG minus Non-ESG" not in comparison_table["portfolio"].values:
        st.warning("A fair cost comparison needs both optimized portfolios to succeed.")
        return
    diff = comparison_table.loc[comparison_table["portfolio"] == "ESG minus Non-ESG"].iloc[0]

    cols = st.columns(4)
    cols[0].metric("Realized return change", format_percent(diff.get("realized_annual_return")))
    cols[1].metric("Realized Sharpe change", format_number(diff.get("realized_sharpe"), 3))
    cols[2].metric("VaR change", format_percent(diff.get("daily_value_at_risk")))
    esg_diff_display = diff.get("portfolio_esg_score", 0) * 9.0 / 100.0 if pd.notna(diff.get("portfolio_esg_score")) else None
    cols[3].metric("ESG score change (1-10)", format_number(esg_diff_display, 2))

    cost_items = {
        "Realized Return": diff.get("realized_annual_return", 0),
        "Realized Volatility": diff.get("realized_annual_volatility", 0),
        "Realized Sharpe": diff.get("realized_sharpe", 0),
        "VaR (daily)": diff.get("daily_value_at_risk", 0),
        "Expected Shortfall": diff.get("daily_expected_shortfall", 0),
        "Max Drawdown": diff.get("max_drawdown", 0),
        "ESG Score (1-10)": diff.get("portfolio_esg_score", 0) * 9.0 / 100.0 if pd.notna(diff.get("portfolio_esg_score")) else 0,
    }
    valid_items = {k: v for k, v in cost_items.items() if pd.notna(v)}
    if valid_items:
        cost_df = pd.DataFrame({"metric": list(valid_items.keys()), "difference": list(valid_items.values())})
        cost_df["color"] = cost_df["difference"].apply(lambda v: "Positive (ESG higher)" if v >= 0 else "Negative (ESG lower)")
        fig = px.bar(cost_df, x="difference", y="metric", orientation="h", color="color",
                     color_discrete_map={"Positive (ESG higher)": "#16a34a", "Negative (ESG lower)": "#dc2626"},
                     title="Cost of ESG: Metric Differences (ESG minus Non-ESG)")
        fig.update_layout(showlegend=True, yaxis_title="", xaxis_title="Difference")
        st.plotly_chart(fig, use_container_width=True)

    cost_table = pd.DataFrame([
        {"tradeoff": "Realized return difference", "value": diff.get("realized_annual_return"), "interpretation": "+ means ESG earns more"},
        {"tradeoff": "Realized volatility difference", "value": diff.get("realized_annual_volatility"), "interpretation": "+ means ESG is riskier"},
        {"tradeoff": "Realized Sharpe difference", "value": diff.get("realized_sharpe"), "interpretation": "+ means ESG has better risk-adjusted return"},
        {"tradeoff": "VaR difference", "value": diff.get("daily_value_at_risk"), "interpretation": "+ means ESG has higher tail loss"},
        {"tradeoff": "Expected Shortfall difference", "value": diff.get("daily_expected_shortfall"), "interpretation": "+ means ESG has worse tail loss"},
        {"tradeoff": "Max drawdown difference", "value": diff.get("max_drawdown"), "interpretation": "+ means ESG has deeper drawdown"},
        {"tradeoff": "ESG score improvement (1-10)", "value": diff.get("portfolio_esg_score", 0) * 9.0 / 100.0 if pd.notna(diff.get("portfolio_esg_score")) else None, "interpretation": "+ means ESG scores higher"},
    ])
    st.caption("Whether the ESG constraint helps or hurts out-of-sample depends on which stocks are selected, the evaluation period, and parameter settings. Outperformance in one period does not imply a persistent ESG advantage — use Brinson attribution and sector views to understand the drivers.")
    with st.expander("Full cost-of-ESG table"):
        st.dataframe(cost_table.style.format({"value": "{:.4f}"}, na_rep="N/A"), use_container_width=True)


def render_data_assumptions(data, split_date, in_rows, out_rows, esg_weights):
    with st.expander("Data assumptions and source notes"):
        st.write(
            "- The app uses local CSV files from `data/` only.\n"
            "- Company metadata and ESG component scores come from `company_master.csv`.\n"
            "- Return data come from local daily return matrices. If `returns_daily.csv` is available, the app uses it for the user-selected split.\n"
            "- The available files include WRDS-related source or audit files, but this app does not connect to WRDS live.\n"
            "- Expected returns and covariance are estimated from dates up to and including the selected split.\n"
            "- Out-of-sample results use dates after the selected split.\n"
            "- ESG scoring is a project design assumption. If the original ESG provider is known, document it in the project notes rather than guessing.\n"
            "- Annualization uses 252 trading days."
        )
        st.write(f"Selected split date: {split_date.date()}. In-sample rows: {in_rows}. Out-of-sample rows: {out_rows}.")
        st.write(
            "Normalized ESG weights: "
            f"E {esg_weights['environmental']:.1%}, S {esg_weights['social']:.1%}, G {esg_weights['governance']:.1%}."
        )
        st.write(f"Dynamic split source: {'returns_daily.csv' if data['uses_dynamic_daily_file'] else 'canonical fixed in-sample/out-of-sample files'}.")


def render_explanation_section():
    with st.expander("Methodology Notes"):
        st.write("**Objective:** Maximize portfolio utility = expected return - (lambda / 2) x portfolio variance.")
        st.code(
            "Utility = w' mu - (lambda / 2) * w' Sigma w\n"
            "Budget: sum(w) = 1\n"
            "Long-only: w_i >= 0\n"
            "Max holding: w_i <= w_max\n"
            "ESG: w' * esg_scores >= threshold (optional)",
            language="text",
        )
        st.write("**Risk aversion (lambda):**")
        st.markdown(
            "- **0 - 1:** Aggressive — prioritizes expected return\n"
            "- **1 - 3:** Moderate — balanced return-risk tradeoff\n"
            "- **3 - 10:** Conservative — risk penalty dominates\n"
            "- **10+:** Very conservative — highly diversified portfolio"
        )
        st.write("**ESG scoring:** Industry-relative percentile scores rank companies within their GICS industry group (~60 groups). This avoids rewarding sectors that naturally score well on ESG.")
        st.write("**Risk metrics:** VaR and Expected Shortfall are historical (positive loss convention). Sharpe ratio uses Fama-French daily risk-free rate when available.")
        st.write("**Attribution:** Simple weight-difference x realized-return. Not a full Brinson decomposition.")
        st.write("**Out-of-sample return:** Geometric annualization: (1 + cumulative)^(252/n) - 1.")
        st.write("*This is an educational tool, not investment advice.*")


def main():
    st.title("ESG Portfolio Optimizer")
    st.write("Compare non-ESG and ESG-constrained portfolios with user-selected in-sample and out-of-sample periods.")

    data, loading_errors = load_required_data()
    if loading_errors:
        for error in loading_errors:
            st.error(error)
        st.stop()

    validation_errors = validate_loaded_data(data)
    if validation_errors:
        for error in validation_errors:
            st.error(error)
        st.stop()

    date_min, date_max, default_split = get_split_defaults(data)
    ff_rf_data, ff_rf_available = load_fama_french_rf()
    controls = render_controls(date_min, date_max, default_split, data["uses_dynamic_daily_file"], ff_rf_available)
    returns_in_sample, returns_out_sample, in_date_col, out_date_col = split_return_data(data, controls["split_date"])

    in_rows = int(returns_in_sample.shape[0])
    out_rows = int(returns_out_sample.shape[0])
    if in_rows < 2 or out_rows < 1:
        st.error("The selected split leaves too few rows to estimate and evaluate portfolios.")
        st.stop()

    try:
        project_data = build_project_data(data["company_master"], returns_in_sample, returns_out_sample, in_date_col, out_date_col)
    except Exception as error:
        st.error(str(error))
        st.stop()

    # Align Fama-French daily RF to selected out-of-sample dates
    daily_rf_series = None
    if ff_rf_available and ff_rf_data is not None:
        oos_dates = project_data["aligned_out_of_sample_returns"][project_data["out_of_sample_date_column"]]
        ff_annual_rf, daily_rf_series = get_fama_french_annual_rf(ff_rf_data, oos_dates)
        controls["annual_risk_free_rate"] = ff_annual_rf

    project_master = add_esg_scores(project_data["project_master"], controls["esg_weights"])
    aligned_master = add_esg_scores(project_data["aligned_project_master"], controls["esg_weights"])
    esg_score_column = resolve_esg_score_column(controls["esg_score_mode"])

    brk_assets = project_master.loc[
        project_master["asset_id"].isin(["BRK_83443", "BRK_17778"]) | project_master["ticker"].isin(["BRKR"]),
        ["asset_id", "ticker", "company_name", "return_column"],
    ]
    if brk_assets["return_column"].nunique(dropna=True) < 3:
        st.warning("BRK_83443, BRK_17778, and BRKR should map to three distinct return columns. Review before presenting.")

    common_kwargs = {
        "risk_aversion": controls["risk_aversion"],
        "allow_short": controls["allow_short"],
        "short_lower_bound": controls["short_lower_bound"],
        "max_absolute_weight": controls["max_absolute_weight"],
        "use_max_weight_cap": controls["use_max_weight_cap"],
        "esg_score_mode": controls["esg_score_mode"],
    }
    non_esg_result = optimize_mean_variance_portfolio(
        aligned_master,
        project_data["annualized_expected_returns"],
        project_data["annualized_covariance_matrix"],
        **common_kwargs,
    )
    esg_result = optimize_mean_variance_portfolio(
        aligned_master,
        project_data["annualized_expected_returns"],
        project_data["annualized_covariance_matrix"],
        esg_percentile_threshold=controls["esg_percentile_threshold"],
        portfolio_esg_threshold=controls["portfolio_esg_threshold"],
        require_esg_score=controls["require_esg_score"],
        **common_kwargs,
    )
    benchmark_result = make_equal_weight_result(non_esg_result["selected_assets"], common_kwargs)
    results = {
        "Non-ESG optimized": non_esg_result,
        "ESG constrained": esg_result,
        "Equal-weight benchmark": benchmark_result,
    }

    metric_results = {
        label: calculate_portfolio_metrics(
            result,
            project_data["daily_expected_returns"],
            project_data["annualized_expected_returns"],
            project_data["daily_covariance_matrix"],
            project_data["annualized_covariance_matrix"],
            project_data["aligned_out_of_sample_returns"],
            project_data["out_of_sample_date_column"],
            controls["confidence_level"],
            controls["annual_risk_free_rate"],
            esg_score_column,
            daily_rf_series=daily_rf_series,
        )
        for label, result in results.items()
    }

    render_warnings(
        project_master,
        aligned_master,
        controls["esg_enabled"],
        controls["esg_score_mode"],
        results,
        project_data["excluded_from_estimation"],
        in_rows,
        out_rows,
    )

    summary_table = build_summary_table(metric_results)
    comparison_table = build_comparison_table(summary_table)

    st.subheader("Summary")
    st.caption("In-sample metrics are estimates from the selected estimation period. Out-of-sample metrics are realized after the split.")
    render_metric_cards(summary_table)
    summary_display = summary_table.copy()
    if "portfolio_esg_score" in summary_display.columns:
        summary_display["portfolio_esg_score"] = summary_display["portfolio_esg_score"].apply(esg_to_display)
    display_table(
        summary_display,
        [
            "portfolio",
            "estimated_annual_return",
            "estimated_annual_volatility",
            "estimated_sharpe",
            "realized_annual_return",
            "realized_annual_volatility",
            "realized_sharpe",
            "portfolio_esg_score",
            "daily_value_at_risk",
            "daily_expected_shortfall",
            "max_drawdown",
            "out_of_sample_observations",
        ],
        percent_columns=[
            "estimated_annual_return",
            "estimated_annual_volatility",
            "realized_annual_return",
            "realized_annual_volatility",
            "daily_value_at_risk",
            "daily_expected_shortfall",
            "max_drawdown",
        ],
        number_columns=["estimated_sharpe", "realized_sharpe", "portfolio_esg_score"],
    )

    st.subheader("ESG vs Non-ESG Comparison")
    comparison_display = comparison_table.copy()
    if "portfolio_esg_score" in comparison_display.columns:
        comparison_display["portfolio_esg_score"] = comparison_display["portfolio_esg_score"].apply(esg_to_display)
    display_table(
        comparison_display,
        [
            "portfolio",
            "estimated_annual_return",
            "estimated_annual_volatility",
            "estimated_sharpe",
            "realized_annual_return",
            "realized_annual_volatility",
            "realized_sharpe",
            "portfolio_esg_score",
            "daily_value_at_risk",
            "daily_expected_shortfall",
            "max_drawdown",
        ],
        percent_columns=[
            "estimated_annual_return",
            "estimated_annual_volatility",
            "realized_annual_return",
            "realized_annual_volatility",
            "daily_value_at_risk",
            "daily_expected_shortfall",
            "max_drawdown",
        ],
        number_columns=["estimated_sharpe", "realized_sharpe", "portfolio_esg_score"],
    )

    weight_change_table = build_weight_change_table(non_esg_result, esg_result, aligned_master)
    render_cost_section(comparison_table, weight_change_table)

    holdings = build_holdings_table(results, aligned_master)
    visible_holdings = holdings if controls["show_all_holdings"] else holdings.loc[holdings["weight"].abs() >= HOLDING_DISPLAY_THRESHOLD]

    chart_cols = st.columns(2)
    non_esg_visible_holdings = visible_holdings.loc[visible_holdings["portfolio"] == "Non-ESG optimized"]
    esg_visible_holdings = visible_holdings.loc[visible_holdings["portfolio"] == "ESG constrained"]

    non_esg_chart = make_weight_chart(non_esg_visible_holdings)
    if non_esg_chart is not None:
        chart_cols[0].plotly_chart(non_esg_chart, use_container_width=True)

    esg_chart = make_weight_chart(esg_visible_holdings)
    if esg_chart is not None:
        chart_cols[1].plotly_chart(esg_chart, use_container_width=True)

    comparison_chart = make_comparison_chart(summary_table)
    st.plotly_chart(comparison_chart, use_container_width=True)

    st.subheader("Out-of-Sample Performance")
    cumulative_chart = make_cumulative_return_chart(metric_results)
    if cumulative_chart is not None:
        st.plotly_chart(cumulative_chart, use_container_width=True)
        st.caption("Growth of $1 invested in each portfolio at the start of the out-of-sample period. The optimizer never saw this data during estimation.")
        total_nan_fills = sum(mr.get("realized", {}).get("dropped_out_of_sample_rows", 0) for mr in metric_results.values())
        if total_nan_fills > 0:
            st.caption(f"Note: {total_nan_fills} missing daily returns (from acquired/delisted stocks) were filled with 0% (cash assumption). This is a data-handling choice, not a lecture formula.")
    drawdown_chart = make_drawdown_chart(metric_results)
    if drawdown_chart is not None:
        st.plotly_chart(drawdown_chart, use_container_width=True)
        st.caption("Drawdown = current portfolio value / peak value - 1. Maximum drawdown is the worst peak-to-trough decline.")
    if controls["show_rolling_volatility"]:
        rolling_chart = make_rolling_volatility_chart(metric_results)
        if rolling_chart is not None:
            st.plotly_chart(rolling_chart, use_container_width=True)

    if controls["show_frontier"]:
        st.subheader("Constrained Risk-Aversion Frontier")
        frontier = build_frontier_table(
            aligned_master,
            project_data["annualized_expected_returns"],
            project_data["annualized_covariance_matrix"],
            controls,
            controls["esg_enabled"],
        )
        if frontier.empty:
            st.warning("Frontier points could not be calculated for the selected constraints.")
        else:
            fig = px.line(
                frontier,
                x="annualized_volatility",
                y="annualized_expected_return",
                color="portfolio",
                markers=True,
                hover_data=["risk_aversion"],
                title="Constrained risk-aversion frontier",
                labels={
                    "annualized_volatility": "Annualized Volatility",
                    "annualized_expected_return": "Annualized Expected Return",
                    "risk_aversion": "Risk Aversion λ",
                    "portfolio": "Portfolio",
                },
            )
            st.plotly_chart(fig, use_container_width=True)

    # ── Risk Analysis ──
    st.subheader("Risk Analysis")
    st.caption("VaR = loss exceeded on ~5% of days. Expected Shortfall = average loss on the worst ~5% of days. Both are positive numbers (higher = worse). Max drawdown = worst peak-to-trough decline.")
    risk_cols = st.columns(3)
    for i, (label, mr) in enumerate(metric_results.items()):
        if not mr["success"]:
            continue
        col_idx = i % 3
        with risk_cols[col_idx]:
            st.write(f"**{label}**")
            st.metric("Daily VaR", format_percent(mr["realized"].get("daily_value_at_risk")))
            st.metric("Daily Expected Shortfall", format_percent(mr["realized"].get("daily_expected_shortfall")))
            st.metric("Max Drawdown", format_percent(mr["realized"].get("max_drawdown")))

    # ── Sector Allocation ──
    st.subheader("Sector Allocation")
    st.caption("How the optimizer distributes capital across GICS sectors. Industry-relative ESG scoring mitigates sector bias, but the constraint can still shift allocation.")
    if non_esg_result["success"] and esg_result["success"]:
        sector_comp = build_sector_comparison(non_esg_result, esg_result, aligned_master)
        sector_disp = sector_comp.rename(columns={"non_esg_weight": "Non-ESG Weight", "esg_weight": "ESG Weight", "difference": "Difference"})
        st.dataframe(sector_disp.style.format("{:.4f}"), use_container_width=True)

        sector_melted = sector_comp.reset_index().melt(id_vars="sector", value_vars=["non_esg_weight", "esg_weight"],
                                                        var_name="portfolio", value_name="weight")
        sector_melted["portfolio"] = sector_melted["portfolio"].map({"non_esg_weight": "Non-ESG", "esg_weight": "ESG-Constrained"})
        fig = px.bar(sector_melted, x="sector", y="weight", color="portfolio", barmode="group",
                     title="Sector Allocation: ESG vs Non-ESG",
                     color_discrete_map={"Non-ESG": "#2563eb", "ESG-Constrained": "#16a34a"})
        fig.update_yaxes(title_text="Portfolio Weight", tickformat=".0%")
        fig.update_xaxes(title_text="")
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("Sector comparison needs both portfolios to succeed.")

    # ── Industry View ──
    with st.expander("Industry-Level Allocation"):
        st.caption("Industry-relative ESG scoring uses ~60 GICS industry groups (industry_code) as peer groups. This view shows the top industry allocations and their average ESG scores.")
        if esg_result["success"]:
            esg_ind = build_industry_view(esg_result, aligned_master)
            esg_ind["avg_esg"] = esg_ind["avg_esg"].apply(esg_to_display)
            st.write("**ESG Portfolio — Top 15 Industry Groups**")
            st.dataframe(esg_ind.head(15).rename(columns=DISPLAY_NAMES).style.format({"Total Weight": "{:.4f}", "Avg ESG (1-10)": "{:.1f}"}), use_container_width=True)
        if non_esg_result["success"]:
            non_esg_ind = build_industry_view(non_esg_result, aligned_master)
            non_esg_ind["avg_esg"] = non_esg_ind["avg_esg"].apply(esg_to_display)
            st.write("**Non-ESG Portfolio — Top 15 Industry Groups**")
            st.dataframe(non_esg_ind.head(15).rename(columns=DISPLAY_NAMES).style.format({"Total Weight": "{:.4f}", "Avg ESG (1-10)": "{:.1f}"}), use_container_width=True)

    # ── Descriptive Statistics ──
    with st.expander("Descriptive Statistics"):
        st.caption("Distribution of daily realized out-of-sample returns. Negative skewness means larger left-tail losses. Kurtosis above 3 indicates heavier tails than a normal distribution.")
        desc_stats = build_descriptive_stats(metric_results)
        if not desc_stats.empty:
            desc_display = desc_stats.rename(columns=DISPLAY_NAMES)
            fmt = {}
            for col in desc_display.columns:
                if col in ("Mean Daily Return", "Daily Std Dev", "Median"):
                    fmt[col] = "{:.6f}"
                elif col in ("Skewness", "Kurtosis"):
                    fmt[col] = "{:.3f}"
                elif col in ("Minimum", "5th Percentile", "95th Percentile", "Maximum"):
                    fmt[col] = "{:.4f}"
            st.dataframe(desc_display.style.format(fmt), use_container_width=True)
        else:
            st.write("No realized returns available for descriptive statistics.")

    # ── Portfolio Holdings ──
    st.subheader("Portfolio Holdings")
    st.caption(
        f"Each table below belongs to one portfolio only, so weights should sum to approximately 100% within that table. "
        f"Holdings below {HOLDING_DISPLAY_THRESHOLD:.4%} are hidden by default."
    )
    holdings_display = visible_holdings.copy()
    if "esg_score_industry_relative" in holdings_display.columns:
        holdings_display["esg_score_industry_relative"] = holdings_display["esg_score_industry_relative"].apply(esg_to_display)
    holdings_cols = ["ticker", "company_name", "sector", "weight", "esg_score_industry_relative"]
    non_esg_h = holdings_display.loc[holdings_display["portfolio"] == "Non-ESG optimized"]
    esg_h = holdings_display.loc[holdings_display["portfolio"] == "ESG constrained"]

    holding_cols = st.columns(2)
    with holding_cols[0]:
        st.write("**Non-ESG portfolio weights**")
        if non_esg_h.empty:
            st.write("Non-ESG optimization did not succeed.")
        else:
            st.caption(f"Visible weight total: {non_esg_h['weight'].sum():.2%}")
            display_table(non_esg_h.head(20), holdings_cols, percent_columns=["weight"], number_columns=["esg_score_industry_relative"])
            if len(non_esg_h) > 20:
                with st.expander(f"Show all {len(non_esg_h)} non-ESG holdings"):
                    display_table(non_esg_h, holdings_cols, percent_columns=["weight"], number_columns=["esg_score_industry_relative"])

    with holding_cols[1]:
        st.write("**ESG-constrained portfolio weights**")
        if esg_h.empty:
            st.write("ESG optimization did not succeed.")
        else:
            st.caption(f"Visible weight total: {esg_h['weight'].sum():.2%}")
            display_table(esg_h.head(20), holdings_cols, percent_columns=["weight"], number_columns=["esg_score_industry_relative"])
            if len(esg_h) > 20:
                with st.expander(f"Show all {len(esg_h)} ESG holdings"):
                    display_table(esg_h, holdings_cols, percent_columns=["weight"], number_columns=["esg_score_industry_relative"])

    st.write("**Weight changes: ESG minus Non-ESG**")
    visible_changes = weight_change_table if controls["show_all_weight_changes"] else weight_change_table.loc[weight_change_table["weight_change"].abs() >= WEIGHT_CHANGE_DISPLAY_THRESHOLD]
    display_table(
        visible_changes,
        ["ticker", "company_name", "sector", "non_esg_weight", "esg_weight", "weight_change"],
        percent_columns=["non_esg_weight", "esg_weight", "weight_change"],
    )

    # ── Performance Attribution: Brinson Decomposition ──
    st.subheader("Performance Attribution: Brinson Decomposition")
    st.caption(
        "Benchmark = equal-weight portfolio across all aligned assets. "
        "Single-period arithmetic Brinson decomposition over the full out-of-sample period. "
        "Full multi-period Brinson linking is not implemented."
    )

    aligned_columns = project_data["aligned_return_columns"]
    esg_brinson = brinson_attribution(esg_result, aligned_columns, project_data["aligned_out_of_sample_returns"], aligned_master)
    non_esg_brinson = brinson_attribution(non_esg_result, aligned_columns, project_data["aligned_out_of_sample_returns"], aligned_master)

    if esg_brinson.empty and non_esg_brinson.empty:
        st.warning("Brinson attribution requires at least one successful portfolio optimization.")
    else:
        brinson_display_cols = ["allocation", "selection", "interaction", "total"]
        brinson_pct_cols = ["w_P", "w_B", "r_P", "r_B", "allocation", "selection", "interaction", "total"]

        tab_esg_attr, tab_non_esg_attr, tab_comparison = st.tabs([
            "ESG vs Benchmark", "Non-ESG vs Benchmark", "ESG minus Non-ESG"
        ])
        with tab_esg_attr:
            if esg_brinson.empty:
                st.write("ESG optimization did not succeed.")
            else:
                st.write("**ESG-Constrained portfolio vs Equal-Weight Benchmark**")
                display_table(esg_brinson.reset_index(), ["sector"] + list(esg_brinson.columns), percent_columns=brinson_pct_cols)
                esg_active = esg_brinson["total"].sum()
                st.caption(f"Active return (sum of sector totals): {esg_active:.4%}")
        with tab_non_esg_attr:
            if non_esg_brinson.empty:
                st.write("Non-ESG optimization did not succeed.")
            else:
                st.write("**Non-ESG Optimized portfolio vs Equal-Weight Benchmark**")
                display_table(non_esg_brinson.reset_index(), ["sector"] + list(non_esg_brinson.columns), percent_columns=brinson_pct_cols)
                non_esg_active = non_esg_brinson["total"].sum()
                st.caption(f"Active return (sum of sector totals): {non_esg_active:.4%}")
        with tab_comparison:
            if not esg_brinson.empty and not non_esg_brinson.empty:
                all_sectors = sorted(set(esg_brinson.index) | set(non_esg_brinson.index))
                comparison = pd.DataFrame(index=all_sectors)
                comparison.index.name = "sector"
                for col in brinson_display_cols:
                    esg_vals = esg_brinson[col].reindex(all_sectors).fillna(0.0)
                    non_esg_vals = non_esg_brinson[col].reindex(all_sectors).fillna(0.0)
                    comparison[f"esg_{col}"] = esg_vals
                    comparison[f"non_esg_{col}"] = non_esg_vals
                    comparison[f"diff_{col}"] = esg_vals - non_esg_vals
                comparison = comparison.sort_values("diff_total", key=lambda s: s.abs(), ascending=False)
                st.write("**ESG minus Non-ESG Brinson effects**")
                diff_cols = [f"diff_{c}" for c in brinson_display_cols]
                diff_display = comparison[diff_cols].copy()
                diff_display.columns = ["Allocation", "Selection", "Interaction", "Total"]
                display_table(diff_display.reset_index(), ["sector", "Allocation", "Selection", "Interaction", "Total"],
                              percent_columns=["Allocation", "Selection", "Interaction", "Total"])
                st.caption(
                    f"Total difference in active return: {comparison['diff_total'].sum():.4%} "
                    "(= ESG active return minus Non-ESG active return)"
                )
            else:
                st.write("Both portfolios must succeed for the comparison view.")

        best_brinson = esg_brinson if not esg_brinson.empty else non_esg_brinson
        if not best_brinson.empty:
            chart_data = best_brinson[brinson_display_cols].reset_index()
            chart_melted = chart_data.melt(id_vars="sector", value_vars=["allocation", "selection", "interaction"],
                                           var_name="effect", value_name="value")
            fig = px.bar(
                chart_melted, x="value", y="sector", color="effect", orientation="h",
                title="Brinson Attribution by Sector (ESG vs Equal-Weight Benchmark)" if not esg_brinson.empty else "Brinson Attribution by Sector (Non-ESG vs Equal-Weight Benchmark)",
                barmode="group",
                color_discrete_map={"allocation": "#2563eb", "selection": "#16a34a", "interaction": "#f59e0b"},
                labels={"value": "Effect on Return", "sector": "Sector", "effect": "Brinson Effect"},
            )
            fig.update_layout(yaxis_title="", xaxis_title="Contribution to Active Return")
            st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "**Formulas:** Allocation = Δw × r_B, Selection = w_B × Δr, Interaction = Δw × Δr. "
            "Δw = portfolio sector weight minus benchmark sector weight. "
            "Δr = portfolio sector return minus benchmark sector return. "
            "This is a single-period decomposition; multi-period linking is not implemented."
        )

    # ── Strengths and Weaknesses ──
    with st.expander("Strengths and Weaknesses"):
        sw_cols = st.columns(2)
        with sw_cols[0]:
            st.write("**Strengths**")
            st.markdown(
                "1. Clear connection to course MVO methodology\n"
                "2. Transparent ESG vs non-ESG comparison\n"
                "3. Industry-relative ESG scoring avoids sector bias\n"
                "4. In-sample / out-of-sample design prevents look-ahead bias\n"
                "5. Fama-French daily RF for accurate Sharpe ratios\n"
                "6. Interactive sensitivity analysis\n"
                "7. Tail-risk metrics: VaR, ES, maximum drawdown\n"
                "8. Brinson attribution decomposes allocation, selection, and interaction effects"
            )
        with sw_cols[1]:
            st.write("**Weaknesses**")
            st.markdown(
                "1. Mean returns estimated from noisy historical averages\n"
                "2. Covariance matrix is backward-looking, may not reflect future conditions\n"
                "3. Static ESG scores — no time variation or reassessment\n"
                "4. ESG scores depend on vendor methodology (LSEG/Refinitiv)\n"
                "5. Single-period optimization, no rebalancing\n"
                "6. No transaction costs or turnover constraint\n"
                "7. Industry-relative scoring depends on GICS classification quality\n"
                "8. Brinson attribution is single-period arithmetic; multi-period linking not implemented\n"
                "9. Results sensitive to λ, τ, max weight cap, and E/S/G weights\n"
                "10. 3 acquired stocks (SPLK, PXD, MRO) have missing post-exit returns filled with 0%"
            )

    # ── Excluded stocks and universe (collapsed) ──
    with st.expander("Excluded Stocks"):
        excluded_tables = []
        for label, result in results.items():
            if not result["excluded_assets"].empty:
                excluded_tables.append(result["excluded_assets"].assign(portfolio=label))
        if excluded_tables:
            display_table(pd.concat(excluded_tables, ignore_index=True))
        else:
            st.write("No optimizer-level exclusions for the selected settings.")

    with st.expander("Available Stock Universe"):
        current_result = esg_result if controls["esg_enabled"] else non_esg_result
        available_universe = build_available_universe_table(project_master, current_result)
        display_table(available_universe)

    render_data_assumptions(data, controls["split_date"], in_rows, out_rows, controls["esg_weights"])
    render_explanation_section()


if __name__ == "__main__":
    main()
