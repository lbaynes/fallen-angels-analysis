"""
panel_regressions.py — DiD and cross-sectional regression analysis.

Specifications:
    1. Baseline DiD: ret_eom ~ post × fallen_angel + controls + issuer/month FE
    2. Cross-sectional: interaction with constraint proxies + issuer/month FE
    3. Placebo: within-HY downgrades (BB bucket -> B bucket)

Output: regression tables as CSV (for LaTeX conversion)
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

import pandas as pd
import numpy as np
from typing import Dict, List
import warnings
warnings.filterwarnings("ignore")

from config import ANALYSIS_DIR, TABLES_DIR


def _first_existing(df: pd.DataFrame, candidates: List[str]) -> str:
    """Return first existing column name from candidates, else empty string."""
    for c in candidates:
        if c in df.columns:
            return c
    return ""


def _prepare_common_fields(df: pd.DataFrame) -> pd.DataFrame:
    """Create common FE/cluster fields used across regressions."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["month_id"] = out["date"].dt.to_period("M").astype(str)

    issuer_col = _first_existing(out, ["company_symbol", "issuer_id", "issuer_cusip"])
    if issuer_col:
        out["issuer_fe"] = out[issuer_col].astype(str)
    else:
        out["issuer_fe"] = out["cusip"].astype(str).str[:6]

    sector_col = _first_existing(out, ["sic", "sic_code", "naics", "industry"])
    if sector_col:
        out["sector_fe"] = out[sector_col].astype(str)

    return out


def _fit_ols_clustered(df: pd.DataFrame, formula: str, cluster_cols: List[str]):
    """Fit OLS with one- or two-way clustered standard errors."""
    import statsmodels.formula.api as smf

    # Statsmodels/patsy can choke on pandas nullable dtypes with pd.NA.
    # Replace pd.NA with np.nan and coerce nullable numeric dtypes to float.
    df_model = df.copy().replace({pd.NA: np.nan})
    for col in df_model.columns:
        if pd.api.types.is_extension_array_dtype(df_model[col].dtype) and pd.api.types.is_numeric_dtype(df_model[col]):
            df_model[col] = pd.to_numeric(df_model[col], errors="coerce").astype(float)

    ols_model = smf.ols(formula, data=df_model, missing="drop")
    kept_rows = ols_model.data.row_labels
    cluster_df = df_model.loc[kept_rows, cluster_cols]
    cluster_codes = {
        c: pd.Categorical(cluster_df[c]).codes.astype(np.int64)
        for c in cluster_cols
    }

    if len(cluster_cols) == 1:
        groups = cluster_codes[cluster_cols[0]]
    else:
        groups = np.column_stack([cluster_codes[c] for c in cluster_cols[:2]])

    return ols_model.fit(
        cov_type="cluster",
        cov_kwds={"groups": groups, "use_correction": True},
    )


def _extract_coef(model, coef_name: str) -> Dict[str, float]:
    """Get coefficient, t-stat, and p-value for a named term."""
    return {
        "coef": float(model.params.get(coef_name, np.nan)),
        "t_stat": float(model.tvalues.get(coef_name, np.nan)),
        "p_value": float(model.pvalues.get(coef_name, np.nan)),
    }


def run_baseline_did(panel: pd.DataFrame) -> dict:
    """
    Baseline difference-in-differences: fallen angels vs controls.
    """
    print("\n--- Baseline DiD Regression ---")

    df = panel[panel["in_event_window"] == 1].copy()
    df = _prepare_common_fields(df)

    df["event_time_unified"] = np.where(
        df["fallen_angel"] == 1, df["event_time"], df["event_time_ctrl"]
    )
    df = df[df["event_time_unified"].notna()]

    df["post"] = (df["event_time_unified"] >= 0).astype(int)
    df["fa_x_post"] = df["fallen_angel"] * df["post"]

    dep_var = "ret_eom"
    df = df[df[dep_var].notna()]

    control_vars = []
    for v in ["log_volume", "tmt", "duration", "coupon"]:
        if v in df.columns and df[v].notna().sum() > 100:
            control_vars.append(v)

    fe_terms = ["C(month_id)", "C(issuer_fe)"]
    if "sector_fe" in df.columns:
        fe_terms.append("C(sector_fe)")

    print(f"  Observations: {len(df):,}")
    print(f"  Fallen angel × post: {(df['fa_x_post'] == 1).sum():,}")
    print(f"  Control × post: {((df['control_downgrade'] == 1) & (df['post'] == 1)).sum():,}")

    try:
        rhs = ["post", "fallen_angel", "fa_x_post"] + control_vars + fe_terms
        formula_fe = f"{dep_var} ~ " + " + ".join(rhs)
        model_fe = _fit_ols_clustered(df, formula_fe, ["issuer_fe", "month_id"])

        print("\n  Baseline DiD (issuer/month FE, two-way clustered):")
        print(f"    fa_x_post coef: {model_fe.params.get('fa_x_post', np.nan):.4f}")
        print(f"    fa_x_post t-stat: {model_fe.tvalues.get('fa_x_post', np.nan):.2f}")
        print(f"    R²: {model_fe.rsquared:.4f}")
        print(f"    N: {model_fe.nobs:.0f}")

        df_restricted = df[(df["event_time_unified"] <= -6) | (df["event_time_unified"] >= 0)].copy()
        model_restricted = None
        if len(df_restricted) > 0:
            model_restricted = _fit_ols_clustered(df_restricted, formula_fe, ["issuer_fe", "month_id"])

        print("\n  Pre-trend-aware DiD (drop [-5, -1]):")
        if model_restricted is not None:
            print(f"    fa_x_post coef: {model_restricted.params.get('fa_x_post', np.nan):.4f}")
            print(f"    fa_x_post t-stat: {model_restricted.tvalues.get('fa_x_post', np.nan):.2f}")
            print(f"    R²: {model_restricted.rsquared:.4f}")
            print(f"    N: {model_restricted.nobs:.0f}")
        else:
            print("    Not estimated (insufficient restricted sample).")

        return {
            "model_fe": model_fe,
            "model_restricted": model_restricted,
            "formula": formula_fe,
            "n_obs": len(df),
            "controls": control_vars,
            "has_sector_fe": "sector_fe" in df.columns,
        }

    except ImportError:
        print("  WARNING: statsmodels not installed. Skipping regressions.")
        return {}


def run_cross_sectional_tests(panel: pd.DataFrame) -> dict:
    """
    Cross-sectional tests among fallen angels.
    """
    print("\n--- Cross-Sectional Tests ---")

    df = panel[(panel["fallen_angel"] == 1) & panel["event_time"].notna()].copy()
    df = _prepare_common_fields(df)
    df["issuer_cusip6"] = df["cusip"].astype(str).str[:6]
    df["post"] = (df["event_time"] >= 0).astype(int)
    df = df[df["ret_eom"].notna()]

    results = {}

    control_vars = []
    for v in ["log_volume", "tmt", "duration", "coupon"]:
        if v in df.columns and df[v].notna().sum() > 100:
            control_vars.append(v)

    fe_terms = ["C(month_id)", "C(issuer_cusip6)"]
    if "sector_fe" in df.columns:
        fe_terms.append("C(sector_fe)")

    try:
        if "index_eligible" in df.columns and df["index_eligible"].nunique() > 1:
            dfi = df.dropna(subset=control_vars).copy() if control_vars else df.copy()
            dfi["post_x_index"] = dfi["post"] * dfi["index_eligible"]
            rhs = ["post", "post_x_index"] + control_vars + fe_terms
            formula = "ret_eom ~ " + " + ".join(rhs)
            model = _fit_ols_clustered(dfi, formula, ["issuer_cusip6", "month_id"])

            print("\n  Index eligibility interaction (issuer CUSIP6/month FE):")
            print(f"    post coef: {model.params.get('post', np.nan):.4f} "
                  f"(t={model.tvalues.get('post', np.nan):.2f})")
            print(f"    post × index_eligible coef: {model.params.get('post_x_index', np.nan):.4f} "
                  f"(t={model.tvalues.get('post_x_index', np.nan):.2f})")
            print(f"    R²: {model.rsquared:.4f}, N: {model.nobs:.0f}")
            results["index_eligible"] = {
                "model": model,
                "formula": formula,
                "n_obs": int(model.nobs),
                "r2": float(model.rsquared),
                "controls": ", ".join(control_vars) if control_vars else "None",
            }

        if "offering_amt" in df.columns:
            subset_cols = ["offering_amt"] + control_vars
            dfs = df.dropna(subset=subset_cols).copy() if subset_cols else df.copy()
            dfs["large_issue"] = (dfs["offering_amt"] >= dfs["offering_amt"].median()).astype(int)
            dfs["post_x_large"] = dfs["post"] * dfs["large_issue"]
            rhs = ["post", "post_x_large"] + control_vars + fe_terms
            formula = "ret_eom ~ " + " + ".join(rhs)
            model = _fit_ols_clustered(dfs, formula, ["issuer_cusip6", "month_id"])

            print("\n  Issue size interaction (issuer CUSIP6/month FE):")
            print(f"    post coef: {model.params.get('post', np.nan):.4f} "
                  f"(t={model.tvalues.get('post', np.nan):.2f})")
            print(f"    post × large_issue coef: {model.params.get('post_x_large', np.nan):.4f} "
                  f"(t={model.tvalues.get('post_x_large', np.nan):.2f})")
            print(f"    R²: {model.rsquared:.4f}, N: {model.nobs:.0f}")
            results["issue_size"] = {
                "model": model,
                "formula": formula,
                "n_obs": int(model.nobs),
                "r2": float(model.rsquared),
                "controls": ", ".join(control_vars) if control_vars else "None",
            }

    except ImportError:
        print("  WARNING: statsmodels not installed.")

    return results


def run_placebo_within_hy(panel: pd.DataFrame) -> dict:
    """
    Placebo design: within-HY downgrades BB bucket -> B bucket.
    """
    print("\n--- Placebo: Within-HY Downgrades (BB -> B) ---")

    df = panel.copy()
    df = _prepare_common_fields(df)
    df = df.sort_values(["cusip", "date"])

    if "rating_class" not in df.columns or "rating_num" not in df.columns:
        print("  Skipping placebo: rating_class/rating_num not available in panel.")
        return {}

    df["prev_rating_class"] = df.groupby("cusip")["rating_class"].shift(1)
    df["prev_rating_num"] = df.groupby("cusip")["rating_num"].shift(1)

    placebo_events = df[
        (df["prev_rating_class"] == "1.HY")
        & (df["rating_class"] == "1.HY")
        & (df["rating_num"] > df["prev_rating_num"])
        & (df["prev_rating_num"].between(11, 13))
        & (df["rating_num"].between(14, 16))
    ][["cusip", "date"]].copy()

    if placebo_events.empty:
        print("  No within-HY BB->B placebo events found.")
        return {}

    placebo_first = placebo_events.groupby("cusip")["date"].min().reset_index()
    placebo_first = placebo_first.rename(columns={"date": "placebo_event_month"})

    dfr = df.merge(placebo_first, on="cusip", how="inner")
    dfr["placebo_event_time"] = (
        (dfr["date"].dt.year - dfr["placebo_event_month"].dt.year) * 12
        + (dfr["date"].dt.month - dfr["placebo_event_month"].dt.month)
    )
    dfr = dfr[dfr["placebo_event_time"].between(-12, 12)].copy()
    dfr = dfr[dfr["ret_eom"].notna()].copy()
    dfr["post"] = (dfr["placebo_event_time"] >= 0).astype(int)

    control_vars = []
    for v in ["log_volume", "tmt", "duration", "coupon"]:
        if v in dfr.columns and dfr[v].notna().sum() > 100:
            control_vars.append(v)

    fe_terms = ["C(month_id)", "C(issuer_fe)"]
    if "sector_fe" in dfr.columns:
        fe_terms.append("C(sector_fe)")

    results = {}

    try:
        if "index_eligible" in dfr.columns and dfr["index_eligible"].nunique() > 1:
            dfi = dfr.dropna(subset=control_vars).copy() if control_vars else dfr.copy()
            dfi["post_x_index"] = dfi["post"] * dfi["index_eligible"]
            rhs = ["post", "post_x_index"] + control_vars + fe_terms
            formula = "ret_eom ~ " + " + ".join(rhs)
            model = _fit_ols_clustered(dfi, formula, ["issuer_fe", "month_id"])
            results["index_eligible"] = {
                "model": model,
                "formula": formula,
                "n_obs": int(model.nobs),
                "r2": float(model.rsquared),
            }

        if "offering_amt" in dfr.columns:
            subset_cols = ["offering_amt"] + control_vars
            dfs = dfr.dropna(subset=subset_cols).copy() if subset_cols else dfr.copy()
            dfs["large_issue"] = (dfs["offering_amt"] >= dfs["offering_amt"].median()).astype(int)
            dfs["post_x_large"] = dfs["post"] * dfs["large_issue"]
            rhs = ["post", "post_x_large"] + control_vars + fe_terms
            formula = "ret_eom ~ " + " + ".join(rhs)
            model = _fit_ols_clustered(dfs, formula, ["issuer_fe", "month_id"])
            results["issue_size"] = {
                "model": model,
                "formula": formula,
                "n_obs": int(model.nobs),
                "r2": float(model.rsquared),
            }

        print(f"  Placebo sample bonds: {dfr['cusip'].nunique():,}")
        print(f"  Placebo sample observations: {len(dfr):,}")

    except ImportError:
        print("  WARNING: statsmodels not installed.")

    return results


def _save_model_tables(did_results: dict, xs_results: dict, placebo_results: dict) -> None:
    """Persist detailed regression output tables for paper-ready reporting."""
    rows_core = []
    rows_diag = []
    rows_full = []

    def add_model(model_name: str, model_obj, key_terms: List[str], fixed_effects: str, clusters: str):
        if model_obj is None:
            return

        rows_diag.append(
            {
                "model": model_name,
                "n_obs": int(model_obj.nobs),
                "r2": float(model_obj.rsquared),
                "adj_r2": float(model_obj.rsquared_adj),
                "fixed_effects": fixed_effects,
                "clusters": clusters,
            }
        )

        for term in key_terms:
            est = _extract_coef(model_obj, term)
            rows_core.append(
                {
                    "model": model_name,
                    "term": term,
                    "coef": est["coef"],
                    "t_stat": est["t_stat"],
                    "p_value": est["p_value"],
                }
            )

        conf = model_obj.conf_int()
        for term in model_obj.params.index:
            rows_full.append(
                {
                    "model": model_name,
                    "term": term,
                    "coef": float(model_obj.params[term]),
                    "std_err": float(model_obj.bse[term]),
                    "t_stat": float(model_obj.tvalues[term]),
                    "p_value": float(model_obj.pvalues[term]),
                    "ci_low": float(conf.loc[term, 0]),
                    "ci_high": float(conf.loc[term, 1]),
                }
            )

    add_model(
        "did_main",
        did_results.get("model_fe"),
        ["fa_x_post"],
        "issuer + month" + (" + sector" if did_results.get("has_sector_fe") else ""),
        "issuer + month",
    )
    add_model(
        "did_pretrend_clean",
        did_results.get("model_restricted"),
        ["fa_x_post"],
        "issuer + month" + (" + sector" if did_results.get("has_sector_fe") else ""),
        "issuer + month",
    )

    xs_idx = xs_results.get("index_eligible", {}).get("model") if xs_results.get("index_eligible") else None
    xs_size = xs_results.get("issue_size", {}).get("model") if xs_results.get("issue_size") else None
    add_model("fa_index_interaction", xs_idx, ["post", "post_x_index"], "issuer + month", "issuer + month")
    add_model("fa_size_interaction", xs_size, ["post", "post_x_large"], "issuer + month", "issuer + month")

    pl_idx = placebo_results.get("index_eligible", {}).get("model") if placebo_results.get("index_eligible") else None
    pl_size = placebo_results.get("issue_size", {}).get("model") if placebo_results.get("issue_size") else None
    add_model("placebo_hy_index", pl_idx, ["post", "post_x_index"], "issuer + month", "issuer + month")
    add_model("placebo_hy_size", pl_size, ["post", "post_x_large"], "issuer + month", "issuer + month")

    if rows_core:
        pd.DataFrame(rows_core).to_csv(TABLES_DIR / "table3_regression_core.csv", index=False)
    if rows_diag:
        pd.DataFrame(rows_diag).to_csv(TABLES_DIR / "table3_model_diagnostics.csv", index=False)
    if rows_full:
        pd.DataFrame(rows_full).to_csv(TABLES_DIR / "table3_full_coefficients.csv", index=False)


def run_summary_stats(panel: pd.DataFrame):
    """
    Table 1: Summary statistics for fallen angels vs controls.
    """
    print("\n--- Summary Statistics (Table 1) ---")

    vars_to_summarize = [
        "ret_eom", "t_yld_pt", "yield", "t_spread", "t_volume",
        "offering_amt", "coupon", "tmt", "duration",
    ]
    existing_vars = [v for v in vars_to_summarize if v in panel.columns]

    fa = panel[(panel["fallen_angel"] == 1) & (panel["event_time"].between(-3, -1))]
    ctrl = panel[(panel["control_downgrade"] == 1) & (panel["event_time_ctrl"].between(-3, -1))]

    rows = []
    for v in existing_vars:
        row = {"variable": v}
        if v in fa.columns:
            row["fa_mean"] = fa[v].mean()
            row["fa_median"] = fa[v].median()
            row["fa_std"] = fa[v].std()
            row["fa_n"] = fa[v].notna().sum()
        if v in ctrl.columns:
            row["ctrl_mean"] = ctrl[v].mean()
            row["ctrl_median"] = ctrl[v].median()
            row["ctrl_std"] = ctrl[v].std()
            row["ctrl_n"] = ctrl[v].notna().sum()
        rows.append(row)

    stats_df = pd.DataFrame(rows)
    print(stats_df.to_string(index=False, float_format="%.3f"))

    stats_df.to_csv(TABLES_DIR / "table1_summary_stats.csv", index=False)
    print(f"\n  Saved: {TABLES_DIR / 'table1_summary_stats.csv'}")

    return stats_df


def main():
    print("=== Panel Regression Analysis ===\n")

    panel = pd.read_parquet(ANALYSIS_DIR / "monthly_panel.parquet")
    print(f"Loaded panel: {len(panel):,} rows")

    run_summary_stats(panel)
    did_results = run_baseline_did(panel)
    xs_results = run_cross_sectional_tests(panel)
    placebo_results = run_placebo_within_hy(panel)

    if did_results or xs_results or placebo_results:
        _save_model_tables(did_results, xs_results, placebo_results)
        print(f"\nSaved: {TABLES_DIR / 'table3_regression_core.csv'}")
        print(f"Saved: {TABLES_DIR / 'table3_model_diagnostics.csv'}")
        print(f"Saved: {TABLES_DIR / 'table3_full_coefficients.csv'}")

    print("\n" + "=" * 60)
    print("REGRESSION ANALYSIS COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
