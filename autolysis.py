# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "httpx",
#   "pandas",
#   "matplotlib",
#   "seaborn",
#   "scipy",
#   "scikit-learn",
#   "tenacity",
#   "chardet",
# ]
# ///

import os
import sys
import base64
import json
import warnings
import traceback

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import chardet
import httpx
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from tenacity import (
    retry,
    wait_exponential,
    stop_after_attempt,
    retry_if_exception_type,
)

warnings.filterwarnings("ignore")

AIPROXY_TOKEN = os.environ["AIPROXY_TOKEN"]
API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = "openai/gpt-oss-120b:free"


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_data(filepath: str) -> pd.DataFrame:
    """Load a CSV file with automatic encoding detection."""
    try:
        df = pd.read_csv(filepath, encoding="utf-8")
    except UnicodeDecodeError:
        with open(filepath, "rb") as f:
            raw = f.read()
        detected = chardet.detect(raw)
        encoding = detected.get("encoding", "latin-1") or "latin-1"
        print(f"[INFO] UTF-8 failed; using detected encoding: {encoding}")
        df = pd.read_csv(filepath, encoding=encoding)
    print(f"[INFO] Loaded {filepath}: {df.shape[0]} rows × {df.shape[1]} cols")
    return df


# ---------------------------------------------------------------------------
# Generic (non-LLM) Analysis
# ---------------------------------------------------------------------------

def generic_analysis(df: pd.DataFrame) -> dict:
    """Compute shape, dtypes, missing values, summary stats, and correlations."""
    numeric_df = df.select_dtypes(include="number")

    missing_counts = df.isnull().sum()
    missing_pct = (missing_counts / len(df) * 100).round(2)
    missing_summary = pd.DataFrame({
        "missing_count": missing_counts,
        "missing_pct": missing_pct,
    })

    summary_stats = numeric_df.describe().T if not numeric_df.empty else pd.DataFrame()

    corr_matrix = numeric_df.corr() if not numeric_df.empty else pd.DataFrame()

    stats = {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_summary": missing_summary,
        "summary_stats": summary_stats,
        "corr_matrix": corr_matrix,
        "numeric_columns": list(numeric_df.columns),
    }
    return stats


def detect_outliers(df: pd.DataFrame) -> dict:
    """Detect outliers per numeric column using the IQR method."""
    numeric_df = df.select_dtypes(include="number")
    outlier_counts = {}
    for col in numeric_df.columns:
        series = numeric_df[col].dropna()
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((series < lower) | (series > upper)).sum())
        outlier_counts[col] = count
    return outlier_counts


def cluster_analysis(df: pd.DataFrame):
    """Run KMeans (k=3) and PCA (2 components) on scaled numeric columns."""
    numeric_df = df.select_dtypes(include="number").dropna(axis=1)
    if numeric_df.shape[1] < 2:
        print("[WARN] Not enough numeric columns for clustering; skipping.")
        return None, None

    scaler = StandardScaler()
    scaled = scaler.fit_transform(numeric_df)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init="auto")
    labels = kmeans.fit_predict(scaled)

    pca = PCA(n_components=2, random_state=42)
    pca_result = pca.fit_transform(scaled)

    return pca_result, labels


# ---------------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------------

def plot_correlation_heatmap(df: pd.DataFrame, output_dir: str) -> str:
    """Generate and save a correlation heatmap as correlation_heatmap.png."""
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] < 2:
        print("[WARN] Not enough numeric columns for heatmap.")
        return ""

    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(5.12, 5.12), dpi=100)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        ax=ax,
        annot_kws={"size": 6},
    )
    ax.set_title("Correlation Heatmap", fontsize=10)
    plt.tight_layout()
    path = os.path.join(output_dir, "correlation_heatmap.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"[INFO] Saved {path}")
    return path


def plot_outlier_boxplots(df: pd.DataFrame, outlier_info: dict, output_dir: str) -> str:
    """Generate box plots for the top 5 columns with the most outliers."""
    if not outlier_info:
        print("[WARN] No outlier info available.")
        return ""

    top5 = sorted(outlier_info, key=outlier_info.get, reverse=True)[:5]
    top5 = [c for c in top5 if c in df.columns]
    if not top5:
        return ""

    fig, ax = plt.subplots(figsize=(5.12, 5.12), dpi=100)
    sns.boxplot(data=df[top5], orient="h", palette="Set2", ax=ax)
    ax.set_title("Outlier Box Plots (Top 5 Columns)", fontsize=10)
    ax.set_xlabel("Value")
    ax.set_ylabel("Column")
    plt.tight_layout()
    path = os.path.join(output_dir, "outlier_boxplots.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"[INFO] Saved {path}")
    return path


def plot_cluster_scatter(pca_result, labels, output_dir: str) -> str:
    """Generate a PCA 2D scatter plot colored by cluster label."""
    if pca_result is None or labels is None:
        print("[WARN] No cluster data; skipping scatter plot.")
        return ""

    plot_df = pd.DataFrame(pca_result, columns=["PC1", "PC2"])
    plot_df["Cluster"] = labels.astype(str)

    fig, ax = plt.subplots(figsize=(5.12, 5.12), dpi=100)
    sns.scatterplot(
        data=plot_df,
        x="PC1",
        y="PC2",
        hue="Cluster",
        palette="tab10",
        ax=ax,
        s=30,
        alpha=0.7,
    )
    ax.set_title("Cluster Scatter Plot (PCA)", fontsize=10)
    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.legend(title="Cluster", fontsize=8)
    plt.tight_layout()
    path = os.path.join(output_dir, "cluster_plot.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"[INFO] Saved {path}")
    return path


# ---------------------------------------------------------------------------
# LLM Helpers
# ---------------------------------------------------------------------------

def _is_retryable(exc: Exception) -> bool:
    """Return True if the exception warrants a retry."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (429, 500)
    return isinstance(exc, (httpx.TimeoutException, httpx.NetworkError))


@retry(
    wait=wait_exponential(min=2, max=10),
    stop=stop_after_attempt(3),
    retry=retry_if_exception_type((httpx.HTTPStatusError, httpx.TimeoutException, httpx.NetworkError)),
)
def call_llm(messages: list, tools: list = None) -> dict:
    """Send a request to the LLM and return the parsed JSON response."""
    headers = {
        "Authorization": f"Bearer {AIPROXY_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {"model": MODEL, "max_tokens": 2048, "messages": messages}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    response = httpx.post(API_URL, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    return response.json()


# ---------------------------------------------------------------------------
# LLM Call 1 — Function-calling to suggest and execute analyses
# ---------------------------------------------------------------------------

def llm_suggest_analysis(df: pd.DataFrame, stats: dict) -> None:
    """Ask the LLM via function-calling which optional analysis to run, then run it."""
    cols_info = [{"name": c, "dtype": str(t)} for c, t in df.dtypes.items()]
    describe_snippet = stats["summary_stats"].head(5).to_string() if not stats["summary_stats"].empty else "N/A"
    missing_snippet = stats["missing_summary"].head(10).to_string()

    messages = [
        {
            "role": "system",
            "content": "You are a data analysis assistant. Suggest ONE analysis function to run on this dataset.",
        },
        {
            "role": "user",
            "content": (
                f"Dataset columns and types:\n{json.dumps(cols_info, indent=2)}\n\n"
                f"Summary statistics (top 5):\n{describe_snippet}\n\n"
                f"Missing values:\n{missing_snippet}\n\n"
                "Choose one analysis function to run."
            ),
        },
    ]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "plot_time_series",
                "description": "Plot a time-series trend for date/time columns.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "date_column": {"type": "string", "description": "Name of the date column"},
                        "value_column": {"type": "string", "description": "Name of the numeric value column"},
                    },
                    "required": ["date_column", "value_column"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_regression",
                "description": "Report correlation between two numeric columns.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "x_column": {"type": "string"},
                        "y_column": {"type": "string"},
                    },
                    "required": ["x_column", "y_column"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "geographic_summary",
                "description": "Summarise row counts by a categorical/geographic column.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "geo_column": {"type": "string"},
                    },
                    "required": ["geo_column"],
                },
            },
        },
    ]

    try:
        result = call_llm(messages, tools=tools)
        choice = result["choices"][0]["message"]
        tool_calls = choice.get("tool_calls", [])
        if tool_calls:
            fn_name = tool_calls[0]["function"]["name"]
            fn_args = json.loads(tool_calls[0]["function"]["arguments"])
            print(f"[LLM] Suggested analysis: {fn_name}({fn_args})")
            _execute_suggested_analysis(df, fn_name, fn_args)
        else:
            print("[LLM] No function call returned by LLM for analysis suggestion.")
    except Exception as e:
        print(f"[WARN] LLM analysis suggestion failed: {e}")


def _execute_suggested_analysis(df: pd.DataFrame, fn_name: str, fn_args: dict) -> None:
    """Execute the analysis function suggested by the LLM."""
    numeric_cols = list(df.select_dtypes(include="number").columns)
    if fn_name == "plot_time_series":
        date_col = fn_args.get("date_column")
        val_col = fn_args.get("value_column")
        if date_col in df.columns and val_col in df.columns:
            try:
                ts = df[[date_col, val_col]].dropna()
                ts[date_col] = pd.to_datetime(ts[date_col], errors="coerce")
                ts = ts.dropna().sort_values(date_col)
                print(f"[INFO] Time-series sample (first 3 rows):\n{ts.head(3)}")
            except Exception as e:
                print(f"[WARN] Time-series execution failed: {e}")
        else:
            print(f"[WARN] Time-series columns not found: {date_col}, {val_col}")

    elif fn_name == "run_regression":
        x_col = fn_args.get("x_column")
        y_col = fn_args.get("y_column")
        if x_col in numeric_cols and y_col in numeric_cols:
            corr = df[[x_col, y_col]].dropna().corr().iloc[0, 1]
            print(f"[INFO] Correlation between {x_col} and {y_col}: {corr:.4f}")
        else:
            print(f"[WARN] Regression columns not found or non-numeric: {x_col}, {y_col}")

    elif fn_name == "geographic_summary":
        geo_col = fn_args.get("geo_column")
        if geo_col in df.columns:
            summary = df[geo_col].value_counts().head(10)
            print(f"[INFO] Geographic summary for {geo_col}:\n{summary}")
        else:
            print(f"[WARN] Geographic column not found: {geo_col}")


# ---------------------------------------------------------------------------
# LLM Call 2 — Vision: interpret a chart
# ---------------------------------------------------------------------------

def llm_interpret_chart(png_path: str) -> str:
    """Encode a PNG as base64 and ask the LLM to describe its key insight."""
    if not png_path or not os.path.exists(png_path):
        return "No chart available for interpretation."
    try:
        with open(png_path, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{img_b64}",
                            "detail": "low",
                        },
                    },
                    {
                        "type": "text",
                        "text": (
                            "This is a data analysis chart. "
                            "In 2–3 sentences, describe the single most important insight visible in this chart."
                        ),
                    },
                ],
            }
        ]
        result = call_llm(messages)
        insight = result["choices"][0]["message"]["content"].strip()
        print(f"[LLM] Chart insight: {insight[:120]}...")
        return insight
    except Exception as e:
        print(f"[WARN] Chart interpretation failed: {e}")
        return "Chart interpretation unavailable."


# ---------------------------------------------------------------------------
# LLM Call 3 — Narrative generation
# ---------------------------------------------------------------------------

def llm_write_narrative(
    dataset_name: str,
    stats: dict,
    chart_insight: str,
    png_files: list,
) -> str:
    """Ask the LLM to write a Markdown data story and return it as a string."""
    corr_matrix = stats.get("corr_matrix", pd.DataFrame())
    corr_highlights = ""
    if not corr_matrix.empty:
        pairs = (
            corr_matrix.where(
                pd.np.triu(pd.np.ones(corr_matrix.shape), k=1).astype(bool)
                if hasattr(pd, "np") else
                __import__("numpy").triu(__import__("numpy").ones(corr_matrix.shape), k=1).astype(bool)
            )
            .stack()
            .abs()
            .sort_values(ascending=False)
            .head(5)
        )
        corr_highlights = pairs.to_string()

    outlier_info = stats.get("outlier_counts", {})
    outlier_str = json.dumps(outlier_info, indent=2) if outlier_info else "N/A"

    cluster_info = stats.get("cluster_summary", "3 clusters identified via KMeans on PCA-reduced data.")

    summary = f"""
Dataset: {dataset_name}
Shape: {stats['shape'][0]} rows × {stats['shape'][1]} columns
Numeric columns: {', '.join(stats['numeric_columns']) or 'None'}

Top correlations:
{corr_highlights or 'N/A'}

Outlier counts per column:
{outlier_str}

Cluster summary: {cluster_info}

Key chart insight (from correlation heatmap):
{chart_insight}
"""

    png_names = [os.path.basename(p) for p in png_files if p]

    messages = [
        {
            "role": "system",
            "content": (
                "You are a senior data analyst writing a public data story. "
                "Write clearly, with insight and narrative flow. "
                "Use Markdown with headers, bullet points, and bold emphasis. "
                "Reference the provided PNG images at the appropriate places."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Write a complete data analysis story in Markdown for this dataset.\n\n"
                f"Analysis summary:\n{summary}\n\n"
                f"Available chart images: {', '.join(png_names)}\n\n"
                "The story must include exactly these sections:\n"
                "# [Dataset Name] — Data Analysis Story\n"
                "## Overview\n"
                "## Analysis Performed\n"
                "(embed correlation_heatmap.png here)\n"
                "## Key Insights\n"
                "(embed outlier_boxplots.png here)\n"
                "## Cluster Analysis\n"
                "(embed cluster_plot.png here)\n"
                "## Implications\n\n"
                "Use: ![Correlation Heatmap](correlation_heatmap.png), "
                "![Outlier Box Plots](outlier_boxplots.png), "
                "![Cluster Plot](cluster_plot.png) "
                "at the right places. Make the story compelling and actionable."
            ),
        },
    ]

    try:
        result = call_llm(messages)
        narrative = result["choices"][0]["message"]["content"].strip()
        return narrative
    except Exception as e:
        print(f"[WARN] Narrative generation failed: {e}")
        return _fallback_readme(dataset_name, stats, chart_insight)


def _fallback_readme(dataset_name: str, stats: dict, chart_insight: str) -> str:
    """Return a minimal README when the LLM narrative call fails."""
    return f"""# {dataset_name} — Data Analysis Story

## Overview
This dataset contains {stats['shape'][0]} rows and {stats['shape'][1]} columns.

## Analysis Performed
Generic statistical analysis, outlier detection, clustering, and correlation analysis were performed.

![Correlation Heatmap](correlation_heatmap.png)

## Key Insights
- Chart insight: {chart_insight}

![Outlier Box Plots](outlier_boxplots.png)

## Cluster Analysis
KMeans clustering (k=3) was applied to numeric columns after PCA reduction.

![Cluster Plot](cluster_plot.png)

## Implications
Further investigation is recommended based on the patterns identified.
"""


# ---------------------------------------------------------------------------
# README writer
# ---------------------------------------------------------------------------

def save_readme(narrative: str, output_dir: str) -> None:
    """Write the narrative string to README.md in the output directory."""
    path = os.path.join(output_dir, "README.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(narrative)
    print(f"[INFO] Saved {path}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Orchestrate the full autolysis pipeline."""
    if len(sys.argv) < 2:
        print("Usage: uv run autolysis.py <dataset.csv>")
        sys.exit(1)

    filepath = sys.argv[1]
    output_dir = "."

    # Step 1 — Load data
    df = load_data(filepath)

    # Step 2 — Generic analysis
    stats = generic_analysis(df)

    # Step 3 — Outlier detection
    outlier_counts = detect_outliers(df)
    stats["outlier_counts"] = outlier_counts

    # Step 4 — Clustering + PCA
    pca_result, labels = cluster_analysis(df)
    if labels is not None:
        cluster_counts = pd.Series(labels).value_counts().to_dict()
        stats["cluster_summary"] = (
            f"3 clusters with sizes: "
            + ", ".join(f"Cluster {k}: {v} rows" for k, v in sorted(cluster_counts.items()))
        )

    # Step 5 — Visualizations
    heatmap_path = ""
    boxplot_path = ""
    cluster_path = ""

    try:
        heatmap_path = plot_correlation_heatmap(df, output_dir)
    except Exception as e:
        print(f"[WARN] Heatmap failed: {e}")

    try:
        boxplot_path = plot_outlier_boxplots(df, outlier_counts, output_dir)
    except Exception as e:
        print(f"[WARN] Boxplot failed: {e}")

    try:
        cluster_path = plot_cluster_scatter(pca_result, labels, output_dir)
    except Exception as e:
        print(f"[WARN] Cluster scatter failed: {e}")

    png_files = [p for p in [heatmap_path, boxplot_path, cluster_path] if p]

    # Step 6 — LLM Call 1: function-calling analysis suggestion
    try:
        llm_suggest_analysis(df, stats)
    except Exception as e:
        print(f"[WARN] LLM function-call analysis skipped: {e}")

    # Step 7 — LLM Call 2: chart interpretation
    chart_insight = "No chart insight available."
    try:
        chart_insight = llm_interpret_chart(heatmap_path or (png_files[0] if png_files else ""))
    except Exception as e:
        print(f"[WARN] Chart interpretation skipped: {e}")

    # Step 8 — LLM Call 3: narrative
    dataset_name = os.path.splitext(os.path.basename(filepath))[0]
    narrative = _fallback_readme(dataset_name, stats, chart_insight)
    try:
        narrative = llm_write_narrative(dataset_name, stats, chart_insight, png_files)
    except Exception as e:
        print(f"[WARN] Narrative generation skipped: {e}")

    # Step 9 — Save README
    save_readme(narrative, output_dir)

    print("[INFO] autolysis complete.")


if __name__ == "__main__":
    main()