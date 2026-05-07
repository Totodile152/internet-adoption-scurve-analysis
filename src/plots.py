from pathlib import Path
from typing import Union

import numpy as np
import matplotlib.pyplot as plt
from models import logistic, logistic_derivative


def ensure_fig_dir(out_dir: Union[str, Path]) -> Path:
    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    return fig_dir


def savefig(fig_dir: Path, name: str):
    # Saving plots so I can drop them straight into the report/slides
    path = fig_dir / name
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_internet_adoption(df, out_dir):
    fig_dir = ensure_fig_dir(out_dir)
    plt.figure(figsize=(10, 6))
    for country in df["Country Name"].unique():
        sub = df[df["Country Name"] == country]
        plt.plot(sub["Year"], sub["Internet_Users"], marker="o", label=country)
    plt.title("Internet Adoption (% Population)")
    plt.xlabel("Year")
    plt.ylabel("Internet Users (%)")
    plt.legend()
    plt.grid(True)
    savefig(fig_dir, "01_internet_adoption_over_time.png")


def plot_india_logistic(df, results_df, out_dir):
    fig_dir = ensure_fig_dir(out_dir)
    country = "India"
    sub = df[df["Country Name"] == country].sort_values("Year")
    params = results_df[results_df["Country"] == country].iloc[0]
    K, r, t0 = params["K"], params["r"], params["t0"]

    t = sub["Year"].to_numpy()
    y = sub["Internet_Users"].to_numpy()
    t_fit = np.linspace(min(t), max(t), 200)
    y_fit = logistic(t_fit, K, r, t0)

    plt.figure(figsize=(8, 6))
    plt.scatter(t, y, label="Actual Data")
    plt.plot(t_fit, y_fit, label="Logistic Fit")
    plt.axvline(t0, linestyle="--", label=f"Inflection ~ {int(t0)}")
    plt.title("S-Curve Fit (India)")
    plt.xlabel("Year")
    plt.ylabel("Internet Users (%)")
    plt.legend()
    plt.grid(True)
    savefig(fig_dir, "02_india_s_curve_fit.png")


def plot_scurve_comparison(df, results_df, out_dir):
    fig_dir = ensure_fig_dir(out_dir)
    plt.figure(figsize=(10, 6))
    for country in df["Country Name"].unique():
        sub = df[df["Country Name"] == country]
        params = results_df[results_df["Country"] == country].iloc[0]
        K, r, t0 = params["K"], params["r"], params["t0"]
        t_fit = np.linspace(sub["Year"].min(), sub["Year"].max() + 10, 150)
        plt.plot(t_fit, logistic(t_fit, K, r, t0), label=country)
    plt.xlabel("Year")
    plt.ylabel("Internet Users (%)")
    plt.title("Internet Adoption S-Curve Comparison")
    plt.legend()
    plt.grid(True)
    savefig(fig_dir, "03_s_curve_comparison.png")


def plot_derivative(results_df, out_dir):
    fig_dir = ensure_fig_dir(out_dir)
    plt.figure(figsize=(10, 6))
    for _, row in results_df.iterrows():
        t_fit = np.linspace(2000, 2035, 200)
        growth = logistic_derivative(t_fit, row["K"], row["r"], row["t0"])
        plt.plot(t_fit, growth, label=row["Country"])
    plt.xlabel("Year")
    plt.ylabel("Growth Rate (% per year)")
    plt.title("Internet Adoption Speed (Derivative of S-Curve)")
    plt.legend()
    plt.grid(True)
    savefig(fig_dir, "04_adoption_speed_derivative.png")


def plot_gdp_vs_adoption(merged, out_dir):
    fig_dir = ensure_fig_dir(out_dir)
    plt.figure(figsize=(10, 6))
    for country in merged["Country Name"].unique():
        sub = merged[merged["Country Name"] == country]
        plt.scatter(sub["GDP_per_capita"], sub["Internet_Users"], label=country, s=55)
    plt.xscale("log")
    plt.xlabel("GDP per Capita (log scale)")
    plt.ylabel("Internet Users (%)")
    plt.title("Internet Adoption vs GDP per Capita")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    savefig(fig_dir, "05_gdp_vs_internet_log.png")


def plot_time_colored_gdp(merged, out_dir):
    fig_dir = ensure_fig_dir(out_dir)
    plt.figure(figsize=(10, 6))
    scatter = None
    for country in merged["Country Name"].unique():
        sub = merged[merged["Country Name"] == country].sort_values("Year")
        scatter = plt.scatter(sub["GDP_per_capita"], sub["Internet_Users"], c=sub["Year"], cmap="viridis", s=60)
    plt.xscale("log")
    plt.xlabel("GDP per Capita (log scale)")
    plt.ylabel("Internet Users (%)")
    plt.title("Internet Adoption Over Time")
    if scatter is not None:
        plt.colorbar(scatter, label="Year")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    savefig(fig_dir, "06_gdp_internet_time_colored.png")


def plot_mobile_vs_adoption(merged, out_dir):
    fig_dir = ensure_fig_dir(out_dir)
    plt.figure(figsize=(10, 6))
    for country in merged["Country Name"].unique():
        sub = merged[merged["Country Name"] == country]
        plt.scatter(sub["Mobile_Subscriptions"], sub["Internet_Users"], s=55, label=country)
    plt.xlabel("Mobile Subscriptions (per 100 people)")
    plt.ylabel("Internet Users (%)")
    plt.title("Internet Adoption vs Mobile Access (Infrastructure Proxy)")
    plt.legend()
    plt.grid(True)
    savefig(fig_dir, "07_mobile_vs_internet.png")


def plot_cross_section_quadrants(merged, out_dir, year=2020):
    fig_dir = ensure_fig_dir(out_dir)
    sub = merged[merged["Year"] == year].copy()
    if sub.empty:
        print(f"No data found for {year}, skipping cross-section plot")
        return

    gdp_thresh = sub["GDP_per_capita"].median()
    adoption_thresh = sub["Internet_Users"].median()
    x_min = sub["GDP_per_capita"].min() * 0.8
    x_max = sub["GDP_per_capita"].max() * 1.2
    y_min, y_max = 0, 100

    plt.figure(figsize=(10, 6))

    # I added these blocks so the plot visually shows the categories I describe in the paper
    plt.fill_betweenx([y_min, adoption_thresh], x_min, gdp_thresh, color="red", alpha=0.08)
    plt.fill_betweenx([y_min, adoption_thresh], gdp_thresh, x_max, color="orange", alpha=0.08)
    plt.fill_betweenx([adoption_thresh, y_max], x_min, gdp_thresh, color="yellow", alpha=0.08)
    plt.fill_betweenx([adoption_thresh, y_max], gdp_thresh, x_max, color="green", alpha=0.08)

    plt.scatter(sub["GDP_per_capita"], sub["Internet_Users"], s=100)
    for _, row in sub.iterrows():
        plt.text(row["GDP_per_capita"], row["Internet_Users"], row["Country Name"])

    plt.axvline(gdp_thresh, linestyle="--", alpha=0.7)
    plt.axhline(adoption_thresh, linestyle="--", alpha=0.7)

    # Using geometric-ish positions because the x-axis is log scale
    left_x = np.sqrt(x_min * gdp_thresh)
    right_x = np.sqrt(gdp_thresh * x_max)
    plt.text(left_x, adoption_thresh / 2, "Low GDP / Low Adoption", ha="center", fontsize=8)
    plt.text(right_x, adoption_thresh / 2, "High GDP / Low Adoption", ha="center", fontsize=8)
    plt.text(left_x, adoption_thresh + 15, "Low GDP / High Adoption", ha="center", fontsize=8)
    plt.text(right_x, adoption_thresh + 15, "High GDP / High Adoption", ha="center", fontsize=8)

    plt.xscale("log")
    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)
    plt.xlabel("GDP per Capita (log scale)")
    plt.ylabel("Internet Users (%)")
    plt.title(f"Internet Adoption vs GDP (Cross-Section, {year})")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    savefig(fig_dir, f"08_cross_section_quadrants_{year}.png")


def plot_mobile_vs_gdp(merged, out_dir):
    fig_dir = ensure_fig_dir(out_dir)
    plt.figure(figsize=(10, 6))
    for country in merged["Country Name"].unique():
        sub = merged[merged["Country Name"] == country]
        plt.scatter(sub["GDP_per_capita"], sub["Mobile_Subscriptions"], label=country)
    plt.xscale("log")
    plt.xlabel("GDP per Capita (log scale)")
    plt.ylabel("Mobile Subscriptions (per 100 people)")
    plt.title("Mobile Access vs Economic Development")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    savefig(fig_dir, "09_mobile_vs_gdp.png")


def plot_clusters(clustered, out_dir):
    fig_dir = ensure_fig_dir(out_dir)
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(
        clustered["GDP_per_capita"],
        clustered["Internet_Users"],
        c=clustered["Cluster"],
        cmap="viridis",
        s=60,
    )
    plt.xscale("log")
    plt.xlabel("GDP per Capita (log scale)")
    plt.ylabel("Internet Users (%)")
    plt.title("Clustering of Internet Adoption Patterns")
    plt.colorbar(scatter, label="Cluster")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    savefig(fig_dir, "10_kmeans_clusters.png")


def plot_pca(pca_df, out_dir):
    fig_dir = ensure_fig_dir(out_dir)
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(pca_df["PC1"], pca_df["PC2"], c=pca_df["Cluster"], cmap="viridis", s=60)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA of Internet Adoption Features")
    plt.colorbar(scatter, label="Cluster")
    savefig(fig_dir, "11_pca_clusters.png")
