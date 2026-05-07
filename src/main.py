from pathlib import Path
import argparse
import pandas as pd

from config import COUNTRIES, YEARS
from data_utils import build_merged_dataset
from models import fit_all_logistic, run_correlations, run_regression, run_clustering_and_pca
from plots import (
    plot_internet_adoption,
    plot_india_logistic,
    plot_scurve_comparison,
    plot_derivative,
    plot_gdp_vs_adoption,
    plot_time_colored_gdp,
    plot_mobile_vs_adoption,
    plot_cross_section_quadrants,
    plot_mobile_vs_gdp,
    plot_clusters,
    plot_pca,
)


def save_table(df: pd.DataFrame, out_dir: Path, name: str):
    # Saving tables as CSV so I can copy them into report if needed
    table_dir = out_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    path = table_dir / name
    df.to_csv(path, index=True)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description="ITEP internet adoption S-curve analysis")
    parser.add_argument("--data-dir", default="data", help="Folder with downloaded World Bank CSVs")
    parser.add_argument("--out-dir", default="outputs", help="Folder where plots/tables get saved")
    parser.add_argument("--cross-section-year", type=int, default=2020, help="Year for the GDP/adoption quadrant plot")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # I build this once so all plots use the same cleaned dataset
    internet, gdp, mobile, merged = build_merged_dataset(args.data_dir, COUNTRIES, YEARS)
    print("\nMerged dataset preview:")
    print(merged.head())

    save_table(merged, out_dir, "merged_country_year_data.csv")

    # Diffusion model stuff
    results_df = fit_all_logistic(internet)
    print("\nLogistic fit results:")
    print(results_df)
    save_table(results_df, out_dir, "logistic_fit_results.csv")

    # Econ correlation stuff
    overall_corr, country_corr = run_correlations(merged)
    print("\nOverall GDP/adoption correlation:")
    print(overall_corr)
    print("\nPer-country GDP/adoption correlation:")
    print(country_corr)
    save_table(overall_corr, out_dir, "overall_correlation.csv")
    save_table(country_corr, out_dir, "country_correlations.csv")

    # Regression stuff
    model, regression_summary = run_regression(merged)
    print("\nRegression summary:")
    print(regression_summary)
    save_table(regression_summary, out_dir, "regression_summary.csv")

    # Clustering/PCA stuff
    clustered, pca_df, _, _ = run_clustering_and_pca(merged)
    print("\nCluster preview:")
    print(clustered[["Country Name", "Year", "Cluster"]].head())
    save_table(clustered, out_dir, "clustered_data.csv")
    save_table(pca_df, out_dir, "pca_data.csv")

    # Plotting everything in one run so I don't have to rerun notebook cells manually
    plot_internet_adoption(internet, out_dir)
    plot_india_logistic(internet, results_df, out_dir)
    plot_scurve_comparison(internet, results_df, out_dir)
    plot_derivative(results_df, out_dir)
    plot_gdp_vs_adoption(merged, out_dir)
    plot_time_colored_gdp(merged, out_dir)
    plot_mobile_vs_adoption(merged, out_dir)
    plot_cross_section_quadrants(merged, out_dir, year=args.cross_section_year)
    plot_mobile_vs_gdp(merged, out_dir)
    plot_clusters(clustered, out_dir)
    plot_pca(pca_df, out_dir)

    print("\nDone. Check outputs/figures and outputs/tables.")


if __name__ == "__main__":
    main()
