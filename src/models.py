import numpy as np
import pandas as pd
from typing import Tuple

from scipy.optimize import curve_fit
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler


def logistic(t, K, r, t0):
    # Logistic S-curve: slow start, fast middle growth, then saturation
    return K / (1 + np.exp(-r * (t - t0)))


def logistic_derivative(t, K, r, t0):
    # I used this to show adoption speed instead of just total adoption
    exp_term = np.exp(-r * (t - t0))
    return (K * r * exp_term) / ((1 + exp_term) ** 2)


def fit_logistic_for_country(df: pd.DataFrame, country: str):
    # I isolated one country here so scipy can fit its own curve
    sub = df[df["Country Name"] == country].sort_values("Year")
    t = sub["Year"].to_numpy()
    y = sub["Internet_Users"].to_numpy()

    params, covariance = curve_fit(
        logistic,
        t,
        y,
        p0=[100, 0.3, 2015],
        bounds=([50, 0, 2000], [100, 1, 2035]),
        maxfev=10000,
    )
    return params, covariance, sub


def fit_all_logistic(df: pd.DataFrame) -> pd.DataFrame:
    # This loops through each country and stores K/r/t0 in a clean table
    results = []
    for country in df["Country Name"].unique():
        try:
            params, _, _ = fit_logistic_for_country(df, country)
            K, r, t0 = params
            results.append({"Country": country, "K": K, "r": r, "t0": t0})
        except Exception as exc:
            print(f"Failed logistic fit for {country}: {exc}")

    results_df = pd.DataFrame(results)

    # Adding lag vs US so the digital divide can be talked about numerically
    if "United States" in set(results_df["Country"]):
        us_t0 = results_df.loc[results_df["Country"] == "United States", "t0"].iloc[0]
        results_df["Lag_vs_US"] = results_df["t0"] - us_t0
    return results_df


def run_correlations(merged: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Overall correlation gives the big GDP/adoption relationship
    overall = merged[["GDP_per_capita", "Internet_Users"]].corr()

    # Per-country correlation helps show the relationship is not the same everywhere
    rows = []
    for country in merged["Country Name"].unique():
        sub = merged[merged["Country Name"] == country]
        rows.append({
            "Country": country,
            "GDP_Internet_Correlation": sub["GDP_per_capita"].corr(sub["Internet_Users"]),
        })
    by_country = pd.DataFrame(rows)
    return overall, by_country


def run_regression(merged: pd.DataFrame) -> Tuple[LinearRegression, pd.DataFrame]:
    # This is simple regression to compare GDP vs mobile access as predictors
    X = merged[["GDP_per_capita", "Mobile_Subscriptions"]]
    y = merged["Internet_Users"]

    model = LinearRegression()
    model.fit(X, y)

    summary = pd.DataFrame({
        "Metric": ["Intercept", "GDP_per_capita_coef", "Mobile_Subscriptions_coef", "R_squared"],
        "Value": [model.intercept_, model.coef_[0], model.coef_[1], model.score(X, y)],
    })
    return model, summary


def run_clustering_and_pca(merged: pd.DataFrame, n_clusters: int = 3):
    # I scaled features because GDP is huge compared to the other variables
    features = merged[["GDP_per_capita", "Mobile_Subscriptions", "Internet_Users"]]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    # K-means creates the early/transition/mature groups from the data
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)

    clustered = merged.copy()
    clustered["Cluster"] = clusters

    # PCA makes the 3 variables easier to see in a 2D plot
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    pca_df = pd.DataFrame({
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1],
        "Cluster": clusters,
        "Country Name": merged["Country Name"].to_numpy(),
        "Year": merged["Year"].to_numpy(),
    })
    return clustered, pca_df, kmeans, pca
