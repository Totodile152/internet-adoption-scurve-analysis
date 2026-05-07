from pathlib import Path
from typing import List, Tuple, Union

import pandas as pd


def find_world_bank_csv(data_dir: Union[str, Path], indicator_code: str) -> Path:
    """Finds the downloaded World Bank CSV using the indicator code."""
    data_dir = Path(data_dir)
    matches = sorted(data_dir.glob(f"API_{indicator_code}_*.csv"))

    # I did this so the exact World Bank version number doesn't matter
    if not matches:
        raise FileNotFoundError(
            f"Could not find API_{indicator_code}_*.csv inside {data_dir}. "
            f"Put the downloaded World Bank CSV in data/."
        )
    return matches[0]


def load_world_bank_indicator(
    data_dir: Union[str, Path],
    indicator_code: str,
    value_name: str,
    countries: List[str],
    years: List[int],
) -> pd.DataFrame:
    """Loads one World Bank indicator and reshapes it from wide years to long country-year rows."""
    csv_path = find_world_bank_csv(data_dir, indicator_code)
    print(f"Loading {value_name} from: {csv_path.name}")

    # World Bank CSVs have 4 metadata/header rows before the real table
    raw = pd.read_csv(csv_path, skiprows=4)

    # I wanted to isolate only the countries in our report so plots don't get messy
    raw = raw[raw["Country Name"].isin(countries)].copy()

    year_cols = [str(year) for year in years]
    missing_cols = [col for col in year_cols if col not in raw.columns]
    if missing_cols:
        raise ValueError(f"Missing year columns in {csv_path.name}: {missing_cols[:5]}...")

    # This makes each row one country-year, which is way easier to merge and plot
    long_df = raw[["Country Name"] + year_cols].melt(
        id_vars=["Country Name"],
        value_vars=year_cols,
        var_name="Year",
        value_name=value_name,
    )

    # Adding numeric conversions so regression/curve fitting works without string issues
    long_df["Year"] = long_df["Year"].astype(int)
    long_df[value_name] = pd.to_numeric(long_df[value_name], errors="coerce")
    long_df = long_df.dropna().reset_index(drop=True)
    return long_df


def build_merged_dataset(data_dir: Union[str, Path], countries: List[str], years: List[int]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Loads internet, GDP, and mobile data, then merges them into one dataframe."""
    from config import INTERNET_INDICATOR, GDP_INDICATOR, MOBILE_INDICATOR

    internet = load_world_bank_indicator(
        data_dir, INTERNET_INDICATOR, "Internet_Users", countries, years
    )
    gdp = load_world_bank_indicator(
        data_dir, GDP_INDICATOR, "GDP_per_capita", countries, years
    )
    mobile = load_world_bank_indicator(
        data_dir, MOBILE_INDICATOR, "Mobile_Subscriptions", countries, years
    )

    # I merged on country/year so every row has adoption + GDP + mobile access together
    merged = pd.merge(internet, gdp, on=["Country Name", "Year"], how="inner")
    merged = pd.merge(merged, mobile, on=["Country Name", "Year"], how="inner")
    merged = merged.sort_values(["Country Name", "Year"]).reset_index(drop=True)
    return internet, gdp, mobile, merged
