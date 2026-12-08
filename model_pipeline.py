from glob import glob
import pandas as pd


def merged_files(file_pattern: str) -> pd.DataFrame:
    """Read and concatenate multiple CSV files matching a wildcard pattern."""
    frames = [pd.read_csv(path) for path in glob(file_pattern)]
    return pd.concat(frames, ignore_index=True)


def filter_df(data: pd.DataFrame) -> pd.DataFrame:
    """Filter listings to Capital Federal apartments priced under $400,000."""
    return (
        data
        .loc[lambda x: x["place_with_parent_names"].str.contains("Capital Federal", na=False)]
        .query('property_type == "apartment"')
        .query("price_aprox_usd < 400_000")
    )


def outliers_df(data: pd.DataFrame) -> pd.DataFrame:
    """Trim extreme surface area values outside the 10th and 90th percentiles."""
    low, high = data["surface_covered_in_m2"].quantile([0.1, 0.9])
    return data.loc[lambda x: x["surface_covered_in_m2"].between(low, high)]


def modify_cols(data: pd.DataFrame) -> pd.DataFrame:
    """Extract numeric latitude/longitude and categorical neighborhood features."""
    return data.assign(
        lat=lambda x: x["lat-lon"].str.split(",", expand=True)[0].astype(float),
        lon=lambda x: x["lat-lon"].str.split(",", expand=True)[1].astype(float),
        neighborhood=lambda x: x["place_with_parent_names"].str.split("|", expand=True)[3],
    )


def clean_files(file_pattern: str) -> pd.DataFrame:
    """Execute the end-to-end data cleaning and feature engineering pipeline."""
    drop_cols = [
        "lat-lon",
        "place_with_parent_names",
        "floor",
        "expenses",
        "rooms",
        "price",
        "price_aprox_local_currency",
        "price_usd_per_m2",
        "price_per_m2",
        "operation",
        "property_type",
        "currency",
        "properati_url",
        "surface_total_in_m2",
    ]

    return (
        merged_files(file_pattern)
        .pipe(filter_df)
        .pipe(outliers_df)
        .pipe(modify_cols)
        .drop(columns=drop_cols)
        .dropna()
    )
