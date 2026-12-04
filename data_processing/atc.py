"""Mapping of recorded ATC codes to the study's medication groups."""
import pandas as pd


def standardize_atc_codes(df: pd.DataFrame, column_name: str, atc_codes: list,
                          new_column: str = "Standardized_ATC") -> pd.DataFrame:
    """Add a column holding the first entry of `atc_codes` that each recorded code starts with.

    Codes that match no entry get None.
    """
    def find_standard_code(atc_value):
        for code in atc_codes:
            if atc_value.startswith(code):
                return code
        return None

    df[new_column] = df[column_name].astype(str).apply(find_standard_code)
    return df
