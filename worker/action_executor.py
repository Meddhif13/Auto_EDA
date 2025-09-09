# worker/action_executor.py

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler
from scipy.stats import yeojohnson
from skrub import DropCols


class ActionExecutor:
    """
    Executes EDA primitives on a DataFrame.
    Actions must be dicts with:
        - "action": one of drop_column, impute_missing, log_transform, remove_outliers
        - "column":    target column name (string)
        - "params":    dict of parameters for the primitive (optional)
    """

    def __init__(self):
        self.missing_masks: dict[str, pd.Series] = {}

    def drop_column(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        return DropCols([col]).fit_transform(df)

    def impute_missing(
        self, df: pd.DataFrame, col: str, strategy: str = "median"
    ) -> pd.DataFrame:
        df = df.copy()
        mask = df[col].isna().astype(int)
        self.missing_masks[col] = mask
        if strategy == "median":
            value = df[col].median()
        elif strategy == "mode":
            value = df[col].mode().iloc[0]
        elif strategy == "mean":
            value = df[col].mean()
        else:
            raise ValueError(f"Unknown imputation strategy: {strategy}")
        df[col] = df[col].fillna(value)
        return df

    def impute_mode(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        """Impute missing values using the mode (wrapper for R13)."""
        return self.impute_missing(df, col, strategy="mode")

    def add_indicator(self, df: pd.DataFrame, col: str, source: str | None = None) -> pd.DataFrame:
        """Add a binary column flagging rows with missing values."""
        df = df.copy()
        src = source or col
        mask = self.missing_masks.get(src)
        if mask is None:
            mask = df[src].isna().astype(int)
        new_col = col if source else f"{col}_missing"
        df[new_col] = mask
        return df

    def apply_transform(
        self, df: pd.DataFrame, col: str, fn_name: str = "log1p"
    ) -> pd.DataFrame:
        df = df.copy()
        fn = getattr(np, fn_name, None)
        if fn is None:
            raise ValueError(f"Unknown transform function: {fn_name}")
        df[col] = fn(df[col])
        return df

    def log_transform(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        df = df.copy()
        min_val = df[col].min()
        if min_val <= -1:
            shift = abs(min_val) + 1
            df[col] = np.log1p(df[col] + shift)
        else:
            df[col] = np.log1p(df[col])
        return df

    def remove_outliers(
        self,
        df: pd.DataFrame,
        col: str,
        method: str = "iqr_clip",
        multiplier: float = 1.5,
    ) -> pd.DataFrame:
        df = df.copy()
        series = df[col]
        if method == "iqr_clip":
            q1, q3 = series.quantile([0.25, 0.75])
            iqr = q3 - q1
            low, high = q1 - multiplier * iqr, q3 + multiplier * iqr
            return df.loc[series.between(low, high)]
        else:
            raise ValueError(f"Unknown outlier removal method: {method}")

    def encode_one_hot(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        df = df.copy()
        dummies = pd.get_dummies(df[col], prefix=col)
        df = df.drop(columns=[col])
        df = pd.concat([df, dummies], axis=1)
        return df

    def scale_standard(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        df = df.copy()
        scaler = StandardScaler()
        df[col] = scaler.fit_transform(df[[col]])
        return df

    def scale_robust(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        df = df.copy()
        scaler = RobustScaler()
        df[col] = scaler.fit_transform(df[[col]])
        return df

    def yeo_johnson_transform(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        df = df.copy()
        vals = df[col].astype(float)
        transformed, _ = yeojohnson(vals)
        df[col] = transformed
        return df

    def apply_actions(self, df: pd.DataFrame, actions: list[dict]) -> pd.DataFrame:
        """
        Sequentially apply a list of action dicts to the DataFrame.
        """
        df_current = df.copy()

        for action in actions:
            prim = action.get("action")
            col = action.get("column")
            params = action.get("params", {})

            try:
                if prim == "drop_column" and col in df_current.columns:
                    df_current = self.drop_column(df_current, col)

                elif prim == "impute_missing" and col in df_current.columns:
                    strat = params.get("strategy", "median")
                    df_current = self.impute_missing(df_current, col, strat)

                elif prim == "impute_mode" and col in df_current.columns:
                    df_current = self.impute_mode(df_current, col)

                elif prim == "add_indicator":
                    src = params.get("source")
                    df_current = self.add_indicator(df_current, col, src)

                elif prim == "log_transform" and col in df_current.columns:
                    df_current = self.log_transform(df_current, col)

                elif prim == "yeo_johnson_transform" and col in df_current.columns:
                    df_current = self.yeo_johnson_transform(df_current, col)

                elif prim == "remove_outliers" and col in df_current.columns:
                    method = params.get("method", "iqr_clip")
                    mult = params.get("multiplier", 1.5)
                    df_current = self.remove_outliers(df_current, col, method, mult)

                elif prim == "encode_one_hot" and col in df_current.columns:
                    df_current = self.encode_one_hot(df_current, col)

                elif prim == "scale_standard" and col in df_current.columns:
                    df_current = self.scale_standard(df_current, col)

                elif prim == "scale_robust" and col in df_current.columns:
                    df_current = self.scale_robust(df_current, col)

                else:
                    # Skip unknown primitives or missing columns
                    print(f"Warning: Skipping invalid action {action}")

            except Exception as e:
                print(f"Error applying {action}: {e}")

        return df_current
