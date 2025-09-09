import argparse
from pathlib import Path
import pandas as pd
import numpy as np


def generate_missing_csv(rows: int = 10, missing_pct: float = 0.4,
                          output: str = "stress_data/demo_missing.csv") -> None:
    """Generate a CSV with one column partially missing."""
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    col = list(range(rows))
    df = pd.DataFrame({"col_with_40pct_missing": col})
    n_missing = int(rows * missing_pct)
    df.loc[: n_missing - 1, "col_with_40pct_missing"] = np.nan
    df.to_csv(output, index=False)


def main():
    parser = argparse.ArgumentParser(description="Generate missingness dataset")
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--missing_pct", type=float, default=0.4)
    parser.add_argument("--output", default="stress_data/demo_missing.csv")
    args = parser.parse_args()
    generate_missing_csv(args.rows, args.missing_pct, args.output)


if __name__ == "__main__":
    main()
