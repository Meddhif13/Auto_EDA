import argparse
from pathlib import Path
import pandas as pd
import numpy as np


def generate_corr_csv(rows: int = 10, output: str = "stress_data/demo_corr.csv") -> None:
    """Generate a CSV with two highly correlated columns."""
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    base = np.arange(rows)
    df = pd.DataFrame({
        "x": base,
        "y": base * 10 + 1  # perfectly correlated with x
    })
    df.to_csv(output, index=False)


def main():
    parser = argparse.ArgumentParser(description="Generate correlation dataset")
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--output", default="stress_data/demo_corr.csv")
    args = parser.parse_args()
    generate_corr_csv(args.rows, args.output)


if __name__ == "__main__":
    main()
