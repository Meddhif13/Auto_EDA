import argparse
from pathlib import Path
import pandas as pd
import numpy as np


def generate_skew_csv(rows: int = 10, output: str = "stress_data/demo_skew.csv") -> None:
    """Generate a CSV with one highly skewed numeric column."""
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    values = np.exp(np.linspace(0, 4, rows))
    df = pd.DataFrame({"skewed_col": values})
    df.to_csv(output, index=False)


def main():
    parser = argparse.ArgumentParser(description="Generate skewness dataset")
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--output", default="stress_data/demo_skew.csv")
    args = parser.parse_args()
    generate_skew_csv(args.rows, args.output)


if __name__ == "__main__":
    main()
