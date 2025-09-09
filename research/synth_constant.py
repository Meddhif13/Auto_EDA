import argparse
from pathlib import Path
import pandas as pd


def generate_constant_csv(rows: int = 10, output: str = "stress_data/demo_constant.csv") -> None:
    """Generate a CSV with a column of constant values."""
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"constant_col": [42] * rows})
    df.to_csv(output, index=False)


def main():
    parser = argparse.ArgumentParser(description="Generate constant column dataset")
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--output", default="stress_data/demo_constant.csv")
    args = parser.parse_args()
    generate_constant_csv(args.rows, args.output)


if __name__ == "__main__":
    main()
