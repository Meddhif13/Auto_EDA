import argparse
from pathlib import Path
import pandas as pd


def generate_encode_scale_csv(
    rows: int = 10, output: str = "stress_data/demo_encode_scale.csv"
) -> None:
    """Generate CSV for encoding and scaling tests."""
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    colors = ["red", "blue", "green"]
    df = pd.DataFrame(
        {
            "category_col": [colors[i % len(colors)] for i in range(rows)],
            "value": list(range(rows)),
        }
    )
    df.to_csv(output, index=False)


def main():
    parser = argparse.ArgumentParser(description="Generate encoding/scaling dataset")
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--output", default="stress_data/demo_encode_scale.csv")
    args = parser.parse_args()
    generate_encode_scale_csv(args.rows, args.output)


if __name__ == "__main__":
    main()
