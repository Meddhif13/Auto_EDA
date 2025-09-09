import re
from datetime import datetime, timezone
from pathlib import Path

from research.generate_catalog import generate_catalog


def test_generate_catalog(tmp_path: Path) -> None:
    out = tmp_path / "catalog.md"
    ts = datetime(2023, 1, 2, 3, 4, tzinfo=timezone.utc)
    generate_catalog(
        config_path="config/eda_rules.yaml",
        output_path=str(out),
        timestamp=ts,
    )
    text = out.read_text(encoding="utf-8").splitlines()
    assert text[0] == "# EDA Rules Catalog"
    assert text[1] == "_Generated on 2023-01-02 03:04 UTC_"
    # Ensure at least one rule line is present
    assert any(re.match(r"\| R1 \|", line) for line in text)
