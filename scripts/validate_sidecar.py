"""Validate a model sidecar JSON for schema integrity & hash consistency.

Checks:
 1. Required fields present.
 2. Field types / formats (basic) correct.
 3. model_hash matches actual model file bytes.
 4. metrics_hash matches canonical metrics object.
 5. sidecar_hash matches canonical sidecar (minus sidecar_hash field).
 6. composite_provenance_hash consistent with component hashes.

Exit 0 on success, non-zero on failure with message.
"""
from __future__ import annotations

import argparse, json, hashlib, re, sys, base64
from pathlib import Path

RE_SHA256 = re.compile(r"^[0-9a-f]{64}$")
RE_TS = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def _fail(msg: str):
    print(f"VALIDATION_ERROR: {msg}", file=sys.stderr)
    raise SystemExit(1)


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def validate(path: str) -> None:
    p = Path(path)
    if not p.exists():
        _fail("Sidecar file not found")
    sc = {}  # predefine for type checkers
    try:
        sc = json.loads(p.read_text(encoding="utf-8"))  # type: ignore[assignment]
    except Exception as e:
        _fail(f"Sidecar JSON parse error: {e}")

    required = [
        "schema_version",
        "created_utc",
        "model_path",
        "metrics_path",
        "model_hash",
        "metrics_hash",
        "feature_schema_hash",
        "config_hash",
        "metrics",
        "sidecar_hash",
    ]
    for k in required:
        if k not in sc:
            _fail(f"Missing required field: {k}")

    if sc["schema_version"] != "1":
        _fail("Unsupported schema_version")
    if not RE_TS.match(sc["created_utc"]):
        _fail("created_utc format invalid")
    for hk in ["model_hash", "metrics_hash", "feature_schema_hash", "config_hash", "sidecar_hash"]:
        if sc.get(hk) and not RE_SHA256.match(sc[hk]):
            _fail(f"Invalid hash format: {hk}")

    model_path = Path(sc["model_path"])
    if not model_path.exists():
        _fail("Model file missing on disk")
    actual_model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if actual_model_hash != sc["model_hash"]:
        _fail("model_hash mismatch")

    # metrics hash
    metrics_obj = sc["metrics"]
    actual_metrics_hash = hashlib.sha256(_canonical(metrics_obj)).hexdigest()
    if actual_metrics_hash != sc["metrics_hash"]:
        _fail("metrics_hash mismatch")

    # sidecar hash (exclude sidecar_hash field)
    tmp = dict(sc)
    sidecar_hash_recorded = tmp.pop("sidecar_hash")
    tmp.pop("signature", None)
    actual_sidecar_hash = hashlib.sha256(_canonical(tmp)).hexdigest()
    if actual_sidecar_hash != sidecar_hash_recorded:
        _fail("sidecar_hash mismatch")

    # composite provenance
    comp_expected = None
    comps = [c for c in [sc.get("feature_schema_hash"), sc.get("config_hash"), sc.get("corpus_hash"), sc.get("dataset_manifest_hash")] if c]
    if comps:
        comp_expected = hashlib.sha256("|".join(comps).encode("utf-8")).hexdigest()
    if sc.get("composite_provenance_hash") != comp_expected:
        _fail("composite_provenance_hash mismatch")

    # Optional signature verification
    if sc.get("signature"):
        pub_path = Path("metadata/sidecar_signing_public_key.pem")
        if not pub_path.exists():
            _fail("signature present but public key missing")
        try:
            from cryptography.hazmat.primitives.asymmetric import ed25519  # type: ignore
            from cryptography.hazmat.primitives import serialization  # type: ignore
            pub_key = serialization.load_pem_public_key(pub_path.read_bytes())
            sig_b = base64.b64decode(sc["signature"])
            sig_target = dict(sc)
            # Exclude only signature (hash already validated separately)
            sig_target.pop("signature", None)
            # Canonicalize with same rules
            try:
                from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey  # type: ignore
                if isinstance(pub_key, Ed25519PublicKey):
                    pub_key.verify(sig_b, _canonical(sig_target))
                else:
                    _fail("Unsupported public key type for signature")
            except Exception as _e:  # pragma: no cover
                _fail(f"signature verification failed: {_e}")
        except Exception as e:
            _fail(f"signature verification failed: {e}")

    sig_present = bool(sc.get("signature"))
    print(json.dumps({"status": "ok", "sidecar_hash": sidecar_hash_recorded, "signature": sig_present}))


def main():
    ap = argparse.ArgumentParser(description="Validate a model sidecar JSON")
    ap.add_argument("--sidecar", required=True, help="Path to sidecar JSON")
    args = ap.parse_args()
    validate(args.sidecar)


if __name__ == "__main__":  # pragma: no cover
    main()