"""Generate Ed25519 keypair for sidecar signing (stretch R4).

Outputs:
  metadata/sidecar_signing_private_key.pem (if not exists)  (MODE 600 recommended)
  metadata/sidecar_signing_public_key.pem  (commit this file, keep private key secret)

Idempotent: does nothing if both files already exist.
Dependencies: cryptography
"""
from __future__ import annotations

from pathlib import Path
from cryptography.hazmat.primitives.asymmetric import ed25519
from cryptography.hazmat.primitives import serialization

PRIV_PATH = Path("metadata/sidecar_signing_private_key.pem")
PUB_PATH = Path("metadata/sidecar_signing_public_key.pem")


def main():
    if PRIV_PATH.exists() and PUB_PATH.exists():
        print("Keypair already exists")
        return
    PRIV_PATH.parent.mkdir(parents=True, exist_ok=True)
    private_key = ed25519.Ed25519PrivateKey.generate()
    public_key = private_key.public_key()
    priv_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_bytes = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    PRIV_PATH.write_bytes(priv_bytes)
    PUB_PATH.write_bytes(pub_bytes)
    try:
        import os
        os.chmod(PRIV_PATH, 0o600)
    except Exception:
        pass
    print("Generated Ed25519 keypair")


if __name__ == "__main__":  # pragma: no cover
    main()