"""Engine-independent fixture and corpus contracts; no database imports or build steps."""
from .corpus import load_manifest, sha256_file, verify_manifest
from .metrics import read_fixture, write_fixture

from .synthetic import generate_metrics

__all__ = ["load_manifest", "sha256_file", "verify_manifest", "read_fixture", "write_fixture", "generate_metrics"]
