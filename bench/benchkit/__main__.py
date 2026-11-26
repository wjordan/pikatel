"""Read-only verification of a locked corpus before a benchmark run."""
import argparse
from .corpus import verify_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--data-root", required=True)
    args = parser.parse_args()
    manifest = verify_manifest(args.manifest, args.data_root)
    print(f"{manifest['id']}: verified {len(manifest['files'])} files")


if __name__ == "__main__":
    main()
