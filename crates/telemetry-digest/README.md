# telemetry digest

Streaming SHA-256, HMAC-SHA256, and hexadecimal encoding shared by storage and codecs.
No dependencies. Signing policy and request canonicalization stay with the storage adapter.

```sh
cargo test --release -p telemetry-digest --manifest-path rs/Cargo.toml
```

`Sha256::{new, update, finish}` hashes streaming inputs. `sha256`, `sha256_hex`, and
`hmac_sha256` accept complete byte slices. Internal workspace crate; not published.
