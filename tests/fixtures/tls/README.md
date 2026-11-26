Public test-only CA, localhost certificate, and PKCS#8 P-256 private key for in-memory
TLS handshakes. The certificate covers `localhost` and lasts 100 years from
2026-11-13. This fixed private key is intentionally public and has no use outside
the test. The CA signing key was discarded after generating the fixture.
