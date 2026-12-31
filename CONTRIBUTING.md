# Contributing

Thanks for your interest in the Temporal Hypergraph Engine. Bug reports, benchmark critiques and pull requests are all welcome.

## Reporting issues

Open a GitHub issue with the engine version (hypergraph-server --version, or the package version from pip show / npm ls), your platform, and a minimal reproduction. For benchmark disputes, include the exact command line and the JSON output.

## Development setup

You need the Rust toolchain pinned in rust-toolchain.toml, Python 3.10+, and Node.js (version in integrations/vercel-ai-sdk/.nvmrc).

The checks below are the ones CI runs, so run them before opening a pull request:

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# TypeScript SDK
cd integrations/vercel-ai-sdk && npm ci && npm run build && npx tsc --noEmit && npm test
```

Changes to the WAL or the concurrency code in engine-core are also checked in CI under Miri, Loom and the WAL corruption suites (see .github/workflows/engine-validation.yml).

## Pull requests

- Keep each pull request focused on one change, and add tests for any behavior change.
- Performance claims need a reproducible benchmark command and before/after numbers.
- Do not bump versions in pull requests; versions are bumped at release time.

## Contributor License Agreement (CLA)

All external contributors must agree to a CLA. You retain the copyright to your contribution, but you grant the project a perpetual, irrevocable license to use, modify, distribute, and sublicense the contribution. This grant exists strictly so the project can maintain its dual-licensing model (BUSL-1.1 for releases after 2.0.1, historical SSPL-1.0 for 2.0.0–2.0.1, alongside commercial licenses) and stay commercially viable in the future.

The project uses [cla-assistant](https://cla-assistant.io/). When you open your first pull request, it automatically comments with a link to the CLA; sign it once with your GitHub account and the check passes for that and all future pull requests. Pull requests from external contributors cannot be merged until the CLA has been signed.

## License

The repository uses more than one outbound license. See [LICENSE-SCOPE.md](LICENSE-SCOPE.md).

- Contributions that change only proto/, integrations/python-client/, integrations/langchain/, integrations/llamaindex/, or integrations/vercel-ai-sdk/ are outbound under Apache-2.0, matching those directories.
- Contributions that change the engine crates, PyO3 bindings, KV offloader, evaluation package, or other paths covered by the root [LICENSE](LICENSE) remain under BUSL-1.1.

The Contributor License Agreement above still applies. Its existing grant is unchanged: you retain copyright, and you grant the project a perpetual, irrevocable license to use, modify, distribute, and sublicense the contribution so the project can maintain dual licensing of the BUSL-1.1 core (BUSL-1.1 alongside commercial licenses; previously published v2.0.0–v2.0.1 releases remain under SSPL-1.0). This file does not restate or replace the CLA text hosted by cla-assistant. A lawyer should review how that grant interacts with Apache-2.0 outbound licensing for the client directories, and how the off-repo CLA Gist text interacts with the core engine's current BUSL-1.1 outbound license.

See the Licensing section of the [README](README.md#licensing-and-commercial-use) for what the current licenses mean in practice.
