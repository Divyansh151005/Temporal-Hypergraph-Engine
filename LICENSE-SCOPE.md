# License scope

The root [`LICENSE`](LICENSE) file is the Business Source License 1.1 (BUSL-1.1). That file contains the BSL 1.1 terms plus this project's Parameters; this note records which directories use a different outbound license.

## Apache-2.0

These directories are licensed under the Apache License, Version 2.0. Each contains its own `LICENSE` file with the Apache-2.0 text:

- [`proto/`](proto/)
- [`integrations/python-client/`](integrations/python-client/) (`hypergraph-client`)
- [`integrations/langchain/`](integrations/langchain/) (`langchain-hypergraph`)
- [`integrations/llamaindex/`](integrations/llamaindex/) (`llama-index-hypergraph`)
- [`integrations/vercel-ai-sdk/`](integrations/vercel-ai-sdk/) (`@temporal-hypergraph/sdk`)

## BUSL-1.1

The engine crates, PyO3 bindings, KV-cache store and offloader, evaluation package, Docker image, and other paths not listed above remain under the root [`LICENSE`](https://github.com/Divyansh151005/Temporal-Hypergraph-Engine/blob/main/LICENSE) (BUSL-1.1), unless a file in that path states otherwise.

BUSL-1.1 applies to releases of the core engine after `2.0.1`. Versions `2.0.0` through `2.0.1` remain under SSPL-1.0 as published. Versions `1.0.1` and earlier remain under `MIT OR Apache-2.0`.

This note is a directory map. The applicable license text governs.

## Release checklist

When cutting `v2.1.0` and each subsequent release tag, stamp the exact `YYYY-MM-DD` Change Date in [`LICENSE`](LICENSE) (four years from that version's publish date) before tagging.
