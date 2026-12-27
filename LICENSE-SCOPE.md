# License scope

The root [`LICENSE`](LICENSE) file is the Server Side Public License, version 1 (SSPL-1.0). That file is the unmodified SSPL text; this note records which directories use a different outbound license.

## Apache-2.0

These directories are licensed under the Apache License, Version 2.0. Each contains its own `LICENSE` file with the Apache-2.0 text:

- [`proto/`](proto/)
- [`integrations/python-client/`](integrations/python-client/) (`hypergraph-client`)
- [`integrations/langchain/`](integrations/langchain/) (`langchain-hypergraph`)
- [`integrations/llamaindex/`](integrations/llamaindex/) (`llama-index-hypergraph`)
- [`integrations/vercel-ai-sdk/`](integrations/vercel-ai-sdk/) (`@temporal-hypergraph/sdk`)

## SSPL-1.0

The engine crates, PyO3 bindings, KV-cache store and offloader, evaluation package, Docker image, and other paths not listed above remain under the root [`LICENSE`](https://github.com/Divyansh151005/Temporal-Hypergraph-Engine/blob/main/LICENSE) (SSPL-1.0), unless a file in that path states otherwise.

This note is a directory map. The applicable license text governs.
