#!/usr/bin/env bash
# Regenerates the committed client stubs from proto/hypergraph_service.proto.
#
#   scripts/gen_protos.sh            # Python + TypeScript
#   scripts/gen_protos.sh python     # Python only
#   scripts/gen_protos.sh ts         # TypeScript only
#
# Python needs `grpcio-tools`; TypeScript needs `npm ci` in
# integrations/vercel-ai-sdk (it provides ts-proto).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROTO_DIR="$ROOT/proto"
PROTO="$PROTO_DIR/hypergraph_service.proto"
PYTHON="${PYTHON:-python3}"
TARGET="${1:-all}"

gen_python() {
  local out="$ROOT/integrations/python-client/src/hypergraph_client/_proto"
  mkdir -p "$out"
  rm -f "$out"/hypergraph_service_pb2*.py "$out"/hypergraph_service_pb2*.pyi
  "$PYTHON" -m grpc_tools.protoc -I"$PROTO_DIR" \
    --python_out="$out" --pyi_out="$out" --grpc_python_out="$out" "$PROTO"
  # grpc_tools emits a top-level import; make it package-relative.
  "$PYTHON" - "$out/hypergraph_service_pb2_grpc.py" <<'EOF'
import pathlib, sys
path = pathlib.Path(sys.argv[1])
text = path.read_text()
text = text.replace(
    "import hypergraph_service_pb2 as hypergraph__service__pb2",
    "from . import hypergraph_service_pb2 as hypergraph__service__pb2",
)
path.write_text(text)
EOF
  echo "python stubs -> $out"
}

gen_ts() {
  local pkg="$ROOT/integrations/vercel-ai-sdk"
  local out="$pkg/src/generated"
  local plugin="$pkg/node_modules/.bin/protoc-gen-ts_proto"
  if [[ ! -x "$plugin" ]]; then
    echo "missing $plugin; run 'npm ci' in $pkg first" >&2
    exit 1
  fi
  mkdir -p "$out"
  rm -f "$out"/*.ts
  "$PYTHON" -m grpc_tools.protoc -I"$PROTO_DIR" \
    --plugin=protoc-gen-ts_proto="$plugin" \
    --ts_proto_out="$out" \
    --ts_proto_opt=outputServices=grpc-js,esModuleInterop=true,env=node,forceLong=number,useOptionals=messages,importSuffix=.js \
    "$PROTO"
  # Nanosecond belief timestamps exceed Number.MAX_SAFE_INTEGER; keep those
  # int64 fields as decimal strings instead of forceLong=number.
  "$PYTHON" - "$out/hypergraph_service.ts" <<'EOF'
import pathlib, sys
path = pathlib.Path(sys.argv[1])
text = path.read_text()
# Field types
text = text.replace(
    """  recordedAtNs?:
    | number
    | undefined;""",
    """  recordedAtNs?:
    | string
    | undefined;""",
)
text = text.replace("supersededAtNs?: number | undefined;", "supersededAtNs?: string | undefined;")
text = text.replace("knownAtNs?: number | undefined;", "knownAtNs?: string | undefined;")
text = text.replace(
    "message.recordedAtNs = longToNumber(reader.int64());",
    "message.recordedAtNs = reader.int64().toString();",
)
text = text.replace(
    "message.supersededAtNs = longToNumber(reader.int64());",
    "message.supersededAtNs = reader.int64().toString();",
)
text = text.replace(
    "message.knownAtNs = longToNumber(reader.int64());",
    "message.knownAtNs = reader.int64().toString();",
)
text = text.replace(
    """      recordedAtNs: isSet(object.recordedAtNs)
        ? globalThis.Number(object.recordedAtNs)
        : isSet(object.recorded_at_ns)
        ? globalThis.Number(object.recorded_at_ns)
        : undefined,""",
    """      recordedAtNs: isSet(object.recordedAtNs)
        ? globalThis.String(object.recordedAtNs)
        : isSet(object.recorded_at_ns)
        ? globalThis.String(object.recorded_at_ns)
        : undefined,""",
)
text = text.replace(
    """      supersededAtNs: isSet(object.supersededAtNs)
        ? globalThis.Number(object.supersededAtNs)
        : isSet(object.superseded_at_ns)
        ? globalThis.Number(object.superseded_at_ns)
        : undefined,""",
    """      supersededAtNs: isSet(object.supersededAtNs)
        ? globalThis.String(object.supersededAtNs)
        : isSet(object.superseded_at_ns)
        ? globalThis.String(object.superseded_at_ns)
        : undefined,""",
)
text = text.replace(
    """      knownAtNs: isSet(object.knownAtNs)
        ? globalThis.Number(object.knownAtNs)
        : isSet(object.known_at_ns)
        ? globalThis.Number(object.known_at_ns)
        : undefined,""",
    """      knownAtNs: isSet(object.knownAtNs)
        ? globalThis.String(object.knownAtNs)
        : isSet(object.known_at_ns)
        ? globalThis.String(object.known_at_ns)
        : undefined,""",
)
text = text.replace("obj.recordedAtNs = Math.round(message.recordedAtNs);", "obj.recordedAtNs = message.recordedAtNs;")
text = text.replace("obj.supersededAtNs = Math.round(message.supersededAtNs);", "obj.supersededAtNs = message.supersededAtNs;")
text = text.replace("obj.knownAtNs = Math.round(message.knownAtNs);", "obj.knownAtNs = message.knownAtNs;")
path.write_text(text)
EOF
  echo "typescript stubs -> $out"
}

case "$TARGET" in
  python) gen_python ;;
  ts) gen_ts ;;
  all) gen_python; gen_ts ;;
  *) echo "usage: $0 [python|ts|all]" >&2; exit 2 ;;
esac
