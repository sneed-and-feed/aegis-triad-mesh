#!/usr/bin/env bash
# Reproducible offline build script for studio/aegis_swarm_studio.html.
# Compiles studio/wasm_kernel with WASM SIMD128 (+simd128) and embeds the
# compiled .wasm binary directly as base64 into the single-file HTML5 studio.
# Solo-buildable directly from the aegis-triad-mesh repository root (zero parent paths).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WASM_CRATE_DIR="${SCRIPT_DIR}/wasm_kernel"
WASM_OUT="${WASM_CRATE_DIR}/target/wasm32-unknown-unknown/release/aegis_studio_wasm.wasm"
TEMPLATE_HTML="${SCRIPT_DIR}/template.html"
STUDIO_HTML="${1:-${SCRIPT_DIR}/aegis_swarm_studio.html}"

(
  cd "${WASM_CRATE_DIR}"
  RUSTFLAGS="-C target-feature=+simd128" \
    cargo build \
      --target wasm32-unknown-unknown \
      --release
)

python3 - "${WASM_OUT}" "${TEMPLATE_HTML}" "${STUDIO_HTML}" <<'PYEOF'
import base64
import hashlib
import pathlib
import sys

wasm_path = pathlib.Path(sys.argv[1])
tmpl_path = pathlib.Path(sys.argv[2])
out_path = pathlib.Path(sys.argv[3])

wasm_bytes = wasm_path.read_bytes()
assert wasm_bytes[:4] == b"\x00asm", "invalid WASM binary header"
simd_prefix_count = wasm_bytes.count(0xFD)
assert simd_prefix_count > 0, "compiled WASM binary missing 0xFD SIMD128 instructions"

b64 = base64.b64encode(wasm_bytes).decode("ascii")
sha256 = hashlib.sha256(wasm_bytes).hexdigest()

html = tmpl_path.read_text(encoding="utf-8")
html = html.replace("{{WASM_SIMD128_BASE64}}", b64)
html = html.replace("{{WASM_BYTES_LEN}}", str(len(wasm_bytes)))
html = html.replace("{{WASM_SHA256_SHORT}}", sha256[:16])
html = html.replace("{{WASM_SIMD_OPCODE_COUNT}}", str(simd_prefix_count))

out_path.write_text(html, encoding="utf-8", newline="\n")
print(
    f"Built {out_path.name}: embedded {len(wasm_bytes)} B WASM SIMD128 "
    f"(sha256={sha256[:16]}..., simd_0xfd_bytes={simd_prefix_count}, html={out_path.stat().st_size} B)"
)
PYEOF
