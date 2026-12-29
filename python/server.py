#!/usr/bin/env python3
"""Compatibility launcher delegating Arkuna's OpenAI HTTP server to
pi_extension/openai-server.ts (Muse-Glimmer-1.5-30B + UDS + tokenizers v1.0).
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    script = root / "pi_extension" / "openai-server.ts"
    node_bin = shutil.which("node")
    if not node_bin:
        sys.stderr.write("[arkuna] Error: node (>=22.19) is required to run pi_extension/openai-server.ts\n")
        sys.exit(1)
    cmd = [node_bin, "--experimental-transform-types", str(script), *sys.argv[1:]]
    os.execvp(node_bin, cmd)


if __name__ == "__main__":
    main()
