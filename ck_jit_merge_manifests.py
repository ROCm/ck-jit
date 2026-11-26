#!/usr/bin/env python3
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# ck_jit_merge_manifests.py — merge several installed ck_jit_manifest.json
# files (one per `ck_jit_build.py full --install-dir` run) into one.
#
# For when several builds share ONE lib/ck_jit/ sidecar -- e.g. a consumer
# that builds one AITER library pair per GPU arch family into the same
# install dir: each run rewrites the sidecar's ck_jit_manifest.json for its
# own blobs, so the caller sets each copy aside and merges them with this.
# The runtime never reads the installed manifest (it uses the one compiled
# into each .so, ck_jit_manifest_embedded.h); ck_jit_prebuild.py does, and
# filters blob entries by --arch against the arch-family suffix in each blob
# filename, so blob names are expected to be disjoint across the inputs.
#
# Rules:
#   * byte-identical entries (e.g. an "api" entry common to all builds) are
#     kept once;
#   * two "blob" entries with the same name but different content (two builds
#     that both emit e.g. *_gfx9.cpp blobs with different --offload-arch) are
#     an ERROR -- a shared sidecar cannot tell those blobs apart.
#
# Usage:
#   python3 ck_jit_merge_manifests.py --output lib/ck_jit/ck_jit_manifest.json \
#       build_a/ck_jit_manifest.json build_b/ck_jit_manifest.json ...

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ck_jit_utils import load_manifest_json, write_manifest_json  # noqa: E402

_TAG = "[CK-JIT-MERGE]"


def merge_manifests(paths):
    """
    Return the merged entry list for the manifests at *paths*.
    Raises ValueError on two blob entries with the same name but different
    content.
    """
    merged = []
    seen = set()          # serialized entries already kept
    blob_owner = {}       # blob name -> path it came from
    for path in paths:
        for entry in load_manifest_json(path):
            serialized = json.dumps(entry, separators=(",", ":"), sort_keys=True)
            if serialized in seen:
                continue
            if entry.get("kind") == "blob":
                name = entry.get("name")
                if name in blob_owner:
                    raise ValueError(
                        f"blob '{name}' appears in both {blob_owner[name]} and {path} "
                        "with different content (compile flags differ). Two builds "
                        "that emit the same blob name cannot share one ck_jit/ sidecar; "
                        "build only one GPU arch per CK blob family into it."
                    )
                blob_owner[name] = path
            seen.add(serialized)
            merged.append(entry)
    return merged


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Merge installed ck_jit_manifest.json files into one.")
    ap.add_argument("--output", required=True, help="Merged manifest to write.")
    ap.add_argument("inputs", nargs="+", metavar="MANIFEST",
                    help="Installed ck_jit_manifest.json files to merge.")
    args = ap.parse_args(argv)
    try:
        merged = merge_manifests(args.inputs)
    except ValueError as exc:
        print(f"{_TAG} ERROR: {exc}", file=sys.stderr)
        return 1
    write_manifest_json(args.output, merged)
    print(f"{_TAG} Merged {len(args.inputs)} manifests -> {len(merged)} entries in {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
