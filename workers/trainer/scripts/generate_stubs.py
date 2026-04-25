"""Generate gRPC stubs from proto/crucible-trainer-v1.proto.

Run from the `workers/trainer` directory::

    python scripts/generate_stubs.py

Writes into ``src/crucible_trainer/generated/``. That directory is
gitignored — the proto file is the single source of truth and CI
regenerates on every run.

Import shape after generation::

    from crucible_trainer.generated import crucible_trainer_v1_pb2
    from crucible_trainer.generated import crucible_trainer_v1_pb2_grpc
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path


THIS_DIR = Path(__file__).resolve().parent
WORKER_ROOT = THIS_DIR.parent
REPO_ROOT = WORKER_ROOT.parent.parent

PROTO_FILE = REPO_ROOT / "proto" / "crucible-trainer-v1.proto"
OUT_DIR = WORKER_ROOT / "src" / "crucible_trainer" / "generated"
INIT_FILE = OUT_DIR / "__init__.py"


def main() -> int:
    if not PROTO_FILE.is_file():
        print(f"error: proto file not found at {PROTO_FILE}", file=sys.stderr)
        return 1

    # Preserve the package-level __init__.py (committed) and strip any
    # stale generated modules so renamed or removed messages don't
    # linger in import space.
    init_backup = INIT_FILE.read_text() if INIT_FILE.is_file() else None
    if OUT_DIR.is_dir():
        for child in OUT_DIR.iterdir():
            if child.name == "__init__.py":
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if init_backup is not None:
        INIT_FILE.write_text(init_backup)

    # protoc via grpcio-tools. `--proto_path` is the proto/ directory;
    # `--python_out` + `--grpc_python_out` target the generated/ pkg.
    # `--pyi_out` ships type stubs alongside — cheap IDE ergonomics.
    cmd = [
        sys.executable,
        "-m",
        "grpc_tools.protoc",
        f"--proto_path={PROTO_FILE.parent}",
        f"--python_out={OUT_DIR}",
        f"--grpc_python_out={OUT_DIR}",
        f"--pyi_out={OUT_DIR}",
        str(PROTO_FILE),
    ]
    print("running:", " ".join(cmd))
    rc = subprocess.run(cmd, check=False).returncode
    if rc != 0:
        return rc

    # grpcio-tools' two warts we have to patch:
    #
    # 1. It *may* emit filenames with dashes (e.g. `foo-bar_pb2.py`)
    #    which are invalid Python module names. Recent versions rewrite
    #    dashes to underscores themselves, but older runners don't — so
    #    we handle both cases defensively.
    # 2. Even with clean names, the emitted `_pb2_grpc.py` module uses
    #    a flat `import foo_pb2` instead of `from . import foo_pb2`,
    #    which breaks when `generated/` is a sub-package. Rewrite it.
    renamed = _rewrite_dashes(OUT_DIR)
    patched = _rewrite_flat_imports(OUT_DIR)
    print(
        f"rewrote {renamed} dash-named file(s) + patched {patched} flat import(s)"
    )
    return 0


def _rewrite_flat_imports(out_dir: Path) -> int:
    """Turn ``import crucible_trainer_v1_pb2`` into
    ``from . import crucible_trainer_v1_pb2`` inside every generated
    ``_pb2_grpc.py``. Without this, the module can't be imported as a
    sub-package (the flat name isn't on sys.path).
    """
    patched = 0
    for entry in out_dir.iterdir():
        if not entry.name.endswith("_pb2_grpc.py"):
            continue
        text = entry.read_text()
        new = re.sub(
            r"^import (\w+_pb2) as (\w+)$",
            r"from . import \1 as \2",
            text,
            flags=re.MULTILINE,
        )
        if new != text:
            entry.write_text(new)
            patched += 1
    return patched


def _rewrite_dashes(out_dir: Path) -> int:
    """Rename ``*-*.py*`` → ``*_*.py*`` and fix intra-module imports.

    protoc uses the proto filename verbatim, so a file named
    ``crucible-trainer-v1.proto`` produces ``crucible-trainer-v1_pb2.py``.
    Python can't import a module with dashes in the name; rename both
    the files and the `import ... _pb2 as ..._pb2` lines inside the
    generated `_pb2_grpc.py` so the resulting package is importable.
    """
    renamed = 0
    name_map: dict[str, str] = {}

    # Two passes: rename files first so the intra-module import
    # rewrite has the final names to target.
    for entry in list(out_dir.iterdir()):
        if entry.is_file() and "-" in entry.name:
            new = entry.with_name(entry.name.replace("-", "_"))
            entry.rename(new)
            # Record the pair of module-stem mappings so we can patch
            # any internal references — e.g. `crucible-trainer-v1_pb2`
            # → `crucible_trainer_v1_pb2`. Also handle the .pyi twin.
            for suffix in ("_pb2", "_pb2_grpc"):
                stem_old = entry.name.split(".")[0]
                if stem_old.endswith(suffix):
                    stem_new = stem_old.replace("-", "_")
                    name_map[stem_old] = stem_new
            renamed += 1

    # Patch import statements inside the generated .py / .pyi files.
    for entry in out_dir.iterdir():
        if not entry.is_file() or entry.suffix not in {".py", ".pyi"}:
            continue
        text = entry.read_text()
        patched = text
        for old, new in name_map.items():
            patched = re.sub(re.escape(old), new, patched)
        if patched != text:
            entry.write_text(patched)
            renamed += 1

    return renamed


if __name__ == "__main__":
    raise SystemExit(main())
