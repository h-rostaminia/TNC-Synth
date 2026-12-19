"""Check selected manuscript results against an external project archive."""
import argparse
import hashlib
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis.inputs import SHA256
from analysis.holdout import familiar, unseen
from analysis.shop import dispatch, withdrawal


def collect(root):
    """Read only allowlisted files. Ignore alternate runs unless they match exactly."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a directory containing the archived project.")
    found = {}
    aliases = {n.lower(): n for n in SHA256 if "/" not in n}

    def read(name, path):
        if name in found or path.is_symlink() or not path.is_file():
            return
        if path.stat().st_size > 16 * 1024 * 1024:
            return
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == SHA256[name]:
            found[name] = data

    for name in SHA256:
        if "/" in name:
            path = root / name
            if not any((root / p).is_symlink() for p in Path(name).parents):
                read(name, path)

    def visit(folder, depth):
        for path in folder.iterdir():
            if path.is_symlink() or path.name.startswith("."):
                continue
            name = re.sub(r" *\(\d+\)(?=\.[^.]+$)", "", path.name.lower())
            if name in aliases:
                read(aliases[name], path)
            elif depth < 8 and path.is_dir() and path.name != "__pycache__":
                if depth == 0 and path.name != "experiments_v2":
                    continue
                if depth == 1 and path.name not in {"round3", "round5", "round7"}:
                    continue
                visit(path, depth + 1)

    visit(root, 0)
    missing = sorted(SHA256.keys() - found.keys())
    if missing:
        raise ValueError("Missing or different inputs: " + ", ".join(missing))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="original project directory outside this repository")
    try:
        inputs = collect(parser.parse_args().archive)
        print(f"External inputs verified: {len(inputs)}/{len(SHA256)}")
        familiar(inputs)
        unseen(inputs)
        dispatch(inputs)
        withdrawal(inputs)
    except OSError as exc:
        raise SystemExit(f"Cannot read the archive ({type(exc).__name__}).") from None
    except ValueError as exc:
        raise SystemExit(f"Check stopped: {exc}") from None
    print("Selected result checks passed.")


if __name__ == "__main__":
    main()
