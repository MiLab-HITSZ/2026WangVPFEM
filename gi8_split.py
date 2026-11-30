"""Export and read the eight GenImage evaluation groups with stable per-image crops."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import tempfile

from config import MAN_SHA, SCORES, require

FORMAT = "VPFEM-GI8-v1"


def _crop_seed(key):
    return int.from_bytes(hashlib.sha256(("42|" + key).encode("utf-8")).digest()[:4], "little")


def _read_checked(path, expected_sha):
    if not isinstance(expected_sha, str) or len(expected_sha) != 64 or any(
        c not in "0123456789abcdef" for c in expected_sha
    ):
        raise ValueError("The expected SHA-256 must be 64 lower-case hex digits.")
    require(Path(path), expected_sha)
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def _source_path(key):
    if not isinstance(key, str) or not key.startswith("/") or key.startswith("//") or "\0" in key:
        raise ValueError("Expected an absolute POSIX source path.")
    p = PurePosixPath(key)
    if ".." in p.parts or not p.name:
        raise ValueError(f"Unsafe source path: {key!r}")
    return p


def _relative(key):
    if not isinstance(key, str) or not key or any(c in key for c in ("\\", "\0")):
        raise ValueError("Expected a relative POSIX image path.")
    p = PurePosixPath(key)
    if p.is_absolute() or PureWindowsPath(key).drive or any(s in ("", ".", "..") for s in key.split("/")):
        raise ValueError(f"Unsafe relative image path: {key!r}")
    return p


def _local_root(root):
    if root is None:
        raise ValueError("Provide the data directory.")
    p = Path(root).expanduser()
    if ".." in p.parts or not p.is_dir():
        raise ValueError(f"Not a valid existing data directory: {p}")
    return p.absolute()


def _validate(groups, convert):
    if not isinstance(groups, dict) or set(groups) != set(SCORES):
        raise ValueError("Expected all eight named GenImage groups.")
    result = {}
    for g, rows in groups.items():
        total = SCORES[g][1]
        if not isinstance(rows, list) or len(rows) != total:
            raise ValueError(f"{g}: expected {total} entries.")
        records, seen = [], set()
        positives = 0
        for row in rows:
            if not isinstance(row, list) or len(row) < 2 or type(row[1]) is not int or row[1] not in (0, 1):
                raise ValueError(f"{g}: invalid image row or label.")
            item = convert(row)
            if item[0] in seen:
                raise ValueError(f"{g}: duplicate image path: {item[0]}")
            seen.add(item[0])
            positives += item[1]
            records.append(item)
        if positives * 2 != total:
            raise ValueError(f"{g}: expected equal real and fake counts.")
        result[g] = records
    return result


def standard_groups(manifest, old_root=None, new_root=None):
    """Use the pinned server manifest. Optional paired roots remap file access only."""
    if (old_root is None) != (new_root is None):
        raise ValueError("--old-root and --new-root must be supplied together.")
    old = None if old_root is None else _source_path(os.fspath(old_root).rstrip("/") or "/")
    new = None if new_root is None else _local_root(new_root)

    def convert(row):
        key, label = row[:2]
        p = _source_path(key)
        if old is not None:
            p = new / _relative(p.relative_to(old).as_posix())
        return str(p), label, _crop_seed(key)

    return _validate(_read_checked(manifest, MAN_SHA)["eval_groups"], convert)


def portable_groups(manifest, root, expected_sha):
    """Use a published split digest and the local directory containing its relative paths."""
    root = _local_root(root)
    obj = _read_checked(manifest, expected_sha)
    if not isinstance(obj, dict) or set(obj) != {"format", "groups"} or obj["format"] != FORMAT:
        raise ValueError("Not a VPFEM-GI8-v1 split.")

    def convert(row):
        if len(row) != 3 or type(row[2]) is not int or not 0 <= row[2] < (1 << 32):
            raise ValueError("Invalid crop seed.")
        return str(root / _relative(row[0])), row[1], row[2]

    return _validate(obj["groups"], convert)


def export_split(manifest, output, root=None):
    """Write a publication copy with only relative evaluation paths, labels, and crop seeds."""
    groups = standard_groups(manifest)
    if root is None:
        root = os.path.commonpath([item[0] for records in groups.values() for item in records])
    root = _source_path(os.fspath(root).rstrip("/") or "/")
    if str(root) in ("/home", "/Users", "/mnt", "/mnt/data", "/srv", "/var", "/data/home") or (
        len(root.parts) == 3 and root.parts[1] in ("home", "Users")
    ):
        raise ValueError("The common prefix is too broad for publication. Set --root to the dataset directory.")
    portable = {
        g: [[_relative(PurePosixPath(key).relative_to(root).as_posix()).as_posix(), label, seed]
            for key, label, seed in records]
        for g, records in groups.items()
    }
    payload = (json.dumps({"format": FORMAT, "groups": portable}, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_bytes(payload)
        os.link(tmp, output)  # Do not replace an existing split.
    finally:
        tmp.unlink(missing_ok=True)
    digest = hashlib.sha256(payload).hexdigest()
    print("DATA_ROOT", root)
    print("SPLIT_SHA256", digest)
    print("TEST_RECORDS", sum(map(len, portable.values())), "GROUPS", len(portable))
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, help="Prefix to remove; defaults to the common image directory.")
    args = parser.parse_args()
    try:
        export_split(args.manifest, args.output, args.root)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Split export failed: {exc}\n")
