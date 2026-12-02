"""On-disk dataset format, manifest and loaders.

Layout::

    <root>/manifest.json
    <root>/<family>/<split>/<name>.npz         Instance  (Instance.save_npz)
    <root>/<family>/<split>/<name>.pool.npz    SolutionPool (optional, SolutionPool.save)

``name`` is ``Instance.name``.  Splits are by instance identity (disjoint seed
ranges for train / val / test). Different solutions of one instance never
straddle splits because they live in that instance's single pool file.

Manifest (``format_version`` 1)::

    {"format_version": 1, "created": <iso>, "updated": <iso>,
     "families": {
        "<family>": {
            "generator": {...},          # generator module / preset / parameters (merged on update)
            "harvest": {...},            # harvest_pool settings (merged on update)
            "splits": {"<split>": {"names": [...], "seeds": [...] | None, "extra": {...}}}}}}

All writes go to a temporary sibling file followed by ``os.replace`` (atomic on
POSIX), and manifest read-modify-write cycles hold an advisory ``fcntl`` lock on
``<root>/.manifest.lock``, which makes concurrent generation workers on one host
"safe enough" (a lost update is impossible, but on file systems without working
locks two writers may still race, which is why callers should batch updates).
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import tempfile
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from cgmde.instance import Instance
from cgmde.data.pool import SolutionPool

MANIFEST_NAME = "manifest.json"
MANIFEST_FORMAT_VERSION = 1
LOCK_NAME = ".manifest.lock"
POOL_SUFFIX = ".pool.npz"
INST_SUFFIX = ".npz"
DEFAULT_SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------------------
def json_safe(obj: Any) -> Any:
    """Recursively convert numpy scalars / arrays, tuples, sets and Paths into
    plain JSON types (dict keys become str).  Floats (including inf / nan) are kept."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (Path, os.PathLike)):
        return os.fspath(obj)
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return str(obj)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _atomic_write_text(path: str | os.PathLike, text: str) -> None:
    path = os.fspath(path)
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


@contextmanager
def _manifest_lock(root: str | os.PathLike) -> Iterator[None]:
    """Advisory exclusive lock on ``<root>/.manifest.lock`` (no-op where fcntl is missing)."""
    root = os.fspath(root)
    os.makedirs(root, exist_ok=True)
    try:
        import fcntl
    except ImportError:                                   # pragma: no cover (non-POSIX)
        yield
        return
    with open(os.path.join(root, LOCK_NAME), "a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


# ---------------------------------------------------------------------------
def split_dir(root: str | os.PathLike, family: str, split: str) -> Path:
    return Path(root) / family / split


def instance_path(root: str | os.PathLike, family: str, split: str, name: str) -> Path:
    """``<root>/<family>/<split>/<name>.npz``."""
    return split_dir(root, family, split) / f"{name}{INST_SUFFIX}"


def pool_path(root: str | os.PathLike, family: str, split: str, name: str) -> Path:
    """``<root>/<family>/<split>/<name>.pool.npz``."""
    return split_dir(root, family, split) / f"{name}{POOL_SUFFIX}"


def _atomic_save_npz(path: Path, saver) -> None:
    """Run ``saver(tmp_path)`` (which writes an ``.npz``) on a sibling temp file, then rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".tmp-{path.stem}-", suffix=".npz", dir=str(path.parent))
    os.close(fd)
    try:
        saver(tmp)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_instance(root: str | os.PathLike, family: str, split: str, inst: Instance,
                   pool: SolutionPool | None = None, overwrite: bool = True) -> tuple[Path, Path | None]:
    """Write `inst` (and `pool` if given) under ``<root>/<family>/<split>/`` as
    ``<inst.name>.npz`` / ``<inst.name>.pool.npz``.

    Guarantees: both files are written atomically (temp + rename). The manifest is
    NOT touched (use :func:`update_manifest`, batched per split). With
    ``overwrite=False`` an existing instance file raises ``FileExistsError`` before
    anything is written.  If `pool` is None a stale pool file of the same name is
    removed so that instance and pool never disagree.  Returns the two paths
    (pool path ``None`` when no pool was written).
    """
    if not inst.name or any(ch in inst.name for ch in "/\\"):
        raise ValueError(f"instance name {inst.name!r} is not a valid file stem")
    if pool is not None and pool.n_vars != inst.n and len(pool) > 0:
        raise ValueError(f"pool has {pool.n_vars} variables but the instance has {inst.n}")
    ip = instance_path(root, family, split, inst.name)
    pp = pool_path(root, family, split, inst.name)
    if not overwrite and ip.exists():
        raise FileExistsError(str(ip))
    _atomic_save_npz(ip, inst.save_npz)
    if pool is not None:
        pool.save(pp)
        return ip, pp
    if pp.exists():
        pp.unlink()
    return ip, None


def read_instance(root: str | os.PathLike, family: str, split: str,
                  name: str) -> tuple[Instance, SolutionPool | None]:
    """Load one instance and its pool (``None`` if no pool file exists)."""
    inst = Instance.load_npz(str(instance_path(root, family, split, name)))
    pp = pool_path(root, family, split, name)
    pool = SolutionPool.load(pp) if pp.exists() else None
    return inst, pool


# ---------------------------------------------------------------------------
def empty_manifest() -> dict:
    now = _now()
    return {"format_version": MANIFEST_FORMAT_VERSION, "created": now, "updated": now, "families": {}}


def read_manifest(root: str | os.PathLike) -> dict:
    """The manifest of `root`, or a fresh empty one if the file does not exist.
    Raises ``ValueError`` on an unsupported ``format_version``."""
    p = Path(root) / MANIFEST_NAME
    if not p.exists():
        return empty_manifest()
    with open(p, "r", encoding="utf-8") as fh:
        m = json.load(fh)
    if int(m.get("format_version", 0)) != MANIFEST_FORMAT_VERSION:
        raise ValueError(f"unsupported manifest format_version {m.get('format_version')!r} in {p}")
    m.setdefault("families", {})
    return m


def write_manifest(root: str | os.PathLike, manifest: dict) -> Path:
    """Atomically write `manifest` to ``<root>/manifest.json`` (sets ``updated``).
    The caller is responsible for holding the lock when doing read-modify-write.
    :func:`update_manifest` does that for you."""
    manifest = dict(manifest)
    manifest.setdefault("format_version", MANIFEST_FORMAT_VERSION)
    manifest.setdefault("created", _now())
    manifest["updated"] = _now()
    p = Path(root) / MANIFEST_NAME
    _atomic_write_text(p, json.dumps(json_safe(manifest), indent=1, sort_keys=False))
    return p


def _merge(dst: dict, src: dict | None) -> dict:
    if src:
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                dst[k] = _merge(dict(dst[k]), v)
            else:
                dst[k] = v
    return dst


def update_manifest(root: str | os.PathLike, family: str, split: str | None = None,
                    names: list[str] | None = None, seeds: list[int] | None = None,
                    generator: dict | None = None, harvest: dict | None = None,
                    extra: dict | None = None, replace_names: bool = False) -> dict:
    """Read-modify-write the manifest under the lock and return the new manifest.

    Guarantees: the family entry is created if missing. `generator` / `harvest`
    are deep-merged into the family's dicts (existing keys not mentioned are kept).
    When `split` is given, `names` are appended in order without duplicates
    (``replace_names=True`` replaces the list), `seeds` likewise (kept aligned with
    the names only if the caller passes them together), and `extra` is merged
    into the split's ``extra`` dict.  Nothing else in the manifest is modified.
    """
    with _manifest_lock(root):
        m = read_manifest(root)
        fam = m["families"].setdefault(family, {"generator": {}, "harvest": {}, "splits": {}})
        fam.setdefault("generator", {})
        fam.setdefault("harvest", {})
        fam.setdefault("splits", {})
        _merge(fam["generator"], json_safe(generator) if generator else None)
        _merge(fam["harvest"], json_safe(harvest) if harvest else None)
        if split is not None:
            sp = fam["splits"].setdefault(split, {"names": [], "seeds": None, "extra": {}})
            sp.setdefault("names", [])
            sp.setdefault("extra", {})
            if names is not None:
                new = [str(n) for n in names]
                if replace_names:
                    sp["names"] = list(dict.fromkeys(new))
                else:
                    sp["names"] = list(dict.fromkeys(list(sp["names"]) + new))
            if seeds is not None:
                new_s = [int(s) for s in seeds]
                old_s = [] if (replace_names or sp.get("seeds") is None) else list(sp["seeds"])
                sp["seeds"] = list(dict.fromkeys(old_s + new_s))
            _merge(sp["extra"], json_safe(extra) if extra else None)
        write_manifest(root, m)
        return m


def manifest_names(root: str | os.PathLike, family: str, split: str) -> list[str] | None:
    """Names listed in the manifest for (family, split), or ``None`` if absent."""
    m = read_manifest(root)
    try:
        return list(m["families"][family]["splits"][split]["names"])
    except KeyError:
        return None


def scan_names(root: str | os.PathLike, family: str, split: str) -> list[str]:
    """Instance names found on disk under ``<root>/<family>/<split>`` (sorted)."""
    d = split_dir(root, family, split)
    if not d.is_dir():
        return []
    names = [p.name[:-len(INST_SUFFIX)] for p in d.iterdir()
             if p.name.endswith(INST_SUFFIX) and not p.name.endswith(POOL_SUFFIX) and not p.name.startswith(".")]
    return sorted(names)


def list_families(root: str | os.PathLike) -> list[str]:
    """Families in the manifest, plus family directories on disk (sorted, unique)."""
    fams = set(read_manifest(root).get("families", {}).keys())
    r = Path(root)
    if r.is_dir():
        fams.update(p.name for p in r.iterdir() if p.is_dir() and not p.name.startswith("."))
    return sorted(fams)


def list_splits(root: str | os.PathLike, family: str) -> list[str]:
    """Splits of `family` (manifest plus split directories on disk), in the order
    train, val, test first and any others sorted after them."""
    sp = set(read_manifest(root).get("families", {}).get(family, {}).get("splits", {}).keys())
    d = Path(root) / family
    if d.is_dir():
        sp.update(p.name for p in d.iterdir() if p.is_dir() and not p.name.startswith("."))
    return [s for s in DEFAULT_SPLITS if s in sp] + sorted(s for s in sp if s not in DEFAULT_SPLITS)


# ---------------------------------------------------------------------------
class Dataset:
    """One (family, split) of a dataset root with lazy, bounded per-instance caching.

    ``names`` come from the manifest when it lists the split, otherwise from a
    directory scan (sorted). ``len(ds)`` is their count. ``ds.load(i)`` /
    ``ds[i]`` return ``(Instance, SolutionPool | None)`` and cache up to
    `cache_size` most recently used instances (``0`` disables caching).
    Iteration yields the pairs in order.  Loaded objects are shared between
    calls, so callers must not mutate them.  Guarantee: the same index always
    refers to the same name for the lifetime of the object (names are read once).
    """

    def __init__(self, root: str | os.PathLike, family: str, split: str, cache_size: int = 64):
        self.root = Path(root)
        self.family = str(family)
        self.split = str(split)
        if cache_size < 0:
            raise ValueError("cache_size must be >= 0")
        self.cache_size = int(cache_size)
        names = manifest_names(self.root, self.family, self.split)
        self.names_from_manifest = names is not None
        self.names: list[str] = names if names is not None else scan_names(self.root, self.family, self.split)
        self._cache: OrderedDict[int, tuple[Instance, SolutionPool | None]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.names)

    def __repr__(self) -> str:
        return f"Dataset({str(self.root)!r}, {self.family!r}, {self.split!r}, n={len(self)})"

    def index_of(self, name: str) -> int:
        return self.names.index(name)

    def paths(self, i: int) -> tuple[Path, Path]:
        name = self.names[i]
        return (instance_path(self.root, self.family, self.split, name),
                pool_path(self.root, self.family, self.split, name))

    def load(self, i: int) -> tuple[Instance, SolutionPool | None]:
        i = int(i)
        if i < 0:
            i += len(self)
        if not (0 <= i < len(self)):
            raise IndexError(i)
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        item = read_instance(self.root, self.family, self.split, self.names[i])
        if self.cache_size > 0:
            self._cache[i] = item
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return item

    def __getitem__(self, i: int) -> tuple[Instance, SolutionPool | None]:
        return self.load(i)

    def __iter__(self) -> Iterator[tuple[Instance, SolutionPool | None]]:
        for i in range(len(self)):
            yield self.load(i)

    @property
    def cached(self) -> int:
        return len(self._cache)
