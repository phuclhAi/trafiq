"""Sharded record store - the fix for "100k small files on Windows".

A traffic dataset is millions of small JPEGs and LiDAR .bin files. Reading them
individually is dominated by per-file syscall and NTFS metadata overhead, not by
disk bandwidth: on this machine a cold directory of 50k JPEGs reads at a few
hundred files/s, while the same bytes packed into 500 MB shards stream at disk
speed.

Format (.tfq):

    [record 0 bytes][record 1 bytes]...[record N-1 bytes]
    [index json (utf-8)]
    [8-byte little-endian index offset]
    [8-byte magic "TFQSHRD1"]

The index is written last so a shard can be produced in a single forward pass
with no seeking, which also means a half-written shard is detectably invalid
rather than silently truncated. Reads go through mmap, so decoding a record is a
zero-copy slice and the OS page cache does the caching for us.
"""

from __future__ import annotations

import io
import json
import mmap
import struct
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAGIC = b"TFQSHRD1"
_FOOTER = 16  # 8 bytes index offset + 8 bytes magic


@dataclass(slots=True)
class Record:
    key: str
    offset: int
    length: int
    kind: str = "bin"
    meta: dict[str, Any] | None = None


class ShardWriter:
    """Append records to one or more shards, rolling over at `max_bytes`."""

    def __init__(
        self,
        out_dir: str | Path,
        prefix: str = "shard",
        max_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.max_bytes = max_bytes
        self._shard_idx = -1
        self._fh: io.BufferedWriter | None = None
        self._records: list[Record] = []
        self._pos = 0
        self.paths: list[Path] = []
        self._roll()

    def _roll(self) -> None:
        self.close()
        self._shard_idx += 1
        path = self.out_dir / f"{self.prefix}-{self._shard_idx:05d}.tfq"
        # lifetime is managed by close()/__exit__, not a with-block:
        # a writer stays open across many write() calls
        self._fh = open(path, "wb")  # noqa: SIM115
        self._records = []
        self._pos = 0
        self.paths.append(path)

    def write(self, key: str, data: bytes, kind: str = "bin", meta: dict | None = None) -> None:
        if self._fh is None:
            raise RuntimeError("writer is closed")
        if self._pos and self._pos + len(data) > self.max_bytes:
            self._roll()
            assert self._fh is not None
        self._fh.write(data)
        self._records.append(Record(key=key, offset=self._pos, length=len(data), kind=kind, meta=meta))
        self._pos += len(data)

    def write_file(self, key: str, path: str | Path, kind: str | None = None) -> None:
        p = Path(path)
        data = p.read_bytes()
        self.write(key, data, kind=kind or p.suffix.lstrip(".").lower() or "bin")

    def close(self) -> None:
        if self._fh is None:
            return
        index = {
            "records": [
                {"key": r.key, "offset": r.offset, "length": r.length, "kind": r.kind,
                 **({"meta": r.meta} if r.meta else {})}
                for r in self._records
            ]
        }
        payload = json.dumps(index, ensure_ascii=False).encode("utf-8")
        index_offset = self._pos
        self._fh.write(payload)
        self._fh.write(struct.pack("<Q", index_offset))
        self._fh.write(MAGIC)
        self._fh.close()
        self._fh = None

    def __enter__(self) -> ShardWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class ShardReader:
    """Random access into one shard via mmap."""

    __slots__ = ("path", "_fh", "_mm", "records", "_by_key")

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        # kept open for the lifetime of the mmap below
        self._fh = open(self.path, "rb")  # noqa: SIM115
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        size = len(self._mm)
        if size < _FOOTER or self._mm[-8:] != MAGIC:
            raise ValueError(f"{self.path} is not a valid .tfq shard (bad magic)")
        (index_offset,) = struct.unpack("<Q", self._mm[-16:-8])
        raw = self._mm[index_offset : size - _FOOTER]
        index = json.loads(raw.decode("utf-8"))
        self.records: list[Record] = [
            Record(key=r["key"], offset=r["offset"], length=r["length"],
                   kind=r.get("kind", "bin"), meta=r.get("meta"))
            for r in index["records"]
        ]
        self._by_key = {r.key: i for i, r in enumerate(self.records)}

    def __len__(self) -> int:
        return len(self.records)

    def __contains__(self, key: str) -> bool:
        return key in self._by_key

    def keys(self) -> list[str]:
        return [r.key for r in self.records]

    def read_at(self, i: int) -> memoryview:
        """Zero-copy view of record i. Valid until the reader is closed."""
        r = self.records[i]
        return memoryview(self._mm)[r.offset : r.offset + r.length]

    def read(self, key: str) -> memoryview:
        return self.read_at(self._by_key[key])

    def record(self, key: str) -> Record:
        return self.records[self._by_key[key]]

    def __iter__(self) -> Iterator[tuple[Record, memoryview]]:
        for i, r in enumerate(self.records):
            yield r, self.read_at(i)

    def close(self) -> None:
        try:
            self._mm.close()
        finally:
            self._fh.close()

    def __enter__(self) -> ShardReader:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class ShardSet:
    """A directory of shards presented as one keyed store."""

    def __init__(self, paths: Sequence[str | Path]) -> None:
        self.readers: list[ShardReader] = [ShardReader(p) for p in paths]
        self._locate: dict[str, tuple[int, int]] = {}
        for si, r in enumerate(self.readers):
            for ri, rec in enumerate(r.records):
                self._locate[rec.key] = (si, ri)

    @classmethod
    def open_dir(cls, directory: str | Path, prefix: str = "") -> ShardSet:
        d = Path(directory)
        pattern = f"{prefix}*.tfq" if prefix else "*.tfq"
        paths = sorted(d.glob(pattern))
        if not paths:
            raise FileNotFoundError(f"no .tfq shards under {d}")
        return cls(paths)

    def __len__(self) -> int:
        return len(self._locate)

    def __contains__(self, key: str) -> bool:
        return key in self._locate

    def keys(self) -> list[str]:
        return list(self._locate)

    def read(self, key: str) -> memoryview:
        si, ri = self._locate[key]
        return self.readers[si].read_at(ri)

    def record(self, key: str) -> Record:
        si, ri = self._locate[key]
        return self.readers[si].records[ri]

    def iter_sequential(self) -> Iterator[tuple[Record, memoryview]]:
        """Iterate in on-disk order. This is the fast path - it turns the read
        pattern into a pure sequential scan, which is 10-100x the throughput of
        key-order random access on spinning disks and still a clear win on SSD."""
        for r in self.readers:
            yield from r

    def close(self) -> None:
        for r in self.readers:
            r.close()

    def __enter__(self) -> ShardSet:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def pack_directory(
    src: str | Path,
    out_dir: str | Path,
    patterns: Sequence[str] = ("*.jpg", "*.jpeg", "*.png", "*.bin", "*.pcd", "*.npy"),
    prefix: str = "shard",
    max_bytes: int = 512 * 1024 * 1024,
    relative_keys: bool = True,
) -> list[Path]:
    """Pack a directory tree of loose files into shards. Returns shard paths."""
    src = Path(src)
    files: list[Path] = []
    for pat in patterns:
        files.extend(src.rglob(pat))
    files = sorted(set(files))
    if not files:
        raise FileNotFoundError(f"no files matching {patterns} under {src}")
    with ShardWriter(out_dir, prefix=prefix, max_bytes=max_bytes) as w:
        for f in files:
            key = str(f.relative_to(src)).replace("\\", "/") if relative_keys else f.name
            w.write_file(key, f)
        paths = list(w.paths)
    return paths
