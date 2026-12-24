"""Download only the Carnatic files this project needs.

The published archive is 3.6 GB. HTTP range requests let us read its index
and then fetch about 400 MB: one pitch file and one tonic file per recording,
plus the lists of raga labels.
"""

import argparse
import io
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from ragarec.config import DATASET_URL, EXPECTED_RECORDINGS, RAW_DIR

ROOT = "RagaDataset/Carnatic/"
FEATURE_SUFFIXES = (".pitch", ".tonicFine")
BLOCK = 1 << 20
MAX_WAIT = 120  # seconds


class Pause:
    """Lets every worker wait together when the server asks for a break."""

    def __init__(self):
        self._until = 0.0
        self._lock = threading.Lock()

    def request(self, seconds):
        with self._lock:
            self._until = max(self._until, time.monotonic() + seconds)

    def wait(self):
        while (left := self._until - time.monotonic()) > 0:
            time.sleep(left)


def wait_time(response, attempt):
    """Seconds to wait after a refusal: the server's own figure if it gives one."""
    header = response.headers.get("Retry-After", "")
    seconds = int(header) if header.isdigit() else 5 * 2**attempt
    return min(seconds, MAX_WAIT)


class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable view of a remote file."""

    def __init__(self, url, session=None, block=BLOCK, retries=6, pause=None):
        self.url = url
        self.session = session or requests.Session()
        self.block = block
        self.retries = retries
        self.pause = pause or Pause()
        self.pos = 0
        self._start, self._buffer = 0, b""
        response = self._get(0, 0)
        self.size = int(response.headers["Content-Range"].rsplit("/", 1)[1])

    def _get(self, first, last):
        for attempt in range(self.retries):
            self.pause.wait()
            try:
                response = self.session.get(
                    self.url, headers={"Range": f"bytes={first}-{last}"}, timeout=60
                )
            except requests.RequestException:
                self.pause.request(2**attempt)
                continue
            if response.status_code == 429 or response.status_code >= 500:
                self.pause.request(wait_time(response, attempt))
                continue
            response.raise_for_status()
            if response.status_code != 206:
                raise RuntimeError("The server ignored the range request.")
            if len(response.content) == last - first + 1:
                return response
        raise OSError(f"Gave up on bytes {first}-{last} after {self.retries} tries")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def read(self, size=-1):
        end = self.size if size is None or size < 0 else min(self.pos + size, self.size)
        if end <= self.pos:
            return b""
        buffered_to = self._start + len(self._buffer)
        if not (self._start <= self.pos and end <= buffered_to):
            last = min(max(end, self.pos + self.block), self.size) - 1
            self._buffer = self._get(self.pos, last).content
            self._start = self.pos
        offset = self.pos - self._start
        data = self._buffer[offset : offset + end - self.pos]
        self.pos = end
        return data


def is_needed(name):
    """True for the Carnatic label lists and the two feature files we use."""
    if not name.startswith(ROOT) or name.endswith("/"):
        return False
    if name.startswith(ROOT + "_info_/"):
        return True
    return name.startswith(ROOT + "features/") and name.endswith(FEATURE_SUFFIXES)


def target_path(name, out_dir):
    """Where an archive member is saved. Refuses paths that leave out_dir."""
    out_dir = Path(out_dir).resolve()
    path = (out_dir / name.removeprefix("RagaDataset/")).resolve()
    if not path.is_relative_to(out_dir):
        raise ValueError(f"Unsafe path in archive: {name}")
    return path


def download(url=DATASET_URL, out_dir=RAW_DIR, workers=4, limit=None):
    """Fetch the needed files, skipping any already saved. Returns their paths."""
    pause = Pause()
    with zipfile.ZipFile(HttpRangeFile(url, pause=pause)) as archive:
        members = [m for m in archive.infolist() if is_needed(m.filename)]
    if limit is not None:
        members = members[:limit]

    local = threading.local()

    def fetch(member):
        path = target_path(member.filename, out_dir)
        if path.exists() and path.stat().st_size == member.file_size:
            return path
        if not hasattr(local, "archive"):
            local.archive = zipfile.ZipFile(HttpRangeFile(url, pause=pause))
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        partial.write_bytes(local.archive.read(member))  # zipfile checks the CRC
        partial.replace(path)
        return path

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(fetch, members))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=RAW_DIR)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="fetch only the first N files")
    args = parser.parse_args()
    paths = download(out_dir=args.out, workers=args.workers, limit=args.limit)
    pitch = sum(p.suffix == ".pitch" for p in paths)
    print(f"{len(paths)} files ready in {args.out} ({pitch} pitch files)")
    if args.limit is None and pitch != EXPECTED_RECORDINGS:
        raise SystemExit(f"Expected {EXPECTED_RECORDINGS} pitch files, found {pitch}.")


if __name__ == "__main__":
    main()
