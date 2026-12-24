import io
import re
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ragarec.download import HttpRangeFile, download, is_needed, target_path

FILES = {
    "RagaDataset/Carnatic/_info_/filelist.txt": b"one\n",
    "RagaDataset/Carnatic/features/r1/A/B/C/C.pitch": b"0.0\t220.0\n" * 5000,
    "RagaDataset/Carnatic/features/r1/A/B/C/C.tonicFine": b"146.8",
    "RagaDataset/Carnatic/features/r1/A/B/C/C.flatSegNyas": b"skip",
    "RagaDataset/Hindustani/features/r2/A/B/C/C.pitch": b"skip",
}


@pytest.fixture
def server():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in FILES.items():
            archive.writestr(name, content)
    blob = buffer.getvalue()

    class Handler(BaseHTTPRequestHandler):
        refusals = 0  # how many upcoming requests to refuse with 429

        def do_GET(self):
            if Handler.refusals:
                Handler.refusals -= 1
                self.send_response(429)
                self.send_header("Retry-After", "0")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            first, last = map(int, re.findall(r"\d+", self.headers["Range"]))
            body = blob[first : last + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {first}-{last}/{len(blob)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/data.zip", blob, Handler
    httpd.shutdown()


def test_range_file_matches_the_real_bytes(server):
    url, blob, _ = server
    remote = HttpRangeFile(url, block=16)
    assert remote.size == len(blob)
    remote.seek(-10, io.SEEK_END)
    assert remote.read() == blob[-10:]
    remote.seek(5)
    assert remote.read(40) == blob[5:45]


def test_download_saves_only_needed_files(server, tmp_path):
    url, _, _ = server
    download(url, tmp_path, workers=2)
    saved = {p.relative_to(tmp_path).as_posix(): p.read_bytes()
             for p in tmp_path.rglob("*") if p.is_file()}
    assert saved == {n.removeprefix("RagaDataset/"): c
                     for n, c in FILES.items() if is_needed(n)}
    assert len(saved) == 3


def test_second_download_reuses_saved_files(server, tmp_path):
    url, _, _ = server
    paths = download(url, tmp_path)
    before = [p.stat().st_mtime_ns for p in paths]
    download(url, tmp_path)
    assert [p.stat().st_mtime_ns for p in paths] == before


def test_unsafe_archive_paths_are_refused(tmp_path):
    with pytest.raises(ValueError):
        target_path("RagaDataset/../../evil.txt", tmp_path)


def test_download_waits_out_rate_limits(server, tmp_path):
    url, _, handler = server
    handler.refusals = 3
    assert len(download(url, tmp_path, workers=2)) == 3
    assert handler.refusals == 0


def test_range_file_gives_up_eventually(server):
    url, _, handler = server
    handler.refusals = 100
    with pytest.raises(OSError):
        HttpRangeFile(url, retries=2)
