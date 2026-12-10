import hashlib
import http.server
import threading
from pathlib import Path

import pytest
import yaml

from servicemate.__main__ import main
from servicemate.models import (
    DownloadError,
    LocalModel,
    ModelCatalogError,
    ModelFile,
    download_model,
    file_ok,
    load_catalog,
    parse_catalog,
    verify_model,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA = bytes(range(256)) * 12000  # 3,072,000 bytes
PATH = "/owner/tiny/resolve/main/tiny-q4_k_m.gguf"


class _Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep the test output clean
        pass

    def do_GET(self):
        server = self.server
        body = server.files.get(self.path)
        header = self.headers.get("Range")
        server.requests.append((self.path, header))
        if body is None:
            self.send_error(404)
            return
        start, status = 0, 200
        if header and server.range_mode != "ignore":
            if server.range_mode == "reject":
                self.send_error(416)
                return
            start = int(header.split("=")[1].rstrip("-"))
            status = 206
        chunk = body[start:]
        self.send_response(status)
        self.send_header("Content-Length", str(len(chunk)))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
        self.end_headers()
        self.wfile.write(chunk)


class FileServer(http.server.ThreadingHTTPServer):
    def __init__(self, files):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.files = files
        self.requests = []
        self.range_mode = "honour"  # honour | ignore | reject

    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_address[1]}"


@pytest.fixture
def server():
    srv = FileServer({PATH: DATA})
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()
    thread.join()


def tiny(data=DATA):
    file = ModelFile("tiny-q4_k_m.gguf", len(data), hashlib.sha256(data).hexdigest())
    return LocalModel("tiny", "owner/tiny", "Q4_K_M", "test", (file,))


def fetch(tmp_path, server, say=None):
    lines = [] if say is None else say
    paths = download_model(tiny(), tmp_path / "m", base_url=server.url, say=lines.append)
    return paths, lines


# -- download ------------------------------------------------------------------------------
def test_a_full_download_is_verified_and_leaves_no_partial_file(tmp_path, server):
    paths, lines = fetch(tmp_path, server)
    assert paths[0].read_bytes() == DATA
    assert not list((tmp_path / "m").glob("*.part"))
    assert any("100%" in line for line in lines) and "sha256 verified" in lines[-1]


def test_a_download_continues_from_the_partial_file(tmp_path, server):
    folder = tmp_path / "m"
    folder.mkdir()
    cut = len(DATA) * 4 // 10
    (folder / "tiny-q4_k_m.gguf.part").write_bytes(DATA[:cut])
    paths, lines = fetch(tmp_path, server)
    assert server.requests == [(PATH, f"bytes={cut}-")]
    assert paths[0].read_bytes() == DATA and any("continuing" in line for line in lines)


def test_a_server_that_ignores_range_gives_the_whole_file_again(tmp_path, server):
    server.range_mode = "ignore"
    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "tiny-q4_k_m.gguf.part").write_bytes(DATA[:1000])
    paths, _ = fetch(tmp_path, server)
    assert paths[0].read_bytes() == DATA


def test_range_not_satisfiable_starts_over(tmp_path, server):
    server.range_mode = "reject"
    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "tiny-q4_k_m.gguf.part").write_bytes(DATA[:1000])
    paths, _ = fetch(tmp_path, server)
    assert paths[0].read_bytes() == DATA
    assert [header for _, header in server.requests] == ["bytes=1000-", None]


def test_a_partial_file_longer_than_the_model_is_discarded(tmp_path, server):
    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "tiny-q4_k_m.gguf.part").write_bytes(DATA + b"extra")
    paths, _ = fetch(tmp_path, server)
    assert paths[0].read_bytes() == DATA and server.requests == [(PATH, None)]


def test_a_complete_partial_file_is_verified_and_renamed_without_a_request(tmp_path, server):
    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "tiny-q4_k_m.gguf.part").write_bytes(DATA)
    paths, _ = fetch(tmp_path, server)
    assert paths[0].read_bytes() == DATA and server.requests == []


def test_a_file_that_already_verifies_is_not_downloaded_again(tmp_path, server):
    folder = tmp_path / "m"
    folder.mkdir()
    (folder / "tiny-q4_k_m.gguf").write_bytes(DATA)
    _, lines = fetch(tmp_path, server)
    assert server.requests == [] and "already complete" in lines[0]


def test_a_wrong_checksum_is_refused_and_nothing_is_kept(tmp_path, server):
    server.files[PATH] = b"\x01" + DATA[1:]  # same size, the first byte is different
    with pytest.raises(DownloadError, match="sha256"):
        fetch(tmp_path, server)
    assert list((tmp_path / "m").iterdir()) == []


def test_a_truncated_download_is_refused(tmp_path, server):
    server.files[PATH] = DATA[:-10]
    with pytest.raises(DownloadError, match="does not match"):
        fetch(tmp_path, server)
    assert list((tmp_path / "m").iterdir()) == []


def test_http_errors_and_unreachable_servers_are_reported(tmp_path, server):
    server.files.clear()
    with pytest.raises(DownloadError, match="HTTP 404"):
        fetch(tmp_path, server)
    with pytest.raises(DownloadError, match="cannot reach"):
        download_model(tiny(), tmp_path / "x", base_url="http://127.0.0.1:1", say=lambda t: None)


# -- verify --------------------------------------------------------------------------------
def test_verify_reports_missing_wrong_and_good_files(tmp_path):
    model, lines = tiny(), []
    assert verify_model(model, tmp_path, say=lines.append) is False and "missing" in lines[0]
    (tmp_path / "tiny-q4_k_m.gguf").write_bytes(DATA[:-1] + b"x")
    assert verify_model(model, tmp_path, say=lines.append) is False and "WRONG" in lines[1]
    (tmp_path / "tiny-q4_k_m.gguf").write_bytes(DATA)
    assert verify_model(model, tmp_path, say=lines.append) is True and "OK" in lines[2]
    assert file_ok(tmp_path / "tiny-q4_k_m.gguf", model.files[0])


# -- catalog -------------------------------------------------------------------------------
def entry(**over):
    base = {
        "id": "m1",
        "repo": "owner/name",
        "files": [{"name": "a.gguf", "size": 10, "sha256": "a" * 64}],
    }
    base.update(over)
    return base


@pytest.mark.parametrize(
    "data, message",
    [
        (None, "local"),
        ({"local": []}, "local"),
        ({"local": [entry(), entry()]}, "duplicate"),
        ({"local": [entry(repo="no-slash")]}, "repo"),
        ({"local": [entry(files=[])]}, "at least one file"),
        ({"local": [entry(files=[{"name": "a.bin", "size": 1, "sha256": "a" * 64}])]}, ".gguf"),
        ({"local": [entry(files=[{"name": "d/a.gguf", "size": 1, "sha256": "a" * 64}])]}, "plain"),
        ({"local": [entry(files=[{"name": "a.gguf", "size": 0, "sha256": "a" * 64}])]}, "size"),
        ({"local": [entry(files=[{"name": "a.gguf", "size": 5, "sha256": "ABC"}])]}, "sha256"),
        ({"local": [entry(files=[{"name": "a.gguf", "size": 5, "sha256": "A" * 64}])]}, "lower"),
    ],
)
def test_a_bad_catalog_is_rejected_with_a_clear_message(data, message):
    with pytest.raises(ModelCatalogError, match=message):
        parse_catalog(data)


def test_the_shipped_catalog_is_complete():
    catalog = load_catalog(REPO_ROOT / "configs" / "models.yaml")
    assert len(catalog) == 4 and "qwen2.5-7b-instruct" in catalog
    for model in catalog.values():
        assert model.license and model.quant == "Q4_K_M" and model.size > 1_000_000_000
        for file in model.files:
            assert file.name.endswith(".gguf") and len(file.sha256) == 64
    split = catalog["qwen2.5-7b-instruct"]
    assert [f.name[-19:] for f in split.files] == ["00001-of-00002.gguf", "00002-of-00002.gguf"]
    assert split.first_file == split.files[0].name


def test_a_missing_catalog_file_is_reported(tmp_path):
    with pytest.raises(ModelCatalogError, match="cannot read"):
        load_catalog(tmp_path / "nope.yaml")


# -- command line --------------------------------------------------------------------------
def test_the_models_command_lists_downloads_and_verifies(tmp_path, server, capsys):
    catalog = tmp_path / "models.yaml"
    file = tiny().files[0]
    entry_ = {
        "id": "tiny",
        "repo": "owner/tiny",
        "quant": "Q4_K_M",
        "license": "test",
        "files": [{"name": file.name, "size": file.size, "sha256": file.sha256}],
    }
    catalog.write_text(yaml.safe_dump({"local": [entry_]}), encoding="utf-8")
    base = ["--catalog", str(catalog), "--dest", str(tmp_path / "m")]
    assert main(["models", "list", *base]) == 0
    assert "tiny" in capsys.readouterr().out
    assert main(["models", "verify", "tiny", *base]) == 1  # not downloaded yet
    assert main(["models", "download", "tiny", *base, "--base-url", server.url]) == 0
    out = capsys.readouterr().out
    assert "llama-server -m" in out and "--alias tiny" in out
    assert main(["models", "verify", "tiny", *base]) == 0


def test_the_models_command_reports_unknown_ids(tmp_path, capsys):
    base = ["--catalog", str(REPO_ROOT / "configs" / "models.yaml")]
    assert main(["models", "download", "no-such-model", *base]) == 2
    assert "give a model id" in capsys.readouterr().err
    assert main(["models", "verify", *base]) == 2
