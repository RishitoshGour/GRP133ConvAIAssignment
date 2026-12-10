"""Local model files of configs/models.yaml: list them, download one (resumable), verify the checksums.

    python -m servicemate models list
    python -m servicemate models download qwen2.5-7b-instruct --dest models
    python -m servicemate models verify qwen2.5-7b-instruct --dest models

Only the standard library is used. A download goes to <file>.part, continues from the bytes already
there (HTTP Range), is checked against the size and sha256 of the catalog and only then renamed, so a
file with the final name is always complete and correct.
"""

from __future__ import annotations

import hashlib
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CATALOG = "configs/models.yaml"
HF_BASE = "https://huggingface.co"
CHUNK = 1024 * 1024
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_REPO = re.compile(r"^[\w.-]+/[\w.-]+$")


class ModelCatalogError(ValueError):
    """The catalog file is missing, malformed, or has an unknown model id."""


class DownloadError(RuntimeError):
    """A download failed or the file does not match its checksum."""


@dataclass(frozen=True)
class ModelFile:
    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class LocalModel:
    id: str
    repo: str
    quant: str
    license: str
    files: tuple[ModelFile, ...]
    note: str = ""

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def first_file(self) -> str:
        """The file to pass to llama.cpp -m (split models: the first part)."""
        return self.files[0].name


def _fail(text: str) -> ModelCatalogError:
    return ModelCatalogError(f"{DEFAULT_CATALOG}: {text}")


def _parse_file(model_id: str, raw: Any) -> ModelFile:
    if not isinstance(raw, dict):
        raise _fail(f"{model_id}: every file must be a mapping with name, size and sha256")
    name, size, digest = raw.get("name"), raw.get("size"), raw.get("sha256")
    if not isinstance(name, str) or not name.endswith(".gguf") or "/" in name:
        raise _fail(f"{model_id}: file name {name!r} must be a plain .gguf name")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise _fail(f"{model_id}: {name} needs a positive integer size")
    if not isinstance(digest, str) or not _SHA256.match(digest):
        raise _fail(f"{model_id}: {name} needs a 64-character lower-case hex sha256")
    return ModelFile(name, size, digest)


def parse_catalog(data: Any) -> dict[str, LocalModel]:
    models = data.get("local") if isinstance(data, dict) else None
    if not isinstance(models, list) or not models:
        raise _fail("expected a 'local' list with at least one model")
    catalog: dict[str, LocalModel] = {}
    for raw in models:
        if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
            raise _fail("every model needs an id")
        model_id = raw["id"]
        if model_id in catalog:
            raise _fail(f"duplicate model id {model_id}")
        repo = raw.get("repo")
        if not isinstance(repo, str) or not _REPO.match(repo):
            raise _fail(f"{model_id}: repo must look like owner/name")
        files = raw.get("files")
        if not isinstance(files, list) or not files:
            raise _fail(f"{model_id}: needs at least one file")
        names = [_parse_file(model_id, f) for f in files]
        if len({f.name for f in names}) != len(names):
            raise _fail(f"{model_id}: duplicate file name")
        catalog[model_id] = LocalModel(
            id=model_id,
            repo=repo,
            quant=str(raw.get("quant", "")),
            license=str(raw.get("license", "")),
            files=tuple(names),
            note=str(raw.get("note", "")),
        )
    return catalog


def load_catalog(path: str | Path = DEFAULT_CATALOG) -> dict[str, LocalModel]:
    try:
        with open(path, encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except OSError as exc:
        raise ModelCatalogError(f"cannot read {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ModelCatalogError(f"{path} is not valid YAML: {exc}") from exc
    return parse_catalog(data)


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def file_ok(path: Path, expected: ModelFile) -> bool:
    """True when the file exists with the catalog size and sha256."""
    try:
        if path.stat().st_size != expected.size:
            return False
    except OSError:
        return False
    return sha256_of(path) == expected.sha256


def human(size: int) -> str:
    return f"{size / 1e9:.2f} GB" if size >= 1e8 else f"{size / 1e6:.1f} MB"


def _url(base_url: str, model: LocalModel, file: ModelFile) -> str:
    return f"{base_url.rstrip('/')}/{model.repo}/resolve/main/{file.name}"


def _fetch(
    model: LocalModel,
    file: ModelFile,
    target: Path,
    *,
    base_url: str,
    urlopen: Callable[..., Any],
    say: Callable[[str], None],
    timeout: float,
    attempt: int = 0,
) -> None:
    part = target.with_name(target.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > file.size:
        part.unlink()
        have = 0
    if have < file.size:
        headers = {"User-Agent": "servicemate-models/1"}
        if have:
            headers["Range"] = f"bytes={have}-"
            say(f"{file.name}: continuing at {human(have)} of {human(file.size)}")
        request = urllib.request.Request(_url(base_url, model, file), headers=headers)
        try:
            response = urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if (
                exc.code == 416 and have and attempt == 0
            ):  # the partial file does not fit: start over
                part.unlink()
                return _fetch(
                    model,
                    file,
                    target,
                    base_url=base_url,
                    urlopen=urlopen,
                    say=say,
                    timeout=timeout,
                    attempt=1,
                )
            raise DownloadError(f"{file.name}: the server answered HTTP {exc.code}") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise DownloadError(f"{file.name}: cannot reach the server: {exc}") from exc
        with response:
            status = getattr(response, "status", None) or response.getcode()
            if have and status != 206:  # the server ignored the Range header: take the whole file
                have = 0
            done, next_report = have, (have * 10 // file.size + 1) * 10
            with open(part, "ab" if have else "wb") as out:
                for block in iter(lambda: response.read(CHUNK), b""):
                    out.write(block)
                    done += len(block)
                    while next_report <= 100 and done * 100 // file.size >= next_report:
                        say(f"{file.name}: {next_report}%")
                        next_report += 10
    size = part.stat().st_size if part.exists() else 0
    if size != file.size or sha256_of(part) != file.sha256:
        part.unlink(missing_ok=True)
        raise DownloadError(
            f"{file.name}: size or sha256 does not match the catalog; the partial file was removed, run again"
        )
    os.replace(part, target)


def download_model(
    model: LocalModel,
    dest: str | Path,
    *,
    base_url: str = HF_BASE,
    urlopen: Callable[..., Any] = urllib.request.urlopen,
    say: Callable[[str], None] = print,
    timeout: float = 60.0,
) -> list[Path]:
    """Download every file of the model into dest; files that already verify are kept."""
    folder = Path(dest)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for file in model.files:
        target = folder / file.name
        if file_ok(target, file):
            say(f"{file.name}: already complete")
        else:
            _fetch(
                model, file, target, base_url=base_url, urlopen=urlopen, say=say, timeout=timeout
            )
            say(f"{file.name}: done, sha256 verified")
        paths.append(target)
    return paths


def verify_model(
    model: LocalModel, dest: str | Path, *, say: Callable[[str], None] = print
) -> bool:
    ok = True
    for file in model.files:
        path = Path(dest) / file.name
        if not path.exists():
            say(f"{file.name}: missing")
            ok = False
        elif file_ok(path, file):
            say(f"{file.name}: OK")
        else:
            say(f"{file.name}: WRONG size or sha256")
            ok = False
    return ok


def run_models(
    action: str,
    model_id: str | None,
    *,
    catalog_path: str | Path = DEFAULT_CATALOG,
    dest: str | Path = "models",
    base_url: str = HF_BASE,
    say: Callable[[str], None] = print,
) -> int:
    catalog = load_catalog(catalog_path)
    if action == "list":
        say(f"{'id':<28} {'size':>9}  {'files':>5}  {'present':<8} license")
        for model in catalog.values():
            present = all((Path(dest) / f.name).exists() for f in model.files)
            say(
                f"{model.id:<28} {human(model.size):>9}  {len(model.files):>5}  "
                f"{'yes' if present else 'no':<8} {model.license}"
            )
        return 0
    if model_id is None or model_id not in catalog:
        known = ", ".join(catalog)
        raise ModelCatalogError(f"give a model id: {known}")
    model = catalog[model_id]
    if action == "verify":
        return 0 if verify_model(model, dest, say=say) else 1
    paths = download_model(model, dest, base_url=base_url, say=say)
    say(f"Start the server with: llama-server -m {paths[0]} --alias {model.id}")
    return 0
