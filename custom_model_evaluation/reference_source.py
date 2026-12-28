"""Stream named reference files from a user-selected mirror, folder or ZIP."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import shutil
import stat
from tempfile import TemporaryFile
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, build_opener
from zipfile import BadZipFile, ZipFile

from .sharepoint import SharedFolder, check_relative


class _Members:
    """Match complete path components, allowing ZIP or directory wrappers."""

    def __init__(self, entries, opener):
        self.entries = []
        self.opener = opener
        for name, entry in entries:
            try:
                check_relative(name)
            except ValueError:
                continue
            self.entries.append((name, entry))

    def open_file(self, relpath):
        check_relative(relpath)
        matches = [entry for name, entry in self.entries if name == relpath or name.endswith("/" + relpath)]
        if not matches:
            raise FileNotFoundError(f"No matching file in the reference source for {relpath}")
        if len(matches) > 1:
            raise ValueError(f"Ambiguous reference source, multiple matches for {relpath}")
        return self.opener(matches[0])


@contextmanager
def _archive(path_or_file):
    try:
        with ZipFile(path_or_file) as archive:
            # Read each file by its ZipInfo. Never extract archives into the destination.
            entries = ((info.filename, info) for info in archive.infolist()
                       if not info.is_dir() and not stat.S_ISLNK(info.external_attr >> 16)
                       and info.orig_filename == info.filename)
            yield _Members(entries, archive.open)
    except BadZipFile as exc:
        raise ValueError("Invalid or damaged reference ZIP") from exc


def _http_url(url):
    parts = urlsplit(url)
    if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None
            or "\\" in parts.netloc or parts.port == 0 or any(ord(c) < 32 for c in url)):
        raise ValueError("Expected an HTTP(S) URL without embedded credentials")
    return parts


class _Redirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = _http_url(newurl)
        if req.type == "https" and target.scheme != "https":
            raise OSError("Refusing a reference download redirect from HTTPS to HTTP")
        if target.netloc != req.host and target.scheme != "https":
            raise OSError("Cross-host reference redirects require HTTPS")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


@contextmanager
def _download(url):
    try:
        response = build_opener(_Redirects()).open(url, timeout=60)
    except HTTPError as exc:
        exc.close()
        if exc.code == 404:
            raise FileNotFoundError("Reference file missing on the HTTP server") from exc
        raise OSError(f"Reference server returned HTTP {exc.code}") from exc
    with response:
        if response.headers.get_content_type() in ("text/html", "application/xhtml+xml"):
            raise OSError("Reference server returned a web page. Supply a direct download URL.")
        yield response


class _HTTPDirectory:
    def __init__(self, parts):
        self.parts = parts

    def open_file(self, relpath):
        check_relative(relpath)
        path = self.parts.path.rstrip("/") + "/" + quote(relpath, safe="/")
        return _download(self.parts._replace(path=path, fragment="").geturl())


@contextmanager
def open_source(spec: str, workdir: Path):
    """Provide open_file(relative_path) for a directory, ZIP or public share."""
    spec = str(spec)
    path = Path(spec).expanduser()
    if path.drive or not urlsplit(spec).scheme:
        if path.is_dir():
            entries = ((p.relative_to(path).as_posix(), p) for p in path.rglob("*")
                       if not p.is_symlink() and p.is_file())
            yield _Members(entries, lambda entry: entry.open("rb"))
        else:
            with _archive(path) as source:
                yield source
        return

    parts = _http_url(spec)
    if parts.path.lower().endswith(".zip"):
        with TemporaryFile(dir=workdir) as cache:
            with _download(spec) as stream:
                shutil.copyfileobj(stream, cache, length=1024 * 1024)
            cache.seek(0)
            with _archive(cache) as source:
                yield source
    elif parts.hostname.endswith(".sharepoint.com"):
        with SharedFolder(spec) as source:
            yield source
    else:
        yield _HTTPDirectory(parts)
