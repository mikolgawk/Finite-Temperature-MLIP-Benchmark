"""Read files from an anonymous SharePoint folder using its guest session."""

from __future__ import annotations

from contextlib import contextmanager
from http.cookiejar import CookieJar
import json
from urllib.error import HTTPError
from urllib.parse import parse_qs, quote, unquote, urlsplit
from urllib.request import HTTPCookieProcessor, HTTPRedirectHandler, Request, build_opener


class _SameSite(HTTPRedirectHandler):
    """Never follow a guest session to a login page on another domain."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if target.scheme != "https" or target.netloc != req.host:
            raise OSError("SharePoint redirected away from the public site. Check anonymous access.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def check_relative(path):
    if ("\\" in path or ":" in path or any(ord(c) < 32 for c in path)
            or any(part in ("", ".", "..") for part in path.split("/"))):
        raise ValueError("Expected a file or folder path relative to the share")


def _resource_path(path):
    # SharePoint's ResourcePath API takes an OData string containing the decoded path.
    return quote(path.replace("'", "''"), safe="/")


class SharedFolder:
    """A public folder share. Consume each response inside a with block."""

    def __init__(self, url: str, timeout: float = 60):
        parts = urlsplit(url)
        if (parts.scheme != "https" or not (parts.hostname or "").endswith(".sharepoint.com")
                or parts.username is not None or parts.port not in (None, 443)):
            raise ValueError("Expected an HTTPS SharePoint folder sharing link")
        self.url = url
        self.timeout = timeout
        self._opener = None

    def _open(self, url, accept="*/*"):
        if self._opener is None:
            raise RuntimeError("Use SharedFolder as a context manager")
        try:
            return self._opener.open(Request(url, headers={"Accept": accept}), timeout=self.timeout)
        except HTTPError as exc:
            exc.close()
            if exc.code == 404:
                raise FileNotFoundError("File or folder missing from the SharePoint share") from exc
            if exc.code in (401, 403):
                raise PermissionError("SharePoint denied anonymous access to the reference data") from exc
            raise OSError(f"SharePoint returned HTTP {exc.code}") from exc

    def __enter__(self):
        # No browser or account credentials. The public link sets a temporary guest cookie.
        self._opener = build_opener(_SameSite(), HTTPCookieProcessor(CookieJar()))
        try:
            self._resolve()
        except BaseException:
            self._opener = None
            raise
        return self

    def __exit__(self, *exc):
        self._opener = None

    def _resolve(self):
        with self._open(self.url) as response:
            page = urlsplit(response.geturl())
        query = parse_qs(page.query)
        self._folder = (query.get("id") or query.get("RootFolder") or [""])[0].rstrip("/")
        if not self._folder.startswith("/"):
            raise OSError("SharePoint did not open a public folder. Check the link and access settings.")
        check_relative(self._folder[1:])
        path = unquote(page.path)
        if "/_layouts/" in path:
            prefix = path.split("/_layouts/", 1)[0]
        elif "/Forms/" in path:
            prefix = path.split("/Forms/", 1)[0].rsplit("/", 1)[0]
        else:
            raise OSError("Unrecognised SharePoint folder page")
        if not self._folder.startswith(prefix + "/"):
            raise OSError("Shared folder does not belong to the resolved SharePoint site")
        self._api = f"https://{page.netloc}{quote(prefix)}/_api/web"
        listing = (f"{self._api}/GetFolderByServerRelativePath(decodedUrl='{_resource_path(self._folder)}')"
                   "?$select=Name,ItemCount,Files/Name,Folders/Name&$expand=Files,Folders")
        with self._open(listing, "application/json;odata=nometadata") as response:
            try:
                data = json.loads(response.read(1024 * 1024))
                self._children = {item["Name"] for items in (data["Folders"], data["Files"]) for item in items}
            except (KeyError, TypeError, ValueError) as exc:
                raise OSError("SharePoint did not return a readable public folder listing") from exc
        if not self._children:
            raise FileNotFoundError("The public SharePoint folder lists no files or subfolders. "
                                    "Check that the trajectories are shared or use another data source.")

    @contextmanager
    def open_file(self, relpath: str):
        """Open a folder-relative path, optionally under a listed ref-trajs wrapper."""
        if self._opener is None:
            raise RuntimeError("Use SharedFolder as a context manager")
        check_relative(relpath)
        if "ref-trajs" in self._children and relpath.split("/", 1)[0] not in self._children:
            relpath = "ref-trajs/" + relpath
        resource = _resource_path(f"{self._folder}/{relpath}")
        url = f"{self._api}/GetFileByServerRelativePath(decodedUrl='{resource}')/$value"
        with self._open(url) as response:
            if response.headers.get("Content-Type", "").lower().startswith("text/html"):
                raise OSError("SharePoint returned a web page instead of a file. Check anonymous access.")
            yield response
