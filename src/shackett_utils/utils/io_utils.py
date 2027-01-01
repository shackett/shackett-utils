"""Download and archive helpers for dataset files."""

from __future__ import annotations

import os
import shutil
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from typing import Optional
from urllib.parse import urlparse


_USER_AGENT = "shackett-utils"
_RETRY_STATUS_CODES = {429, 500, 502, 503, 504}


def download_url(
    url: str,
    path: str,
    timeout: int = 30,
    max_retries: int = 3,
) -> None:
    """
    Download a URL to a local file.

    Parameters
    ----------
    url : str
        Source URL.
    path : str
        Destination file path.
    timeout : int, default=30
        Request timeout in seconds.
    max_retries : int, default=3
        Number of attempts for retryable failures.
    """
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    last_error: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": _USER_AGENT},
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                content_type = response.headers.get("Content-Type", "")
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    dir=parent or None,
                ) as tmp:
                    shutil.copyfileobj(response, tmp)
                    tmp_path = tmp.name
            if _is_html_download(tmp_path, content_type):
                os.unlink(tmp_path)
                raise ValueError(
                    f"{url} returned HTML instead of a downloadable file."
                )
            os.replace(tmp_path, path)
            return
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in _RETRY_STATUS_CODES or attempt == max_retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt == max_retries - 1:
                raise
        time.sleep(2 ** attempt)

    if last_error is not None:
        raise last_error


def extract_zip_member(
    zip_path: str,
    member: str,
    dest_path: str,
) -> None:
    """
    Extract one zip member to ``dest_path``.

    Parameters
    ----------
    zip_path : str
        Local zip archive.
    member : str
        Archive member path.
    dest_path : str
        Destination file path. Parent directories are created as needed.
    """
    _validate_zip_member(member)
    parent = os.path.dirname(dest_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    with zipfile.ZipFile(zip_path) as archive:
        if member not in archive.namelist():
            raise FileNotFoundError(
                f"{member} was not found in {zip_path}."
            )
        with archive.open(member) as source:
            with tempfile.NamedTemporaryFile(
                delete=False,
                dir=parent or None,
            ) as tmp:
                shutil.copyfileobj(source, tmp)
                tmp_path = tmp.name
    os.replace(tmp_path, dest_path)


def download_zip_member(
    url: str,
    member: str,
    dest_path: str,
    timeout: int = 30,
    max_retries: int = 3,
) -> None:
    """
    Download a zip archive and extract one member.

    Parameters
    ----------
    url : str
        Archive URL.
    member : str
        Archive member path.
    dest_path : str
        Destination file path.
    timeout : int, default=30
        Request timeout in seconds.
    max_retries : int, default=3
        Number of download attempts.
    """
    suffix = _url_suffix(url) or ".zip"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        zip_path = tmp.name
    try:
        download_url(
            url,
            zip_path,
            timeout=timeout,
            max_retries=max_retries,
        )
        extract_zip_member(zip_path, member, dest_path)
    finally:
        if os.path.exists(zip_path):
            os.unlink(zip_path)


def _validate_zip_member(member: str) -> None:
    normalized = os.path.normpath(member)
    if (
        os.path.isabs(member)
        or normalized.startswith("..")
        or member.startswith("/")
    ):
        raise ValueError(f"Unsafe zip member path: {member}")


def _url_suffix(url: str) -> str:
    path = urlparse(url).path
    _, ext = os.path.splitext(path)
    return ext


def _is_html_download(path: str, content_type: str) -> bool:
    if "text/html" in content_type.lower():
        return True
    with open(path, "rb") as handle:
        start = handle.read(64).lstrip().lower()
    return start.startswith(b"<!doctype html") or start.startswith(b"<html")
