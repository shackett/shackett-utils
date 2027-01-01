"""Tests for download and archive helpers."""

import zipfile

import pytest

from shackett_utils.utils.io_utils import download_url, extract_zip_member


def test_should_download_local_file_url(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("ok\n")
    dest = tmp_path / "copied.txt"

    download_url(source.as_uri(), str(dest), max_retries=1)

    assert dest.read_text() == "ok\n"


def test_should_reject_html_download(tmp_path):
    source = tmp_path / "preview.html"
    source.write_text("<!DOCTYPE html>\n<html><body>preview</body></html>\n")
    dest = tmp_path / "table.xlsx"

    with pytest.raises(ValueError, match="returned HTML"):
        download_url(source.as_uri(), str(dest), max_retries=1)

    assert not dest.exists()


def test_should_extract_named_zip_member(tmp_path):
    archive_path = tmp_path / "raw_data.zip"
    source = tmp_path / "table.tsv"
    source.write_text("ok\n")
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.write(source, arcname="raw_data/table.tsv")

    dest = tmp_path / "out" / "table.tsv"
    extract_zip_member(str(archive_path), "raw_data/table.tsv", str(dest))

    assert dest.read_text() == "ok\n"


def test_should_reject_unsafe_zip_member_paths(tmp_path):
    archive_path = tmp_path / "raw_data.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("raw_data/table.tsv", "ok\n")

    with pytest.raises(ValueError, match="Unsafe zip member path"):
        extract_zip_member(
            str(archive_path),
            "../table.tsv",
            str(tmp_path / "table.tsv"),
        )
