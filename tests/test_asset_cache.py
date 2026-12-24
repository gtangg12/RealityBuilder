"""Test the asset cache's downloads, records and download scripts with a fake network."""

import hashlib
import io
import zipfile

import pytest
import yaml

from reality_builder.cli import asset_cache
from reality_builder.cli.asset_cache import AssetCache

ARCHIVE = io.BytesIO()
with zipfile.ZipFile(ARCHIVE, "w") as archive:
    archive.writestr("Bricks001_Color.jpg", b"color")
    archive.writestr("maps/Bricks001_NormalGL.jpg", b"normal")
FILES = {
    "https://example.com/get?file=Bricks001_1K-JPG.zip": ARCHIVE.getvalue(),
    "https://example.com/models/bench.gltf": b"{}",
}


@pytest.fixture
def cache(tmp_path, monkeypatch):
    def urlopen(request, timeout):
        return io.BytesIO(FILES[request.full_url])

    monkeypatch.setattr(asset_cache.urllib.request, "urlopen", urlopen)
    return AssetCache(tmp_path / "assets")


def test_download_unpacks_archives_and_records_files(cache):
    record = cache.download("ambientcg/Bricks001", ["https://example.com/get?file=Bricks001_1K-JPG.zip"], version="1K-JPG",
                            license="CC0", notes="Red brick, 1.5 m per repeat.")
    folder = cache.root / "ambientcg" / "Bricks001"
    assert (folder / "maps" / "Bricks001_NormalGL.jpg").read_bytes() == b"normal"
    assert yaml.safe_load((folder / "download.yaml").read_text()) == {k: v for k, v in record.items() if k != "folder"}
    assert [f["path"] for f in record["files"]] == ["Bricks001_Color.jpg", "maps/Bricks001_NormalGL.jpg"]
    assert record["files"][0]["sha256"] == hashlib.sha256(b"color").hexdigest() and record["files"][0]["size_bytes"] == 5
    assert record["urls"] == [{"url": "https://example.com/get?file=Bricks001_1K-JPG.zip", "path": ".", "archive": True}]


def test_second_download_extends_the_record_and_script(cache):
    cache.download("polyhaven/bench", ["https://example.com/models/bench.gltf"], license="CC0", notes="Park bench.")
    record = cache.download("polyhaven/bench", ["https://example.com/get?file=Bricks001_1K-JPG.zip"], subfolder="textures")
    assert record["license"] == "CC0" and record["notes"] == "Park bench."
    assert [f["path"] for f in record["files"]] == ["bench.gltf", "textures/Bricks001_Color.jpg", "textures/maps/Bricks001_NormalGL.jpg"]
    script = (cache.root / "polyhaven" / "bench" / "download.py").read_text()
    namespace = {}
    exec(compile(script.replace('if __name__ == "__main__":\n    main()', ""), "download.py", "exec"), namespace)
    assert namespace["URLS"] == [("https://example.com/models/bench.gltf", "bench.gltf", False),
                                 ("https://example.com/get?file=Bricks001_1K-JPG.zip", "textures", True)]
    assert [e["name"] for e in cache.entries("bench")] == ["polyhaven/bench"] and cache.entries("granite") == []


def test_rejects_bad_names_urls_and_subfolders(cache):
    for name in ("Bricks001", "ambientcg/..", "./x", "a/b/c"):
        with pytest.raises(ValueError):
            cache.folder(name)
    with pytest.raises(ValueError):
        cache.download("ambientcg/Bricks001", ["file:///etc/hostname"])
    with pytest.raises(ValueError):
        cache.download("ambientcg/Bricks001", ["https://example.com/models/bench.gltf"], subfolder="../../x")
