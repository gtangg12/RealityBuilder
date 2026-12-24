"""Keep the files that scene code loads (textures, models, ...) in an asset cache shared by every agent and world.

Agents download assets from open sources into the cache, and scene code reads them through
`tile.asset_cache`. Each asset has its own folder, named by its source and its name, which
holds the downloaded files, a download.py that downloads them again into the same folder, and a
download.yaml that records where they came from:

    <asset_cache>/
        ambientcg/
            Asphalt033/
                Asphalt033_1K-JPG_Color.jpg
                Asphalt033_1K-JPG_NormalGL.jpg
                download.py       python download.py downloads the same urls into this folder
                download.yaml     name, version, license, urls, files (sha256, size_bytes), notes
        polyhaven/
            jacaranda_tree/
                ...

Zip archives are unpacked into the folder, keeping the paths inside them. The cache only
grows: a second download into an existing folder adds its urls and files to the record.
"""

import hashlib
import io
import re
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse

import yaml

ASSET_NAME = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
RECORD_FILES = ("download.py", "download.yaml")

DOWNLOAD_SCRIPT = '''\
"""Download {name} into this folder again: python download.py

Written by reality_builder's asset cache; zip archives are unpacked here.
"""

import io
import urllib.request
import zipfile
from pathlib import Path

# (url, path in this folder, whether the url is a zip archive unpacked at that path)
URLS = {urls!r}


def main():
    folder = Path(__file__).resolve().parent
    for url, path, archive in URLS:
        request = urllib.request.Request(url, headers={{"User-Agent": "reality-builder"}})
        with urllib.request.urlopen(request, timeout=600) as response:
            data = response.read()
        target = folder / path
        if archive:
            target.mkdir(parents=True, exist_ok=True)
            zipfile.ZipFile(io.BytesIO(data)).extractall(target)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)


if __name__ == "__main__":
    main()
'''


def url_file_name(url: str) -> str:
    """File name for a non-archive download: the last segment of the URL's path, or of its `file` query value."""
    parsed = urlparse(url)
    query = dict(part.split("=", 1) for part in parsed.query.split("&") if "=" in part)
    name = PurePosixPath(unquote(query.get("file") or parsed.path)).name
    if not name or name in (".", ".."):
        raise ValueError(f"cannot name the file downloaded from {url}")
    return name


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class AssetCache:
    """Folders of downloaded assets with their download code and records.

    Attributes:
        root: Cache directory.
    """

    def __init__(self, root: Path):
        self.root = Path(root).expanduser().resolve()

    def folder(self, name: str) -> Path:
        """Folder of the asset `<source>/<name>`, e.g. ambientcg/Asphalt033.

        Raises:
            ValueError: The name is not two path segments of letters, digits, `_`, `.` and `-`.
        """
        if not ASSET_NAME.match(name) or any(part in (".", "..") for part in name.split("/")):
            raise ValueError(f"asset names look like <source>/<name>, e.g. ambientcg/Asphalt033; got {name!r}")
        return self.root / name

    def entries(self, query: str = "") -> list[dict]:
        """download.yaml of every asset whose name or notes contain `query` (case ignored), sorted by name."""
        out = []
        for record in sorted(self.root.glob("*/*/download.yaml")):
            entry = yaml.safe_load(record.read_text()) or {}
            text = f"{entry.get('name', '')} {entry.get('notes', '')}".lower()
            if query.lower() in text:
                out.append({"folder": str(record.parent), **entry})
        return out

    def download(self, name: str, urls: list[str], subfolder: str = "", version: str = "", license: str = "",
                 notes: str = "", timeout: float = 600.0) -> dict:
        """Download URLs into an asset's folder and rewrite its download.py and download.yaml.

        Args:
            name: Asset name `<source>/<name>`.
            urls: http(s) URLs; zip archives are unpacked, other files keep their URL's file name.
            subfolder: Folder inside the asset's folder for these files, e.g. textures for a glTF's images.
            version: Variant or release, e.g. 1K-JPG.
            license: License of the files, e.g. CC0.
            notes: What the asset is and anything a later user must know (scale, units, source page).
            timeout: Limit for one download in seconds.

        Returns:
            The asset's record (download.yaml contents) with its folder.

        Raises:
            ValueError: A URL is not http(s), the subfolder or an archive member leaves the folder,
                or a file would overwrite download.py or download.yaml.
        """
        folder = self.folder(name)
        target = (folder / subfolder).resolve()
        if not target.is_relative_to(folder):
            raise ValueError(f"{subfolder} is outside the asset folder")
        record_path = folder / "download.yaml"
        record = yaml.safe_load(record_path.read_text()) if record_path.exists() else {}
        sources = record.get("urls", [])
        for url in urls:
            if not url.startswith(("http://", "https://")):
                raise ValueError(f"only http and https URLs can be downloaded: {url}")
            request = urllib.request.Request(url, headers={"User-Agent": "reality-builder"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = response.read()
            target.mkdir(parents=True, exist_ok=True)
            archive = zipfile.is_zipfile(io.BytesIO(data))
            if archive:
                members = zipfile.ZipFile(io.BytesIO(data))
                for member in members.namelist():
                    landing = (target / member).resolve()
                    if not landing.is_relative_to(folder) or landing.relative_to(folder).as_posix() in RECORD_FILES:
                        raise ValueError(f"archive member {member} would land outside the asset folder or on its record")
                members.extractall(target)
                path = target
            else:
                path = target / url_file_name(url)
                if path.relative_to(folder).as_posix() in RECORD_FILES:
                    raise ValueError(f"{url} would overwrite the asset's {path.name}")
                path.write_bytes(data)
            source = {"url": url, "path": path.relative_to(folder).as_posix(), "archive": archive}
            if source not in sources:
                sources.append(source)
        files = sorted(p for p in folder.rglob("*") if p.is_file() and p.relative_to(folder).as_posix() not in RECORD_FILES)
        record = {
            "name": name,
            "version": version or record.get("version", ""),
            "license": license or record.get("license", ""),
            "urls": sources,
            "files": [{"path": p.relative_to(folder).as_posix(), "sha256": sha256(p), "size_bytes": p.stat().st_size} for p in files],
            "notes": notes or record.get("notes", ""),
        }
        record_path.write_text(yaml.safe_dump(record, sort_keys=False, allow_unicode=True))
        script_urls = [(s["url"], s["path"], s["archive"]) for s in sources]
        (folder / "download.py").write_text(DOWNLOAD_SCRIPT.format(name=name, urls=script_urls))
        return {"folder": str(folder), **record}
