r"""Download, verify and extract a Blender release for headless scene building and rendering.

    python scripts/download_blender.py \
        --install_dir ~/data/reality_builder/blender \
        --version 4.5.18

The script checks the archive against Blender's published checksum before extracting it.
It then installs shapely and pyproj into Blender's bundled Python and writes download.yaml next to
the archive.
"""

import argparse
import hashlib
import subprocess
import tarfile
from pathlib import Path

import requests
import yaml

MIRRORS = [
    "https://download.blender.org/release",
    "https://mirrors.ocf.berkeley.edu/blender/release",
]
# Installed into Blender's bundled Python for the scene code.
PYTHON_PACKAGES = ["shapely>=2.0", "pyproj"]


def sha256sum(path: Path) -> str:
    """SHA-256 hex digest of a file, read in 1 MiB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, path: Path) -> None:
    """Stream a URL to a file; raises requests.HTTPError on an error status."""
    with requests.get(url, stream=True, timeout=60, headers={"User-Agent": "reality-builder"}) as response:
        response.raise_for_status()
        with open(path, "wb") as f:
            for chunk in response.iter_content(1 << 20):
                f.write(chunk)


def download_blender(install_dir: Path, version: str) -> None:
    """Download, verify and extract a Linux Blender release, then record it in download.yaml.

        <install_dir>/
            blender-<version>-linux-x64.tar.xz    archive (kept for re-verification)
            blender-<version>.sha256              official checksums
            blender-<version>-linux-x64/blender   executable
            download.yaml

    Files already present are not downloaded again; the archive is checked against the
    official checksum every run.

    Args:
        install_dir: Directory to download and extract into.
        version: Release version, e.g. "4.5.18".

    Raises:
        RuntimeError: Every mirror failed or the checksum does not match.
    """
    install_dir.mkdir(parents=True, exist_ok=True)
    series = ".".join(version.split(".")[:2])
    archive_name = f"blender-{version}-linux-x64.tar.xz"
    archive = install_dir / archive_name
    checksum_file = install_dir / f"blender-{version}.sha256"

    for mirror in MIRRORS:
        base = f"{mirror}/Blender{series}"
        try:
            if not checksum_file.exists():
                fetch(f"{base}/{checksum_file.name}", checksum_file)
            if not archive.exists():
                print(f"Downloading {base}/{archive_name}")
                fetch(f"{base}/{archive_name}", archive)
            break
        except requests.RequestException as error:
            print(f"Mirror {mirror} failed: {error}")
    else:
        raise RuntimeError("All Blender mirrors failed")

    expected = {line.split()[1]: line.split()[0] for line in checksum_file.read_text().splitlines() if line.strip()}
    actual = sha256sum(archive)
    if expected.get(archive_name) != actual:
        raise RuntimeError(f"Checksum mismatch for {archive_name}: {actual} != {expected.get(archive_name)}")

    blender_dir = install_dir / archive_name.removesuffix(".tar.xz")
    if not blender_dir.exists():
        print(f"Extracting {archive_name}")
        with tarfile.open(archive) as tar:
            tar.extractall(install_dir)

    # Blender-side code uses shapely for polygons, and pyproj to place a tile that has no map.
    python = next((blender_dir / series / "python" / "bin").glob("python3.*"))
    subprocess.run([str(python), "-m", "ensurepip"], check=True)
    subprocess.run([str(python), "-m", "pip", "install", "--quiet", *PYTHON_PACKAGES], check=True)

    record = {
        "name": "blender",
        "version": version,
        "command": f"python scripts/download_blender.py --install_dir {install_dir} --version {version}",
        "files": [{"path": archive_name, "sha256": actual, "size_bytes": archive.stat().st_size}],
        "notes": (
            f"Official Linux x64 build, verified against {checksum_file.name}. Extracted to {blender_dir.name}/; "
            f"{', '.join(PYTHON_PACKAGES)} installed into the bundled Python."
        ),
    }
    with open(install_dir / "download.yaml", "w") as f:
        yaml.safe_dump(record, f, sort_keys=False)
    print(f"Blender executable: {blender_dir / 'blender'}")


def main():
    """Parse arguments and install Blender."""
    parser = argparse.ArgumentParser(
        description="Download and verify a Blender release for headless scene building and rendering.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--install_dir", type=Path, required=True, help="Directory to download and extract Blender into.")
    parser.add_argument("--version", type=str, default="4.5.18", help="Blender release version.")
    args = parser.parse_args()
    download_blender(**vars(args))


if __name__ == "__main__":
    main()
