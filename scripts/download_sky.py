r"""Download the photographed sky that lights the renders into the asset cache.

    python scripts/download_sky.py \
        --asset_cache ~/Projects/data/reality_builder/assets

The sky is an equirectangular HDR image from Poly Haven. Its folder in the cache gets a
download.yaml with the checksum. configs/render/default.yaml names the file as `sky_image`.
"""

import argparse
from pathlib import Path

from reality_builder.cli.asset_cache import AssetCache

SKY = "kloofendal_48d_partly_cloudy_puresky"


def download_sky(asset_cache: Path) -> None:
    """Download the sky image unless the cache already has it.

    Args:
        asset_cache: Asset cache directory.
    """
    cache = AssetCache(asset_cache)
    name = f"polyhaven/{SKY}"
    if (cache.folder(name) / "download.yaml").exists():
        print(f"already in the cache: {cache.folder(name)}")
        return
    record = cache.download(
        name,
        [f"https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/8k/{SKY}_8k.hdr"],
        version="8k",
        license="CC0",
        notes="Sky with scattered clouds and the sun 48 degrees above the horizon, as an equirectangular HDR image; "
              f"https://polyhaven.com/a/{SKY}",
    )
    print(f"downloaded to {record['folder']}")


def main():
    parser = argparse.ArgumentParser(
        description="Download the photographed sky that lights the renders into the asset cache.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--asset_cache",
        type=Path,
        required=True,
        help="Asset cache directory, the same as asset_cache in the agent config.",
    )
    args = parser.parse_args()

    download_sky(**vars(args))


if __name__ == "__main__":
    main()
