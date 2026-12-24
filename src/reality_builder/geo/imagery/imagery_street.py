"""Download geotagged street photographs from Wikimedia Commons and record their license attribution.

`download_photos` writes this layout:

    <output_dir>/
        photo_000.jpg ...   thumbnails, nearest photo first
        photos.json         per photo: file, title, lat, lon, distance, url, page,
                            license, author, description, date, size
"""

import json
import re
from pathlib import Path
from urllib.parse import urlparse

import requests

API_URL = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "reality-builder/0.0.1 (research software)"}


def search_photos(lon: float, lat: float, radius_meters: float = 150.0, limit: int = 100) -> list[dict]:
    """Commons image files geotagged within a radius, nearest first.

    Args:
        lon: Search center longitude in degrees.
        lat: Search center latitude in degrees.
        radius_meters: Search radius (the API caps it at 10 km).
        limit: Maximum number of results.

    Returns:
        One dict per JPEG or PNG file: title, lat, lon and distance in meters.
    """
    params = {
        "action": "query", "list": "geosearch", "gscoord": f"{lat}|{lon}", "gsradius": int(min(radius_meters, 10000)),
        "gsnamespace": 6, "gslimit": limit, "format": "json",
    }
    response = requests.get(API_URL, params=params, headers=HEADERS, timeout=60)
    response.raise_for_status()
    return [
        {"title": r["title"], "lat": r["lat"], "lon": r["lon"], "distance": r["dist"]}
        for r in response.json()["query"]["geosearch"]
        if re.search(r"\.(jpe?g|png)$", r["title"], re.IGNORECASE)
    ]


def photo_details(titles: list[str], width: int = 1600) -> dict[str, dict]:
    """Thumbnail URL, license, author, description and capture date per file title.

    Titles are queried in batches of 40; HTML in the metadata is stripped.

    Args:
        titles: Commons file titles ("File:...").
        width: Thumbnail width in pixels.

    Returns:
        Title to {url, page, license, author, description, date, size}.
    """
    details = {}
    for start in range(0, len(titles), 40):
        params = {
            "action": "query", "titles": "|".join(titles[start : start + 40]), "prop": "imageinfo",
            "iiprop": "url|extmetadata|size", "iiurlwidth": width, "format": "json",
        }
        response = requests.get(API_URL, params=params, headers=HEADERS, timeout=60)
        response.raise_for_status()
        for page in response.json()["query"]["pages"].values():
            if "imageinfo" not in page:
                continue
            info = page["imageinfo"][0]
            meta = {k: re.sub(r"<[^>]+>", "", str(v.get("value", ""))) for k, v in info.get("extmetadata", {}).items()}
            details[page["title"]] = {
                "url": info.get("thumburl", info["url"]),
                "page": info.get("descriptionurl"),
                "license": meta.get("LicenseShortName", ""),
                "author": meta.get("Artist", "").strip(),
                "description": meta.get("ImageDescription", "").strip()[:300],
                "date": meta.get("DateTimeOriginal", meta.get("DateTime", "")),
                "size": [info.get("width"), info.get("height")],
            }
    return details


def download_photos(lon: float, lat: float, radius_meters: float, output_dir: Path, limit: int = 40) -> list[dict]:
    """Download nearby photos into output_dir and record attribution in photos.json.

    Files already on disk are not downloaded again.

    Args:
        lon: Search center longitude in degrees.
        lat: Search center latitude in degrees.
        radius_meters: Search radius.
        output_dir: Directory for the photos and photos.json.
        limit: Maximum number of photos.

    Returns:
        The photos.json records.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    found = search_photos(lon, lat, radius_meters, limit)
    details = photo_details([p["title"] for p in found])
    records = []
    for index, photo in enumerate(found):
        detail = details.get(photo["title"])
        if detail is None:
            continue
        filename = f"photo_{index:03d}{Path(urlparse(detail['url']).path).suffix.lower() or '.jpg'}"
        path = output_dir / filename
        if not path.exists():
            response = requests.get(detail["url"], headers=HEADERS, timeout=120)
            if response.status_code != 200:
                continue
            path.write_bytes(response.content)
        records.append({"file": filename, **photo, **detail})
    (output_dir / "photos.json").write_text(json.dumps(records, indent=2))
    return records
