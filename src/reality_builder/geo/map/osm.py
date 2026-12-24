"""Download OpenStreetMap features inside a WGS84 bounding box.

The download first queries Overpass mirrors for the features that the importer uses. If
every mirror fails, it falls back to the OpenStreetMap editing API (`/api/0.6/map`), which
returns complete ways for small regions. Responses are cached by query, so a pull never
fetches the same region twice.
"""

import hashlib
import json
import time
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path

import requests

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
OSM_API_URL = "https://api.openstreetmap.org/api/0.6/map"
USER_AGENT = "reality-builder/0.0.1"

# Ways and nodes the tile importer reads; `(._;>;)` adds the nodes of every way so
# geometry is complete even for nodes outside the box.
OVERPASS_QUERY = """
[out:json][timeout:90];
(
  way["highway"]({s},{w},{n},{e});
  way["area:highway"]({s},{w},{n},{e});
  way["barrier"="kerb"]({s},{w},{n},{e});
  way["building"]({s},{w},{n},{e});
  way["building:part"]({s},{w},{n},{e});
  way["railway"]({s},{w},{n},{e});
  way["public_transport"="platform"]({s},{w},{n},{e});
  way["amenity"="shelter"]({s},{w},{n},{e});
  node["highway"]({s},{w},{n},{e});
  node["natural"="tree"]({s},{w},{n},{e});
  node["barrier"]({s},{w},{n},{e});
  node["amenity"]({s},{w},{n},{e});
  node["man_made"]({s},{w},{n},{e});
);
(._;>;);
out body;
"""


@dataclass
class OsmData:
    """Nodes and ways from one OSM download.

    Attributes:
        nodes: Node ID to (lon, lat, tags).
        ways: Way ID to (node IDs, tags).
    """

    nodes: dict[int, tuple[float, float, dict]]
    ways: dict[int, tuple[list[int], dict]]


def parse_overpass(payload: dict) -> OsmData:
    """Read an Overpass JSON response (also the cache format).

    Args:
        payload: Parsed JSON with an "elements" list of nodes and ways.

    Returns:
        Nodes and ways; relations are ignored.
    """
    nodes, ways = {}, {}
    for element in payload["elements"]:
        if element["type"] == "node":
            nodes[element["id"]] = (element["lon"], element["lat"], element.get("tags", {}))
        elif element["type"] == "way":
            ways[element["id"]] = (element["nodes"], element.get("tags", {}))
    return OsmData(nodes, ways)


def parse_osm_xml(text: str) -> OsmData:
    """Read an OSM XML document as returned by the editing API.

    Args:
        text: OSM XML with <node> and <way> elements.

    Returns:
        Nodes and ways; relations are ignored.
    """
    root = ElementTree.fromstring(text)
    nodes, ways = {}, {}
    for element in root:
        tags = {tag.get("k"): tag.get("v") for tag in element.findall("tag")}
        if element.tag == "node":
            nodes[int(element.get("id"))] = (float(element.get("lon")), float(element.get("lat")), tags)
        elif element.tag == "way":
            ways[int(element.get("id"))] = ([int(nd.get("ref")) for nd in element.findall("nd")], tags)
    return OsmData(nodes, ways)


def fetch_osm(bounds: tuple[float, float, float, float], cache_dir: Path) -> OsmData:
    """Download OSM features inside a box, using a response cache.

    Each Overpass mirror is tried twice with a growing pause; if all fail, the OSM
    editing API is used. Either response is cached in Overpass JSON form under a hash
    of the query, so later pulls of the same region read the cache.

    Args:
        bounds: (west, south, east, north) in WGS84 degrees.
        cache_dir: Directory for cached responses.

    Returns:
        Nodes and ways inside the box, with complete geometry for every way.

    Raises:
        RuntimeError: Every source failed; the message lists each error.
    """
    west, south, east, north = bounds
    query = OVERPASS_QUERY.format(w=west, s=south, e=east, n=north)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{hashlib.sha256(query.encode()).hexdigest()[:16]}.json"
    if cache_path.exists():
        return parse_overpass(json.loads(cache_path.read_text()))

    headers = {"User-Agent": USER_AGENT}
    errors = []
    for url in OVERPASS_URLS:
        for attempt in range(2):
            try:
                response = requests.post(url, data={"data": query}, headers=headers, timeout=120)
                response.raise_for_status()
                payload = response.json()
                payload["source"] = url
                cache_path.write_text(json.dumps(payload))
                return parse_overpass(payload)
            except (requests.RequestException, ValueError) as error:
                errors.append(f"{url}: {error}")
                time.sleep(2 * (attempt + 1))

    # The editing API returns every element in the box (no tag filter) with complete ways.
    try:
        response = requests.get(
            OSM_API_URL, params={"bbox": f"{west},{south},{east},{north}"}, headers=headers, timeout=120
        )
        response.raise_for_status()
    except requests.RequestException as error:
        raise RuntimeError("OSM download failed:\n" + "\n".join(errors + [f"{OSM_API_URL}: {error}"])) from error
    data = parse_osm_xml(response.text)
    payload = {
        "source": OSM_API_URL,
        "elements": [{"type": "node", "id": i, "lon": lon, "lat": lat, "tags": tags} for i, (lon, lat, tags) in data.nodes.items()]
        + [{"type": "way", "id": i, "nodes": refs, "tags": tags} for i, (refs, tags) in data.ways.items()],
    }
    cache_path.write_text(json.dumps(payload))
    return data
