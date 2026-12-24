"""Find places by name with OpenStreetMap's Nominatim search, so the manager agent can turn a goal into tiles.

Nominatim returns each match with its OpenStreetMap object, its category and a bounding
box. The tiles of a match are the geohash cells that cover its bounding box, or the one
cell under its point when the box is empty. Nominatim's usage policy asks for an
identifying User-Agent and at most one request per second; a goal needs one request.
"""

import requests
from shapely.geometry import box

from reality_builder.geo import geohash
from reality_builder.geo.map.osm import USER_AGENT

SEARCH_URL = "https://nominatim.openstreetmap.org/search"
# A match covering more tiles than this (a city, say) is reported without its tile list.
MAX_TILES = 30


def geocode(query: str, limit: int = 5, precision: int = geohash.PRECISION) -> list[dict]:
    """Places matching a free-text query, best match first.

    Args:
        query: Place name or address, e.g. "4th and King Caltrain station, San Francisco".
        limit: Most matches to return.
        precision: Geohash precision of the tiles.

    Returns:
        One dict per match: name, osm ("way/123"), category ("railway/station"), lon, lat,
        bbox (west, south, east, north), tile_count, and tiles, the covering geohashes,
        or None when there are more than MAX_TILES.
    """
    response = requests.get(SEARCH_URL, params={"q": query, "format": "jsonv2", "limit": limit},
                            headers={"User-Agent": USER_AGENT}, timeout=30)
    response.raise_for_status()
    dlon, dlat = geohash.cell_size(precision)
    places = []
    for match in response.json():
        lon, lat = float(match["lon"]), float(match["lat"])
        south, north, west, east = (float(v) for v in match["boundingbox"])
        area = box(west, south, east, north)
        count = (int((east - west) / dlon) + 2) * (int((north - south) / dlat) + 2)
        if area.area == 0:
            tiles = [geohash.encode(lon, lat, precision)]
        elif count <= 4 * MAX_TILES:
            tiles = geohash.cover(area, precision)
        else:
            tiles = None
        places.append({"name": match["display_name"], "osm": f"{match['osm_type']}/{match['osm_id']}",
                       "category": f"{match['category']}/{match['type']}", "lon": lon, "lat": lat,
                       "bbox": [west, south, east, north], "tile_count": len(tiles) if tiles else count,
                       "tiles": tiles if tiles and len(tiles) <= MAX_TILES else None})
    return places
