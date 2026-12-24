"""Encode geohash tiles, compute their bounds and neighbors, and cover polygons with them.

A geohash names a rectangular cell of longitude and latitude with a short string. Each
character adds 5 bits, and the bits alternate between longitude and latitude. A
seven-character geohash therefore has 35 bits: 18 for longitude and 17 for latitude. Every
seven-character tile spans 360 / 2^18 degrees of longitude and 180 / 2^17 degrees of
latitude, which is about 121 m by 153 m in San Francisco.

Internally, a tile is addressed by an integer column i, counted from west to east, and an
integer row j, counted from south to north. The eight neighbors of tile (i, j) are named by
compass direction:

            i-1      i       i+1
         +-------+-------+-------+
    j+1  |  NW   |   N   |  NE   |
         +-------+-------+-------+
    j    |   W   | (i,j) |   E   |
         +-------+-------+-------+
    j-1  |  SW   |   S   |  SE   |
         +-------+-------+-------+
"""

import math

from shapely.geometry import Polygon, box
from shapely.ops import unary_union

BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"
DECODE = {c: i for i, c in enumerate(BASE32)}
PRECISION = 7


def cell_size(precision: int = PRECISION) -> tuple[float, float]:
    """Tile size in degrees.

    Each character carries 5 bits; longitude takes the even bits and gets the extra
    bit when the total is odd.

    Args:
        precision: Number of geohash characters.

    Returns:
        (longitude span, latitude span) of one geohash cell in degrees.
    """
    bits = 5 * precision
    lon_bits = (bits + 1) // 2
    lat_bits = bits // 2
    return 360.0 / 2**lon_bits, 180.0 / 2**lat_bits


def encode(lon: float, lat: float, precision: int = PRECISION) -> str:
    """Geohash of the cell containing a WGS84 point.

    Args:
        lon: Longitude in degrees.
        lat: Latitude in degrees.
        precision: Number of geohash characters.

    Returns:
        Geohash string such as "9q8yyv4".
    """
    dlon, dlat = cell_size(precision)
    i = math.floor((lon + 180.0) / dlon)
    j = math.floor((lat + 90.0) / dlat)
    return encode_index(i, j, precision)


def encode_index(i: int, j: int, precision: int = PRECISION) -> str:
    """Geohash of the cell at integer column i and row j.

    Bits alternate longitude, latitude, longitude, ... starting from the most
    significant bit, and every 5 bits become one base-32 character.

    Args:
        i: Column index counted from longitude -180.
        j: Row index counted from latitude -90.
        precision: Number of geohash characters.

    Returns:
        Geohash string of the cell.
    """
    bits = 5 * precision
    lon_bits = (bits + 1) // 2
    lat_bits = bits // 2
    interleaved = 0
    for k in range(bits):
        if k % 2 == 0:
            bit = (i >> (lon_bits - 1 - k // 2)) & 1
        else:
            bit = (j >> (lat_bits - 1 - k // 2)) & 1
        interleaved = (interleaved << 1) | bit
    return "".join(BASE32[(interleaved >> (5 * (precision - 1 - c))) & 31] for c in range(precision))


def decode_index(geohash: str) -> tuple[int, int]:
    """Integer column and row of a geohash cell (inverse of encode_index).

    Args:
        geohash: Geohash string.

    Returns:
        (i, j): column counted from longitude -180 and row counted from latitude -90.
    """
    precision = len(geohash)
    bits = 5 * precision
    interleaved = 0
    for c in geohash:
        interleaved = (interleaved << 5) | DECODE[c]
    i = j = 0
    for k in range(bits):
        bit = (interleaved >> (bits - 1 - k)) & 1
        if k % 2 == 0:
            i = (i << 1) | bit
        else:
            j = (j << 1) | bit
    return i, j


def bounds(geohash: str) -> tuple[float, float, float, float]:
    """WGS84 bounds of a geohash cell.

    Args:
        geohash: Geohash string.

    Returns:
        (west, south, east, north) in degrees.
    """
    dlon, dlat = cell_size(len(geohash))
    i, j = decode_index(geohash)
    west, south = -180.0 + i * dlon, -90.0 + j * dlat
    return west, south, west + dlon, south + dlat


def neighbors(geohash: str) -> list[str]:
    """The eight cells surrounding a geohash.

    Args:
        geohash: Geohash string.

    Returns:
        Geohashes in the order NW, N, NE, W, E, SW, S, SE (see the module figure).
    """
    i, j = decode_index(geohash)
    precision = len(geohash)
    return [
        encode_index(i + di, j + dj, precision)
        for dj in (1, 0, -1)
        for di in (-1, 0, 1)
        if (di, dj) != (0, 0)
    ]


def cover(polygon: Polygon, precision: int = PRECISION) -> list[str]:
    """Geohash cells whose interior overlaps a WGS84 polygon.

    Cells that only touch the polygon along an edge or corner are excluded, so a bbox
    drawn exactly on tile edges selects just the tiles inside it.

    Args:
        polygon: Selection in (longitude, latitude) degrees.
        precision: Number of geohash characters.

    Returns:
        Sorted geohashes of the covering cells.
    """
    dlon, dlat = cell_size(precision)
    west, south, east, north = polygon.bounds
    i0, i1 = math.floor((west + 180.0) / dlon), math.floor((east + 180.0) / dlon)
    j0, j1 = math.floor((south + 90.0) / dlat), math.floor((north + 90.0) / dlat)
    cells = []
    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            cell = box(-180.0 + i * dlon, -90.0 + j * dlat, -180.0 + (i + 1) * dlon, -90.0 + (j + 1) * dlat)
            if polygon.intersection(cell).area > 0:
                cells.append(encode_index(i, j, precision))
    return sorted(cells)


def region(geohashes: list[str]) -> Polygon:
    """Union of geohash cells as a WGS84 polygon; cover(region(tiles)) returns the same tiles."""
    return unary_union([box(*bounds(g)) for g in geohashes])


def ring(geohashes: list[str]) -> list[str]:
    """Cells around a selection: every eight-connected neighbor not in the selection.

    wgit pulls this ring read-only around the editable tiles (E), so renders
    and boundary checks see the surrounding world (r):

        r r r r
        r E E r
        r E E r
        r r r r

    Args:
        geohashes: Selected cells.

    Returns:
        Sorted geohashes of the ring.
    """
    selected = set(geohashes)
    return sorted({n for g in geohashes for n in neighbors(g)} - selected)
