"""Convert between longitude/latitude and the local metric frame shared by a whole world.

The local frame measures positions in meters from one regional origin. The x axis points
east, the y axis points north, and the z axis points up.

Horizontal coordinates are computed in two steps. First, a WGS84 point (the longitude and
latitude system used by GPS) is placed on the WGS84 ellipsoid and converted to
Earth-centered Cartesian coordinates. Second, PROJ's topocentric conversion expresses that
point relative to the origin, with axes pointing east and north. Heights are not converted:
they come directly from the elevation model, so z = 0 is the elevation model's vertical
datum rather than the ellipsoid surface. Over a city-sized region, this choice moves
horizontal positions by well under a centimeter.

Every tile of a world uses the same origin, so coordinates computed in neighboring tiles
agree along their shared edges:

         y (north)
         ^
         |   z (up) points out of the page
         |
         o-----> x (east)
       origin (lon, lat) from world.yaml
"""

from dataclasses import dataclass, field

import numpy as np
from pyproj import Transformer


@dataclass(frozen=True)
class LocalFrame:
    """Topocentric frame anchored at a regional origin.

    Attributes:
        lon: Origin longitude in degrees.
        lat: Origin latitude in degrees.
    """

    lon: float
    lat: float
    _transformer: Transformer = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        pipeline = (
            "+proj=pipeline "
            "+step +proj=unitconvert +xy_in=deg +xy_out=rad "
            "+step +proj=cart +ellps=WGS84 "
            f"+step +proj=topocentric +ellps=WGS84 +lon_0={self.lon} +lat_0={self.lat} +h_0=0"
        )
        object.__setattr__(self, "_transformer", Transformer.from_pipeline(pipeline))

    def to_local(self, lon, lat) -> np.ndarray:
        """Convert WGS84 coordinates to local meters.

        Args:
            lon: Longitudes in degrees, scalar or array.
            lat: Latitudes in degrees, same shape as lon.

        Returns:
            Local (x, y) in meters with shape (..., 2).
        """
        lon, lat = np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
        x, y, _ = self._transformer.transform(lon, lat, np.zeros_like(lon))
        return np.stack([x, y], axis=-1)

    def to_lonlat(self, x, y) -> np.ndarray:
        """Convert local meters to WGS84 coordinates (inverse of to_local).

        Args:
            x: East offsets from the origin in meters, scalar or array.
            y: North offsets from the origin in meters, same shape as x.

        Returns:
            (lon, lat) in degrees with shape (..., 2).
        """
        x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
        lon, lat, _ = self._transformer.transform(x, y, np.zeros_like(x), direction="INVERSE")
        return np.stack([lon, lat], axis=-1)

    def to_dict(self) -> dict:
        """Origin as stored in world.yaml and tile metadata: {"lon": ..., "lat": ...}."""
        return {"lon": self.lon, "lat": self.lat}
