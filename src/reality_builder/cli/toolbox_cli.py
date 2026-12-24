"""Provide wtools, which runs the agent's tool calls from the command line inside a wgit workspace.

Every command prints its result as JSON. Commands that create images print the image
paths, and the agent then looks at the images.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from reality_builder.geo.map.map_data import FEATURE_KINDS
from reality_builder.render.camera import Camera
from reality_builder.cli.toolbox import Toolbox


def floats(text: str) -> list[float]:
    """Comma-separated numbers, e.g. "12.5,-40" -> [12.5, -40.0]."""
    return [float(v) for v in text.split(",")]


def emit(value) -> None:
    """Print a result as JSON (arrays as lists, paths and other objects as strings)."""
    print(json.dumps(value, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o)))


def main():
    """Parse arguments, run one tool and print its result as JSON (images as paths)."""
    parser = argparse.ArgumentParser(prog="wtools", description="Agent tools for a wgit workspace.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--workspace", type=Path, default=Path("."))
    commands = parser.add_subparsers(dest="command", required=True)

    overview = commands.add_parser("overview", help="Aerial map of pulled tiles with local gridlines and OSM features.")
    overview.add_argument("--no_aerial", action="store_true")

    roads = commands.add_parser("roads", help="Road pieces (local meters) from the pulled map.npz files.")
    roads.add_argument("--bounds", type=floats, default=None, help="xmin,ymin,xmax,ymax")
    roads.add_argument("--full", action="store_true", help="Include centerline points and all tags.")

    features = commands.add_parser("features", help="Curbs, rails, areas, buildings or points (local meters) from the pulled map.npz files.")
    features.add_argument("--kind", required=True, choices=FEATURE_KINDS)
    features.add_argument("--bounds", type=floats, default=None, help="xmin,ymin,xmax,ymax")

    height = commands.add_parser("height", help="Terrain height at local x,y.")
    height.add_argument("--xy", type=floats, required=True)

    locate = commands.add_parser("locate", help="Convert between WGS84 lon,lat and local x,y.")
    locate.add_argument("--lonlat", type=floats)
    locate.add_argument("--xy", type=floats)

    def render_options(command):
        """Arguments shared by the render commands."""
        command.add_argument("--name", required=True)
        command.add_argument("--samples", type=int, default=None)
        command.add_argument("--tiles", nargs="+", default=None, help="Tiles to render around (default: editable).")
        command.add_argument("--route_check", action="store_true")

    view = commands.add_parser("view", help="Perspective render from eye toward target (local meters).")
    render_options(view)
    view.add_argument("--eye", type=floats, required=True)
    view.add_argument("--target", type=floats, required=True)
    view.add_argument("--fov", type=float, default=60.0, help="Horizontal field of view in degrees.")
    view.add_argument("--size", type=floats, default=[1280, 720], help="width,height in pixels")

    render = commands.add_parser("render", help="Render cameras from a JSON list of {name, pose, intrinsics, width, height}.")
    render_options(render)
    render.add_argument("--cameras", type=Path, required=True)

    top = commands.add_parser("top-down", help="Orthographic north-up render of a local rectangle.")
    render_options(top)
    top.add_argument("--center", type=floats, required=True)
    top.add_argument("--size", type=floats, required=True, help="width,height in meters")
    top.add_argument("--pixels_per_meter", type=float, default=6.0)

    for name, help_text in (("aerial", "NAIP orthophoto of a local rectangle."),
                            ("compare-aerial", "Aerial | top-down render | blend for checking edges.")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--name", default=name)
        command.add_argument("--center", type=floats, required=True)
        command.add_argument("--size", type=floats, required=True, help="width,height in meters")
        command.add_argument("--pixels_per_meter", type=float, default=4.0)

    photos = commands.add_parser("photos", help="Download geotagged street photos around the editable tiles.")
    photos.add_argument("--radius", type=float, default=200.0)
    photos.add_argument("--limit", type=int, default=40)

    align = commands.add_parser("align", help="Camera pose from 2D-3D landmarks: JSON [{pixel: [u, v], point: [x, y, z]}].")
    align.add_argument("--correspondences", type=Path, required=True)
    align.add_argument("--size", type=floats, required=True, help="Photo width,height in pixels.")
    align.add_argument("--fov", type=float, default=None)

    assets = commands.add_parser("assets", help="List the asset cache (textures, models, ...); look here before downloading.")
    assets.add_argument("--query", default="", help="Only assets whose name or notes contain this text.")

    download = commands.add_parser("asset-download", help=(
        "Download URLs into the asset cache folder <source>/<name>, unpacking zip archives, and write the "
        "folder's download.py and download.yaml (name, version, license, urls, files with sha256, notes)."))
    download.add_argument("--name", required=True, help="<source>/<name>, e.g. ambientcg/Asphalt033.")
    download.add_argument("--urls", nargs="+", required=True)
    download.add_argument("--subfolder", default="", help="Folder inside the asset's folder, e.g. textures for a glTF's images.")
    download.add_argument("--version", default="", help="Variant or release, e.g. 1K-JPG.")
    download.add_argument("--license", required=True, help="License of the files, e.g. CC0.")
    download.add_argument("--notes", default="", help="What the asset is, its real-world size, and its source page.")

    sheet = commands.add_parser("contact-sheet", help="Labeled thumbnail grid of images.")
    sheet.add_argument("--images", type=Path, nargs="+", required=True)
    sheet.add_argument("--name", default="contact_sheet")
    sheet.add_argument("--columns", type=int, default=4)
    sheet.add_argument("--thumb_width", type=int, default=400)

    args = parser.parse_args()
    tools = Toolbox(args.workspace)
    settings = {"samples": args.samples} if getattr(args, "samples", None) else {}

    if args.command == "overview":
        emit({"image": tools.overview(aerial=not args.no_aerial)})
    elif args.command == "roads":
        found = tools.roads(tuple(args.bounds) if args.bounds else None)
        if not args.full:
            found = [{k: r[k] for k in ("tile", "id", "name", "highway", "lanes", "width", "oneway")}
                     | {"start": r["points"][0], "end": r["points"][-1]} for r in found]
        emit(found)
    elif args.command == "features":
        emit(tools.features(args.kind, tuple(args.bounds) if args.bounds else None))
    elif args.command == "height":
        emit({"height": tools.height(*args.xy)})
    elif args.command == "locate":
        emit({"xy": tools.to_local(*args.lonlat)} if args.lonlat else {"lonlat": tools.to_lonlat(*args.xy)})
    elif args.command in ("view", "render", "top-down"):
        settings.update(tiles=args.tiles, route_check=args.route_check)
        if args.command == "view":
            result = tools.view(args.name, args.eye, args.target, args.fov, int(args.size[0]), int(args.size[1]), **settings)
        elif args.command == "render":
            cameras = [Camera.from_dict(c) for c in json.loads(args.cameras.read_text())]
            result = tools.render(cameras, name=args.name, **settings)
        else:
            result = tools.top_down(args.name, args.center, args.size[0], args.size[1], args.pixels_per_meter, **settings)
        report = result["report"]
        emit({"images": result["images"], "seconds": result["seconds"], "errors": report["errors"],
              "route_check": report.get("route_check"), "tiles": report["tiles"]})
    elif args.command == "aerial":
        emit({"image": tools.aerial(args.center, args.size[0], args.size[1], args.pixels_per_meter)})
    elif args.command == "compare-aerial":
        emit({"image": tools.compare_aerial(args.name, args.center, args.size[0], args.size[1], args.pixels_per_meter)})
    elif args.command == "photos":
        emit([{k: r[k] for k in ("file", "title", "local", "distance", "license", "author", "description")} for r in tools.photos(args.radius, args.limit)])
    elif args.command == "align":
        pairs = json.loads(args.correspondences.read_text())
        emit(tools.align([p["pixel"] for p in pairs], [p["point"] for p in pairs], int(args.size[0]), int(args.size[1]), args.fov))
    elif args.command == "assets":
        emit(tools.assets(args.query))
    elif args.command == "asset-download":
        emit(tools.asset_download(args.name, args.urls, args.subfolder, args.version, args.license, args.notes))
    elif args.command == "contact-sheet":
        emit({"image": tools.contact_sheet(args.images, args.name, args.columns, args.thumb_width)})


if __name__ == "__main__":
    main()
