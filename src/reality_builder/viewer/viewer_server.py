"""Serve the browser viewer, where the owner of a world views it in 3D and directs its manager agent.

    world-viewer --world_dir ~/Projects/data/reality_builder/worlds/sf

The server binds to 127.0.0.1:8765 by default; from another machine, forward the port over
SSH (`ssh -L 8765:localhost:8765 <host>`) and open http://localhost:8765. The page loads
Leaflet, three.js and OpenStreetMap map tiles from the internet. Requests that build or render
run in a headless Blender process and return when it finishes, so each request runs on its own
thread and the page stays responsive meanwhile. Tile requests name a source (see viewer.py):
`commit=<sha>` or `worker=<name>` in the query, or {"commit": ...} or {"worker": ...} as
"source" in the body; without one they read the latest accepted world. The agents do not
depend on the server: it shows what they leave in the world directory, and starts the manager
when the owner sends it a message. The server answers these requests:

    GET  /                          the viewer page
    GET  /static/<name>.js, .css    the page's scripts and styles
    GET  /api/world                 world name, center, sun direction, tile limit and head commit
    GET  /api/commits               accepted commits of main, newest first
    GET  /api/tiles?bbox=w,s,e,n    a source's tiles in a WGS84 box, with their cost totals
    GET  /api/cover?bbox=w,s,e,n    tiles covering a box (or the tile at a point), and whether the source has each
    POST /api/create  {tiles}       create missing tiles; downloads map and elevation data
    POST /api/load    {tiles, source}   export a source's tiles to glTF; returns one .gltf URL per tile
    POST /api/render  {tiles, source, camera, width, height, samples}   render the page's view with Cycles
    GET  /api/pull_requests         every pull request record
    POST /api/review  {pull_id, approve, notes}   the owner's review
    POST /api/accept  {pull_id}     merge an approved pull request
    GET  /api/workers               every worker, with its run, open pull request and scene.py save times
    GET  /api/activity?since=t      activity of every worker after a time (seconds since the epoch)
    GET  /api/chat?since=n          the manager's chat from entry n on, and whether the manager runs, is busy or crashed
    POST /api/chat    {message}     send the manager a message, such as a goal, and start it if it is not running
    POST /api/stop_manager          stop the manager; its workers keep running
    GET  /image?path=<path>         a worker's render
    GET  /gltf/<key>.gltf, .bin     a tile's export
    GET  /gltf/textures/<hash>.jpg  an image shared by the exports (or .png)
    GET  /renders/<id>/view.png     a rendered view
"""

import argparse
import json
import re
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from reality_builder.viewer.viewer import WorldViewer

STATIC_DIR = Path(__file__).resolve().parent / "static"
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".gltf": "model/gltf+json",
                 ".bin": "application/octet-stream", ".jpg": "image/jpeg", ".png": "image/png"}
STATIC_PATH = re.compile(r"/static/([a-z_]+\.(?:js|css))")
GLTF_PATH = re.compile(r"/gltf/([0-9a-f]{64}\.(?:gltf|bin)|textures/[0-9a-f]{16}\.(?:jpg|png))")
RENDER_PATH = re.compile(r"/renders/([0-9]{8}-[0-9]{6}-[0-9]{6})/view\.png")


def parse_bbox(query: dict) -> tuple[float, float, float, float]:
    """The "bbox" query parameter, "west,south,east,north" in WGS84 degrees."""
    values = tuple(float(v) for v in query["bbox"][0].split(","))
    if len(values) != 4:
        raise ValueError("bbox must be west,south,east,north")
    return values


def source_spec(query: dict) -> dict | None:
    """The tile source named in a query: {"worker": name}, {"commit": sha}, or None for the latest accepted world."""
    for kind in ("worker", "commit"):
        if kind in query:
            return {kind: query[kind][0]}
    return None


class ViewerRequestHandler(BaseHTTPRequestHandler):
    """Answers the viewer's requests; the WorldViewer is the server's `viewer` attribute."""

    def do_GET(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        viewer = self.server.viewer
        if url.path in ("/", "/index.html"):
            self.send_file(STATIC_DIR / "index.html")
        elif match := STATIC_PATH.fullmatch(url.path):
            self.send_file(STATIC_DIR / match.group(1))
        elif url.path == "/api/world":
            self.answer(viewer.info)
        elif url.path == "/api/commits":
            self.answer(viewer.commits)
        elif url.path == "/api/tiles":
            self.answer(lambda: viewer.tiles_in(viewer.source(source_spec(query)), parse_bbox(query)))
        elif url.path == "/api/cover":
            self.answer(lambda: viewer.cover(viewer.source(source_spec(query)), parse_bbox(query)))
        elif url.path == "/api/pull_requests":
            self.answer(viewer.api.pull_requests)
        elif url.path == "/api/workers":
            self.answer(viewer.workers)
        elif url.path == "/api/activity":
            self.answer(lambda: viewer.activity(float(query.get("since", ["0"])[0])))
        elif url.path == "/api/chat":
            self.answer(lambda: viewer.chat(int(query.get("since", ["0"])[0])))
        elif url.path == "/image":
            try:
                path = viewer.image(query["path"][0])
            except (KeyError, ValueError) as error:
                self.send_json({"error": str(error)}, HTTPStatus.NOT_FOUND)
                return
            self.send_file(path)
        elif viewer.sky_image and url.path == f"/sky/{viewer.sky_image.name}":
            self.send_file(viewer.sky_image)
        elif match := GLTF_PATH.fullmatch(url.path):
            self.send_file(viewer.cache_dir / "gltf" / match.group(1))
        elif match := RENDER_PATH.fullmatch(url.path):
            self.send_file(viewer.cache_dir / "renders" / match.group(1) / "view.png")
        else:
            self.send_json({"error": f"No page at {url.path}"}, HTTPStatus.NOT_FOUND)

    def do_POST(self):
        viewer = self.server.viewer
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/api/create":
            self.answer(lambda: viewer.create(body["tiles"]))
        elif self.path == "/api/load":
            self.answer(lambda: viewer.load(viewer.source(body.get("source")), body["tiles"]))
        elif self.path == "/api/render":
            self.answer(lambda: viewer.render(viewer.source(body.get("source")), body["tiles"], body["camera"], int(body["width"]),
                                              int(body["height"]), int(body.get("samples", 64))))
        elif self.path == "/api/review":
            self.answer(lambda: viewer.review(int(body["pull_id"]), bool(body["approve"]), str(body.get("notes", ""))))
        elif self.path == "/api/accept":
            self.answer(lambda: viewer.accept(int(body["pull_id"])))
        elif self.path == "/api/chat":
            self.answer(lambda: viewer.message(str(body["message"])))
        elif self.path == "/api/stop_manager":
            self.answer(viewer.stop_manager)
        else:
            self.send_json({"error": f"No action at {self.path}"}, HTTPStatus.NOT_FOUND)

    def answer(self, compute) -> None:
        """Send compute()'s result as JSON; bad input is a 400 and any other failure a 500 with its message."""
        try:
            self.send_json(compute())
        except (KeyError, TypeError, ValueError) as error:
            self.send_json({"error": f"{type(error).__name__}: {error}"}, HTTPStatus.BAD_REQUEST)
        except Exception as error:  # noqa: BLE001 - the page shows the message instead of a dropped connection
            traceback.print_exc()
            self.send_json({"error": str(error)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def send_json(self, value, status: HTTPStatus = HTTPStatus.OK) -> None:
        """Send a JSON response."""
        self.send_bytes(json.dumps(value, default=str).encode(), "application/json", status)

    def send_file(self, path: Path) -> None:
        """Send a file, typed by its extension, or a 404 if it does not exist."""
        if not path.is_file():
            self.send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return
        self.send_bytes(path.read_bytes(), CONTENT_TYPES.get(path.suffix, "application/octet-stream"))

    def send_bytes(self, data: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        """Send a response body."""
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        # Exports and renders are named by content or time and never change; the page, API answers and panel images can.
        immutable = not content_type.startswith(("text/", "application/json")) and not self.path.startswith("/image")
        self.send_header("Cache-Control", "max-age=31536000, immutable" if immutable else "no-cache")
        self.end_headers()
        self.wfile.write(data)


def serve(viewer: WorldViewer, host: str, port: int) -> None:
    """Serve the viewer until interrupted."""
    server = ThreadingHTTPServer((host, port), ViewerRequestHandler)
    server.viewer = viewer
    print(f"Viewer for {viewer.api.world_dir} at http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main():
    parser = argparse.ArgumentParser(
        prog="world-viewer",
        description=(
            "Browser viewer for a world: view the accepted world at any commit or follow a worker live in 3D, render "
            "views with Cycles, give the manager agent goals, and review and accept pull requests."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--world_dir", type=Path, required=True, help="World directory created by wgit init.")
    parser.add_argument("--host", default="127.0.0.1", help="Address to bind.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--cache_dir", type=Path, default=None,
                        help="Snapshots, exports, job logs and renders; defaults to outputs/viewer/<world name>.")
    parser.add_argument("--workspaces_dir", type=Path, default=None,
                        help="Where a manager started here puts new workers' workspaces; defaults to workspaces/ next to the worlds folder.")
    parser.add_argument("--manager_config", type=Path, default=None,
                        help="Agent config of a manager started here; defaults to configs/agent/claude_code_opus_5_6.yaml.")
    args = parser.parse_args()
    viewer = WorldViewer(args.world_dir, args.cache_dir, args.workspaces_dir, args.manager_config)
    serve(viewer, args.host, args.port)


if __name__ == "__main__":
    main()
