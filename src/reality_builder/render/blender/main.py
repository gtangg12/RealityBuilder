"""Build the tiles of a render job in Blender and render its cameras.

Blender runs this file as its entry point:

    blender -b --factory-startup --python main.py -- job.json

The job file is written by reality_builder.render.render.Renderer. It lists the tile
directories, the asset cache, the cameras, the render settings and the output
directory. It may also name the tiles to build, when the other listed tiles
only supply map and elevation data to their neighbors, and a directory for glTF exports.
Each tile's scene.py runs in isolation, so a tile that raises an error is reported and the
rest of the scene still renders.

One job runs in five steps:

    1. Load every listed tile's map and elevation into a Scene.
    2. Run the scene.py build(tile) of each tile to build, in geohash order, recording any errors.
       Every object a tile's build creates goes into that tile's collection, named
       `<geohash>:<name>`, and objects whose bounding box center lies outside the tile are
       listed in the report.
    3. Give every mesh without UVs meter UVs, set up Cycles, the sky, the haze and the ground
       beyond the built tiles, run the route check, and render each camera.
    4. If the job asks for it, bake the materials that glTF cannot carry and export each built
       tile to glTF.
    5. Write report.json with each tile's build time, object count and objects outside the
       tile, together with the errors, the route check, the image paths and the exported
       files.
"""

import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path


def run_tile_scene(context) -> None:
    """Import a tile's scene.py under a unique module name and call its build(tile)."""
    spec = importlib.util.spec_from_file_location(f"scene_{context.geohash}", context.path / "scene.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.build(context)


def claim_objects(context, objects) -> list[str]:
    """Move objects a tile's build created into the tile's collection.

    Each object is renamed `<geohash>:<name>`. Objects linked to no scene are left alone.

    Args:
        context: SceneContext of the tile that was built.
        objects: Objects created while the tile's scene.py ran.

    Returns:
        Names of the claimed objects whose bounding box center lies outside the tile.
    """
    import bpy
    from mathutils import Vector
    from shapely.geometry import Point

    bpy.context.view_layer.update()
    inside = context.polygon.buffer(0.01)
    outside = []
    for obj in objects:
        if not obj.users_scene:
            continue
        if context.collection not in obj.users_collection:
            for collection in list(obj.users_collection):
                collection.objects.unlink(obj)
            context.collection.objects.link(obj)
        prefix = f"{context.geohash}:"
        obj.name = prefix + obj.name.removeprefix(prefix)
        center = sum((obj.matrix_world @ Vector(corner) for corner in obj.bound_box), Vector()) / 8
        if not inside.covers(Point(center.x, center.y)):
            outside.append(obj.name)
    return outside


def main() -> None:
    """Run the job named after `--` on Blender's command line."""
    job = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
    sys.path.insert(0, job["src_dir"])
    sys.dont_write_bytecode = True
    import bpy

    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    from reality_builder.scene.mesh import add_meter_uvs
    from reality_builder.render.blender.render import add_far_ground, render_camera, route_check, setup_haze, setup_render, setup_world
    from reality_builder.scene.scene import Scene, SceneContext, ground_material
    from reality_builder.render.camera import Camera

    bpy.ops.wm.read_factory_settings(use_empty=True)
    blender_scene = bpy.context.scene
    output_dir = Path(job["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"tiles": {}, "images": [], "errors": {}}

    settings = job.get("settings", {})
    asset_cache = Path(job["asset_cache"]) if job.get("asset_cache") else None
    scene = Scene([Path(p) for p in job["tiles"]], blender_scene, asset_cache)
    build = sorted(job.get("build_tiles") or scene.tiles)
    for geohash in build:
        start = time.time()
        context = SceneContext(scene, geohash)
        scene.contexts[geohash] = context
        existing = {obj.as_pointer() for obj in bpy.data.objects}
        try:
            if (context.path / "scene.py").exists():
                run_tile_scene(context)
        except Exception:  # noqa: BLE001 - a broken tile must not hide the others
            report["errors"][geohash] = traceback.format_exc()
        outside = claim_objects(context, [obj for obj in bpy.data.objects if obj.as_pointer() not in existing])
        report["tiles"][geohash] = {
            "seconds": round(time.time() - start, 2),
            "objects": len(context.collection.all_objects),
            "objects_outside": outside,
        }
    for mesh in bpy.data.meshes:
        add_meter_uvs(mesh)

    setup_render(blender_scene, settings)
    setup_world(blender_scene, settings)
    if job["cameras"]:
        setup_haze(blender_scene, settings)
        built = [scene.tiles[g]["map"] for g in build]
        footprint = unary_union([Polygon(m.corners) for m in built if m is not None])
        if not footprint.is_empty:
            add_far_ground(blender_scene, footprint, scene.base_height - 0.5, scene.height, ground_material())
    if job.get("route_check_tiles"):
        report["route_check"] = route_check(scene, job["route_check_tiles"])
    for camera_data in job["cameras"]:
        camera = Camera.from_dict(camera_data)
        path = output_dir / f"{camera.name}.png"
        render_camera(blender_scene, camera, str(path))
        report["images"].append(str(path))
    if job.get("export_dir"):
        from reality_builder.render.blender.export import export_tiles

        report["exports"] = export_tiles(scene, build, Path(job["export_dir"]))
    (output_dir / "report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
