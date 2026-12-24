"""Light and render a built scene, and check that its roads are drivable. This module runs inside Blender.

The scene is lit by a photographed sky, turned so that its sun stands at the configured
azimuth, or by a physical sky and a sun lamp if that photograph is not downloaded. Two
additions make distant parts of a view read as distant. A ground plane continues past the
built tiles to the horizon, and the compositor adds aerial haze, blending each pixel toward
the horizon color by the mist pass, which grows with distance from the camera. The film is
rendered transparent and the sky is laid back in from the environment pass, so the sky
keeps its own color:

    render layer --Image--> mix with haze color (factor: mist x haze_strength)
                 --Alpha--> set alpha --> alpha over the Env pass --> composite

Orthographic views get no haze. Each view is rendered to linear colors and then exposed as
a camera on automatic would do it: the view's average brightness is brought to middle gray,
so that a platform in the shade is as easy to see as a street in the sun.

The rest of the code describes cameras with OpenCV conventions, so each camera is converted
to Blender's conventions before it renders. The route check samples every vehicle road along
its centerline and casts a ray downward at each sample, to confirm that the surface under the
road is continuous road and has no steps.
"""

import math
from pathlib import Path

import bpy
import numpy as np
import shapely
from mathutils import Matrix, Vector
from shapely.geometry import Polygon, box

from reality_builder.render.camera import Camera

# Blender cameras look down -z with +y up; OpenCV cameras look down +z with +y down.
OPENCV_TO_BLENDER = np.diag([1.0, -1.0, -1.0])
LUMINANCE = np.array([0.2126, 0.7152, 0.0722])  # weights of linear red, green and blue
MIDDLE_GRAY = 0.18


def setup_render(scene: bpy.types.Scene, settings: dict) -> None:
    """Configure Cycles: denoised path tracing, AgX color, PNG output, GPU when available.

    Args:
        scene: Scene to configure.
        settings: Render settings; reads samples, look, exposure and device ("GPU" tries
            OptiX, then CUDA, and stays on the CPU if neither has a device).
    """
    scene.render.engine = "CYCLES"
    scene.cycles.samples = int(settings.get("samples", 64))
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = settings.get("look", "AgX - Medium High Contrast")
    scene["exposure"] = float(settings.get("exposure", 0.0))
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.resolution_percentage = 100
    if settings.get("device", "GPU") == "GPU":
        preferences = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA"):
            try:
                preferences.compute_device_type = backend
            except TypeError:
                continue
            preferences.get_devices()
            devices = [d for d in preferences.devices if d.type == backend]
            if devices:
                for device in preferences.devices:
                    device.use = device.type == backend
                scene.cycles.device = "GPU"
                if backend == "OPTIX":
                    scene.cycles.denoiser = "OPTIX"
                break


def setup_world(scene: bpy.types.Scene, settings: dict) -> None:
    """Light the scene with the settings' sky_image, or with a physical sky and a sun lamp if that file does not exist."""
    if settings.get("sky_image") and Path(settings["sky_image"]).exists():
        setup_sky_image(scene, settings)
    else:
        setup_physical_sky(scene, settings)


def setup_sky_image(scene: bpy.types.Scene, settings: dict) -> None:
    """Light the scene with an equirectangular HDR photograph of the sky, whose brightest pixel is the sun.

    The haze takes the average color of the sky just above the horizon.

    Args:
        scene: Scene to light.
        settings: Render settings; reads sky_image (path), sun_azimuth (degrees clockwise from
            north) and sky_image_strength.
    """
    image = bpy.data.images.load(settings["sky_image"])
    strength = float(settings.get("sky_image_strength", 1.0))
    width, height = image.size
    pixels = np.empty(4 * width * height, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    colors = pixels.reshape(height, width, 4)[..., :3]
    sun_column = int(colors.sum(-1).argmax()) % width
    world = bpy.data.worlds.new("sky")
    scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    direction, turn, sky = nodes.new("ShaderNodeTexCoord"), nodes.new("ShaderNodeMapping"), nodes.new("ShaderNodeTexEnvironment")
    sky.image = image
    # Both angles are counterclockwise from east; a column to the right in the image lies farther clockwise.
    sun_in_image = -2 * math.pi * ((sun_column + 0.5) / width - 0.5)
    sun_in_scene = math.pi / 2 - math.radians(settings.get("sun_azimuth", 215.0))
    turn.inputs["Rotation"].default_value = (0.0, 0.0, sun_in_image - sun_in_scene)
    links.new(direction.outputs["Generated"], turn.inputs["Vector"])
    links.new(turn.outputs["Vector"], sky.inputs["Vector"])
    links.new(sky.outputs["Color"], nodes["Background"].inputs["Color"])
    nodes["Background"].inputs["Strength"].default_value = strength
    three_degrees = height // 60
    scene["haze_color"] = (strength * colors[height // 2 : height // 2 + three_degrees].mean((0, 1))).tolist()


def setup_physical_sky(scene: bpy.types.Scene, settings: dict) -> None:
    """Physical sky plus a sun lamp. Sun azimuth is in degrees clockwise from north.

    Args:
        scene: Scene to light.
        settings: Render settings; reads sun_elevation and sun_azimuth (degrees),
            sun_strength, sky_strength and dust_density.
    """
    elevation = math.radians(settings.get("sun_elevation", 48.0))
    azimuth = math.radians(settings.get("sun_azimuth", 215.0))
    world = bpy.data.worlds.new("sky")
    scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    background = nodes["Background"]
    sky = nodes.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.sun_disc = False
    sky.sun_elevation = elevation
    # The sky texture measures sun rotation counter-clockwise from east.
    sky.sun_rotation = -azimuth + math.pi / 2
    sky.altitude = 50.0
    sky.dust_density = settings.get("dust_density", 0.8)
    links.new(sky.outputs["Color"], background.inputs["Color"])
    background.inputs["Strength"].default_value = float(settings.get("sky_strength", 0.35))

    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = float(settings.get("sun_strength", 4.5))
    sun.angle = math.radians(0.6)
    sun.color = (1.0, 0.96, 0.9)
    sun_object = bpy.data.objects.new("sun", sun)
    scene.collection.objects.link(sun_object)
    toward_sun = Vector((math.sin(azimuth) * math.cos(elevation), math.cos(azimuth) * math.cos(elevation), math.sin(elevation)))
    sun_object.rotation_mode = "QUATERNION"
    sun_object.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(toward_sun)


def setup_haze(scene: bpy.types.Scene, settings: dict) -> None:
    """Composite aerial haze over the render (see the module docstring).

    Args:
        scene: Scene whose world is set up.
        settings: Render settings; reads haze_color ('#rrggbb', sRGB), haze_brightness (its
            multiplier, matched to the sky strength), haze_strength (blend at full mist),
            haze_start and haze_depth (meters from the camera where haze begins and is full).
            With a sky image, the haze has the color of its horizon instead.
    """
    from reality_builder.scene.scene import hex_to_linear_rgba

    scene.render.film_transparent = True
    view_layer = scene.view_layers[0]
    view_layer.use_pass_mist = True
    view_layer.use_pass_environment = True
    mist = scene.world.mist_settings
    mist.start = float(settings.get("haze_start", 150.0))
    mist.depth = float(settings.get("haze_depth", 6000.0))
    mist.falloff = "LINEAR"
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    layers = tree.nodes.new("CompositorNodeRLayers")
    strength = tree.nodes.new("CompositorNodeMath")
    strength.operation = "MULTIPLY"
    strength.name = "haze_strength"
    scene["haze_strength"] = float(settings.get("haze_strength", 0.7))
    strength.inputs[1].default_value = scene["haze_strength"]
    haze = tree.nodes.new("CompositorNodeMixRGB")
    brightness = float(settings.get("haze_brightness", 1.7))
    color = scene.get("haze_color") or [c * brightness for c in hex_to_linear_rgba(settings.get("haze_color", "#b6c2cb"))[:3]]
    haze.inputs[2].default_value = (*color, 1.0)
    set_alpha = tree.nodes.new("CompositorNodeSetAlpha")
    over = tree.nodes.new("CompositorNodeAlphaOver")
    composite = tree.nodes.new("CompositorNodeComposite")
    links = tree.links
    links.new(layers.outputs["Mist"], strength.inputs[0])
    links.new(strength.outputs[0], haze.inputs[0])
    links.new(layers.outputs["Image"], haze.inputs[1])
    links.new(haze.outputs[0], set_alpha.inputs["Image"])
    links.new(layers.outputs["Alpha"], set_alpha.inputs["Alpha"])
    links.new(layers.outputs["Env"], over.inputs[1])
    links.new(set_alpha.outputs[0], over.inputs[2])
    links.new(over.outputs[0], composite.inputs["Image"])


def add_far_ground(scene: bpy.types.Scene, tiles: Polygon, height: float, terrain, material, size: float = 20000.0) -> None:
    """A flat ground plane from the built tiles out to the horizon, with a hole where the tiles are.

    The plane lies a little below the tiles' median terrain, so along the edge of the hole the
    terrain is higher or lower than the plane. A vertical skirt closes that gap; without it, a
    view through the gap would see the world below the horizon (side views):

        terrain above the plane              terrain below the plane

        terrain ____                                       ____ plane
                    |  skirt                       skirt  |
                    |____ plane         terrain __________|

    Args:
        scene: Scene to add it to.
        tiles: Union of the built tiles in local meters.
        height: Height of the plane in meters.
        terrain: Terrain height function (x, y) -> z, sampled every 2 m along the edge of the hole.
        material: Ground material.
        size: Side of the square plane in meters, centered on the tiles.
    """
    from reality_builder.scene import mesh as blender_mesh

    x, y = tiles.centroid.x, tiles.centroid.y
    outer = box(x - size / 2, y - size / 2, x + size / 2, y + size / 2)
    vertices, faces = [], []
    for part in blender_mesh.polygons_of(outer.difference(tiles)):
        points, triangles = blender_mesh.triangulate(part)
        a, b, c = (points[triangles[:, k]] for k in range(3))
        clockwise = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0] < 0
        triangles = np.where(clockwise[:, None], triangles[:, ::-1], triangles)
        faces += (triangles + len(vertices)).tolist()
        vertices += np.column_stack([points, np.full(len(points), height)]).tolist()
    for polygon in blender_mesh.polygons_of(tiles):
        for ring in [polygon.exterior, *polygon.interiors]:
            points = np.asarray(shapely.segmentize(ring, 2.0).coords)
            ground = terrain(points[:, 0], points[:, 1])
            start, count = len(vertices), len(points)
            vertices += np.column_stack([points, np.maximum(ground, height)]).tolist()
            vertices += np.column_stack([points, np.minimum(ground, height)]).tolist()
            faces += [(start + i, start + i + 1, start + count + i + 1, start + count + i) for i in range(count - 1)]
    mesh = blender_mesh.mesh_from_arrays("far_ground", vertices, faces, material)
    blender_mesh.add_meter_uvs(mesh)
    scene.collection.objects.link(bpy.data.objects.new("far_ground", mesh))


def apply_camera(scene: bpy.types.Scene, camera: Camera) -> None:
    """Point the scene camera along an OpenCV pose and match its intrinsics and resolution.

    Blender has no pixel focal length or principal point, so K is converted to a lens on
    a 36 mm wide sensor and to lens shifts, which are fractions of the image width.

    Args:
        scene: Scene whose camera is set (created on first use).
        camera: View to apply.
    """
    obj = scene.camera
    if obj is None:
        obj = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
        scene.collection.objects.link(obj)
        scene.camera = obj
    data = obj.data
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36.0
    if camera.orthographic_width:
        data.type = "ORTHO"
        data.ortho_scale = camera.orthographic_width
        data.clip_start, data.clip_end = 1.0, 2000.0
    else:
        k = camera.intrinsics
        data.type = "PERSP"
        data.lens = k[0, 0] * data.sensor_width / camera.width
        data.shift_x = (0.5 * camera.width - k[0, 2]) / camera.width
        data.shift_y = (k[1, 2] - 0.5 * camera.height) / camera.width
        data.clip_start, data.clip_end = 0.05, 30000.0
    pose = np.array(camera.pose, dtype=np.float64)
    matrix = np.eye(4)
    matrix[:3, :3] = pose[:3, :3] @ OPENCV_TO_BLENDER
    matrix[:3, 3] = pose[:3, 3]
    obj.matrix_world = Matrix(matrix.tolist())
    scene.render.resolution_x, scene.render.resolution_y = camera.width, camera.height


def render_camera(scene: bpy.types.Scene, camera: Camera, path: str) -> None:
    """Render one view to a PNG at path and expose it (see the module docstring); orthographic views get no haze."""
    apply_camera(scene, camera)
    if "haze_strength" in scene:
        scene.node_tree.nodes["haze_strength"].inputs[1].default_value = 0.0 if camera.orthographic_width else scene["haze_strength"]
    output = scene.render.image_settings
    output.file_format, output.color_depth = "OPEN_EXR", "16"
    scene.render.filepath = str(Path(path).with_suffix(".exr"))
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(scene.render.filepath)
    pixels = np.empty(4 * image.size[0] * image.size[1], dtype=np.float32)
    image.pixels.foreach_get(pixels)
    luminance = pixels.reshape(-1, 4)[:, :3] @ LUMINANCE
    average = math.exp(np.log(np.maximum(luminance, 1e-4)).mean())
    scene.view_settings.exposure = scene["exposure"] + math.log2(MIDDLE_GRAY / average)
    output.file_format, output.color_depth = "PNG", "8"
    image.save_render(path, scene=scene)
    bpy.data.images.remove(image)
    Path(scene.render.filepath).unlink()


def surface_below(scene, depsgraph, x: float, y: float, z_start: float, distance: float = 50.0,
                  ignore=("prop",)) -> tuple[str | None, float, str | None]:
    """First surface hit by a downward ray, skipping objects labeled "prop" (cars, bollards...).

    After hitting an ignored object the ray restarts 1 cm below the hit, up to 8 times.

    Args:
        scene: Built scene.
        depsgraph: Evaluated dependency graph of the scene.
        x: Ray x in local meters.
        y: Ray y in local meters.
        z_start: Ray origin height in meters.
        distance: Longest ray in meters.
        ignore: Surface labels to pass through.

    Returns:
        (surface label, hit height, object name), or (None, nan, None) when nothing is hit
        within `distance`.
    """
    origin = Vector((x, y, z_start))
    for _ in range(8):
        hit, location, _, _, obj, _ = scene.ray_cast(depsgraph, origin, Vector((0, 0, -1)), distance=distance)
        if not hit:
            return None, math.nan, None
        surface = obj.get("surface")
        if surface is None and obj.parent is not None:
            surface = obj.parent.get("surface")
        if surface not in ignore:
            return surface, location.z, obj.name
        origin = location - Vector((0, 0, 0.01))
    return None, math.nan, None


def route_check(scene, tiles: list[str], spacing: float = 2.0, max_step: float = 0.05) -> dict:
    """Drive along every OSM vehicle road in the given tiles and report gaps, wrong surfaces and steps.

    The roads are the tile's own road pieces from map.npz whose highway value is in
    VEHICLE_CLASSES. A sample passes when the first surface below the centerline that is not
    a prop is labeled "road". Consecutive passing samples may not differ in height above the
    terrain by more than max_step meters.

        one ray every `spacing` meters, starting 1 m above the terrain
          |      |      |      |      |
          v      v      v      v      v       props are passed through
        ===========================  ====     a hit must be labeled "road" (a gap, the
                                   ^^         ground or a sidewalk fails), and its height
                                  step        above the terrain may change by <= max_step

    Rays for roads tagged bridge start 1 m above the highest object in the scene instead,
    so they find the deck wherever the scene puts it.

    A road passes if at most 2% of its samples fail (at least one failure is allowed).

    Args:
        scene: Built Scene.
        tiles: Geohashes whose roads are checked.
        spacing: Distance between samples along the centerline in meters.
        max_step: Largest allowed height change between neighboring samples in meters.

    Returns:
        Dictionary with spacing, max_step, passed (all roads passed) and roads: per road
        tile, id, name, samples, passed, worst_step and the first 10 failures.
    """
    from shapely.geometry import LineString, Point

    from reality_builder.geo.map.map_data import VEHICLE_CLASSES

    blender_scene = scene.blender_scene
    depsgraph = bpy.context.evaluated_depsgraph_get()
    top = max(
        ((obj.matrix_world @ Vector(corner)).z for obj in blender_scene.objects if obj.type == "MESH" for corner in obj.bound_box),
        default=0.0,
    ) + 1.0
    report = {"spacing": spacing, "max_step": max_step, "roads": [], "passed": True}
    for tile in tiles:
        context = scene.contexts.get(tile)
        if context is None or context.map is None:
            continue
        polygon = context.polygon
        for road in context.map.roads():
            if road["highway"] not in VEHICLE_CLASSES:
                continue
            line = LineString(road["points"])
            samples, failures, previous, worst_step = 0, [], None, 0.0
            for s in np.arange(0.5, line.length, spacing):
                p = line.interpolate(s)
                if not polygon.covers(Point(p.x, p.y)):
                    previous = None
                    continue
                ground = float(scene.height(p.x, p.y))
                start = top if road["bridge"] else ground + 1.0
                surface, z, name = surface_below(blender_scene, depsgraph, p.x, p.y, start, start - ground + 50.0)
                samples += 1
                if surface != "road":
                    failures.append({"x": round(p.x, 2), "y": round(p.y, 2), "surface": surface, "object": name})
                    previous = None
                    continue
                z -= ground
                if previous is not None:
                    step = abs(z - previous)
                    worst_step = max(worst_step, step)
                    if step > max_step:
                        failures.append({"x": round(p.x, 2), "y": round(p.y, 2), "surface": "step", "step": round(step, 3)})
                previous = z
            passed = samples == 0 or len(failures) <= max(1, int(0.02 * samples))
            report["passed"] &= passed
            report["roads"].append({
                "tile": tile, "id": road["id"], "name": road["name"], "samples": samples, "passed": passed,
                "worst_step": round(worst_step, 3), "failures": failures[:10],
            })
    return report
