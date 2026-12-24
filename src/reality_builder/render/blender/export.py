"""Export built tiles as glTF files for the browser viewer. This module runs inside Blender.

A glTF material is a Principled BSDF whose inputs are constants or read from images. Materials
that mix several shaders are first rewritten as one (principled.py), and those that do more
than read images, such as mixing textures or adding noise, are baked into images (bake.py).
Models made for films, such as a car of 300,000 triangles, are simplified first. Meshes that
still have too many faces to bake keep their materials: the exporter then takes an input's
first image, and a material without any image is reduced to its Principled BSDF with nothing
linked into it, in the material's viewport color.

Each tile's collection is exported to its own folder, `<geohash>/<geohash>.gltf` with its
`.bin` and a `textures/` folder, so the viewer can cache and load tiles one at a time. The
folders are separate because the exporter names image files per export (color.jpg,
color-1.jpg, ...), so two tiles writing into one folder would overwrite each other's images.
The viewer then stores each image once under the hash of its contents.

The exporter converts Blender's z-up axes to glTF's y-up axes, so a local point (x east,
y north, z up) appears in the file as (x, z, -y).
"""

import math
from pathlib import Path

import bmesh
import bpy
import numpy as np

from reality_builder.render.blender.bake import bake_materials, is_transparent
from reality_builder.render.blender.principled import rewrite_as_principled


TRIANGLES_PER_METER = 20_000  # that a mesh may keep, per meter of its bounding radius
LOOSE_VERTICES = 1.2  # vertices per triangle above which a mesh consists of loose pieces, such as leaves
WELD_DISTANCE = 0.0001  # meters


def copy_meshes(objects: list[bpy.types.Object]) -> list[bpy.types.Object]:
    """Give a tile its own copy of every mesh its objects use, since another tile may use it too.

    Returns:
        One object for each mesh.
    """
    users = {}
    for obj in objects:
        if obj.type == "MESH":
            users.setdefault(obj.data, []).append(obj)
    for mesh, group in users.items():
        copy = mesh.copy()
        for obj in group:
            obj.data = copy
    return [group[0] for group in users.values()]


def weld(mesh: bpy.types.Mesh) -> None:
    """Join vertices at the same place, and keep the edges sharp that bend by more than 30 degrees."""
    edited = bmesh.new()
    edited.from_mesh(mesh)
    bmesh.ops.remove_doubles(edited, verts=edited.verts, dist=WELD_DISTANCE)
    edited.to_mesh(mesh)
    edited.free()
    mesh.set_sharp_from_angle(angle=math.radians(30))


def simplify_mesh(obj: bpy.types.Object) -> None:
    """Merge triangles of an object's mesh that are far smaller than a viewer can show (see TRIANGLES_PER_METER).

    Meshes of loose pieces stay as they are, because whole leaves would vanish.
    """
    mesh = obj.data
    triangles = sum(len(polygon.vertices) - 2 for polygon in mesh.polygons)
    limit = TRIANGLES_PER_METER * np.linalg.norm(obj.dimensions) / 2
    if triangles < 1.5 * limit:
        return
    if len(mesh.vertices) > LOOSE_VERTICES * triangles:  # leaves, or a model whose triangles do not share vertices
        welded = mesh.copy()
        weld(welded)
        if len(welded.vertices) > LOOSE_VERTICES * triangles:
            return
        for user in [other for other in bpy.data.objects if other.data == mesh]:
            user.data = welded
        mesh = welded
    modifier = obj.modifiers.new("simplify", "DECIMATE")
    modifier.ratio = limit / triangles
    simplified = bpy.data.meshes.new_from_object(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    obj.modifiers.remove(modifier)
    for user in [other for other in bpy.data.objects if other.data == mesh]:
        user.data = simplified


def flatten_material(material: bpy.types.Material) -> None:
    """Unlink the Principled BSDF inputs of a material that reads no image (see the module docstring)."""
    if not material.use_nodes or any(node.type == "TEX_IMAGE" for node in material.node_tree.nodes):
        return
    bsdf = next((n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return
    if bsdf.inputs["Base Color"].is_linked:
        bsdf.inputs["Base Color"].default_value = material.diffuse_color
    for name in ("Base Color", "Roughness", "Metallic", "Normal"):
        for link in list(bsdf.inputs[name].links):
            material.node_tree.links.remove(link)


def export_tiles(scene, tiles: list[str], output_dir: Path) -> dict[str, str | None]:
    """Write `<geohash>/<geohash>.gltf`, its `.bin` and its `textures/` for each built tile.

    Baking and flattening change the scene's materials, so call this after any renders.

    Args:
        scene: Scene whose contexts hold the built tiles.
        tiles: Geohashes to export.
        output_dir: Directory for the glTF files.

    Returns:
        Geohash to the written .gltf path, or None for a tile that built no objects.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Scene code makes window panes by mixing a transparent shader with others.
    panes = {material for material in bpy.data.materials if rewrite_as_principled(material) and is_transparent(material)}
    for tile in tiles:
        objects = list(scene.contexts[tile].collection.all_objects)
        for obj in copy_meshes(objects):
            simplify_mesh(obj)
        bake_materials(objects, output_dir / "baked", panes)
    for material in bpy.data.materials:
        flatten_material(material)
    written = {}
    for tile in tiles:
        objects = list(scene.contexts[tile].collection.all_objects)
        if not objects:
            written[tile] = None
            continue
        for obj in bpy.context.view_layer.objects.selected:
            obj.select_set(False)
        for obj in objects:
            obj.select_set(True)
        (output_dir / tile).mkdir(parents=True, exist_ok=True)
        path = output_dir / tile / f"{tile}.gltf"
        bpy.ops.export_scene.gltf(
            filepath=str(path), export_format="GLTF_SEPARATE", export_texture_dir="textures", use_selection=True,
            export_yup=True, export_apply=False, export_cameras=False, export_lights=False, export_extras=False,
            export_animations=False,
        )
        written[tile] = str(path)
    return written
