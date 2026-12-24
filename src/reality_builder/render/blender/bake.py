"""Bake materials that glTF cannot carry into images. This module runs inside Blender.

A glTF material is a Principled BSDF whose inputs are constants or are each read from one
image. Scene code can do much more: mix scans, add noise, paint wear along the lanes. Such a
material has to be evaluated on the surfaces that use it, and the result stored in images.
Materials that mix several shaders must have been rewritten as one Principled BSDF (principled.py).

A mesh that several objects use is baked once. The images of a tile are atlases. An atlas is a square image that holds every baked face of
the tile once, unwrapped flat. One is made for the opaque materials and one for those with
transparency, because only the second needs a format with an alpha channel. Window panes,
which have large faces and little to see on them, get a third, smaller one. A tile is baked
in four steps:

    1. Join copies of all faces to bake into one mesh, and unwrap it into the atlas. Small
       objects get more pixels per meter than large ones, because they are seen from close by.
       The faces carry their old object's coordinates along, as a material may depend on them.
    2. Bake the images with Cycles: color; alpha, roughness and metalness; normals; and the
       light that surfaces give off, if any do.
    3. Copy the atlas UVs from the joined mesh back to the faces they came from.
    4. Replace each baked material with a Principled BSDF that reads the atlas and keeps the
       other settings of the original.
"""

from pathlib import Path
from uuid import uuid4

import bmesh
import bpy
import numpy as np

from reality_builder.render.blender.principled import principled_bsdf, read_input, write_input

ATLAS_UV = "atlas"
TEXEL_SIZE = 0.02  # meters per pixel on large surfaces, if the atlas is large enough
MAX_ATLAS_SIZE = 8192
MAX_PANE_ATLAS_SIZE = 2048
PACKING = 0.55  # share of an atlas that the unwrapped faces cover, roughly
MARGIN = 4  # pixels around each unwrapped piece
MAX_BAKED_FACES = 400_000  # per mesh; unwrapping more takes minutes, and foliage that dense reads single images
SAMPLES = 8
WELD_DISTANCE = 0.0002  # meters
# Outputs that depend on the object of a face -> the attribute that keeps their values when faces are joined.
OBJECT_OUTPUTS = {("TEX_COORD", "Object"): "object_coordinates", ("TEX_COORD", "Generated"): "generated_coordinates",
                  ("OBJECT_INFO", "Random"): "object_random"}
# Textures that read the generated coordinates if nothing is linked to their Vector input.
GENERATED_TEXTURES = {"TEX_NOISE", "TEX_VORONOI", "TEX_WAVE", "TEX_MAGIC", "TEX_GRADIENT", "TEX_CHECKER", "TEX_BRICK", "TEX_GABOR"}
# Nodes through which the glTF exporter follows an input to its image.
CARRIED_NODES = {"TEX_IMAGE", "UVMAP", "TEX_COORD", "MAPPING", "NORMAL_MAP", "SEPARATE_COLOR", "RGB", "VALUE"}


def upstream_nodes(socket: bpy.types.NodeSocket) -> list[bpy.types.Node]:
    """Every node that a socket's value depends on."""
    found, waiting = {}, [socket]
    while waiting:
        for link in waiting.pop().links:
            if link.from_node.name not in found:
                found[link.from_node.name] = link.from_node
                waiting += link.from_node.inputs
    return list(found.values())


def is_constant_multiply(node: bpy.types.Node) -> bool:
    """Whether a node multiplies an image by a constant, which glTF stores as a factor."""
    if node.type == "MATH":
        return node.operation == "MULTIPLY" and sum(s.is_linked for s in node.inputs[:2]) == 1
    if node.type == "MIX":
        return node.blend_type == "MULTIPLY" and node.data_type == "RGBA" and sum(s.is_linked for s in node.inputs if s.enabled) == 1
    return False


def is_carried(socket: bpy.types.NodeSocket) -> bool:
    """Whether glTF can carry what is linked to an input of a Principled BSDF: at most one image, unchanged."""
    nodes = upstream_nodes(socket)
    return (sum(node.type == "TEX_IMAGE" for node in nodes) <= 1
            and all(node.type in CARRIED_NODES or is_constant_multiply(node) for node in nodes))


def needs_baking(material: bpy.types.Material) -> bool:
    """Whether a material has a Principled BSDF with an input that glTF cannot carry."""
    bsdf = principled_bsdf(material)
    return bsdf is not None and not all(is_carried(socket) for socket in bsdf.inputs)


def is_transparent(material: bpy.types.Material) -> bool:
    """Whether a material's alpha is below one or varies."""
    alpha = principled_bsdf(material).inputs["Alpha"]
    return alpha.is_linked or alpha.default_value < 1


def read(collection, attribute: str, count: int, dtype=np.int64) -> np.ndarray:
    """An attribute of every element of a Blender collection as an array."""
    values = np.empty(count, dtype=dtype)
    collection.foreach_get(attribute, values)
    return values


def store_object_outputs(obj: bpy.types.Object, random: float) -> None:
    """Store the values of OBJECT_OUTPUTS in attributes of an object's mesh; `random` stands in for the object's random number."""
    mesh = obj.data
    vertices = read(mesh.vertices, "co", 3 * len(mesh.vertices), np.float32).reshape(-1, 3)
    corners = vertices[read(mesh.loops, "vertex_index", len(mesh.loops))]
    generated = (corners - np.array(mesh.texspace_location)) / (2 * np.maximum(np.array(mesh.texspace_size), 1e-6)) + 0.5
    # Values belong to corners, not vertices, because the vertices of touching objects are welded.
    for name, values in (("object_coordinates", corners), ("generated_coordinates", generated)):
        mesh.attributes.new(name, "FLOAT_VECTOR", "CORNER").data.foreach_set("vector", values.astype(np.float32).ravel())
    mesh.attributes.new("object_random", "FLOAT", "FACE").data.foreach_set("value", np.full(len(mesh.polygons), random, dtype=np.float32))


def read_stored_outputs(material: bpy.types.Material) -> None:
    """Make a material read OBJECT_OUTPUTS from the attributes of store_object_outputs."""
    tree = material.node_tree
    readers = {}
    for name in OBJECT_OUTPUTS.values():
        readers[name] = tree.nodes.new("ShaderNodeAttribute")
        readers[name].attribute_name = name
    for link in list(tree.links):
        name = OBJECT_OUTPUTS.get((link.from_node.type, link.from_socket.name))
        if name and getattr(link.from_node, "object", None) is None:
            tree.links.new(readers[name].outputs["Fac" if name == "object_random" else "Vector"], link.to_socket)
    for node in tree.nodes:
        if node.type in GENERATED_TEXTURES and not node.inputs["Vector"].is_linked:
            tree.links.new(readers["generated_coordinates"].outputs["Vector"], node.inputs["Vector"])


def join_faces(meshes: list[bpy.types.Object], materials: set[bpy.types.Material]) -> bpy.types.Object | None:
    """One object with copies of all faces that use the materials, in world space.

    Its face attributes source_mesh and source_face tell where each face came from.

    Args:
        meshes: One object for each mesh.
        materials: Materials to bake.
    """
    pieces = []
    for number, source in enumerate(meshes):
        slots = [k for k, material in enumerate(source.data.materials) if material in materials]
        faces = len(source.data.polygons)
        if not slots or len(source.data.uv_layers) > 7:
            continue
        chosen = np.isin(read(source.data.polygons, "material_index", faces), slots)
        if not 0 < chosen.sum() <= MAX_BAKED_FACES:
            continue
        piece = source.copy()
        piece.data = source.data.copy()
        bpy.context.scene.collection.objects.link(piece)
        for name, values in (("source_mesh", np.full(faces, number)), ("source_face", np.arange(faces))):
            piece.data.attributes.new(name, "INT", "FACE").data.foreach_set("value", values.astype(np.int32))
        store_object_outputs(piece, (0.618034 * number) % 1)
        if not chosen.all():
            edited = bmesh.new()
            edited.from_mesh(piece.data)
            edited.faces.ensure_lookup_table()
            bmesh.ops.delete(edited, geom=[edited.faces[k] for k in np.flatnonzero(~chosen)], context="FACES")
            edited.to_mesh(piece.data)
            edited.free()
        pieces.append(piece)
    if not pieces:
        return None
    select(pieces)
    bpy.ops.object.join()
    joined = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    # Faces that touch but have their own vertices, as those of a draped surface, would each be unwrapped separately.
    welded = bmesh.new()
    welded.from_mesh(joined.data)
    bmesh.ops.remove_doubles(welded, verts=welded.verts, dist=WELD_DISTANCE)
    welded.to_mesh(joined.data)
    welded.free()
    return joined


def select(objects: list[bpy.types.Object]) -> None:
    """Select exactly these objects; the first becomes the active one."""
    for obj in bpy.context.view_layer.objects.selected:
        obj.select_set(False)
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]


def unwrap(joined: bpy.types.Object, max_size: int) -> int:
    """Unwrap every face of the joined object into its ATLAS_UV layer; returns the atlas size in pixels, at most max_size."""
    mesh = joined.data
    layer = mesh.uv_layers.new(name=ATLAS_UV)
    mesh.uv_layers.active = layer
    area = read(mesh.polygons, "area", len(mesh.polygons), np.float64)
    source = read(mesh.attributes["source_mesh"].data, "value", len(mesh.polygons), np.int32)
    object_area = np.bincount(source, area)
    density = np.clip((100.0 / np.maximum(object_area, 1e-6)) ** 0.25, 1.0, 4.0)[source]
    size = np.sqrt((area * density**2).sum() / PACKING) / TEXEL_SIZE
    size = int(np.clip(2 ** np.ceil(np.log2(size)), 64, max_size))

    bpy.context.scene.tool_settings.use_uv_select_sync = True
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=np.radians(66), island_margin=0.0, correct_aspect=False, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    layer = mesh.uv_layers[ATLAS_UV]
    uv = read(layer.data, "uv", 2 * len(mesh.loops), np.float32).reshape(-1, 2)
    uv *= np.repeat(density, read(mesh.polygons, "loop_total", len(mesh.polygons)))[:, None]
    layer.data.foreach_set("uv", uv.ravel())
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.uv.pack_islands(rotate=True, scale=True, margin_method="FRACTION", margin=MARGIN / size, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")
    return size


def bake_image(joined: bpy.types.Object, name: str, size: int, kind: str, is_color: bool = False, is_float: bool = False) -> bpy.types.Image:
    """Bake one image of the joined object with its present materials; kind is Cycles' bake type."""
    image = bpy.data.images.new(name, size, size, alpha=False, float_buffer=is_float)
    image.colorspace_settings.name = "sRGB" if is_color else "Non-Color"
    for material in joined.data.materials:
        target = material.node_tree.nodes.new("ShaderNodeTexImage")
        target.image = image
        material.node_tree.nodes.active = target
    bpy.ops.object.bake(type=kind, margin=2 * MARGIN, margin_type="EXTEND", use_clear=True, uv_layer=ATLAS_UV)
    return image


def show_inputs(bsdf: bpy.types.Node, names: tuple[str, ...]) -> bpy.types.Node:
    """Make a material emit one color input of its Principled BSDF, or three number inputs as red, green and blue.

    Returns:
        The Emission node.
    """
    tree = bsdf.id_data
    emission = tree.nodes.new("ShaderNodeEmission")
    receiver = emission if len(names) == 1 else tree.nodes.new("ShaderNodeCombineColor")
    for name, target in zip(names, receiver.inputs):
        source = bsdf.inputs[name]
        if source.is_linked:
            tree.links.new(source.links[0].from_socket, target)
        else:
            target.default_value = source.default_value
    if receiver is not emission:
        tree.links.new(receiver.outputs[0], emission.inputs["Color"])
    tree.links.new(emission.outputs[0], tree.get_output_node("CYCLES").inputs["Surface"])
    return emission


def glows_unevenly(material: bpy.types.Material) -> bool:
    """Whether the light that a material gives off has to be baked."""
    bsdf = principled_bsdf(material)
    return not is_carried(bsdf.inputs["Emission Color"]) or bsdf.inputs["Emission Strength"].is_linked


def bake_glow(joined: bpy.types.Object, shaders: list[bpy.types.Node], name: str, size: int) -> bpy.types.Image:
    """Bake the light that surfaces give off: emission color times strength.

    An image holds values up to one, so the light is divided by its maximum, which becomes the
    image's property "strength".

    Args:
        joined: Object to bake.
        shaders: The Principled BSDFs of its materials.
        name: Image name.
        size: Side of the image in pixels.
    """
    for bsdf in shaders:
        emission = show_inputs(bsdf, ("Emission Color",))
        write_input(emission.inputs["Strength"], read_input(bsdf, "Emission Strength"))
    light = bake_image(joined, f"{name}_light", size, "EMIT", is_float=True)
    pixels = np.empty(4 * size * size, dtype=np.float32)
    light.pixels.foreach_get(pixels)
    bpy.data.images.remove(light)
    colors = pixels.reshape(-1, 4)[:, :3]
    strength = max(float(colors.max()), 1e-6)
    colors /= strength
    colors[:] = np.where(colors <= 0.0031308, 12.92 * colors, 1.055 * np.maximum(colors, 0.0031308) ** (1 / 2.4) - 0.055)  # sRGB
    image = bpy.data.images.new(name, size, size, alpha=False)
    image.pixels.foreach_set(pixels)
    image["strength"] = strength
    return image


def unlink(socket: bpy.types.NodeSocket) -> None:
    """Remove the links of an input."""
    for link in list(socket.links):
        socket.id_data.links.remove(link)


def bake_atlas(joined: bpy.types.Object, name: str, size: int, directory: Path, transparent: bool, glows: bool) -> dict[str, bpy.types.Image]:
    """Bake and save the images of one atlas.

    Args:
        joined: Object with an ATLAS_UV layer and its own copies of the materials, which are changed.
        name: Start of the image names.
        size: Side of the color image in pixels. The other opaque images are half as large, which
            the eye hardly notices and which makes them four times faster to bake and to load.
        directory: Folder for the image files.
        transparent: Store the alpha in the color image, as a PNG file; the other images are JPEG files.
        glows: Also bake the light that surfaces give off.

    Returns:
        The images "color", "surface" (roughness in green and metalness in blue), "normal" and,
        if asked for, "glow" (see bake_glow).
    """
    shaders = [principled_bsdf(material) for material in joined.data.materials]
    for bsdf in shaders:
        show_inputs(bsdf, ("Base Color",))
    color = bake_image(joined, f"{name}_color", size, "EMIT", is_color=True)
    for bsdf in shaders:
        show_inputs(bsdf, ("Alpha", "Roughness", "Metallic"))
    surface = bake_image(joined, f"{name}_surface", size if transparent else size // 2, "EMIT")
    glow = {"glow": bake_glow(joined, shaders, f"{name}_glow", size // 2)} if glows else {}
    for bsdf in shaders:
        unlink(bsdf.inputs["Alpha"])
        bsdf.inputs["Alpha"].default_value = 1.0
        bsdf.id_data.links.new(bsdf.outputs[0], bsdf.id_data.get_output_node("CYCLES").inputs["Surface"])
    normal = bake_image(joined, f"{name}_normal", size // 2, "NORMAL")

    if transparent:
        pixels = np.empty(4 * size * size, dtype=np.float32)
        surface.pixels.foreach_get(pixels)
        alpha = pixels[0::4].copy()
        color.pixels.foreach_get(pixels)
        pixels[3::4] = alpha
        bpy.data.images.remove(color)
        color = bpy.data.images.new(f"{name}_color", size, size, alpha=True)
        color.alpha_mode = "CHANNEL_PACKED"
        color.pixels.foreach_set(pixels)
    images = {"color": color, "surface": surface, "normal": normal, **glow}
    for part, image in images.items():
        image.file_format = "PNG" if transparent and part == "color" else "JPEG"
        image.filepath_raw = str(directory / f"{name}_{part}.{'png' if image.file_format == 'PNG' else 'jpg'}")
        image.save(quality=90)
    return images


def atlas_material(material: bpy.types.Material, name: str, images: dict[str, bpy.types.Image]) -> bpy.types.Material:
    """A copy of a material whose color, alpha, roughness, metalness, normals and uneven glow are read from an atlas."""
    result = material.copy()
    result.name = name
    bsdf, tree = principled_bsdf(result), result.node_tree
    glows = glows_unevenly(result)
    for socket in bsdf.inputs:
        if socket.name in ("Base Color", "Alpha", "Roughness", "Metallic", "Normal") or not is_carried(socket):
            unlink(socket)
    uv = tree.nodes.new("ShaderNodeUVMap")
    uv.uv_map = ATLAS_UV
    nodes = {}
    for part, image in images.items():
        nodes[part] = tree.nodes.new("ShaderNodeTexImage")
        nodes[part].image = image
        tree.links.new(uv.outputs[0], nodes[part].inputs[0])
    tree.links.new(nodes["color"].outputs["Color"], bsdf.inputs["Base Color"])
    if is_transparent(material):
        tree.links.new(nodes["color"].outputs["Alpha"], bsdf.inputs["Alpha"])
    separate = tree.nodes.new("ShaderNodeSeparateColor")
    tree.links.new(nodes["surface"].outputs["Color"], separate.inputs[0])
    tree.links.new(separate.outputs["Green"], bsdf.inputs["Roughness"])
    tree.links.new(separate.outputs["Blue"], bsdf.inputs["Metallic"])
    normal_map = tree.nodes.new("ShaderNodeNormalMap")
    normal_map.uv_map = ATLAS_UV
    tree.links.new(nodes["normal"].outputs["Color"], normal_map.inputs["Color"])
    tree.links.new(normal_map.outputs[0], bsdf.inputs["Normal"])
    if glows:
        unlink(bsdf.inputs["Emission Strength"])
        tree.links.new(nodes["glow"].outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = images["glow"]["strength"]
    return result


def copy_atlas_uvs(joined: bpy.types.Object, meshes: list[bpy.types.Object]) -> list[bpy.types.Mesh]:
    """Write the joined object's ATLAS_UV layer to the meshes its faces came from, and return those meshes."""
    mesh = joined.data
    faces = len(mesh.polygons)
    source_mesh = read(mesh.attributes["source_mesh"].data, "value", faces, np.int32)
    source_face = read(mesh.attributes["source_face"].data, "value", faces, np.int32)
    starts, totals = read(mesh.polygons, "loop_start", faces), read(mesh.polygons, "loop_total", faces)
    uv = read(mesh.uv_layers[ATLAS_UV].data, "uv", 2 * len(mesh.loops), np.float32).reshape(-1, 2)
    numbers = np.unique(source_mesh)
    for number in numbers:
        target = meshes[number].data
        layer = target.uv_layers.get(ATLAS_UV) or target.uv_layers.new(name=ATLAS_UV, do_init=False)
        values = read(layer.data, "uv", 2 * len(target.loops), np.float32).reshape(-1, 2)
        mine = np.flatnonzero(source_mesh == number)
        # Welding can take corners from a sliver; its last corners then repeat the last one that is left.
        count = read(target.polygons, "loop_total", len(target.polygons))[source_face[mine]]
        step = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        target_starts = read(target.polygons, "loop_start", len(target.polygons))[source_face[mine]]
        values[np.repeat(target_starts, count) + step] = uv[np.repeat(starts[mine], count) + np.minimum(step, np.repeat(totals[mine], count) - 1)]
        layer.data.foreach_set("uv", values.ravel())
    return [meshes[number].data for number in numbers]


def bake_materials(objects: list[bpy.types.Object], directory: Path, panes: set[bpy.types.Material]) -> None:
    """Replace the materials of a tile's objects that glTF cannot carry by baked ones.

    Args:
        objects: The tile's objects, whose meshes are not used by other tiles.
        directory: Folder for the atlas image files.
        panes: Materials of window panes, which go into the smaller atlas.
    """
    meshes = list({obj.data: obj for obj in objects if obj.type == "MESH"}.values())
    to_bake = {m for obj in meshes for m in obj.data.materials if needs_baking(m)}
    cycles = bpy.context.scene.cycles
    cycles.samples, cycles.use_adaptive_sampling, cycles.use_denoising = SAMPLES, False, False
    directory.mkdir(parents=True, exist_ok=True)
    unused = bpy.data.materials.new("unused")
    unused.use_nodes = True
    others = [layer for layer in bpy.context.view_layer.layer_collection.children if not layer.exclude]
    see_through = {m for m in to_bake if is_transparent(m)}
    for materials, transparent, max_size in (
        (to_bake - see_through, False, MAX_ATLAS_SIZE), (see_through - panes, True, MAX_ATLAS_SIZE), (see_through & panes, True, MAX_PANE_ATLAS_SIZE),
    ):
        joined = join_faces(meshes, materials)
        if joined is None:
            continue
        for layer in others:  # only the joined object takes part in the bake
            layer.exclude = True
        select([joined])
        for slot, material in enumerate(joined.data.materials):
            joined.data.materials[slot] = material.copy() if material in materials else unused
            read_stored_outputs(joined.data.materials[slot])
        size = unwrap(joined, max_size)
        name = f"atlas_{uuid4().hex[:12]}"
        images = bake_atlas(joined, name, size, directory, transparent, any(glows_unevenly(m) for m in materials))
        replaced = {m: atlas_material(m, f"{name}:{m.name}", images) for m in materials}
        baked = copy_atlas_uvs(joined, meshes)
        bpy.data.objects.remove(joined)
        for layer in others:
            layer.exclude = False
        for mesh in baked:
            for slot, material in enumerate(mesh.materials):
                if material in replaced:
                    mesh.materials[slot] = replaced[material]
