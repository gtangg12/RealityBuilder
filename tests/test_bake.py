"""Test the export of materials that glTF cannot carry. It runs Blender, and is skipped where Blender is not installed."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import box

from reality_builder.cli import world_api
from reality_builder.cli.world_api import WorldAPI
from reality_builder.cli.world_git import WorldGit
from reality_builder.render.render import Renderer, render_config

# Four square plates: one is red where its noise is high and blue elsewhere, one is white in the
# half where the plate's own x is above 2 and black in the other, one has a plain color, and one
# is a pane that mixes a transparent shader with a mirror.
SCENE = '''
import bpy

def plate(tile, name, x):
    mesh, material = bpy.data.meshes.new(name), bpy.data.materials.new(name)
    mesh.from_pydata([(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)], [], [(0, 1, 2, 3)])
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = (tile.center[0] + x, tile.center[1], 5.0)
    tile.collection.objects.link(obj)
    material.use_nodes = True
    return material.node_tree.nodes, material.node_tree.links

def build(tile):
    nodes, links = plate(tile, "noisy", 0)
    mix, noise, step = nodes.new("ShaderNodeMix"), nodes.new("ShaderNodeTexNoise"), nodes.new("ShaderNodeMath")
    mix.data_type, step.operation = "RGBA", "GREATER_THAN"
    mix.inputs[6].default_value, mix.inputs[7].default_value = (0, 0, 1, 1), (1, 0, 0, 1)
    links.new(noise.outputs[0], step.inputs[0])
    links.new(step.outputs[0], mix.inputs[0])
    links.new(mix.outputs[2], nodes["Principled BSDF"].inputs["Base Color"])

    nodes, links = plate(tile, "halves", 6)
    split, step = nodes.new("ShaderNodeSeparateXYZ"), nodes.new("ShaderNodeMath")
    step.operation, step.inputs[1].default_value = "GREATER_THAN", 2
    links.new(nodes.new("ShaderNodeTexCoord").outputs["Object"], split.inputs[0])
    links.new(split.outputs[0], step.inputs[0])
    links.new(step.outputs[0], nodes["Principled BSDF"].inputs["Base Color"])

    plate(tile, "plain", 12)

    nodes, links = plate(tile, "pane", 18)
    mix = nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = 0.2
    links.new(nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
    links.new(nodes.new("ShaderNodeBsdfAnisotropic").outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes["Material Output"].inputs[0])
'''


@pytest.fixture(scope="module")
def export(tmp_path_factory):
    """The exported glTF document's folder, and its materials by their name in the scene."""
    if not Path(render_config().blender).expanduser().exists():
        pytest.skip("Blender is not installed")

    def offline(*args, **kwargs):
        raise RuntimeError("offline")

    directory = tmp_path_factory.mktemp("export")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(world_api, "fetch_osm", offline)
        patch.setattr(world_api, "build_tile_elevation", lambda *args, **kwargs: None)
        world = WorldAPI.create(directory / "world", "test", directory / "tiles", -122.4194, 37.7749)
        agent = WorldGit.clone(world.world_dir, directory / "alice", "alice")
        agent.pull(box(-122.3957, 37.7768, -122.3955, 37.7770))
    tile = agent.tile_path("9q8yyv4")
    (tile / "scene.py").write_text(SCENE)
    report = Renderer.from_config().render([tile], [], directory / "job", export_dir=directory / "gltf")["report"]
    assert report["errors"] == {}
    path = Path(report["exports"]["9q8yyv4"])
    return path.parent, json.loads(path.read_text())


def materials(document: dict) -> dict[str, dict]:
    """The settings of every material by its name in the scene."""
    return {m["name"].split(":")[-1]: m["pbrMetallicRoughness"] for m in document["materials"]}


def test_only_procedural_materials_are_baked(export):
    folder, document = export
    baked = {name for name, settings in materials(document).items() if "baseColorTexture" in settings}
    assert baked == {"noisy", "halves"}


def test_baked_colors_follow_each_objects_own_coordinates(export):
    folder, document = export
    texture = document["textures"][materials(document)["noisy"]["baseColorTexture"]["index"]]
    image = np.asarray(Image.open(folder / document["images"][texture["source"]]["uri"]).convert("RGB"), dtype=int)
    red, blue = image[..., 0] - image[..., 2] > 150, image[..., 2] - image[..., 0] > 150
    white = image.min(-1) > 200
    assert red.mean() > 0.05 and blue.mean() > 0.05
    assert white.sum() / (red | blue).sum() == pytest.approx(0.5, abs=0.1)


def test_mixed_shaders_become_one(export):
    pane = materials(export[1])["pane"]
    assert pane["baseColorFactor"][3] == pytest.approx(0.2) and pane.get("metallicFactor", 1) == 1
