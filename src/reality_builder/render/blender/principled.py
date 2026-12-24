"""Rewrite a material's shaders as one Principled BSDF. This module runs inside Blender.

A glTF material is one Principled BSDF. Scene code may instead mix several shaders, for
instance a transparent one with a mirror and some dust for a window pane. Every shader is
therefore described by the settings of a Principled BSDF (Surface). Where two shaders are
mixed, the alpha is mixed by the mix factor, and the other settings are mixed by how much of
the visible surface each shader makes up, which is its share of the mix times its alpha:

    Mix Shader 0.2 (Transparent, Glossy)  ->  alpha 0.2, metallic 1, the Glossy shader's color

A browser cannot show everything that Cycles can. Light that shines through a leaf becomes
part of the leaf's color, and a tinted transparent shader becomes a black film that takes away
as much light as the tint does.
"""

from dataclasses import dataclass, replace

import bpy

BLACK = (0.0, 0.0, 0.0, 1.0)
DIFFUSE_SHADERS = {"BSDF_DIFFUSE", "BSDF_TRANSLUCENT", "BSDF_SHEEN", "SUBSURFACE_SCATTERING"}
MIRROR_SHADERS = {"BSDF_GLOSSY", "BSDF_METALLIC"}
CLEAR_SHADERS = {"BSDF_TRANSPARENT", "BSDF_GLASS", "BSDF_REFRACTION"}


@dataclass
class Surface:
    """Settings of a Principled BSDF; each is a constant or the output socket it is read from.

    Attributes:
        principled: The Principled BSDF among the shaders, which has more settings than these, or None.
    """

    color: object = BLACK
    alpha: object = 1.0
    metallic: object = 0.0
    roughness: object = 1.0
    emission: object = BLACK
    emission_strength: object = 0.0
    normal: bpy.types.NodeSocket | None = None
    principled: bpy.types.Node | None = None


INPUTS = {"Base Color": "color", "Alpha": "alpha", "Metallic": "metallic", "Roughness": "roughness",
          "Emission Color": "emission", "Emission Strength": "emission_strength", "Normal": "normal"}


def principled_bsdf(material: bpy.types.Material) -> bpy.types.Node | None:
    """The Principled BSDF that is the material's whole surface, or None."""
    if material is None or not material.use_nodes:
        return None
    output = material.node_tree.get_output_node("CYCLES")
    links = output.inputs["Surface"].links if output else ()
    return links[0].from_node if links and links[0].from_node.type == "BSDF_PRINCIPLED" else None


def read_input(node: bpy.types.Node, name: str):
    """What an input is linked to, or its constant; None for an unlinked normal."""
    socket = node.inputs[name]
    if socket.is_linked:
        return socket.links[0].from_socket
    if socket.type == "VECTOR":
        return None
    return tuple(socket.default_value) if socket.type == "RGBA" else socket.default_value


def write_input(socket: bpy.types.NodeSocket, value) -> None:
    """Link an input to an output socket, or set its constant."""
    if isinstance(value, bpy.types.NodeSocket):
        socket.id_data.links.new(value, socket)
    elif value is not None:
        socket.default_value = value


def calculate(tree: bpy.types.NodeTree, operation: str, a, b):
    """a * b or a / b, as a constant if both are."""
    if not isinstance(a, bpy.types.NodeSocket) and not isinstance(b, bpy.types.NodeSocket):
        return a * b if operation == "MULTIPLY" else a / b if b else 0.0
    node = tree.nodes.new("ShaderNodeMath")
    node.operation = operation
    write_input(node.inputs[0], a)
    write_input(node.inputs[1], b)
    return node.outputs[0]


def mix(tree: bpy.types.NodeTree, factor, a, b):
    """a * (1 - factor) + b * factor for two numbers or two colors, without a node where none is needed."""
    linked = [isinstance(value, bpy.types.NodeSocket) for value in (factor, a, b)]
    if a == b or (not linked[0] and factor == 0):
        return a
    if (not linked[0] and factor == 1) or (linked[0] and not any(linked[1:]) and (a, b) == (0.0, 1.0)):
        return factor if linked[0] else b
    is_color = any(isinstance(value, tuple) or getattr(value, "type", "") in ("RGBA", "VECTOR") for value in (a, b))
    if not any(linked):
        return tuple(x + (y - x) * factor for x, y in zip(a, b)) if is_color else a + (b - a) * factor
    node = tree.nodes.new("ShaderNodeMix")
    node.data_type = "RGBA" if is_color else "FLOAT"
    first, second = [socket for socket in node.inputs if socket.enabled and socket.name in ("A", "B")]
    write_input(node.inputs["Factor"], factor)
    write_input(first, a)
    write_input(second, b)
    return next(socket for socket in node.outputs if socket.enabled)


def mix_surfaces(tree: bpy.types.NodeTree, factor, a: Surface, b: Surface) -> Surface:
    """The surface that shows b in the share `factor` and a in the rest (see the module docstring)."""
    alpha = mix(tree, factor, a.alpha, b.alpha)
    if a.alpha == b.alpha:
        weight = factor
    elif a.alpha == 0.0 or b.alpha == 0.0:
        weight = 1.0 if a.alpha == 0.0 else 0.0
    else:
        weight = calculate(tree, "DIVIDE", calculate(tree, "MULTIPLY", factor, b.alpha), alpha)
    # A shader that does not glow has no say in the color of the glow.
    glow_weight = weight if a.emission_strength != 0.0 and b.emission_strength != 0.0 else float(a.emission_strength == 0.0)
    return Surface(
        color=mix(tree, weight, a.color, b.color), alpha=alpha,
        metallic=mix(tree, weight, a.metallic, b.metallic), roughness=mix(tree, weight, a.roughness, b.roughness),
        emission=mix(tree, glow_weight, a.emission, b.emission),
        emission_strength=mix(tree, weight, a.emission_strength, b.emission_strength),
        normal=a.normal or b.normal, principled=a.principled or b.principled)


def read_surface(tree: bpy.types.NodeTree, socket: bpy.types.NodeSocket) -> Surface | None:
    """The surface that a shader input receives; None if it includes a shader without a description here."""
    if not socket.is_linked:
        return Surface()
    node = socket.links[0].from_node
    if node.type == "BSDF_PRINCIPLED":
        return Surface(**{field: read_input(node, name) for name, field in INPUTS.items()}, principled=node)
    if node.type in DIFFUSE_SHADERS:
        return Surface(color=read_input(node, "Color"), normal=read_input(node, "Normal"))
    if node.type in MIRROR_SHADERS:
        color = read_input(node, "Color" if node.type == "BSDF_GLOSSY" else "Base Color")
        return Surface(color=color, metallic=1.0, roughness=read_input(node, "Roughness"), normal=read_input(node, "Normal"))
    if node.type in CLEAR_SHADERS:
        tint = read_input(node, "Color")
        alpha = 0.0 if isinstance(tint, bpy.types.NodeSocket) else 1.0 - min(sum(tint[:3]) / 3, 1.0)
        return Surface(alpha=alpha, roughness=0.0)
    if node.type == "EMISSION":
        return Surface(emission=read_input(node, "Color"), emission_strength=read_input(node, "Strength"))
    if node.type in ("MIX_SHADER", "ADD_SHADER"):
        a, b = (read_surface(tree, socket) for socket in node.inputs[-2:])
        if a is None or b is None:
            return None
        if node.type == "MIX_SHADER":
            return mix_surfaces(tree, read_input(node, "Fac"), a, b)
        # A sum is brighter than its parts, which a mix is not; only a glow can be added as it is.
        glow, body = (a, b) if a.emission_strength != 0.0 else (b, a)
        if glow.emission_strength != 0.0 and body.emission_strength == 0.0:
            return replace(body, emission=glow.emission, emission_strength=glow.emission_strength)
        return mix_surfaces(tree, 0.5, a, b)
    return None


def rewrite_as_principled(material: bpy.types.Material) -> bool:
    """Replace a material's shaders by one Principled BSDF. Returns whether the material changed."""
    if material is None or not material.use_nodes or principled_bsdf(material) is not None:
        return False
    tree = material.node_tree
    output = tree.get_output_node("CYCLES")
    if output is None or not output.inputs["Surface"].is_linked:
        return False
    surface = read_surface(tree, output.inputs["Surface"])
    if surface is None:
        return False
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    if surface.principled is not None:
        for source, target in zip(surface.principled.inputs, bsdf.inputs):
            if hasattr(source, "default_value"):
                target.default_value = source.default_value
    for name, field in INPUTS.items():
        write_input(bsdf.inputs[name], getattr(surface, field))
    tree.links.new(bsdf.outputs[0], output.inputs["Surface"])
    return True
