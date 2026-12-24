"""Build Blender meshes from shapely geometry. This module runs inside Blender.

Surfaces that follow the ground take a HeightFunction and an offset. The HeightFunction is
usually the terrain's bilinear height. Each vertex is placed at the terrain height plus the
offset. As long as two surfaces share the same vertex grid (see draped_surface), each one
stays at a fixed height above the terrain, and stacked surfaces keep their order.
"""

from collections.abc import Callable

import bpy
import numpy as np
import shapely
from mathutils import geometry
from shapely.geometry import MultiPolygon, Polygon

# Maps arrays of local x and y (meters) to heights (meters) of the same shape.
HeightFunction = Callable[[np.ndarray, np.ndarray], np.ndarray]


def polygons_of(geom) -> list[Polygon]:
    """Polygons inside any shapely geometry (Polygon, MultiPolygon or collection); [] when empty."""
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    return [g for part in getattr(geom, "geoms", []) for g in polygons_of(part)]


def link_object(name: str, mesh: bpy.types.Mesh, collection: bpy.types.Collection, surface: str | None = None) -> bpy.types.Object:
    """Wrap a mesh in an object, link it into a collection and set its route-check surface label."""
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    if surface:
        obj["surface"] = surface
    return obj


def mesh_from_arrays(name: str, vertices, faces, material=None) -> bpy.types.Mesh:
    """Build a mesh from arrays.

    Args:
        name: Mesh name.
        vertices: Vertex positions with shape (vertices, 3).
        faces: Vertex index tuples, counter-clockwise seen from outside.
        material: Optional material for every face.

    Returns:
        The validated mesh.
    """
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(v) for v in np.asarray(vertices, dtype=np.float64)], [], [tuple(f) for f in faces])
    mesh.validate()
    mesh.update()
    if material is not None:
        mesh.materials.append(material)
    return mesh


def _ring_coordinates(ring) -> list[tuple[float, float]]:
    """Vertices of a closed ring without the repeated last point or consecutive duplicates."""
    coords = list(ring.coords)[:-1]
    cleaned = [coords[0]] if coords else []
    for c in coords[1:]:
        if abs(c[0] - cleaned[-1][0]) > 1e-6 or abs(c[1] - cleaned[-1][1]) > 1e-6:
            cleaned.append(c)
    if len(cleaned) > 1 and abs(cleaned[0][0] - cleaned[-1][0]) < 1e-6 and abs(cleaned[0][1] - cleaned[-1][1]) < 1e-6:
        cleaned.pop()
    return cleaned


def triangulate(polygon: Polygon) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate a polygon with holes.

    Args:
        polygon: Polygon in local meters.

    Returns:
        (vertices, triangles): vertex positions with shape (vertices, 2) and vertex
        index triples with shape (triangles, 3), winding not normalized.
    """
    loops = [_ring_coordinates(polygon.exterior)] + [_ring_coordinates(r) for r in polygon.interiors]
    loops = [loop for loop in loops if len(loop) >= 3]
    if not loops:
        return np.zeros((0, 2)), np.zeros((0, 3), dtype=np.int64)
    vertices = np.array([c for loop in loops for c in loop], dtype=np.float64)
    triangles = np.array(geometry.tessellate_polygon([[(x, y, 0.0) for x, y in loop] for loop in loops]), dtype=np.int64).reshape(-1, 3)
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    covered = 0.5 * np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]).sum()
    # tessellate_polygon drops parts of some clipped pieces (leaving holes in sidewalks);
    # a constrained Delaunay triangulation covers them.
    if abs(covered - polygon.area) > 0.01 * polygon.area + 1e-6:
        parts = shapely.get_parts(shapely.constrained_delaunay_triangles(polygon))
        vertices = np.array([np.asarray(t.exterior.coords)[:3] for t in parts], dtype=np.float64).reshape(-1, 2)
        triangles = np.arange(len(vertices), dtype=np.int64).reshape(-1, 3)
    return vertices, triangles


def draped_surface(
    name: str,
    geom,
    height: HeightFunction,
    offset: float,
    material,
    collection,
    surface: str | None = None,
    cell: float = 2.0,
) -> bpy.types.Object | None:
    r"""Fill polygons and drape them on the terrain, `offset` meters above it.

    Polygons are cut on a regular triangle grid first so the surface follows the terrain. The
    default cell matches the 2 m elevation lattice. Every cell is split along the same
    diagonal, and every vertex is lifted onto the plane through its triangle's three lattice
    heights. All draped surfaces then lie in the same planes, so stacked surfaces (ground,
    carriageway, paint) keep their offsets exactly, even a few millimeters apart.

    Cutting one polygon on the grid (cell edges at multiples of `cell`):

        +-----+-----+-----+-----+
        |   ./|..../|..../|.   /|    triangles fully inside stay whole;
        |  ./ |   / |   / | . / |    triangles on the boundary are clipped to the
        +-----+-----+-----+-----+    polygon and triangulated. Each piece lies in
        |  ./ |   / |   / | ./  |    one lattice triangle and takes its plane,
        | ./  |../  |../  |./   |    plus the offset.
        +-----+-----+-----+-----+

    Why the cells must match the lattice (side view): with coarser cells a flat triangle
    spans a lattice node, so on convex terrain the ground can poke through a road
    whose own triangles are smaller:

        road, 2 m cells      ___/^^^\___        follows every node, offset kept
        ground, 6 m cells    ____/  \____       cuts corners: may rise above the road

    Args:
        name: Object name.
        geom: Polygon, MultiPolygon or collection in local meters.
        height: Terrain height function.
        offset: Height above the terrain in meters.
        material: Material for every face.
        collection: Collection to link into.
        surface: Route-check surface label.
        cell: Grid spacing in meters.

    Returns:
        The surface object, or None if the geometry is empty.
    """
    polygons = polygons_of(geom)
    if not polygons:
        return None
    xmin, ymin, xmax, ymax = shapely.total_bounds(polygons)
    xs = np.arange(np.floor(xmin / cell) * cell, xmax + cell, cell)
    ys = np.arange(np.floor(ymin / cell) * cell, ymax + cell, cell)
    x0, y0 = (a.ravel() for a in np.meshgrid(xs[:-1], ys[:-1]))
    x1, y1 = (a.ravel() for a in np.meshgrid(xs[1:], ys[1:]))
    sw, se, ne, nw = (np.column_stack(p) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
    corners = np.concatenate([np.stack([sw, se, ne], axis=1), np.stack([sw, ne, nw], axis=1)])  # (triangles, 3, 2)
    corner_z = height(corners[..., 0], corners[..., 1]) + offset
    cells = shapely.polygons(corners)
    tree = shapely.STRtree(cells)
    all_vertices, all_faces, count = [], [], 0
    for polygon in polygons:
        shapely.prepare(polygon)
        candidates = tree.query(polygon, predicate="intersects")
        inside = shapely.contains_properly(polygon, cells[candidates])
        whole = candidates[inside]
        all_vertices.append(np.column_stack([corners[whole].reshape(-1, 2), corner_z[whole].ravel()]))
        all_faces.append(np.arange(3 * len(whole)).reshape(-1, 3) + count)
        count += 3 * len(whole)
        for k, clipped in zip(candidates[~inside], shapely.intersection(polygon, cells[candidates[~inside]])):
            for piece in polygons_of(clipped):
                if piece.area < 1e-6:
                    continue
                vertices, triangles = triangulate(piece)
                if not len(triangles):
                    continue
                all_vertices.append(np.column_stack([vertices, plane_height(vertices, corners[k], corner_z[k])]))
                all_faces.append(triangles + count)
                count += len(vertices)
    if not count:
        return None
    vertices = np.concatenate(all_vertices)
    faces = np.concatenate(all_faces)
    # tessellate_polygon has no fixed winding; flip any downward-facing triangle.
    a, b, c = vertices[faces[:, 0], :2], vertices[faces[:, 1], :2], vertices[faces[:, 2], :2]
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    faces[cross < 0] = faces[cross < 0][:, ::-1]
    mesh = mesh_from_arrays(name, vertices, faces, material)
    return link_object(name, mesh, collection, surface)


def plane_height(points: np.ndarray, corners: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Height at points (shape (N, 2)) on the plane through a triangle's corners (shape (3, 2)) at heights z (shape (3,))."""
    a = corners[0]
    weights = np.linalg.solve(np.column_stack([corners[1] - a, corners[2] - a]), (points - a).T)
    return z[0] + weights[0] * (z[1] - z[0]) + weights[1] * (z[2] - z[0])


def add_meter_uvs(mesh: bpy.types.Mesh) -> None:
    """Give a mesh without UVs a UV layer in meters, so textured materials show at their real size.

    Faces that point mostly up or down get u, v = x, y. Other faces get u = distance along
    the face's horizontal direction and v = z, so textures on walls stand upright. Both are
    measured in the mesh's own coordinates; scene geometry is built in local meters.

    Args:
        mesh: Mesh to give UVs; a mesh that already has a UV layer is left unchanged.
    """
    if mesh.uv_layers or not mesh.polygons:
        return
    vertices = np.empty(3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", vertices)
    normals = np.empty(3 * len(mesh.polygons))
    mesh.polygons.foreach_get("normal", normals)
    loop_starts = np.empty(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", loop_starts)
    loop_totals = np.empty(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", loop_totals)
    loop_vertices = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", loop_vertices)
    # Each face's loops are contiguous, so faces in loop order repeat once per loop.
    order = np.argsort(loop_starts)
    face_of_loop = np.repeat(order, loop_totals[order])
    normal = normals.reshape(-1, 3)[face_of_loop]
    point = vertices.reshape(-1, 3)[loop_vertices]
    tangent = np.stack([-normal[:, 1], normal[:, 0]], axis=1)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
    horizontal = np.abs(normal[:, 2]) > 0.7
    u = np.where(horizontal, point[:, 0], point[:, 0] * tangent[:, 0] + point[:, 1] * tangent[:, 1])
    v = np.where(horizontal, point[:, 1], point[:, 2])
    mesh.uv_layers.new(name="UVMap").data.foreach_set("uv", np.column_stack([u, v]).astype(np.float32).ravel())
