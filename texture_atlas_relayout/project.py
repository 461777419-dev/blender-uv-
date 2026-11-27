"""Blender source bindings, validation and transactional output."""

from dataclasses import dataclass
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
import numpy as np
import math

from .core import AtlasError, Placement, Rect, compose, contains_face, face_sample_mask, lasso_mask, pack, polygon_edges
from .selection import face_coverage, intersects_face


OUTPUT_TAG = "atlas_generated"


@dataclass
class Plan:
    size: tuple
    regions: dict
    layout: dict
    maps: dict
    signature: str
    face_count: int
    sources: dict
    crops: dict
    grouped: bool
    masks: dict
    cut_problems: list
    protected_faces: int


@dataclass(frozen=True)
class AtlasPiece:
    uid: str
    name: str
    image: object
    mode: str
    reuse: str = ""
    polygon: str = ""


def image_dimensions(image):
    if not image or image.source != 'FILE' or image.file_format != 'PNG':
        raise AtlasError("请选择单张 PNG 文件作为源图。")
    size = tuple(image.size)
    if min(size) == 0 or image.is_float:
        raise AtlasError(f"{image.name}：首版要求可读取的 8 位 PNG。")
    if image.colorspace_settings.name != 'sRGB':
        raise AtlasError(f"{image.name}：基础色 PNG 请使用 sRGB。")
    return size


def read_pixels(image):
    width, height = image_dimensions(image)
    flat = np.empty(len(image.pixels), dtype=np.float32)
    image.pixels.foreach_get(flat)
    if flat.size != width * height * 4:
        raise AtlasError(f"{image.name}：无法读取 RGBA 像素。")
    return np.rint(np.clip(flat.reshape(height, width, 4), 0, 1) * 255).astype(np.uint8)


def source_layer(obj, binding, data=None):
    layers = (data or obj.data).uv_layers
    if not layers:
        raise AtlasError(f"{obj.name} 缺少 UV 层。")
    if binding.uv_name:
        layer = layers.get(binding.uv_name)
        if layer is None:
            raise AtlasError(f"{obj.name} 找不到 UV 层 {binding.uv_name}。")
        return layer
    return next((layer for layer in layers if layer.active_render), layers.active or layers[0])


def source_rect(region):
    return Rect(region.x, region.y, region.width, region.height)


@lru_cache(maxsize=160)
def _polygon_edges(raw):
    if not raw:
        return None
    points = np.asarray(json.loads(raw), dtype=float)
    return polygon_edges(points) if points.ndim == 2 else points


def source_polygon(region):
    return _polygon_edges(region.polygon)


def region_label(region):
    return f"{region.name} [{region.image.name if region.image else '缺少图片'}]"


def validate_regions(settings):
    regions = {r.uid: r for r in settings.regions}
    if not regions:
        raise AtlasError("请先添加贴图选区。")
    if '' in regions or len(regions) != len(settings.regions):
        raise AtlasError("选区标识无效，请重新添加有问题的选区。")
    by_image = {}
    kept = {}
    reused = {region.reuse for region in regions.values() if region.reuse}
    for key, region in regions.items():
        if region.pending:
            raise AtlasError(f"请先绘制选区「{region.name}」。")
        rect = source_rect(region)
        size = image_dimensions(region.image)
        if not Rect(0, 0, *size).contains(rect):
            raise AtlasError(f"源选区超出图片：{region_label(region)}")
        by_image.setdefault(region.image, []).append(region)
        if region.reuse:
            target = regions.get(region.reuse)
            if (target is None or target.reuse or (rect.w, rect.h) != (target.width, target.height)):
                raise AtlasError(f"复用目标必须是同尺寸、同方向的保留区：{region_label(region)}")
        if region.mode == 'REUSE' and not region.reuse and not region.overlap_color:
            raise AtlasError(f"请为复用选区选择颜色：{region_label(region)}")
        if not region.reuse and (region.mode != 'EXCLUDE' or key in reused):
            kept[key] = region
    if not kept and not any(r.generated_complement and r.mode == 'EXCLUDE' and not r.reuse
                            for r in regions.values()):
        raise AtlasError("图集至少需要一个保留区域。")
    return regions, by_image, kept


def material_texture_nodes(material):
    if not material or not material.use_nodes or not material.node_tree:
        return []
    return [node for node in material.node_tree.nodes
            if node.type == 'TEX_IMAGE' and node.image and any(socket.is_linked for socket in node.outputs)]


def same_image(first, second):
    if first == second:
        return True
    if not (first.filepath and second.filepath):
        return False
    return (Path(bpy.path.abspath(first.filepath, library=first.library)).resolve()
            == Path(bpy.path.abspath(second.filepath, library=second.library)).resolve())


def check_material(obj, slot, binding, source_uv, data):
    materials = obj.material_slots if data == obj.data else data.materials
    if slot >= len(materials):
        return
    material = materials[slot].material if data == obj.data else materials[slot]
    for texture in material_texture_nodes(material):
        if not binding.override_image and not same_image(texture.image, binding.image):
            raise AtlasError(f"{obj.name} 槽 {slot} 的材质使用了绑定 PNG 以外的贴图。")
        vector = texture.inputs['Vector']
        if vector.is_linked:
            link = vector.links[0]
            node = link.from_node
            if not ((node.type == 'UVMAP' and node.uv_map == source_uv.name)
                    or (node.type == 'TEX_COORD' and link.from_socket.name == 'UV'
                        and source_uv.active_render)):
                raise AtlasError(f"{obj.name} 槽 {slot} 使用了不支持的贴图坐标变换。")
        elif not source_uv.active_render:
            raise AtlasError(f"{obj.name} 槽 {slot} 需选择材质实际采样的 UV 层。")


def source_mesh(settings, obj):
    return next((item.original for item in settings.applied
                 if item.obj == obj and item.generated == obj.data and item.original), obj.data)


def bound_uv_faces(settings, image):
    size = image_dimensions(image)
    bindings = {}
    for binding in settings.bindings:
        if binding.obj and binding.obj.type == 'MESH':
            bindings.setdefault(binding.obj, {})[binding.slot] = binding
    for obj, slots in bindings.items():
        if not any(binding.image == image for binding in slots.values()):
            continue
        data = source_mesh(settings, obj)
        layers = {}
        for face in data.polygons:
            binding = slots.get(face.material_index, slots.get(-1))
            if not binding or binding.image != image:
                continue
            layer = source_layer(obj, binding, data)
            if layer.name not in layers:
                buffer = np.empty((len(data.loops), 2), dtype=np.float32)
                layer.uv.foreach_get('vector', buffer.ravel())
                layers[layer.name] = buffer
            uv = layers[layer.name][list(face.loop_indices)].astype(float)
            if np.isfinite(uv).all() and np.all(uv >= -1e-6) and np.all(uv <= 1 + 1e-6):
                yield uv.clip(0, 1) * size


def face_key(face):
    return ",".join(map(str, face.vertices))


def _group_crops(regions, kept, maps):
    envelopes = {}
    for writes in maps.values():
        for _, points, uid in writes:
            region = regions[uid]
            root = regions[region.reuse or uid]
            shifted = points + (root.x - region.x, root.y - region.y)
            size = np.asarray(root.image.size)
            if np.any(shifted < -1e-3) or np.any(shifted > size + 1e-3):
                raise AtlasError(f"{region_label(region)} 的完整 UV 超出复用主贴图范围。")
            lo, hi = shifted.min(axis=0), shifted.max(axis=0)
            if root.uid in envelopes:
                previous_lo, previous_hi = envelopes[root.uid]
                lo, hi = np.minimum(lo, previous_lo), np.maximum(hi, previous_hi)
            envelopes[root.uid] = lo, hi
    crops = {uid: source_rect(region) for uid, region in regions.items()}
    for uid, (lo, hi) in envelopes.items():
        width, height = kept[uid].image.size
        x, y = (max(0, min(limit - 1, math.floor(value + 1e-5)))
                for value, limit in zip(lo, (width, height)))
        right = min(width, max(x + 1, math.ceil(hi[0] - 1e-5)))
        top = min(height, max(y + 1, math.ceil(hi[1] - 1e-5)))
        crops[uid] = Rect(x, y, right - x, top - y)
    for uid, region in regions.items():
        if region.reuse:
            target = regions[region.reuse]
            crop = crops[target.uid]
            crops[uid] = Rect(crop.x + region.x - target.x, crop.y + region.y - target.y,
                              crop.w, crop.h)
    return crops


def _uv_islands(faces):
    points = [face[3] for face in faces]
    bounds = [(p.min(axis=0), p.max(axis=0)) for p in points]
    edges = [polygon_edges(p) for p in points]
    parents = list(range(len(faces)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    shared = {}
    for index, polygon in enumerate(edges):
        for edge in polygon:
            key = tuple(sorted(map(tuple, edge.round(3))))
            if key[0] != key[1]:
                parents[root(index)] = root(shared.setdefault(key, index))

    active = []
    for index in sorted(range(len(faces)), key=lambda i: bounds[i][0][0]):
        lo, hi = bounds[index]
        active = [other for other in active if bounds[other][1][0] > lo[0]]
        for other in active:
            other_lo, other_hi = bounds[other]
            if (root(index) != root(other) and lo[1] < other_hi[1] and other_lo[1] < hi[1]
                    and (intersects_face(edges[index], edges[other])
                         or contains_face(edges[index], points[other])
                         or contains_face(edges[other], points[index]))):
                parents[root(index)] = root(other)
        active.append(index)
    islands = {}
    for index, face in enumerate(faces):
        islands.setdefault(root(index), []).append(face)
    return list(islands.values())


def _split_uv_islands(regions, kept, maps, crops, masks):
    locked = {region.reuse or region.uid for region in regions.values() if region.mode == 'LOCK'}
    by_root = {}
    for obj, writes in maps.items():
        for index, (_, points, uid) in enumerate(writes):
            region = regions[uid]
            root = regions[region.reuse or uid]
            by_root.setdefault(root.uid, []).append(
                (obj, index, uid, points + (root.x - region.x, root.y - region.y)))

    packed = {}
    for uid, region in kept.items():
        faces = by_root.get(uid, [])
        islands = _uv_islands(faces) if faces and uid not in locked else [faces]
        name = (f"{region.image.name} · UV 保留" if region.generated_complement
                and region.mode == 'EXCLUDE' and not region.reuse else region.name)
        if len(islands) == 1:
            packed[uid] = AtlasPiece(uid, name, region.image,
                                     'LOCK' if uid in locked else 'PACK')
            continue
        original_crop = crops[uid]
        original_mask = masks.pop(uid, None)
        for number, island in enumerate(islands, 1):
            points = np.concatenate([face[3] for face in island])
            lo = np.floor(points.min(axis=0) + 1e-5).astype(int)
            hi = np.ceil(points.max(axis=0) - 1e-5).astype(int)
            x = min(original_crop.right - 1, max(original_crop.x, lo[0]))
            y = min(original_crop.top - 1, max(original_crop.y, lo[1]))
            crop = Rect(int(x), int(y), int(min(original_crop.right, max(x + 1, hi[0])) - x),
                        int(min(original_crop.top, max(y + 1, hi[1])) - y))
            key = f"{uid}:{number}"
            packed[key] = AtlasPiece(key, f"{name} · UV 岛 {number}", region.image, 'PACK')
            crops[key] = crop
            if original_mask is not None:
                mask = original_mask[y-original_crop.y:crop.top-original_crop.y,
                                     x-original_crop.x:crop.right-original_crop.x]
                if not mask.all():
                    masks[key] = mask.copy()
            for obj, index, source_uid, _ in island:
                source = regions[source_uid]
                alias = key if source_uid == uid else f"{key}:{source_uid}"
                if alias != key and alias not in regions:
                    regions[alias] = AtlasPiece(alias, source.name, source.image, source.mode, key)
                    crops[alias] = Rect(crop.x + source.x - region.x, crop.y + source.y - region.y,
                                        crop.w, crop.h)
                indices, original_points, _ = maps[obj][index]
                maps[obj][index] = indices, original_points, alias
    return packed


def _group_masks(regions, kept, crops):
    peers = {}
    for uid, region in regions.items():
        root = region.reuse or uid
        if root in kept:
            peers.setdefault(region.image, []).append((root, crops[uid]))
    masks = {}
    for uid, region in kept.items():
        crop = crops[uid]
        edges = source_polygon(region)
        if edges is None:
            rect = source_rect(region)
            edges = polygon_edges(np.array([(rect.x, rect.y), (rect.right, rect.y),
                                            (rect.right, rect.top), (rect.x, rect.top)], float))
        keep = np.ones((crop.h, crop.w), dtype=bool)
        for other_root, other in peers[region.image]:
            if other_root == uid or not crop.overlaps(other):
                continue
            x, y = max(crop.x, other.x), max(crop.y, other.y)
            overlap = Rect(x, y, min(crop.right, other.right) - x, min(crop.top, other.top) - y)
            keep[y-crop.y:overlap.top-crop.y, x-crop.x:overlap.right-crop.x] &= lasso_mask(overlap, edges)
        if not keep.all():
            masks[uid] = keep
    return masks


def _restore_face_samples(regions, maps, crops, masks):
    seen = set()
    for writes in maps.values():
        for _, points, uid in writes:
            region = regions[uid]
            root = region.reuse or uid
            if root not in masks:
                continue
            local = points - (crops[uid].x, crops[uid].y)
            key = (root, local.tobytes())
            if key in seen:
                continue
            seen.add(key)
            mask = masks[root]
            lo = np.maximum(0, np.floor(local.min(axis=0) - 1).astype(int))
            hi = np.minimum((mask.shape[1], mask.shape[0]), np.ceil(local.max(axis=0) + 1).astype(int))
            patch = mask[lo[1]:hi[1], lo[0]:hi[0]]
            y, x = np.nonzero(~patch)
            if len(x):
                centers = np.column_stack((x, y)) + lo + 0.5
                sampled = face_sample_mask(local, centers)
                patch[y[sampled], x[sampled]] = True
    return {uid: mask for uid, mask in masks.items() if not mask.all()}


def _cut_problems(regions, maps, crops, masks, buffers):
    visible_cuts = {}
    for uid, mask in masks.items():
        crop = crops[uid]
        alpha = buffers[regions[uid].image][crop.y:crop.top, crop.x:crop.right, 3]
        visible_cuts[uid] = (~mask) & (alpha > 0)
    problems = []
    for obj, writes in maps.items():
        for index, (_, points, uid) in enumerate(writes):
            region = regions[uid]
            root = region.reuse or uid
            if root not in visible_cuts:
                continue
            local = points - (crops[uid].x, crops[uid].y)
            area = visible_cuts[root]
            lo = np.maximum(0, np.floor(local.min(axis=0) - 1).astype(int))
            hi = np.minimum((area.shape[1], area.shape[0]), np.ceil(local.max(axis=0) + 1).astype(int))
            y, x = np.nonzero(area[lo[1]:hi[1], lo[0]:hi[0]])
            centers = np.column_stack((x, y)) + lo + 0.5
            if len(centers) and face_sample_mask(local, centers).any():
                problems.append((obj, index, f"{obj.name} 面 #{index} 在「{region.name}」的交叠裁切中会丢失采样"))
    return problems


def check_overlap_cuts(plan):
    if plan.cut_problems:
        error = AtlasError(f"{len(plan.cut_problems)} 个面会丢失采样。请调整交叠处的套索。"
                           + " / ".join(item[2] for item in plan.cut_problems[:4]))
        error.problem = plan.cut_problems[0][:2]
        raise error


def layout_conflicts(size, layout, padding):
    bounds = Rect(0, 0, *size)
    conflicts = set()
    occupied = {}
    for key, placement in layout.items():
        rect = placement.bounds
        if not bounds.contains(rect):
            conflicts.add(key)
        outer = rect.pad(padding)
        for other, previous in occupied.items():
            if outer.overlaps(previous):
                conflicts.update((key, other))
        occupied[key] = outer
    return conflicts


def preflight(context, settings, *, automatic=False, geometry_only=False):
    if context.mode != 'OBJECT':
        raise AtlasError("请先退出编辑模式。")
    regions, by_image, kept = validate_regions(settings)
    size = (settings.atlas_width, settings.atlas_height)
    if settings.dilation > settings.padding:
        raise AtlasError("扩色不能大于像素边距。")
    digest = hashlib.sha256()

    def track(value):
        digest.update(repr(value).encode('utf8'))

    grouped = settings.group_uv_faces
    track((size, settings.padding, settings.dilation, settings.rotate,
           settings.shrink, settings.quality))
    if settings.fill_atlas:
        track("等比铺满")
    if grouped:
        track("按完整 UV 分组")
    buffers = {}
    for image in by_image:
        track((image.name, image_dimensions(image)))
        if geometry_only:
            continue
        pixels = read_pixels(image)
        digest.update(pixels.tobytes())
        if grouped:
            buffers[image] = pixels
    for key, r in regions.items():
        track((key, r.name, r.image.name, source_rect(r), r.mode, r.reuse,
               r.custom_lock, r.lock_x, r.lock_y))
        if r.polygon:
            track(r.polygon)
    polygons = {key: source_polygon(r) for key, r in regions.items()}

    bindings = {}
    for b in settings.bindings:
        obj = b.obj
        if not obj or obj.name not in context.scene.objects or obj.type != 'MESH':
            raise AtlasError("有绑定的模型已移除，请删除对应绑定。")
        if b.slot < -1 or b.slot >= max(1, len(obj.material_slots)):
            raise AtlasError(f"{obj.name} 的材质槽 {b.slot} 不存在。")
        if not obj.data.polygons or obj.modifiers or obj.data.shape_keys or obj.get(OUTPUT_TAG):
            raise AtlasError(f"{obj.name} 需要是有面的源静态网格。请先处理修改器或形态键。")
        if b.image not in by_image:
            raise AtlasError(f"{obj.name} 的绑定贴图缺少选区。")
        bindings.setdefault(obj, {})[b.slot] = b
        track((obj.name, source_mesh(settings, obj).name, b.slot, b.image.name,
               b.uv_name, b.override_image))
    if not bindings:
        raise AtlasError("请先绑定模型与源贴图。")

    region_edges = {}
    overrides = {}
    coverage_choices = {}
    if grouped:
        for uid, region in regions.items():
            rect = source_rect(region)
            edges = polygons[uid]
            if edges is None:
                edges = polygon_edges(np.array([(rect.x, rect.y), (rect.right, rect.y),
                                                (rect.right, rect.top), (rect.x, rect.top)], float))
            region_edges[uid] = edges
        overrides = {(entry.obj, entry.index): entry for entry in settings.face_groups
                     if entry.obj and entry.region_uid in regions}

    maps, problems = {}, []
    protected_groups = {}
    protected_faces = 0
    ambiguous = {}
    face_count = 0
    sources = {obj: source_mesh(settings, obj) for obj in bindings}
    complements = {image: [r for r in items if r.generated_complement
                           and r.mode == 'EXCLUDE' and not r.reuse]
                   for image, items in by_image.items()}
    for obj, slots in bindings.items():
        data = sources[obj]
        if tuple(p.loop_total for p in obj.data.polygons) != tuple(p.loop_total for p in data.polygons):
            raise AtlasError(f"{obj.name} 的拓扑已变化，请先恢复原网格或重新绑定新网格。")
        layers, checked = {}, set()
        writes = []
        counts = len(data.loops), len(data.polygons)
        track(counts)
        for face in data.polygons:
            slot = face.material_index
            b = slots.get(slot, slots.get(-1))
            where = f"{obj.name} 面 #{face.index}"
            if not b:
                problems.append((obj, face.index, f"{where} 缺少材质槽 {slot} 的贴图绑定"))
                continue
            layer = source_layer(obj, b, data)
            if slot not in checked:
                check_material(obj, slot, b, layer, data)
                checked.add(slot)
            if layer.name not in layers:
                values = np.empty((len(data.loops), 2), dtype=np.float32)
                layer.uv.foreach_get('vector', values.ravel())
                layers[layer.name] = values
                digest.update(values.tobytes())
            indices = list(face.loop_indices)
            track((slot, tuple(data.loops[i].vertex_index for i in indices)))
            uv = layers[layer.name][indices].astype(np.float64)
            if not np.isfinite(uv).all() or np.any(uv < -1e-6) or np.any(uv > 1 + 1e-6):
                problems.append((obj, face.index, f"{where} UV 超出 0–1"))
                continue
            points = uv.clip(0, 1) * image_dimensions(b.image)
            x0, y0 = points.min(axis=0)
            x1, y1 = points.max(axis=0)
            hits = []
            partial = []
            for r in by_image[b.image]:
                if r in complements[b.image]:
                    continue
                rect = source_rect(r)
                tolerance = 0.001
                if (rect.x - tolerance <= x0 <= x1 <= rect.right + tolerance
                        and rect.y - tolerance <= y0 <= y1 <= rect.top + tolerance
                        and contains_face(polygons[r.uid], points)):
                    hits.append(r)
                elif (grouped and x1 >= rect.x and x0 <= rect.right and y1 >= rect.y
                      and y0 <= rect.top and intersects_face(region_edges[r.uid], polygon_edges(points))):
                    partial.append(r)
            override = overrides.get((obj, face.index))
            if override:
                assigned = regions[override.region_uid]
                if override.mesh != data or override.vertices != face_key(face) or assigned.image != b.image:
                    problems.append((obj, face.index, f"{where} 的手动分组已失效，请重新指定"))
                    continue
                hits = [assigned]
            elif grouped:
                hits = hits or partial
                if len(hits) > 1:
                    key = (tuple(r.uid for r in hits), points.tobytes())
                    if key not in coverage_choices:
                        shares = face_coverage(polygon_edges(points), [region_edges[r.uid] for r in hits])
                        coverage_choices[key] = int(np.flatnonzero(shares >= shares.max() - 1e-6)[0])
                    hits = [hits[coverage_choices[key]]]
            if not hits:
                for complement in complements[b.image]:
                    rect = source_rect(complement)
                    edges = polygons[complement.uid]
                    if x1 < rect.x or x0 > rect.right or y1 < rect.y or y0 > rect.top:
                        continue
                    if (edges is None or contains_face(edges, points)
                            or intersects_face(edges, polygon_edges(points))):
                        hits = [complement]
                        break
            if len(hits) != 1:
                detail = ("同时完整落入多个选区，请调整选区边界" if hits
                          else "未被单个选区完整框住，请检查跨区或漏选")
                if grouped:
                    detail = "归属不明确，请把整个面指定给一个选区" if hits else "没有匹配选区，请圈选或手动分组"
                    if hits:
                        ambiguous[obj, face.index] = [r.uid for r in hits if r.mode != 'EXCLUDE' or r.reuse]
                problems.append((obj, face.index, f"{where} {detail}"))
                continue
            r = hits[0]
            if r in complements[b.image]:
                protected_groups[r.uid] = r
                protected_faces += 1
            elif r.mode == 'EXCLUDE' and not r.reuse and r.uid not in kept:
                problems.append((obj, face.index, f"{where} 引用了已删除选区 {r.name}，请指定复用目标"))
                continue
            if not grouped and r.reuse and polygons[r.reuse] is not None:
                target = regions[r.reuse]
                if not contains_face(polygons[r.reuse], points + (target.x - r.x, target.y - r.y)):
                    problems.append((obj, face.index, f"{where} 超出复用目标的套索范围"))
                    continue
            writes.append((indices, points, r.uid))
            face_count += 1
        maps[obj] = writes
    if problems and not geometry_only:
        error = AtlasError(f"{len(problems)} 个面需处理。"
                           + " / ".join(item[2] for item in problems[:4]))
        error.problem = problems[0][:2]
        error.candidates = ambiguous.get(error.problem, [])
        raise error

    kept.update(protected_groups)
    if not kept:
        raise AtlasError("图集至少需要一个保留区域。")
    crops = _group_crops(regions, kept, maps) if grouped else {
        uid: source_rect(region) for uid, region in regions.items()}
    if protected_groups and not grouped:
        protected_crops = _group_crops(regions, kept, maps)
        crops.update({uid: protected_crops[uid] for uid in protected_groups})
    masks = _group_masks(regions, kept, crops) if grouped else {}
    if masks:
        masks = _restore_face_samples(regions, maps, crops, masks)
    if geometry_only:
        return crops, masks
    cut_problems = _cut_problems(regions, maps, crops, masks, buffers) if masks else []
    fixed_groups = {region.reuse or region.uid for region in regions.values() if region.mode == 'LOCK'}
    packed = _split_uv_islands(regions, kept, maps, crops, masks) if grouped else kept
    if not grouped:
        packed = {uid: (AtlasPiece(uid, region.name, region.image, 'LOCK', polygon=region.polygon)
                        if uid in fixed_groups and region.mode != 'LOCK' else region)
                  for uid, region in kept.items()}
    for uid in protected_groups if not grouped else ():
        if uid in packed:
            region = packed[uid]
            packed[uid] = AtlasPiece(uid, f"{region.image.name} · UV 保留", region.image, 'PACK')
    regions.update(packed)
    locked, movable, manual = {}, {}, {}
    saved = {entry.uid: entry for entry in settings.placements} if not automatic else {}
    for key, region in packed.items():
        crop = crops[key]
        entry = saved.get(key)
        if key in fixed_groups:
            x, y = crop.x, crop.y
            source = kept[key]
            if source.mode == 'LOCK' and source.custom_lock:
                x += source.lock_x - source.x
                y += source.lock_y - source.y
            locked[key] = region_label(region), Rect(x, y, crop.w, crop.h)
        elif entry and entry.crop_key == (str(crop.as_list()) if grouped else ""):
            manual[key] = Placement(Rect(entry.x, entry.y, entry.width, entry.height), entry.turns, entry.angle)
        else:
            movable[key] = region_label(region), crop
    if grouped:
        track(("交叠区整面采样", sorted(crops.items())))
        track([(obj.name, [uid for _, _, uid in writes]) for obj, writes in maps.items()])
    if manual:
        result = {key: Placement(rect) for key, (_, rect) in locked.items()}
        result.update(manual)
        if movable:
            obstacles = {key: (region_label(regions[key]), value.bounds) for key, value in result.items()}
            packed = pack(size, settings.padding, obstacles, movable, settings.rotate,
                          settings.shrink, settings.quality, fill=settings.fill_atlas)
            result.update({key: packed[key] for key in movable})
    else:
        result = pack(size, settings.padding, locked, movable, settings.rotate,
                      settings.shrink, settings.quality, fill=settings.fill_atlas)
    track(sorted(result.items()))
    return Plan(size, regions, result, maps, digest.hexdigest(), face_count, sources, crops,
                grouped, masks, cut_problems, protected_faces)


def atlas_pixels(settings, plan):
    keep = {key: (plan.regions[key].image, plan.crops[key],
                  None if plan.grouped else source_polygon(plan.regions[key]), plan.masks.get(key))
            for key in plan.layout}
    buffers = {image: read_pixels(image) for image in {value[0] for value in keep.values()}}
    conflicts = layout_conflicts(plan.size, plan.layout, settings.padding)
    return compose(plan.size, plan.layout, keep, buffers, 0 if conflicts else settings.dilation)


def packed_preview(label, payload):
    with TemporaryDirectory(prefix="atlas-preview-") as folder:
        path = Path(folder) / "atlas.png"
        path.write_bytes(payload)
        image = bpy.data.images.load(str(path), check_existing=False)
        try:
            image.pack()
            image.name = label
            image.filepath = "//atlas.png"
            return image
        except Exception:
            bpy.data.images.remove(image)
            raise


def make_material(image):
    material = bpy.data.materials.new("Atlas · RGBA")
    material[OUTPUT_TAG] = True
    material.use_nodes = True
    nodes = material.node_tree.nodes
    shader = next((node for node in nodes if node.type == 'BSDF_PRINCIPLED'), None)
    if shader is None:
        shader = nodes.new('ShaderNodeBsdfPrincipled')
    output = next((node for node in nodes if node.type == 'OUTPUT_MATERIAL'
                   and node.is_active_output), None)
    if output is None:
        output = nodes.new('ShaderNodeOutputMaterial')
        output.location = (300, 100)
        output.is_active_output = True
    texture = nodes.new('ShaderNodeTexImage')
    texture.location = (-330, 100)
    texture.image = image
    texture.extension = 'EXTEND'
    links = material.node_tree.links
    links.new(shader.outputs['BSDF'], output.inputs['Surface'])
    links.new(texture.outputs['Color'], shader.inputs['Base Color'])
    links.new(texture.outputs['Alpha'], shader.inputs['Alpha'])
    return material


def remapped_mesh(obj, plan, material, owned):
    source = plan.sources[obj]
    mesh = obj.data.copy()
    owned.append(mesh)
    result = np.empty((len(mesh.loops), 2), dtype=np.float32)
    for indices, points, key in plan.maps[obj]:
        region = plan.regions[key]
        target = plan.layout[region.reuse or key]
        result[indices] = target.project(points, plan.crops[key], plan.size)
    # Mesh.copy() can share UV attribute storage. Recreate the layers before writing.
    layers = mesh.uv_layers
    for layer in list(layers)[::-1]:
        layers.remove(layer)
    for index, old_layer in enumerate(source.uv_layers):
        layer = layers.new(name=old_layer.name, do_init=False)
        buffer = result.ravel()
        if index:
            buffer = np.empty(result.size, dtype=np.float32)
            old_layer.uv.foreach_get('vector', buffer)
        layer.uv.foreach_set('vector', buffer)
    layers.active_index = 0
    layers[0].active_render = True
    if not mesh.materials:
        mesh.materials.append(material)
    for index in range(len(mesh.materials)):
        mesh.materials[index] = material
    mesh.update()
    return mesh


def apply_to_models(settings, plan, image):
    check_overlap_cuts(plan)
    conflict = layout_conflicts(plan.size, plan.layout, settings.padding)
    if conflict:
        names = "、".join(region_label(plan.regions[key]) for key in plan.layout if key in conflict)
        raise AtlasError(f"请调整红框区域，避免重叠、越界或边距冲突：{names}")
    material = make_material(image)
    owned = []
    previous = {}
    try:
        updates = {obj: remapped_mesh(obj, plan, material, owned) for obj in plan.maps}
        for obj, mesh in updates.items():
            original = obj.data
            slot_links = [(slot.link, slot.material) for slot in obj.material_slots]
            previous[obj] = original, slot_links
            obj.data = mesh
            for slot in obj.material_slots:
                slot.link = 'DATA'
        for obj, mesh in updates.items():
            record = next((entry for entry in settings.applied if entry.obj == obj), None)
            if record is None:
                record = settings.applied.add()
                record.obj = obj
            record.original = plan.sources[obj]
            record.generated = mesh
    except Exception:
        for obj, (original, slot_links) in previous.items():
            obj.data = original
            for slot, (link, original_material) in zip(obj.material_slots, slot_links):
                slot.link = link
                if link == 'OBJECT':
                    slot.material = original_material
        for mesh in owned:
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)
        if material.users == 0:
            bpy.data.materials.remove(material)
        raise
    for original, _ in previous.values():
        if original.users == 0:
            bpy.data.meshes.remove(original)


