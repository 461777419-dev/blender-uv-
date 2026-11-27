"""Image Editor workflow and interactive pixel selection."""

import json
import math
from functools import lru_cache
from uuid import uuid4

import blf
import bmesh
import bpy
import bpy.utils.previews
import gpu
import numpy as np
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty,
                       PointerProperty, StringProperty)
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

from .core import AtlasError, Placement, Rect, compose, png_bytes, point_membership, polygon_edges
from . import project
from . import selection
from . import texture_rows


MODES = [
    ('PACK', '参与重排', '由打包器自动分配目标位置'),
    ('LOCK', '保持不动', '固定选区在图集中的位置'),
    ('EXCLUDE', '删除', '从图集排除源区域，可指定保留区供 UV 复用'),
    ('REUSE', '复用', '用预设颜色或吸管指定同组的选区'),
]
COLORS = {'PACK': (0.10, 0.90, 0.26, 1), 'LOCK': (1, 0.86, 0.10, 1),
          'EXCLUDE': (1, 0.20, 0.25, 1), 'REUSE': (0.60, 0.72, 0.82, 1),
          'ERROR': (1, 0.31, 0.25, 1)}


class AtlasRegion(bpy.types.PropertyGroup):
    uid: StringProperty()
    generated_complement: BoolProperty()
    pending: BoolProperty()
    image: PointerProperty(type=bpy.types.Image)
    x: IntProperty(name="X", min=0)
    y: IntProperty(name="Y", min=0)
    width: IntProperty(name="宽", min=1, default=64)
    height: IntProperty(name="高", min=1, default=64)
    mode: EnumProperty(name="处理方式", items=MODES)
    reuse: StringProperty()
    overlap_color: IntProperty(min=0)
    polygon: StringProperty()
    custom_lock: BoolProperty(name="指定目标位置")
    lock_x: IntProperty(name="目标 X", min=0)
    lock_y: IntProperty(name="目标 Y", min=0)


class AtlasBinding(bpy.types.PropertyGroup):
    obj: PointerProperty(type=bpy.types.Object)
    image: PointerProperty(type=bpy.types.Image)
    slot: IntProperty(name="材质槽", min=-1, default=-1)
    uv_name: StringProperty(name="源 UV 层")
    override_image: BoolProperty(name="使用手动绑定的 PNG")


class AtlasPlacement(bpy.types.PropertyGroup):
    angle: FloatProperty()
    uid: StringProperty()
    crop_key: StringProperty()
    x: IntProperty()
    y: IntProperty()
    width: IntProperty(min=1)
    height: IntProperty(min=1)
    turns: IntProperty(min=0, max=3)


class AtlasApplied(bpy.types.PropertyGroup):
    obj: PointerProperty(type=bpy.types.Object)
    original: PointerProperty(type=bpy.types.Mesh)
    generated: PointerProperty(type=bpy.types.Mesh)


class AtlasFaceGroup(bpy.types.PropertyGroup):
    obj: PointerProperty(type=bpy.types.Object)
    mesh: PointerProperty(type=bpy.types.Mesh)
    index: IntProperty()
    vertices: StringProperty()
    region_uid: StringProperty()


class AtlasSettings(bpy.types.PropertyGroup):
    source: PointerProperty(name="当前源图", type=bpy.types.Image)
    object_pick: PointerProperty(name="拾取模型", type=bpy.types.Object,
                                 poll=lambda self, obj: obj.type == 'MESH')
    regions: CollectionProperty(type=AtlasRegion)
    region_index: IntProperty()
    group_uv_faces: BoolProperty(name="按 UV 面分组打包", default=True,
                                description="套索决定面归属，按组内完整 UV 的外接矩形打包")
    face_groups: CollectionProperty(type=AtlasFaceGroup)
    bindings: CollectionProperty(type=AtlasBinding)
    texture_rows: CollectionProperty(type=texture_rows.AtlasTextureRow)
    binding_index: IntProperty()
    slot: IntProperty(name="材质槽", description="-1 表示全部槽位", min=-1, default=-1)
    uv_name: StringProperty(name="源 UV 层", description="留空使用渲染 UV 层")
    override_image: BoolProperty(name="替换 FBX 原材质贴图",
                                 description="导出的标准图集材质使用当前绑定的 PNG")
    atlas_width: IntProperty(name="宽", min=1, max=8192, default=2048)
    atlas_height: IntProperty(name="高", min=1, max=8192, default=2048)
    show_layout_options: BoolProperty(name="排布设置")
    padding: IntProperty(name="像素边距", min=0, max=128, default=8)
    dilation: IntProperty(name="透明边缘扩色", min=0, max=32, default=4)
    rotate: BoolProperty(name="允许旋转 90°")
    shrink: BoolProperty(name="放不下时统一缩小")
    fill_atlas: BoolProperty(name="尽量铺满图集", default=True,
                             description="等比放大可自动排布的贴图块，以减少空白")
    quality: EnumProperty(name="搜索质量", items=[
        ('FAST', '快速', '尝试一种排序'),
        ('STANDARD', '标准', '比较两种排序'),
        ('FINE', '精细', '比较四种排序'),
    ], default='STANDARD')
    preview: PointerProperty(type=bpy.types.Image)
    source_canvas: PointerProperty(type=bpy.types.Image)
    preview_signature: StringProperty()
    placements: CollectionProperty(type=AtlasPlacement)
    applied: CollectionProperty(type=AtlasApplied)
    generated_image: PointerProperty(type=bpy.types.Image)
    result: StringProperty()
    issue_object: PointerProperty(type=bpy.types.Object)
    issue_index: IntProperty(default=-1)
    issue_candidates: StringProperty()


def _settings(context):
    return context.scene.texture_atlas


def _show(context, image):
    if context.area and context.area.type == 'IMAGE_EDITOR':
        previous = context.space_data.image
        context.space_data.image = image
        if (previous and previous != image and not previous.users
                and (previous.get('atlas_preview') or previous.get('source_tiles'))):
            bpy.data.images.remove(previous)
        context.area.tag_redraw()


def _show_sources(context):
    if not context.area or context.area.type != 'IMAGE_EDITOR':
        return
    settings = _settings(context)
    images = [row.image for row in settings.texture_rows if row.image]
    if not images:
        previous = settings.source_canvas
        settings.source_canvas = None
        if previous and context.space_data.image == previous:
            _show(context, None)
        return
    signature = json.dumps([(im.name, list(im.size), im.filepath) for im in images])
    canvas = settings.source_canvas
    if not canvas or canvas.get('source_signature') != signature:
        columns = math.ceil(math.sqrt(len(images)))
        rows = math.ceil(len(images) / columns)
        cell = min(768, 4096 // max(columns, rows))
        gap = min(20, cell // 8)
        layouts, regions, buffers, tiles = {}, {}, {}, []
        for index, im in enumerate(images):
            try:
                width, height = project.image_dimensions(im)
                buffers[im] = project.read_pixels(im)
            except (ValueError, RuntimeError, OSError):
                continue
            scale = (cell - 2 * gap) / max(width, height)
            w, h = max(1, round(width * scale)), max(1, round(height * scale))
            x = index % columns * cell + (cell - w) // 2
            y = (rows - 1 - index // columns) * cell + (cell - h) // 2
            target = Rect(x, y, w, h)
            layouts[index] = Placement(target)
            regions[index] = (im, Rect(0, 0, width, height))
            tiles.append((im.name, target.as_list(), (width, height)))
        pixels = compose((columns * cell, rows * cell), layouts, regions, buffers, 0)
        canvas = project.packed_preview("贴图重排 · 全部源贴图", png_bytes(pixels))
        canvas['source_tiles'] = json.dumps(tiles)
        canvas['source_signature'] = signature
        previous = settings.source_canvas
        settings.source_canvas = canvas
        if previous and not previous.users:
            bpy.data.images.remove(previous)
    changed = context.space_data.image != canvas
    _show(context, canvas)
    if changed:
        region = _window_region(context.area)
        if region:
            with context.temp_override(region=region):
                bpy.ops.image.view_all(fit_view=True)
    if context.area.as_pointer() not in _canvas_inputs:
        bpy.ops.texture_atlas.canvas_input('INVOKE_DEFAULT')


def _new_region(settings, image=None, rect=None):
    texture_rows.add_source(settings, image)
    region = settings.regions.add()
    region.uid = uuid4().hex
    region.name = f"区域 {len(settings.regions)}"
    region.image = image
    region.pending = rect is None
    if rect is not None:
        region.x, region.y, region.width, region.height = rect.as_list()
    settings.region_index = len(settings.regions) - 1
    return region


def _bind(settings, objects, image, slot=-1, uv_name="", override_image=False):
    project.image_dimensions(image)
    meshes = [obj for obj in objects if obj.type == 'MESH' and not obj.get(project.OUTPUT_TAG)]
    if not meshes:
        raise AtlasError("请先选择源模型。")
    for obj in meshes:
        if slot >= max(1, len(project.source_mesh(settings, obj).materials)):
            raise AtlasError(f"{obj.name} 没有所选材质槽。")
    for obj in meshes:
        b = next((b for b in settings.bindings if b.obj == obj and b.slot == slot), None)
        if b is None:
            b = settings.bindings.add()
        b.obj, b.image, b.slot, b.uv_name = obj, image, slot, uv_name
        b.override_image = override_image
    texture_rows.add_source(settings, image)
    return len(meshes)


class AtlasOperator:
    def fail(self, context, exc):
        settings = _settings(context)
        settings.result = str(exc)
        problem = getattr(exc, 'problem', None)
        settings.issue_object, settings.issue_index = problem if problem else (None, -1)
        settings.issue_candidates = json.dumps(getattr(exc, "candidates", []))
        self.report({'ERROR'}, str(exc))
        return {'CANCELLED'}


class ATLAS_OT_bind(AtlasOperator, bpy.types.Operator):
    bl_idname = "texture_atlas.bind"
    bl_label = "拾取选中模型"
    bl_options = {'REGISTER', 'UNDO'}
    picked: BoolProperty()
    row_index: IntProperty(default=-1, options={'SKIP_SAVE'})

    def execute(self, context):
        settings = _settings(context)
        try:
            row = texture_rows.get_row(settings, self.row_index) if self.row_index >= 0 else None
            owner = row if row is not None else settings
            image = row.image if row is not None else settings.source
            objects = context.selected_objects if not self.picked else (
                [owner.object_pick] if owner.object_pick else [])
            if any(context.scene.objects.get(obj.name) != obj for obj in objects):
                raise AtlasError("请拾取当前场景中的模型。")
            count = _bind(settings, objects, image, owner.slot, owner.uv_name, owner.override_image)
            settings.binding_index = max(0, len(settings.bindings) - 1)
            self.report({'INFO'}, f"已绑定 {count} 个网格。")
        except AtlasError as exc:
            return self.fail(context, exc)
        return {'FINISHED'}


class ATLAS_OT_pick_image(AtlasOperator, bpy.types.Operator):
    bl_idname = "texture_atlas.pick_image"
    bl_label = "拾取当前图像"
    bl_options = {'REGISTER', 'UNDO'}
    row_index: IntProperty(default=-1, options={'SKIP_SAVE'})

    def execute(self, context):
        try:
            image = context.space_data.image if context.area and context.area.type == 'IMAGE_EDITOR' else None
            project.image_dimensions(image)
            settings = _settings(context)
            if image in {settings.preview, settings.generated_image, settings.source_canvas}:
                raise AtlasError("请在图像编辑器选择一张已有源贴图。")
            if self.row_index >= 0:
                row = texture_rows.get_row(settings, self.row_index)
                if row.image and row.image != image and (
                        any(b.image == row.image for b in settings.bindings)
                        or any(r.image == row.image for r in settings.regions)):
                    raise AtlasError("当前栏已有绑定或选区，请添加一栏拾取其他贴图。")
                if row.image != image and not texture_rows.can_pick(row, image):
                    raise AtlasError("这张贴图已在列表中。")
                row.image = image
            else:
                texture_rows.add_source(settings, image)
            settings.source = image
            _show_sources(context)
        except AtlasError as exc:
            return self.fail(context, exc)
        return {'FINISHED'}


class ATLAS_OT_remove_binding(bpy.types.Operator):
    bl_idname = "texture_atlas.remove_binding"
    bl_label = "移除绑定"
    bl_options = {'REGISTER', 'UNDO'}
    index: IntProperty(default=-1, options={'SKIP_SAVE'})

    def execute(self, context):
        settings = _settings(context)
        index = self.index if self.index >= 0 else settings.binding_index
        if 0 <= index < len(settings.bindings):
            settings.bindings.remove(index)
            settings.binding_index = max(0, min(settings.binding_index, len(settings.bindings) - 1))
        return {'FINISHED'}


class ATLAS_OT_show(bpy.types.Operator):
    bl_idname = "texture_atlas.show"
    bl_label = "显示贴图"
    preview: BoolProperty(default=False)
    region: BoolProperty(default=False)
    image_name: StringProperty(options={'SKIP_SAVE'})

    @classmethod
    def description(cls, context, properties):
        return properties.image_name or "在图像编辑器显示贴图"

    def execute(self, context):
        settings = _settings(context)
        if self.image_name:
            image = bpy.data.images.get(self.image_name)
            if image is None:
                return {'CANCELLED'}
            settings.source = image
        if self.region and settings.regions:
            settings.source = settings.regions[settings.region_index].image
        if self.preview:
            _show(context, settings.preview)
        else:
            _show_sources(context)
        return {'FINISHED'}


def _window_region(area):
    return next((region for region in area.regions if region.type == 'WINDOW'), None)


def _mouse_in_region(event, region):
    return event.mouse_x - region.x, event.mouse_y - region.y


def _over_canvas(area, window_region, event):
    x, y = _mouse_in_region(event, window_region)
    if not (0 <= x < window_region.width and 0 <= y < window_region.height):
        return False
    for region in area.regions:
        if region.type == 'WINDOW' or region.width <= 1 or region.height <= 1:
            continue
        x, y = _mouse_in_region(event, region)
        if 0 <= x < region.width and 0 <= y < region.height:
            return False
    return True


_overlay_handle = None
_drag = None
_editor = None
_canvas_inputs = {}
_reuse_picker = None
_uv_outlines = {}
_group_fill_cache = {}
LASSO_BADGES = {
    'REPLACE': ('○', (0.95, 0.78, 0.35, 1)),
    'ADD': ('+', (0.34, 0.92, 0.52, 1)),
    'SUBTRACT': ('−', (1, 0.42, 0.39, 1)),
    'INTERSECT': ('∩', (0.49, 0.76, 1, 1)),
}
OVERLAP_COLORS = (
    ("湖蓝", (0.21, 0.88, 0.98, 1)), ("橙色", (1, 0.53, 0.12, 1)),
    ("紫色", (0.68, 0.38, 0.98, 1)), ("青碧", (0.10, 0.75, 0.57, 1)),
    ("粉色", (1, 0.38, 0.75, 1)), ("蓝色", (0.30, 0.53, 1, 1)),
    ("棕色", (0.71, 0.46, 0.27, 1)), ("浅紫", (0.82, 0.71, 1, 1)),
    ("银白", (0.94, 0.95, 1, 1)),
)


def _modifier_mode(event):
    if event.shift and event.alt:
        return 'INTERSECT'
    if event.shift:
        return 'ADD'
    return 'SUBTRACT' if event.alt else 'REPLACE'


class ATLAS_OT_create_region(AtlasOperator, bpy.types.Operator):
    bl_idname = "texture_atlas.create_region"
    bl_label = "创建选取"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = _settings(context)
        if not any(row.image for row in settings.texture_rows):
            return self.fail(context, AtlasError("请先添加源贴图。"))
        _new_region(settings)
        settings.result = ""
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}


class ATLAS_OT_lasso(AtlasOperator, bpy.types.Operator):
    bl_idname = "texture_atlas.lasso"
    bl_label = "创建选取"
    bl_options = {'REGISTER', 'UNDO'}
    edit: BoolProperty(options={'SKIP_SAVE'})

    @classmethod
    def description(cls, context, properties):
        return "编辑当前选取轮廓" if properties.edit else "使用自由套索创建选取"

    def invoke(self, context, event):
        global _drag
        try:
            if _drag is not None or _editor is not None:
                raise AtlasError("已有画布操作进行中，请先结束。")
            self.area = context.area
            _show_sources(context)
            self.canvas = context.space_data.image
            if not self.canvas or not self.canvas.get('source_tiles'):
                raise AtlasError("请先添加源贴图。")
            self.tiles = json.loads(self.canvas['source_tiles'])
            self.edges = None
            self.fill = None
            self.target_uid = ""
            self.changed = False
            self.path = []
            self.cursor = None
            self.mode = _modifier_mode(event)
            settings = _settings(context)
            if self.edit:
                if not 0 <= settings.region_index < len(settings.regions):
                    raise AtlasError("请先选择要修改的选区。")
                region = settings.regions[settings.region_index]
                self.target_uid = region.uid
                self.edges = project.source_polygon(region)
                if self.edges is None and not region.pending:
                    rect = project.source_rect(region)
                    self.edges = polygon_edges(np.array([(rect.x, rect.y), (rect.right, rect.y),
                                                         (rect.right, rect.top), (rect.x, rect.top)]))
                if self.edges is not None:
                    tile = next((tile for tile in self.tiles if tile[0] == region.image.name), None)
                    if tile is None:
                        raise AtlasError("当前选区的源贴图不在画布上。")
                    _, (x, y, width, height), size = tile
                    self.edges = self.edges * (np.array([width, height]) / size) + (x, y)
                    self.fill = selection.fill_triangles(self.edges)
            _drag = self
            context.window_manager.modal_handler_add(self)
            self.area.header_text_set("左键套索  ·  Shift 加选  ·  Alt 减选  ·  Shift+Alt 交集  ·  Enter 确认  ·  Esc 取消")
            self.area.tag_redraw()
        except AtlasError as exc:
            return self.fail(context, exc)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        region = _window_region(self.area)
        if ((event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS') or not region or _drag is None
                or self.area.type != 'IMAGE_EDITOR' or self.area.spaces.active.image != self.canvas):
            self.cancel(context)
            return {'CANCELLED'}
        point = _mouse_in_region(event, region)
        inside = _over_canvas(self.area, region, event)
        self.cursor = point if inside else None
        if not self.path:
            self.mode = _modifier_mode(event)
        if event.type in {'MOUSEMOVE', 'LEFT_SHIFT', 'RIGHT_SHIFT', 'LEFT_ALT', 'RIGHT_ALT'}:
            region.tag_redraw()
        uv = region.view2d.region_to_view(*point)
        if not self.path and event.type in {'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            if not self.changed:
                self.report({'INFO'}, "先圈选或调整轮廓，再按 Enter。")
                return {'RUNNING_MODAL'}
            return self._confirm(context)
        if event.type == 'LEFTMOUSE' and event.value == 'PRESS' and inside:
            self.path[:] = [uv]
            self.tip = uv
            self.area.tag_redraw()
            return {'RUNNING_MODAL'}
        if self.path:
            end = uv
            if event.type == 'MOUSEMOVE':
                self.tip = end
                last = region.view2d.view_to_region(*self.path[-1], clip=False)
                if math.dist(point, last) >= 2:
                    self.path.append(end)
            if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
                path = self.path + [end]
                self.path.clear()
                points = np.round(np.asarray(path) * tuple(self.canvas.size), 3)
                try:
                    stroke = polygon_edges(_lasso_points(points))
                    if self.edges is None and self.mode in {'SUBTRACT', 'INTERSECT'}:
                        raise AtlasError("请先圈出初始选区。")
                    if self.edges is not None and not len(self.edges):
                        if self.mode in {'SUBTRACT', 'INTERSECT'}:
                            return {'RUNNING_MODAL'}
                        self.edges = None
                    self.edges = selection.combine(self.edges, stroke, self.mode)
                    self.fill = selection.fill_triangles(self.edges) if len(self.edges) else None
                    self.changed = True
                except (AtlasError, RuntimeError) as exc:
                    self.report({'WARNING'}, str(exc))
                self.area.tag_redraw()
            return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'}

    def _confirm(self, context):
        if not self.changed:
            self.cancel(context)
            return {'CANCELLED'}
        if not len(self.edges):
            self.report({'WARNING'}, "选区为空，请重新圈选或按 Esc 取消。")
            return {'RUNNING_MODAL'}
        settings = _settings(context)
        region = next((item for item in settings.regions if item.uid == self.target_uid), None)
        if self.target_uid and region is None:
            self.cancel(context)
            return {'CANCELLED'}
        try:
            slices = self._tile_slices()
            if not slices:
                raise AtlasError("套索没有覆盖任何贴图。")
            if region and region.image in slices:
                slices = {region.image: slices.pop(region.image)} | slices
            jobs = []
            copied_images = set()
            completed_faces = 0
            for image, edges in slices.items():
                if image in copied_images:
                    continue
                existing = region if region and (region.image == image or (region.pending and not jobs)) else None
                members = _aligned_uv_members(settings, existing, image)
                if existing and not existing.pending:
                    copied_images.update(member.image for member in members if member != existing)
                completed, count = (edges, 0) if settings.group_uv_faces else _complete_uv_edges(
                    settings, edges, image, members)
                jobs.append((image, existing, members, _outline_rect(completed, image), completed))
                completed_faces += count
        except (AtlasError, RuntimeError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'RUNNING_MODAL'}
        for image, existing, members, rect, completed in jobs:
            target = existing or _new_region(settings, image, rect)
            if not existing and region and region.mode in {'LOCK', 'EXCLUDE'} and not region.reuse:
                target.mode = region.mode
            target.image = image
            target.pending = False
            _save_uv_outline(settings, [target, *(member for member in members if member != target)],
                             rect, completed)
        settings.source = jobs[0][0]
        if completed_faces:
            self.report({'INFO'}, f"已自动补齐 {completed_faces} 个 UV 面。")
        self.cancel(context)
        return {'FINISHED'}

    def _tile_slices(self):
        slices = {}
        canvas_points = self.edges.reshape(-1, 2)
        lo, hi = canvas_points.min(axis=0), canvas_points.max(axis=0)
        for name, (x, y, width, height), size in self.tiles:
            if x >= hi[0] or y >= hi[1] or x + width <= lo[0] or y + height <= lo[1]:
                continue
            image = bpy.data.images.get(name)
            if image is None:
                continue
            tile = polygon_edges(np.array([(x, y), (x+width, y), (x+width, y+height),
                                           (x, y+height)], dtype=float))
            clipped = selection.combine(self.edges, tile, 'INTERSECT')
            if len(clipped):
                local = (clipped - (x, y)) * (np.array(size) / (width, height))
                slices[image] = np.clip(local, (0, 0), size)
        return slices

    def cancel(self, context):
        global _drag
        _drag = None
        self.area.header_text_set(None)
        self.area.tag_redraw()


def _lasso_points(points):
    keep = np.r_[True, np.any(np.diff(points, axis=0), axis=1)]
    points = points[keep]
    if len(points) > 1 and np.array_equal(points[0], points[-1]):
        points = points[:-1]
    x, y = points.T
    if len(points) < 3 or abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) < 2:
        raise AtlasError("请圈出一个有面积的套索区域。")
    return points


class ATLAS_OT_remove_region(bpy.types.Operator):
    bl_idname = "texture_atlas.remove_region"
    bl_label = "移除选区记录"
    bl_options = {'REGISTER', 'UNDO'}
    index: IntProperty(default=-1, options={'SKIP_SAVE'})

    def execute(self, context):
        settings = _settings(context)
        index = self.index if self.index >= 0 else settings.region_index
        if not 0 <= index < len(settings.regions):
            return {'CANCELLED'}
        uid = settings.regions[index].uid
        for other in settings.regions:
            if other.reuse == uid:
                other.reuse = ""
        for i, placement in enumerate(settings.placements):
            if placement.uid == uid:
                settings.placements.remove(i)
                break
        settings.regions.remove(index)
        if settings.region_index >= index:
            settings.region_index = min(index, len(settings.regions) - 1)
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}


def _is_source_canvas(context):
    return (context.area and context.area.type == 'IMAGE_EDITOR' and context.region
            and context.region.type == 'WINDOW' and context.space_data.image
            and context.space_data.image.get('source_tiles') and not _drag and not _editor)


def _pick_region(context, event):
    image = context.space_data.image
    cw, ch = image.size
    u, v = context.region.view2d.region_to_view(*_mouse_in_region(event, context.region))
    x, y = u*cw, v*ch
    for name, (tx, ty, tw, th), (w, h) in json.loads(image['source_tiles']):
        if not (tx <= x < tx + tw and ty <= y < ty + th):
            continue
        px, py = (x-tx)*w/tw, (y-ty)*h/th
        regions = _settings(context).regions
        for index in range(len(regions)-1, -1, -1):
            region = regions[index]
            if region.pending or not region.image or region.image.name != name:
                continue
            rect = project.source_rect(region)
            if rect.x <= px <= rect.right and rect.y <= py <= rect.top:
                shape = project.source_polygon(region)
                if shape is None or point_membership(np.array([[px, py]]), shape)[0][0]:
                    return index
        break
    return -1


class ATLAS_OT_canvas_input(bpy.types.Operator):
    bl_idname = "texture_atlas.canvas_input"
    bl_label = "画布选区操作"

    def invoke(self, context, event):
        self.area = context.area
        self.area_id = self.area.as_pointer()
        _canvas_inputs[self.area_id] = self
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        try:
            space = self.area.spaces.active
            valid = (self.area.type == 'IMAGE_EDITOR' and space.image
                     and space.image.get('source_tiles')
                     and _canvas_inputs.get(self.area_id) is self)
        except ReferenceError:
            valid = False
        if not valid:
            self.cancel(context)
            return {'CANCELLED'}
        if (_drag or _editor or _reuse_picker or context.area != self.area
                or event.type not in {'LEFTMOUSE', 'DEL', 'E'}):
            return {'PASS_THROUGH'}
        region = _window_region(self.area)
        if not region or not _over_canvas(self.area, region, event):
            return {'PASS_THROUGH'}
        if event.type == 'DEL' and event.value == 'PRESS':
            bpy.ops.texture_atlas.remove_region()
            return {'RUNNING_MODAL'}
        if event.type == 'E' and event.value == 'PRESS' and not (event.ctrl or event.shift or event.alt or event.oskey):
            settings = _settings(context)
            if 0 <= settings.region_index < len(settings.regions):
                bpy.ops.texture_atlas.lasso('INVOKE_DEFAULT', edit=True)
                return {'RUNNING_MODAL'}
        if event.type == 'LEFTMOUSE' and event.value in {'PRESS', 'DOUBLE_CLICK'}:
            with context.temp_override(region=region):
                index = _pick_region(context, event)
            settings = _settings(context)
            settings.region_index = index
            self.area.tag_redraw()
            if index >= 0:
                settings.source = settings.regions[index].image
                if event.value == 'DOUBLE_CLICK':
                    bpy.ops.texture_atlas.lasso('INVOKE_DEFAULT', edit=True)
                return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'}

    def cancel(self, context):
        if _canvas_inputs.get(self.area_id) is self:
            _canvas_inputs.pop(self.area_id)


def _reuse_candidates(regions, source):
    return [region for region in regions
            if region.uid != source.uid and region.mode != 'EXCLUDE' and not region.reuse
            and (region.width, region.height) == (source.width, source.height)]


class ATLAS_OT_set_reuse(bpy.types.Operator):
    bl_idname = "texture_atlas.set_reuse"
    bl_label = "设为复用目标"
    bl_options = {'REGISTER', 'UNDO'}
    uid: StringProperty(options={'SKIP_SAVE'})

    def execute(self, context):
        settings = _settings(context)
        if not 0 <= settings.region_index < len(settings.regions):
            return {'CANCELLED'}
        region = settings.regions[settings.region_index]
        if self.uid:
            if not any(target.uid == self.uid for target in _reuse_candidates(settings.regions, region)):
                self.report({'ERROR'}, "请选择另一个同尺寸的保留选区。")
                return {'CANCELLED'}
            if any(other.reuse == region.uid for other in settings.regions):
                self.report({'ERROR'}, "当前选区已被其他选区复用。请先调整这些选区的复用目标。")
                return {'CANCELLED'}
            region.mode = 'EXCLUDE'
        region.reuse = self.uid
        if self.uid:
            region.overlap_color = 0
        return {'FINISHED'}


class ATLAS_MT_reuse(bpy.types.Menu):
    bl_idname = "ATLAS_MT_texture_reuse"
    bl_label = "选择同尺寸保留区"

    def draw(self, context):
        settings = _settings(context)
        source = settings.regions[settings.region_index]
        candidates = _reuse_candidates(settings.regions, source)
        if candidates:
            self.layout.operator("texture_atlas.pick_reuse", text="在画布上点选目标", icon='EYEDROPPER')
        if not candidates:
            self.layout.label(text=f"没有 {source.width} × {source.height} 的保留区")
        for region in candidates:
            self.layout.operator("texture_atlas.set_reuse",
                                 text=project.region_label(region)).uid = region.uid


class ATLAS_OT_pick_reuse(AtlasOperator, bpy.types.Operator):
    bl_idname = "texture_atlas.pick_reuse"
    bl_label = "在画布上点选复用目标"
    bl_options = {'REGISTER'}
    pick_color: BoolProperty(options={'SKIP_SAVE'})

    def invoke(self, context, event):
        global _reuse_picker
        settings = _settings(context)
        if not 0 <= settings.region_index < len(settings.regions):
            return {'CANCELLED'}
        _show_sources(context)
        self.area = context.area
        self.source_uid = settings.regions[settings.region_index].uid
        _reuse_picker = self
        self.area.header_text_set(("点击有颜色的重叠选区  ·  Esc 取消" if self.pick_color
                                   else "点击要保留的同尺寸选区  ·  Esc 取消"))
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            self.cancel(context)
            return {'CANCELLED'}
        if (event.type != 'LEFTMOUSE' or event.value != 'PRESS'
                or context.area != self.area or not _is_source_canvas(context)
                or not _over_canvas(self.area, context.region, event)):
            return {'PASS_THROUGH'}
        index = _pick_region(context, event)
        settings = _settings(context)
        source_index = next((i for i, region in enumerate(settings.regions)
                             if region.uid == self.source_uid), -1)
        if source_index < 0:
            self.cancel(context)
            return {'CANCELLED'}
        source = settings.regions[source_index]
        if self.pick_color:
            target = settings.regions[index] if index >= 0 else None
            color = _reuse_groups(settings.regions).get(target.reuse or target.uid, 0) if target else 0
            if not color:
                self.report({'INFO'}, "请点选一个已经标色的重叠选区。")
                return {'RUNNING_MODAL'}
            settings.region_index = source_index
            try:
                message = _request_overlap_color(settings, source, color)
            except AtlasError as exc:
                self.report({'WARNING'}, str(exc))
                return {'RUNNING_MODAL'}
            self.report({'INFO'}, message)
            bpy.ops.ed.undo_push(message="拾取重叠颜色")
            self.cancel(context)
            return {'FINISHED'}
        if index < 0 or not any(candidate.uid == settings.regions[index].uid
                                for candidate in _reuse_candidates(settings.regions, source)):
            self.report({'INFO'}, "请选择另一块同尺寸的保留选区。")
            return {'RUNNING_MODAL'}
        settings.region_index = source_index
        result = bpy.ops.texture_atlas.set_reuse(uid=settings.regions[index].uid)
        self.cancel(context)
        return result

    def cancel(self, context):
        global _reuse_picker
        _reuse_picker = None
        self.area.header_text_set(None)
        self.area.tag_redraw()


def _reuse_groups(regions):
    used = {region.reuse for region in regions if region.reuse}
    groups = {region.uid: region.overlap_color for region in regions
              if not region.reuse and region.overlap_color}
    available = (index for index in range(1, len(regions) + len(OVERLAP_COLORS) + 1)
                 if index not in groups.values())
    for region in regions:
        if region.uid in used and region.uid not in groups:
            groups[region.uid] = next(available)
    return groups


def _assign_overlap_color(regions, source, color):
    groups = _reuse_groups(regions)
    target_uid = next((uid for uid, value in groups.items() if value == color), None)
    if source.reuse == target_uid or source.uid == target_uid:
        if source.mode == 'PACK':
            source.mode = 'REUSE'
        return f"已在颜色组 {color}。"
    target = next((region for region in regions if region.uid == target_uid), None)
    members = [source] + [region for region in regions if region.reuse == source.uid]
    if target and not target.pending and any(not region.pending and
            (region.width, region.height) != (target.width, target.height) for region in members):
        raise AtlasError(f"当前选区 {source.width} × {source.height}，目标「{target.name}」"
                         f"为 {target.width} × {target.height}。复用需要相同尺寸。")
    for region in regions:
        if region.uid in groups:
            region.overlap_color = groups[region.uid]
    if target:
        for region in members:
            if region.mode == 'PACK':
                region.mode = 'REUSE'
            region.reuse = target.uid
            region.overlap_color = 0
    else:
        source.reuse = ""
        source.overlap_color = color
        if source.mode == 'PACK':
            source.mode = 'REUSE'
    return f"已复用「{target.name}」。" if target else f"已设为颜色组 {color} 的主选区。"


def _can_copy_reuse_outline(regions, source, target):
    if (not target or source == target or source.pending or target.pending
            or not source.image or not target.image or source.image == target.image):
        return False
    return (tuple(source.image.size) == tuple(target.image.size)
            and min(target.image.size) > 0
            and not any(other.reuse == source.uid for other in regions))


def _request_overlap_color(settings, source, color):
    target_uid = next((uid for uid, value in _reuse_groups(settings.regions).items()
                       if value == color), None)
    target = next((region for region in settings.regions if region.uid == target_uid), None)
    if _can_copy_reuse_outline(settings.regions, source, target):
        previous = project.source_rect(source)
        source.x, source.y, source.width, source.height = project.source_rect(target).as_list()
        try:
            message = _assign_overlap_color(settings.regions, source, color)
        except AtlasError:
            source.x, source.y, source.width, source.height = previous.as_list()
            raise
        source.polygon = target.polygon
        _forget_placement(settings, source)
        return message
    return _assign_overlap_color(settings.regions, source, color)


def _forget_placement(settings, region):
    for index, placement in enumerate(settings.placements):
        if placement.uid == region.uid:
            settings.placements.remove(index)
            break


def _region_edges(region):
    edges = project.source_polygon(region)
    if edges is not None:
        return edges
    rect = project.source_rect(region)
    return polygon_edges(np.array([(rect.x, rect.y), (rect.right, rect.y),
                                   (rect.right, rect.top), (rect.x, rect.top)], dtype=float))


def _outline_rect(edges, image):
    corners = edges.reshape(-1, 2)
    lo = np.maximum(0, np.floor(corners.min(axis=0) + 0.0001).astype(int))
    hi = np.minimum(image.size, np.ceil(corners.max(axis=0) - 0.0001).astype(int))
    if np.any(lo >= hi):
        raise AtlasError("选区太小，请扩大轮廓。")
    return Rect(*map(int, [*lo, *(hi - lo)]))


def _aligned_uv_members(settings, source, image):
    if source is None:
        return []
    owner = source.reuse or source.uid
    group = [r for r in settings.regions if (r.uid == owner or r.reuse == owner) and not r.pending]
    original = project.source_rect(source)
    if any(not r.image or tuple(r.image.size) != tuple(image.size)
           or (not source.pending and project.source_rect(r) != original) for r in group):
        return [source]
    return group


def _complete_uv_edges(settings, edges, image, members):
    rect = _outline_rect(edges, image)
    additions = []
    for source_image in {image, *(member.image for member in members if member.image)}:
        others = [_region_edges(r) for r in settings.regions if r.image == source_image and not r.pending
                  and r not in members]
        for points in project.bound_uv_faces(settings, source_image):
            if (np.any(points.max(axis=0) <= (rect.x, rect.y))
                    or np.any(points.min(axis=0) >= (rect.right, rect.top))):
                continue
            face = polygon_edges(points)
            if (project.contains_face(edges, points)
                    or not selection.intersects_face(edges, face)
                    or any(project.contains_face(other, points) for other in others)):
                continue
            additions.append(face)
    if not additions:
        return edges, 0
    return selection.include_faces(edges, additions), len(additions)


def _save_uv_outline(settings, members, rect, edges):
    polygon = json.dumps(edges.tolist(), separators=(",", ":"))
    for member in members:
        if project.source_rect(member) != rect:
            _forget_placement(settings, member)
        member.x, member.y, member.width, member.height = rect.as_list()
        member.polygon = polygon


def _is_generated_delete(region):
    return region.generated_complement and region.mode == 'EXCLUDE' and not region.reuse


def _delete_other_areas(settings):
    active = (settings.regions[settings.region_index].uid
              if 0 <= settings.region_index < len(settings.regions) else "")
    images = {row.image for row in settings.texture_rows if row.image}
    if not images:
        raise AtlasError("请先添加源贴图。")
    drawn = {image: [] for image in images}
    generated = {}
    for region in settings.regions:
        if region.image not in images or region.pending:
            continue
        if _is_generated_delete(region):
            generated[region.image] = region
        else:
            drawn[region.image].append(_region_edges(region))
    updates = {}
    for image, outlines in drawn.items():
        width, height = project.image_dimensions(image)
        bounds = np.array([(0, 0), (width, 0), (width, height), (0, height)], dtype=float)
        uncovered = polygon_edges(bounds)
        if outlines:
            covered = selection.include_faces(None, outlines)
            if len(covered):
                uncovered = selection.combine(uncovered, covered, 'SUBTRACT')
        if len(uncovered):
            updates[image] = (_outline_rect(uncovered, image), uncovered)
    for index in reversed(range(len(settings.regions))):
        region = settings.regions[index]
        if _is_generated_delete(region) and (
                region.image not in updates or generated.get(region.image) != region):
            settings.regions.remove(index)
    existing = {region.image: region for region in settings.regions if _is_generated_delete(region)}
    for image, (rect, outline) in updates.items():
        region = existing.get(image)
        if region is None:
            region = _new_region(settings, image, rect)
            region.name = f"{image.name} · 未圈选"
            region.generated_complement = True
            region.mode = 'EXCLUDE'
        _save_uv_outline(settings, [region], rect, outline)
    settings.region_index = next((i for i, region in enumerate(settings.regions) if region.uid == active), -1)
    return len(updates)


class ATLAS_OT_set_region_mode(AtlasOperator, bpy.types.Operator):
    bl_idname = "texture_atlas.set_region_mode"
    bl_label = "设置选区处理方式"
    bl_options = {'REGISTER', 'UNDO'}
    mode: EnumProperty(items=MODES, options={'SKIP_SAVE'})
    others: BoolProperty(options={'SKIP_SAVE'})

    @classmethod
    def description(cls, context, properties):
        if properties.others:
            return "为每张贴图未圈选的部分创建或更新删除区"
        return "设置当前选区的处理方式"

    def execute(self, context):
        settings = _settings(context)
        if self.others:
            try:
                count = _delete_other_areas(settings)
            except (AtlasError, RuntimeError) as exc:
                return self.fail(context, exc)
            settings.result = f"已更新 {count} 张贴图的未圈选区域"
        else:
            if not 0 <= settings.region_index < len(settings.regions):
                return {'CANCELLED'}
            region = settings.regions[settings.region_index]
            region.mode = self.mode
            if self.mode != 'EXCLUDE':
                region.generated_complement = False
            settings.result = ""
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}


def _group_color(index):
    return OVERLAP_COLORS[(index - 1) % len(OVERLAP_COLORS)][1]


def _color_icon(index):
    key = f"overlap_{index}"
    if key not in _thumbnails:
        icon = _thumbnails.new(key)
        rgba = np.array(_group_color(index), dtype=float)
        pixel = np.rint(rgba * 255).astype(np.uint8).view('<i4')[0].item()
        icon.icon_size = (16, 16)
        icon.icon_pixels = [pixel] * 256
    return _thumbnails[key].icon_id


class ATLAS_OT_set_overlap_color(AtlasOperator, bpy.types.Operator):
    bl_idname = "texture_atlas.set_overlap_color"
    bl_label = "设置重叠颜色"
    bl_options = {'REGISTER', 'UNDO'}
    index: IntProperty(min=0, options={'SKIP_SAVE'})

    def execute(self, context):
        settings = _settings(context)
        if not 0 <= settings.region_index < len(settings.regions):
            return {'CANCELLED'}
        region = settings.regions[settings.region_index]
        try:
            if self.index:
                self.report({'INFO'}, _request_overlap_color(settings, region, self.index))
            else:
                if any(other.reuse == region.uid for other in settings.regions):
                    raise AtlasError("请先移出该组的副选区。")
                region.mode = 'PACK'
                region.reuse = ""
                region.overlap_color = 0
        except AtlasError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        if context.area:
            context.area.tag_redraw()
        return {'FINISHED'}


def _draw_reuse(layout, settings, region):
    box = layout.box()
    row = box.row(align=True)
    row.label(text="复用颜色", icon='LINKED')
    row.operator("texture_atlas.pick_reuse", text="拾取", icon='EYEDROPPER').pick_color = True
    group = _reuse_groups(settings.regions).get(region.reuse or region.uid)
    if not group:
        box.label(text="选一个颜色建立或加入复用组")
    elif not region.reuse:
        count = sum(other.reuse == region.uid for other in settings.regions)
        box.label(text=f"主选区 · {count} 个副选区", icon_value=_color_icon(group))
    palette = box.grid_flow(columns=3, row_major=True, even_columns=True, align=True)
    for index, (name, _) in enumerate(OVERLAP_COLORS, 1):
        palette.operator("texture_atlas.set_overlap_color", text=name, icon_value=_color_icon(index),
                         depress=group == index).index = index
    if region.reuse or region.overlap_color:
        box.operator("texture_atlas.set_overlap_color", text="移出颜色组").index = 0
    if region.reuse:
        target = next((other for other in settings.regions if other.uid == region.reuse), None)
        box.label(text=f"副 → {target.name if target else '目标已移除'}")
        if target and target.image:
            box.label(text=target.image.name)
    for other in settings.regions:
        if other.reuse == region.uid:
            box.label(text=f"副 {other.name} → 主 {region.name}", icon='LINKED')
            if other.image:
                box.label(text=other.image.name)


def _preview(settings, plan, payload):
    old = settings.preview
    image = project.packed_preview("贴图重排 · 图集", payload)
    image['atlas_preview'] = True
    conflicts = project.layout_conflicts(plan.size, plan.layout, settings.padding)
    image['atlas_boxes'] = json.dumps(
        [[p.rect.as_list(), plan.regions[key].name,
          'ERROR' if key in conflicts else plan.regions[key].mode, key, p.angle]
         for key, p in plan.layout.items()], ensure_ascii=False)
    settings.preview = image
    settings.preview_signature = plan.signature
    if old and old.users == 0:
        bpy.data.images.remove(old)
    return image


def _store_layout(settings, plan):
    settings.placements.clear()
    for key, placement in plan.layout.items():
        if plan.regions[key].mode == 'LOCK':
            continue
        entry = settings.placements.add()
        entry.uid = key
        entry.x, entry.y, entry.width, entry.height = placement.rect.as_list()
        entry.turns = placement.turns
        entry.angle = placement.angle
        if plan.grouped:
            entry.crop_key = str(plan.crops[key].as_list())


def _transform(placement, mode, start, point, bounds):
    rect = placement.rect
    center_x, center_y = rect.x + rect.w / 2, rect.y + rect.h / 2
    if mode in {'G', 'DRAG'}:
        return Placement(Rect(round(rect.x + point[0] - start[0]),
                              round(rect.y + point[1] - start[1]), rect.w, rect.h),
                         placement.turns, placement.angle)
    if mode in {'R', 'R_BACK'}:
        return Placement(Rect(round(center_x - rect.h / 2), round(center_y - rect.w / 2),
                              rect.h, rect.w), (placement.turns + (1 if mode == 'R' else -1)) % 4,
                         placement.angle)
    if mode == 'ROTATE':
        before = math.atan2(start[1]-center_y, start[0]-center_x)
        after = math.atan2(point[1]-center_y, point[0]-center_x)
        return Placement(rect, placement.turns, (placement.angle + after - before) % math.tau)
    start_distance = math.hypot(start[0] - center_x, start[1] - center_y)
    if start_distance < 5:
        factor = 1 + (point[0] - start[0]) / max(16, rect.w / 2)
    else:
        factor = math.hypot(point[0] - center_x, point[1] - center_y) / start_distance
    factor = max(0, min(factor, bounds[0] / rect.w, bounds[1] / rect.h))
    w, h = max(1, round(rect.w * factor)), max(1, round(rect.h * factor))
    return Placement(Rect(round(center_x - w / 2), round(center_y - h / 2), w, h),
                     placement.turns, placement.angle)


def _layout_handles(placement, view, size):
    p = np.array([view.view_to_region(*point, clip=False) for point in placement.corners() / size])
    center = p.mean(axis=0)
    top = p[2:].mean(axis=0)
    vector = top - center
    rotation = top + vector * (20 / max(1, np.linalg.norm(vector)))
    return p, top, rotation


class ATLAS_OT_edit_layout(AtlasOperator, bpy.types.Operator):
    bl_idname = "texture_atlas.edit_layout"
    bl_label = "在画布编辑图集预览"
    bl_options = {'REGISTER', 'UNDO'}

    def invoke(self, context, event):
        global _editor
        try:
            if _editor or _drag:
                raise AtlasError("已有画布操作进行中。")
            if context.area.type != 'IMAGE_EDITOR':
                raise AtlasError("请在图像编辑器中编辑。")
            settings = _settings(context)
            self.plan = project.preflight(context, settings)
            if not settings.preview or settings.preview_signature != self.plan.signature:
                raise AtlasError("请先更新预览。")
            self.area = context.area
            self.area_id = self.area.as_pointer()
            self.selected = None
            self.mode = None
            self.original = None
            self.changed = False
            self.textures = {}
            self.polygon_triangles = {}
            self.preview_image = settings.preview
            self.preview_layout = self.plan.layout.copy()
            _show(context, settings.preview)
            _editor = self
            context.window_manager.modal_handler_add(self)
            self.area.header_text_set("拖角缩放  ·  拖顶部手柄旋转  ·  G 移动  ·  R 自由旋转  ·  S 缩放  ·  Enter 完成")
        except (AtlasError, RuntimeError) as exc:
            return self.fail(context, exc)
        return {'RUNNING_MODAL'}

    def _finish(self):
        global _editor
        _editor = None
        try:
            self.area.header_text_set(None)
            self.area.tag_redraw()
        except ReferenceError:
            pass
        return {'FINISHED'} if self.changed else {'CANCELLED'}

    def cancel(self, context):
        self._finish()

    def _commit(self, context):
        settings = _settings(context)
        if self.plan.layout[self.selected] == self.original:
            self.mode = None
            return
        previous = [(p.uid, p.x, p.y, p.width, p.height, p.turns, p.crop_key, p.angle)
                    for p in settings.placements]
        _store_layout(settings, self.plan)
        try:
            plan = project.preflight(context, settings)
            image = _preview(settings, plan, png_bytes(project.atlas_pixels(settings, plan)))
        except (AtlasError, RuntimeError, ValueError, OSError):
            settings.placements.clear()
            for uid, x, y, w, h, turns, crop_key, angle in previous:
                entry = settings.placements.add()
                entry.uid, entry.x, entry.y = uid, x, y
                entry.width, entry.height, entry.turns = w, h, turns
                entry.crop_key = crop_key
                entry.angle = angle
            self.plan.layout[self.selected] = self.original
            self.mode = None
            raise
        self.plan = plan
        self.preview_image = image
        self.preview_layout = plan.layout.copy()
        self.textures.clear()
        self.mode = None
        self.changed = True
        conflicts = project.layout_conflicts(plan.size, plan.layout, settings.padding)
        settings.result = "红框区域存在重叠、越界或边距冲突" if conflicts else "布局预览已更新"
        _show(context, image)

    def modal(self, context, event):
        try:
            return self._modal(context, event)
        except (AtlasError, RuntimeError, ValueError, OSError) as exc:
            self.fail(context, exc)
            return self._finish()
        except ReferenceError:
            return self._finish()

    def _modal(self, context, event):
        settings = _settings(context)
        if (self.area.type != 'IMAGE_EDITOR'
                or self.area.spaces.active.image != settings.preview):
            return self._finish()
        region = _window_region(self.area)
        if region is None:
            return self._finish()
        mouse = _mouse_in_region(event, region)
        inside = _over_canvas(self.area, region, event)
        u, v = region.view2d.region_to_view(*mouse)
        point = (u * self.plan.size[0], v * self.plan.size[1])
        pressed = event.value == 'PRESS'
        if pressed and event.type in {'ESC', 'RIGHTMOUSE'}:
            if self.mode:
                self.plan.layout[self.selected] = self.original
                self.mode = None
                self.area.tag_redraw()
                return {'RUNNING_MODAL'}
            return self._finish()
        if self.mode:
            if event.type == 'MOUSEMOVE':
                self.plan.layout[self.selected] = _transform(
                    self.original, self.mode, self.start, point, self.plan.size)
                self.area.tag_redraw()
            elif ((self.handle_drag and event.type == 'LEFTMOUSE' and event.value == 'RELEASE')
                  or (not self.handle_drag and pressed and event.type in {'LEFTMOUSE', 'RET', 'NUMPAD_ENTER'})):
                self._commit(context)
                self.area.tag_redraw()
            return {'RUNNING_MODAL'}
        if pressed and event.type in {'RET', 'NUMPAD_ENTER'}:
            return self._finish()
        if not inside:
            return {'PASS_THROUGH'}
        if pressed and event.type == 'LEFTMOUSE':
            if self.selected and self.plan.regions[self.selected].mode != 'LOCK':
                placement = self.plan.layout[self.selected]
                corners, _, rotation = _layout_handles(placement, region.view2d, self.plan.size)
                mode = ('ROTATE' if np.linalg.norm(rotation - mouse) <= 9 else
                        'S' if np.any(np.linalg.norm(corners - mouse, axis=1) <= 8) else None)
                if mode:
                    self.mode, self.start, self.original = mode, point, placement
                    self.handle_drag = True
                    return {'RUNNING_MODAL'}
            self.selected = None
            for key, placement in reversed(tuple(self.plan.layout.items())):
                rect = placement.rect
                px, py = placement.rotate(point, inverse=True)
                if rect.x <= px < rect.right and rect.y <= py < rect.top:
                    self.selected = key
                    if self.plan.regions[key].mode != 'LOCK':
                        self.mode, self.start, self.original = 'DRAG', point, placement
                        self.handle_drag = True
                    break
            self.area.tag_redraw()
            return {'RUNNING_MODAL'}
        if pressed and self.selected and event.type in {'G', 'R', 'S'}:
            if self.plan.regions[self.selected].mode == 'LOCK':
                self.report({'INFO'}, "保持不动的贴图块已锁定。")
            else:
                self.original = self.plan.layout[self.selected]
                self.start = point
                self.mode = 'ROTATE' if event.type == 'R' else event.type
                self.handle_drag = False
            self.area.tag_redraw()
            return {'RUNNING_MODAL'}
        return {'PASS_THROUGH'}


class ATLAS_OT_adjust_layout_piece(AtlasOperator, bpy.types.Operator):
    bl_idname = "texture_atlas.adjust_layout_piece"
    bl_label = "调整预览中的贴图块"
    action: EnumProperty(items=[('R', '左转 90°', ''), ('R_BACK', '右转 90°', ''),
                               ('LARGER', '放大 10%', ''), ('SMALLER', '缩小 10%', '')])

    def execute(self, context):
        editor = _editor
        if not editor or editor.area != context.area or not editor.selected or editor.mode:
            return {'CANCELLED'}
        key = editor.selected
        if editor.plan.regions[key].mode == 'LOCK':
            return {'CANCELLED'}
        editor.original = editor.plan.layout[key]
        rect = editor.original.rect
        center = (rect.x + rect.w/2, rect.y + rect.h/2)
        mode, point = self.action, center
        if mode in {'LARGER', 'SMALLER'}:
            step = max(16, rect.w/2) * (0.1 if mode == 'LARGER' else -0.1)
            mode, point = 'S', (center[0] + step, center[1])
        editor.plan.layout[key] = _transform(editor.original, mode, center, point, editor.plan.size)
        try:
            editor._commit(context)
        except (AtlasError, RuntimeError, ValueError, OSError) as exc:
            return self.fail(context, exc)
        context.area.tag_redraw()
        return {'FINISHED'}


class ATLAS_OT_process(AtlasOperator, bpy.types.Operator):
    bl_idname = "texture_atlas.process"
    bl_label = "处理图集"
    bl_options = {'REGISTER', 'UNDO'}
    action: EnumProperty(items=[('CHECK', '预检', ''), ('PREVIEW', '更新预览', ''),
                               ('CANCEL_PREVIEW', '取消预览', ''),
                               ('REPACK', '自动排布', ''), ('APPLY', '生成图集并同步 UV', '')])

    def execute(self, context):
        settings = _settings(context)
        image = None
        try:
            if self.action == 'CANCEL_PREVIEW':
                if _editor:
                    _editor._finish()
                preview = settings.preview
                _show_sources(context)
                settings.preview = None
                settings.preview_signature = ""
                if preview and preview.users == 0:
                    bpy.data.images.remove(preview)
                settings.result = "已取消预览"
                return {'FINISHED'}
            if _editor and self.action != 'CHECK':
                raise AtlasError("请按 Enter 结束画布编辑。")
            plan = project.preflight(context, settings, automatic=self.action == 'REPACK')
            settings.issue_object, settings.issue_index = None, -1
            settings.issue_candidates = ""
            if self.action in {'CHECK', 'APPLY'}:
                project.check_overlap_cuts(plan)
            area = sum(p.rect.w * p.rect.h for p in plan.layout.values())
            ratio = area / (plan.size[0] * plan.size[1])
            summary = (f"{len(plan.layout)} 块 / {plan.face_count} 个面 / "
                       f"矩形占用 {ratio:.1%}")
            if plan.protected_faces:
                summary = f"自动保留 {plan.protected_faces} 个面所需 UV · " + summary
            conflicts = project.layout_conflicts(plan.size, plan.layout, settings.padding)
            if self.action in {'APPLY', 'CHECK'} and conflicts:
                raise AtlasError("红框贴图块重叠、越界或边距不足，请在预览中调整。")
            if self.action == 'CHECK':
                settings.result = "预检通过 · " + summary
            else:
                if self.action == 'APPLY' and settings.preview_signature != plan.signature:
                    raise AtlasError("请先更新并检查当前图集预览。")
                payload = png_bytes(project.atlas_pixels(settings, plan))
                if self.action in {'PREVIEW', 'REPACK'}:
                    image = _preview(settings, plan, payload)
                    if self.action == 'REPACK':
                        settings.placements.clear()
                    settings.result = ("红框区域需调整 · " if conflicts else "预览 · ") + summary
                    if plan.cut_problems:
                        settings.issue_object, settings.issue_index = plan.cut_problems[0][:2]
                        settings.result = f"{len(plan.cut_problems)} 个面会丢失采样 · " + settings.result
                else:
                    image = project.packed_preview("Atlas · 已生成", payload)
                    project.apply_to_models(settings, plan, image)
                    settings.generated_image = image
                    settings.result = "已生成图集并同步模型 UV · " + summary
                _show(context, image)
        except (AtlasError, RuntimeError, ValueError, OSError) as exc:
            if image and image.users == 0:
                bpy.data.images.remove(image)
            return self.fail(context, exc)
        self.report({'INFO'}, settings.result)
        return {'FINISHED'}


class ATLAS_OT_locate(bpy.types.Operator):
    bl_idname = "texture_atlas.locate"
    bl_label = "选中首个问题面"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = _settings(context)
        obj, index = settings.issue_object, settings.issue_index
        if (context.mode != 'OBJECT' or not obj or not 0 <= index < len(obj.data.polygons)
                or context.view_layer.objects.get(obj.name) != obj):
            self.report({'WARNING'}, "请在物体模式定位仍在当前视图层中的问题面。")
            return {'CANCELLED'}
        for selected in context.selected_objects:
            selected.select_set(False)
        context.view_layer.objects.active = obj
        obj.hide_set(False)
        obj.select_set(True)
        obj.data.polygons.foreach_set('select', [False] * len(obj.data.polygons))
        obj.data.edges.foreach_set('select', [False] * len(obj.data.edges))
        obj.data.vertices.foreach_set('select', [False] * len(obj.data.vertices))
        obj.data.polygons[index].select = True
        context.tool_settings.mesh_select_mode = (False, False, True)
        bpy.ops.object.mode_set(mode='EDIT')
        return {'FINISHED'}


class ATLAS_OT_assign_face_group(AtlasOperator, bpy.types.Operator):
    bl_idname = "texture_atlas.assign_face_group"
    bl_label = "将所选面归入此组"
    bl_options = {'REGISTER', 'UNDO'}
    clear: BoolProperty(options={'SKIP_SAVE'})
    problem_target: StringProperty(options={'SKIP_SAVE'})

    def execute(self, context):
        settings = _settings(context)
        if self.problem_target:
            if context.mode != 'OBJECT' or not settings.group_uv_faces:
                return self.fail(context, AtlasError("请在物体模式重新预检。"))
            try:
                project.preflight(context, settings)
            except AtlasError as exc:
                problem = getattr(exc, "problem", None)
                if (problem != (settings.issue_object, settings.issue_index)
                        or self.problem_target not in getattr(exc, "candidates", ())):
                    return self.fail(context, exc)
            else:
                return self.fail(context, AtlasError("已没有需要指定归属的问题面。"))
            obj, index = problem
            mesh = project.source_mesh(settings, obj)
            self._store(settings, {(obj, index): mesh}, self.problem_target)
            settings.issue_object, settings.issue_index = None, -1
            settings.issue_candidates = ""
            settings.result = f"已指定 {obj.name} 面 #{index}，请重新预检。"
            self.report({'INFO'}, settings.result)
            return {'FINISHED'}
        if context.mode != 'EDIT_MESH':
            return self.fail(context, AtlasError("请先在网格编辑模式选面。"))
        region = (settings.regions[settings.region_index]
                  if 0 <= settings.region_index < len(settings.regions) else None)
        if not self.clear and (not region or region.pending or not region.image):
            return self.fail(context, AtlasError("请先选中目标套索选区。"))
        chosen = {}
        bindings = {(binding.obj, binding.slot): binding for binding in settings.bindings if binding.obj}
        for obj in context.objects_in_mode:
            mesh = project.source_mesh(settings, obj)
            bm = bmesh.from_edit_mesh(obj.data)
            bm.faces.index_update()
            for face in bm.faces:
                if not face.select or face.hide:
                    continue
                if not self.clear:
                    binding = bindings.get((obj, face.material_index)) or bindings.get((obj, -1))
                    if not binding or binding.image != region.image:
                        return self.fail(context, AtlasError("所选面必须使用目标选区的源贴图。"))
                    vertices = {vertex.index for vertex in face.verts}
                    if (face.index >= len(mesh.polygons)
                            or vertices != set(mesh.polygons[face.index].vertices)):
                        return self.fail(context, AtlasError("请先保存网格修改并退出编辑模式。"))
                chosen[obj, face.index] = mesh
        if not chosen:
            return self.fail(context, AtlasError("请先选中至少一个模型面。"))
        self._store(settings, chosen, "" if self.clear else region.uid)
        self.report({'INFO'}, f"已清除 {len(chosen)} 个面的手动分组。" if self.clear
                    else f"已将 {len(chosen)} 个面归入「{region.name}」。")
        return {'FINISHED'}

    @staticmethod
    def _store(settings, chosen, uid):
        for i in reversed(range(len(settings.face_groups))):
            entry = settings.face_groups[i]
            if (entry.obj, entry.index) in chosen:
                settings.face_groups.remove(i)
        if uid:
            for (obj, index), mesh in chosen.items():
                entry = settings.face_groups.add()
                entry.obj, entry.mesh, entry.index = obj, mesh, index
                entry.vertices = project.face_key(mesh.polygons[index])
                entry.region_uid = uid


def _region_list_columns(row):
    columns = row.split(factor=0.32, align=True)
    name = columns.column()
    details = columns.column().split(factor=0.47, align=True)
    return name, details.column(), details.column()


class ATLAS_UL_regions(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        name, status, reuse = _region_list_columns(row)
        name.label(text=item.name)
        label = next(label for key, label, _ in MODES if key == item.mode)
        status.label(text="待绘制" if item.pending else label)
        group = _reuse_groups(data.regions).get(item.reuse or item.uid)
        if group:
            reuse.label(text=f"{group}组{'副' if item.reuse else '主'}", icon_value=_color_icon(group))
        else:
            reuse.label(text="—")
        row.operator("texture_atlas.remove_region", text="", icon='X').index = index


class ATLAS_UL_bindings(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname):
        row = layout.row(align=True)
        slot = "全部" if item.slot == -1 else str(item.slot)
        row.label(text=f"{item.obj.name if item.obj else '缺少对象'} [{slot}]")
        row.label(text=item.image.name if item.image else "缺少贴图")


_thumbnails = None


def _texture_sources(settings):
    sources = {}
    for binding in settings.bindings:
        if binding.image and binding.obj:
            sources.setdefault(binding.image, set()).add(binding.obj)
    for region in settings.regions:
        if region.image:
            sources.setdefault(region.image, set())
    if settings.source and settings.source not in (settings.preview, settings.generated_image):
        sources.setdefault(settings.source, set())
    return sources


def _thumbnail_icon(image):
    key = str(image.session_uid)
    if key in _thumbnails:
        return _thumbnails[key].icon_id
    try:
        source = project.read_pixels(image)
        height, width = source.shape[:2]
        size = 64
        ratio = size / max(width, height)
        w, h = max(1, round(width * ratio)), max(1, round(height * ratio))
        x = ((np.arange(w) + 0.5) * width / w).astype(int)
        y = ((np.arange(h) + 0.5) * height / h).astype(int)
        rgba = np.zeros((size, size, 4), dtype=np.uint8)
        left, bottom = (size - w) // 2, (size - h) // 2
        rgba[bottom:bottom+h, left:left+w] = source[y[:, None], x]
        preview = _thumbnails.new(key)
        preview.image_size = (size, size)
        preview.image_pixels = rgba.view('<i4').ravel().tolist()
        return preview.icon_id
    except (ValueError, TypeError, RuntimeError, OSError):
        if key in _thumbnails:
            del _thumbnails[key]
        return 0


class ATLAS_PT_panel(bpy.types.Panel):
    bl_label = "贴图重排与 UV 同步"
    bl_space_type = 'IMAGE_EDITOR'
    bl_region_type = 'UI'
    bl_category = "贴图重排"

    def draw(self, context):
        layout = self.layout
        s = _settings(context)
        texture_rows.draw(layout, context, s, _thumbnail_icon)

        box = layout.box()
        heading = box.row(align=True)
        heading.label(text=f"UV 选区 · {len(s.regions)} 个", icon='SELECT_SET')
        showing_uv = context.scene.session_uid in _uv_outlines
        heading.operator("texture_atlas.toggle_uv_outline",
                         text="UV 已显示" if showing_uv else "显示 UV",
                         icon='HIDE_OFF' if showing_uv else 'HIDE_ON', depress=showing_uv)
        selected_region = s.regions[s.region_index] if 0 <= s.region_index < len(s.regions) else None
        actions = box.row(align=True)
        actions.operator("texture_atlas.create_region", text="创建选区", icon='ADD')
        edit_row = actions.row(align=True)
        edit_row.enabled = selected_region is not None
        edit_row.operator("texture_atlas.lasso",
                          text="绘制选区" if selected_region and selected_region.pending else "编辑选区",
                          icon='GREASEPENCIL').edit = True
        header = box.row(align=True)
        for column, label in zip(_region_list_columns(header), ("选区", "重排状态", "复用分组")):
            column.label(text=label)
        header.label(text="", icon='BLANK1')
        box.template_list("ATLAS_UL_regions", "", s, "regions", s, "region_index", rows=3, maxrows=6)
        if selected_region:
            r = selected_region
            mode = r.mode
            modes = box.grid_flow(row_major=True, columns=4, even_columns=True, align=True)
            for key, label, _ in MODES:
                modes.operator("texture_atlas.set_region_mode", text=label, depress=mode == key).mode = key
            modes.label(text="")
            modes.label(text="")
            delete_other = modes.row()
            delete_other.enabled = any(source.image for source in s.texture_rows)
            delete_other.operator("texture_atlas.set_region_mode", text="删除其它").others = True
            modes.label(text="")
            if mode == 'REUSE' or r.reuse or r.overlap_color:
                _draw_reuse(box, s, r)
            if s.group_uv_faces and context.mode == 'EDIT_MESH':
                tools = box.row(align=True)
                tools.operator("texture_atlas.assign_face_group")
                tools.operator("texture_atlas.assign_face_group", text="清除指定").clear = True
        else:
            row = box.row()
            row.enabled = any(source.image for source in s.texture_rows)
            row.operator("texture_atlas.set_region_mode", text="删除其它").others = True

        box = layout.box()
        box.label(text="排布与生成", icon='UV')
        row = box.row(align=True)
        row.prop(s, "atlas_width")
        row.prop(s, "atlas_height")
        box.prop(s, "show_layout_options", emboss=False,
                 icon='TRIA_DOWN' if s.show_layout_options else 'TRIA_RIGHT')
        if s.show_layout_options:
            options = box.column(align=True)
            options.prop(s, "group_uv_faces")
            row = options.row(align=True)
            row.prop(s, "padding")
            row.prop(s, "dilation")
            options.prop(s, "rotate")
            options.prop(s, "shrink")
            options.prop(s, "fill_atlas")
            options.prop(s, "quality")
        row = box.row(align=True)
        row.operator("texture_atlas.process", text="预检").action = 'CHECK'
        row.operator("texture_atlas.process", text="更新预览").action = 'PREVIEW'
        if s.preview:
            row.operator("texture_atlas.process", text="取消预览").action = 'CANCEL_PREVIEW'
            row.operator("texture_atlas.show", text="", icon='HIDE_OFF').preview = True
            row = box.row(align=True)
            row.operator("texture_atlas.edit_layout", text="在画布编辑")
            if _editor and _editor.area == context.area:
                tools = box.column(align=True)
                key = _editor.selected
                tools.enabled = bool(key and not _editor.mode and _editor.plan.regions[key].mode != 'LOCK')
                for actions in ((('LARGER', '放大 10%'), ('SMALLER', '缩小 10%')),
                                (('R', '左转 90°'), ('R_BACK', '右转 90°'))):
                    controls = tools.row(align=True)
                    for action, label in actions:
                        controls.operator("texture_atlas.adjust_layout_piece", text=label).action = action
            if s.placements:
                row.operator("texture_atlas.process", text="重新自动排布").action = 'REPACK'
        if s.issue_object:
            box.operator("texture_atlas.locate", icon='ERROR')
            if context.mode == 'OBJECT' and s.group_uv_faces and s.issue_candidates:
                candidates = set(json.loads(s.issue_candidates))
                for region in s.regions:
                    if region.uid in candidates:
                        box.operator("texture_atlas.assign_face_group",
                                     text=f"面 #{s.issue_index} → {region.name}").problem_target = region.uid

        box.separator()
        generate = box.row()
        generate.scale_y = 1.2
        generate.operator("texture_atlas.process", text="生成图集并同步 UV").action = 'APPLY'
        if s.result:
            box.label(text=s.result.split(" / ")[0])


@lru_cache(maxsize=80)
def _selection_fill(raw):
    return selection.fill_triangles(project._polygon_edges(raw))


def _group_fill_geometry(context, settings):
    if not settings.group_uv_faces or context.mode != 'OBJECT':
        return {}
    key = context.scene.session_uid
    signature = (
        tuple((r.uid, r.image, project.source_rect(r), r.polygon, r.mode, r.reuse, r.pending)
              for r in settings.regions),
        tuple((b.obj, b.obj.data if b.obj and b.obj.type == 'MESH' else None,
               b.image, b.slot, b.uv_name, b.override_image) for b in settings.bindings),
        tuple((f.obj, f.index, f.region_uid) for f in settings.face_groups),
    )
    cached = _group_fill_cache.get(key)
    if cached and cached[0] == signature:
        return cached[1]
    fills = {}
    try:
        crops, masks = project.preflight(context, settings, geometry_only=True)
    except (AtlasError, RuntimeError):
        _group_fill_cache[key] = (signature, fills)
        return fills
    for region in settings.regions:
        crop = crops[region.uid]
        mask = masks.get(region.reuse or region.uid)
        if region.mode == 'EXCLUDE' and not region.reuse:
            continue
        if mask is None:
            rectangles = [(crop.x, crop.y, crop.right, crop.top)]
        else:
            previous = {}
            rectangles = []
            transitions = np.diff(mask, axis=1, prepend=False, append=False)
            for y, row in enumerate(transitions):
                current = {}
                for left, right in np.flatnonzero(row).reshape(-1, 2):
                    span = (left, right)
                    current[span] = previous.pop(span, y)
                rectangles.extend((crop.x+left, crop.y+start, crop.x+right, crop.y+y)
                                  for (left, right), start in previous.items())
                previous = current
            rectangles.extend((crop.x+left, crop.y+start, crop.x+right, crop.top)
                              for (left, right), start in previous.items())
        fills[region.uid] = np.asarray([
            point for x, y, right, top in rectangles
            for point in ((x, y), (right, y), (right, top), (x, y), (right, top), (x, top))
        ], dtype=float).reshape(-1, 2)
    _group_fill_cache[key] = (signature, fills)
    return fills


@bpy.app.handlers.persistent
def _invalidate_group_fill(scene, depsgraph):
    if any(update.is_updated_geometry and isinstance(update.id, (bpy.types.Mesh, bpy.types.Object))
           for update in depsgraph.updates):
        _group_fill_cache.pop(scene.session_uid, None)


class ATLAS_OT_toggle_uv_outline(AtlasOperator, bpy.types.Operator):
    bl_idname = "texture_atlas.toggle_uv_outline"
    bl_label = "显示 UV 选区"
    bl_description = "显示绑定模型与 LOD 合并后的 UV 外轮廓"

    def execute(self, context):
        key = context.scene.session_uid
        if key in _uv_outlines:
            _uv_outlines.pop(key)
            context.area.tag_redraw()
            return {'FINISHED'}
        if _drag or _editor or _reuse_picker:
            return self.fail(context, AtlasError("请先结束当前画布操作。"))
        settings = _settings(context)
        images = {row.image for row in settings.texture_rows if row.image}
        outlines = {}
        try:
            for image in images & {binding.image for binding in settings.bindings if binding.obj}:
                faces = [polygon_edges(points) for points in project.bound_uv_faces(settings, image)]
                if faces:
                    outlines[image.session_uid] = selection.include_faces(None, faces).reshape(-1, 2)
            if not any(len(outline) for outline in outlines.values()):
                raise AtlasError("请先给贴图绑定带 UV 的模型。")
            _show_sources(context)
        except (AtlasError, RuntimeError) as exc:
            return self.fail(context, exc)
        _uv_outlines[key] = outlines
        context.area.tag_redraw()
        return {'FINISHED'}


def _draw_overlay():
    context = bpy.context
    space = context.space_data
    if not space or not space.image or not context.region:
        return
    settings = _settings(context)
    image = space.image
    width, height = image.size
    if not width or not height:
        return
    view = context.region.view2d
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    editing = _editor and _editor.area_id == context.area.as_pointer() and image == settings.preview

    def stroke(points, color, kind='LINE_STRIP'):
        if len(points) < 2:
            return
        corners = np.asarray(points, dtype=np.float32) * view_scale + view_origin
        shader.bind()
        shader.uniform_float("color", color)
        batch_for_shader(shader, kind, {"pos": corners}).draw(shader)

    view_origin = np.array(view.view_to_region(0, 0, clip=False), dtype=np.float32)
    view_scale = np.array(view.view_to_region(1, 1, clip=False), dtype=np.float32) - view_origin

    def fill(points, color):
        if len(points) < 3:
            return
        blend = gpu.state.blend_get()
        depth_test = gpu.state.depth_test_get()
        gpu.state.depth_test_set('NONE')
        gpu.state.blend_set('ALPHA')
        try:
            shader.bind()
            shader.uniform_float("color", color)
            corners = np.asarray(points, dtype=np.float32) * view_scale + view_origin
            batch_for_shader(shader, 'TRIS', {"pos": corners}).draw(shader)
        finally:
            gpu.state.blend_set(blend)
            gpu.state.depth_test_set(depth_test)

    def label_at(u, v, label, color):
        px, py = view.view_to_region(u, v, clip=False)
        if -120 <= px <= context.region.width and -16 <= py <= context.region.height + 16:
            blf.size(0, 13)
            blf.color(0, *color)
            blf.position(0, px + 4, py - 15, 0)
            blf.draw(0, label)

    def outline(x0, y0, x1, y1, color, label=""):
        stroke(((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)), color)
        if label:
            label_at(x0, y1, label, color)

    uv_outlines = _uv_outlines.get(context.scene.session_uid)
    show_uv = bool(uv_outlines) and image not in {settings.preview, settings.generated_image}
    tiles = {}
    if 'source_tiles' in image:
        for name, (x, y, w, h), size in json.loads(image['source_tiles']):
            tiles[name] = (x, y, w/size[0], h/size[1])
            if show_uv:
                label_at(x/width, (y+h)/height, name, (0.85, 0.85, 0.85, 1))
            else:
                outline(x/width, y/height, (x+w)/width, (y+h)/height,
                        (0.27, 0.66, 1, 1) if settings.source and settings.source.name == name
                        else (0.7, 0.7, 0.7, 1), name)
    groups = _reuse_groups(settings.regions)
    group_fills = _group_fill_geometry(context, settings) if tiles or any(
        region.image == image for region in settings.regions) else {}
    outlines, anchors, fills, labels = {}, {}, {}, []
    active = settings.regions[settings.region_index] if 0 <= settings.region_index < len(settings.regions) else None
    for region in settings.regions:
        if region.image and (region.image == image or region.image.name in tiles):
            if _drag and _drag.area == context.area and region.uid == _drag.target_uid:
                continue
            rect = project.source_rect(region)
            group = groups.get(region.reuse or region.uid)
            color = _group_color(group) if group else COLORS[region.mode]
            x, y, sx, sy = tiles.get(region.image.name, (0, 0, 1, 1))
            polygon = project.source_polygon(region)
            edges = polygon if polygon is not None else polygon_edges(np.array([
                (rect.x, rect.y), (rect.right, rect.y), (rect.right, rect.top), (rect.x, rect.top)]))
            points = (edges.reshape(-1, 2) * (sx, sy) + (x, y)) / (width, height)
            outlines.setdefault(color, []).append(points)
            if region.uid in group_fills:
                interior = group_fills[region.uid]
            elif polygon is not None:
                interior = _selection_fill(region.polygon)
            else:
                corners = edges[:, 0]
                interior = corners[[0, 1, 2, 0, 2, 3]]
            tint = (*color[:3], 0.28 if region == active else 0.18)
            fills.setdefault(tint, []).append((interior * (sx, sy) + (x, y)) / (width, height))
            top_left = ((x+rect.x*sx)/width, (y+rect.top*sy)/height)
            anchors[region.uid] = ((x+(rect.x+rect.w/2)*sx)/width,
                                   (y+(rect.y+rect.h/2)*sy)/height)
            if region == active:
                margin = 3
                if group:
                    labels.append((*top_left, f"{group}组 {'副' if region.reuse else '主'} · {region.name}", color))
                else:
                    labels.append((*top_left, region.name, (1, 1, 1, 1)))
                center = np.array(anchors[region.uid])
                corners = np.array([(top_left[0], top_left[1]),
                                    (top_left[0] + rect.w*sx/width, top_left[1]),
                                    (top_left[0] + rect.w*sx/width, top_left[1]-rect.h*sy/height),
                                    (top_left[0], top_left[1]-rect.h*sy/height)])
                corners += np.sign(corners-center) * margin / np.maximum(view_scale, 1)
                if not show_uv:
                    stroke(np.vstack((corners, corners[:1])), (1, 1, 1, 1))
            elif group:
                labels.append((*top_left, f"{group}组 {'副' if region.reuse else '主'}", color))
    for tint, paths in fills.items():
        fill(np.concatenate(paths), tint)
    for color, paths in outlines.items():
        stroke(np.concatenate(paths), color, 'LINES')
    for entry in labels:
        label_at(*entry)
    if show_uv:
        for name, transform in (tiles or {image.name: (0, 0, 1, 1)}).items():
            source_image = bpy.data.images.get(name)
            edges = uv_outlines.get(source_image.session_uid) if source_image else None
            if edges is not None and len(edges):
                x, y, sx, sy = transform
                stroke((edges * (sx, sy) + (x, y)) / (width, height), (1, 1, 1, 1), 'LINES')
    if active and active.uid in anchors:
        for region in settings.regions:
            if region.reuse and region.uid in anchors and region.reuse in anchors and (
                    active.uid in (region.uid, region.reuse)):
                start, end = np.array(anchors[region.uid]), np.array(anchors[region.reuse])
                color = _group_color(groups[region.reuse])
                delta = (end-start)*view_scale
                distance = np.linalg.norm(delta)
                if distance > 8:
                    direction = delta/distance
                    perpendicular = np.array([-direction[1], direction[0]])
                    left = end+(-direction*12+perpendicular*5)/np.maximum(view_scale, 1)
                    right = end+(-direction*12-perpendicular*5)/np.maximum(view_scale, 1)
                    stroke((start, end, left, end, right), color)
    if editing:
        plan = _editor.plan
        if _editor.mode:
            _draw_live_layout(view, _editor, shader)
        conflicts = project.layout_conflicts(plan.size, plan.layout, settings.padding)
        for key, placement in plan.layout.items():
            rect = placement.rect
            region = plan.regions[key]
            color = COLORS['ERROR' if key in conflicts else region.mode]
            if key == _editor.selected and key not in conflicts:
                color = (1, 1, 1, 1)
            vertices = placement.corners() / (width, height)
            stroke(np.vstack((vertices, vertices[:1])), color)
            label_at(*vertices[3], region.name, color)
            if key == _editor.selected and region.mode != 'LOCK':
                corners, top, handle = _layout_handles(placement, view, plan.size)
                shader.bind()
                shader.uniform_float("color", color)
                batch_for_shader(shader, 'LINES', {"pos": (top, handle)}).draw(shader)
                points = []
                for x, y in (*corners, handle):
                    square = ((x-4, y-4), (x+4, y-4), (x+4, y+4), (x-4, y+4))
                    points.extend(square[i] for i in (0, 1, 2, 0, 2, 3))
                batch_for_shader(shader, 'TRIS', {"pos": points}).draw(shader)
    elif image == settings.preview and 'atlas_boxes' in image:
        for (x, y, w, h), name, mode, _, *extra in json.loads(image['atlas_boxes']):
            placement = Placement(Rect(x, y, w, h), angle=extra[0] if extra else 0)
            vertices = placement.corners() / (width, height)
            stroke(np.vstack((vertices, vertices[:1])), COLORS[mode])
            label_at(*vertices[3], name, COLORS[mode])
    if _drag and context.area == _drag.area and image == _drag.canvas:
        if _drag.edges is not None and len(_drag.edges):
            if _drag.fill is not None:
                fill(_drag.fill / (width, height), (1, 0.82, 0.4, 0.25))
            points = _drag.edges.reshape(-1, 2) / (width, height)
            stroke(points, (1, 1, 1, 1), 'LINES')
        if _drag.path:
            stroke(_drag.path + [_drag.tip] + _drag.path[:1], LASSO_BADGES[_drag.mode][1])
        if _drag.cursor:
            glyph, color = LASSO_BADGES[_drag.mode]
            x, y = _drag.cursor
            blf.size(0, 19)
            blf.enable(0, blf.SHADOW)
            blf.shadow(0, 3, 0.02, 0.02, 0.02, 1)
            blf.color(0, *color)
            blf.position(0, x + 12, y - 20, 0)
            blf.draw(0, glyph)
            blf.disable(0, blf.SHADOW)


def _draw_live_layout(view, editor, solid):
    plan = editor.plan
    width, height = plan.size
    corners = ((0, 0), (1, 0), (1, 1), (0, 1))
    triangles = ((0, 1, 2), (0, 2, 3))
    positions = [(*view.view_to_region(u, v, clip=False), 0.0) for u, v in corners]
    solid.bind()
    solid.uniform_float("color", (0.20, 0.20, 0.20, 1.0))
    batch_for_shader(solid, 'TRIS', {"pos": positions}, indices=triangles).draw(solid)
    shader = gpu.shader.from_builtin('IMAGE')
    previous_blend = gpu.state.blend_get()
    try:
        gpu.state.blend_set('ALPHA')
        for key in sorted(plan.layout, key=lambda key: key == editor.selected):
            placement = plan.layout[key]
            target = placement.rect
            bounds = placement.bounds
            if not bounds.overlaps(Rect(0, 0, width, height)):
                continue
            region = plan.regions[key]
            source = plan.crops[key]
            sw, sh = region.image.size
            masked = key in plan.masks
            texture_image = editor.preview_image if masked else region.image
            texture = editor.textures.get(texture_image)
            if texture is None:
                texture = gpu.texture.from_image(texture_image)
                editor.textures[texture_image] = texture
            polygon = None if plan.grouped else project.source_polygon(region)
            positions, tex_coords = [], []
            if polygon is None:
                indices = triangles
                for (u, v), (x, y) in zip(corners, placement.corners()):
                    positions.append((*view.view_to_region(x / width, y / height, clip=False), 0.0))
                    a, b = ((u, v), (v, 1-u), (1-u, 1-v), (1-v, u))[placement.turns]
                    if masked:
                        old = editor.preview_layout[key]
                        a, b = ((a, b), (1-b, a), (1-a, 1-b), (b, 1-a))[old.turns]
                        old_point = old.rotate((old.rect.x + a*old.rect.w, old.rect.y + b*old.rect.h))
                        tex_coords.append(tuple(old_point / (width, height)))
                    else:
                        tex_coords.append(((source.x + a*source.w)/sw, (source.y + b*source.h)/sh))
            else:
                coordinates = editor.polygon_triangles.get(key)
                if coordinates is None:
                    coordinates = selection.fill_triangles(polygon)
                    editor.polygon_triangles[key] = coordinates
                if not len(coordinates):
                    continue
                projected = placement.project(coordinates, source, plan.size)
                positions = [(*view.view_to_region(u, v, clip=False), 0.0) for u, v in projected]
                tex_coords = coordinates / (sw, sh)
                indices = None
            shader.bind()
            shader.uniform_sampler("image", texture)
            attributes = {"pos": positions, "texCoord": tex_coords}
            batch_for_shader(shader, 'TRIS', attributes, indices=indices).draw(shader)
    finally:
        gpu.state.blend_set(previous_blend)


def enable_overlay():
    global _overlay_handle, _thumbnails
    _thumbnails = bpy.utils.previews.new()
    _overlay_handle = bpy.types.SpaceImageEditor.draw_handler_add(_draw_overlay, (), 'WINDOW', 'POST_PIXEL')
    bpy.app.timers.register(texture_rows.redraw_on_selection_change, persistent=True)
    bpy.app.handlers.depsgraph_update_post.append(_invalidate_group_fill)


def disable_overlay():
    global _overlay_handle, _drag, _editor, _thumbnails
    if _editor:
        _editor._finish()
    _canvas_inputs.clear()
    _uv_outlines.clear()
    _group_fill_cache.clear()
    if _invalidate_group_fill in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_invalidate_group_fill)
    refresh = getattr(texture_rows, "redraw_on_selection_change", None)
    if refresh and bpy.app.timers.is_registered(refresh):
        bpy.app.timers.unregister(refresh)
        texture_rows._window_selections.clear()
    if _overlay_handle is not None:
        bpy.types.SpaceImageEditor.draw_handler_remove(_overlay_handle, 'WINDOW')
    _overlay_handle = _drag = None
    if _thumbnails is not None:
        bpy.utils.previews.remove(_thumbnails)
        _thumbnails = None


CLASSES = (
    AtlasRegion, AtlasBinding, AtlasPlacement, AtlasApplied, AtlasFaceGroup, *texture_rows.CLASSES,
    AtlasSettings, ATLAS_OT_bind,
    ATLAS_OT_pick_image,
    ATLAS_OT_remove_binding, ATLAS_OT_show, ATLAS_OT_create_region, ATLAS_OT_lasso,
    ATLAS_OT_remove_region, ATLAS_OT_canvas_input, ATLAS_OT_pick_reuse,
    ATLAS_OT_set_overlap_color, ATLAS_OT_set_region_mode, ATLAS_OT_toggle_uv_outline, ATLAS_OT_assign_face_group,
    ATLAS_OT_set_reuse, ATLAS_MT_reuse, ATLAS_OT_edit_layout, ATLAS_OT_adjust_layout_piece,
    ATLAS_OT_process, ATLAS_OT_locate, ATLAS_UL_regions,
    ATLAS_UL_bindings, ATLAS_PT_panel,
)
