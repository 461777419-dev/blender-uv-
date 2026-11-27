"""Persistent source textures and their model bindings."""

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, IntProperty, PointerProperty, StringProperty

from .core import AtlasError
from . import project


def get_row(settings, index):
    if not 0 <= index < len(settings.texture_rows):
        raise AtlasError("贴图栏已移除。")
    return settings.texture_rows[index]


def can_pick(row, image):
    settings = row.id_data.texture_atlas
    if image == row.image:
        return True
    if image in {settings.preview, settings.generated_image, settings.source_canvas} or image.file_format != 'PNG':
        return False
    return not any(other.image == image for other in settings.texture_rows)


def _activate_image(row, context):
    if row.image:
        row.id_data.texture_atlas.source = row.image
        if context.area and context.area.type == 'IMAGE_EDITOR' and context.scene == row.id_data:
            from .ui import _show_sources
            _show_sources(context)


class AtlasTextureRow(bpy.types.PropertyGroup):
    image: PointerProperty(name="拾取贴图", type=bpy.types.Image, poll=can_pick,
                           update=_activate_image)
    object_pick: PointerProperty(name="拾取模型", type=bpy.types.Object,
                                 poll=lambda self, obj: obj.type == 'MESH')
    show_binding_tools: BoolProperty(name="更多")
    advanced: BoolProperty(name="绑定选项")
    slot: IntProperty(name="材质槽", description="-1 表示全部槽位", min=-1, default=-1)
    uv_name: StringProperty(name="源 UV 层", description="留空使用渲染 UV 层")
    override_image: BoolProperty(name="使用此贴图替代原材质贴图")


def add_source(settings, image):
    if image and not any(row.image == image for row in settings.texture_rows):
        row = settings.texture_rows.add()
        row.image = image


@persistent
def restore_rows(_=None):
    for scene in bpy.data.scenes:
        settings = scene.texture_atlas
        previous = settings.source
        for ref in (*settings.bindings, *settings.regions):
            add_source(settings, ref.image)
        if previous and previous not in {settings.preview, settings.generated_image}:
            add_source(settings, previous)
        settings.source = previous


def _binding_entries(settings):
    entries = {}
    for index, binding in enumerate(settings.bindings):
        entries.setdefault(binding.image, []).append((index, binding))
    return entries


class ATLAS_OT_add_texture_row(bpy.types.Operator):
    bl_idname = "texture_atlas.add_texture_row"
    bl_label = "添加贴图栏"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        context.scene.texture_atlas.texture_rows.add()
        return {'FINISHED'}


class ATLAS_OT_remove_texture_row(bpy.types.Operator):
    bl_idname = "texture_atlas.remove_texture_row"
    bl_label = "移除此贴图栏及关联设置"
    bl_options = {'REGISTER', 'UNDO'}
    index: IntProperty(options={'SKIP_SAVE'})

    def invoke(self, context, event):
        settings = context.scene.texture_atlas
        row = get_row(settings, self.index)
        if row.image and (any(b.image == row.image for b in settings.bindings)
                          or any(r.image == row.image for r in settings.regions)):
            return context.window_manager.invoke_confirm(
                self, event, title="移除贴图栏？", message="同时移除此栏的模型绑定和选区。")
        return self.execute(context)

    def execute(self, context):
        settings = context.scene.texture_atlas
        row = get_row(settings, self.index)
        image = row.image
        if image:
            for index in reversed(range(len(settings.bindings))):
                if settings.bindings[index].image == image:
                    settings.bindings.remove(index)
            removed = set()
            for index in reversed(range(len(settings.regions))):
                if settings.regions[index].image == image:
                    removed.add(settings.regions[index].uid)
                    settings.regions.remove(index)
            for region in settings.regions:
                if region.reuse in removed:
                    region.reuse = ""
            for index in reversed(range(len(settings.placements))):
                if settings.placements[index].uid in removed:
                    settings.placements.remove(index)
            settings.region_index = max(0, min(settings.region_index, len(settings.regions) - 1))
            if settings.source == image:
                settings.source = None
        settings.texture_rows.remove(self.index)
        from .ui import _show_sources
        _show_sources(context)
        return {'FINISHED'}


def _find_bindings(context, settings, image):
    existing = {(b.obj, b.slot): b for b in settings.bindings}
    scanned_materials = {}
    count = 0
    for obj in context.scene.objects:
        if obj.type != 'MESH' or obj.get(project.OUTPUT_TAG):
            continue
        data = project.source_mesh(settings, obj)
        materials = (tuple(slot.material for slot in obj.material_slots)
                     if data == obj.data else tuple(data.materials))
        for index, material in enumerate(materials):
            if (obj, index) in existing or (obj, -1) in existing or not material:
                continue
            if material not in scanned_materials:
                nodes = project.material_texture_nodes(material)
                scanned_materials[material] = bool(nodes) and all(
                    project.same_image(node.image, image) for node in nodes)
            if not scanned_materials[material]:
                continue
            binding = settings.bindings.add()
            binding.obj, binding.image, binding.slot = obj, image, index
            count += 1
    return count


class ATLAS_OT_texture_models(bpy.types.Operator):
    bl_idname = "texture_atlas.texture_models"
    bl_label = "查找贴图模型"
    bl_options = {'REGISTER', 'UNDO'}
    index: IntProperty(options={'SKIP_SAVE'})
    select_bound: BoolProperty(options={'SKIP_SAVE'})
    binding_index: IntProperty(default=-1, options={'SKIP_SAVE'})

    @classmethod
    def description(cls, context, properties):
        return ("在场景中选中已绑定模型" if properties.select_bound
                else "查找引用此贴图的材质槽并加入列表")

    def execute(self, context):
        settings = context.scene.texture_atlas
        row = get_row(settings, self.index)
        if not row.image:
            self.report({'WARNING'}, "请先拾取贴图。")
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            self.report({'WARNING'}, "请先切换到物体模式。")
            return {'CANCELLED'}
        if self.select_bound:
            objects = {b.obj for b in settings.bindings if b.image == row.image and b.obj}
            if self.binding_index >= 0:
                if self.binding_index >= len(settings.bindings):
                    return {'CANCELLED'}
                binding = settings.bindings[self.binding_index]
                objects = {binding.obj} & objects
            visible = [obj for obj in context.view_layer.objects
                       if obj in objects and obj.visible_get(view_layer=context.view_layer)
                       and not obj.hide_select]
            if visible:
                for obj in context.selected_objects:
                    obj.select_set(False)
                for obj in visible:
                    obj.select_set(True)
                context.view_layer.objects.active = visible[0]
            self.report({'INFO'}, f"已选中 {len(visible)} / {len(objects)} 个绑定模型。")
        else:
            count = _find_bindings(context, settings, row.image)
            message = f"已找到并添加 {count} 个材质槽。" if count else "没有找到新的材质引用，可手动拾取模型。"
            self.report({'INFO'}, message)
        return {'FINISHED'}


_window_selections = {}


def redraw_on_selection_change():
    current = {}
    for window in bpy.context.window_manager.windows:
        areas = [area for area in window.screen.areas if area.type == 'IMAGE_EDITOR'
                 and area.spaces.active.show_region_ui]
        if not areas:
            continue
        layer = window.view_layer
        settings = window.scene.texture_atlas
        selected = frozenset(binding.obj.session_uid for binding in settings.bindings
                             if binding.obj and layer.objects.get(binding.obj.name) == binding.obj
                             and binding.obj.select_get(view_layer=layer))
        active = layer.objects.active
        signature = (window.scene.session_uid, selected, active.session_uid if active else 0)
        key = window.as_pointer()
        current[key] = signature
        if _window_selections.get(key) != signature:
            for area in areas:
                area.tag_redraw()
    _window_selections.clear()
    _window_selections.update(current)
    return 0.2


def draw(layout, context, settings, thumbnail_icon):
    entries = _binding_entries(settings)
    selected = set(context.selected_objects or ())
    active = context.view_layer.objects.active
    region_images = {r.image for r in settings.regions}
    box = layout.box()
    heading = box.row(align=True)
    count = sum(bool(row.image) for row in settings.texture_rows)
    heading.label(text=f"贴图列表 · {count} 张")
    if count:
        heading.operator("texture_atlas.show", text="", icon='IMAGE_DATA')
    heading.operator("texture_atlas.add_texture_row", text="添加贴图", icon='ADD')
    textures = box.column(align=True)
    current_index = next((index for index, source in enumerate(settings.texture_rows)
                          if source.image and source.image == settings.source), None)
    for index, source in enumerate(settings.texture_rows):
        image = source.image
        if not image:
            _draw_picker(textures, source, index, remove=True)
            continue

        if current_index is None:
            current_index = index
        bindings = entries.get(image, ())
        info = textures.row(align=True)
        icon = thumbnail_icon(image)
        if icon:
            info.template_icon(icon_value=icon, scale=1.4)
        else:
            info.label(text="", icon='IMAGE_DATA')
        models = {b.obj for _, b in bindings if b.obj}
        details = info.split(factor=0.78, align=True)
        details.operator("texture_atlas.show", text=image.name,
                         depress=index == current_index).image_name = image.name
        details.label(text=str(len(models)),
                      icon='RESTRICT_SELECT_OFF' if models & selected else 'OBJECT_DATA')
        info.operator("texture_atlas.remove_texture_row", text="", icon='X').index = index

    if current_index is None:
        return
    source = settings.texture_rows[current_index]
    bindings = entries.get(source.image, ())
    box.separator()
    current = box.box()
    heading = current.row(align=True)
    heading.label(text="当前贴图的绑定模型")
    if bindings:
        select = heading.operator("texture_atlas.texture_models", text="", icon='RESTRICT_SELECT_OFF')
        select.index, select.select_bound = current_index, True
        models = current.column(align=True)
        for binding_index, binding in bindings:
            _draw_model_binding(models, current_index, binding_index, binding, selected, active)
    else:
        current.label(text="尚未绑定模型")

    actions = current.row(align=True)
    actions.operator("texture_atlas.texture_models", text="查找绑定").index = current_index
    actions.operator("texture_atlas.bind", text="加入所选").row_index = current_index
    actions.prop(source, "show_binding_tools", toggle=True,
                 icon='TRIA_DOWN' if source.show_binding_tools else 'TRIA_RIGHT')
    if source.show_binding_tools:
        _draw_binding_tools(current, source, current_index)
        if not bindings and source.image not in region_images:
            _draw_picker(current, source, current_index)


def _draw_picker(card, source, index, remove=False):
    line = card.row(align=True)
    line.prop(source, "image", text="")
    line.operator("texture_atlas.pick_image", text="", icon='EYEDROPPER').row_index = index
    if remove:
        line.operator("texture_atlas.remove_texture_row", text="", icon='X').index = index


def _draw_model_binding(card, index, binding_index, binding, selected, active):
    line = card.row(align=True)
    label = binding.obj.name if binding.obj else "缺少对象"
    if binding.slot >= 0:
        label += f" [{binding.slot}]"
    icon = 'RADIOBUT_ON' if binding.obj and binding.obj == active else 'OBJECT_DATA'
    button = line.operator("texture_atlas.texture_models", text=label, icon=icon,
                           depress=binding.obj in selected)
    button.index, button.select_bound, button.binding_index = index, True, binding_index
    line.operator("texture_atlas.remove_binding", text="", icon='X').index = binding_index


def _draw_binding_tools(card, source, index):
    line = card.row(align=True)
    line.prop(source, "object_pick", text="")
    op = line.operator("texture_atlas.bind", text="加入")
    op.row_index, op.picked = index, True
    card.prop(source, "advanced", emboss=False,
              icon='TRIA_DOWN' if source.advanced else 'TRIA_RIGHT')
    if source.advanced:
        card.prop(source, "slot")
        card.prop(source, "uv_name")
        card.prop(source, "override_image")


CLASSES = (AtlasTextureRow, ATLAS_OT_add_texture_row, ATLAS_OT_remove_texture_row,
           ATLAS_OT_texture_models)
