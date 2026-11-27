bl_info = {
    "name": "贴图重排与 UV 同步",
    "author": "Codex",
    "version": (1, 0, 0),
    "blender": (4, 4, 0),
    "location": "Image Editor > Sidebar > 贴图重排",
    "description": "手动指定贴图区域并打包，一键同步静态模型 UV",
    "category": "UV",
}

from importlib import reload
import sys

import bpy


def _unregister_ui(module):
    module.disable_overlay()
    rows = getattr(module, "texture_rows", None)
    if rows is not None:
        restore = rows.restore_rows
        handlers = bpy.app.handlers.load_post
        if restore in handlers:
            handlers.remove(restore)
        if bpy.app.timers.is_registered(restore):
            bpy.app.timers.unregister(restore)
    if hasattr(bpy.types.Scene, "texture_atlas"):
        del bpy.types.Scene.texture_atlas
    for cls in reversed(module.CLASSES):
        if cls.is_registered:
            bpy.utils.unregister_class(cls)


# Blender may reload the package while retaining its imported submodules.
previous_ui = sys.modules.get(f"{__name__}.ui")
if previous_ui is not None:
    _unregister_ui(previous_ui)

# A failed upgrade can leave dependencies cached even if the UI did not load.
for component in ("core", "selection", "project", "texture_rows"):
    module = sys.modules.get(f"{__name__}.{component}")
    if module is not None:
        reload(module)
if previous_ui is not None:
    reload(previous_ui)

from . import ui


def register():
    _unregister_ui(ui)
    try:
        for cls in ui.CLASSES:
            bpy.utils.register_class(cls)
        bpy.types.Scene.texture_atlas = bpy.props.PointerProperty(type=ui.AtlasSettings)
        restore = ui.texture_rows.restore_rows
        bpy.app.handlers.load_post.append(restore)
        # The add-on installer restricts access to scenes until register() returns.
        bpy.app.timers.register(restore)
        ui.enable_overlay()
    except Exception:
        _unregister_ui(ui)
        raise


def unregister():
    _unregister_ui(ui)


if __name__ == "__main__":
    register()
