from .nodes import SceneExtension


async def comfy_entrypoint():
    return SceneExtension()
