from comfy_api.latest import ComfyExtension, io

from .nodes import SoproLoadModel, SoproPrepareReference, SoproSynthesize


class SoproTTSExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [SoproLoadModel, SoproPrepareReference, SoproSynthesize]


async def comfy_entrypoint() -> SoproTTSExtension:
    return SoproTTSExtension()


__all__ = ["comfy_entrypoint"]
