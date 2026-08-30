import asyncio
import importlib.util
import inspect
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch


ROOT = Path(__file__).resolve().parents[1]
COMFYUI_ROOT = ROOT.parents[1]
sys.path.insert(0, str(COMFYUI_ROOT))


def load_package():
    spec = importlib.util.spec_from_file_location(
        "comfyui_sopro_tts",
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    return package


PACKAGE = load_package()
NODES = sys.modules["comfyui_sopro_tts.nodes"]


class FakeModel:
    def __init__(self):
        self.device = torch.device("cpu")
        self.sample_rate = 24000
        self.reference_call = None
        self.synthesis_call = None
        self.stream_call = None

    def prepare_reference(self, **kwargs):
        self.reference_call = kwargs
        return "encoded-reference"

    def synthesize(self, text, **kwargs):
        self.synthesis_call = (text, kwargs)
        return torch.tensor([0.25, -0.25])

    def stream(self, text, **kwargs):
        self.stream_call = (text, kwargs)
        yield torch.tensor([0.1, 0.2])
        yield torch.tensor([0.3])


class NodeTests(unittest.TestCase):
    def test_extension_registers_three_nodes(self):
        extension = asyncio.run(PACKAGE.comfy_entrypoint())
        node_list = asyncio.run(extension.get_node_list())
        self.assertEqual(
            node_list,
            [NODES.SoproLoadModel, NODES.SoproPrepareReference, NODES.SoproSynthesize],
        )

    def test_schemas_finalize_and_match_execute_signatures(self):
        node_ids = set()
        for node in (NODES.SoproLoadModel, NODES.SoproPrepareReference, NODES.SoproSynthesize):
            schema = node.define_schema()
            schema.finalize()
            schema.validate()
            self.assertNotIn(schema.node_id, node_ids)
            node_ids.add(schema.node_id)
            execute_parameters = set(inspect.signature(node.execute).parameters)
            self.assertEqual({item.id for item in schema.inputs}, execute_parameters)

    def test_prepare_reference_mixes_audio_batch_and_channels(self):
        model = FakeModel()
        waveform = torch.arange(24, dtype=torch.float32).reshape(2, 2, 6)
        result = NODES.SoproPrepareReference.execute(
            model,
            {"waveform": waveform, "sample_rate": 48000},
            12.5,
            7,
        )
        self.assertEqual(result.result, ("encoded-reference",))
        self.assertTrue(
            torch.equal(model.reference_call["ref_audio"], waveform.mean(dim=(0, 1)))
        )
        self.assertEqual(model.reference_call["sample_rate"], 48000)
        self.assertEqual(model.reference_call["seconds"], 12.5)

    def test_offline_synthesis_returns_comfy_audio(self):
        model = FakeModel()
        result = NODES.SoproSynthesize.execute(
            model,
            "reference",
            "Hello",
            "auto",
            "offline",
            42,
            0.8,
            0.9,
            25,
            2,
            30.0,
            0.4,
            64,
        )
        audio = result.result[0]
        self.assertEqual(tuple(audio["waveform"].shape), (1, 1, 2))
        self.assertEqual(audio["waveform"].dtype, torch.float32)
        self.assertEqual(audio["sample_rate"], 24000)
        self.assertIsNone(model.synthesis_call[1]["lang"])

    def test_streaming_synthesis_joins_chunks(self):
        model = FakeModel()
        result = NODES.SoproSynthesize.execute(
            model,
            "reference",
            "Bonjour",
            "fr",
            "streaming",
            42,
            0.8,
            0.9,
            25,
            2,
            30.0,
            0.4,
            64,
        )
        audio = result.result[0]
        self.assertTrue(
            torch.allclose(audio["waveform"], torch.tensor([[[0.1, 0.2, 0.3]]]))
        )
        self.assertEqual(model.stream_call[1]["lang"], "fr")
        self.assertEqual(model.stream_call[1]["chunk_frames"], 64)

    def test_loader_passes_model_options(self):
        loaded = object()
        factory = mock.Mock(return_value=loaded)
        fake_sopro = mock.Mock(from_pretrained=factory)
        with mock.patch.object(NODES, "_SoproTTS", fake_sopro):
            result = NODES.SoproLoadModel.execute(
                " local-model ", "cpu", "int8", " revision-id "
            )
        self.assertEqual(result.result, (loaded,))
        factory.assert_called_once_with(
            "local-model",
            device=torch.device("cpu"),
            revision="revision-id",
            quantization="int8",
        )


if __name__ == "__main__":
    unittest.main()
