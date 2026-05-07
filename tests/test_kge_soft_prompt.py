from types import SimpleNamespace

import torch
import torch.nn as nn

from kge_module import TrafficRegulationKGE
from kge_soft_prompt import build_kge_generation_kwargs


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(20, 16)

    @property
    def device(self):
        return self.embedding.weight.device

    @property
    def dtype(self):
        return self.embedding.weight.dtype

    def get_input_embeddings(self):
        return self.embedding


def test_build_kge_generation_kwargs_prepends_soft_tokens():
    model = DummyModel()
    kge_module = TrafficRegulationKGE(kge_dim=8, llm_hidden_size=16)
    inputs = SimpleNamespace(
        input_ids=torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
        attention_mask=torch.ones((1, 4), dtype=torch.long),
        pixel_values=torch.ones((2, 3), dtype=torch.float32),
        image_grid_thw=torch.tensor([[1, 1, 2]], dtype=torch.long),
    )

    kwargs, entity_ids = build_kge_generation_kwargs(
        model=model,
        inputs=inputs,
        kge_module=kge_module,
        prompt_text="Should the car stop at a red traffic light?",
        num_kge_tokens=3,
        max_new_tokens=64,
    )

    assert entity_ids.shape == (1, 3)
    assert kwargs["inputs_embeds"].shape == (1, 7, 16)
    assert kwargs["attention_mask"].shape == (1, 7)
    assert kwargs["max_new_tokens"] == 64
    assert "input_ids" not in kwargs
    assert torch.equal(kwargs["pixel_values"], inputs.pixel_values)
    assert torch.equal(kwargs["image_grid_thw"], inputs.image_grid_thw)


def test_build_kge_generation_kwargs_accepts_mapping_inputs():
    model = DummyModel()
    kge_module = TrafficRegulationKGE(kge_dim=8, llm_hidden_size=16)
    inputs = {
        "input_ids": torch.tensor([[1, 2]], dtype=torch.long),
        "attention_mask": torch.ones((1, 2), dtype=torch.long),
    }

    kwargs, entity_ids = build_kge_generation_kwargs(
        model=model,
        inputs=inputs,
        kge_module=kge_module,
        prompt_text="Describe the scene.",
        num_kge_tokens=2,
    )

    assert entity_ids.tolist()[0] == [0, 3]
    assert kwargs["inputs_embeds"].shape == (1, 4, 16)
    assert kwargs["attention_mask"].tolist() == [[1, 1, 1, 1]]
