# KGE Soft Prompt Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a fast KGE soft prompt inference path for Qwen2.5-VL in this PanoVQA repo.

**Architecture:** Keep inference to one `model.generate` call. Select a small set of traffic-regulation entity IDs from the question, project their KGE vectors into the LLM hidden space, prepend those vectors to the normal token embeddings, and preserve a baseline no-KGE path for comparison.

**Tech Stack:** Python, PyTorch, Qwen2.5-VL Transformers API, Gradio demo, pytest-style local tests.

---

## File Structure

- Modify `kge_module.py`: traffic entity catalog, fast keyword selector, deterministic fallback embeddings, optional embedding loading.
- Create `kge_soft_prompt.py`: shared helper for building KGE-prefixed generation kwargs.
- Modify `run_inference_with_kge.py`: argparse-based CLI with baseline and KGE modes.
- Modify `web_demo_mm.py`: add KGE runtime flags and use shared helper with fallback.
- Create `tests/test_kge_module.py`: selector, metadata, fallback embedding, and external embedding tests.
- Create `tests/test_kge_soft_prompt.py`: tensor shape and generation-kwargs tests without `transformers`.

---

### Task 1: Traffic Entity Catalog And Selector

**Files:**
- Modify: `kge_module.py`
- Create: `tests/test_kge_module.py`

- [ ] **Step 1: Write failing selector tests**

Create `tests/test_kge_module.py` with this content:

```python
import torch

from kge_module import (
    DEFAULT_ENTITY_NAMES,
    get_traffic_entity_metadata,
    retrieve_relevant_traffic_entities,
)


def test_selector_returns_traffic_light_and_stop_entities_for_red_light_question():
    entity_ids = retrieve_relevant_traffic_entities(
        "Should the ego vehicle stop at the red traffic light?",
        num_entities=4,
    )

    names = [get_traffic_entity_metadata(int(idx))["name"] for idx in entity_ids[0]]

    assert "traffic_light" in names
    assert "red_light_stop_rule" in names
    assert entity_ids.shape == (1, 4)
    assert entity_ids.dtype == torch.long


def test_selector_returns_lane_change_entities_for_lane_question():
    entity_ids = retrieve_relevant_traffic_entities(
        "Is it allowed to change lane across a solid lane marking?",
        num_entities=5,
    )

    names = [get_traffic_entity_metadata(int(idx))["name"] for idx in entity_ids[0]]

    assert "lane_marking" in names
    assert "solid_line_no_lane_change" in names
    assert len(names) == 5


def test_selector_uses_safety_defaults_when_no_keyword_matches():
    entity_ids = retrieve_relevant_traffic_entities(
        "Describe the scene.",
        num_entities=3,
    )

    names = [get_traffic_entity_metadata(int(idx))["name"] for idx in entity_ids[0]]

    assert names == DEFAULT_ENTITY_NAMES[:3]
```

- [ ] **Step 2: Run selector tests and verify failure**

Run:

```powershell
python -m pytest tests/test_kge_module.py -q
```

Expected: FAIL because `DEFAULT_ENTITY_NAMES` and `get_traffic_entity_metadata` do not exist, and the selector still returns fixed dummy IDs.

- [ ] **Step 3: Implement catalog and selector**

Replace the dummy retrieval section in `kge_module.py` with this selector support while preserving the existing `TrafficRegulationKGE` class for Task 2:

```python
from dataclasses import dataclass
import re
from typing import Dict, Iterable, List, Optional, Sequence

import torch
import torch.nn as nn


@dataclass(frozen=True)
class TrafficEntity:
    entity_id: int
    name: str
    description: str
    keywords: Sequence[str]


TRAFFIC_ENTITIES: Sequence[TrafficEntity] = (
    TrafficEntity(0, "traffic_light", "Traffic light or signal control.", ("traffic light", "signal", "red light", "green light", "yellow light")),
    TrafficEntity(1, "red_light_stop_rule", "Red light requires stopping before entering the intersection.", ("red", "red light", "stop at red", "traffic signal")),
    TrafficEntity(2, "crosswalk", "Pedestrian crossing area.", ("crosswalk", "zebra crossing", "pedestrian crossing")),
    TrafficEntity(3, "pedestrian_priority", "Pedestrians in or near a crosswalk have priority.", ("pedestrian", "walker", "person", "yield to pedestrian")),
    TrafficEntity(4, "lane_marking", "Lane boundary or road marking.", ("lane", "marking", "road line", "lane line")),
    TrafficEntity(5, "solid_line_no_lane_change", "Solid lane line prohibits lane changing.", ("solid line", "solid lane", "no lane change", "change lane")),
    TrafficEntity(6, "speed_limit", "Posted or implied speed restriction.", ("speed", "speed limit", "slow down", "limit")),
    TrafficEntity(7, "yield_rule", "Yielding requirement for right of way.", ("yield", "give way", "right of way", "priority")),
    TrafficEntity(8, "stop_sign", "Stop sign requires a complete stop.", ("stop sign", "stop board")),
    TrafficEntity(9, "intersection_caution", "Intersection requires caution and conflict checking.", ("intersection", "junction", "turn left", "turn right")),
    TrafficEntity(10, "vehicle_following", "Following vehicles requires maintaining safe distance.", ("front vehicle", "lead vehicle", "following", "distance")),
    TrafficEntity(11, "obstacle_avoidance", "Obstacles require caution, yielding, or stopping.", ("obstacle", "blocked", "construction", "accident")),
)

DEFAULT_ENTITY_NAMES = (
    "traffic_light",
    "pedestrian_priority",
    "yield_rule",
    "intersection_caution",
)

_ENTITY_BY_ID: Dict[int, TrafficEntity] = {entity.entity_id: entity for entity in TRAFFIC_ENTITIES}
_ENTITY_BY_NAME: Dict[str, TrafficEntity] = {entity.name: entity for entity in TRAFFIC_ENTITIES}
_DEFAULT_ENTITY_IDS: Sequence[int] = tuple(_ENTITY_BY_NAME[name].entity_id for name in DEFAULT_ENTITY_NAMES)


def _normalize_query(query_text: str) -> str:
    return re.sub(r"\s+", " ", query_text.lower()).strip()


def _keyword_score(query: str, keywords: Iterable[str]) -> int:
    score = 0
    for keyword in keywords:
        normalized = keyword.lower()
        if normalized in query:
            score += 2 if " " in normalized else 1
    return score


def get_traffic_entity_metadata(entity_id: int) -> Dict[str, object]:
    entity = _ENTITY_BY_ID[int(entity_id)]
    return {
        "entity_id": entity.entity_id,
        "name": entity.name,
        "description": entity.description,
        "keywords": list(entity.keywords),
    }


def retrieve_relevant_traffic_entities(
    query_text: str,
    num_entities: int = 3,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    query = _normalize_query(query_text)
    ranked = []

    for entity in TRAFFIC_ENTITIES:
        score = _keyword_score(query, entity.keywords)
        if score > 0:
            ranked.append((score, entity.entity_id))

    ranked.sort(key=lambda item: (-item[0], item[1]))
    selected_ids: List[int] = [entity_id for _, entity_id in ranked]

    for entity_id in _DEFAULT_ENTITY_IDS:
        if len(selected_ids) >= num_entities:
            break
        if entity_id not in selected_ids:
            selected_ids.append(entity_id)

    if not selected_ids:
        selected_ids = list(_DEFAULT_ENTITY_IDS[:num_entities])

    selected_ids = selected_ids[:num_entities]
    while len(selected_ids) < num_entities:
        selected_ids.append(_DEFAULT_ENTITY_IDS[len(selected_ids) % len(_DEFAULT_ENTITY_IDS)])

    return torch.tensor([selected_ids], dtype=torch.long, device=device)
```

- [ ] **Step 4: Run selector tests and verify pass**

Run:

```powershell
python -m pytest tests/test_kge_module.py -q
```

Expected: PASS for the three selector tests.

- [ ] **Step 5: Commit selector changes**

Run:

```powershell
git add kge_module.py tests/test_kge_module.py
git commit -m "Add traffic entity selector for KGE prompts"
```

Expected: commit succeeds and only `kge_module.py` plus `tests/test_kge_module.py` are staged.

---

### Task 2: Deterministic KGE Embeddings And Loading

**Files:**
- Modify: `kge_module.py`
- Modify: `tests/test_kge_module.py`

- [ ] **Step 1: Add failing KGE module tests**

Append these tests to `tests/test_kge_module.py`:

```python
from pathlib import Path

from kge_module import TrafficRegulationKGE


def test_kge_forward_projects_to_llm_hidden_size():
    module = TrafficRegulationKGE(kge_dim=8, llm_hidden_size=16)
    entity_ids = torch.tensor([[0, 1, 2]], dtype=torch.long)

    projected = module(entity_ids)

    assert projected.shape == (1, 3, 16)
    assert torch.isfinite(projected).all()


def test_kge_fallback_initialization_is_deterministic():
    first = TrafficRegulationKGE(kge_dim=8, llm_hidden_size=16)
    second = TrafficRegulationKGE(kge_dim=8, llm_hidden_size=16)

    assert torch.allclose(first.entity_embeddings.weight, second.entity_embeddings.weight)


def test_kge_loads_external_tensor_embeddings(tmp_path: Path):
    embedding_path = tmp_path / "traffic_embeddings.pt"
    saved_embeddings = torch.arange(12 * 8, dtype=torch.float32).reshape(12, 8) / 100.0
    torch.save(saved_embeddings, embedding_path)

    module = TrafficRegulationKGE(
        kge_dim=8,
        llm_hidden_size=16,
        embedding_path=str(embedding_path),
    )

    assert torch.allclose(module.entity_embeddings.weight.detach(), saved_embeddings)
```

- [ ] **Step 2: Run KGE module tests and verify failure**

Run:

```powershell
python -m pytest tests/test_kge_module.py -q
```

Expected: FAIL because `TrafficRegulationKGE` does not accept `embedding_path` and fallback initialization is random.

- [ ] **Step 3: Implement deterministic fallback and loading**

Update `TrafficRegulationKGE` in `kge_module.py` to this implementation:

```python
class TrafficRegulationKGE(nn.Module):
    def __init__(
        self,
        kge_dim: int,
        llm_hidden_size: int,
        embedding_path: Optional[str] = None,
        num_entities: Optional[int] = None,
    ):
        super().__init__()
        self.kge_dim = kge_dim
        self.llm_hidden_size = llm_hidden_size
        self.num_entities = num_entities or len(TRAFFIC_ENTITIES)

        self.projector = nn.Sequential(
            nn.Linear(self.kge_dim, self.llm_hidden_size),
            nn.GELU(),
            nn.Linear(self.llm_hidden_size, self.llm_hidden_size),
        )

        self.entity_embeddings = nn.Embedding(self.num_entities, self.kge_dim)
        self._reset_projector()
        self._load_or_init_embeddings(embedding_path)

    def _reset_projector(self) -> None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(20260507)
        for module in self.projector:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, generator=generator)
                nn.init.zeros_(module.bias)

    def _load_or_init_embeddings(self, embedding_path: Optional[str]) -> None:
        if embedding_path:
            try:
                loaded = torch.load(embedding_path, map_location="cpu")
                if isinstance(loaded, dict):
                    loaded = loaded.get("entity_embeddings", loaded.get("embeddings"))
                if not isinstance(loaded, torch.Tensor):
                    raise TypeError("KGE file must contain a tensor or a dict with entity_embeddings/embeddings.")
                if loaded.shape != (self.num_entities, self.kge_dim):
                    raise ValueError(
                        f"KGE shape mismatch: expected {(self.num_entities, self.kge_dim)}, got {tuple(loaded.shape)}."
                    )
                with torch.no_grad():
                    self.entity_embeddings.weight.copy_(loaded.float())
                return
            except Exception as exc:
                print(f"[KGE] Could not load embeddings from {embedding_path}: {exc}. Using deterministic fallback embeddings.")

        fallback = self._build_deterministic_embeddings(self.num_entities, self.kge_dim)
        with torch.no_grad():
            self.entity_embeddings.weight.copy_(fallback)

    @staticmethod
    def _build_deterministic_embeddings(num_entities: int, kge_dim: int) -> torch.Tensor:
        entity_axis = torch.arange(num_entities, dtype=torch.float32).unsqueeze(1) + 1.0
        dim_axis = torch.arange(kge_dim, dtype=torch.float32).unsqueeze(0) + 1.0
        embeddings = torch.sin(entity_axis * dim_axis / 17.0) + torch.cos(entity_axis / (dim_axis + 1.0))
        return torch.nn.functional.normalize(embeddings, dim=-1)

    def forward(self, entity_ids: torch.Tensor) -> torch.Tensor:
        raw_kge = self.entity_embeddings(entity_ids)
        return self.projector(raw_kge)

    def describe_entities(self, entity_ids: torch.Tensor) -> List[Dict[str, object]]:
        flat_ids = entity_ids.detach().cpu().reshape(-1).tolist()
        return [get_traffic_entity_metadata(int(entity_id)) for entity_id in flat_ids]
```

- [ ] **Step 4: Run KGE module tests and verify pass**

Run:

```powershell
python -m pytest tests/test_kge_module.py -q
```

Expected: PASS for selector and KGE module tests.

- [ ] **Step 5: Commit KGE module changes**

Run:

```powershell
git add kge_module.py tests/test_kge_module.py
git commit -m "Support deterministic and external KGE embeddings"
```

Expected: commit succeeds.

---

### Task 3: Shared Soft Prompt Helper

**Files:**
- Create: `kge_soft_prompt.py`
- Create: `tests/test_kge_soft_prompt.py`

- [ ] **Step 1: Write failing soft prompt tests**

Create `tests/test_kge_soft_prompt.py` with this content:

```python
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
```

- [ ] **Step 2: Run soft prompt tests and verify failure**

Run:

```powershell
python -m pytest tests/test_kge_soft_prompt.py -q
```

Expected: FAIL because `kge_soft_prompt.py` does not exist.

- [ ] **Step 3: Implement shared helper**

Create `kge_soft_prompt.py` with this content:

```python
from typing import Any, Dict, Optional, Tuple

import torch

from kge_module import TrafficRegulationKGE, retrieve_relevant_traffic_entities


VISION_INPUT_KEYS = (
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
    "second_per_grid_ts",
)


def _input_get(inputs: Any, key: str) -> Any:
    if isinstance(inputs, dict):
        return inputs.get(key)
    return getattr(inputs, key, None)


def _model_device(model: Any) -> torch.device:
    if hasattr(model, "device"):
        return torch.device(model.device)
    return model.get_input_embeddings().weight.device


def _model_dtype(model: Any) -> torch.dtype:
    if hasattr(model, "dtype"):
        return model.dtype
    return model.get_input_embeddings().weight.dtype


def build_kge_generation_kwargs(
    model: Any,
    inputs: Any,
    kge_module: TrafficRegulationKGE,
    prompt_text: str,
    num_kge_tokens: int = 3,
    max_new_tokens: int = 128,
    streamer: Optional[Any] = None,
) -> Tuple[Dict[str, Any], torch.Tensor]:
    device = _model_device(model)
    dtype = _model_dtype(model)

    input_ids = _input_get(inputs, "input_ids")
    attention_mask = _input_get(inputs, "attention_mask")
    if input_ids is None or attention_mask is None:
        raise ValueError("KGE soft prompt requires input_ids and attention_mask.")

    entity_ids = retrieve_relevant_traffic_entities(
        prompt_text,
        num_entities=num_kge_tokens,
        device=device,
    )

    kge_embeds = kge_module(entity_ids).to(device=device, dtype=dtype)
    token_embeds = model.get_input_embeddings()(input_ids.to(device))
    inputs_embeds = torch.cat([kge_embeds, token_embeds], dim=1)

    batch_size, num_prefix_tokens, _ = kge_embeds.shape
    prefix_mask = torch.ones(
        (batch_size, num_prefix_tokens),
        dtype=attention_mask.dtype,
        device=device,
    )
    combined_attention_mask = torch.cat([prefix_mask, attention_mask.to(device)], dim=1)

    generation_kwargs: Dict[str, Any] = {
        "inputs_embeds": inputs_embeds,
        "attention_mask": combined_attention_mask,
        "max_new_tokens": max_new_tokens,
    }
    if streamer is not None:
        generation_kwargs["streamer"] = streamer

    for key in VISION_INPUT_KEYS:
        value = _input_get(inputs, key)
        if value is not None:
            generation_kwargs[key] = value.to(device) if hasattr(value, "to") else value

    return generation_kwargs, entity_ids
```

- [ ] **Step 4: Run soft prompt tests and verify pass**

Run:

```powershell
python -m pytest tests/test_kge_soft_prompt.py -q
```

Expected: PASS.

- [ ] **Step 5: Run all local KGE tests**

Run:

```powershell
python -m pytest tests/test_kge_module.py tests/test_kge_soft_prompt.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit soft prompt helper**

Run:

```powershell
git add kge_soft_prompt.py tests/test_kge_soft_prompt.py
git commit -m "Add shared KGE soft prompt helper"
```

Expected: commit succeeds.

---

### Task 4: CLI Inference Entry

**Files:**
- Modify: `run_inference_with_kge.py`

- [ ] **Step 1: Replace fixed demo script with argparse entry**

Update `run_inference_with_kge.py` so it accepts runtime controls and supports baseline fallback. Use these functions and wire them into `main()`:

```python
import argparse
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

from kge_module import TrafficRegulationKGE
from kge_soft_prompt import build_kge_generation_kwargs


def parse_args():
    parser = argparse.ArgumentParser(description="Run Qwen2.5-VL inference with optional KGE soft prompt.")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--image", default="https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg")
    parser.add_argument("--question", default="Are there any traffic regulation violations in this image?")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--use-kge-soft-prompt", action="store_true")
    parser.add_argument("--num-kge-tokens", type=int, default=3)
    parser.add_argument("--kge-dim", type=int, default=256)
    parser.add_argument("--kge-embedding-path", default=None)
    return parser.parse_args()


def build_messages(image, question):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question},
            ],
        }
    ]


def decode_new_tokens(processor, inputs, generated_ids):
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    return processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )


def main():
    args = parse_args()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype="auto",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(args.model_id)

    messages = build_messages(args.image, args.question)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    if args.use_kge_soft_prompt:
        kge_module = TrafficRegulationKGE(
            kge_dim=args.kge_dim,
            llm_hidden_size=model.config.hidden_size,
            embedding_path=args.kge_embedding_path,
        ).to(model.device)
        try:
            gen_kwargs, entity_ids = build_kge_generation_kwargs(
                model=model,
                inputs=inputs,
                kge_module=kge_module,
                prompt_text=text,
                num_kge_tokens=args.num_kge_tokens,
                max_new_tokens=args.max_new_tokens,
            )
            print(f"[KGE] selected entity ids: {entity_ids.detach().cpu().tolist()[0]}")
            generated_ids = model.generate(**gen_kwargs)
            output_text = processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        except Exception as exc:
            print(f"[KGE] soft prompt failed: {exc}. Falling back to baseline generation.")
            generated_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
            output_text = decode_new_tokens(processor, inputs, generated_ids)
    else:
        generated_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
        output_text = decode_new_tokens(processor, inputs, generated_ids)

    print(output_text[0])


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Compile the CLI script**

Run:

```powershell
python -m py_compile run_inference_with_kge.py
```

Expected: no output and exit code 0.

- [ ] **Step 3: Commit CLI entry changes**

Run:

```powershell
git add run_inference_with_kge.py
git commit -m "Parameterize KGE soft prompt inference"
```

Expected: commit succeeds.

---

### Task 5: Web Demo KGE Controls

**Files:**
- Modify: `web_demo_mm.py`

- [ ] **Step 1: Add imports and CLI flags**

Update imports:

```python
from kge_module import TrafficRegulationKGE
from kge_soft_prompt import build_kge_generation_kwargs
```

Add these arguments inside `_get_args()`:

```python
    parser.add_argument("--use-kge-soft-prompt", action="store_true", default=True,
                        help="Enable fast KGE soft prompt injection.")
    parser.add_argument("--disable-kge-soft-prompt", dest="use_kge_soft_prompt", action="store_false",
                        help="Disable KGE soft prompt injection and run the baseline model.")
    parser.add_argument("--num-kge-tokens", type=int, default=3,
                        help="Number of traffic-regulation KGE entities to prepend.")
    parser.add_argument("--kge-dim", type=int, default=256,
                        help="Traffic-regulation KGE embedding dimension.")
    parser.add_argument("--kge-embedding-path", type=str, default=None,
                        help="Optional path to a tensor file containing entity embeddings.")
```

- [ ] **Step 2: Load KGE only when enabled**

Update `_load_model_processor(args)` return logic:

```python
    processor = AutoProcessor.from_pretrained(args.checkpoint_path)

    kge_module = None
    if args.use_kge_soft_prompt:
        kge_module = TrafficRegulationKGE(
            kge_dim=args.kge_dim,
            llm_hidden_size=model.config.hidden_size,
            embedding_path=args.kge_embedding_path,
        ).to(model.device)

    return model, processor, kge_module
```

- [ ] **Step 3: Use shared helper with fallback in `call_local_model`**

Replace the manual KGE concatenation inside `call_local_model` with this branch:

```python
        tokenizer = processor.tokenizer
        streamer = TextIteratorStreamer(tokenizer, timeout=20.0, skip_prompt=True, skip_special_tokens=True)

        if kge_module is not None:
            try:
                gen_kwargs, entity_ids = build_kge_generation_kwargs(
                    model=model,
                    inputs=inputs,
                    kge_module=kge_module,
                    prompt_text=text,
                    num_kge_tokens=args.num_kge_tokens,
                    max_new_tokens=512,
                    streamer=streamer,
                )
                print(f"[KGE] selected entity ids: {entity_ids.detach().cpu().tolist()[0]}")
            except Exception as exc:
                print(f"[KGE] soft prompt failed: {exc}. Falling back to baseline generation.")
                gen_kwargs = {"max_new_tokens": 512, "streamer": streamer, **inputs}
        else:
            gen_kwargs = {"max_new_tokens": 512, "streamer": streamer, **inputs}

        thread = Thread(target=model.generate, kwargs=gen_kwargs)
```

Keep the existing streaming loop after `thread.start()`.

- [ ] **Step 4: Compile the web demo**

Run:

```powershell
python -m py_compile web_demo_mm.py
```

Expected: no output and exit code 0.

- [ ] **Step 5: Commit web demo changes**

Run:

```powershell
git add web_demo_mm.py
git commit -m "Add KGE soft prompt controls to web demo"
```

Expected: commit succeeds.

---

### Task 6: Final Local Verification

**Files:**
- Verify: `kge_module.py`
- Verify: `kge_soft_prompt.py`
- Verify: `run_inference_with_kge.py`
- Verify: `web_demo_mm.py`
- Verify: `tests/test_kge_module.py`
- Verify: `tests/test_kge_soft_prompt.py`

- [ ] **Step 1: Run all KGE tests**

Run:

```powershell
python -m pytest tests/test_kge_module.py tests/test_kge_soft_prompt.py -q
```

Expected: all tests pass.

- [ ] **Step 2: Compile modified Python files**

Run:

```powershell
python -m py_compile kge_module.py kge_soft_prompt.py run_inference_with_kge.py web_demo_mm.py
```

Expected: no output and exit code 0.

- [ ] **Step 3: Confirm final git status**

Run:

```powershell
git status --short
```

Expected: no unstaged implementation changes remain, except unrelated pre-existing files if the user has kept any outside this plan.

- [ ] **Step 4: Record model-environment smoke command**

In the final response, include this command for a configured Qwen-VL environment:

```powershell
python run_inference_with_kge.py --use-kge-soft-prompt --question "Should the ego vehicle stop at the red traffic light?"
```

Expected in a configured environment: the script loads Qwen2.5-VL, prints selected KGE entity IDs, and returns a generated answer.
