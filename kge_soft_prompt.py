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
