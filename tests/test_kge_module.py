import torch

from kge_module import (
    DEFAULT_ENTITY_NAMES,
    TrafficRegulationKGE,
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

    assert names == list(DEFAULT_ENTITY_NAMES[:3])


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


def test_kge_loads_external_tensor_embeddings(tmp_path):
    embedding_path = tmp_path / "traffic_embeddings.pt"
    saved_embeddings = torch.arange(12 * 8, dtype=torch.float32).reshape(12, 8) / 100.0
    torch.save(saved_embeddings, embedding_path)

    module = TrafficRegulationKGE(
        kge_dim=8,
        llm_hidden_size=16,
        embedding_path=str(embedding_path),
    )

    assert torch.allclose(module.entity_embeddings.weight.detach(), saved_embeddings)
