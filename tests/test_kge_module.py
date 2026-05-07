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

    assert names == list(DEFAULT_ENTITY_NAMES[:3])
