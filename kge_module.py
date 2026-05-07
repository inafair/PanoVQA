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
    TrafficEntity(
        0,
        "traffic_light",
        "Traffic light or signal control.",
        ("traffic light", "signal", "red light", "green light", "yellow light"),
    ),
    TrafficEntity(
        1,
        "red_light_stop_rule",
        "Red light requires stopping before entering the intersection.",
        ("red", "red light", "stop at red", "traffic signal"),
    ),
    TrafficEntity(
        2,
        "crosswalk",
        "Pedestrian crossing area.",
        ("crosswalk", "zebra crossing", "pedestrian crossing"),
    ),
    TrafficEntity(
        3,
        "pedestrian_priority",
        "Pedestrians in or near a crosswalk have priority.",
        ("pedestrian", "walker", "person", "yield to pedestrian"),
    ),
    TrafficEntity(
        4,
        "lane_marking",
        "Lane boundary or road marking.",
        ("lane", "marking", "road line", "lane line"),
    ),
    TrafficEntity(
        5,
        "solid_line_no_lane_change",
        "Solid lane line prohibits lane changing.",
        ("solid line", "solid lane", "no lane change", "change lane"),
    ),
    TrafficEntity(
        6,
        "speed_limit",
        "Posted or implied speed restriction.",
        ("speed", "speed limit", "slow down", "limit"),
    ),
    TrafficEntity(
        7,
        "yield_rule",
        "Yielding requirement for right of way.",
        ("yield", "give way", "right of way", "priority"),
    ),
    TrafficEntity(
        8,
        "stop_sign",
        "Stop sign requires a complete stop.",
        ("stop sign", "stop board"),
    ),
    TrafficEntity(
        9,
        "intersection_caution",
        "Intersection requires caution and conflict checking.",
        ("intersection", "junction", "turn left", "turn right"),
    ),
    TrafficEntity(
        10,
        "vehicle_following",
        "Following vehicles requires maintaining safe distance.",
        ("front vehicle", "lead vehicle", "following", "distance"),
    ),
    TrafficEntity(
        11,
        "obstacle_avoidance",
        "Obstacles require caution, yielding, or stopping.",
        ("obstacle", "blocked", "construction", "accident"),
    ),
)

DEFAULT_ENTITY_NAMES = (
    "traffic_light",
    "pedestrian_priority",
    "yield_rule",
    "intersection_caution",
)

_ENTITY_BY_ID: Dict[int, TrafficEntity] = {
    entity.entity_id: entity for entity in TRAFFIC_ENTITIES
}
_ENTITY_BY_NAME: Dict[str, TrafficEntity] = {
    entity.name: entity for entity in TRAFFIC_ENTITIES
}
_DEFAULT_ENTITY_IDS: Sequence[int] = tuple(
    _ENTITY_BY_NAME[name].entity_id for name in DEFAULT_ENTITY_NAMES
)


class TrafficRegulationKGE(nn.Module):
    def __init__(
        self,
        kge_dim: int,
        llm_hidden_size: int,
        embedding_path: Optional[str] = None,
        num_entities: Optional[int] = None,
    ):
        """
        Traffic Regulation Knowledge Graph Embedding Module
        :param kge_dim: Dimension of the pre-trained Knowledge Graph Embeddings.
        :param llm_hidden_size: Hidden size of the Large Language Model.
        """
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
                    raise TypeError(
                        "KGE file must contain a tensor or a dict with "
                        "entity_embeddings/embeddings."
                    )
                if loaded.shape != (self.num_entities, self.kge_dim):
                    raise ValueError(
                        "KGE shape mismatch: expected "
                        f"{(self.num_entities, self.kge_dim)}, got {tuple(loaded.shape)}."
                    )
                with torch.no_grad():
                    self.entity_embeddings.weight.copy_(loaded.float())
                return
            except Exception as exc:
                print(
                    f"[KGE] Could not load embeddings from {embedding_path}: {exc}. "
                    "Using deterministic fallback embeddings."
                )

        fallback = self._build_deterministic_embeddings(self.num_entities, self.kge_dim)
        with torch.no_grad():
            self.entity_embeddings.weight.copy_(fallback)

    @staticmethod
    def _build_deterministic_embeddings(num_entities: int, kge_dim: int) -> torch.Tensor:
        entity_axis = torch.arange(num_entities, dtype=torch.float32).unsqueeze(1) + 1.0
        dim_axis = torch.arange(kge_dim, dtype=torch.float32).unsqueeze(0) + 1.0
        embeddings = (
            torch.sin(entity_axis * dim_axis / 17.0)
            + torch.cos(entity_axis / (dim_axis + 1.0))
        )
        return torch.nn.functional.normalize(embeddings, dim=-1)

    def forward(self, entity_ids: torch.Tensor) -> torch.Tensor:
        raw_kge = self.entity_embeddings(entity_ids)
        return self.projector(raw_kge)

    def describe_entities(self, entity_ids: torch.Tensor) -> List[Dict[str, object]]:
        flat_ids = entity_ids.detach().cpu().reshape(-1).tolist()
        return [get_traffic_entity_metadata(int(entity_id)) for entity_id in flat_ids]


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
