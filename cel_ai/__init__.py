"""Lab 11 AI side of CelLab: rule sets, dataset generation and Q1–Q5 models.

This package root must stay importable without torch. Torch-based modules
(`cel_ai.utils`, and later `cel_ai.models`, `cel_ai.torch_data`, ...) need the
optional `[ai]` extra and are imported directly, never from here.
"""

from cel_ai.canonical import clause_transition_probs, permute_states, rule_family, to_clause_spec
from cel_ai.dataset import DatasetConfig, build_dataset, generate_langton, generate_rule, load_rule_set
from cel_ai.rule_catalog import CatalogRule, curated_rules, generations_clauses, lifelike_clauses
from cel_ai.rule_embedding import (
    EMBED_DIM,
    LANGTON_DIM,
    langton_embedding,
    rule_embedding,
    rule_embedding_parts,
)
from cel_ai.rule_sampler import (
    DEFAULT_QUOTAS,
    SampledRule,
    ScreenResult,
    build_sampled_rules,
    sample_rule,
    screen_rule,
)

__all__ = [
    "DEFAULT_QUOTAS",
    "EMBED_DIM",
    "LANGTON_DIM",
    "DatasetConfig",
    "CatalogRule",
    "SampledRule",
    "ScreenResult",
    "build_dataset",
    "build_sampled_rules",
    "clause_transition_probs",
    "curated_rules",
    "generate_langton",
    "generate_rule",
    "generations_clauses",
    "langton_embedding",
    "lifelike_clauses",
    "load_rule_set",
    "permute_states",
    "rule_embedding",
    "rule_embedding_parts",
    "rule_family",
    "sample_rule",
    "screen_rule",
    "to_clause_spec",
]
