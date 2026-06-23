from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass
class XGBParamConfig:
    numerical_imputer: Dict[str, Any] = field(default_factory=lambda: {
        "strategy": "median",
    })
    numerical_set_output: Dict[str, Any] = field(default_factory=lambda: {
        "transform": "pandas",
    })
    column_transformer: Dict[str, Any] = field(default_factory=lambda: {
        "remainder": "drop",
        "verbose_feature_names_out": False,
    })
    preprocess_set_output: Dict[str, Any] = field(default_factory=lambda: {
        "transform": "pandas",
    })
    model: Dict[str, Any] = field(default_factory=lambda: {
        "random_state": 42,
        "n_jobs": -1,
        "enable_categorical": True,
        "tree_method": "hist",
    })
