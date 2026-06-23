from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from configs.param_configs import XGBParamConfig


def get_xgb_classifier_pipeline(data_config, param_config: XGBParamConfig):
    numerical_transformer = Pipeline([
        ("imputer", SimpleImputer(**param_config.numerical_imputer)),
    ]).set_output(**param_config.numerical_set_output)

    preprocess = ColumnTransformer(
        transformers=[
            ("num", numerical_transformer, data_config.numerical_columns),
            ("cat", "passthrough", data_config.categorical_columns),
        ],
        **param_config.column_transformer,
    ).set_output(**param_config.preprocess_set_output)

    return Pipeline([
        ("preprocess", preprocess),
        ("model", XGBClassifier(**param_config.model)),
    ])
