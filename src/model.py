from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_logistic_model(
    numeric_cols: list[str],
    random_state: int = 42,
) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[("scale_num", StandardScaler(), numeric_cols)],
        remainder="passthrough",
    )

    clf = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=random_state,
    )

    return Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", clf),
        ]
    )
