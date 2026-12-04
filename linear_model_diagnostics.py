"""Audit archived SVM selections and benchmark independently fitted linear SVMs."""
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC, SVC

import run_analysis as a


def main():
    root = a.ROOT / "results"
    output = root / "linear_model_diagnostics"
    output.mkdir(exist_ok=True)
    candidates = pd.concat([pd.read_csv(root / f"search_{i}.csv") for i in range(1, 6)])
    candidates = candidates[candidates.model.eq("SVM")]
    settings = pd.DataFrame(json.loads((root / "outer_selected_settings.json").read_text()))
    selected = settings[settings.model.eq("SVM")][
        ["fold", "feature_set", "imputation", "parameters", "inner_auc"]
    ].copy()
    selected["parameters"] = selected.parameters.map(json.dumps)
    candidates.to_csv(output / "archived_svm_inner_scores.csv", index=False)
    selected.to_csv(output / "archived_svm_selected.csv", index=False)
    data = pd.read_csv(a.ROOT.parent / "data/basic_data.csv", na_values=" ")
    y = data[a.OUTCOME].to_numpy(int)
    x = data[a.BASE].copy()
    for column in ("age", "sbp", "tchol", "hdl"):
        x[column] = x[column].where(x[column] > 0)
    dev, _ = a.train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=a.SEED)
    split = a.StratifiedKFold(5, shuffle=True, random_state=a.SEED)
    archived = pd.read_csv(root / "outer_assignments.csv")
    diagnostics = []
    for fold, (train, test) in enumerate(split.split(x.iloc[dev], y[dev]), 1):
        train, test = dev[train], dev[test]
        assert set(test) == set(archived.loc[archived.outer_fold.eq(str(fold)), "row"])
        preprocessor = ColumnTransformer([
            ("continuous", SimpleImputer(strategy="median"), a.NUM),
            ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False)), a.CAT),
        ])
        transform = make_pipeline(preprocessor, StandardScaler())
        train_values = transform.fit_transform(x.iloc[train])
        test_values = transform.transform(x.iloc[test])
        estimators = {
            "LinearSVC": LinearSVC(C=.02, dual=False, max_iter=5000, random_state=a.SEED),
            "SVC linear": SVC(C=.02, kernel="linear"),
            "SVC linear balanced": SVC(C=.02, kernel="linear", class_weight="balanced"),
            "Logistic regression": a.LogisticRegression(C=1.0, max_iter=500),
        }
        for name, estimator in estimators.items():
            estimator.fit(train_values, y[train])
            assert list(estimator.classes_) == [0, 1]
            margin = estimator.decision_function(test_values)
            diagnostics.append({"fold": fold, "fit": name, "auroc": a.roc_auc_score(y[test], margin),
                                "margin_sd": margin.std(), "positive_predictions": int((margin > 0).sum()),
                                "weight_norm": np.linalg.norm(estimator.coef_)})
    result = pd.DataFrame(diagnostics)
    result.to_csv(output / "independent_linear_fits.csv", index=False)
    print(result.groupby("fit")[["auroc", "weight_norm", "positive_predictions"]].mean())


if __name__ == "__main__":
    main()
