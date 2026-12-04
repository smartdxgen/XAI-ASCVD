"""Exploratory repeated nested development comparison on Original Basic predictors."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.svm import LinearSVC

import run_analysis as a


def main():
    output = a.ROOT / "results/expanded_development_comparison"
    output.mkdir(exist_ok=True)
    data = pd.read_csv(a.ROOT.parent / "data/basic_data.csv", na_values=" ")
    y = data[a.OUTCOME].to_numpy(int)
    x = data[a.BASE].astype(float)
    for column in ("age", "sbp", "tchol", "hdl"):
        x[column] = x[column].where(x[column] > 0)
    dev, _ = a.train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=125)
    a.MODELS["SVM"] = (LinearSVC, [{"C": c, "class_weight": w, "dual": False, "max_iter": 5000}
                                  for c in (.005, .02, .2) for w in (None, "balanced")])
    a.DEFAULTS["SVM"] = {}
    a.MODELS["ANN"] = (a.MLPClassifier, [
        {"hidden_layer_sizes": shape, "alpha": alpha, "early_stopping": stop}
        for shape, alpha, stop in [((16,), .01, True), ((24,), .01, True), ((32,16), .01, True),
                                   ((24,), .1, False), ((16,), .05, False), ((32,16), .05, False)]
    ])
    a.MODELS["XGBoost"] = (a.XGBClassifier, [
        {"n_estimators": n, "max_depth": d, "learning_rate": rate, "subsample": .85,
         "colsample_bytree": .9, "reg_lambda": reg}
        for n, d, rate, reg in [(75, 2, .03, 1), (125, 2, .05, 5), (175, 2, .03, 5),
                                (100, 3, .05, 5), (125, 3, .03, 10), (100, 4, .03, 10)]
    ])
    specs = [(n, "Original Basic") for n in ("Logistic regression", "SVM", "ANN", "XGBoost")]
    args = SimpleNamespace(smoke=False, smote=False, inner_folds=3, cutoff="youden")
    values = []
    for seed in (125, 126):
        a.SEED = seed
        splits = a.StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (train, test) in enumerate(splits.split(x.iloc[dev], y[dev]), 1):
            train, test = dev[train], dev[test]
            fits = a.evaluate_context(x, y, train, x.iloc[test], f"{seed}_{fold}", specs, args, output)
            for (name, _), (p, _, settings, *_rest) in fits.items():
                values.append({"seed": seed, "fold": fold, "model": name,
                               "auroc": a.roc_auc_score(y[test], p),
                               "parameters": str(settings["parameters"])})
            pd.DataFrame(values).to_csv(output / "fold_auroc.csv", index=False)
            print(f"Completed seed {seed}, fold {fold}", flush=True)
    wide = pd.DataFrame(values).pivot(index=["seed", "fold"], columns="model", values="auroc")
    rows = []
    for name in wide:
        delta = wide[name] - wide["Logistic regression"]
        width = t.ppf(.975, len(delta)-1) * delta.std(ddof=1) * np.sqrt(1/len(delta)+1/4)
        rows.append({"model": name, "mean_auroc": wide[name].mean(), "delta_vs_lr": delta.mean(),
                     "approx_lower_95": delta.mean()-width, "approx_upper_95": delta.mean()+width})
    pd.DataFrame(rows).to_csv(output / "paired_development_comparison.csv", index=False)


if __name__ == "__main__":
    main()
