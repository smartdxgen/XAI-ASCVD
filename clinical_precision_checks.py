"""Reproduce the paired AUROC comparison, comparative decision curve, and grouped SHAP."""

import argparse
from types import SimpleNamespace

import numpy as np
import pandas as pd
import shap

import run_analysis as a


def decision_curve(observed, pce, age_sex, output):
    """Compare both fixed holdout models at a common probability threshold."""
    cases = observed == 1
    rows = []
    for threshold in np.linspace(.025, .30, 56).round(3):
        weight = threshold / (1 - threshold)

        def net_benefit(probabilities):
            flagged = probabilities >= threshold
            return ((flagged & cases).sum() - weight * (flagged & ~cases).sum()) / len(cases)

        rows.append(dict(threshold=threshold, pce_style=net_benefit(pce),
                         age_sex=net_benefit(age_sex),
                         treat_all=cases.mean() - weight * (1 - cases.mean()), treat_none=0.0))
    curves = pd.DataFrame(rows)
    curves["difference_vs_age_sex"] = curves.pce_style - curves.age_sex
    curves.to_csv(output / "decision_curve.csv", index=False)

    threshold = .10
    weight = threshold / (1 - threshold)
    # The paired mean difference retains event prevalence variation across resamples.
    pce_positive = (pce >= threshold).astype(int)
    baseline_positive = (age_sex >= threshold).astype(int)
    contribution = (pce_positive - baseline_positive) * np.where(cases, 1, -weight)
    rng = np.random.default_rng(a.SEED)
    replicates = 5000
    estimates = np.fromiter(
        (contribution[rng.integers(0, len(cases), len(cases))].mean() for _ in range(replicates)),
        dtype=float,
        count=replicates,
    )
    lower, upper = np.quantile(estimates, [.025, .975])
    at_threshold = curves.loc[curves.threshold.eq(threshold)].iloc[0]
    assert np.isclose(contribution.mean(), at_threshold.difference_vs_age_sex)
    pd.DataFrame([dict(threshold=threshold, pce_style=at_threshold.pce_style,
                       age_sex=at_threshold.age_sex, difference=contribution.mean(),
                       lower_95=lower, upper_95=upper, replicates=replicates)]).to_csv(
                           output / "net_benefit_10pct.csv", index=False)

    plot = curves.rename(columns={"pce_style":"PCE-style logistic regression", "age_sex":"Age and sex",
                                  "treat_all":"Classify all positive", "treat_none":"Classify none positive"})
    ax = plot.drop(columns="difference_vs_age_sex").plot(
        x="threshold", ylabel="Net benefit", xlabel="Threshold probability for recorded CVD event")
    ax.figure.savefig(output / "decision_curve.png", dpi=220, bbox_inches="tight")
    a.plt.close(ax.figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decision-curve-only", action="store_true")
    options = parser.parse_args()
    results = a.ROOT / "results"
    output = results / "clinical_revision" / "precision_checks"
    output.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(a.ROOT.parent / "data/basic_data.csv", na_values=" ")
    x = data[a.BASE].astype(float)
    for column in ("age", "sbp", "tchol", "hdl"):
        x[column] = x[column].where(x[column] > 0)
    y = data[a.OUTCOME].to_numpy(int)
    dev, test = a.train_test_split(np.arange(len(x)), test_size=.2, stratify=y, random_state=a.SEED)
    holdout = pd.read_csv(results / "holdout_predictions.csv")
    assert np.array_equal(test, holdout.row)
    assert np.array_equal(y[test], holdout.observed)
    p = holdout.probability.to_numpy()
    observed = y[test]
    args = SimpleNamespace(smoke=False, smote=False, inner_folds=3, cutoff="youden")
    baseline = ("Logistic regression", "Age and sex")
    selected = ("Logistic regression", "ASCVD")
    a.SETS[baseline[1]] = ["age", "sex"]
    fitted = a.evaluate_context(x, y, dev, x.iloc[test], "precision_checks",
                                [baseline, selected], args, output)
    age_sex = fitted[baseline][0]
    assert np.allclose(fitted[selected][0], p)
    previous = pd.read_csv(results / "clinical_revision" / "sensitivity.csv")
    baseline_auc = a.roc_auc_score(observed, age_sex)
    assert np.isclose(baseline_auc, previous.loc[previous.model.eq("Age and sex"), "roc_auc"].item())
    decision_curve(observed, p, age_sex, output)
    if options.decision_curve_only:
        return

    rng = np.random.default_rng(a.SEED)
    classes = [np.flatnonzero(observed == label) for label in (0, 1)]
    differences = []
    for _ in range(5000):
        sample = np.concatenate([rng.choice(group, len(group), replace=True) for group in classes])
        differences.append(a.roc_auc_score(observed[sample], p[sample])
                           - a.roc_auc_score(observed[sample], age_sex[sample]))
    ci = np.quantile(differences, [.025, .975])
    pd.DataFrame([dict(pce_auc=a.roc_auc_score(observed, p), age_sex_auc=baseline_auc,
                       difference=a.roc_auc_score(observed, p)-baseline_auc,
                       lower_95=ci[0], upper_95=ci[1], replicates=len(differences))]).to_csv(
                           output / "paired_auc.csv", index=False)
    print("Paired bootstrap complete", flush=True)

    _, _, _, model, calibrator, imputer = fitted[selected]
    source = [column for column in a.BASE if column not in {"dbp", "ldl"}]
    rng = np.random.default_rng(a.SEED)
    background_rows = rng.choice(dev, 48, replace=False)
    explanation_rows = rng.choice(test, 150, replace=False)

    def predict(values):
        raw = pd.DataFrame(values, columns=source)
        for column in ("dbp", "ldl"):
            raw[column] = imputer.fill[column]
        encoded = a.engineer(raw)
        return calibrator.predict_proba(model.score(encoded)[:, None])[:, 1]

    background = imputer.transform(x.iloc[background_rows])[source]
    sample = imputer.transform(x.iloc[explanation_rows])[source]
    assert np.allclose(predict(sample), holdout.set_index("row").loc[explanation_rows, "probability"])
    budget = 30 * (2 * len(source) + 1)
    values = shap.PermutationExplainer(predict, background, seed=a.SEED)(
        sample, max_evals=budget, silent=True)
    assert np.allclose(values.base_values + values.values.sum(axis=1), predict(sample))
    pd.DataFrame(dict(feature=source, mean_absolute_shap=np.abs(values.values).mean(axis=0))).sort_values(
        "mean_absolute_shap", ascending=False).to_csv(output / "grouped_shap.csv", index=False)
    shap.plots.beeswarm(values, show=False)
    a.plt.savefig(output / "grouped_shap_beeswarm.png", dpi=220, bbox_inches="tight")
    a.plt.close()
    print("Grouped SHAP complete", flush=True)


if __name__ == "__main__":
    main()
