"""Exploratory paired holdout comparison using the archived split and pipeline."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

import run_analysis as a


def explain_original_basic(x, dev, test, obs, probabilities, cutoff, model, calibrator, imputer, output):
    """Exact interventional attributions on the calibrated log-odds scale."""
    def encoded(indices):
        frame = a.engineer(imputer.transform(x.iloc[indices]))
        return model.scaler.transform(model.encode(frame))

    reference = encoded(dev).mean(axis=0)
    test_values = encoded(test)
    coefficients = model.estimator.coef_.ravel() * calibrator.coef_.item()
    intercept = model.estimator.intercept_.item() * calibrator.coef_.item() + calibrator.intercept_.item()
    baseline = intercept + reference @ coefficients
    contributions = (test_values - reference) * coefficients
    groups = a.BASE
    # Model.encode retains noncategorical columns, then appends two dummies per binary field.
    n_continuous = len(a.NUM)
    grouped = np.column_stack([contributions[:, :n_continuous],
        contributions[:, n_continuous:].reshape(len(test), len(a.CAT), 2).sum(axis=2)])
    np.testing.assert_allclose(expit(baseline + grouped.sum(axis=1)), probabilities, atol=1e-10)
    if imputer.models:
        raise ValueError("The published Original Basic equation assumes median/mode imputation.")
    names = model.encode(a.engineer(imputer.transform(x.iloc[test[:1]]))).columns
    raw_coefficients = coefficients / model.scaler.scale_
    raw_intercept = intercept - model.scaler.mean_ @ raw_coefficients
    raw_design = model.encode(a.engineer(imputer.transform(x.iloc[test])))
    np.testing.assert_allclose(expit(raw_intercept + raw_design @ raw_coefficients),
                               probabilities, atol=1e-10)
    equation = {
        "intercept": raw_intercept,
        "coefficients": dict(zip(names, raw_coefficients)),
        "impute": {name: float(value) for name, value in imputer.fill.items()},
        "holdout_classification_cutoff": cutoff,
    }
    (output / "original_basic_equation.json").write_text(json.dumps(equation, indent=2), encoding="utf-8")
    rng = np.random.default_rng(a.SEED)
    absolute = np.abs(grouped)
    samples = np.stack([absolute[rng.integers(len(test), size=len(test))].mean(axis=0)
                        for _ in range(2000)])
    lo, hi = np.quantile(samples, [.025, .975], axis=0)
    importance = pd.DataFrame({"predictor": groups, "mean_abs_log_odds": absolute.mean(axis=0),
                               "lower_95": lo, "upper_95": hi})
    importance = importance.sort_values("mean_abs_log_odds", ascending=False)
    importance.to_csv(output / "original_basic_shap.csv", index=False)
    fig, ax = a.plt.subplots(figsize=(7, 4))
    center = importance.mean_abs_log_odds
    ax.errorbar(center, importance.predictor,
                xerr=[center-importance.lower_95, importance.upper_95-center],
                fmt="o", capsize=3)
    ax.invert_yaxis()
    ax.set_xlabel("Mean absolute SHAP contribution (calibrated log odds)")
    fig.tight_layout()
    fig.savefig(output / "original_basic_shap.png", dpi=180)
    a.plt.close(fig)
    flagged = probabilities >= cutoff
    cases = []
    for label, event, positive in (("TP", 1, True), ("FP", 0, True),
                                   ("FN", 1, False), ("TN", 0, False)):
        eligible = np.flatnonzero((obs == event) & (flagged == positive))
        if not len(eligible):
            continue
        i = eligible[np.argmin(np.abs(probabilities[eligible] - np.median(probabilities[eligible])))]
        for predictor, impact in zip(groups, grouped[i]):
            cases.append({"classification": label, "predictor": predictor, "log_odds_contribution": impact,
                          "reference_log_odds": baseline, "predicted_probability": probabilities[i]})
    pd.DataFrame(cases).to_csv(output / "original_basic_shap_examples.csv", index=False)


def main():
    root = a.ROOT / "results"
    output = root / "logistic_holdout_comparison"
    output.mkdir(exist_ok=True)
    data = pd.read_csv(a.ROOT.parent / "data/basic_data.csv", na_values=" ")
    x = data[a.BASE].astype(float)
    for column in ("age", "sbp", "tchol", "hdl"):
        x[column] = x[column].where(x[column] > 0)
    y = data[a.OUTCOME].to_numpy(int)
    dev, test = a.train_test_split(
        np.arange(len(y)), test_size=.2, stratify=y, random_state=a.SEED
    )
    saved = pd.read_csv(root / "holdout_predictions.csv")
    np.testing.assert_array_equal(saved.row, test)
    np.testing.assert_array_equal(saved.observed, y[test])
    obs = y[test]
    archive = pd.read_csv(root / "05_final_holdout_metrics.csv").iloc[0]
    basic = ("Logistic regression", "Original Basic")
    args = SimpleNamespace(smoke=False, smote=False, inner_folds=3, cutoff="youden")
    p_basic, _, spec, model, calibrator, imputer = a.evaluate_context(
        x, y, dev, x.iloc[test], "original_basic", [basic], args, output
    )[basic]
    explain_original_basic(x, dev, test, obs, p_basic, spec["cutoff"], model, calibrator, imputer, output)
    predictions = {"PCE-inspired": saved.probability.to_numpy(), "Original Basic": p_basic}
    cutoffs = {"PCE-inspired": archive.cutoff, "Original Basic": spec["cutoff"]}
    metrics, deciles, calibration = [], [], []
    holdout = x.iloc[test]
    groups = {
        "Overall": np.ones(len(test), dtype=bool),
        "Age <50": holdout.age.lt(50), "Age ≥50": holdout.age.ge(50),
        "Diabetes absent": holdout.diabetes.eq(0), "Diabetes present": holdout.diabetes.eq(1),
        "Sex code 0": holdout.sex.eq(0), "Sex code 1": holdout.sex.eq(1),
    }
    for name, p in predictions.items():
        metrics.append({"model": name, "cutoff": cutoffs[name], **a.measure(obs, p, cutoffs[name]),
                        "scaled_brier": 1 - np.mean((obs - p)**2) / obs.var()})
        bins = pd.DataFrame({"p": p, "event": obs, "decile": pd.qcut(p, 10, duplicates="drop").codes + 1})
        deciles.append(bins.groupby("decile").agg(n=("event", "size"), events=("event", "sum"),
                        observed=("event", "mean"), predicted=("p", "mean")).reset_index().assign(model=name))
        for group, mask in groups.items():
            yy, pp = obs[mask], p[mask]
            logits = logit(np.clip(pp, 1e-7, 1 - 1e-7))
            intercept = brentq(lambda b: expit(logits+b).mean()-yy.mean(), -30, 30)
            slope = a.LogisticRegression(C=1e6).fit(logits[:, None], yy).coef_[0, 0]
            calibration.append({"model": name, "group": group, "n": len(yy), "events": yy.sum(),
                                "intercept": intercept, "slope": slope, "brier": np.mean((yy-pp)**2)})
    metrics = pd.DataFrame(metrics)
    metrics.to_csv(output / "holdout_comparison.csv", index=False)
    pd.DataFrame(calibration).to_csv(output / "calibration.csv", index=False)
    deciles = pd.concat(deciles, ignore_index=True)
    deciles.to_csv(output / "calibration_deciles.csv", index=False)
    fig, ax = a.plt.subplots()
    ax.plot([0, .35], [0, .35], "--", color="gray")
    for name, frame in deciles.groupby("model"):
        ax.plot(frame.predicted, frame.observed, marker="o", label=name)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed event proportion")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "calibration_deciles.png", dpi=180)
    a.plt.close(fig)
    curves = []
    for threshold in np.linspace(.025, .30, 56).round(3):
        weight = threshold / (1 - threshold)
        row = {"threshold": threshold, "Classify all": obs.mean() - (1-obs.mean())*weight,
               "Classify none": 0.0}
        for name, p in predictions.items():
            positive = p >= threshold
            row[name] = np.mean(positive * (obs - (1-obs)*weight))
        curves.append(row)
    curves = pd.DataFrame(curves)
    curves.to_csv(output / "decision_curve.csv", index=False)
    ax = curves.plot(x="threshold", ylabel="Net benefit", xlabel="Threshold probability")
    ax.figure.tight_layout()
    ax.figure.savefig(output / "decision_curve.png", dpi=180)
    a.plt.close(ax.figure)
    rng = np.random.default_rng(a.SEED)
    strata = [np.flatnonzero(obs == label) for label in (0, 1)]
    deltas = []
    for _ in range(5000):
        i = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
        deltas.append(a.roc_auc_score(obs[i], predictions["PCE-inspired"][i])
                      - a.roc_auc_score(obs[i], p_basic[i]))
    lo, hi = np.quantile(deltas, [.025, .975])
    pd.DataFrame([{"difference_pce_minus_basic": metrics.roc_auc.iloc[0] - metrics.roc_auc.iloc[1],
                   "lower_95": lo, "upper_95": hi, "replicates": len(deltas)}]).to_csv(
        output / "paired_auroc.csv", index=False
    )
    print(metrics.to_string(index=False))
    print(f"Paired AUROC difference interval: {lo:.6f} to {hi:.6f}")


if __name__ == "__main__":
    main()
