"""Run the MASHAD comparison with python run_analysis.py [--smoke] [--smote]."""
import argparse
import json
import logging
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu
from sklearn.calibration import calibration_curve
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, matthews_corrcoef, precision_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
NUM = ["age", "sbp", "dbp", "tchol", "hdl", "ldl"]
CAT = ["sex", "smoking", "diabetes", "htn_treatment"]
BASE = NUM + CAT
OUTCOME = "total_CVD_event"
BANDS = {
    "age_band": ("age", list(range(30, 76, 5))),
    "sbp_band": ("sbp", [120, 130, 140, 160]),
    "dbp_band": ("dbp", [80, 85, 90, 100]),
    "tchol_band": ("tchol", [160, 200, 240, 280]),
    "hdl_band": ("hdl", [35, 45, 50, 60]),
    "ldl_band": ("ldl", [100, 130, 160, 190]),
}
ASCVD = ["ln_age", "ln_age_squared", "ln_tchol", "ln_hdl", "ln_sbp",
         "ln_age_x_ln_tchol", "ln_age_x_ln_hdl", "ln_age_x_ln_sbp", "ln_age_x_smoking"]
SCORE = ["score_age", "score_sbp", "score_tchol", "score_hdl", "score_age_x_smoking",
         "score_age_x_sbp", "score_age_x_tchol", "score_age_x_hdl", "score_age_x_diabetes"]
SETS = {
    "Original Basic": BASE,
    "Categorized Basic": list(BANDS) + ["joint_bp_stage"] + CAT,
    "Framingham": ["age", "age_squared", "sex", "smoking", "diabetes", "joint_bp_stage",
                   "tchol_band", "hdl_band", "ldl_band"],
    "ASCVD": ASCVD + CAT,
    "SCORE2": SCORE + CAT[:3],
}
FULL = list(dict.fromkeys(feature for features in SETS.values() for feature in features))
SETS["Comprehensive"] = FULL
REDUCED = "Reduced Comprehensive"
COVERAGE = {
    "age": ["age", "age_band", "age_squared", "ln_age", "ln_age_squared", "score_age"],
    "sbp": ["sbp", "sbp_band", "ln_sbp", "score_sbp"],
    "dbp": ["dbp", "dbp_band"],
    "tchol": ["tchol", "tchol_band", "ln_tchol", "score_tchol"],
    "hdl": ["hdl", "hdl_band", "ln_hdl", "score_hdl"],
    "ldl": ["ldl", "ldl_band"],
    **{name: [name] for name in CAT},
}
CATEGORICAL = CAT + list(BANDS) + ["joint_bp_stage"]
SCALED = {"Logistic regression", "ANN", "SVM"}
SEED = 125
LOG = logging.getLogger("mashad")
MODELS = {
    "Logistic regression": (LogisticRegression, [{"C": .1}, {"C": 1.0}]),
    "ANN": (MLPClassifier, [{"hidden_layer_sizes": (24,), "alpha": .01},
                            {"hidden_layer_sizes": (48, 16), "alpha": .005}]),
    "SVM": (SVC, [{"kernel": "linear", "C": .02}, {"kernel": "rbf", "C": 1.0}]),
    "AdaBoost": (AdaBoostClassifier, [{"n_estimators": 40}, {"n_estimators": 80, "learning_rate": .5}]),
    "CatBoost": (CatBoostClassifier, [{"depth": 4, "iterations": 100}, {"depth": 6, "iterations": 160}]),
    "Extra Trees": (ExtraTreesClassifier, [{"n_estimators": 100, "min_samples_leaf": 8},
                                          {"n_estimators": 150, "min_samples_leaf": 3}]),
    "Gradient Boosting": (GradientBoostingClassifier, [{"n_estimators": 75, "max_depth": 2},
                                                       {"n_estimators": 125, "max_depth": 3}]),
    "Random Forest": (RandomForestClassifier, [{"n_estimators": 100, "min_samples_leaf": 8},
                                              {"n_estimators": 150, "min_samples_leaf": 4}]),
    "XGBoost": (XGBClassifier, [{"n_estimators": 100, "max_depth": 3},
                               {"n_estimators": 150, "max_depth": 5}]),
}
DEFAULTS = {
    "Logistic regression": {"max_iter": 500},
    "ANN": {"max_iter": 100, "early_stopping": True},
    "SVM": {"cache_size": 512},
    "CatBoost": {"verbose": False, "allow_writing_files": False, "thread_count": 2},
    "Extra Trees": {"n_jobs": 2},
    "Random Forest": {"n_jobs": 2},
    "XGBoost": {"n_jobs": 2, "eval_metric": "logloss"},
}


class BasicImputer:
    """Fit median/mode or sequential regression models on observed training targets."""

    def __init__(self, method):
        self.method = method
        self.models = []

    def fit(self, data):
        self.fill = pd.concat([data[NUM].median(), data[CAT].mode().iloc[0]])
        if self.fill.isna().any():
            raise ValueError("A training predictor has no observed values")
        filled = data.fillna(self.fill)
        if self.method == "regression":
            for name in sorted(BASE, key=lambda name: data[name].isna().sum()):
                observed = data[name].notna()
                target = data.loc[observed, name]
                if target.nunique() < 2:
                    continue
                others = [column for column in BASE if column != name]
                scaler = StandardScaler().fit(filled.loc[observed, others])
                estimator = Ridge(alpha=1.0) if name in NUM else LogisticRegression(max_iter=300)
                estimator.fit(scaler.transform(filled.loc[observed, others]), target)
                lower, upper = target.min(), target.max()
                self.models.append((name, others, scaler, estimator, lower, upper))
                missing = ~observed
                if missing.any():
                    filled.loc[missing, name] = estimator.predict(
                        scaler.transform(filled.loc[missing, others])).clip(lower, upper)
        return self

    def transform(self, data):
        filled = data.fillna(self.fill).copy()
        for name, others, scaler, estimator, lower, upper in self.models:
            missing = data[name].isna()
            if missing.any():
                filled.loc[missing, name] = estimator.predict(
                    scaler.transform(filled.loc[missing, others])).clip(lower, upper)
        return filled


def engineer(raw):
    frame = raw.copy()
    for name, (source, cuts) in BANDS.items():
        frame[name] = pd.Series(np.searchsorted(cuts, raw[source], side="right"),
                                index=raw.index).where(raw[source].notna())
    frame["joint_bp_stage"] = frame[["sbp_band", "dbp_band"]].max(axis=1, skipna=False)
    frame["age_squared"] = raw.age ** 2
    for name in ("age", "tchol", "hdl", "sbp"):
        frame["ln_" + name] = np.log(raw[name])
    frame["ln_age_squared"] = frame.ln_age ** 2
    for name in ("ln_tchol", "ln_hdl", "ln_sbp", "smoking"):
        frame["ln_age_x_" + name] = frame.ln_age * frame[name]
    frame["score_age"] = (raw.age - 60) / 5
    frame["score_sbp"] = (raw.sbp - 120) / 20
    frame["score_tchol"] = raw.tchol / 38.67 - 6
    frame["score_hdl"] = (raw.hdl / 38.67 - 1.3) / .5
    for name in ("smoking", "sbp", "tchol", "hdl", "diabetes"):
        source = "score_" + name if name in NUM else name
        frame["score_age_x_" + name] = frame.score_age * frame[source]
    return frame[FULL]


def rank_features(frame, y):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Features .* are constant")
        warnings.filterwarnings("ignore", message="invalid value encountered in divide")
        scores, _ = f_classif(frame, y)
    return pd.Series(scores, index=frame.columns).fillna(-np.inf).sort_values(
        ascending=False, kind="stable").index.tolist()


def choose_features(feature_set, ranked, size):
    if feature_set != REDUCED:
        return SETS[feature_set]
    required = {next(feature for feature in ranked if feature in eligible)
                for eligible in COVERAGE.values()}
    for feature in ranked:
        if len(required) >= size:
            break
        required.add(feature)
    return [feature for feature in ranked if feature in required]


def training_data(x, y, validation, method, oversample):
    imputer = BasicImputer(method).fit(x)
    raw = imputer.transform(x)
    frame = engineer(raw)
    ranked = rank_features(frame, y)
    if oversample:
        from imblearn.over_sampling import SMOTENC
        minority = np.bincount(y).min()
        sampler = SMOTENC(categorical_features=CAT, random_state=SEED,
                          k_neighbors=min(5, minority - 1))
        scaler = StandardScaler()
        raw[NUM] = scaler.fit_transform(raw[NUM])
        sampled, y = sampler.fit_resample(raw, y)
        sampled[NUM] = scaler.inverse_transform(sampled[NUM])
        frame = engineer(sampled)
    return frame, y, engineer(imputer.transform(validation)), ranked, imputer


class Model:
    def __init__(self, name, columns, parameters):
        factory = MODELS[name][0]
        self.name = name
        self.columns = columns
        self.estimator = factory(**(DEFAULTS.get(name, {}) | {"random_state": SEED} | parameters))
        self.encoder_columns = [column for column in columns if column in CATEGORICAL]
        self.scaler = StandardScaler() if name in SCALED else None

    def encode(self, frame):
        values = frame[self.columns].copy()
        if self.name == "CatBoost":
            for column in self.encoder_columns:
                values[column] = values[column].astype(int).astype(str)
            return values
        for column in self.encoder_columns:
            levels = range(len(BANDS[column][1]) + 1) if column in BANDS else (
                range(5) if column == "joint_bp_stage" else range(2))
            values[column] = pd.Categorical(values[column], categories=levels)
        return pd.get_dummies(values, columns=self.encoder_columns, dtype=float)

    def fit(self, frame, y):
        values = self.encode(frame)
        extra = {"cat_features": self.encoder_columns} if self.name == "CatBoost" else {}
        if self.scaler is not None:
            values = self.scaler.fit_transform(values)
        self.estimator.fit(values, y, **extra)
        return self

    def score(self, frame):
        values = self.encode(frame)
        if self.scaler is not None:
            values = self.scaler.transform(values)
        if hasattr(self.estimator, "decision_function"):
            return np.asarray(self.estimator.decision_function(values)).reshape(-1)
        probability = np.clip(self.estimator.predict_proba(values)[:, 1], 1e-7, 1 - 1e-7)
        return np.log(probability / (1 - probability))


def measure(y, p, cutoff):
    pred = p >= cutoff
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(roc_auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p),
                accuracy=accuracy_score(y, pred), f1=f1_score(y, pred, zero_division=0),
                precision=precision_score(y, pred, zero_division=0), sensitivity=tp / (tp + fn),
                specificity=tn / (tn + fp), mcc=matthews_corrcoef(y, pred),
                brier=brier_score_loss(y, p), tn=tn, fp=fp, fn=fn, tp=tp)


def evaluate_context(x, y, indices, validation, fold, combinations, args, output):
    train, target = x.iloc[indices], y[indices]
    splitter = StratifiedKFold(args.inner_folds, shuffle=True, random_state=SEED)
    inner = list(splitter.split(train, target))
    pd.DataFrame([(split, indices[position]) for split, (_, test) in enumerate(inner, 1)
                  for position in test], columns=["inner_fold", "row"]).to_csv(
                      output / f"inner_assignments_{fold}.csv", index=False)
    methods = ["baseline"] if args.smoke else ["baseline", "regression"]
    sampling = [False, True] if args.smote else [False]
    options = [(method, over) for method in methods for over in sampling]
    cache = {
        (method, over): [training_data(train.iloc[a], target[a], train.iloc[b], method, over)
                         for a, b in inner]
        for method, over in options
    }
    searches, fitted = [], {}
    finals = {}
    for name, feature_set in combinations:
        LOG.info("Context %s | %s | %s", fold, name, feature_set)
        best = None
        parameter_grid = MODELS[name][1][:1] if args.smoke else MODELS[name][1]
        sizes = ([10] if args.smoke else [10, 15, 20]) if feature_set == REDUCED else [len(SETS[feature_set])]
        for method, over in options:
            for parameters in parameter_grid:
                for size in sizes:
                    predictions = np.empty(len(train))
                    fold_auc = []
                    record = dict(context=fold, model=name, feature_set=feature_set,
                                  imputation=method, smote=over, size=size, parameters=json.dumps(parameters))
                    try:
                        for (_, valid), (frame, labels, test, ranked, _) in zip(inner, cache[method, over]):
                            features = choose_features(feature_set, ranked, size)
                            model = Model(name, features, parameters).fit(frame, labels)
                            predictions[valid] = model.score(test)
                            fold_auc.append(roc_auc_score(target[valid], predictions[valid]))
                        score = np.mean(fold_auc)
                    except Exception as error:
                        LOG.exception("Candidate failed")
                        searches.append(record | {"error": repr(error)})
                        continue
                    searches.append(record | {"inner_auc": score, "inner_fold_auc": json.dumps(fold_auc)})
                    if best is None or score > best[0]:
                        best = score, method, over, parameters, size, predictions.copy()
        if best is None:
            pd.DataFrame(searches).to_csv(output / f"search_{fold}.csv", index=False)
            raise RuntimeError(f"All candidates failed for {name}, {feature_set}")
        score, method, over, parameters, size, predictions = best
        calibrator = LogisticRegression(C=1e4).fit(predictions.reshape(-1, 1), target)
        training_p = calibrator.predict_proba(predictions.reshape(-1, 1))[:, 1]
        if args.cutoff == "youden":
            fpr, tpr, thresholds = roc_curve(target, training_p)
            cutoff = float(thresholds[1:][np.argmax((tpr - fpr)[1:])])
        else:
            cutoff = .5
        if (method, over) not in finals:
            finals[method, over] = training_data(train, target, validation, method, over)
        frame, labels, test, ranked, imputer = finals[method, over]
        features = choose_features(feature_set, ranked, size)
        model = Model(name, features, parameters).fit(frame, labels)
        raw_score = model.score(test)
        probability = calibrator.predict_proba(raw_score.reshape(-1, 1))[:, 1]
        raw_probability = None if name == "SVM" else 1 / (1 + np.exp(-np.clip(raw_score, -700, 700)))
        settings = dict(model=name, feature_set=feature_set, inner_auc=float(score), imputation=method,
                        smote=over, parameters=parameters, cutoff=cutoff, features=features)
        LOG.info("Selected %s", json.dumps(settings))
        fitted[name, feature_set] = (probability, raw_probability, settings, model, calibrator, imputer)
    pd.DataFrame(searches).to_csv(output / f"search_{fold}.csv", index=False)
    return fitted


def describe(x, y, output):
    rows = []
    groups = {"total": np.ones(len(y), dtype=bool), "event": y == 1, "no_event": y == 0}
    observed = engineer(x)
    for feature in FULL:
        values = {name: observed.loc[mask, feature].dropna() for name, mask in groups.items()}
        levels = sorted(values["total"].unique())
        event, control = values["event"], values["no_event"]
        if feature not in CATEGORICAL:
            test = "Mann–Whitney U"
            p = mannwhitneyu(event, control).pvalue if len(event) and len(control) else np.nan
        else:
            table = pd.crosstab(y, observed[feature].to_numpy()).reindex(index=[0, 1], fill_value=0)
            test, p = "Unavailable", np.nan
            if len(levels) == 2 and (table.sum(axis=1) > 0).all():
                test, p = "Fisher exact", fisher_exact(table).pvalue
            elif len(levels) > 2 and (table.sum(axis=1) > 0).all():
                test, p = "Pearson chi-square", chi2_contingency(table, correction=False).pvalue
        for name, series in values.items():
            row = dict(feature=feature, group=name, observed=len(series),
                       missing=int(groups[name].sum()) - len(series), test=test, p_value=p)
            if feature not in CATEGORICAL:
                rows.append(row | dict(mean=series.mean(), sd=series.std(), variance=series.var(),
                                       median=series.median(), q1=series.quantile(.25), q3=series.quantile(.75)))
            else:
                for level in levels:
                    count = int(series.eq(level).sum())
                    rows.append(row | dict(level=int(level), count=count,
                                           percent=100 * count / len(series) if len(series) else np.nan))
    pd.DataFrame(rows).to_csv(output / "02_cohort_baseline.csv", index=False)


def write_feature_table(output):
    rows = []
    labels = {"age": "years", "sbp": "mmHg", "dbp": "mmHg", "tchol": "mg/dL",
              "hdl": "mg/dL", "ldl": "mg/dL", "joint_bp_stage": "Maximum of SBP and DBP bands",
              "age_squared": "age ^ 2", "ln_age_squared": "ln(age) ^ 2",
              "score_age": "(age - 60) / 5", "score_sbp": "(sbp - 120) / 20",
              "score_tchol": "tchol / 38.67 - 6", "score_hdl": "(hdl / 38.67 - 1.3) / 0.5"}
    for name, (source, cuts) in BANDS.items():
        labels[name] = f"{source} cutoffs {cuts} (lower inclusive)"
    for name in ("age", "tchol", "hdl", "sbp"):
        labels[f"ln_{name}"] = f"Natural log of {name}"
    for name in FULL:
        if "_x_" in name:
            left, right = name.split("_x_")
            if name.startswith("score_") and right in NUM:
                right = "score_" + right
            labels[name] = f"{left} multiplied by {right}"
        membership = {group: "✓" if name in columns else "" for group, columns in SETS.items()}
        rows.append(dict(feature=name, definition=labels.get(name, "Binary 0/1"),
                         **membership, **{REDUCED: "Fold-dependent"}))
    pd.DataFrame(rows).to_csv(output / "01_feature_membership.csv", index=False, encoding="utf-8-sig")


def calibration_statistics(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    logits = np.log(p / (1 - p))
    fitted = LogisticRegression(C=1e6).fit(logits.reshape(-1, 1), y)
    return dict(brier=brier_score_loss(y, p), intercept=fitted.intercept_[0],
                slope=fitted.coef_[0, 0])


def plot_results(y, calibrated, raw, cutoff, summary, output):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    fpr, tpr, _ = roc_curve(y, calibrated)
    axes[0].plot(fpr, tpr, label=f"AUC {roc_auc_score(y, calibrated):.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="Holdout ROC")
    axes[0].legend()
    calibration = []
    for label, p in (("Raw", raw), ("Calibrated", calibrated)):
        if p is None:
            continue
        rate, predicted = calibration_curve(y, p, n_bins=8, strategy="quantile")
        axes[1].plot(predicted, rate, ".-", label=label)
        calibration.append(dict(stage=label, **calibration_statistics(y, p)))
    axes[1].plot([0, 1], [0, 1], "--", color="gray")
    axes[1].set(xlabel="Mean predicted probability", ylabel="Observed event fraction", title="Holdout calibration")
    axes[1].legend()
    matrix = confusion_matrix(y, calibrated >= cutoff, labels=[0, 1])
    axes[2].imshow(matrix, cmap="Blues")
    for (row, col), value in np.ndenumerate(matrix):
        axes[2].text(col, row, str(value), ha="center", va="center",
                     color="white" if value > matrix.max() / 2 else "black")
    axes[2].set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted class",
                ylabel="Observed class", title=f"Holdout cutoff {cutoff:.3f}")
    fig.savefig(output / "holdout_evaluation.png", dpi=220)
    plt.close(fig)
    auc = summary.pivot(index="model", columns="feature_set", values="roc_auc_mean")
    fig, ax = plt.subplots(figsize=(13, 6), layout="constrained")
    chart = ax.imshow(auc, cmap="Blues", vmin=.5, vmax=1)
    ax.set(xticks=range(len(auc.columns)), xticklabels=auc.columns,
           yticks=range(len(auc)), yticklabels=auc.index, title="Mean outer-fold ROC AUC")
    ax.tick_params(axis="x", labelrotation=22)
    for (row, col), value in np.ndenumerate(auc.to_numpy()):
        ax.text(col, row, f"{value:.3f}", ha="center", va="center",
                color="white" if value > .78 else "black")
    fig.colorbar(chart, ax=ax, label="ROC AUC")
    fig.savefig(output / "outer_auc_comparison.png", dpi=220)
    plt.close(fig)
    return calibration


def explain(x, development, holdout, y, probabilities, result, output, smoke):
    import shap

    _, _, settings, model, calibrator, imputer = result
    columns = settings["features"]
    rng = np.random.default_rng(SEED)
    background_indices = rng.choice(development, min(len(development), 24 if smoke else 48), replace=False)
    background = engineer(imputer.transform(x.iloc[background_indices]))[columns]
    test = engineer(imputer.transform(x.iloc[holdout]))[columns]

    def predict(values):
        frame = pd.DataFrame(values, columns=columns)
        return calibrator.predict_proba(model.score(frame).reshape(-1, 1))[:, 1]

    explainer = shap.PermutationExplainer(predict, background, seed=SEED)
    sample = rng.choice(len(test), min(len(test), 12 if smoke else 150), replace=False)
    budget = (2 * len(columns) + 1) * (1 if smoke else 3)
    global_values = explainer(test.iloc[sample], max_evals=budget, silent=True)
    importance = pd.DataFrame({"feature": columns, "mean_absolute_shap": np.abs(global_values.values).mean(axis=0)})
    importance.sort_values("mean_absolute_shap", ascending=False).to_csv(output / "shap_global.csv", index=False)
    for kind, plot in (("bar", shap.plots.bar), ("beeswarm", shap.plots.beeswarm)):
        plot(global_values, max_display=15, show=False)
        plt.gcf().savefig(output / f"shap_{kind}.png", dpi=220, bbox_inches="tight")
        plt.close()
    cutoff = settings["cutoff"]
    local = []
    for observed in (0, 1):
        for predicted in (0, 1):
            group = np.flatnonzero((y == observed) & ((probabilities >= cutoff) == predicted))
            if not len(group):
                continue
            p = probabilities[group]
            chosen = group[np.argmin(abs(p - np.median(p)))]
            values = explainer(test.iloc[[chosen]], max_evals=budget, silent=True)[0]
            shap.plots.waterfall(values, max_display=12, show=False)
            plt.gcf().savefig(output / f"shap_local_{observed}_{predicted}.png", dpi=220, bbox_inches="tight")
            plt.close()
            local.extend(dict(row=int(holdout[chosen]), observed=observed, predicted=predicted,
                              probability=predict(test.iloc[[chosen]])[0], baseline=values.base_values,
                              feature=feature, value=value, shap=effect)
                         for feature, value, effect in zip(columns, values.data, values.values))
    pd.DataFrame(local).to_csv(output / "shap_local.csv", index=False)


def uncertainty(y, p, cutoff, draws):
    rng = np.random.default_rng(SEED)
    classes = [np.flatnonzero(y == label) for label in (0, 1)]
    results = []
    for _ in range(draws):
        indices = np.concatenate([rng.choice(group, len(group), replace=True) for group in classes])
        results.append(measure(y[indices], p[indices], cutoff))
    return pd.DataFrame(results).drop(columns=["tn", "fp", "fn", "tp"]).quantile([.025, .975]).T.rename(
        columns={.025: "lower_95", .975: "upper_95"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT.parent / "data" / "basic_data.csv")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smote", action="store_true")
    parser.add_argument("--cutoff", choices=["youden", "fixed"], default="youden")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    args = parser.parse_args()
    output = args.output or ROOT / ("smoke_results" if args.smoke else "results")
    output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(output / "analysis.log", encoding="utf-8"), logging.StreamHandler()])
    logging.captureWarnings(True)
    if args.smoke:
        args.outer_folds = args.inner_folds = 2
    data = pd.read_csv(args.data, na_values=" ")
    if data["File.No"].isna().any() or data["File.No"].duplicated().any():
        raise ValueError("Expected one row per participant with a unique nonmissing File.No")
    x = data[BASE].astype(float)
    if not data[OUTCOME].isin([0, 1]).all() or not x[CAT].stack().isin([0, 1]).all():
        raise ValueError("Expected an observed binary outcome and binary categorical predictors")
    y = data[OUTCOME].to_numpy(dtype=int)
    for column in ["age", "sbp", "tchol", "hdl"]:
        invalid = x[column].le(0)
        if invalid.any():
            LOG.warning("Treating %s nonpositive values in %s as missing", invalid.sum(), column)
            x.loc[invalid, column] = np.nan
    indices = np.arange(len(x))
    if args.smoke:
        indices, _ = train_test_split(indices, train_size=min(len(indices) - 1, 650),
                                      stratify=y, random_state=SEED)
    development, holdout = train_test_split(indices, test_size=.2, random_state=SEED, stratify=y[indices])
    LOG.info("Rows %s, events %s, development %s, holdout %s, settings %s",
             len(indices), y[indices].sum(), len(development), len(holdout), vars(args))
    LOG.info("Missing predictors %s", x.iloc[indices].isna().sum().to_dict())
    write_feature_table(output)
    describe(x.iloc[indices], y[indices], output)
    combinations = [(model, group) for model in MODELS for group in [*SETS, REDUCED]]
    splitter = StratifiedKFold(args.outer_folds, shuffle=True, random_state=SEED)
    fold_metrics, selected, prediction_frames = [], [], []
    assignments = [pd.DataFrame({"row": holdout, "outer_fold": "holdout"})]
    for fold, (train, test) in enumerate(splitter.split(development, y[development]), 1):
        train, test = development[train], development[test]
        assignments.append(pd.DataFrame({"row": test, "outer_fold": fold}))
        results = evaluate_context(x, y, train, x.iloc[test], fold, combinations, args, output)
        for probability, _, settings, *_ in results.values():
            cutoff = settings["cutoff"]
            metrics = measure(y[test], probability, cutoff)
            key = dict(fold=fold, model=settings["model"], feature_set=settings["feature_set"])
            fold_metrics.append(key | metrics | {"cutoff": cutoff})
            selected.append(key | settings)
            prediction_frames.append(pd.DataFrame(key | {"row": test, "observed": y[test],
                                                          "probability": probability, "cutoff": cutoff}))
        pd.DataFrame(fold_metrics).to_csv(output / "03_outer_fold_metrics.csv", index=False)
        pd.DataFrame(selected).to_json(output / "outer_selected_settings.json", orient="records", indent=2)
        pd.concat(assignments, ignore_index=True).to_csv(output / "outer_assignments.csv", index=False)
    metrics = pd.DataFrame(fold_metrics)
    grouped = metrics.groupby(["model", "feature_set"], sort=False)
    counts = ["tn", "fp", "fn", "tp"]
    names = [name for name in metrics.columns if name not in ["fold", "model", "feature_set", "cutoff", *counts]]
    summary = grouped[names].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary = summary.join(grouped[counts].sum()).reset_index()
    summary = summary.sort_values(["roc_auc_mean", "model", "feature_set"], ascending=[False, True, True])
    summary.to_csv(output / "04_model_comparison.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(output / "outer_predictions.csv", index=False)
    winner = tuple(summary.iloc[0][["model", "feature_set"]])
    reference = metrics.loc[(metrics.model == winner[0]) & (metrics.feature_set == winner[1]),
                            ["fold", "roc_auc"]].rename(columns={"roc_auc": "winner_roc_auc"})
    paired = metrics.merge(reference, on="fold", validate="many_to_one")
    paired["auc_difference_vs_winner"] = paired.roc_auc - paired.winner_roc_auc
    paired[["model", "feature_set", "fold", "auc_difference_vs_winner"]].to_csv(
        output / "paired_outer_auc_differences.csv", index=False)
    LOG.info("Winner by mean outer ROC AUC %s", winner)
    final = evaluate_context(x, y, development, x.iloc[holdout], "final", [winner], args, output)[winner]
    p, raw, settings, *_ = final
    cutoff = settings["cutoff"]
    observed = y[holdout]
    performance = measure(observed, p, cutoff)
    pd.DataFrame([settings | performance]).to_csv(output / "05_final_holdout_metrics.csv", index=False)
    pd.DataFrame({"row": holdout, "observed": observed, "probability": p, "raw_probability": raw,
                  "predicted": (p >= cutoff).astype(int)}).to_csv(output / "holdout_predictions.csv", index=False)
    uncertainty(observed, p, cutoff, 100 if args.smoke else 1000).to_csv(output / "holdout_intervals.csv")
    calibration = plot_results(observed, p, raw, cutoff, summary, output)
    pd.DataFrame(calibration).to_csv(output / "calibration.csv", index=False)
    explain(x, development, holdout, observed, p, final, output, args.smoke)
    report = f"""# MASHAD cardiovascular event prediction

Analyzed {len(indices):,} participants with {y[indices].sum():,} events. The stratified
holdout contained {len(holdout):,} participants with {observed.sum():,} events.
Mode: {'smoke test' if args.smoke else 'full analysis'}.

The highest mean outer-fold ROC AUC was {summary.iloc[0].roc_auc_mean:.3f} for
{winner[0]} with {winner[1]}. The locked procedure achieved holdout ROC AUC
{performance['roc_auc']:.3f}, average precision {performance['average_precision']:.3f},
and Brier score {performance['brier']:.3f}. Its cutoff {cutoff:.3f} yielded
sensitivity {performance['sensitivity']:.3f} and specificity {performance['specificity']:.3f}.
See the comparison and holdout CSVs for the other metrics and confusion matrices.

## Methods review

- Comprehensive contains 36 distinct predictors, including the separate age, SBP,
  and DBP bands added to the legacy 33-column input design.
- Baseline summaries use observed values. Derived terms preserve source missingness.
  Reported p-values are unadjusted, and chi-square tests are approximate in sparse categories.
- Fold training fits imputation, ranks and selects features, and applies any scaling
  or optional SMOTENC. Derived features are recomputed from imputed basic values.
- Hyperparameters and reduced subset size maximize mean inner validation ROC AUC.
  Sigmoid calibration and any Youden cutoff use inner out-of-fold scores.
- Outer folds compare all configurations on the same participants. The comparison
  includes fold standard deviations and paired fold differences. Fold estimates
  are dependent, and the winning outer estimate is subject to model-selection optimism.
- Holdout intervals are class-stratified percentile bootstrap intervals conditional on
  the fitted model and fixed cutoff. SVM margins do not have a raw probability scale.
- SHAP explains calibrated event probability on engineered features. Permutation
  SHAP can evaluate feature combinations outside observed relationships, so correlated
  transformations limit attribution interpretation. Local cases were selected
  at the median predicted risk within each available confusion-matrix cell.
- This is internal validation in a previously analyzed cohort. Score-inspired inputs use project-defined
  transformations and the results do not establish external or clinical validity.
"""
    (output / "report.md").write_text(report, encoding="utf-8")
    LOG.info("Finished all analyses in %s", output)


if __name__ == "__main__":
    main()
