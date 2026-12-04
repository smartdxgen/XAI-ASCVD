import logging
from types import SimpleNamespace
import pandas as pd
import run_analysis as a

r = a.ROOT / "results"
out = r / "exploratory_catboost_ascvd"
out.mkdir(exist_ok=False)
logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(out / "analysis.log",encoding="utf-8"),logging.StreamHandler()])
data = pd.read_csv(a.ROOT.parent / "data/basic_data.csv",na_values=" ")
x = data[a.BASE].astype(float)
for col in ("age","sbp","tchol","hdl"):
    x[col] = x[col].where(x[col] > 0)
y = data[a.OUTCOME].to_numpy(int)
import numpy as np
dev, holdout=a.train_test_split(np.arange(len(x)),test_size=.2,stratify=y,random_state=a.SEED)
holdout_file = pd.read_csv(r / "holdout_predictions.csv")
assert np.array_equal(holdout,holdout_file.row)
pair = ("CatBoost","ASCVD")
args = SimpleNamespace(smoke=False,smote=False,inner_folds=3,cutoff="youden")
result = a.evaluate_context(x,y,dev,x.iloc[holdout],"exploratory_catboost",[pair],args,out)[pair]
a.explain(x,dev,holdout,y[holdout],result[0],result,out,False)
