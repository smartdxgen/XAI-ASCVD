"""Clinical summaries, subgroup analyses, and complete-case sensitivity.

Run clinical_precision_checks.py afterward for grouped SHAP, the paired
AUROC interval, and the comparative decision curve.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import brentq
from types import SimpleNamespace
import run_analysis as a

r=Path("results")
out=r/"clinical_revision"
out.mkdir(exist_ok=True)
d=pd.read_csv(a.ROOT.parent/"data/basic_data.csv",na_values=" ")
x=d[a.BASE].astype(float)
for c in ["age","sbp","tchol","hdl"]: x[c]=x[c].where(x[c]>0)
y=d[a.OUTCOME].to_numpy(int)
dev,test=a.train_test_split(np.arange(len(x)),test_size=.2,stratify=y,random_state=a.SEED)
h=pd.read_csv(r/"holdout_predictions.csv")
assert np.array_equal(test,h.row)
p=h.probability.to_numpy()
obs=y[test]
threshold=pd.read_csv(r/"05_final_holdout_metrics.csv").cutoff.iloc[0]
risk=h.assign(tertile=pd.qcut(p,3,labels=["Low","Middle","High"]))
risk.groupby("tertile",observed=True).agg(n=("observed","size"),events=("observed","sum"),observed_fraction=("observed","mean"),mean_probability=("probability","mean")).to_csv(out/"risk_tertiles.csv")
rng=np.random.default_rng(125)
rows=[]
for name,v in [("All",np.ones(len(test),bool)),("Sex code 0",x.iloc[test].sex.eq(0)),("Sex code 1",x.iloc[test].sex.eq(1)),("Diabetes absent",x.iloc[test].diabetes.eq(0)),("Diabetes present",x.iloc[test].diabetes.eq(1)),("Age <50",x.iloc[test].age.lt(50)),("Age ≥50",x.iloc[test].age.ge(50))]:
    yy,pp=obs[v],p[v]
    boot=[a.roc_auc_score(yy[i],pp[i]) for i in [np.concatenate([rng.choice(j,len(j)) for j in [np.flatnonzero(yy==0),np.flatnonzero(yy==1)]]) for _ in range(500)]]
    rows.append(dict(group=name,n=len(yy),events=yy.sum(),auc=a.roc_auc_score(yy,pp),lower=np.quantile(boot,.025),upper=np.quantile(boot,.975)))
pd.DataFrame(rows).to_csv(out/"subgroups.csv",index=False)
def cal(yy,pp):
    z=logit(np.clip(pp,1e-7,1-1e-7))
    intercept=brentq(lambda b:expit(z+b).mean()-yy.mean(),-30,30)
    lr=a.LogisticRegression(C=1e6).fit(z[:,None],yy)
    return [intercept,lr.coef_[0,0]]
rows=[]
for kind,pp in [("Raw",h.raw_probability.to_numpy()),("Calibrated",p)]:
    i=rng.integers(0,len(pp),size=(1000,len(pp)))
    bounds=np.quantile([cal(obs[j],pp[j]) for j in i],[.025,.975],axis=0)
    for k,(name,value) in enumerate(zip(["Calibration-in-the-large","Calibration slope"],cal(obs,pp))):
        rows.append(dict(stage=kind,metric=name,estimate=value,lower=bounds[0,k],upper=bounds[1,k]))
pd.DataFrame(rows).to_csv(out/"calibration.csv",index=False)
args=SimpleNamespace(smoke=False,smote=False,inner_folds=3,cutoff="youden")
a.SETS["Age and sex"]=["age","sex"]
baseline=a.evaluate_context(x,y,dev,x.iloc[test],"age_sex",[("Logistic regression","Age and sex")],args,out)
complete_dev=dev[x.iloc[dev].notna().all(axis=1)]
complete_test=test[x.iloc[test].notna().all(axis=1)]
pair=("Logistic regression","ASCVD")
cc=a.evaluate_context(x,y,complete_dev,x.iloc[complete_test],"complete_case",[pair],args,out)
rows=[]
for name,fit,ix in [("Age and sex",next(iter(baseline.values())),test),("Complete-case PCE-style",cc[pair],complete_test)]:
    rows.append(dict(model=name,n=len(ix),events=y[ix].sum(),**a.measure(y[ix],fit[0],fit[2]["cutoff"])))
mask=h.row.isin(complete_test)
rows.append(dict(model="Main model on complete holdout subset",n=mask.sum(),events=h.loc[mask,"observed"].sum(),**a.measure(obs[mask],p[mask],threshold)))
pd.DataFrame(rows).to_csv(out/"sensitivity.csv",index=False)
print("Clinical revision analyses complete")
