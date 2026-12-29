import json, glob, re, os, difflib, numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, recall_score, precision_score

norm=lambda s:re.sub("[^a-z]","",str(s).lower().replace("&","and"))
d=pd.read_csv("data/crop_production.csv").dropna(subset=["Production"])
d.columns=["state","district","year","season","crop","area","production"]
for c in ["state","district","season","crop"]: d[c]=d[c].str.strip()
d["district"]=d.district.str.title()
d=d[(d.crop!="Coconut")&(d.year<2015)].drop_duplicates()   # coconut uses nuts; 2015 is incomplete
h=d.groupby(["state","district","crop","year"],as_index=False)[["area","production"]].sum()
h=h[(h.production>0)&(h.area>0)]
K=["state","district","crop"]; h=h.sort_values(K+["year"]); g=h.groupby(K)
roll=lambda c,f:g[c].transform(lambda s:getattr(s.rolling(5,min_periods=4),f)())
h["baseline"]=roll("production","mean"); h["ratio"]=h.production/h.baseline
h["ratio_prev"]=g.ratio.shift(); h["area_ratio"]=h.area/roll("area","mean")
h["yield_ratio"]=(h.production/h.area)/(h.baseline/roll("area","mean"))
h["volatility"]=roll("production","std")/h.baseline; h["growth"]=g.production.pct_change().clip(-1,5)
sy=h.groupby(["state","crop","year"]).ratio.median().rename("state_trend").reset_index(); h=h.merge(sy,how="left")
h=h.sort_values(K+["year"]); g=h.groupby(K)
h["next_year"]=g.year.shift(-1); h["next_prod"]=g.production.shift(-1)
h["target_ratio"]=(h.next_prod/h.baseline).where(h.next_year==h.year+1)
F=["ratio","ratio_prev","area_ratio","yield_ratio","volatility","growth","state_trend"]
m=h.dropna(subset=["baseline"]); t=m.dropna(subset=["target_ratio"]); y=(t.target_ratio<0.8).astype(int)
ty=t.year+1; tr,va,te=ty<=2010,ty.isin([2011,2012]),ty>=2013
X=t[F].fillna(1)
models={"Logistic Regression":make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)),
 "Random Forest":RandomForestClassifier(n_estimators=100,max_depth=10,n_jobs=-1,random_state=1),
 "XGBoost":xgb.XGBClassifier(n_estimators=200,max_depth=4,learning_rate=.05),
 "LightGBM":lgb.LGBMClassifier(n_estimators=200,num_leaves=15,learning_rate=.03,verbose=-1)}
met={}
for n,mod in models.items():
    mod.fit(X[tr],y[tr]); r={}
    for part,mask in [("validation",va),("test",te)]:
        p=mod.predict_proba(X[mask])[:,1]
        r.update({f"{part} ROC-AUC":roc_auc_score(y[mask],p),f"{part} PR-AUC":average_precision_score(y[mask],p)})
    r.update({"test precision":precision_score(y[te],p>=.5,zero_division=0),"test recall":recall_score(y[te],p>=.5),"test shortage rate":y[te].mean()})
    met[n]={k:round(float(v),3) for k,v in r.items()}
best=max(["XGBoost","LightGBM"],key=lambda n:met[n]["validation PR-AUC"])
reg=lgb.LGBMRegressor(n_estimators=200,learning_rate=.03,objective="mae",verbose=-1).fit(X[tr|va],t.target_ratio[tr|va].clip(0,3))
mae=float(np.abs(reg.predict(X[te])-t.target_ratio[te].clip(0,3)).mean()); naive=float(np.abs(t.ratio[te]-t.target_ratio[te].clip(0,3)).mean())
now=m.groupby(K).tail(1); now=now[now.year>=2009].copy(); Z=now[F].fillna(1)
mod=models[best]; now["probability"]=mod.predict_proba(Z)[:,1]
sv=mod.get_booster().predict(xgb.DMatrix(Z),pred_contribs=True) if best=="XGBoost" else mod.predict(Z,pred_contrib=True)
for i,f in enumerate(F): now["shap_"+f]=sv[:,i]
now["forecast"]=reg.predict(Z)*now.baseline; now["deficit"]=(now.baseline-now.forecast).clip(lower=0)

assert best=="XGBoost","the app simulator loads an XGBoost model"
mod.get_booster().save_model("data/model.json")
# boundaries and centroids
feats=[]
for fn in glob.glob("data/geo/*.geojson"): feats+=json.load(open(fn))["features"]
names=[(norm(f["properties"]["st_nm"]),norm(f["properties"]["district"])) for f in feats]
alias={"ahmadnagar":"ahmednagar","nasik":"nashik","orissa":"odisha","pondicherry":"puducherry"}
keys={}
for s,dist in h[["state","district"]].drop_duplicates().values:
    ns,nd=norm(s),norm(dist); nd=alias.get(nd,nd)
    pool=[b for a,b in names if a==ns] or [b for a,b in names]
    hit=difflib.get_close_matches(nd,pool,1,0.82)
    if hit: keys[(s,dist)]=(ns,hit[0])
def pts(c): return [c] if isinstance(c[0],(int,float)) else [p for x in c for p in pts(x)]
geo=[]
for f,(s,n) in zip(feats,names):
    c=f["geometry"]["coordinates"]; a=np.array(pts(c))
    def thin(c): 
        if isinstance(c[0][0],(int,float)):
            step=max(1,len(c)//60); r=[[round(p[0],3),round(p[1],3)] for p in c[::step]]; return r+[r[0]]
        return [thin(x) for x in c]
    geo.append({"type":"Feature","id":s+"|"+n,"properties":{"state":f["properties"]["st_nm"],"district":f["properties"]["district"],"lat":float(a[:,1].mean()),"lon":float(a[:,0].mean())},"geometry":{"type":f["geometry"]["type"],"coordinates":thin(c)}})
json.dump({"type":"FeatureCollection","features":geo},open("data/districts.geojson","w"),separators=(",",":"))
for x in (now,h):
    x["gid"]=[ "|".join(keys[k]) if k in keys else "" for k in zip(x.state,x.district)]
now[K+["gid","year","production","baseline","probability","forecast","deficit"]+F+["shap_"+f for f in F]].round(4).to_csv("data/predictions.csv.gz",index=False)
h[K+["gid","year","area","production"]].to_csv("data/history.csv.gz",index=False)
json.dump({"best":best,"models":met,"production_mae":mae,"naive_mae":naive},open("data/metrics.json","w"),indent=1)
print(best,json.dumps(met),mae,naive,len(now),len(geo),len(keys),h[["state","district"]].drop_duplicates().shape[0])
