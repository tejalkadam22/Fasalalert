import os, glob, json, numpy as np, pandas as pd, requests, shap, mlflow, geopandas as gpd
from xgboost import XGBClassifier
from lightgbm import LGBMRegressor
from sklearn.metrics import roc_auc_score
from sqlalchemy import create_engine

DB=os.getenv("DATABASE_URL","sqlite:///fasalalert.db")
D={"NASIK":(20.0,73.79,6.1),"PUNE":(18.52,73.86,9.4),"AHMADNAGAR":(19.09,74.74,4.5),"SOLAPUR":(17.66,75.91,4.3),
"JALGAON":(21.0,75.56,4.2),"DHULE":(20.9,74.77,2.0),"SATARA":(17.68,74.0,3.0),"NAGPUR":(21.15,79.09,4.7),
"LATUR":(18.4,76.57,2.5),"CHHATRAPATI SAMBHAJINAGAR":(19.88,75.34,3.7)}  # lat, lon, approx. population (million)
# crop: (mandi name, assumed kg per person per month)
C={"Onion":("Onion",1.2),"Tomato":("Tomato",0.9),"Potato":("Potato",1.6),"Wheat":("Wheat",5.0),"Rice":("Paddy(Common)",6.0)}
F=["crop","district","month","horizon","rain_dep","temp","humidity","supply_ratio","ratio_3m","price_change"]

def prices():
    m=pd.read_csv(glob.glob("data/Market*.csv")[0],skiprows=3,header=None,encoding="utf-8-sig")
    return {c:pd.to_numeric(m[m[1]==n].iloc[0,3:6],errors="coerce").mean() for c,(n,_) in C.items()}

def rain():
    r=pd.read_csv("data/rainfall_districtwise_daily_imd.csv")
    r=r[r.State=="MAHARASHTRA"].sort_values("Date").groupby("District").last()
    return pd.to_numeric(r["Cumulative Departue Per"].str.rstrip("%"),errors="coerce"),r.Date.max()

def weather(lat,lon):
    try:
        j=requests.get("https://api.open-meteo.com/v1/forecast",timeout=10,params={"latitude":lat,"longitude":lon,
          "daily":"temperature_2m_mean,relative_humidity_2m_mean","timezone":"Asia/Kolkata"}).json()["daily"]
        return np.mean(j["temperature_2m_mean"]),np.mean(j["relative_humidity_2m_mean"]),"Open-Meteo"
    except Exception: return 25.0,55.0,"fallback"

def demo_history(base):
    g=np.random.default_rng(7); rows=[]
    for d,(_,_,pop) in D.items():
        for c,(_,kg) in C.items():
            e=0; dem=pop*1000*kg
            for i,t in enumerate(pd.date_range("2019-01-01","2026-12-01",freq="MS")):
                rd=g.normal(0,25); temp=26+7*np.sin((t.month-2)*np.pi/6)+g.normal(0,1.5)
                e=.7*e+g.normal(0,.08)
                s=max(.4,1.03+e+.08*np.sin(t.month*np.pi/6)+.001*rd-.008*max(temp-31,0))
                rows.append((d,c,t,rd,temp,g.uniform(35,85),dem*s,dem,dem*s*1.3,base[c]*s**-1.8*(1+.003*i)/1.25))
    return pd.DataFrame(rows,columns="district crop date rain_dep temp humidity arrivals demand production price".split())

def official(h):
    """Overlay real weather, arrivals/price and production where available."""
    h["demo"]=True; h["weather_real"]=False
    if os.path.exists("data/arrivals.csv"):
        a=pd.read_csv("data/arrivals.csv",parse_dates=["date"]).dropna()
        for (d,c),s in a.groupby(["district","crop"]):
            s=s.set_index("date").resample("MS").agg({"arrivals":"sum","price":"mean"}).dropna().reset_index()
            if len(s)<36: print("Skipped (needs 36 months):",d,c); continue
            # demand = normal supply: mean arrivals of the previous 12 months
            s["demand"]=s.arrivals.rolling(12,min_periods=1).mean().shift().fillna(s.arrivals.iloc[0])
            s=s.assign(district=d,crop=c,demo=False,weather_real=False,rain_dep=0.0,temp=26.0,humidity=55.0,production=float("nan"))
            h=pd.concat([h[~((h.district==d)&(h.crop==c))],s],ignore_index=True)
    try:
        if not os.path.exists("data/weather.csv"):
            from fetch_data import fetch
            fetch(D)
        w=pd.read_csv("data/weather.csv",parse_dates=["date"]).set_index(["district","date"])
        k=pd.MultiIndex.from_frame(h[["district","date"]]); found=k.isin(w.index)
        for col in ["rain_dep","temp","humidity"]: h.loc[found,col]=w.reindex(k)[col].values[found]
        h["weather_real"]=found
    except Exception as err: print("NASA weather unavailable:",err)
    if os.path.exists("data/production.csv"):
        pr=pd.read_csv("data/production.csv")
        pr.to_sql("production",create_engine(DB),if_exists="replace",index=False)
    return h

def features(h):
    h=h.sort_values(["district","crop","date"]).copy(); g=h.groupby(["district","crop"])
    h["month"]=h.date.dt.month; h["supply_ratio"]=h.arrivals/h.demand
    h["ratio_3m"]=g.supply_ratio.transform(lambda x:x.rolling(3,min_periods=1).mean())
    h["price_change"]=g.price.pct_change().fillna(0)
    out=[]
    for k in (1,2,3):
        x=h.copy(); x["horizon"]=k; x["target"]=g.supply_ratio.shift(-k); out.append(x)
    x=pd.concat(out); x["crop"]=x["crop"].map({c:i for i,c in enumerate(C)}); x["district"]=x["district"].map({d:i for i,d in enumerate(D)})
    return h,x

def forecast(s):
    try:
        from prophet import Prophet
        m=Prophet(weekly_seasonality=False,daily_seasonality=False).fit(s.rename(columns={"date":"ds","price":"y"}))
        return m.predict(m.make_future_dataframe(3,freq="MS"))[["ds","yhat","yhat_lower","yhat_upper"]].tail(3),"Prophet"
    except Exception:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        y=ExponentialSmoothing(s.price.values,trend="add",seasonal="add",seasonal_periods=12).fit().forecast(3)
        ds=pd.date_range(s.date.max(),periods=4,freq="MS")[1:]
        return pd.DataFrame({"ds":ds,"yhat":y,"yhat_lower":y*.85,"yhat_upper":y*1.15}),"Holt-Winters"

def severity(p): return "Critical" if p>=.75 else "High" if p>=.5 else "Moderate" if p>=.25 else "Low"

def main():
    real=os.path.exists("data/history.csv")
    h=pd.read_csv("data/history.csv",parse_dates=["date"]) if real else official(demo_history(prices()))
    h,x=features(h); tr=x.dropna(subset=["target"]); cut=tr.date.max()-pd.DateOffset(months=12)
    a,b=tr[tr.date<=cut-pd.DateOffset(months=3)],tr[tr.date>cut]
    clf=XGBClassifier(n_estimators=150,max_depth=3,learning_rate=.05).fit(a[F],a.target<.9)
    reg=LGBMRegressor(n_estimators=150,learning_rate=.05,verbose=-1).fit(a[F],a.target)
    auc=roc_auc_score(b.target<.9,clf.predict_proba(b[F])[:,1])
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI","sqlite:///mlflow.db"))
    with mlflow.start_run():
        mlflow.log_params({"data":"real" if real else "demo","features":len(F)}); mlflow.log_metric("holdout_auc",auc)
    now=x[x.date==x.groupby(["district","crop"]).date.transform("max")].reset_index(drop=True)
    rd,rdate=rain(); wx={d:weather(*v[:2]) for d,v in D.items()}
    names,dn=list(C),list(D)
    for i,r in now.iterrows():
        d=dn[int(r.district)]; now.loc[i,["rain_dep","temp","humidity"]]=[rd.get(d,0),wx[d][0],wx[d][1]]
    p=clf.predict_proba(now[F])[:,1]; sup=reg.predict(now[F]); sv=shap.TreeExplainer(clf).shap_values(now[F])
    res=[]
    for i,r in now.iterrows():
        d=dn[int(r.district)]; top=np.argsort(-np.abs(sv[i]))[:4]
        res.append(dict(district=d,crop=names[int(r.crop)],month=str((r.date+pd.DateOffset(months=int(r.horizon))).date())[:7],
          probability=round(float(p[i]),3),severity=severity(p[i]),demand_t=round(r.demand),supply_t=round(r.demand*sup[i]),
          deficit_t=round(max(0,r.demand*(1-sup[i]))),rain_dep=float(r.rain_dep),temp=round(float(r.temp),1),
          humidity=round(float(r.humidity)),drought=bool(r.rain_dep<=-20),weather_source=wx[d][2],rain_date=rdate,
          demo=bool(r.get("demo",False)),shap=json.dumps({F[j]:round(float(sv[i][j]),3) for j in top})))
    res=pd.DataFrame(res)
    fc=[]
    for (d,c),s in h.groupby(["district","crop"]):
        f,model=forecast(s[["date","price"]]); fc.append(f.assign(district=d,crop=c,model=model))
    e=create_engine(DB)
    res.to_sql("predictions",e,if_exists="replace",index=False)
    pd.concat(fc).to_sql("forecasts",e,if_exists="replace",index=False)
    h.to_sql("history",e,if_exists="replace",index=False)
    res[res.probability>=.5].assign(created=pd.Timestamp.now()).drop(columns="shap").to_sql("alerts",e,if_exists="append",index=False)
    w=res.sort_values("probability").groupby(["district","crop"]).last().reset_index()
    gpd.GeoDataFrame(w,geometry=gpd.points_from_xy([D[d][1] for d in w.district],[D[d][0] for d in w.district]),crs=4326).to_file("risk.geojson",driver="GeoJSON")
    print("Done. Holdout AUC",round(auc,3),"(demo data)" if not real else "")

if __name__=="__main__": main()
