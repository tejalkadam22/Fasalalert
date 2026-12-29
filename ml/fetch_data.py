"""Monthly district weather from NASA POWER (no API key). Writes data/weather.csv."""
import requests, pandas as pd

def fetch(districts):
    out=[]
    for d,(lat,lon,_) in districts.items():
        j=requests.get("https://power.larc.nasa.gov/api/temporal/daily/point",timeout=60,params={
          "parameters":"T2M,RH2M,PRECTOTCORR","community":"AG","latitude":lat,"longitude":lon,
          "start":"20190101","end":"20261130","format":"JSON"})
        j.raise_for_status()
        x=pd.DataFrame(j.json()["properties"]["parameter"]).replace(-999,float("nan"))
        x.index=pd.to_datetime(x.index,format="%Y%m%d")
        m=x.resample("MS").agg({"T2M":"mean","RH2M":"mean","PRECTOTCORR":lambda s:s.sum(min_count=20)}).dropna()
        normal=m.PRECTOTCORR.groupby(m.index.month).transform("mean")
        m["rain_dep"]=((m.PRECTOTCORR-normal)/normal.clip(lower=10)*100)
        out.append(m.rename(columns={"T2M":"temp","RH2M":"humidity","PRECTOTCORR":"rain_mm"}).rename_axis("date").reset_index().assign(district=d))
    pd.concat(out).to_csv("data/weather.csv",index=False)
