import os, sys, subprocess, json, pandas as pd, streamlit as st, seaborn as sns, matplotlib.pyplot as plt
from sqlalchemy import create_engine, inspect
e=create_engine(os.getenv("DATABASE_URL","sqlite:///fasalalert.db"))
q=lambda t:pd.read_sql(f"select * from {t}",e)
st.set_page_config("FasalAlert admin",layout="wide"); st.title("FasalAlert AI admin")
if not inspect(e).has_table("predictions"):
    with st.spinner("First run: training models..."):
        subprocess.run([sys.executable,"ml/pipeline.py"],check=True)
p=q("predictions")
if p.demo.any(): st.warning("Demo history: these predictions are not real forecasts.")
c=st.sidebar.selectbox("Crop",sorted(p.crop.unique())); d=st.sidebar.selectbox("District",sorted(p.district.unique()))
s=p[(p.crop==c)&(p.district==d)].sort_values("month")
for col,(_,r) in zip(st.columns(3),s.iterrows()): col.metric(r.month,f"{r.probability:.0%} {r.severity}",f"deficit {r.deficit_t} t",delta_color="off")
st.subheader("Weather")
r=s.iloc[0]
for col,(n,v) in zip(st.columns(4),[("Rainfall vs normal",f"{r.rain_dep:.0f}%"),("Temperature",f"{r.temp} °C"),("Humidity",f"{r.humidity}%"),("Drought","Yes" if r.drought else "No")]): col.metric(n,v)
w=q("history"); w=w[(w.crop==c)&(w.district==d)]
if "weather_real" in w and w.weather_real.any():
    w=w[w.weather_real.astype(bool)].assign(date=lambda t:pd.to_datetime(t.date)).set_index("date")
    st.caption("Monthly readings from NASA POWER")
    for k in ["rain_dep","temp","humidity"]: st.line_chart(w[[k]])
st.subheader("Why (SHAP, highest-risk month; positive raises risk)")
st.bar_chart(pd.Series(json.loads(s.loc[s.probability.idxmax()].shap)))
h=q("history"); h=h[(h.crop==c)&(h.district==d)].copy(); h["date"]=pd.to_datetime(h.date)
st.subheader("Supply and demand (tonnes)"); st.line_chart(h.set_index("date")[["arrivals","demand"]])
if inspect(e).has_table("production"):
    o=q("production"); o=o[(o.crop==c)&(o.district==d)]
    st.subheader("Official yearly production (tonnes)"); st.bar_chart(o.set_index("year").production)
else:
    st.subheader("Yearly production (demo, tonnes)"); st.bar_chart(h.groupby(h.date.dt.year).production.sum())
m=pd.read_csv([os.path.join("data",f) for f in os.listdir("data") if f.startswith("Market")][0],skiprows=3,header=None,encoding="utf-8-sig")
name={"Rice":"Paddy(Common)"}.get(c,c)
st.subheader("National market arrivals from your mandi file (tonnes)")
st.bar_chart(pd.Series(pd.to_numeric(m[m[1]==name].iloc[0,6:9],errors="coerce").values,index=["2026-12-27","2026-12-26","2026-12-25"]))
st.subheader("Price forecast (Rs/quintal)"); f=q("forecasts"); st.dataframe(f[(f.crop==c)&(f.district==d)])
st.subheader("Risk across districts"); fig,ax=plt.subplots(figsize=(8,4))
sns.heatmap(p.pivot_table(index="district",columns="crop",values="probability",aggfunc="max"),annot=True,cmap="YlOrRd",vmin=0,vmax=1,ax=ax); st.pyplot(fig)
st.subheader("Alert history"); st.dataframe(q("alerts"))
