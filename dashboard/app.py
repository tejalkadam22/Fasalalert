import json, numpy as np, pandas as pd, streamlit as st, plotly.express as px, plotly.graph_objects as go, requests
from datetime import date, timedelta
from sklearn.linear_model import Ridge
import xgboost as xgb
st.set_page_config("FasalAlert AI","🌾",layout="wide")
@st.cache_data
def load():
    return (pd.read_csv("data/predictions.csv.gz",keep_default_na=False),pd.read_csv("data/history.csv.gz"),
            json.load(open("data/districts.geojson")),json.load(open("data/metrics.json")))
P,H,G,M=load()
pos={f["id"]:f["properties"] for f in G["features"]}
COL={"Low":"#2e7d4f","Moderate":"#f2c200","High":"#e8710a","Critical":"#b3261e","No data":"#c9ced1"}
P["risk"]=pd.cut(P.probability,[-1,.25,.5,.75,2],labels=list(COL)[:4]).astype(str)
FEAT={"ratio":"latest production vs 5-year average","ratio_prev":"previous year's level","area_ratio":"cultivated area change",
"yield_ratio":"yield change","volatility":"year-to-year instability","growth":"last year's growth","state_trend":"state-wide trend for this crop"}

st.title("🌾 FasalAlert AI")
st.caption("District crop shortage risk from government production records, 1997–2014. A shortage means next year's production falls below 80% of the district's 5-year average. These are historical-data estimates, not live 2026 warnings.")
sb=st.sidebar; lang=sb.radio("Alert language / भाषा",["English","हिन्दी","मराठी"])
state=sb.selectbox("State / UT",sorted(P.state.unique()),index=sorted(P.state.unique()).index("Maharashtra"))
district=sb.selectbox("District",sorted(P[P.state==state].district.unique()))
here=P[(P.state==state)&(P.district==district)].sort_values("probability",ascending=False)
crop=sb.selectbox("Crop",sorted(here.crop))
r=here[here.crop==crop].iloc[0]; hist=H[(H.state==state)&(H.district==district)&(H.crop==crop)].sort_values("year")

def alert(x):
    n=dict(Low=("कम","कमी"),Moderate=("मध्यम","मध्यम"),High=("अधिक","जास्त"),Critical=("गंभीर","गंभीर"))[x.risk]
    y=int(x.year)+1; p=round(x.probability*100)
    return {"English":f"{x.district}: {x.crop} shortage risk for {y} is {x.risk} ({p}%). Expected deficit {x.deficit:,.0f} tonnes.",
    "हिन्दी":f"{x.district}: {y} में {x.crop} की कमी का जोखिम {n[0]} ({p}%) है। अनुमानित कमी {x.deficit:,.0f} टन।",
    "मराठी":f"{x.district}: {y} मध्ये {x.crop} तुटवड्याचा धोका {n[1]} ({p}%) आहे. अंदाजित तूट {x.deficit:,.0f} टन."}[lang]

def sources():
    me=pos.get(r.gid)
    s=P[(P.crop==crop)&(P.probability<.25)&(P.gid!=r.gid)&(P.gid!="")&(P.year==r.year)].copy()
    if not me or not len(s): return s.iloc[:0]
    la=np.radians([pos[i]["lat"] for i in s.gid]); lo=np.radians([pos[i]["lon"] for i in s.gid]); l0,o0=np.radians([me["lat"],me["lon"]])
    s["distance_km"]=(12742*np.arcsin(np.sqrt(np.sin((la-l0)/2)**2+np.cos(l0)*np.cos(la)*np.sin((lo-o0)/2)**2))).round()
    return s[s.forecast>=max(r.deficit,1)].nsmallest(8,"distance_km")

@st.cache_resource
def model():
    m=xgb.Booster(); m.load_model("data/model.json"); return m

farmer,sim,odd,*t=st.tabs(["👨‍🌾 Farmer","🧪 What-if","🔎 Anomalies","Prediction","Map","Why (SHAP)","Supply","Actions","Weather","Prices","Alerts","Admin"])
with t[0]:
    a,b,c,d=st.columns(4)
    a.metric(f"Shortage probability, {int(r.year)+1}",f"{r.probability:.0%}"); b.metric("Severity",r.risk)
    c.metric("Forecast production (t)",f"{r.forecast:,.0f}"); d.metric("Deficit vs 5-year average (t)",f"{r.deficit:,.0f}")
    (st.error if r.risk in("High","Critical") else st.success)(alert(r))
    st.dataframe(here[["crop","year","probability","risk","forecast","deficit"]],hide_index=True)
with t[1]:
    a,b=st.columns(2); mc=a.selectbox("Map crop",sorted(P.crop.unique()),index=sorted(P.crop.unique()).index(crop)); scope=b.radio("Area",[state,"All India"],horizontal=True)
    fs=[f for f in G["features"] if scope=="All India" or f["properties"]["state"].lower()==state.lower()]
    base=pd.DataFrame({"gid":[f["id"] for f in fs],"District":[f["properties"]["district"] for f in fs]})
    q=P[(P.crop==mc)&(P.gid!="")].groupby("gid").probability.max()
    base["probability"]=base.gid.map(q); base["risk"]=pd.cut(base.probability,[-1,.25,.5,.75,2],labels=list(COL)[:4]).astype(str).replace("nan","No data")
    if fs:
        lat=np.mean([f["properties"]["lat"] for f in fs]); lon=np.mean([f["properties"]["lon"] for f in fs])
        fig=px.choropleth_map(base,geojson={"type":"FeatureCollection","features":fs},locations="gid",color="risk",color_discrete_map=COL,
            hover_name="District",hover_data={"gid":False,"probability":":.0%"},center={"lat":lat,"lon":lon},zoom=3.3 if scope=="All India" else 5,map_style="carto-positron",height=620)
        st.plotly_chart(fig)
    else: st.info("No boundary file for this area.")
with t[2]:
    v=[r["shap_"+f] for f in FEAT]
    st.plotly_chart(go.Figure(go.Waterfall(orientation="h",y=list(FEAT.values()),x=v,measure=["relative"]*len(v))).update_layout(title="What moved this prediction (log-odds; right raises risk)"))
    up=[FEAT[f] for f in sorted(FEAT,key=lambda f:-r["shap_"+f]) if r["shap_"+f]>0][:2]
    st.write("Main factors raising risk: "+(", ".join(up) if up else "none")+". These are associations, not proof of cause.")
    st.subheader("Importance across all predictions")
    st.bar_chart(pd.Series({FEAT[f]:P["shap_"+f].abs().mean() for f in FEAT}))
with t[3]:
    st.plotly_chart(px.line(hist,x="year",y="production",markers=True,title="Production (tonnes)"))
    st.plotly_chart(px.bar(hist,x="year",y="area",title="Cultivated area (hectares)"))
    st.info("Demand and mandi arrivals are not in this dataset. The 5-year average production is used as the normal-supply benchmark.")
with t[4]:
    if r.probability<.5: st.write("Risk is below 50%: keep monitoring. Possible backup sources are listed below.")
    else: st.write("Plan alternative supply now. Contact markets in these lower-risk districts and confirm stock and price.")
    s=sources()
    if len(s):
        st.dataframe(s[["district","state","distance_km","forecast","probability"]],hide_index=True)
        st.caption("Ranked by straight-line distance among low-risk districts. Forecast production is total output, not available stock.")
    else: st.info("No suitable alternative found.")
with t[5]:
    me=pos.get(r.gid)
    if not me: st.info("No map location for this district.")
    elif st.button("Load NASA POWER weather"):
        try:
            end=date.today()-timedelta(7)
            j=requests.get("https://power.larc.nasa.gov/api/temporal/daily/point",timeout=60,params={"parameters":"PRECTOTCORR,T2M,RH2M","community":"AG",
              "latitude":me["lat"],"longitude":me["lon"],"start":f"{end.year-5}0101","end":end.strftime("%Y%m%d"),"format":"JSON"}).json()["properties"]["parameter"]
            w=pd.DataFrame(j).replace(-999,np.nan); w.index=pd.to_datetime(w.index)
            win=lambda k:w.loc[(pd.Timestamp(end)-pd.DateOffset(years=k)-pd.Timedelta(days=89)):(pd.Timestamp(end)-pd.DateOffset(years=k))]
            rain=win(0).PRECTOTCORR.sum(); normal=np.mean([win(k).PRECTOTCORR.sum() for k in range(1,5)]); dep=(rain-normal)/max(normal,10)*100
            a,b,c,d=st.columns(4); a.metric("Rain, last 90 days",f"{rain:.0f} mm",f"{dep:+.0f}% vs 4-year average")
            b.metric("Temperature",f"{win(0).T2M.mean():.1f} °C"); c.metric("Humidity",f"{win(0).RH2M.mean():.0f}%"); d.metric("Drought-like","Yes" if dep<=-40 and normal>30 else "No")
            st.line_chart(win(0)[["PRECTOTCORR"]].rename(columns={"PRECTOTCORR":"Daily rain (mm)"}))
            st.caption("Current conditions, shown for context. They are not inputs to the shortage model.")
        except Exception as e: st.error(f"Could not load weather: {e}")
with t[6]:
    st.write("Upload daily price history for one crop and mandi (an Agmarknet CSV with date and modal price columns, 180+ days).")
    f=st.file_uploader("Price CSV",type="csv")
    if f:
        try:
            x=pd.read_csv(f); dc=next(c for c in x if "date" in c.lower()); pc=next(c for c in x if "modal" in c.lower())
            y=pd.Series(pd.to_numeric(x[pc].astype(str).str.replace(",",""),errors="coerce").values,index=pd.to_datetime(x[dc],dayfirst=True,errors="coerce"))
            y=y[y.index.notna()].dropna().groupby(level=0).mean().asfreq("D").interpolate()
            assert len(y)>=180,"need at least 180 days"
            L=pd.concat({k:y.shift(k) for k in (0,1,2,3,7,14,30)},axis=1).dropna()
            out=[]
            for h in (7,15,30):
                tg=(y.shift(-h)-y).reindex(L.index); ok=tg.notna(); X,z=L[ok],tg[ok]
                m=Ridge(alpha=10).fit(X.iloc[:-60-h],z.iloc[:-60-h]); err=(m.predict(X.iloc[-60:])-z.iloc[-60:])
                p=y.iloc[-1]+Ridge(alpha=10).fit(X,z).predict(L.iloc[[-1]])[0]; mae=err.abs().mean()
                out.append(dict(days=h,forecast=round(p),low=round(p-1.6*mae),high=round(p+1.6*mae),model_MAE=round(mae),naive_MAE=round(z.iloc[-60:].abs().mean())))
            st.line_chart(y); st.dataframe(pd.DataFrame(out),hide_index=True)
            st.caption("Forecast, not market price. Trust it only where model_MAE is below naive_MAE.")
        except Exception as e: st.error(f"Could not forecast: {e}")
with t[7]:
    lim=st.slider("Alert when probability is at least",.25,.95,.5)
    al=P[(P.state==state)&(P.probability>=lim)&(P.year==P.year.max())].sort_values("probability",ascending=False)
    st.write(f"{len(al)} alerts in {state}")
    for _,x in al.head(15).iterrows(): st.warning(alert(x))
    st.download_button("Download all alerts",al[["district","crop","probability","risk","deficit"]].to_csv(index=False),"alerts.csv")
    st.subheader(f"Past shortages: {crop}, {district}")
    old=hist.assign(avg=hist.production.shift().rolling(5,min_periods=4).mean()); st.dataframe(old[old.production<.8*old.avg][["year","production","avg"]],hide_index=True)
with t[8]:
    a,b,c=st.columns(3); a.metric("Districts",len(P[["state","district"]].drop_duplicates())); b.metric("Crops",P.crop.nunique()); c.metric("District–crop predictions",f"{len(P):,}")
    st.subheader("Average shortage probability by state"); st.bar_chart(P.groupby("state").probability.mean().sort_values())
    st.subheader("Model comparison (chronological split)"); st.dataframe(pd.DataFrame(M["models"]).T)
    st.write(f"Model in use: {M['best']}. Production forecast error (as a share of the 5-year average): {M['production_mae']:.2f}, against {M['naive_mae']:.2f} for a no-change guess.")

with farmer:
    i=["English","हिन्दी","मराठी"].index(lang)
    L=lambda *x:x[i]
    color=COL[r.risk]
    st.markdown(f'<div style="border-left:14px solid {color};background:#eef5ef;padding:20px;border-radius:12px;font-size:1.35rem">{alert(r)}</div>',unsafe_allow_html=True)
    st.subheader(L("What should you do?","आप क्या करें?","तुम्ही काय करावे?"))
    if r.probability>=.5:
        st.write(L("• Ask your agriculture officer before changing your sowing or selling plan.","• बुवाई या बिक्री की योजना बदलने से पहले कृषि अधिकारी से पूछें।","• पेरणी किंवा विक्रीचा निर्णय बदलण्यापूर्वी कृषी अधिकाऱ्यांचा सल्ला घ्या."))
        st.write(L("• Check mandi prices every week.","• हर सप्ताह मंडी भाव देखें।","• दर आठवड्याला बाजारभाव तपासा."))
    else: st.write(L("• No urgent action. Keep checking.","• अभी कोई तुरंत कदम ज़रूरी नहीं। जानकारी देखते रहें।","• सध्या तातडीची कृती नको. माहिती पाहत रहा."))
    s=sources().head(3)
    if len(s):
        st.subheader(L("Other places to source from","आपूर्ति के अन्य स्थान","पुरवठ्यासाठी इतर ठिकाणे"))
        for _,x in s.iterrows(): st.write(f"📍 {x.district}, {x.state}: {x.distance_km:.0f} km")
    st.caption(L("Estimate from records up to 2014, not a live warning.","2014 तक के आँकड़ों पर आधारित अनुमान, आज की चेतावनी नहीं।","2014 पर्यंतच्या नोंदींवर आधारित अंदाज, आजचा इशारा नाही."))
with sim:
    st.info("Hypothetical scenario run through the trained model. It is not a forecast.")
    dp=st.slider("Change in latest production (%)",-60,60,0); da=st.slider("Change in cultivated area (%)",-50,50,0); ds=st.slider("Change in state-wide crop trend (%)",-40,40,0)
    F=list(FEAT); base=r[F].apply(pd.to_numeric,errors="coerce").fillna(1).astype(float); new=base.copy()
    new["ratio"]*=1+dp/100; new["area_ratio"]*=1+da/100; new["yield_ratio"]*=(1+dp/100)/(1+da/100)
    new["growth"]=(1+new["growth"])*(1+dp/100)-1; new["state_trend"]*=1+ds/100
    D=xgb.DMatrix(pd.DataFrame([base,new])[F]); p0,p1=model().predict(D)
    a,b=st.columns(2); a.metric("Original risk",f"{p0:.0%}"); b.metric("Simulated risk",f"{p1:.0%}",f"{(p1-p0)*100:+.0f} points",delta_color="inverse")
    c=model().predict(D,pred_contribs=True)[:,:-1]
    st.plotly_chart(px.bar(pd.DataFrame({"factor":list(FEAT.values())*2,"contribution":c.ravel(),"case":["Original"]*len(F)+["Simulated"]*len(F)}),x="contribution",y="factor",color="case",barmode="group"))
    st.caption("Rainfall, arrivals, demand and price sliders are not offered because the model was not trained on them.")
with odd:
    st.write(f"Unusual year-on-year production changes in {district} (robust z-score above 3.5).")
    out=[]
    for c,g in H[(H.state==state)&(H.district==district)].sort_values("year").groupby("crop"):
        ch=np.log(g.production).diff(); mad=(ch-ch.median()).abs().median()
        if len(g)>=8 and mad>0:
            z=.6745*(ch-ch.median())/mad
            out+=[dict(year=y,crop=c,change=f"{np.expm1(v):+.0%}",direction="Drop" if v<0 else "Jump",score=round(abs(k),1)) for y,v,k in zip(g.year,ch,z) if abs(k)>3.5]
    if out: st.dataframe(pd.DataFrame(out).sort_values(["year","score"],ascending=False),hide_index=True)
    else: st.success("No unusual changes found.")
    st.caption("A statistical anomaly is not a confirmed shortage; it can also be a recording error.")
