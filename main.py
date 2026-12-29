import os, pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine
e=create_engine(os.getenv("DATABASE_URL","sqlite:///fasalalert.db"))
app=FastAPI(title="FasalAlert AI"); app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_methods=["GET"])
MSG={"en":"{crop} shortage risk in {district} for {month}: {sev} ({p}%). Expected deficit {d} tonnes.",
"hi":"{district} में {month} के लिए {crop} की कमी का जोखिम: {sev} ({p}%)। अनुमानित कमी {d} टन।",
"mr":"{district} मध्ये {month} साठी {crop} तुटवड्याचा धोका: {sev} ({p}%). अंदाजित तूट {d} टन."}
W={"hi":{"Onion":"प्याज","Tomato":"टमाटर","Potato":"आलू","Wheat":"गेहूं","Rice":"चावल","Low":"कम","Moderate":"मध्यम","High":"अधिक","Critical":"गंभीर"},
"mr":{"Onion":"कांदा","Tomato":"टोमॅटो","Potato":"बटाटा","Wheat":"गहू","Rice":"तांदूळ","Low":"कमी","Moderate":"मध्यम","High":"जास्त","Critical":"गंभीर"}}
A={"en":{"source":"Arrange supply from {m}.","watch":"Track arrivals weekly.","drought":"Plan water-saving irrigation."},
"hi":{"source":"{m} से आपूर्ति की व्यवस्था करें।","watch":"हर सप्ताह आवक पर नज़र रखें।","drought":"पानी बचाने वाली सिंचाई की योजना बनाएं।"},
"mr":{"source":"{m} येथून पुरवठ्याची व्यवस्था करा.","watch":"दर आठवड्याला आवक तपासा.","drought":"पाणी बचत सिंचनाचे नियोजन करा."}}
def q(t): return pd.read_sql(f"select * from {t}",e)

@app.get("/predictions")
def predictions(crop:str="Onion",lang:str="en"):
    lang=lang if lang in MSG else "en"; df=q("predictions"); df=df[df.crop==crop]; out=[]
    for d,g in df.groupby("district"):
        g=g.sort_values("month"); risky=g[g.probability>=.5]
        r=(risky.iloc[0] if len(risky) else g.loc[g.probability.idxmax()]).to_dict()
        t=lambda v:W.get(lang,{}).get(v,v)
        other=df[(df.month==r["month"])&(df.district!=d)&(df.probability<.25)].sort_values("supply_t",ascending=False).district.head(2)
        acts=[A[lang]["source"].format(m=", ".join(other))] if r["probability"]>=.5 and len(other) else [A[lang]["watch"]]
        if r["drought"]: acts.append(A[lang]["drought"])
        r.update(message=MSG[lang].format(crop=t(crop),district=d,month=r["month"],sev=t(r["severity"]),p=round(r["probability"]*100),d=r["deficit_t"]),actions=acts)
        out.append(r)
    return out

@app.get("/forecast")
def forecast(crop:str,district:str):
    f=q("forecasts"); return f[(f.crop==crop)&(f.district==district)].to_dict("records")

@app.get("/alerts")
def alerts(): return q("alerts").tail(200).to_dict("records")
