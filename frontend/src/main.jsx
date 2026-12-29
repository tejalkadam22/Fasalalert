import React,{useEffect,useState} from "react";
import {createRoot} from "react-dom/client";
import {MapContainer,TileLayer,CircleMarker,Popup} from "react-leaflet";
import "leaflet/dist/leaflet.css"; import "./style.css";
const API=import.meta.env.VITE_API||"http://localhost:8000";
const P={NASIK:[20,73.79],PUNE:[18.52,73.86],AHMADNAGAR:[19.09,74.74],SOLAPUR:[17.66,75.91],JALGAON:[21,75.56],DHULE:[20.9,74.77],SATARA:[17.68,74],NAGPUR:[21.15,79.09],LATUR:[18.4,76.57],"CHHATRAPATI SAMBHAJINAGAR":[19.88,75.34]};
const COL={Low:"#2e7d4f",Moderate:"#d9a400",High:"#e06a1b",Critical:"#b3261e"};
const T={mr:["पीक तुटवडा इशारा","डेमो माहिती. या आधारावर निर्णय घेऊ नका."],hi:["फसल कमी चेतावनी","डेमो डेटा। इसके आधार पर निर्णय न लें।"],en:["Crop shortage alerts","Demo data. Do not make decisions from it."]};
function App(){
 const [lang,setLang]=useState("mr"),[crop,setCrop]=useState("Onion"),[rows,setRows]=useState([]),[err,setErr]=useState(""),[district,setDistrict]=useState("NASIK");
 const shown=district?rows.filter(r=>r.district===district):rows;
 useEffect(()=>{setErr("");fetch(`${API}/predictions?crop=${crop}&lang=${lang}`).then(r=>r.json()).then(setRows).catch(()=>setErr("Cannot reach the API. Start the backend and reload."))},[crop,lang]);
 return <main><h1>{T[lang][0]}</h1>
  <select value={lang} onChange={e=>setLang(e.target.value)}><option value="mr">मराठी</option><option value="hi">हिन्दी</option><option value="en">English</option></select>
  <select value={crop} onChange={e=>setCrop(e.target.value)}>{["Onion","Tomato","Potato","Wheat","Rice"].map(c=><option key={c}>{c}</option>)}</select>
  <select value={district} onChange={e=>setDistrict(e.target.value)}><option value="">{{mr:"सर्व जिल्हे",hi:"सभी जिले",en:"All districts"}[lang]}</option>{Object.keys(P).map(d=><option key={d}>{d}</option>)}</select>
  {rows.some(r=>r.demo)&&<p className="warn">{T[lang][1]}</p>}<p>{err}</p>
  <MapContainer center={[19.5,75.8]} zoom={6} className="map"><TileLayer url="https://tile.openstreetmap.org/{z}/{x}/{y}.png" attribution="© OpenStreetMap"/>
   {shown.map(r=><CircleMarker key={r.district} center={P[r.district]} radius={13} pathOptions={{color:COL[r.severity],fillOpacity:.75}}><Popup>{r.message}</Popup></CircleMarker>)}</MapContainer>
  {[...shown].sort((a,b)=>b.probability-a.probability).map(r=><article key={r.district} style={{borderColor:COL[r.severity]}}><p>{r.message}</p><p>🌧 {r.rain_dep}% &nbsp; 🌡 {r.temp} °C &nbsp; 💧 {r.humidity}%</p><ul>{r.actions.map(a=><li key={a}>{a}</li>)}</ul></article>)}
 </main>}
createRoot(document.getElementById("root")).render(<App/>);
