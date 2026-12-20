import { useEffect, useState } from 'react'
import { ArrowUpRight, RotateCcw, SlidersHorizontal, Activity, ChartNoAxesColumn } from 'lucide-react'
import type { PricingRequest, PricingResponse } from './types'
import { predictPrice } from './services/api'
import { BacktestResults } from './components/sections/BacktestResults'
import { ScenarioAnalysis } from './components/sections/ScenarioAnalysis'
import { ShapExplainability } from './components/sections/ShapExplainability'
import { ValidationSection } from './components/sections/ValidationSection'
import { PolicyBehavior } from './components/sections/PolicyBehavior'

const initial = { base_price: 100, inventory: 50000, forecast: 75, day_of_week: 2, remaining_steps: 30 }
const markets = [
  { label: 'Overstock', forecast: 20, inventory: 80000 },
  { label: 'Balanced', forecast: 75, inventory: 50000 },
  { label: 'High demand', forecast: 90, inventory: 20000 },
  { label: 'Season end', forecast: 15, inventory: 60000, remaining_steps: 5 }
]
const sliders = [
  ['base_price', 'Base price', 10, 200, 5],
  ['inventory', 'Inventory', 0, 100000, 1000],
  ['forecast', 'Forecast index', 0, 150, 5]
] as const

function Waves() {
  return <svg className="waves" viewBox="0 0 600 260" preserveAspectRatio="none" aria-hidden>
    {Array.from({length: 55}, (_, i) =>
      <path key={i} d={`M-20 ${180+i*2} C170 ${315-i*3} 230 ${40+i*6} 365 ${140+i*2} S500 ${-105+i*6} 650 ${75+i*2}`}/>
    )}
  </svg>
}

function DemandChart({ input, result }: {input: PricingRequest, result: PricingResponse | null}) {
  const [curve,setCurve] = useState<number[]>([])
  const [failed,setFailed] = useState(false)
  const {base_price, inventory, day_of_week, remaining_steps} = input
  useEffect(() => {
    let active = true
    setCurve([])
    setFailed(false)
    const timer = setTimeout(() => {
      Promise.all(Array.from({length: 16}, (_,i) => predictPrice({
        base_price, inventory, day_of_week, remaining_steps, forecast: i*10
      }))).then(rows => { if(active) setCurve(rows.map(row=>row.raw_multiplier)) })
        .catch(()=>{if(active) setFailed(true)})
    },350)
    return () => {active=false; clearTimeout(timer)}
  },[base_price,inventory,day_of_week,remaining_steps])
  const y = (v:number) => 110-(v-.8)*125
  const path = curve.map((v,i)=>`${i?'L':'M'}${i*20} ${y(v)}`).join(' ')
  return <section className="panel graph">
    <h2><Activity size={18}/>Demand response</h2>
    <p>Model multiplier across 16 forecast levels</p>
    {failed ? <p>Response curve unavailable</p> :
    <svg viewBox="0 0 344 139" role="img" aria-label="Price multiplier by forecast index, with current prediction marked">
      <defs><linearGradient id="area" x2="0" y2="1"><stop stopColor="#365cff" stopOpacity=".22"/><stop offset="1" stopColor="#365cff" stopOpacity="0"/></linearGradient></defs>
      <g transform="translate(33 0)">
        {[.8,1,1.2,1.4,1.6].map(v=><g key={v}><text x="-33" y={y(v)+3}>{v.toFixed(1)}×</text><path d={`M0 ${y(v)}H300`} stroke="#e5e8ef" strokeDasharray="3 3"/></g>)}
        {[0,30,60,90,120,150].map(v=><text key={v} x={v*2} y="132" textAnchor="middle">{v}</text>)}
        {!!curve.length && <><path fill="url(#area)" d={path+' V110 H0 Z'}/><path d={path} stroke="#345aff" strokeWidth="2.2" strokeLinejoin="round" fill="none"/></>}
        {result && <circle cx={input.forecast*2} cy={y(result.raw_multiplier)} r="4.5" fill="#234cff" stroke="white" strokeWidth="2"/>}
      </g>
    </svg>}
  </section>
}

export default function App() {
  const [input,setInput] = useState<PricingRequest>(initial)
  const [result,setResult] = useState<PricingResponse|null>(null)
  const [failed,setFailed] = useState(false)
  const [preset,setPreset] = useState('Balanced')
  const [analysis,setAnalysis] = useState(false)
  useEffect(()=>{
    let active=true
    setFailed(false)
    setResult(null)
    const timer=setTimeout(()=>predictPrice(input).then(r=>{if(active)setResult(r)})
      .catch(()=>{if(active)setFailed(true)}),120)
    return ()=>{active=false;clearTimeout(timer)}
  },[input])
  function change(key:keyof PricingRequest,value:number){
    setPreset('')
    setInput({...input,[key]:value})
  }
  const delta=result ? Math.round((result.raw_multiplier-1)*100) : 0
  return <>
    <header><div className="wrap top">
      <strong><i/>Forma</strong>
      <nav>{['Simulator','Analysis'].map((label,i)=><button key={label} aria-pressed={analysis===!!i} onClick={()=>setAnalysis(!!i)}>{label}</button>)}</nav>
      <a href="https://github.com/Athrv036/forecast-driven-dynamic-pricing" aria-label="View source on GitHub">GitHub <ArrowUpRight size={16}/></a>
    </div></header>
    <main className="wrap">
      <div className="heading"><h1>{analysis?'Model analysis':'Pricing studio'}</h1>
      <span className="status"><b style={{background: failed?'#c74b38':result?'#16966a':'#8993a5'}}/>{failed?'Offline':result?'Model online':'Updating'}</span></div>
      {analysis ? <div className="analysis"><BacktestResults/><div className="pair"><ShapExplainability/><ScenarioAnalysis/></div><PolicyBehavior/><ValidationSection/></div> :
      <div className="studio">
        <section className="quote" aria-live="polite"><Waves/>
          <div>Recommended price</div>
          <strong>{result?'$'+result.recommended_price.toFixed(2):failed?'Offline':'—'}</strong>
          {result?<div className="facts"><span>{delta>0?'+':''}{delta}%</span>vs. ${input.base_price} base <em/>{result.raw_multiplier.toFixed(2)}×</div>:
            failed?<button onClick={()=>setInput({...input})}>Retry prediction</button>:<div>Calculating…</div>}
        </section>
        <section className="panel controls">
          <h2><SlidersHorizontal size={18}/>Market conditions<button aria-label="Reset controls" onClick={()=>{setInput({...initial});setPreset('Balanced')}}><RotateCcw size={16}/></button></h2>
          <div className="presets">{markets.map(({label,...values})=><button key={label} aria-pressed={preset===label} onClick={()=>{setPreset(label);setInput({...input,remaining_steps:30,...values})}}>{label}</button>)}</div>
          {sliders.map(([key,label,min,max,step])=><label key={key}>{label}<output>{key==='base_price'?'$':''}{input[key].toLocaleString('en-US')}{key==='inventory'?' units':''}</output>
            <input type="range" min={min} max={max} step={step} value={input[key]} onChange={e=>change(key,+e.target.value)} style={{backgroundSize:`${100*(input[key]-min)/(max-min)}% 4px, 100% 4px`}}/>
          </label>)}
          <div className="pair"><label>Weekday<select value={input.day_of_week} onChange={e=>change('day_of_week',+e.target.value)}>{'Monday Tuesday Wednesday Thursday Friday Saturday Sunday'.split(' ').map((day,i)=><option key={day} value={i}>{day}</option>)}</select></label>
          <label>Days left<select value={input.remaining_steps} onChange={e=>change('remaining_steps',+e.target.value)}>{Array.from({length:60},(_,i)=><option key={i}>{i+1}</option>)}</select></label></div>
        </section>
        <DemandChart input={input} result={result}/>
      </div>}
      <footer><ChartNoAxesColumn size={15}/>Retail pricing simulation <span>Store 01 · DQN</span></footer>
    </main>
  </>
}
