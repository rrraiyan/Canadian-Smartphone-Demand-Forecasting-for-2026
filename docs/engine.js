/* Runs the four published models in the browser. export_scenarios.py writes scenarios.js and the engine runs this is tested against.
   Google and Samsung are calculated live. Apple's model uses neither input. Motorola's only reacts to prices, so its results are listed by rate. */
(root=>{
const M=[12,1,2,3,4,5,6,7,8,9,10,11],mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
root.runScenario=(rate,launches,S=root.SCENARIO)=>{
  const cpi=S.cpi.map((v,i)=>rate?v*(1+rate/100)**((i+1)/12):v),on=b=>M.map(m=>launches[b].includes(m)?1:0),out={Apple:[...S.published.Apple],Motorola:[...S.motorola.rows[S.motorola.at[rate-S.rates[0]]]]};
  const g=S.google,gl=on('Google');out.Google=g.base.map((v,i)=>Math.max(0,Math.expm1(v+g.launch*gl[i]+g.price*(cpi[i]-S.cpi[i]))));
  const s=S.samsung,sl=on('Samsung'),h=[...s.last];
  out.Samsung=M.map((m,i)=>{const n=h.length,x=[h[n-1],h[n-12],mean(h.slice(-3)),mean(h.slice(-12)),sl[i],+(m>10),+(m===8),+(m===11),m,Math.ceil(m/3),s.t[i],cpi[i]].map((v,j)=>(v-s.mean[j])/s.scale[j]);
    let y=0;s.x.forEach((r,k)=>{let d=0;for(let j=0;j<12;j++)d+=(r[j]-x[j])**2;y+=s.alpha[k]*s.amp*Math.exp(-Math.sqrt(d)/s.len)});
    const v=Math.max(0,Math.expm1(y*s.ys+s.ym));h.push(v);return v});
  return out};
})(typeof window==='undefined'?globalThis:window);
