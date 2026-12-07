import { mkdirSync, writeFileSync, readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { join } from "node:path";
function rng(seed) { let a=seed>>>0; return ()=>{a=(a+0x6D2B79F5)|0;let t=Math.imul(a^(a>>>15),1|a);t^=t+Math.imul(t^(t>>>7),61|t);return ((t^(t>>>14))>>>0)/4294967296;};}

function integer(r,n){return Math.floor(r()*n);}

function shuffle(a,r){const b=[...a];for(let i=b.length-1;i>0;i--){const j=integer(r,i+1);[b[i],b[j]]=[b[j],b[i]];}return b;}

function events(seed,n,shifted=false){
 const r=rng(seed),out=[];
 for(let label=0;label<4;label++)for(let k=0;k<n;k++){
  const x=Array.from({length:80},()=>[0,0,0]);
  const a=Array.from({length:8},(_,i)=>7+i*9+integer(r,3)-1);
  const b=label===3?shuffle(Array.from({length:80},(_,i)=>i),r).slice(0,8):a.map(t=>t+(label===0?0:label===1?4:-4)+integer(r,shifted?5:3)-(shifted?2:1));
  for(const t of a)x[t][0]=1;for(const t of b)x[t][1]=1;
  for(const t of shuffle(Array.from({length:80},(_,i)=>i),r).slice(0,8))x[t][2]=1;
  if([0,1,2].some(c=>x.reduce((s,row)=>s+row[c],0)!==8))throw Error("event count mismatch");
  out.push({id:seed+"-"+label+"-"+k,label,x});
 }return shuffle(out,r);
}

function scramble(x,seed){const r=rng(seed);const cols=[0,1,2].map(c=>shuffle(x.map(row=>row[c]),r));return x.map((_,i)=>cols.map(col=>col[i]));}

function network(seed,n=24){
 const r=rng(seed);
 return Array.from({length:n},(_,i)=>({input:Array.from({length:3},()=>1.6*r()-.45),bias:.03+.1*r(),leak:.72+.16*r(),edges:shuffle(Array.from({length:n},(_,j)=>j).filter(j=>j!==i),r).slice(0,4).map(j=>[j,(r()-.48)*.9])}));
}

function reservoir(x,net,{analog=false,recurrent=true,trace=false}={}){
 const n=net.length,v=Array(n).fill(0);let prev=Array(n).fill(0);
 const pooled=Array.from({length:4},()=>Array(n).fill(0));const rows=[];let total=0;
 for(let t=0;t<x.length;t++){
  const next=Array(n).fill(0);
  for(let i=0;i<n;i++){
   const u=net[i];let potential=u.leak*v[i]+u.bias;
   for(let c=0;c<3;c++)potential+=u.input[c]*x[t][c];
   if(recurrent)for(const [j,w] of u.edges)potential+=w*prev[j];
   if(analog){v[i]=Math.max(-1,Math.min(2,potential));next[i]=Math.max(0,Math.min(1,v[i]));}
   else{next[i]=Number(potential>=1);v[i]=next[i]?0:Math.max(-1,potential);}
   pooled[Math.floor(t/20)][i]+=next[i]/20;total+=next[i];
  }
  if(trace)rows.push({t,input:[...x[t]],output:[...next],voltage:[...v]});
  prev=next;
 }return {features:pooled.flat(),activity:total,trace:rows};
}

function inputFeatures(x,mode){
 if(mode==="counts")return [0,1,2].map(c=>x.reduce((s,r)=>s+r[c],0));
 if(mode==="binned"){const f=[];for(let t=0;t<80;t+=10)for(let c=0;c<3;c++)f.push(x.slice(t,t+10).reduce((s,r)=>s+r[c],0));return f;}
 const f=[];for(let a=0;a<3;a++)for(let b=a+1;b<3;b++)for(let lag=-6;lag<=6;lag++){let s=0;for(let t=0;t<80;t++)if(t+lag>=0&&t+lag<80)s+=x[t][a]*x[t+lag][b];f.push(s);}return f;
}

function fit(X,y){
 const p=X[0].length,n=X.length;const m=Array(p).fill(0),s=Array(p).fill(0);
 for(const x of X)for(let j=0;j<p;j++)m[j]+=x[j]/n;
 for(const x of X)for(let j=0;j<p;j++)s[j]+=(x[j]-m[j])**2/n;
 for(let j=0;j<p;j++)s[j]=Math.max(1e-8,Math.sqrt(s[j]));
 const normalize=x=>[1,...x.map((v,j)=>(v-m[j])/s[j])],d=p+1;
 const A=Array.from({length:d},()=>Array(d).fill(0)),B=Array.from({length:d},()=>Array(4).fill(0));
 for(let k=0;k<n;k++){const z=normalize(X[k]);for(let i=0;i<d;i++){B[i][y[k]]+=z[i];for(let j=0;j<=i;j++)A[i][j]+=z[i]*z[j];}}
 const L=Array.from({length:d},()=>Array(d).fill(0));
 for(let i=0;i<d;i++){A[i][i]+=i===0?1e-6:10;for(let j=0;j<=i;j++){let v=A[i][j];for(let k=0;k<j;k++)v-=L[i][k]*L[j][k];L[i][j]=i===j?Math.sqrt(v):v/L[j][j];}}
 const W=Array.from({length:d},()=>Array(4).fill(0));
 for(let c=0;c<4;c++){const z=Array(d).fill(0);for(let i=0;i<d;i++){let v=B[i][c];for(let j=0;j<i;j++)v-=L[i][j]*z[j];z[i]=v/L[i][i];}for(let i=d-1;i>=0;i--){let v=z[i];for(let j=i+1;j<d;j++)v-=L[j][i]*W[j][c];W[i][c]=v/L[i][i];}}
 return x=>{const z=normalize(x),scores=[0,0,0,0];for(let i=0;i<d;i++)for(let c=0;c<4;c++)scores[c]+=z[i]*W[i][c];return scores.indexOf(Math.max(...scores));};
}

function features(cases,net,arm,seed){
 return cases.map((c,i)=>{
  if(["counts","binned","direct_lags"].includes(arm))return {features:inputFeatures(c.x,arm),activity:null};
  const x=arm==="snn_time_shuffle"?scramble(c.x,seed+i):c.x;
  return reservoir(x,net,{analog:arm==="analog_recurrent",recurrent:arm!=="snn_no_recurrence"});
 });
}

function selfTest(){
 const c=events(123,3);const count=x=>inputFeatures(x,"counts").join(",");
 if(c.length!==12||c.some(v=>count(v.x)!=="8,8,8"))throw Error("count matching");
 if(events(333,3,true).some(v=>count(v.x)!=="8,8,8"))throw Error("shift count matching");
 if(JSON.stringify(c)!==JSON.stringify(events(123,3)))throw Error("reproducibility");
 if(c.some(v=>count(v.x)!==count(scramble(v.x,42))))throw Error("shuffle count");
 const n=network(91),a=reservoir(c[0].x,n,{trace:true}),b=reservoir(c[0].x,n,{recurrent:false,trace:true});
 if(!a.trace.every(row=>row.output.every(v=>v===0||v===1))||a.activity<=0||a.activity!==a.trace.flatMap(row=>row.output).reduce((s,v)=>s+v,0))throw Error("spike accounting");
 if(JSON.stringify(a.trace)===JSON.stringify(b.trace))throw Error("recurrence not exercised");
 if(a.trace.some(row=>row.output.some((v,i)=>v===1&&row.voltage[i]!==0)))throw Error("reset");
 if(JSON.stringify(reservoir(c[0].x,n,{trace:true}))!==JSON.stringify(a))throw Error("deterministic network");
 if(fit([[0],[0.1],[1],[1.1]],[0,0,1,1])([1])!==1)throw Error("readout");
 return 9;
}

function run(){
 const seeds=[4101,4102,4103,4104,4105],arms=["counts","binned","direct_lags","analog_recurrent","snn_no_recurrence","snn_recurrent","snn_time_shuffle","snn_label_shuffle"];
 const rows=[],runs=[],traces=[];
 for(const seed of seeds){
  const net=network(seed),train=events(seed*10+1,120),splits={heldout:events(seed*10+2,80),shifted:events(seed*10+3,80,true)};
  const normalY=train.map(c=>c.label);
  for(const arm of arms){
   const tr=features(train,net,arm,seed*1000),y=arm==="snn_label_shuffle"?shuffle(normalY,rng(seed+9000)):normalY;
   const predict=fit(tr.map(f=>f.features),y);
   for(const [split,cases] of Object.entries(splits)){
    const fs=features(cases,net,arm,seed*1000+100000+(split==="shifted"?10000:0));let correct=0,activity=0;
    const confusion=Array.from({length:4},()=>Array(4).fill(0));
    for(let i=0;i<cases.length;i++){const pred=predict(fs[i].features),truth=cases[i].label,ok=Number(pred===truth);correct+=ok;confusion[truth][pred]++;activity+=fs[i].activity??0;rows.push({seed,split,arm,id:cases[i].id,truth,pred,correct:ok,activity:fs[i].activity});}
    runs.push({seed,split,arm,n:cases.length,accuracy:correct/cases.length,mean_activity:fs[0].activity===null?null:activity/cases.length,confusion});
   }
  }
  if(seed===seeds[0])for(let label=0;label<4;label++){const c=splits.heldout.find(c=>c.label===label);traces.push({seed,id:c.id,label,network:net,...reservoir(c.x,net,{trace:true})});}
 }
 const summary={classification:"executed synthetic simulation; exploratory",seeds,train_per_class:120,test_per_class:80,labels:["synchronous","delayed","advanced","independent"],neurons:24,steps:80,tests_passed:9,arms:{},contrasts:{}};
 for(const split of ["heldout","shifted"]){
  summary.arms[split]={};for(const arm of arms){const a=runs.filter(r=>r.split===split&&r.arm===arm).map(r=>r.accuracy);summary.arms[split][arm]={mean:a.reduce((s,v)=>s+v,0)/a.length,min:Math.min(...a),max:Math.max(...a),per_seed:a};}
  const d=seeds.map(seed=>runs.find(r=>r.seed===seed&&r.split===split&&r.arm==="snn_recurrent").accuracy-runs.find(r=>r.seed===seed&&r.split===split&&r.arm==="direct_lags").accuracy);
  summary.contrasts[split]={snn_minus_direct_lags:d,mean:d.reduce((s,v)=>s+v,0)/d.length,all_seeds_exceed_5pp:d.every(v=>v>.05)};
 }
 return {summary,runs,rows,traces};
}
const tests=selfTest();
if(process.argv.includes("--test")) { console.log(tests+" checks passed"); }
else {
 const idx=process.argv.indexOf("--out"), out=idx<0?"evidence/snn-reproduction":process.argv[idx+1];
 if(!out)throw Error("missing output directory");
 mkdirSync(out,{recursive:true});
 const d=run();
 const files={"summary.json":JSON.stringify(d.summary,null,2)+"\n","per_seed.json":JSON.stringify(d.runs,null,2)+"\n","sample_spike_traces.json":JSON.stringify(d.traces)+"\n","predictions.csv":Object.keys(d.rows[0]).join(",")+"\n"+d.rows.map(r=>Object.values(r).join(",")).join("\n")+"\n"};
 const hashes={};for(const [name,content] of Object.entries(files)){writeFileSync(join(out,name),content);hashes[name]=createHash("sha256").update(content).digest("hex");}
 writeFileSync(join(out,"manifest.json"),JSON.stringify({classification:"synthetic",node:process.version,source_sha256:createHash("sha256").update(readFileSync(new URL(import.meta.url))).digest("hex"),sha256:hashes},null,2)+"\n");
 console.log(JSON.stringify(d.summary,null,2));
}
