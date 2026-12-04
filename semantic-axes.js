// Separate ingredient-coordinate explorer; leaves the legacy probability volume unchanged.
(function(root){
  const INPUTS=[
    {key:'egg',label:'卵',unit:'g'},{key:'sugar',label:'砂糖',unit:'g'},
    {key:'fat',label:'純脂肪',unit:'g'},{key:'liquid',label:'追加水分',unit:'g'},
    {key:'bp',label:'BP',unit:'g'}
  ];
  const POUND=['egg','sugar','fat'];
  const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
  const mean=a=>a.reduce((s,v)=>s+v,0)/Math.max(1,a.length);
  function standardized(rows,keys){
    const stats=keys.map(key=>{const a=rows.map(r=>Number(r[key])||0),m=mean(a);return {key,mean:m,sd:Math.sqrt(mean(a.map(v=>(v-m)**2)))||1};});
    return {stats,values:rows.map(r=>stats.map(s=>((Number(r[s.key])||0)-s.mean)/s.sd))};
  }
  function entropy(labels){
    const counts=new Map();labels.forEach(v=>counts.set(v,(counts.get(v)||0)+1));
    if(labels.length<2||counts.size<2)return 0;
    return -[...counts.values()].reduce((s,c)=>{const p=c/labels.length;return s+p*Math.log(p);},0)/Math.log(counts.size);
  }
  function combinations(items,size,start=0,prefix=[],out=[]){
    if(prefix.length===size){out.push(prefix);return out;}
    for(let i=start;i<=items.length-(size-prefix.length);i++)combinations(items,size,i+1,[...prefix,items[i]],out);
    return out;
  }
  function combinationScore(rows,keys){
    const values=standardized(rows,keys).values;let correct=0,mixing=0;
    for(let i=0;i<rows.length;i++){
      const nearest=[];
      for(let j=0;j<rows.length;j++)if(i!==j){
        const d=values[i].reduce((s,v,k)=>s+(v-values[j][k])**2,0);
        nearest.push({d,label:rows[j].category});
      }
      nearest.sort((a,b)=>a.d-b.d);
      const neighbors=nearest.slice(0,Math.min(5,nearest.length));
      if(nearest[0]&&nearest[0].label===rows[i].category)correct++;
      mixing+=entropy(neighbors.map(n=>n.label));
    }
    const accuracy=correct/Math.max(1,rows.length),continuity=mixing/Math.max(1,rows.length);
    return {score:accuracy*(.7+.3*continuity),accuracy,continuity};
  }
  // Explicit source-confirmed 薄力粉 is eligible, plus generic 小麦粉 in the three
  // categories registered as cake-flour recipes. Ambiguous and mixed flour types are excluded.
  const CAKE_FLOUR_ASSUMED_CATEGORIES=new Set(['パウンドケーキ','ジェノワーズ','シフォンケーキ']);
  function eligibleFlourRows(rows){
    return rows.filter(r=>{
      if(typeof r.trainingEligible==='boolean')return r.trainingEligible;
      const flour=String(r.flour||'').trim();
      return flour==='薄力粉'||(flour==='小麦粉'&&CAKE_FLOUR_ASSUMED_CATEGORIES.has(r.category));
    });
  }
  function selectAutoAxes(rows){
    const usable=eligibleFlourRows(rows).filter(r=>INPUTS.every(f=>Number.isFinite(Number(r[f.key]))));
    const candidates=combinations(INPUTS.map(f=>f.key),3).map(keys=>Object.assign({keys},combinationScore(usable,keys)));
    candidates.sort((a,b)=>b.score-a.score||a.keys.join(',').localeCompare(b.keys.join(',')));
    return {keys:candidates[0]?candidates[0].keys:POUND,score:candidates[0]||null,alternatives:candidates.slice(1,4)};
  }
  function jacobi(matrix){
    const n=matrix.length,a=matrix.map(r=>r.slice()),v=Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>i===j?1:0));
    for(let iter=0;iter<100*n*n;iter++){
      let p=0,q=1,max=0;
      for(let i=0;i<n;i++)for(let j=i+1;j<n;j++)if(Math.abs(a[i][j])>max){max=Math.abs(a[i][j]);p=i;q=j;}
      if(max<1e-10)break;
      const t=.5*Math.atan2(2*a[p][q],a[q][q]-a[p][p]),c=Math.cos(t),s=Math.sin(t);
      const app=c*c*a[p][p]-2*s*c*a[p][q]+s*s*a[q][q],aqq=s*s*a[p][p]+2*s*c*a[p][q]+c*c*a[q][q];
      for(let k=0;k<n;k++)if(k!==p&&k!==q){const x=a[k][p],y=a[k][q];a[k][p]=a[p][k]=c*x-s*y;a[k][q]=a[q][k]=s*x+c*y;}
      a[p][p]=app;a[q][q]=aqq;a[p][q]=a[q][p]=0;
      for(let k=0;k<n;k++){const x=v[k][p],y=v[k][q];v[k][p]=c*x-s*y;v[k][q]=s*x+c*y;}
    }
    return a.map((r,i)=>({value:r[i],vector:v.map(x=>x[i])})).sort((x,y)=>y.value-x.value);
  }
  function pca(rows){
    const keys=INPUTS.map(f=>f.key),values=standardized(rows,keys).values,n=values.length;
    const cov=keys.map((_,i)=>keys.map((__,j)=>values.reduce((s,r)=>s+r[i]*r[j],0)/Math.max(1,n-1)));
    const eigen=jacobi(cov),total=eigen.reduce((s,e)=>s+e.value,0)||1;
    return {keys,components:eigen.slice(0,3).map((e,i)=>({label:'主成分'+(i+1),weights:e.vector,variance:e.value/total})),values};
  }
  function build(rows,anchors,mode){
    const usableRows=eligibleFlourRows(rows);
    const all=usableRows.map(r=>Object.assign({},r,{kind:'recipe'})).concat(anchors.map(r=>Object.assign({},r,{kind:'anchor'})));
    if(mode==='pound')return {axes:POUND.map(k=>INPUTS.find(f=>f.key===k)),points:all.map(r=>Object.assign({},r,{coords:POUND.map(k=>Number(r[k])||0)})),description:'小麦粉100g固定。卵・砂糖・純脂肪のパウンド基準座標。バターは純脂肪換算。'};
    if(mode==='pca'){
      const m=pca(all);
      return {axes:m.components.map(c=>({key:c.label,label:c.label,unit:'標準化合成値'})),
        points:all.map((r,i)=>Object.assign({},r,{coords:m.components.map(c=>c.weights.reduce((s,w,j)=>s+w*m.values[i][j],0))})),
        description:'5つの数値入力を標準化した主成分。軸は元材料の単独量ではありません。',pca:m};
    }
    const selection=selectAutoAxes(usableRows);
    return {axes:selection.keys.map(k=>INPUTS.find(f=>f.key===k)),
      points:all.map(r=>Object.assign({},r,{coords:selection.keys.map(k=>Number(r[k])||0)})),
      description:'入力項目から自動選択。近傍カテゴリ一致率と混在度を併せた探索スコア '+(selection.score?selection.score.score.toFixed(3):'—')+'。',
      selection};
  }
  function create(canvas,{rows,anchors,details}){
    const ctx=canvas.getContext('2d');let mode='pound',yaw=-.62,pitch=.28,zoom=1,drag=null,model;
    function project(point,limits,w,h){
      const n=point.map((v,i)=>(v-limits[i].min)/(limits[i].max-limits[i].min||1)*2-1);
      const rx=n[0]*Math.cos(yaw)+n[2]*Math.sin(yaw),rz=-n[0]*Math.sin(yaw)+n[2]*Math.cos(yaw);
      const ry=n[1]*Math.cos(pitch)-rz*Math.sin(pitch),depth=n[1]*Math.sin(pitch)+rz*Math.cos(pitch);
      const scale=Math.min(w*.25,h*.28)*zoom*5/(5+depth);
      return {x:w/2+rx*scale,y:h/2-ry*scale,depth};
    }
    function render(){
      const w=canvas.clientWidth||900,h=canvas.clientHeight||500,ratio=window.devicePixelRatio||1;
      canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);ctx.setTransform(ratio,0,0,ratio,0,0);
      ctx.clearRect(0,0,w,h);ctx.fillStyle='#fff';ctx.fillRect(0,0,w,h);
      model=build(rows,anchors,mode);
      const limits=model.axes.map((axis,i)=>{
        const vals=model.points.map(p=>p.coords[i]).filter(Number.isFinite);
        let min=Math.min(...vals),max=Math.max(...vals);if(min===max){min-=1;max+=1;}
        const pad=(max-min)*.06;return {min:min-pad,max:max+pad};
      });
      const origin=limits.map(l=>l.min),p0=project(origin,limits,w,h);
      limits.forEach((limit,i)=>{
        const end=origin.map((v,j)=>i===j?limit.max:v),p=project(end,limits,w,h);
        ctx.strokeStyle='#6b5d54';ctx.lineWidth=1.5;ctx.beginPath();ctx.moveTo(p0.x,p0.y);ctx.lineTo(p.x,p.y);ctx.stroke();
        ctx.fillStyle='#2b2320';ctx.font='bold 13px sans-serif';ctx.textAlign='center';
        ctx.fillText(model.axes[i].label||model.axes[i].key,p.x+(i===1?-12:0),p.y+(i===1?-10:18));
        ctx.font='11px sans-serif';ctx.fillText(limit.min.toFixed(0),p0.x+(p.x-p0.x)*.08,p0.y+(p.y-p0.y)*.08+13);
        ctx.fillText(limit.max.toFixed(0),p.x,p.y+31);
      });
      const projected=model.points.map(row=>Object.assign({row},project(row.coords,limits,w,h))).sort((a,b)=>b.depth-a.depth);
      for(const p of projected){
        ctx.beginPath();ctx.arc(p.x,p.y,p.row.kind==='anchor'?4:2.8,0,Math.PI*2);
        ctx.fillStyle=p.row.color||'#888';ctx.fill();
        if(p.row.kind==='anchor'){ctx.lineWidth=1.5;ctx.strokeStyle='#2b2320';ctx.stroke();}
      }
      ctx.fillStyle='#6b5d54';ctx.font='12px sans-serif';ctx.textAlign='left';ctx.fillText(model.description,12,h-12);
      details.textContent=model.description+(model.selection?' 次点: '+model.selection.alternatives.map(a=>a.keys.map(k=>INPUTS.find(f=>f.key===k).label).join('・')).join(' ／ '):'');
      canvas.setAttribute('aria-label','材料配合の3D散布図。'+model.axes.map(a=>a.label).join('、')+'の3軸。ドラッグで回転。');
    }
    function setMode(next){mode=next;yaw=-.62;pitch=.28;zoom=1;render();}
    canvas.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY};canvas.setPointerCapture(e.pointerId);});
    canvas.addEventListener('pointermove',e=>{if(!drag)return;yaw+=(e.clientX-drag.x)*.008;pitch=clamp(pitch+(e.clientY-drag.y)*.008,-1.2,1.2);drag={x:e.clientX,y:e.clientY};render();});
    canvas.addEventListener('pointerup',()=>{drag=null;});canvas.addEventListener('pointercancel',()=>{drag=null;});
    canvas.addEventListener('wheel',e=>{e.preventDefault();zoom=clamp(zoom*(e.deltaY<0?1.08:1/1.08),.65,1.8);render();},{passive:false});
    return {render,setMode};
  }
  const api={INPUTS,eligibleFlourRows,selectAutoAxes,pca,build,create};root.RecipeSemanticAxes=api;
  if(typeof module!=='undefined'&&module.exports)module.exports=api;
})(typeof globalThis!=='undefined'?globalThis:this);
