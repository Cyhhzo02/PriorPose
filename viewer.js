// Swap a whole case together. An <img> can retain the previous pixels while a new URL loads.
window.posePhotos=(()=>{
  const pending=new WeakMap(),cache=new Map(),d=window.research;
  const missingThumbs=new Map();
  const names=d.scenes?d.scenes.map(s=>'scene-'+s.sn+'.webp'):d.cases.map(c=>c.img);
  function fetchPhoto(name,priority){
    if(cache.has(name))return cache.get(name);
    const entry={};
    cache.set(name,entry);
    const photos=Array.from({length:d.scenes?3:2},()=>{
      const image=new Image();
      image.decoding='async';
      image.fetchPriority=priority;
      image.src=window.embeddedAssets?.[name]||name;
      return image
    });
    entry.done=Promise.all(photos.map(im=>im.decode())).then(()=>{
      entry.photos=photos;
      const failed=missingThumbs.get(name);
      missingThumbs.delete(name);
      if(failed)failed.forEach((fn,el)=>{if(el.isConnected)fn(photos)});
      return photos
    },()=>{
      if(cache.get(name)===entry)cache.delete(name);
      return null
    });
    return entry
  }
  function display(panel,name,apply){
    const request={};
    pending.set(panel,request);
    const thumb=panel.classList.contains('thumb');
    const finish=photos=>{
      if(pending.get(panel)!==request)return;
      panel.setAttribute('aria-busy','false');
      const status=panel.querySelector('.photo-state');
      if(!photos){
        panel.dataset.photo='error';
        if(thumb&&panel.isConnected){
          if(!missingThumbs.has(name))missingThumbs.set(name,new Map());
          missingThumbs.get(name).set(panel,finish)
        }
        if(status){
          status.textContent='Image unavailable ';
          const retry=document.createElement('button');
          retry.textContent='Retry';retry.onclick=()=>display(panel,name,apply);status.append(retry)
        }
        return
      }
      panel.dataset.photo='ready';
      apply(photos);
      if(status)status.replaceChildren()
    };
    const entry=fetchPhoto(name,'high');
    if(entry.photos){finish(entry.photos);return}
    panel.setAttribute('aria-busy','true');panel.dataset.photo='loading';
    if(!thumb){
      let status=panel.querySelector('.photo-state');
      if(!status){
        status=document.createElement('div');status.className='photo-state';
        status.setAttribute('role','status');panel.append(status)
      }
      status.textContent='Loading image…'
    }
    entry.done.then(finish)
  }
  // Warm the small gallery in the background once the default image is ready.
  fetchPhoto(names[0],'high').done.then(()=>{
    if(!navigator.connection?.saveData)names.slice(1).forEach(n=>fetchPhoto(n,'low'))
  });
  return {display}
})();


(() => {
'use strict';
const q=s=>document.querySelector(s), all=s=>[...document.querySelectorAll(s)];
const field=document.documentElement.dataset.kind==='field',D=window.research.objects;
const canvas=q('#cloud'),ctx=canvas.getContext('2d'),view=q('#viewer'),hint=q('#hint'),baseHint=hint.textContent;
const reduce=matchMedia('(prefers-reduced-motion: reduce)').matches;
let W=0,H=0,name='Mug',mode='pc',theta=-.45,phi=.35,scale=1,drag=null,active=-1,similar=[],screen=[],show=true,spin=!reduce,frame=0,last=0;
let obj,edges,points,center,extent,span,colors,neighbors;
const mix=(a,b,t)=>a+(b-a)*t, clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
let morph=q('#morph'),amount=field?0:+morph.value/100;
let palette=field?[102,232,224]:[255,153,105];
const rgb=(a,b,t)=>a.map((v,i)=>Math.round(mix(v,b[i],t)));
function ramp(colors,n){
  let k=clamp(n,0,.99999)*(colors.length-1),i=Math.floor(k);
  return rgb(colors[i],colors[i+1],k-i)
}
let pair=[],layer='model',run=0,replaying=false;
function stop(){
  cancelAnimationFrame(run);replaying=false;
  if(q('#replay')){q('#replay').classList.remove('running');q('#replay').title='Replay deformation';q('#replay').setAttribute('aria-label','Replay deformation')}
}
function morphTo(value,redraw=true){
  amount=value/100;morph.value=value;morph.style.setProperty('--slide',value+'%');
  morph.setAttribute('aria-valuetext',Math.round(value)+'% toward predicted instances');if(redraw)render()
}
function replay(){
  if(replaying){stop();return}
  morphTo(0);
  if(layer==='obs')setLayer('model');
  animate(false);replaying=true;
  q('#replay').classList.add('running');q('#replay').title='Pause deformation';q('#replay').setAttribute('aria-label','Pause deformation');
  const start=performance.now();
  function step(now){
    if(!replaying)return;
    const t=(now-start)/1000;
    morphTo(50*(1-Math.cos(Math.PI*clamp((t-.32)/1.85,0,1))));
    if(t>=2.17){stop();return}
    run=requestAnimationFrame(step)
  }run=requestAnimationFrame(step)
}
function setLayer(v,redraw=true){
  layer=v;stop();
  all('[data-layer]').forEach(t=>t.setAttribute('aria-pressed',String(t.dataset.layer===v)));
  q('.control').hidden=v==='obs';
  hint.textContent=v==='model'?baseHint:v==='obs'?'Visible depth points in the predicted object frame.':'White points show visible depth. Color shows the reconstructed shape.';
  if(redraw)render()
}
function priorUI(){
  const examples=obj.examples;
  const choices=q('.samples');
  choices.replaceChildren();
  const more=examples.length>2;
  const xtra=(slot)=>{
    const button=document.createElement('button'),n=pair[slot],ex=examples[n];
    const scene=window.research.scenes[ex.scene],sample=scene.items[ex.item];
    const [y,x,y2,x2]=sample.box,w=x2-x,h=y2-y,edge=Math.max(w,h)*1.14;
    button.className='sample';button.dataset.slot=slot;
    const label='Scene '+scene.sn;
    button.innerHTML='<span class="thumb"></span><span><b>'+label+(more?'<span class="count">'+(n+1)+' / '+examples.length+'</span>':'')+'</b><small>'+sample.size.map(x=>x.toFixed(1)).join(' × ')+' cm</small></span>';
    choices.append(button);
    const thumb=button.querySelector('.thumb'),pic='scene-'+scene.sn+'.webp';
    window.posePhotos.display(thumb,pic,images=>{
      if(!button.isConnected)return;
      const img=images[slot+1];
      img.alt='';
      Object.assign(img.style,{width:640/edge*100+'%',left:50-(x+x2)/2/edge*100+'%',top:50-(y+y2)/2/edge*100+'%'});
      thumb.replaceChildren(img)
    });
    button.setAttribute('aria-label',label+' '+name+' '+(n+1)+(more?', show next instance':', show scene'));
    button.title=more?'Switch this instance':'View in scene';
    if(more){
      button.insertAdjacentHTML('beforeend','<svg viewBox="0 0 20 20" aria-hidden="true"><g fill="none" stroke="currentColor" stroke-width="1.5"><rect x="3" y="7" width="10" height="10" rx="2"/><path d="M7 5v-.5A1.5 1.5 0 0 1 8.5 3h7A1.5 1.5 0 0 1 17 4.5v7a1.5 1.5 0 0 1-1.5 1.5H15"/></g></svg>');
    }
    button.onclick=()=>{
      stop();animate(false);morphTo(100);
      if(more){
        let next=(n+1)%examples.length;
        if(next===pair[1-slot])next=(next+1)%examples.length;
        pair[slot]=next;priorUI();prepare();
        q('[data-slot="'+slot+'"]').focus({preventScroll:true});
        window.showScene(examples[next])
      }else{if(view.classList.contains('expanded'))q('#zoom').click();window.showScene(ex);q('#demo').scrollIntoView()}
    };
  };
  xtra(0);xtra(1)
}
function regionButtons(){
  const samples=name==='Mug'?[['Handle',[.358,.01,.015]],['Rim',[-.05,.232,.162]],['Base',[-.09,-.215,.122]]]:
    [['Top',[0,1,0]],['Side',[1,0,0]],['Bottom',[0,-1,0]]];
  const zone=q('#landmarks');zone.replaceChildren();
  samples.forEach(([label,target])=>{
    const b=document.createElement('button');
    b.textContent=label;b.setAttribute('aria-pressed','false');
    const d=obj.a.map(p=>Math.hypot(...p.map((x,i)=>x-target[i])));
    b.dataset.site=d.indexOf(Math.min(...d));
    b.onclick=()=>{animate(false);angles();select(active===+b.dataset.site?-1:+b.dataset.site)};
    zone.append(b)
  })
}
function prepare(){
  points=obj.a;
  const sets=field?[points]:[points,...pair.map(k=>obj.examples[k].recon)];
  const union=sets.flat();
  const box=[0,1,2].map(k=>[Math.min(...union.map(p=>p[k])),Math.max(...union.map(p=>p[k]))]);
  center=box.map(([a,b])=>(b+a)/2);extent=box.map(([a,b])=>(b-a)*.54);
  span=Math.hypot(...extent)*2/1.08;
  if(field){
    colors=points.map((p,i)=>{
      if(mode==='rho')return ramp([[53,39,163],[0,129,242],[5,233,220],[236,244,38],[255,78,11]],obj.rho[i]);
      return ramp([[220,36,255],[111,75,250],[7,177,255],[13,250,162],[246,237,35],[255,73,31]],clamp(.82*obj.pc[i][0]+.18*obj.pc[i][1],0,1))
    })
  }
  render()
}

const graphCache=new WeakMap();
function graph(ps){
  if(graphCache.has(ps))return graphCache.get(ps);
  let ans=[];
  for(let i=0;i<ps.length;i++){
    const p=ps[i],list=ps.map(([x,y,z],j)=>[(p[0]-x)**2+(p[1]-y)**2+(p[2]-z)**2,j]).sort((a,b)=>a[0]-b[0]);
    for(let k=1;k<=10;k++){
      const [d,j]=list[k];
      if(i<j && d<.014)ans.push([i,j,Math.sqrt(d)])
    }
  }
  graphCache.set(ps,ans);return ans;
}
function choose(n,sample){
  name=n;obj=D[n];active=-1;similar=[];q('#clear').hidden=true;hint.textContent=baseHint;
  if(field){const bytes=Uint8Array.from(atob(obj.sim),c=>c.charCodeAt(0));neighbors=new Uint16Array(bytes.buffer)}
  all('[data-object]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.object===n)));
  edges=graph(obj.a);angles();
  if(field){regionButtons()}else{
    stop();pair=obj.pair.slice();
    if(sample!=null&&pair[0]!==sample){
      if(pair[1]===sample)pair.reverse();else pair[0]=sample
    }
    priorUI();setLayer('model',false);morphTo(100,false);
  }
  prepare();
}
function angles(){
  theta=({Mug:-.43,Camera:-.95,Laptop:-.55,Bottle:-.47,Bowl:-.26,Can:-.4})[name];
  phi=({Laptop:.33,Mug:.36,Bowl:.55,Camera:.32,Bottle:.21,Can:.25})[name];scale=1;
}
function select(i){
  active=i;
  all('[data-site]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.site===i)));
  similar=i<0?[]:Array.from(neighbors.slice(15*i,15*i+15));q('#clear').hidden=i<0;
  q('#clear').textContent='Clear selection ×';
  hint.textContent=i<0?baseHint:'Site '+(i+1)+'  ·  Reliability '+obj.rho[i].toFixed(3)+'  ·  15 descriptor neighbors';
  render();
}
function render(){
  if(!W||!obj||!points)return;
  ctx.clearRect(0,0,W,H);
  if(field){draw(0);return}
  const total=W;
  W=total/2;
  for(let j=0;j<2;j++){
    ctx.save();ctx.translate(W*j,0);ctx.beginPath();ctx.rect(0,0,W,H);ctx.clip();
    draw(j);ctx.restore()
  }
  W=total
}
function draw(side){
  const sample=field?null:obj.examples[pair[side]];
  if(!field){
    palette=side?[82,215,255]:[255,153,105];
    points=obj.a.map((p,i)=>p.map((v,k)=>mix(v,sample.recon[i][k],amount)));
    colors=points.map(p=>ramp(side?[[48,105,248],[32,186,255],[69,247,233],[205,255,243]]:[[219,65,45],[255,125,56],[255,182,90],[255,239,204]],.48+.42*(p[1]-center[1])/extent[1]));
  }
  const a=Math.cos(theta),b=Math.sin(theta),c=Math.cos(phi),s=Math.sin(phi);
  const factor=({Mug:1.14,Laptop:1.14,Bottle:.91,Camera:1.02,Bowl:1.03,Can:.96})[name];
  const boundsX=Math.abs(a)*extent[0]+Math.abs(b)*extent[2];
  const boundsY=Math.abs(c)*extent[1]+Math.abs(s)*(Math.abs(b)*extent[0]+Math.abs(a)*extent[2]);
  const unit=field?Math.min(Math.min(W*.88,H*.91)*factor*scale/span, W*.45/boundsX, H*(W<480?.385:.435)/boundsY):Math.min(W*.45/boundsX,H*.377/boundsY,1.55*Math.min(H,W)/span);
  const ox=W*.5,oy=H*(field?.505:.52);
  const project=(x,y,z)=>{
    const d=-b*x+a*z;
    return [ox+unit*(a*x+b*z),oy-unit*(y*c-s*d), (s*y+c*d)/span]
  };
  const projectLocal=p=>project(p[0]-center[0],p[1]-center[1],p[2]-center[2]);
  const path=(p,q)=>{ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1])};
  const stroke=(p,q,style,w=1)=>{ctx.strokeStyle=style;ctx.lineWidth=w;ctx.beginPath();path(p,q);ctx.stroke()};
  const ball=(x,y,r,col)=>{ctx.fillStyle=col;ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fill()};
  const [dx,dy,dz]=extent;
  const floor=project(0,-dy,0);
  ctx.save();
  const radius=Math.min(W*.52,H*.64);
  let grid=ctx.createRadialGradient(ox,floor[1],0,ox,floor[1],radius);
  grid.addColorStop(0,'rgba('+palette+',.32)');grid.addColorStop(.64,'rgba('+palette+',.095)');grid.addColorStop(1,'rgba('+palette+',0)');
  ctx.beginPath();
  for(let k=-12;k<=12;k++){
    const d=k*span/12;path(project(d,-dy,-span),project(d,-dy,span));path(project(-span,-dy,d),project(span,-dy,d))
  }ctx.strokeStyle=grid;ctx.lineWidth=.82;ctx.stroke();
  ctx.restore();
  let corners=Array.from({length:8},(_,i)=>project((i&1?1:-1)*dx,(i&2?1:-1)*dy,(i&4?1:-1)*dz));
  for(let i=0;i<8;i++)for(const j of [1,2,4]){
    const p=corners[i],t=corners[i^j];
    if(i<(i^j)){
      ctx.setLineDash(p[2]+t[2]<-.08?[4,5]:[]);
      stroke(p,t,'rgba('+palette+','+(p[2]+t[2]<-.08?.3:.51)+')',.95);
      ctx.setLineDash([])
    }
    stroke(p,p.map((v,k)=>mix(v,t[k],.058)),'rgba('+palette+',.91)',1.65);
  }
  screen=points.map(projectLocal);
  let base=field?Math.min(W/535,H/415):Math.min(W/386,H/360),dot=clamp(base,0.48,2.3);
  if(field||layer!=="obs"){
  ctx.globalCompositeOperation='lighter';
  const layers=Array.from({length:6},()=>[]);
  for(const [i,j,d] of edges){
    const z=(screen[i][2]+screen[j][2])/2;
    const index=clamp(Math.floor((z+.42)*6.9),0,5);
    layers[index].push([i,j])
  }
  for(let m=0;m<6;m++){
    ctx.beginPath();
    for(const [i,j] of layers[m])path(screen[i],screen[j]);
    ctx.lineWidth=dot*.81;ctx.strokeStyle='rgba('+palette+','+((active>=0?.25:1)*(.055+.038*m))+')';ctx.stroke();
  }
  if(field){
    ctx.globalCompositeOperation='source-over';
    if(active>=0)for(const n of similar)stroke(screen[active],screen[n],'#ffcc494d',1.1*dot);
  }
  const sorted=screen.map((p,i)=>i).sort((i,j)=>screen[i][2]-screen[j][2]);
  for(let i of sorted){
    const [x,y,z]=screen[i],u=clamp(.54+z*1.07,.05,1),hit=similar.includes(i),lit=i===active||hit;
    let r=(field?2.18+1.67*u:1.35+1.62*u)*dot;
    const color=hit?[255,214,32]:active>=0&&i!==active?[103,136,165]:colors[i];
    const attenuation=active>=0&&!lit?.37:1;
    const level=(field?.54+.46*u:.28+u*.68)*attenuation;
    if(lit)r=5.7*dot;
    ball(x,y,r*4.8,'rgba('+color+','+(.033*level)+')');
    ball(x,y,r*2.25,'rgba('+color+','+(.094*level)+')');
    ball(x,y,r,'rgba('+color+','+(lit?1:level)+')');
    if(!field&&(u>.42||lit))ball(x,y,r*.41,'rgba('+color+','+(.50*level)+')');
  }
  ctx.globalCompositeOperation='source-over';
  if(active>=0){
    let [x,y]=screen[active];ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,10,0,2*Math.PI);ctx.stroke();
    ball(x,y,3,'white')
  }
  }
  if(!field){
    if(layer!=='model'){
      const obs=sample.obs.map(projectLocal).sort((p,q)=>p[2]-q[2]);
      for(const [x,y,z] of obs){
        if(layer==='obs')ball(x,y,2.6*dot,'rgba('+palette+','+clamp(.65+z,.32,.97)+')');
        else ball(x,y,1.65*dot,'rgba(255,255,255,.88)')
      }
    }
    return
  }
  const centerAxis=[W*.081,H-43],size=W<430?18:23;
  ctx.font='500 11px Inter, sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';
  [[a,-s*b,'#ff916f','X'],[0,-c,'#80e2af','Y'],[b,s*a,'#81b8ff','Z']].forEach(([x,y,col,label])=>{
    let end=[centerAxis[0]+size*x,centerAxis[1]+size*y];
    stroke(centerAxis,end,col,1.4);ball(...end,2.3,col);ctx.fillStyle=col;
    ctx.fillText(label,end[0]+x*10,end[1]+(y>0?1:-1)*9);
  });ball(...centerAxis,2.4,'#eff2f7');
}
function resize(){
  const box=canvas.getBoundingClientRect(),dpr=Math.min(devicePixelRatio||1,2);
  W=box.width;H=box.height;canvas.width=Math.round(W*dpr);canvas.height=Math.round(H*dpr);
  ctx.setTransform(dpr,0,0,dpr,0,0);render()
}
function loop(now){
  frame=0;if(!spin||!show||document.hidden)return;
  if(last && now-last>32){theta+=Math.min(now-last,70)*.00021;render();last=now}
  if(!last)last=now;
  frame=requestAnimationFrame(loop)
}
function animate(go){
  spin=go;last=0;
  const btn=q('#spin');btn.classList.toggle('paused',!spin);btn.title=spin?'Pause rotation':'Rotate model';btn.setAttribute('aria-label',btn.title);
  if(!frame&&spin&&show)frame=requestAnimationFrame(loop)
}
function reset(){
  animate(false);angles();if(field)select(-1);else{choose(name);window.showScene(obj.examples[pair[0]])}render()
}
all('[data-object]').forEach(b=>b.onclick=()=>{
  animate(false);choose(b.dataset.object);
  if(!field){window.showScene(obj.examples[pair[0]])}
});
if(!field){
  window.compareInstance=(category,sample)=>{
    animate(false);choose(category,sample)
  };
  all('[data-layer]').forEach(b=>b.onclick=()=>setLayer(b.dataset.layer));
  q('#replay').onclick=replay
}
all('[data-mode]').forEach(b=>b.onclick=()=>{
  mode=b.dataset.mode;all('[data-mode]').forEach(t=>t.setAttribute('aria-pressed',String(t===b)));
  q('.legend').classList.toggle('heat',mode==='rho');q('.legend span').textContent=mode==='rho'?'Low to high':'Feature colors';
  select(-1);prepare()
});
if(morph){
  const update=()=>{stop();animate(false);morphTo(+morph.value)};
  morph.oninput=update;all('[data-morph]').forEach(b=>b.onclick=()=>{morph.value=b.dataset.morph;update()});
}
q('#clear').onclick=()=>select(-1);
q('#spin').onclick=()=>animate(!spin);q('#reset').onclick=reset;
q('#zoom').onclick=()=>{
  const big=view.classList.toggle('expanded');document.body.classList.toggle('lock',big);
  q('#zoom').title=big?'Close viewer':'Expand viewer';q('#zoom').setAttribute('aria-label',q('#zoom').title);
  for(const el of all('header,.copy,body>section,footer'))el.inert=big;
  resize()
};
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&view.classList.contains('expanded'))q('#zoom').click()});
canvas.addEventListener('keydown',e=>{
  if(e.key.toLowerCase()==='r')reset();
  if(e.key.startsWith('Arrow')){
    animate(false);e.preventDefault();
    theta+=e.key==='ArrowLeft'?-.14:e.key==='ArrowRight'?.14:0;
    phi=clamp(phi+(e.key==='ArrowUp'?.12:e.key==='ArrowDown'?-.12:0),-1.49,1.49);render()
  }
  if(field&&(e.key==='Enter'||e.key===' ')){e.preventDefault();animate(false);select((active+1)%points.length)}
});
canvas.onpointerdown=e=>{
  if(e.button!==0)return;
  animate(false);drag={x:e.clientX,y:e.clientY,a:theta,b:phi,moved:false};canvas.setPointerCapture(e.pointerId)
};
canvas.onpointermove=e=>{
  if(!drag)return;
  const x=e.clientX-drag.x,y=e.clientY-drag.y;
  if(Math.abs(x)+Math.abs(y)>4)drag.moved=true;
  theta=drag.a+x*.009;phi=clamp(drag.b+y*.009,-1.46,1.46);render()
};
canvas.onpointerup=e=>{
  if(drag&&!drag.moved&&field){
    const r=canvas.getBoundingClientRect();let d=22,nearest=-1;
    screen.forEach(([x,y],i)=>{let z=Math.hypot(e.clientX-r.left-x,e.clientY-r.top-y);if(z<d){d=z;nearest=i}});
    select(nearest===active?-1:nearest)
  }
  drag=null;
};
canvas.onlostpointercapture=()=>drag=null;
new ResizeObserver(resize).observe(canvas);
new IntersectionObserver(([entry])=>{show=entry.isIntersecting;animate(spin)}).observe(canvas);
document.addEventListener('visibilitychange',()=>animate(spin));
choose('Mug');resize();animate(field&&spin)
})();
