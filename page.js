// The two clouds have different point counts. Rotate in 3D and crossfade them;
// only the category reference has pointwise correspondence to the reconstruction.
window.makePosePlayer=function(){
  'use strict';
  const q=s=>document.querySelector(s),box=q('#rgb'),canvas=q('#sequence'),ctx=canvas.getContext('2d');
  const play=q('#playPose'),seek=q('#timeline'),steps=[...document.querySelectorAll('[data-stage]')];
  const [fx,fy,cx,cy]=window.research.intrinsics,info=q('#stageInfo');
  const mix=(a,b,t)=>a+(b-a)*t;
  function ease(a,b,t){
    const x=Math.max(0,Math.min(1,(t-a)/(b-a)));
    return x*x*(3-2*x)
  }
  const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  function quat(r){
    // Choose the dominant quaternion component to handle half turns.
    const [[a,b,c],[d,e,f],[g,h,i]]=r;
    const u=[1+a+e+i,1+a-e-i,1-a+e-i,1-a-e+i];
    const k=u.indexOf(Math.max(...u));
    const p=[[u[0],h-f,c-g,d-b],[h-f,u[1],b+d,c+g],[c-g,b+d,u[2],h+f],[d-b,c+g,h+f,u[3]]][k];
    const n=Math.hypot(...p);
    return p.map(x=>x/n)
  }
  function slerp(start,end,t){
    let cosine=start.reduce((v,n,i)=>v+n*end[i],0);
    const sign=cosine<0?-1:1;
    const angle=Math.acos(Math.min(1,Math.abs(cosine))),sin=Math.sin(angle);
    const [w,x,y,z]=angle<1e-6?start:start.map((v,j)=>(v*Math.sin((1-t)*angle)+sign*end[j]*Math.sin(t*angle))/sin);
    return [[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],
            [2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],
            [2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]]
  }
  function orbit(yaw,pitch){
    const c=Math.cos(yaw),s=Math.sin(yaw),a=Math.cos(pitch),b=Math.sin(pitch);
    return [[c,0,s],[-b*s,-a,b*c],[a*s,-b,-a*c]]
  }
  let o,ref,example,crop,vertices,origin,target,links,stage=-1,label='',u=0,frame=0,last=0,drag=null,yaw=0,pitch=0;
  const cachedLinks=new Map();
  const backdrop=ctx.createRadialGradient(312,245,35,320,240,388);
  backdrop.addColorStop(0,'#172636');backdrop.addColorStop(1,'#090e16');
  function stroke(a,b,color,w){
    ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.strokeStyle=color;ctx.lineWidth=w;ctx.stroke()
  }
  function draw(){
    const img=q('#rgb img');
    if(!u||!img.naturalWidth||box.dataset.photo!=='ready')return;
    const zoom=ease(.17,.91,u),free=ease(1.16,2,u)*(1-ease(3.12,3.95,u));
    const depth=ease(1.04,1.47,u)*(1-ease(2.3,2.8,u));
    const aligned=ease(3.48,3.94,u);
    const shape=ease(2.11,2.56,u)*(1-.78*aligned);
    const x=crop.x*zoom,y=crop.y*zoom,z=640/mix(640,crop.w,zoom);
    ctx.setTransform(2,0,0,2,0,0);ctx.globalAlpha=1;
    ctx.fillStyle=backdrop;ctx.fillRect(0,0,640,480);
    if(free<1){
      ctx.globalAlpha=1-free;
      ctx.drawImage(img,x,y,640/z,480/z,0,0,640,480)
    }
    if(u<1.45){
      ctx.globalAlpha=1-ease(1,1.45,u);
      const [top,left,bottom,right]=o.box;
      const xs=[(left-x)*z,(right-x)*z],ys=[(top-y)*z,(bottom-y)*z];
      for(let a=0;a<2;a++)for(let b=0;b<2;b++){
        const v=xs[a],w=ys[b],l=Math.min(22,(xs[1]-xs[0])*.21);
        ctx.beginPath();ctx.moveTo(v+(a?-l:l),w);ctx.lineTo(v,w);ctx.lineTo(v,w+(b?-l:l));
        ctx.strokeStyle='#111929bb';ctx.lineWidth=6;ctx.stroke();ctx.strokeStyle='#ffb57d';ctx.lineWidth=3;ctx.stroke()
      }
    }
    if(free>0){
      ctx.globalAlpha=free;
      for(let x=20;x<640;x+=24)for(let y=16;y<480;y+=24){
        ctx.fillStyle='#a3ceff23';ctx.fillRect(x,y,1.5,1.5)
      }
    }
    // Interpolate camera orientation, origin and focal length, keeping the 3D points fixed.
    const angle=mix(.34,1,ease(1.45,2.97,u));
    const r=slerp(origin,target,free*angle);
    if(yaw||pitch){
      // Apply the user's drag after the guided orbit so crossing 180° never flips the view.
      const c=Math.cos(yaw*free),s=Math.sin(yaw*free),a=Math.cos(pitch*free),b=Math.sin(pitch*free);
      for(let k=0;k<3;k++){
        const x=r[0][k],y=r[1][k],z=r[2][k],d=s*x+c*z;
        r[0][k]=c*x-s*z;r[1][k]=a*y-b*d;r[2][k]=b*y+a*d
      }
    }
    const tx=o.trans[0]*(1-free),ty=o.trans[1]*(1-free),tz=mix(o.trans[2],5.4,free);
    const focus=['Mug','Bowl'].includes(o.name)?2590:2420;
    const kx=mix(fx*z,focus,free),ky=mix(fy*z,focus,free);
    // Interpolate projected origin directly so that off-axis objects remain in view.
    const ox=mix((cx+fx*o.trans[0]/o.trans[2]-x)*z,320,free);
    const oy=mix((cy+fy*o.trans[1]/o.trans[2]-y)*z,244,free);
    function proj(p){
      const d=dot(r[2],p)+tz;
      return [ox+kx*((dot(r[0],p)+tx)/d-tx/tz),oy+ky*((dot(r[1],p)+ty)/d-ty/tz),d]
    }
    function cloud(pts,weight,hot){
      if(weight<=0)return;
      const ps=pts.map(proj);
      if(hot){
        ctx.globalAlpha=.26*weight;ctx.strokeStyle='#ffaf68';ctx.lineWidth=.95;ctx.beginPath();
        for(const [i,j] of links){
          ctx.moveTo(ps[i][0],ps[i][1]);ctx.lineTo(ps[j][0],ps[j][1])
        }
        ctx.stroke()
      }
      const colors=hot?['#bc5732','#f27639','#ff9c4d','#ffca78','#fff0c8']:['#17659d','#168ab7','#20bdd9','#5be6fb','#cdfbff'];
      const ordered=ps.sort((a,b)=>b[2]-a[2]);
      for(let i=0;i<ordered.length;i++){
        const [x,y]=ordered[i],near=i/ordered.length;
        if(x<0||x>640||y<0||y>480)continue;
        const size=(hot?2.05:1.47)+1.28*near;
        ctx.fillStyle=colors[Math.min(4,Math.floor(near*5))];
        ctx.globalAlpha=weight*.085;ctx.beginPath();ctx.arc(x,y,2.75*size,0,Math.PI*2);ctx.fill();
        ctx.globalAlpha=weight*(.55+.45*near);ctx.beginPath();ctx.arc(x,y,size,0,Math.PI*2);ctx.fill()
      }
    }
    cloud(example.obs,depth,false);
    if(shape>0){
      const fit=ease(2.35,2.95,u);
      const points=fit===1?example.recon:ref.map((p,i)=>p.map((v,k)=>mix(v,example.recon[i][k],fit)));
      cloud(points,shape,true)
    }
    if(aligned>0){
      const verts=vertices.map(proj);ctx.globalAlpha=aligned;ctx.lineCap='round';
      for(let i=0;i<8;i++)for(let k of [1,2,4])if(!(i&k)){
        const a=verts[i],b=verts[i+k];ctx.setLineDash(a[2]+b[2]>2*tz?[8,6]:[]);
        stroke(a,b,'#160e0ace',6);stroke(a,b,'#ffb661',3)
      }
      ctx.setLineDash([]);
      const center=proj([0,0,0]);
      for(const [i,col] of ['#ff5959','#60ef91','#48baff'].entries()){
        const tip=proj([0,1,2].map(k=>i===k?.285:0));
        stroke(center,tip,'#081324c9',7);stroke(center,tip,col,4);
        ctx.fillStyle=col;ctx.beginPath();ctx.arc(tip[0],tip[1],5,0,Math.PI*2);ctx.fill()
      }
      ctx.fillStyle='white';ctx.beginPath();ctx.arc(center[0],center[1],4.5,0,Math.PI*2);ctx.fill()
    }
    if(free>.76){
      // Keep the unannotated RGB crop in sight while rotating the clouds.
      ctx.save();ctx.globalAlpha=ease(.76,1,free);
      ctx.beginPath();ctx.roundRect(15,15,94,94,10);ctx.clip();
      const [top,left,bottom,right]=o.box;
      const side=Math.min(480,Math.max(right-left,bottom-top)*1.18);
      const sx=Math.max(0,Math.min((left+right-side)*.5,640-side));
      const sy=Math.max(0,Math.min((top+bottom-side)*.5,480-side));
      ctx.drawImage(img,sx,sy,side,side,15,15,94,94);
      ctx.lineWidth=3;ctx.strokeStyle='#ffffff60';ctx.stroke();ctx.restore()
    }
    ctx.globalAlpha=1
  }
  function set(value){
    u=Math.max(0,Math.min(4,value));seek.value=Math.round(250*u);
    seek.style.setProperty('--position',(25*u)+'%');
    box.classList.toggle('showing',u>0);
    const next=Math.round(u);
    if(stage!==next){
      stage=next;steps.forEach((s,i)=>s.setAttribute('aria-pressed',String(i===stage)));
      const caption=['Select a box or press play to follow this object.','The marked region is the detected object.','1,024 depth samples. Drag to rotate.','512 reconstructed points. Drag to rotate.','Predicted 3D box and object axes in the RGB image.'][stage];
      info.textContent=label+' · '+caption;
      seek.setAttribute('aria-valuetext',steps[stage].textContent+' for '+label)
    }
    canvas.classList.toggle('inspect',u>=1.95&&u<=3.1);
    draw()
  }
  function pause(){
    cancelAnimationFrame(frame);frame=0;play.classList.remove('playing');
    play.title=u>=4?'Replay sequence':'Play sequence';play.setAttribute('aria-label',play.title)
  }
  function tick(time){
    if(!last)last=time;
    const step=Math.min(65,time-last)/1000;last=time;
    set(u+step/(u<1?1.35:u<2?2.25:u<3?2.6:2.2));
    if(u>=4){pause();return}
    frame=requestAnimationFrame(tick)
  }
  play.onclick=()=>{
    if(frame){pause();return}
    if(box.dataset.photo!=='ready')return;
    if(u>=4)set(0);
    play.classList.add('playing');play.title='Pause sequence';play.setAttribute('aria-label',play.title);
    last=0;frame=requestAnimationFrame(tick)
  };
  steps.forEach((s,i)=>s.onclick=()=>{yaw=0;pitch=0;set(i);pause()});
  seek.oninput=()=>{set(+seek.value/250);pause()};
  canvas.onpointerdown=e=>{
    if(!canvas.classList.contains('inspect')||e.button!==0)return;
    pause();canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,yaw,pitch]
  };
  canvas.onpointermove=e=>{
    if(!drag)return;
    yaw=drag[2]+(e.clientX-drag[0])*.014;
    pitch=drag[3]+(e.clientY-drag[1])*.011;draw()
  };
  canvas.onlostpointercapture=()=>{drag=null};
  document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
  return {select(item,title){
    o=item;label=title;drag=null;yaw=0;pitch=0;stage=-1;
    const object=window.research.objects[o.name];
    example=object.examples[o.sample];ref=object.a;
    const [y,x,b,a]=o.box,X=[x,a,...o.uv.map(v=>v[0])],Y=[y,b,...o.uv.map(v=>v[1])];
    const l=Math.min(...X),h=Math.max(...X),top=Math.min(...Y),bottom=Math.max(...Y);
    const w=Math.min(640,Math.max(h-l,(bottom-top)*4/3)*1.38);
    crop={x:Math.max(0,Math.min(640-w,(l+h-w)/2)),y:Math.max(0,Math.min(480-.75*w,(top+bottom-.75*w)/2)),w};
    origin=quat(o.rot);target=quat(orbit(o.name==='Camera'?-.85:-.48,o.name==='Bowl'?.55:.32));
    vertices=Array.from({length:8},(_,i)=>o.extent.map((s,k)=>s*(i&(4>>k)?.5:-.5)));
    links=cachedLinks.get(ref)||[];
    if(!cachedLinks.has(ref))for(let i=0;i<ref.length;i++){
      const p=ref[i];
      const near=ref.map(([x,y,z],j)=>[(x-p[0])**2+(y-p[1])**2+(z-p[2])**2,j]).sort((a,b)=>a[0]-b[0]);
      for(const [dist,j] of near.slice(1,8))if(i<j&&dist<.013)links.push([i,j])
    }
    cachedLinks.set(ref,links);set(0);pause()
  },draw}
};


(() => {
'use strict';
const q=s=>document.querySelector(s),all=s=>[...document.querySelectorAll(s)],data=window.research;
function pressed(sel,btn){all(sel).forEach(b=>b.setAttribute('aria-pressed',String(b===btn)))}
function menu(open){
 q('.menu').setAttribute('aria-expanded',String(open));q('.nav').classList.toggle('open',open)
}
q('.menu').onclick=()=>menu(!q('.nav').classList.contains('open'));
all('nav a').forEach(a=>a.onclick=()=>menu(false));
document.addEventListener('keydown',e=>{if(e.key==='Escape')menu(false)});
const modal=q('#figure'),diagram=q('.diagram'),overview=q('.diagram img');
const figureSrc=window.embeddedAssets?.['method.webp']||'method.webp';
function loadFigure(){
 if(!overview.hasAttribute('src')||(overview.complete&&!overview.naturalWidth))overview.src=figureSrc
}
const nearMethod=new IntersectionObserver(([entry])=>{
 if(!entry.isIntersecting)return;
 loadFigure();nearMethod.disconnect()
},{rootMargin:'220px 0px'});
nearMethod.observe(diagram);
diagram.onfocus=loadFigure;
diagram.onclick=()=>{
 loadFigure();
 const image=modal.querySelector('img');
 if(!image.naturalWidth)image.src=figureSrc;
 modal.showModal();document.body.classList.add('lock')
};
q('#figure button').onclick=()=>modal.close();
modal.onclick=e=>{if(e.target===modal)modal.close()};
modal.onclose=()=>document.body.classList.remove('lock');
let copyTimer;
q('#copy').onclick=async()=>{
 const code=q('code'),s=q('#copy span');
 let ok=false;
 try{await navigator.clipboard.writeText(code.textContent);ok=true}
 catch{
  const range=document.createRange();range.selectNodeContents(code);getSelection().removeAllRanges();getSelection().addRange(range);
  try{ok=document.execCommand('copy')}catch{}
  if(ok)getSelection().removeAllRanges()
 }
 s.textContent=ok?'Copied':'Select & copy';clearTimeout(copyTimer);
 copyTimer=setTimeout(()=>s.textContent='Copy BibTeX',2200)
};
if(data.scenes){
 const pics=q('#poses'),labels=q('#picks'),toggle=q('#show');
 let scene,enabled=true,selection;
 const player=window.makePosePlayer();
 const colors=['#ffac6a','#71f1ec','#ffd772','#cfadff','#8dfbbb','#ff9393','#b8e8ff'];
 function overlay(show){
  enabled=show;pics.style.visibility=show?'visible':'hidden';toggle.setAttribute('aria-pressed',String(show));
  toggle.querySelector('span').textContent=show?'Hide boxes':'Show boxes'
 }
 function pick(i,notify=true){
  const o=scene.items[i];pressed('#picks button',labels.children[i]);
  q('#dims').textContent=o.size.map(n=>n.toFixed(1)).join(' × ')+' cm';
  all('#poses g').forEach((g,j)=>{
   const color=colors[j%colors.length];g.setAttribute('stroke',color);g.setAttribute('stroke-width',j===i?'3.5':'2');
   g.setAttribute('opacity',j===i?'1':'.75');
   labels.children[j].style.boxShadow='inset 0 -3px 0 '+color
  });
  selection=o;player.select(o,labels.children[i].textContent);
  if(notify)window.compareInstance(o.name,o.sample);
  overlay(true)
 }
 function load(k,index){
  scene=data.scenes[k];
  window.posePhotos.display(q('#rgb'),'scene-'+scene.sn+'.webp',([photo])=>{
    photo.alt='REAL275 scene '+scene.sn+', frame 0000';
    q('#rgb img').replaceWith(photo);player.draw()
  });
  labels.replaceChildren();pics.replaceChildren();
  const seen={};
  scene.items.forEach((o,i)=>{
   const b=document.createElement('button');const rep=scene.items.filter(a=>a.name===o.name).length>1;
   seen[o.name]=(seen[o.name]||0)+1;
   b.textContent=o.name+(rep?' '+seen[o.name]:'');b.onclick=()=>pick(i);
   labels.append(b);
   let d='';
   o.uv.forEach((v,j)=>{for(const bit of [1,2,4])if(!(j&bit))d+='M'+v.join(',')+' L'+o.uv[j+bit].join(',')});
   const g=document.createElementNS('http://www.w3.org/2000/svg','g');
   const [y,x,y2,x2]=o.box;
   g.innerHTML='<title>'+b.textContent+'</title><rect x="'+x+'" y="'+y+'" width="'+(x2-x)+'" height="'+(y2-y)+'" fill="transparent" stroke="none"/><path d="'+d+'" stroke="#090f23" opacity=".56" stroke-width="4.4" fill="none"/><path d="'+d+'" fill="none" stroke-linejoin="round" stroke-linecap="round"/>';
   g.onclick=()=>pick(i);pics.append(g);
  });
  pick(index??Math.max(0,scene.items.findIndex(o=>o.name===q('[data-object][aria-pressed=true]').dataset.object)),index===undefined);
  pressed('[data-scene]',q('[data-scene="'+k+'"]'))
 }
 q('.see').onclick=()=>window.compareInstance(selection.name,selection.sample);
 toggle.onclick=()=>overlay(!enabled);
 all('[data-scene]').forEach(b=>b.onclick=()=>load(+b.dataset.scene));
 window.showScene=ex=>load(ex.scene,ex.item);
 const mug=data.objects.Mug;
 window.showScene(mug.examples[mug.pair[0]])
}else{
 const divider=q('#divider'),wipe=q('#wipe');
 divider.oninput=()=>{wipe.style.setProperty('--split',divider.value+'%');divider.setAttribute('aria-valuetext',divider.value+' percent uniform weights')};
 function paths(p){
  let lines='';
  p.forEach(([x,y],i)=>{for(const t of [1,2,4])if(!(t&i))lines+='M'+x+','+y+'L'+p[i+t].join(',')});
  return lines
 }
 function box(p,color,gt){
  let d=paths(p);
  return '<g class="'+(gt?'truth':'prediction')+'" stroke-linejoin="round" fill="none" '+(gt?'stroke-dasharray="10 7"':'')+'><path d="'+d+'" stroke="#091018" opacity=".62" stroke-width="'+(gt?5.8:9)+'"/><path d="'+d+'" stroke="'+color+'" stroke-width="'+(gt?3.4:5.6)+'"/></g>'
 }
 function setCase(btn){
  const item=data.cases[+btn.dataset.case];pressed('[data-case]',btn);
  window.posePhotos.display(wipe,item.img,images=>{
    const [x,y,a]=item.crop;
    ['#before','#after'].forEach((s,j)=>{
      const img=images[j];
      img.alt=item.name+(j?' with calibrated weights':' with uniform weights');
      Object.assign(img.style,{width:100*item.w/a+'%',height:100*item.h/a+'%',left:-100*x/a+'%',top:-100*y/a+'%'});
      q(s+' img').replaceWith(img);
      q(s+' svg').innerHTML=box(item.boxes[j+1],j===0?'#ff613b':'#21ffdc',false)+box(item.boxes[0],'white',true)
    });
    q('#uDeg').textContent=item.r[0].toFixed(1)+'°';q('#fDeg').textContent=item.r[1].toFixed(1)+'°'
  });
  if(wipe.getAttribute('aria-busy')==='true'){
    q('#uDeg').textContent='–';q('#fDeg').textContent='–'
  }
  divider.value=50;divider.oninput()
 }
 all('[data-case]').forEach(btn=>btn.onclick=()=>setCase(btn));
 all('[data-layout]').forEach(btn=>btn.onclick=()=>{
  pressed('[data-layout]',btn);wipe.classList.toggle('overlay',btn.dataset.layout==='wipe');
  divider.value=50;divider.oninput()
 });
 q('.gt').onclick=()=>q('.gt').setAttribute('aria-pressed',String(!wipe.classList.toggle('noGT')));
 setCase(q('[data-case]'));
 const plot=q('#plot'),colors=['#007872','#da5d27','#6952ba'],names=['Full calibration','No learned correction','Uniform weights'];
 const x=i=>78+110*i,y=t=>260-t*2.89;
 function change(idx){
  const values=data.bins[idx];
  q('#readout').innerHTML=names.map((name,i)=>'<div><i style="background:'+colors[i]+';border-radius:'+(i===0?'100%':0)+';transform:rotate('+(i===2?45:0)+'deg)"></i>'+name+'<b>'+values[i+1].toFixed(2)+'%</b></div>').join('');
  pressed('#plot button',plot.children[idx+1])
 }
 let svg='<svg viewBox="0 0 578 310" role="img" aria-label="Category-balanced success percentage by median NOCS error">';
 for(let n=0;n<=80;n+=20)svg+='<text x="45" y="'+(y(n)+5)+'" text-anchor="end" fill="#465163" font-size="18">'+n+'</text><path d="M53 '+y(n)+'h515" stroke="#cdd2db"/>';
 data.bins.forEach((d,j)=>{svg+='<text x="'+x(j)+'" y="294" font-size="18" fill="#354154" text-anchor="middle">'+d[0].toFixed(3)+'</text>'});
 colors.forEach((c,i)=>{
  svg+='<polyline points="'+data.bins.map((d,j)=>x(j)+','+y(d[i+1])).join(' ')+'" fill="none" stroke-width="3.5" stroke="'+c+'" stroke-dasharray="'+['none','8 5','3 4'][i]+'"/>';
  data.bins.forEach((d,j)=>{
   let X=x(j),Y=y(d[i+1]);
   svg+='<g transform="translate('+X+' '+Y+')" fill="'+c+'" stroke="white" stroke-width="1.2">'+['<circle r="8"/>','<rect x="-5" y="-5" width="10" height="10"/>','<rect x="-4" y="-4" width="8" height="8" transform="rotate(45)"/>'][i]+'</g>'
  })
 });
 plot.innerHTML=svg+'</svg>';
 data.bins.forEach((d,i)=>{
  const b=document.createElement('button');b.setAttribute('aria-label','Median NOCS error '+d[0].toFixed(3));b.style.left=(x(i)-37)/578*100+'%';b.style.width=74/578*100+'%';b.onclick=()=>change(i);plot.append(b)
 });
 change(2)
}
})();
