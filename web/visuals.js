import {icon} from './icons.js';
const $ = q => document.querySelector(q);
const colors = {momentum:'#6a35dd',reversal:'#a55a00',volatility:'#b72354',liquidity:'#00745a',depth:'#096e86',horizon:'#254ac2'};
export const tint = id => colors[id] || '#763ad6';
export const pct = n => n == null ? '—' : Number(n.toFixed(1))+'%';
const reduced = matchMedia('(prefers-reduced-motion:reduce)').matches;

export function chart(history, quote, estimate, hours, error) {
  const svg = $('#chart'), tip=$('.hint'), empty=$('.chart-empty');
  const w=svg.clientWidth, h=svg.clientHeight;
  tip.hidden=true;
  const data = history.map(([t,p])=>[t,p*100]);
  if(quote && quote.as_of > (data.at(-1)?.[0] || 0)) data.push([quote.as_of,quote.yes*100]);
  if(data.length<2) {
    svg.replaceChildren();
    svg.onpointermove=null;
    empty.hidden=false;
    empty.textContent=error || (history.length ? 'Waiting for a second price…' : 'Waiting for price history…');
    return;
  }
  empty.hidden=true;
  const values=data.map(p=>p[1]);
  if(estimate!=null) values.push(estimate);
  const low=Math.min(...values), high=Math.max(...values);
  const step = [1,2,5,10,15,20,25].find(d=>high-low<=4*d);
  const top=Math.min(100,Math.ceil(high/step)*step + (high%step<0.01?step:0));
  const bottom=Math.max(0,Math.min(Math.floor(low/step)*step,top-4*step));
  const max=Math.min(100,Math.max(bottom+step*4,top));
  const right=w-48, baseline=h-27, end=data.at(-1)[0], start=data[0][0];
  const x = t => 2+(right-2)*(t-start)/(end-start);
  const y = p => 11+(baseline-11)*(max-p)/(max-bottom);
  const clock = (t,detail=false)=>new Date(t).toLocaleString('en-US',hours==168&&!detail?
    {month:'short',day:'numeric'}:{hour:'2-digit',minute:'2-digit',hourCycle:'h23',...(detail?{month:'short',day:'numeric'}:{})});
  let markup=`<defs>
    <linearGradient id="fill" x1="0" x2="0" y1="0" y2="1">
     <stop stop-color="#399cff" stop-opacity=".26"/><stop offset="1" stop-color="#3186ff" stop-opacity=".008"/>
    </linearGradient></defs>`;
  for(let tick=bottom;tick<=max;tick+=step){
    markup+=`<path d="M2 ${y(tick)}H${right}" stroke="#dbe0eb" stroke-dasharray="3 4"/>
      <text x="${w-1}" y="${y(tick)+4}" text-anchor="end" font-size="11" fill="#656b7e">${tick}%</text>`;
  }
  const ticks=w<420?4:6;
  for(let i=0;i<ticks;i++){
    const t=start+(end-start)*i/(ticks-1);
    markup+=`<text x="${x(t)}" y="${h-3}" fill="#656b7e" text-anchor="${i===0?'start':i===ticks-1?'end':'middle'}" font-size="11">${clock(t)}</text>`;
  }
  const line=data.map(([t,p])=>x(t).toFixed(1)+' '+y(p).toFixed(1)).join('L');
  markup+=`<path d="M${line}V${baseline}H2Z" fill="url(#fill)"/>`;
  if(estimate!=null) markup+=`<path d="M2 ${y(estimate)}H${right}" stroke="#7942de" stroke-width="1.7" stroke-dasharray="6 5"/>
   <circle cx="${right}" cy="${y(estimate)}" r="3.6" fill="#6d36df"/>`;
  markup+=`<path d="M${line}" stroke="#116edc" stroke-width="2.1" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="${right}" cy="${y(data.at(-1)[1])}" r="8" fill="#54aeff35"/>
  <circle cx="${right}" cy="${y(data.at(-1)[1])}" r="4" fill="#116edc" stroke="#fff" stroke-width="1.2"/>
  <g id="cursor" opacity="0"><path d="M0 8V${baseline}" stroke="#888ba1" stroke-dasharray="3 3"/><circle r="4" fill="#116edc" stroke="#e2eeff"/></g>`;
  svg.innerHTML=markup;
  svg.onpointermove = event => {
    const px=event.clientX-svg.getBoundingClientRect().left;
    const [time,val]=data.reduce((a,b)=>Math.abs(x(a[0])-px)<Math.abs(x(b[0])-px)?a:b);
    const cursor = $('#cursor');
    cursor.setAttribute('opacity',1);
    cursor.setAttribute('transform',`translate(${x(time)} 0)`);
    cursor.querySelector('circle').setAttribute('cy',y(val));
    tip.innerHTML=`${clock(time,true)}<b>YES ${pct(val)}</b>`;
    tip.hidden=false;
    tip.style.left=Math.max(0,Math.min(w-tip.offsetWidth,x(time)+14))+'px';
    tip.style.top=Math.max(0,y(val)-70)+'px';
  };
  svg.onpointerleave = ()=>{tip.hidden=true;$('#cursor')?.setAttribute('opacity',0)};
}

export function network(agents, messages, running) {
  const w=$('#map').clientWidth,h=$('#map').clientHeight;
  const positions=agents.map((_,i)=>{
    const theta = (i/agents.length-1/3)*Math.PI*2;
    return [w*(.5+.373*Math.cos(theta)),h*.45+(h*.5-44)*Math.sin(theta)];
  });
  const board = new Set(messages.filter(m=>m.board).map(m=>m.sender));
  const nodes=[], links=[];
  const lines=new Set();
  function connect(i, j, sent) {
    const [x,y]=positions[i], [u,v]=j==null?[w/2,h*.49]:positions[j];
    const c=tint(agents[i].id);
    const d=`M${x} ${y}Q ${(x+u)/2+(v-y)*.15} ${(y+v)/2-(u-x)*.15} ${u} ${v}`;
    links.push(`<path stroke="${j==null?'#6d3cda':c}" stroke-opacity="${sent?j==null?.64:.29:.25}" stroke-width="${j==null?1.3:1}" ${sent?'':'stroke-dasharray="4 5"'} d="${d}" fill="none"/>`);
    if(sent && !reduced){
      links.push(`<circle r="${j==null?2:1.6}" fill="${c}"><animateMotion dur="${2.1+i*.21}s" begin="-${i*.7}s" repeatCount="indefinite" path="${d}"/></circle>`);
    }
  }
  agents.forEach((a,i)=>{
    const [x,y]=positions[i];
    const val = a.final || a.initial;
    const busy=running&&a.status!=='complete'&&a.status!=='waiting';
    nodes.push(`<button class="node ${busy?'busy':''}" style="left:${x}px;top:${y}px;--tint:${tint(a.id)}" data-agent="${i}">
      <i>${icon(a.id)}</i><span>${a.name}<b>${val?pct(val.probability):busy?'•••':'—'}</b></span></button>`);
    connect(i,null,board.has(a.id));
    for(const msg of messages.filter(m=>!m.board&&m.sender===a.id)){
      for(const id of msg.recipient_ids) {
        const j=agents.findIndex(other=>other.id===id), key=[i,j].sort().join('/');
        if(j>=0&&!lines.has(key)){ lines.add(key); connect(i,j,true); }
      }
    }
  });
  $('#nodes').innerHTML=nodes.join('');
  $('#edges').innerHTML=links.join('');
}

// Project a slowly rotating sphere of small points. Message edges and percentages
// come from the run log, the central shape only represents the shared board.
export function globe(){
  const canvas=$('#orb'), g=canvas.getContext('2d'), size=360;
  canvas.width=canvas.height=size;
  const points = Array.from({length:1420},(_,i)=>{
    const y=1-(i+.5)*2/1420, r=Math.sqrt(1-y*y);
    return [Math.cos(2.399963*i)*r,y,Math.sin(2.399963*i)*r];
  });
  const layers=['#c4afff','#b599fc','#9978fc','#8754f2','#7334ec','#6830d3'];
  let last=-100;
  function frame(t){
    if(!reduced) requestAnimationFrame(frame);
    if(t-last<62 || document.hidden) return;
    last=t;
    g.clearRect(0,0,size,size);
    const a=t/7400,c=Math.cos(a),s=Math.sin(a);
    for(const [x,y,z] of points){
      const u=x*c-z*s,d=x*s+z*c;
      const k = 118+Math.sin(y*10+u*4+t/1800)*6;
      const px=180+(u*.90-y*.436)*k,py=180+(y*.90+u*.436)*k;
      const strength = (d+1)*.5;
      g.fillStyle = layers[Math.floor(strength*5.99)];
      g.globalAlpha=.16+.83*strength;
      g.beginPath();g.arc(px,py,1.3+strength*1.8,0,Math.PI*2);g.fill();
    }
  }
  frame(0);
}
