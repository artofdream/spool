// Decorative topology sketch. The population control gives the exact run size.
export function drawMesh(canvas) {
  const ctx = canvas.getContext('2d');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let mode = 'peer_to_peer', previous = 0;
  const paint = timestamp => {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h || document.hidden) return;
    const recursive = mode === 'recursive', committee = mode === 'committee';
    const tree = mode === 'hierarchical' || recursive || committee, debate = mode === 'debate';
    const t = reduced.matches ? 0 : timestamp * .00035;
    const scale = Math.min(devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(w * scale) || canvas.height !== Math.round(h * scale)) {
      canvas.width = Math.round(w * scale);
      canvas.height = Math.round(h * scale);
    }
    ctx.setTransform(scale,0,0,scale,0,0);
    ctx.clearRect(0,0,w,h);
    const point = (u,v) => {
      const a = (u-.5)*11, b = v*3.2;
      const y = .5 + (.13*Math.sin(a-b+t)+.145*Math.sin(1.62*a+b-t*.8)+.105*Math.cos(.73*a-b*2+t*.6)+.14*v);
      return [u*w, h*(tree ? .5+(y-.5)*.78 : y)];
    };
    const circle = ([x,y], r, color) => {
      ctx.beginPath(); ctx.arc(x,y,r,0,Math.PI*2); ctx.fillStyle = color; ctx.fill();
    };
    const layers = w < 480 ? 24 : 32;
    const cols = Math.max(86,Math.round(w/5.25));
    const fade = x => Math.pow(Math.sin(x*Math.PI),1.8);
    for (let row=0;row<layers;row++) {
      const v = row/(layers-1)-.5;
      const color = debate ? (v<0 ? '#207afa' : '#793df1') : v<-.18 ? '#207afa' : v>.25 ? '#a151ff' : '#6725dc';
      ctx.beginPath();
      for (let i=0;i<=cols;i++) {
        const u = (i+.2*Math.sin(row*.65))/cols;
        const [x,y] = point(u,v);
        ctx.globalAlpha = Math.max(0,fade(Math.max(0,Math.min(1,u))))*(tree || debate ? .20 : .58);
        ctx.fillStyle = color;
        const r = (1.05+.85*Math.pow(Math.cos(v*6+u*9+t),4))*(w<480?.77:1);
        ctx.fillRect(x-r/2,y-r/2,r,r);
      }
    }
    const nodes = [];
    if (debate) {
      for (let i=0;i<7;i++) {
        const a = i / 6 * Math.PI;
        const x = (.265 + .108 * Math.sin(a)) * w, y = (.5 - .365 * Math.cos(a)) * h;
        nodes.push([x,y],[w-x,y]);
      }
    } else if (committee) {
      nodes.push([.5*w,.19*h]);
      for (const x of [.26,.5,.74]) nodes.push([x*w,.47*h]);
      for (const x of [.26,.5,.74]) {
        for (const dx of [-.072,0,.072]) nodes.push([(x+dx)*w,.82*h]);
      }
    } else if (recursive) {
      // The two branches can stop at different depths.
      for (const [x,y] of [[.5,.19],[.33,.41],[.67,.41],[.22,.65],[.44,.65],[.72,.65],[.385,.89],[.495,.89]]) {
        nodes.push([x*w,y*h]);
      }
    } else if (tree) {
      nodes.push([.5*w,.14*h]);
      for (const x of [.32,.68]) nodes.push([x*w,.46*h]);
      for (const x of [.185,.275,.365,.455,.545,.635,.725,.815]) nodes.push([x*w,.81*h]);
    } else {
      for (let i=0;i<23;i++) nodes.push(point(.125+i*.034, .43*Math.sin(i*7.63)));
    }
    ctx.lineWidth=tree?1.5:1;
    function link(a,b,i) {
      const color = (debate ? i%2===0 : i%3===0) ? '#238aff' : '#7137ef';
      ctx.globalAlpha = tree ? .57 : .26;
      ctx.strokeStyle = color;
      ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
      const k = (t*1.6+i*.39)%1;
      ctx.globalAlpha = .95;
      circle([a[0]+k*(b[0]-a[0]),a[1]+k*(b[1]-a[1])], tree||debate?2.45:1.6,color);
    }
    nodes.forEach((b,i)=>{
      if (debate) {
        if (i%2) return;
        if (i%4) link(nodes[i+1],b,i+1);
        else link(b,nodes[i+1],i);
        return;
      }
      if (!i) return;
      if (committee) {
        link(b,nodes[Math.floor((i-1)/3)],i);
        return;
      }
      if (recursive) {
        const parent = nodes[[0,0,0,1,1,2,4,4][i]];
        if (Math.sin(t*1.6) >= 0) link(parent,b,i);
        else link(b,parent,i);
        return;
      }
      link(nodes[tree ? (i<3 ? 0 : i<7 ? 1 : 2) : i-1],b,i);
      if (!tree && i>2 && i%2) link(nodes[i-3],b,i+1);
    });
    nodes.forEach((node,i) => {
      const senior = i < (committee ? 4 : 3) || (recursive && i===4);
      const r = debate ? 4.3 : tree ? (i===0?8:senior?6:4) : (i%3===0?3.8:2.7);
      const color = tree ? (senior?'#7036ec':'#2287ef') : (i%(debate?2:3)===0?'#317dff':'#7237f2');
      ctx.globalAlpha = tree||debate?1:fade(node[0]/w);
      circle(node,r*2.9,color+'19');
      circle(node,r+1.5,'white');
      circle(node,r,color);
    });
    ctx.globalAlpha = 1;
  };
  function tick(t) {
    if (t-previous>45) {paint(t);previous=t;}
    if (!reduced.matches) requestAnimationFrame(tick);
  }
  new ResizeObserver(()=>paint(performance.now())).observe(canvas);
  reduced.addEventListener('change',()=>{if (!reduced.matches) requestAnimationFrame(tick);});
  requestAnimationFrame(tick);
  return protocol => {mode = protocol; paint(performance.now());};
}
