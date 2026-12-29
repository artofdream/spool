import {icon} from './icons.js';
import {chart,network,globe,pct,tint} from './visuals.js';

const $ = q=>document.querySelector(q);
const esc = v => String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;', "'":'&#39;'}[c]));
const date = d=>new Date(d).toLocaleDateString('en-US',{month:'short',day:'numeric',year:'numeric'});
const time = d=>new Date(d).toLocaleTimeString('en-US',{hour:'2-digit',minute:'2-digit',second:'2-digit',hourCycle:'h23'});
const title = q=>q.replace('hit (HIGH)','reach').replace('hit (LOW)','dip to');
const dialog = $('#dialog'), content = $('#content');
const nameById = id => esc(agents().find(a=>a.id===id)?.name||id);
const badge = id=>`<i class="badge" style="--tint:${tint(id)}">${icon(id)}</i>`;
const phases={snapshot:'Reading prices',forecast:'Forecasting',exchange:'Sharing signals',review:'Reviewing',failed:'Run failed',complete:'Run complete'};
const hours = [[1,'1H'],[6,'6H'],[24,'1D'],[168,'1W']];
let app, market, run, quote, catalog, poll, toastTimer, starting=false;
let history=[],range=24,tab='Agents',filter='All',chartError='',quoteError='';
let generation=0;
const agents=()=>run?.agents || app?.agents || [];
const messages=()=>run?.events.filter(e=>e.tool==='send_message')||[];
const running=()=>!!run && !run.ended;
const marketPath=suffix=>`/api/markets/${market.id}/${suffix}`;

document.querySelectorAll('[data-icon]').forEach(i=>i.outerHTML=icon(i.dataset.icon));
function toast(text) {
  const node=$('#toast');node.hidden=false;node.textContent=text;
  clearTimeout(toastTimer);toastTimer=setTimeout(()=>node.hidden=true,5500);
}
async function api(url, body) {
  const r = await fetch(url,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
  const data=await r.json().catch(()=>null);
  if(!r.ok||data==null) throw Error(data?.error||'Unable to fetch data. Try again.');
  return data;
}
function toggleExpanded() {
  const open=$('#network').classList.toggle('expanded');
  $('#expand').innerHTML=icon(open?'compress':'expand');
  $('#expand').title=open?'Collapse network':'Expand network';
  $('#expand').setAttribute('aria-label',$('#expand').title);
}
function modal(label, html) {
  if($('#network').classList.contains('expanded')) toggleExpanded();
  $('.dialog-head h2').textContent=label;
  content.innerHTML=html;
  content.scrollTop=0;
  if(!dialog.open) dialog.showModal();
}
function renderHeader(){
  if(!market) return;
  $('#symbol').className=market.ticker==='NVDA'?'nvidia':'';
  $('#symbol').textContent=market.ticker==='NVDA'?'':market.ticker;
  $('#question').textContent=title(market.question);
  $('#meta').innerHTML=`<a target="_blank" rel="noopener" href="${esc(market.url)}">${icon('poly','poly')}Polymarket ${icon('link')}</a>
    <span>${icon('calendar')}Ends ${date(market.end)}</span>
    <button data-action="rules">${icon('file')}Rules</button>`;
  document.title=`${market.ticker} · Spool`;
}
function plot() { chart(history, quote,run?.consensus,range,chartError); }
function renderPrice() {
  const yes = quote ? quote.yes*100 : null;
  const final = run?.consensus;
  $('#quote').textContent=pct(yes);
  $('#consensus').textContent=pct(final);
  const diff=Number((final-yes).toFixed(1));
  $('#diff').innerHTML=final==null || yes==null?'—':`${diff>0?'+':''}${diff} <small>pp</small>`;
  $('#live').classList.toggle('on',!!quote);
  $('#live span:last-child').textContent=quote?'Polymarket live':quoteError?'Quote offline':'Connecting';
  $('#live').title=quote?`Order book at ${time(quote.as_of)} · refreshed every 10 seconds`:quoteError;
  const warn = run?.error || quoteError;
  $('#notice').textContent=warn||'';
  $('#notice').hidden=!warn;
  $('#start').disabled=!quote||starting||running();
  $('#start').innerHTML=running()||starting ? icon('spin','spin')+'Running…':icon('play')+'Run swarm';
  $('#change').disabled=starting;
  plot();
}
function renderNetwork() {
  const list=agents(), log=messages();
  const done=run?.phase==='complete';
  $('#phase').className=done?'done':running()?'busy':'';
  $('#phase').innerHTML=run? (done?icon('check'):running()?icon('spin','spin'):'')+phases[run.phase]:'Ready';
  network(list,log,running());
  const rounds=run?Number(list.every(a=>a.initial))+Number(done):0;
  $('#stats').innerHTML=`<span>${icon('agents')}<strong>${list.length}</strong> agents</span><em></em><span>${icon('messages')}<strong>${log.length}</strong> messages</span><em></em><span>${icon('rounds')}<strong>${rounds}</strong> round${rounds===1?'':'s'}</span>`;
}
function render() {
  renderPrice();renderNetwork();renderTable();
  $('#model').innerHTML=icon('model')+esc((run?.model||app.model).split('/').at(-1));
  $('#timestamp').textContent=run?`${run.ended?'Finished':'Started'} ${date(run.ended||run.started)} · ${time(run.ended||run.started)}`:'';
}
async function updateQuote() {
  if(!market)return;
  const n=generation;
  try {
    const q=await api(marketPath('quote'));
    if(n!==generation)return;
    quote=q; quoteError='';
  } catch(err){ if(n!==generation)return;quote=null;quoteError=err.message; }
  renderPrice();
  if(tab==='Market data'&&!run)renderTable();
}
async function prices(h=range) {
  if(!market)return;
  const n=generation;
  if(h!==range) {history=[];chartError='';plot()}
  range=h;
  $('#ranges').innerHTML=hours.map(([v,label])=>`<button data-range="${v}" aria-pressed="${v===range}" class="${v===range?'selected':''}">${label}</button>`).join('');
  try{
    const values=await api(marketPath('history?hours='+h));
    if(n!==generation||h!==range)return;
    history=values;
    chartError=history.length?'':'No prices in this time range.';
  }catch(e){if(n!==generation||h!==range)return;history=[];chartError=e.message}
  plot();
}
function follow(){
  clearTimeout(poll);
  if(!running())return;
  poll=setTimeout(async()=>{
    const id=run.id;
    try{
      const result=await api('/api/runs/'+id);
      if(run?.id!==id)return;
      run=result;render();
    }catch(e){toast(e.message)}
    if(run?.id===id)follow();
  },1800);
}
async function select(m,r=null) {
  dialog.close();
  generation++;market=m;run=r;quote=null;history=[];tab='Agents';filter='All';
  quoteError='';chartError='';
  renderHeader();render();follow();
  await Promise.all([prices(24),updateQuote()]);
}
async function start(){
  if(!market||running()||starting||!quote)return;
  starting=true;
  const n=generation;
  renderPrice();
  try{
    const result=await api('/api/runs',{market_id:market.id});
    if(n!==generation)return;
    run=result;tab='Agents';filter='All';render();follow();
  }catch(e){toast(e.message)}
  finally{starting=false;renderPrice()}
}
function renderTable(){
  const tabs=[['Agents',agents().length],['Messages',messages().length],['Market data'],['Tool log']];
  $('#tabs').innerHTML=tabs.map(([t,n])=>`<button class="${t===tab?'active':''}" aria-pressed="${t===tab}" data-tab="${t}">${t}${n!=null?`<small>${n}</small>`:''}</button>`).join('');
  const box=$('#report');
  if(tab==='Agents'){
    box.innerHTML=`<div class="row labels"><span>Agent</span><span>Initial</span><span>Final</span><span>Market observation</span></div>`+
      agents().map((a,i)=>{
        const first=a.initial?.probability, last=a.final?.probability;
        const diff=last-first;
        const reason = a.signal || (run?'Reading market data…':'Ready for a forecast');
        return `<button class="row" data-agent="${i}">
          <span>${badge(a.id)}${esc(a.name)}</span>
          <span class="initial">${pct(first)}</span>
          <span class="result">${pct(last)} ${diff?`<small class="${diff>0?'up':'down'}">${diff>0?'↑':'↓'}${Math.abs(diff)}</small>`:''}</span>
          <span class="reason">${esc(reason)}</span>${icon('next')}</button>`;
      }).join('');
  }
  if(tab==='Messages'){
    const log=messages().filter(m=>filter==='All'||(filter==='Board'?m.board:!m.board));
    box.innerHTML=`<div class="filters">${['All','Board','Direct'].map(x=>`<button data-filter="${x}" class="${filter===x?'on':''}">${x}</button>`).join('')}</div>`+
      (filter==='Board' && log.length ? boardPosts(log) : log.map(message).join('')||blank('Shared forecasts and private messages will appear here.'));
  }
  if(tab==='Market data'){
    const q=run?.quote||quote;
    box.innerHTML=(q?`<div class="entry"><div><h3>${run?.quote?'Forecast snapshot':'Live YES quote'} · ${date(q.as_of)} · ${time(q.as_of)}</h3>
      <p>Bid ${pct(q.bid*100)} &nbsp; · &nbsp; Ask ${pct(q.ask*100)} &nbsp; · &nbsp; Midpoint ${pct(q.yes*100)} &nbsp; · &nbsp; No ${pct(q.no*100)}</p></div></div>`:'')+
      agents().filter(a=>a.signal).map(a=>`<div class="entry">${badge(a.id)}<div><h3>${esc(a.name)}</h3><p>${esc(a.signal)}</p></div></div>`).join('')+
      `<a class="entry" href="${esc(market.url)}" target="_blank" rel="noopener"><div>View contract on Polymarket</div>${icon('link')}</a>`;
  }
  if(tab==='Tool log'){
    box.innerHTML=run?.events.slice().reverse().map(e=>{
      const detail={
        get_market_price:`YES midpoint ${pct((e.quote?.yes||0)*100)}`,
        get_order_book:`${e.count} levels`,
        get_price_history:`${e.count} price samples`,
        send_message:e.board?'Posted to research':`Sent to ${e.recipient_ids?.map(nameById).join(', ')}`,
        read_inbox:`${e.count} direct messages`,
        read_message_boards:`${e.count} board posts`
      }[e.tool];
      return `<div class="entry">${badge(e.agent)}<div><h3>${nameById(e.agent)} <small>· ${esc(e.tool)}</small></h3><p>${detail}</p></div><time>${time(e.at)}</time></div>`;
    }).join('')||blank('Run the swarm to inspect tool calls.');
  }
}
function blank(text){ return `<div class="blank">${esc(text)}</div>`; }
function boardPosts(log) {
  return `<table class="posts" aria-label="Message boards">
    <thead><tr><th>Board</th><th>Agent ID</th><th>Message</th></tr></thead>
    <tbody>${log.map(m=>{
      const index=agents().findIndex(a=>a.id===m.sender);
      const sender=index===-1 ? esc(m.sender) :
        `<button data-agent="${index}" aria-label="Inspect agent ${esc(m.sender)}">${esc(m.sender)}</button>`;
      return `<tr class="entry"><td>#${esc(m.board)}</td><td>${sender}</td>
        <td>${esc(m.message)}<time>${time(m.at)}</time></td></tr>`;
    }).join('')}</tbody>
  </table>`;
}
function message(m) {
  return `<div class="entry">${badge(m.sender)}<div><h3>${nameById(m.sender)} <small>→ ${m.board?'#'+esc(m.board):m.recipient_ids.map(nameById).join(', ')}</small></h3>
    <p>${esc(m.message)}</p></div><time>${time(m.at)}</time></div>`;
}
function agentInfo(i){
  const a=agents()[i];
  const inbox=messages().filter(m=>m.recipient_ids.includes(a.id));
  modal(a.name,`<div class="article">
    <h3>Market observation</h3><p>${esc(a.signal||'Run the swarm to collect market observations.')}</p>
    ${[a.initial,a.final].map((f,j)=>f?`<h3>${j?'After discussion':'Independent forecast'} · <span class="accent">${pct(f.probability)} Yes</span></h3><p>${esc(f.reason)}</p>`:'').join('')}
    <p class="sub">Model explanations are unverified. Only Polymarket data was available.</p><h3>Inbox · ${inbox.length}</h3>${inbox.map(message).join('')||'<p>No direct messages yet.</p>'}</div>`);
}
async function markets(){
  modal('Change market',`<div class="searchbox"><input id="find" type="search" autocomplete="off" aria-label="Filter markets" placeholder="Filter by ticker, question or Polymarket link"><p id="match">Loading active stock markets…</p></div><div id="choices"></div>`);
  const input=$('#find');input.focus();
  try{catalog=await api('/api/markets')}catch(e){if($('#match'))$('#match').textContent=e.message;return}
  if(!input.isConnected)return;
  input.oninput=()=>{
    const q=input.value.trim().toLowerCase().split('?')[0];
    const matches=catalog.filter(m=>[m.id,m.company,m.question,title(m.question),m.url,m.ticker].join(' ').toLowerCase().includes(q));
    $('#match').textContent=`${matches.length} stock contracts · Indicative Yes midpoints`;
    $('#choices').innerHTML=matches.map(m=>`<button class="entry" data-market="${m.id}"><span class="symbol ${m.ticker==='NVDA'?'nvidia':''}">${m.ticker==='NVDA'?'':esc(m.ticker)}</span><div>
       <h3>${esc(title(m.question))}</h3><small>${esc(m.ticker)} · Ends ${date(m.end)}</small></div><strong>${pct(m.approx*100)}</strong></button>`).join('')||blank('No matching contracts in the current stock selection.');
    content.scrollTop=0;
  };
  input.oninput();
}
async function historyModal(){
  const list=await api('/api/runs');
  modal('Run history',list.map(item=>`<button class="entry" data-run="${item.id}"><div><h3>${esc(title(item.question))}</h3>
   <small>${date(item.started)} · ${time(item.started)} · ${phases[item.phase]} ${item.quote?'· Market '+pct(item.quote.yes*100):''}</small></div>
   <strong>${pct(item.consensus)}</strong>${icon('next')}</button>`).join('')||blank('Completed forecasts will appear here.'));
}
async function rules(){
  const m=market.rules?market:await api(marketPath('details'));
  modal('Resolution rules',`<div class="article"><h3>${esc(m.question)}</h3><p>${esc(m.rules)}</p><br><a href="${esc(m.url)}" target="_blank" rel="noopener">Polymarket ${icon('link')}</a></div>`);
}
function guide(){
  modal('How Spool works',`<div class="article"><h3>One contract, one snapshot</h3>
   <p>Pick a binary stock question. All agents see the same Polymarket YES order book and price history. They have no web access, stock feed or trading tools.</p>
   <h3>Two rounds</h3><p>Each ${esc(app.model.split('/').at(-1))} agent makes a forecast using its own observation. Spool posts that estimate to a shared board and sends the observation privately to two neighbors. Each agent reads both channels before revising its probability.</p>
   <h3>Reading the chart</h3><p>Blue tracks historical YES prices and the current best bid/ask midpoint. The dashed purple line is a reference for the latest selected swarm estimate. It is the mean of the final votes. The difference is measured in percentage points against the live midpoint.</p>
   <h3>Checking a forecast</h3><p>Select an agent to see its observation, estimates and inbox. Market data shows the original quote. These are experimental model opinions based on a shared signal and may be wrong.</p>
   <h3>Runtime</h3><p>${esc(app.model)} · ${esc(app.runtime)} · Read-only</p></div>`);
}
async function boot(){
  try{
    app=await api('/api/overview');
    if(app.run && (new Date(app.run.market.end)>new Date() || !app.run.ended)){
      await select(app.run.market,app.run);
    }else{
      catalog=await api('/api/markets');
      await select(catalog[0]);
    }
  }catch(e){$('#notice').hidden=false;$('#notice').innerHTML=esc(e.message)+' <button data-action="home">Retry</button>';}
}
document.addEventListener('click',async event=>{
  const b=event.target.closest('button');
  if(!b)return;
  const data=b.dataset;
  try {
    if(data.action) await ({home:boot,run:start,history:historyModal,markets,guide,probability:guide,
      close:()=>dialog.close(),rules,expand:toggleExpanded})[data.action]();
    if(data.agent!=null)agentInfo(Number(data.agent));
    if(data.range)await prices(Number(data.range));
    if(data.tab){tab=data.tab;renderTable()}
    if(data.filter){filter=data.filter;renderTable()}
    if(data.market)await select(catalog.find(m=>m.id===data.market));
    if(data.run){const r=await api('/api/runs/'+data.run);await select(r.market,r)}
  }catch(e){toast(e.message)}
});
dialog.addEventListener('click',e=>{if(e.target===dialog)dialog.close()});
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&$('#network').classList.contains('expanded'))toggleExpanded()});
const resize=new ResizeObserver(()=>{ if(market){plot();renderNetwork()} });
resize.observe($('#map'));resize.observe($('#plot'));
setInterval(()=>{if(!document.hidden)updateQuote()},10000);
setInterval(()=>{if(!document.hidden)prices()},60000);
document.addEventListener('visibilitychange',()=>{if(!document.hidden)updateQuote()});
globe();
boot();
