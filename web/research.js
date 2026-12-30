import {icon} from './icons.js';
import {drawMesh} from './swarm.js';

document.querySelectorAll('[data-icon]').forEach(node => {node.innerHTML = icon(node.dataset.icon);});
const $ = id => document.getElementById(id);
const num = n => n.toLocaleString('en-US');
const pct = n => Number(n.toFixed(2)) + '%';
const text = (id, value) => { $(id).textContent = value; };
const show = (id, visible) => { $(id).hidden = !visible; };
const stages = {
  loading: ['Loading the models', 'Starting local inference for the selected roles.'],
  delegate: ['Planning the research', 'The orchestrator receives the question privately and briefs the managers.'],
  assign: ['Delegating to teams', 'Each manager turns the brief into a research assignment.'],
  investigate: ['Checking market evidence', 'Workers examine the contract, price levels and recent history.'],
  aggregate: ['Reconciling reports', 'Managers verify every worker report and summarize the evidence for the orchestrator.'],
  decide: ['Making the final call', 'The orchestrator weighs the managers’ findings and answers your question.'],
  snapshot: ['Checking the contract', 'Getting a fresh Polymarket quote, order book and price history.'],
  initial: ['Researching the market', 'Agents read the shared request, list friends, choose a market tool and form an initial estimate.'],
  broadcast: ['Sharing research', 'Each agent posts to a board and sends a copy to a friend on another board.'],
  questions: ['Asking follow-up questions', 'Agents read their boards and message the author of a post they selected.'],
  answers: ['Replying to peers', 'Authors check their inboxes and respond using their own evidence.'],
  review: ['Publishing final answers', 'Each agent reads its reply and posts one final_answer. Spool checks every sender before counting the votes.'],
};
let current, renderer, example, timer, searchTimer, offset = 0, sequence = 0;

async function api(path = '', body) {
  const response = await fetch('/api/research' + path, body === undefined ? {} : {
    method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
  });
  if (!response.headers.get('content-type')?.startsWith('application/json')) {
    throw new Error('Research service unavailable. Refresh this page to reconnect.');
  }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'The request failed.');
  return data;
}

function error(e) {
  text('error', e?.message || '');
  show('error', Boolean(e));
}

function draw(stats, midpoint) {
  text('verified', '✓ ' + num(stats.count) + ' verified');
  text('mean', pct(stats.mean));
  text('median', pct(stats.median));
  text('mid', pct(midpoint * 100));
  const gap = stats.mean - midpoint * 100;
  text('delta', (gap > 0 ? '+' : '') + Number(gap.toFixed(2)) + ' pp');
  const histogram = stats.histogram;
  const bins = Array.from({length: 20}, (_, i) => {
    const start = i * 5, end = i === 19 ? 100 : start + 4;
    return {start, end, n: histogram.slice(start, end + 1).reduce((a,b) => a+b, 0)};
  });
  const max = Math.max(...bins.map(b => b.n));
  const peak = bins.find(b => b.n === max);
  const label = b => b.start + '–' + b.end + '% YES · ' + num(b.n) + ' agents';
  const reset = () => text('tip', 'Most common range · ' + label(peak));
  reset();
  $('bars').replaceChildren(...bins.map(b => {
    const btn = document.createElement('button'), bar = document.createElement('i');
    btn.setAttribute('aria-label', label(b));
    bar.style.height = b.n ? Math.max(1, 100 * b.n / max) + '%' : '0';
    btn.append(bar);
    btn.onfocus = btn.onpointerenter = btn.onclick = () => text('tip', label(b));
    btn.onblur = btn.onpointerleave = reset;
    return btn;
  }));
  $('split').replaceChildren(...[
    [stats.below, 'below 50%'], [stats.even, 'at 50%'], [stats.above, 'above 50%']
  ].map(([n, label]) => {
    const el = document.createElement('span'), strong = document.createElement('strong');
    strong.textContent = num(n);
    el.append(strong, label);
    return el;
  }));
}

async function search(start = 0) {
  const id = ++sequence;
  const params = new URLSearchParams({q: $('find').value, type: $('type').value, offset: start});
  try {
    const data = await api('/' + current.id + '/posts?' + params);
    if (id !== sequence) return;
    offset = start;
    $('posts').replaceChildren(...data.posts.map(p => {
      const tr = document.createElement('tr');
      for (const value of [p.sender, p.board, p.message_type]) tr.insertCell().textContent = value;
      const cell = tr.insertCell();
      if (p.message_type === 'final_answer') {
        const answer = JSON.parse(p.message), b = document.createElement('b');
        b.textContent = answer.p + '% YES';
        cell.append(b, answer.text);
      } else if (current.protocol === 'hierarchical') {
        const report = JSON.parse(p.message);
        cell.textContent = report.p + '% YES · ' + report.text;
      } else cell.textContent = p.message;
      return tr;
    }));
    const end = offset + data.posts.length;
    text('matches', data.total ? num(offset + 1) + '–' + num(end) + ' of ' + num(data.total) : 'No matching posts');
    $('prev').disabled = !offset;
    $('next').disabled = end >= data.total;
  } catch (e) { if (id === sequence) error(e); }
}

const labels = {peer_to_peer:'Peer-to-peer', hierarchical:'Hierarchical'};
const sequences = {
  peer_to_peer: ['snapshot','initial','broadcast','questions','answers','review'],
  hierarchical: ['snapshot','delegate','assign','investigate','aggregate','decide'],
};
let options, protocol, market, pending = false;
const sizes = {};
const mesh = drawMesh($('mesh'));
const modelName = name => name.split('/').pop();

function selectProtocol(name) {
  if (!options) return;
  if (protocol && protocol !== name && following) clearFollowup();
  protocol = name;
  for (const id of Object.keys(labels)) $(id).setAttribute('aria-pressed', id === name);
  const tree = name === 'hierarchical', cfg = options[name], count = sizes[name];
  text('count', num(count) + (tree ? ' workers' : ' agents'));
  text('route', cfg.unavailable || (tree
    ? 'Message the ' + modelName(cfg.models.orchestrator) + ' orchestrator. It delegates to ' + cfg.managers + (cfg.managers === 1 ? ' manager.' : ' managers.')
    : 'Broadcast your question to all ' + num(count) + ' agents.'));
  $('send').disabled = pending || Boolean(cfg.unavailable);
  mesh(tree);
}

function selectMarket(item) {
  if (market && market.link !== item.link && following) clearFollowup();
  market = item;
  $('link').value = item.link;
  const ticker = item.ticker || (item.link === example.link ? 'NVDA' : 'Market');
  text('ticker', ticker);
  if (ticker === 'NVDA') {
    const nvidia = new Image();
    nvidia.src = '/assets/nvidia.svg';
    nvidia.alt = '';
    $('ticker').prepend(nvidia);
  }
  text('marketName', item.question || item.link);
  $('market').title = item.question || item.link;
}

function context(open) {
  show('notes', open);
  $('extra').setAttribute('aria-expanded', String(open));
  text('contextLabel', open ? 'Hide context' : $('notes').value ? 'Edit context' : 'Add context');
}

let following = false;
function clearFollowup() {
  following = false;
  $('notes').value = '';
  $('question').placeholder = 'Ask a question about this market…';
  context(false);
}

function rememberTurn() {
  const turn = document.createElement('article');
  const answer = document.createElement('p'), question = document.createElement('strong');
  question.textContent = current.question;
  answer.textContent = $('answer').textContent;
  turn.append(question, answer);
  $('thread').append(turn);
  show('thread', true);
}

$('followup').onclick = () => {
  if (pending || !current) return;
  selectProtocol(current.protocol);
  selectMarket({link:current.link, question:current.contract});
  if (!following && !$('notes').value.trim()) {
    $('notes').value = ('Previous question: ' + current.question + '\nPrevious answer: ' + $('answer').textContent).slice(0, 550);
  }
  following = true;
  $('question').placeholder = 'Ask a follow-up about this answer…';
  context(true);
  $('question').focus();
  $('compose').scrollIntoView({block:'center'});
};

function busy(value) {
  pending = value;
  for (const id of ['history','new','market','extra','population','question','notes','followup',...Object.keys(labels)])
    $(id).disabled = value;
  $('send').disabled = value || Boolean(options?.[protocol]?.unavailable);
}

function startChat() {
  if (!options || pending) return;
  clearTimeout(timer);
  sequence++;
  current = null;
  following = false;
  $('thread').replaceChildren();
  show('thread',false);
  error();
  show('intro', true);
  show('compose', true);
  show('reply', false);
  show('suggestions', true);
  $('question').value = $('notes').value = '';
  $('question').placeholder = 'Ask a question about this market…';
  context(false);
  selectMarket(example);
  selectProtocol(protocol);
  window.scrollTo(0,0);
}

function display(run) {
  clearTimeout(timer);
  const changed = current?.id !== run.id;
  current = run;
  const done = run.stage === 'complete', failed = run.stage === 'failed';
  const tree = run.protocol === 'hierarchical';
  if (changed) {
    sequence++;
    error();
    const cfg = options[run.protocol], n = run.workers || run.agents;
    if (n >= cfg.min && n <= cfg.max) sizes[run.protocol] = n;
    selectMarket({question:run.contract,link:run.link});
    selectProtocol(run.protocol);
    $('question').value = $('notes').value = '';
    $('question').placeholder = 'Ask another question about this market…';
    context(false);
    $('breakdown').open = false;
    if ($('thread').hidden) window.scrollTo(0,0);
    else $('reply').scrollIntoView({block:'start'});
  }
  busy(!done && !failed);
  show('compose', done || failed);
  show('suggestions', false);
  show('intro', false);
  show('reply', true);
  show('activity', !done && !failed);
  show('answer', done);
  show('result', done);
  text('label', (tree ? 'Orchestrator' : 'Peer-to-peer') + ' · ' + modelName(run.model) + ' · ' + num(run.agents) + ' agents');
  text('asked', run.question);
  text('context', run.notes);
  text('contract', (run.contract === run.question ? 'Polymarket' : run.contract) + ' ↗');
  $('contract').href = run.link;
  text('when', run.as_of ? 'Snapshot · ' + new Date(run.as_of).toLocaleString() : '');
  if (failed) {
    $('question').value = run.question;
    $('notes').value = run.notes;
    context(Boolean(run.notes));
    error(new Error(run.error));
    return;
  }
  if (!done) {
    const phases = sequences[run.protocol];
    const [label,hint] = stages[run.stage];
    text('phase', label);
    text('explain', hint);
    text('amount', run.total ? num(run.done) + ' / ' + num(run.total) : '');
    if (run.total) $('progress').value = (phases.indexOf(run.stage) + run.done / run.total) / phases.length;
    else $('progress').removeAttribute('value');
    timer = setTimeout(refresh, 1200);
    return;
  }
  text('answer', tree ? run.decision.p + '% YES. ' + run.decision.text
    : 'The swarm estimates a ' + pct(run.stats.mean) + ' chance of YES, compared with a market midpoint of ' + pct(run.midpoint * 100) + '.');
  text('distribution', tree ? 'Worker estimates' : 'Final answers');
  draw(tree ? run.worker_stats : run.stats, run.midpoint);
  const details = [];
  if (tree) {
    for (const [role,model] of Object.entries(run.models)) {
      const count = {orchestrator:1,manager:run.managers,worker:run.workers}[role];
      details.push(num(count) + ' × ' + role + ' · ' + modelName(model));
    }
    details.push(num(run.traffic.direct || 0)+' direct messages',num(run.traffic.board || 0)+' board posts');
  }
  details.push(...Object.entries(run.tools).map(([name,n]) => name + ' × ' + num(n)));
  $('operations').replaceChildren(...details.map(value => {
    const span = document.createElement('span');
    span.textContent = value;
    return span;
  }));
  show('render', Boolean(renderer) && !tree);
  text('disclosure', 'Optional · Share the contract, statistics and matching public posts with ' + renderer + ' via OpenRouter. Posts can reflect your notes.');
  text('summary', run.summary || '');
  show('summarize', !run.summary);
  const hasPosts = Boolean(run.stats.boards);
  show('boards', hasPosts);
  $('find').value = '';
  $('type').value = run.private_final ? 'research' : 'final_answer';
  if (hasPosts) search();
}

async function refresh() {
  try {
    const status = await api();
    error();
    const first = !options;
    options = status.protocols;
    renderer = status.renderer;
    if (first) {
      example = status.default;
      protocol = status.default_protocol;
      for (const [name, cfg] of Object.entries(options)) sizes[name] = cfg.size;
      busy(false);
      startChat();
    }
    if (status.run && (status.run.id === current?.id || !['complete','failed'].includes(status.run.stage))) {
      display(status.run);
    } else if (status.busy) {
      busy(true);
      text('route','A swarm is running in the dashboard.');
      timer = setTimeout(refresh, 2000);
    } else {
      busy(false);
      selectProtocol(protocol);
    }
  } catch(e) { error(e); timer = setTimeout(refresh, 4000); }
}

function listButton(label, detail, action) {
  const node = document.createElement('button');
  const small = document.createElement('small');
  small.textContent = detail;
  node.append(label, small);
  node.onclick = action;
  return node;
}

$('history').onclick = async () => {
  $('recent').showModal();
  text('chats','Loading history…');
  try {
    const chats = await api('/history');
    $('chats').replaceChildren(...chats.map(run => listButton(run.question,
      labels[run.protocol] + ' · ' + new Date(run.completed).toLocaleString(), async () => {
        try {
          const previous = await api('/'+run.id);
          $('recent').close();
          startChat();
          display(previous);
        } catch { text('chats','This run could not be verified.'); }
      })));
    if (!chats.length) text('chats','Your completed chats will appear here.');
  } catch(e) { text('chats',e.message); }
};

$('market').onclick = async () => {
  $('link').value = market.link;
  $('markets').showModal();
  const items = $('catalog');
  const button = item => listButton(item.question, item.ticker, () => {
    selectMarket(item);
    $('markets').close();
  });
  items.replaceChildren(button({...example,ticker:'NVDA'}));
  try {
    const response = await fetch('/api/markets');
    if (!response.ok) throw new Error();
    const markets = await response.json();
    for (const item of markets) if (item.url !== example.link)
      items.append(button({question:item.question,link:item.url,ticker:item.ticker}));
  } catch {
    items.append('Live listings are unavailable. You can paste a contract link above.');
  }
};
$('setLink').onsubmit = e => {
  e.preventDefault();
  const link = $('link').value.trim();
  if (link !== market.link) selectMarket(link === example.link ? example : {link});
  $('markets').close();
};
$('population').onclick = () => {
  const cfg = options[protocol], tree = protocol === 'hierarchical';
  Object.assign($('agents'), {min:cfg.min,max:cfg.max,step:cfg.step,value:sizes[protocol]});
  text('sizeLabel',tree ? 'Workers' : 'Agents');
  text('bounds',tree ? 'Each manager can supervise 1 to 100 workers.' : 'Choose a multiple of eight from 16 to 10,000.');
  $('roles').replaceChildren();
  if (tree) {
    for (const [role, model] of Object.entries(cfg.models)) {
      const line = document.createElement('b'), access = document.createElement('p');
      const rules = cfg.channels[role];
      line.textContent = role[0].toUpperCase()+role.slice(1) + (role === 'manager' ? ' × '+cfg.managers : '') + ' · '+modelName(model);
      access.textContent = [rules.direct_messages && 'Direct messages',rules.read_boards && 'Read boards',rules.post_boards && 'Post to boards'].filter(Boolean).join(' · ');
      $('roles').append(line,access);
    }
  } else text('roles','All peers use '+modelName(cfg.model)+' and research in groups of eight.');
  $('settings').showModal();
};
$('setCount').onsubmit = e => {
  e.preventDefault();
  sizes[protocol] = Number($('agents').value);
  selectProtocol(protocol);
  $('settings').close();
};
for (const btn of document.querySelectorAll('.close')) btn.onclick = () => btn.closest('dialog').close();
for (const name of Object.keys(labels)) $(name).onclick = () => selectProtocol(name);
$('extra').onclick = () => {
  context($('notes').hidden);
  if (!$('notes').hidden) $('notes').focus();
};
$('new').onclick = startChat;
for (const btn of document.querySelectorAll('#suggestions button')) btn.onclick = () => {
  if (!market || pending) return;
  $('question').value = btn.dataset.prompt || market.question || 'What probability do you assign to YES on this contract?';
  $('question').focus();
};
$('question').onkeydown = event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $('ask').requestSubmit();
  }
};
$('ask').onsubmit = async e => {
  e.preventDefault();
  if (pending || !options || options[protocol].unavailable) return;
  const payload = {protocol,question:$('question').value,link:market.link,notes:$('notes').value,agents:sizes[protocol]};
  busy(true);
  error();
  try {
    const next = await api('',payload);
    if (following) rememberTurn();
    else {
      $('thread').replaceChildren();
      show('thread',false);
    }
    following = false;
    display(next);
  } catch(e) { busy(false); error(e); }
};
$('prev').onclick = () => search(Math.max(0, offset - 10));
$('next').onclick = () => search(offset + 10);
$('type').onchange = () => search();
$('find').oninput = () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => search(), 200);
};
$('summarize').onclick = async () => {
  const run = current;
  $('summarize').disabled = true;
  text('summary', 'Reading the boards…');
  try {
    const data = await api('/' + run.id + '/summary', {});
    if (run === current) { text('summary', data.summary); show('summarize', false); }
  } catch(e) { if (run === current) text('summary', e.message); }
  finally { $('summarize').disabled = false; }
};
busy(true); refresh();
