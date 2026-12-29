const $ = id => document.getElementById(id);
const num = n => n.toLocaleString('en-US');
const pct = n => Number(n.toFixed(2)) + '%';
const text = (id, value) => { $(id).textContent = value; };
const show = (id, visible) => { $(id).hidden = !visible; };
const stages = {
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

function fill(source) {
  $('question').value = source.question;
  $('link').value = source.link;
  $('notes').value = source.notes || '';
  $('extra').open = Boolean(source.notes);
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
      } else cell.textContent = p.message;
      return tr;
    }));
    const end = offset + data.posts.length;
    text('matches', data.total ? num(offset + 1) + '–' + num(end) + ' of ' + num(data.total) : 'No matching posts');
    $('prev').disabled = !offset;
    $('next').disabled = end >= data.total;
  } catch (e) { if (id === sequence) error(e); }
}

function display(run) {
  clearTimeout(timer);
  current = run;
  const done = run.stage === 'complete', failed = run.stage === 'failed';
  show('compose', false);
  show('reply', true);
  show('again', done || failed);
  show('activity', !done && !failed);
  show('result', done);
  text('label', num(run.agents) + ' agents · ' + run.model.split('/').pop());
  text('asked', run.question);
  text('context', run.notes);
  text('contract', (run.contract === run.question ? 'Polymarket' : run.contract) + ' ↗');
  $('contract').href = run.link;
  text('when', run.as_of ? 'Snapshot · ' + new Date(run.as_of).toLocaleString() : '');
  if (failed) return error(new Error(run.error));
  if (!done) {
    const index = Object.keys(stages).indexOf(run.stage);
    const [label, hint] = stages[run.stage];
    text('phase', label);
    text('explain', hint);
    text('amount', index ? num(run.done) + ' / ' + num(run.agents) : '');
    $('progress').value = (index + run.done / run.agents) / Object.keys(stages).length;
    timer = setTimeout(refresh, 1400);
    return;
  }
  draw(run.stats, run.midpoint);
  $('operations').replaceChildren(...Object.entries(run.tools).map(([name, n]) => {
    const span = document.createElement('span');
    span.textContent = name + ' × ' + num(n);
    return span;
  }));
  show('render', Boolean(renderer));
  text('disclosure', 'Optional · Share the contract, statistics and matching public posts with ' + renderer + ' via OpenRouter. Posts can reflect your notes.');
  text('summary', run.summary || '');
  show('summarize', !run.summary);
  $('find').value = '';
  $('type').value = 'final_answer';
  search();
}

async function refresh() {
  try {
    const status = await api();
    error();
    text('model', status.model.split('/').pop());
    renderer = status.renderer;
    if (!example) {
      example = status.default;
      fill(example);
    }
    $('send').disabled = false;
    $('example').disabled = false;
    if (status.run) display(status.run);
  } catch(e) { error(e); timer = setTimeout(refresh, 4000); }
}

$('example').disabled = true;
$('example').onclick = () => fill(example);
$('again').onclick = () => {
  error();
  fill(current);
  show('back', current.stage === 'complete');
  show('compose', true);
  show('reply', false);
  $('question').focus();
};
$('back').onclick = () => {
  error();
  show('compose', false);
  show('reply', true);
};
$('ask').onsubmit = async e => {
  e.preventDefault();
  error();
  $('send').disabled = true;
  try {
    const run = await api('', {
      question: $('question').value, link: $('link').value, notes: $('notes').value,
      agents: Number($('agents').value),
    });
    display(run);
  } catch(e) { error(e); } finally { $('send').disabled = false; }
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
refresh();
