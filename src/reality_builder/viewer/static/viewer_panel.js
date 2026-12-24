// Panel of the world viewer (see viewer_server.py for the requests it makes). The Manager tab holds the
// pull requests with their reviews above the conversation with the manager agent, where the owner
// gives it goals and the world events it acts on appear; the other tabs list the workers and their live
// activity. The manager runs in its own process, so the page only shows its state and sends it
// messages. viewer.js passes in what the panel needs from the rest of the page: showSource shows a
// commit or a worker's workspace in 3D, showImage opens an image over the page, onWorkers receives
// every worker poll (for following a worker live), and onWorldChanged runs when a pull request
// changes state, since a merge moves main. The manager's replies are Markdown, sanitized before
// they are shown.

import DOMPurify from 'dompurify';
import { marked } from 'marked';

const $ = (id) => document.getElementById(id);
const POLL_SECONDS = 3;
const RECENT_SAVE_SECONDS = 120;
const WORKER_COLORS = ['#3157d5', '#d9622b', '#1d8556', '#8a4fd6', '#c23b6e', '#11869a'];

function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

function button(text, onclick, { disabled = false, kind = '' } = {}) {
  return element('button', { textContent: text, onclick, disabled, className: `small ${kind}`.trim() });
}

const STATUS_LABELS = { open: 'Open', approved: 'Approved', changes_requested: 'Changes requested', merged: 'Merged', closed: 'Closed' };
const clock = (seconds) => new Date(seconds * 1000).toLocaleTimeString([], { hour12: false });

export function setupPanel({ api, map, latLngBounds, showSource, showImage, setStatus, onWorkers, onWorldChanged }) {
  for (const tab of document.querySelectorAll('#tabs button')) {
    tab.onclick = () => {
      document.querySelectorAll('#tabs button').forEach((b) => b.classList.toggle('active', b === tab));
      document.querySelectorAll('.tab').forEach((t) => { t.hidden = t.id !== tab.dataset.tab; });
      if (tab.dataset.tab === 'manager-tab') $('chat-input').focus();
    };
  }

  const colors = new Map();
  const workerColor = (name) => {
    if (!colors.has(name)) colors.set(name, WORKER_COLORS[colors.size % WORKER_COLORS.length]);
    return colors.get(name);
  };
  const imageUrl = (path) => `/image?path=${encodeURIComponent(path)}`;
  const thumbnail = (path) => {
    const name = path.split('/').pop();
    return element('img', { src: imageUrl(path), className: 'thumb', loading: 'lazy', title: name, onclick: () => showImage(imageUrl(path), name) });
  };

  // Pull requests: newest first. A card expands to its latest revision's checks, renders and reviews,
  // with the owner's review and accept buttons.
  const expanded = new Set();
  const drafts = new Map();  // pull request ID -> review notes being typed
  let pullsSignature = '';

  function pullCard(pull) {
    const revision = pull.revisions.at(-1);
    const head = element('div', { className: 'card-head', onclick: () => {
      if (expanded.has(pull.id)) expanded.delete(pull.id);
      else expanded.add(pull.id);
      renderPullRequests(lastPullRequests);
    } },
    element('span', { className: `badge ${pull.status}`, textContent: STATUS_LABELS[pull.status] }),
    element('span', { className: 'title', textContent: `#${pull.id} ${pull.title}`, title: pull.title }),
    element('span', { className: 'chevron', textContent: '›' }));
    const card = element('div', { className: expanded.has(pull.id) ? 'card expanded' : 'card' }, head,
      element('div', { className: 'meta', textContent: `${pull.author} · ${pull.tiles.length} tile(s) · revision ${pull.revisions.length}` }));
    if (!expanded.has(pull.id)) return card;

    for (const review of pull.reviews) {
      card.append(element('div', { className: `review ${review.approve ? 'approve' : 'reject'}` },
        element('b', { textContent: `${review.reviewer} ` }),
        element('span', { className: 'verdict', textContent: review.approve ? 'approved' : 'requested changes' }),
        review.notes ? element('div', { textContent: review.notes }) : null));
    }
    const actions = element('div', { className: 'actions' }, button('View in 3D', () => showSource({ commit: revision.commit }, pull.tiles)));
    if (pull.closed) card.append(element('div', { className: 'review reject' }, element('b', { textContent: `${pull.closed.by} ` }),
      element('span', { className: 'verdict', textContent: 'closed it' }), pull.closed.notes ? element('div', { textContent: pull.closed.notes }) : null));
    if (pull.status !== 'merged' && pull.status !== 'closed') {
      const notes = element('textarea', { rows: 2, placeholder: 'Review notes', value: drafts.get(pull.id) || '',
        oninput: () => drafts.set(pull.id, notes.value) });
      const act = async (path, body, message) => {
        try {
          await api(path, body);
          drafts.delete(pull.id);
          setStatus(message);
          await refreshPulls();
        } catch (error) {
          setStatus(error.message, true);
        }
      };
      actions.append(
        button('Approve', () => act('/api/review', { pull_id: pull.id, approve: true, notes: notes.value }, `Approved PR #${pull.id}`), { kind: 'positive' }),
        button('Request changes', () => act('/api/review', { pull_id: pull.id, approve: false, notes: notes.value }, `Requested changes on PR #${pull.id}`),
          { kind: 'negative' }),
        button('Accept', () => act('/api/accept', { pull_id: pull.id }, `Merged PR #${pull.id}`), { disabled: pull.status !== 'approved', kind: 'primary' }));
      card.append(notes);
    }
    card.append(actions);
    return card;
  }

  let lastPullRequests = [];
  function renderPullRequests(pullRequests) {
    lastPullRequests = pullRequests;
    const list = $('pull-requests');
    list.replaceChildren(...pullRequests.slice().reverse().map(pullCard));
    if (!pullRequests.length) list.append(element('p', { className: 'empty', textContent: 'No pull requests yet.' }));
    $('pull-requests-count').textContent = pullRequests.filter((p) => p.status !== 'merged' && p.status !== 'closed').length || '';
  }

  async function refreshPulls() {
    const pullRequests = await api('/api/pull_requests');
    const signature = JSON.stringify(pullRequests.map((p) => [p.id, p.status, p.revisions.length, p.reviews.length]));
    if (signature === pullsSignature) return;
    const changed = pullsSignature !== '';
    pullsSignature = signature;
    renderPullRequests(pullRequests);
    if (changed) onWorldChanged();
  }

  // Workers: one card each, and their editable tiles on the map, filled where scene.py was just saved.
  const areas = L.layerGroup().addTo(map);
  let workersSignature = '';

  function workerCard(worker) {
    const running = worker.run?.running;
    const saves = Object.values(worker.saved);
    const lastSave = saves.length ? Math.max(...saves) : null;
    const crashed = worker.run && !running && [null, 'crash'].includes(worker.run.outcome);
    const status = running ? 'Running' : crashed ? 'Crashed' : worker.run ? 'Idle' : 'Never ran';
    const pull = worker.pull ? ` · PR #${worker.pull.id} ${STATUS_LABELS[worker.pull.status].toLowerCase()}` : '';
    const backend = worker.run ? `${worker.run.backend.replace('_', ' ')} · ` : '';
    return element('div', { className: 'card' },
      element('div', { className: 'worker-head' }, element('span', { className: 'dot', style: `background: ${workerColor(worker.name)}` }),
        element('b', { textContent: worker.name }), element('span', { className: `badge ${status.toLowerCase()}`, textContent: status })),
      element('div', { className: 'meta', textContent: `${backend}${worker.editable.length} editable tile(s)${pull}${lastSave ? ` · last save ${clock(lastSave)}` : ''}` }),
      element('div', { className: 'actions' },
        button('Watch live', () => showSource({ worker: worker.name }, worker.editable)),
        button('Show on map', () => map.fitBounds(L.latLngBounds(Object.values(worker.bounds).flatMap(latLngBounds))))));
  }

  async function refreshWorkers() {
    const workers = await api('/api/workers');
    onWorkers(workers);
    const now = Date.now() / 1000;
    areas.clearLayers();
    for (const worker of workers) {
      for (const [tile, bounds] of Object.entries(worker.bounds)) {
        const recent = now - (worker.saved[tile] || 0) < RECENT_SAVE_SECONDS;
        L.rectangle(latLngBounds(bounds), { color: workerColor(worker.name), weight: 2, fillOpacity: recent ? 0.35 : 0, interactive: false })
          .addTo(areas);
      }
    }
    const signature = JSON.stringify(workers.map((w) => [w.name, w.run, w.pull, w.editable, Math.max(0, ...Object.values(w.saved))]));
    if (signature === workersSignature) return;
    workersSignature = signature;
    $('workers').replaceChildren(...workers.map(workerCard));
    $('workers-count').textContent = workers.length ? `${workers.filter((w) => w.run?.running).length}/${workers.length}` : '';
    if (!workers.length) $('workers').append(element('p', { className: 'empty', textContent: 'No workers yet; give the manager a goal.' }));
  }

  // Activity: newest first. Times have one-second precision, so the poll asks again for the last
  // second and skips events it has shown.
  let since = 0;
  const shown = new Set();

  async function refreshActivity() {
    const events = await api(`/api/activity?since=${Math.max(0, since - 1)}`);
    const list = $('activity');
    for (const event of events) {
      const key = `${event.time}|${event.agent}|${event.text}`;
      since = Math.max(since, event.time);
      if (shown.has(key)) continue;
      shown.add(key);
      const kind = event.error ? 'error' : event.kind;
      const text = event.text.length > 400 ? `${event.text.slice(0, 400)}...` : event.text;
      list.prepend(element('div', { className: `event ${kind}` },
        element('span', { className: 'time', textContent: clock(event.time) }),
        element('span', { className: 'who', textContent: event.agent, style: `color: ${workerColor(event.agent)}` }),
        element('span', { className: 'text', textContent: text, title: event.text }),
        event.images?.length ? element('div', { className: 'thumbs' }, ...event.images.slice(0, 4).map(thumbnail)) : null));
    }
    while (list.children.length > 300) list.lastChild.remove();
    if (!list.children.length) list.replaceChildren(element('p', { className: 'empty', textContent: 'No activity yet.' }));
    else list.querySelector('.empty')?.remove();
  }

  // Manager chat: the log grows while the manager works, so its tool calls show as they happen.
  let chatNext = 0;
  const AUTHORS = { user: 'You', assistant: 'Manager', event: 'World event' };

  function chatMessage(entry) {
    const node = element('div', { className: `message ${entry.role}`, title: clock(entry.time) });
    if (AUTHORS[entry.role]) node.append(element('span', { className: 'author', textContent: AUTHORS[entry.role] }));
    if (entry.role === 'assistant') node.append(element('div', { className: 'markdown', innerHTML: DOMPurify.sanitize(marked.parse(entry.text)) }));
    else node.append(entry.text);
    return node;
  }

  async function refreshChat() {
    const result = await api(`/api/chat?since=${chatNext}`);
    const log = $('chat-log');
    const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
    for (const entry of result.entries) log.append(chatMessage(entry));
    chatNext = result.next;
    $('chat-status').hidden = !result.running && !result.crashed;
    $('chat-status').classList.toggle('busy', result.busy);
    $('chat-status-text').textContent = result.busy ? 'The manager is working' : result.running ? 'The manager is waiting for its workers'
      : 'The manager crashed; it goes on when you send a message';
    $('chat-stop').hidden = !result.running;
    if (result.entries.length && atBottom) log.scrollTop = log.scrollHeight;
  }

  $('chat-form').onsubmit = async (event) => {
    event.preventDefault();
    const message = $('chat-input').value.trim();
    if (!message) return;
    try {
      await api('/api/chat', { message });
      $('chat-input').value = '';
      $('chat-input').style.height = '';
      await refreshChat();
      $('chat-log').scrollTop = $('chat-log').scrollHeight;
    } catch (error) {
      setStatus(error.message, true);
    }
  };
  $('chat-stop').onclick = async () => {
    try {
      await api('/api/stop_manager', {});
      await refreshChat();
    } catch (error) {
      setStatus(error.message, true);
    }
  };
  $('chat-input').addEventListener('input', () => {
    const input = $('chat-input');
    input.style.height = 'auto';
    input.style.height = `${input.scrollHeight + 2}px`;
  });
  $('chat-input').addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      $('chat-form').requestSubmit();
    }
  });

  async function poll() {
    try {
      await Promise.all([refreshPulls(), refreshWorkers(), refreshActivity(), refreshChat()]);
    } catch (error) {
      console.error(error);
    }
    setTimeout(poll, POLL_SECONDS * 1000);
  }
  poll();
}
