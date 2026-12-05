/* Cognitive Product Intelligence: chat client */
const $ = (sel) => document.querySelector(sel);
const state = { chatId: null, agents: [], streaming: false, abort: null, kbState: 'empty', datasets: [], kinds: [], roles: [] };
const AGENT_COLORS = { voice: '#14b8a6', competitor: '#06b6d4', trend: '#a855f7', forecast: '#10b981', recommendation: '#f59e0b', auto: '#38bdf8' };
const PALETTE = ['#38bdf8', '#a855f7', '#14b8a6', '#f59e0b', '#ef4444', '#818cf8', '#10b981', '#ec4899', '#06b6d4', '#eab308'];

marked.setOptions({ gfm: true, breaks: false });
Chart.defaults.color = '#9aa7bd';
Chart.defaults.borderColor = 'rgba(255,255,255,0.08)';
Chart.defaults.font.family = 'Inter, system-ui, sans-serif';

function escapeHtml(s) {
    return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function renderMarkdown(text) { return DOMPurify.sanitize(marked.parse(text || '')); }
function toast(msg, isError = false) {
    const t = $('#toast');
    t.textContent = msg;
    t.classList.toggle('error', isError);
    t.classList.remove('hidden');
    clearTimeout(toast._t);
    toast._t = setTimeout(() => t.classList.add('hidden'), 3500);
}
async function api(url, opts = {}) {
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
    return data;
}

/* ---------------- Agents dropdown ---------------- */
async function loadAgents() {
    state.agents = await api('/api/agents');
    const sel = $('#agent-select');
    sel.innerHTML = state.agents.map((a) => `<option value="${a.key}" title="${escapeHtml(a.description)}">${escapeHtml(a.name)}</option>`).join('');
    sel.addEventListener('change', updateAgentIcon);
    updateAgentIcon();
}
function agentByKey(key) { return state.agents.find((a) => a.key === key) || state.agents[0]; }
function updateAgentIcon() {
    const a = agentByKey($('#agent-select').value);
    const icon = $('#agent-icon');
    icon.className = `fa-solid ${a.icon}`;
    icon.style.color = AGENT_COLORS[a.key];
    $('#composer-hint').textContent = `${a.name}: ${a.description}.`;
}

/* ---------------- Status ---------------- */
async function pollStatus() {
    try {
        const s = await api('/api/status');
        const prev = state.kbState;
        state.kbState = s.state;
        const dot = $('#kb-dot');
        dot.className = 'dot ' + (s.state === 'ready' ? 'ok' : s.state === 'building' ? 'busy' : s.state === 'error' ? 'err' : '');
        $('#kb-status').textContent = s.state === 'ready'
            ? `Knowledge base ready · ${s.summary.graph.nodes.toLocaleString()} nodes`
            : s.message;
        $('#llm-dot').className = 'dot ' + (s.llm.available ? 'ok' : 'err');
        $('#llm-status').textContent = s.llm.available ? `Gemini · ${s.llm.model}` : 'Gemini not configured (report mode)';
        updateSendButton();
        renderSummary(s);
        if (prev !== 'ready' && s.state === 'ready') { loadSettings(); loadDatasets(); }
        if (s.state === 'building' || (prev === 'building' && s.state !== 'building')) loadDatasets();
        setTimeout(pollStatus, s.state === 'building' ? 1500 : 6000);
    } catch (e) {
        $('#kb-status').textContent = 'Server unreachable';
        $('#kb-dot').className = 'dot err';
        setTimeout(pollStatus, 4000);
    }
}

/* ---------------- Focus brand ---------------- */
async function loadSettings() {
    const s = await api('/api/settings');
    const sel = $('#focus-brand');
    sel.innerHTML = '<option value="">Our brand: not set</option>' +
        s.brands.map((b) => `<option value="${escapeHtml(b)}" ${b === s.focus_brand ? 'selected' : ''}>Our brand: ${escapeHtml(b)}</option>`).join('');
}
$('#focus-brand').addEventListener('change', async (e) => {
    await api('/api/settings', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ focus_brand: e.target.value }) });
    toast(e.target.value ? `Analyses now compare against "${e.target.value}"` : 'Focus brand cleared');
});

/* ---------------- Chats ---------------- */
async function loadChatList() {
    const chats = await api('/api/chats');
    $('#chat-list').innerHTML = chats.map((c) => `
        <button class="chat-item ${c.id === state.chatId ? 'active' : ''}" data-id="${c.id}">
            <i class="fa-regular fa-message"></i><span>${escapeHtml(c.title)}</span>
            <i class="fa-solid fa-trash del" data-del="${c.id}" title="Delete chat"></i>
        </button>`).join('') || '<div class="chat-item" style="cursor:default">No conversations yet</div>';
}
$('#chat-list').addEventListener('click', async (e) => {
    const del = e.target.closest('[data-del]');
    if (del) {
        e.stopPropagation();
        await api(`/api/chats/${del.dataset.del}`, { method: 'DELETE' });
        if (del.dataset.del === state.chatId) newChat();
        loadChatList();
        return;
    }
    const item = e.target.closest('.chat-item[data-id]');
    if (item) openChat(item.dataset.id);
});

function newChat() {
    if (state.streaming) return;
    state.chatId = null;
    $('#chat-title').textContent = 'New chat';
    $('#messages').innerHTML = '';
    $('#messages').appendChild(emptyState);
    loadChatList();
    $('#input').focus();
    $('#sidebar').classList.remove('open');
}
async function openChat(id) {
    if (state.streaming) return;
    const chat = await api(`/api/chats/${id}`);
    state.chatId = id;
    $('#chat-title').textContent = chat.title;
    const box = $('#messages');
    box.innerHTML = '';
    for (const m of chat.messages) {
        if (m.role === 'user') addUserMessage(m.content, m.agent);
        else {
            const el = addAssistantMessage(m.agent);
            applyMeta(el, m.meta || {});
            renderAnswer(el, m.content);
        }
    }
    box.scrollTop = box.scrollHeight;
    loadChatList();
    $('#sidebar').classList.remove('open');
}
$('#new-chat-btn').addEventListener('click', newChat);

/* ---------------- Message rendering ---------------- */
const emptyState = $('#empty-state');

function addUserMessage(text, agentKey) {
    emptyState.remove();
    const a = agentByKey(agentKey);
    const el = document.createElement('div');
    el.className = 'msg user';
    el.innerHTML = `<div><div class="bubble">${escapeHtml(text)}</div><div class="agent-tag">→ ${escapeHtml(a ? a.name : agentKey)}</div></div>`;
    $('#messages').appendChild(el);
    return el;
}
function addAssistantMessage(agentKey) {
    emptyState.remove();
    const a = agentByKey(agentKey) || { icon: 'fa-brain', key: 'auto' };
    const el = document.createElement('div');
    el.className = 'msg assistant';
    el.innerHTML = `
        <div class="avatar ${a.key}"><i class="fa-solid ${a.icon}"></i></div>
        <div class="assistant-body">
            <div class="agent-chips"></div>
            <div class="markdown"></div>
            <div class="charts"></div>
        </div>`;
    $('#messages').appendChild(el);
    return el;
}
function applyMeta(el, meta) {
    el._meta = meta;
    if (meta.agents) el.querySelector('.agent-chips').innerHTML = meta.agents.map((n) => `<span class="chip">${escapeHtml(n)}</span>`).join('');
    const chartsEl = el.querySelector('.charts');
    chartsEl.innerHTML = '';
    (meta.charts || []).forEach((spec) => chartsEl.appendChild(buildChart(spec)));
    const old = el.querySelector('details.sources');
    if (old) old.remove();
    const sources = meta.sources || [];
    const seedPaths = meta.seed_paths || [];
    if (!sources.length && !seedPaths.length) return;
    const d = document.createElement('details');
    d.className = 'sources';
    const seeds = (meta.seed_entities || []);
    d.innerHTML = `<summary><i class="fa-solid fa-diagram-project"></i> Evidence & GraphRAG paths
            (${sources.length} snippets, each with its own graph path)</summary>
        <div class="sources-body">
            <div class="citation-check"></div>
            ${seeds.length ? `<div><h5>Entities linked to your question</h5>${seeds.map((e) => `<span class="chip node-${escapeHtml(e.type)}" title="${escapeHtml(e.how)}">${escapeHtml(e.type)}: ${escapeHtml(e.label)}</span>`).join(' ')}</div>` : ''}
            ${seedPaths.length ? `<div><h5>Graph paths from those entities</h5>${seedPaths.map((p) => `
                <div class="seed-path">${renderChain(p.nodes.map((n) => n.id), Object.fromEntries(p.nodes.map((n) => [n.id, n])), p.hops)}
                    <div class="supports">${p.supports.length ? 'Supported by ' + p.supports.map((r) => `<button class="cite" data-ref="${r}">${r}</button>`).join(' ') : '<span class="muted">No retrieved snippet lies on this path</span>'}</div></div>`).join('')}</div>` : ''}
            ${sources.length ? `<div><h5>Retrieved evidence</h5>${sources.map((s) => `
                <div class="snippet" id="${snippetDomId(el, s.ref)}" data-ref="${s.ref}">
                    <div class="snippet-head"><b>[${s.ref}]</b> <span class="muted">${escapeHtml(s.kind)} · similarity ${s.score}</span><span class="cited-badge hidden">cited</span></div>
                    <div class="snippet-text">${escapeHtml(s.text)}</div>
                    ${metaLine(s)}
                    ${evidenceHtml(s)}
                </div>`).join('')}</div>` : ''}
        </div>`;
    el.querySelector('.assistant-body').appendChild(d);
    if (meta.citation_check) applyCitationCheck(el, meta.citation_check);
}

function snippetDomId(el, ref) {
    if (!el.dataset.uid) el.dataset.uid = 'm' + Math.random().toString(36).slice(2, 9);
    return `${el.dataset.uid}-${ref}`;
}
function metaLine(s) {
    const entries = Object.entries(s.meta || {});
    return entries.length ? `<div class="meta">${entries.map(([k, v]) => `<span><b>${escapeHtml(k)}</b> ${escapeHtml(v)}</span>`).join(' · ')}</div>` : '';
}
function nodePill(n) {
    if (!n) return '';
    const stats = Object.entries(n.stats || {}).map(([k, v]) => `${k.replace(/_/g, ' ')}: ${v}`).join(', ');
    return `<span class="node node-${escapeHtml(n.type)}" title="${escapeHtml(n.type + (stats ? ' · ' + stats : ''))}"><i>${escapeHtml(n.type)}</i> ${escapeHtml(n.label)}${stats ? `<small>${escapeHtml(stats)}</small>` : ''}</span>`;
}
function renderChain(chain, nodes, hops) {
    let html = nodePill(nodes[chain[0]]);
    for (let i = 1; i < chain.length; i++) {
        const a = chain[i - 1], b = chain[i];
        const hop = (hops || []).find((h) => (h.src === a && h.dst === b) || (h.src === b && h.dst === a)) || {};
        const forward = hop.src === a;
        const extra = hop.avg_sentiment !== undefined ? ` (${hop.reviews} reviews, avg sentiment ${hop.avg_sentiment})` : '';
        html += `<span class="rel">${forward ? '' : '←'}${escapeHtml(hop.rel || '?')}${escapeHtml(extra)}${forward ? '→' : ''}</span>` + nodePill(nodes[b]);
    }
    return `<div class="chain">${html}</div>`;
}
function evidenceHtml(s) {
    const ev = s.evidence;
    if (!ev || !ev.chains || !ev.chains.length) return '';
    return `<div class="evidence-path"><div class="ep-label"><i class="fa-solid fa-route"></i> Graph path of [${s.ref}]</div>${ev.chains.map((c) => renderChain(c, ev.nodes, ev.hops)).join('')}</div>`;
}

/* ---------------- Inline citations ---------------- */
const CITE_RE = /\[((?:S\d+(?:\s*[,;]\s*)?)+|[A-Za-z][A-Za-z ]{2,40}?)\](?!\()/g;
function linkifyCitations(root, meta) {
    if (!meta) return;
    const refs = new Set((meta.sources || []).map((s) => s.ref));
    const tags = new Set(meta.agent_tags || []);
    const allTags = ['Customer Voice', 'Competitor Intelligence', 'Market Trend', 'Forecasting', 'Recommendation'];
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
        acceptNode: (n) => (n.parentElement.closest('code, pre, .cite') ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT),
    });
    const texts = [];
    while (walker.nextNode()) if (/\[[^\]]+\]/.test(walker.currentNode.nodeValue)) texts.push(walker.currentNode);
    for (const node of texts) {
        const frag = document.createDocumentFragment();
        let last = 0, changed = false;
        const str = node.nodeValue;
        str.replace(CITE_RE, (m, inner, idx) => {
            const tokens = inner.split(/\s*[,;]\s*/);
            const isRefs = tokens.every((t) => /^S\d+$/.test(t));
            const tagName = inner.replace(/\s+agent$/i, '').trim();
            const tag = allTags.find((t) => t.toLowerCase() === tagName.toLowerCase());
            if (!isRefs && !tag) return m;
            frag.appendChild(document.createTextNode(str.slice(last, idx)));
            if (isRefs) {
                tokens.forEach((t) => {
                    const b = document.createElement('button');
                    b.className = 'cite' + (refs.has(t) ? '' : ' missing');
                    b.dataset.ref = t;
                    b.textContent = t;
                    if (!refs.has(t)) b.title = `${t} was not among the retrieved evidence`;
                    frag.appendChild(b);
                });
            } else {
                const b = document.createElement('button');
                b.className = 'cite agent' + (tags.has(tag) ? '' : ' missing');
                b.dataset.agent = tag;
                b.textContent = tag;
                if (!tags.has(tag)) b.title = `The ${tag} agent was not consulted for this answer`;
                frag.appendChild(b);
            }
            last = idx + m.length;
            changed = true;
            return m;
        });
        if (!changed) continue;
        frag.appendChild(document.createTextNode(str.slice(last)));
        node.parentNode.replaceChild(frag, node);
    }
}
function renderAnswer(el, text) {
    const md = el.querySelector('.markdown');
    md.innerHTML = renderMarkdown(text);
    linkifyCitations(md, el._meta);
}
function applyCitationCheck(el, check) {
    if (!el._meta) return;
    el._meta.citation_check = check;
    const box = el.querySelector('.citation-check');
    (check.cited_snippets || []).forEach((r) => {
        const card = document.getElementById(snippetDomId(el, r));
        if (card) card.querySelector('.cited-badge').classList.remove('hidden');
    });
    if (!box) return;
    const problems = [];
    if ((check.unknown_snippets || []).length) problems.push(`cited ${check.unknown_snippets.join(', ')}, which ${check.unknown_snippets.length > 1 ? 'were' : 'was'} not retrieved`);
    if ((check.unknown_agents || []).length) problems.push(`cited ${check.unknown_agents.join(', ')}, which ${check.unknown_agents.length > 1 ? 'were' : 'was'} not consulted`);
    box.innerHTML = problems.length
        ? `<div class="warn"><i class="fa-solid fa-triangle-exclamation"></i> Citation check: the answer ${problems.join('; ')}. Treat those statements as unsupported.</div>`
        : `<div class="ok"><i class="fa-solid fa-circle-check"></i> Citation check: ${check.cited_snippets.length} of ${(el._meta.sources || []).length} snippets cited${check.cited_agents.length ? ', agent findings from ' + check.cited_agents.join(', ') : ''}; every label matches retrieved evidence.</div>`;
}

const pop = document.createElement('div');
pop.className = 'cite-pop hidden';
document.body.appendChild(pop);
let popTimer = null;
function showCitePop(btn) {
    const el = btn.closest('.msg.assistant');
    const meta = el && el._meta;
    if (!meta) return;
    let html;
    if (btn.dataset.ref) {
        const s = (meta.sources || []).find((x) => x.ref === btn.dataset.ref);
        html = s ? `<div class="pop-head"><b>[${s.ref}]</b> ${escapeHtml(s.kind)} · similarity ${s.score}</div>
                    <div class="snippet-text">${escapeHtml(s.text)}</div>${metaLine(s)}${evidenceHtml(s)}
                    <div class="pop-foot">Click to jump to this snippet in the evidence list</div>`
            : `<div class="pop-head warn"><i class="fa-solid fa-triangle-exclamation"></i> ${escapeHtml(btn.dataset.ref)} is not among the retrieved snippets</div><div>The model cited a label that retrieval did not return; treat this claim as unsupported.</div>`;
    } else {
        const f = (meta.agent_findings || {})[btn.dataset.agent];
        html = f ? `<div class="pop-head"><b>${escapeHtml(btn.dataset.agent)} Agent</b> · computed findings</div><div class="markdown">${renderMarkdown(f)}</div>`
            : `<div class="pop-head warn">The ${escapeHtml(btn.dataset.agent)} agent was not consulted for this answer.</div>`;
    }
    pop.innerHTML = html;
    pop.classList.remove('hidden');
    const r = btn.getBoundingClientRect();
    const w = Math.min(520, window.innerWidth - 24);
    pop.style.width = w + 'px';
    pop.style.left = Math.max(12, Math.min(r.left, window.innerWidth - w - 12)) + 'px';
    // Open on the side with more room and never cover the chip itself (so it stays clickable)
    const spaceBelow = window.innerHeight - r.bottom - 16, spaceAbove = r.top - 16;
    const useBelow = spaceBelow >= 260 || spaceBelow >= spaceAbove;
    pop.style.maxHeight = Math.max(120, useBelow ? spaceBelow : spaceAbove) + 'px';
    pop.style.top = '0px';
    const h = pop.offsetHeight;
    pop.style.top = (useBelow ? r.bottom + 8 : r.top - 8 - h) + 'px';
}
function hideCitePop() { pop.classList.add('hidden'); }
document.addEventListener('mouseover', (e) => {
    const b = e.target.closest('.cite');
    if (b) { clearTimeout(popTimer); showCitePop(b); return; }
    if (e.target.closest('.cite-pop')) { clearTimeout(popTimer); return; }
    clearTimeout(popTimer);
    popTimer = setTimeout(hideCitePop, 250);
});
document.addEventListener('click', (e) => {
    const b = e.target.closest('.cite');
    if (!b) return;
    e.preventDefault();
    const el = b.closest('.msg.assistant');
    if (!el || !b.dataset.ref) { showCitePop(b); return; }
    const card = document.getElementById(snippetDomId(el, b.dataset.ref));
    if (!card) { showCitePop(b); return; }
    const details = card.closest('details');
    if (details) details.open = true;
    card.scrollIntoView({ behavior: 'smooth', block: 'center' });
    card.classList.remove('flash');
    void card.offsetWidth;
    card.classList.add('flash');
    hideCitePop();
});

/* ---------------- Charts ---------------- */
function buildChart(spec) {
    const card = document.createElement('div');
    card.className = 'chart-card';
    const badge = spec.source === 'question'
        ? '<span class="chart-badge q" title="Computed for this question">for this question</span>'
        : spec.source === 'agent' ? '<span class="chart-badge" title="The agent\'s standard overview, not filtered to the question">overview</span>' : '';
    card.innerHTML = `<h4>${escapeHtml(spec.title)} ${badge}</h4>${spec.subtitle ? `<div class="chart-sub">${escapeHtml(spec.subtitle)}</div>` : ''}<div class="canvas-wrap"><canvas></canvas></div>`;
    const ctx = card.querySelector('canvas');
    const countLabel = spec.count_label || 'reviews';
    const countFor = (di, i) => {
        if (!spec.counts) return null;
        const c = Array.isArray(spec.counts[0]) ? (spec.counts[di] || [])[i] : spec.counts[i];
        return c === undefined || c === null ? null : c;
    };
    const tooltip = { callbacks: { afterLabel: (item) => { const c = countFor(item.datasetIndex, item.dataIndex); return c !== null ? `n = ${Number(c).toLocaleString()} ${countLabel}` : ''; } } };
    const legend = { position: 'bottom', labels: { boxWidth: 10, font: { size: 11 } } };
    let config;
    if (spec.type === 'bubble') {
        config = {
            type: 'bubble',
            data: { datasets: spec.datasets.map((d, i) => ({ ...d, backgroundColor: PALETTE[i % PALETTE.length] + 'aa', borderColor: PALETTE[i % PALETTE.length] })) },
            options: { maintainAspectRatio: false, plugins: { legend },
                scales: { x: { title: { display: true, text: spec.x_label } }, y: { title: { display: true, text: spec.y_label } } } },
        };
    } else if (spec.type === 'line') {
        const datasets = spec.datasets.map((d, i) => {
            if (d.band) return { label: d.label, data: d.data, borderColor: 'transparent', backgroundColor: 'rgba(16,185,129,0.12)', pointRadius: 0, fill: d.label.includes('lower') ? '-1' : false };
            const color = spec.multi ? PALETTE[i % PALETTE.length] : (i === 0 ? '#38bdf8' : '#10b981');
            return { label: d.label, data: d.data, borderColor: color, backgroundColor: color, borderDash: d.dashed ? [6, 4] : [],
                tension: 0.25, pointRadius: 2, spanGaps: !!spec.multi, yAxisID: d.axis === 'y1' ? 'y1' : 'y' };
        });
        const scales = spec.dual_axis ? { y: { position: 'left' }, y1: { position: 'right', grid: { drawOnChartArea: false } } } : {};
        config = { type: 'line', data: { labels: spec.labels, datasets },
            options: { maintainAspectRatio: false, interaction: { mode: 'index', intersect: false }, scales,
                plugins: { tooltip: spec.multi ? {} : tooltip, legend: { ...legend, labels: { ...legend.labels, filter: (item) => !item.text.includes('band') } } } } };
        if (spec.counts && !Array.isArray(spec.counts[0])) {
            config.options.plugins.tooltip = { callbacks: { footer: (items) => { const c = spec.counts[items[0].dataIndex]; return c !== undefined ? `based on ${Number(c).toLocaleString()} ${countLabel}` : ''; } } };
        }
    } else {
        const grouped = spec.grouped || spec.datasets.length > 1;
        const datasets = spec.datasets.map((d, di) => {
            let colors;
            if (grouped) colors = PALETTE[di % PALETTE.length];
            else colors = d.data.map((v, i) => {
                const base = spec.signed ? (v < 0 ? '#ef4444' : '#10b981') : PALETTE[0];
                return spec.highlight && spec.highlight.some(Boolean) && !spec.highlight[i] ? base + '55' : base;
            });
            return { ...d, backgroundColor: colors, borderRadius: 4, maxBarThickness: 28 };
        });
        const tick = (n) => function (v) { const l = this.getLabelForValue ? this.getLabelForValue(v) : v; return typeof l === 'string' && l.length > n ? l.slice(0, n - 2) + '…' : l; };
        config = { type: 'bar',
            data: { labels: spec.labels, datasets },
            options: { maintainAspectRatio: false, indexAxis: spec.horizontal ? 'y' : 'x', plugins: { legend: grouped ? legend : { display: false }, tooltip },
                scales: { x: { ticks: { font: { size: 11 }, callback: tick(22) } }, y: { ticks: { font: { size: 11 }, callback: tick(26) } } } } };
    }
    requestAnimationFrame(() => new Chart(ctx, config));
    return card;
}

/* ---------------- Sending & streaming ---------------- */
const input = $('#input');
input.addEventListener('input', () => {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight, 220) + 'px';
    updateSendButton();
});
input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); $('#composer').requestSubmit(); }
});
function updateSendButton() {
    const btn = $('#send-btn');
    if (state.streaming) {
        btn.disabled = false;
        btn.classList.add('stop');
        btn.innerHTML = '<i class="fa-solid fa-stop"></i>';
        return;
    }
    btn.classList.remove('stop');
    btn.innerHTML = '<i class="fa-solid fa-arrow-up"></i>';
    btn.disabled = !input.value.trim() || state.kbState !== 'ready';
    input.placeholder = state.kbState === 'ready' ? 'Ask about sentiment, competitors, trends, forecasts…' : 'Waiting for the knowledge base to finish building…';
}

$('#composer').addEventListener('submit', async (e) => {
    e.preventDefault();
    if (state.streaming) { state.abort && state.abort.abort(); return; }
    const text = input.value.trim();
    if (!text || state.kbState !== 'ready') return;
    const agent = $('#agent-select').value;
    input.value = '';
    input.style.height = 'auto';
    await sendMessage(text, agent);
});
document.addEventListener('click', (e) => {
    const s = e.target.closest('.suggestion');
    if (!s || state.streaming || state.kbState !== 'ready') return;
    $('#agent-select').value = s.dataset.agent;
    updateAgentIcon();
    sendMessage(s.querySelector('span').textContent, s.dataset.agent);
});

async function sendMessage(text, agent) {
    if (!state.chatId) {
        const chat = await api('/api/chats', { method: 'POST' });
        state.chatId = chat.id;
    }
    addUserMessage(text, agent);
    const el = addAssistantMessage(agent);
    const md = el.querySelector('.markdown');
    md.innerHTML = '<div class="thinking"><i class="fa-solid fa-circle-notch fa-spin"></i> Agents are retrieving evidence and analysing your data…</div>';
    const box = $('#messages');
    box.scrollTop = box.scrollHeight;

    state.streaming = true;
    state.abort = new AbortController();
    updateSendButton();
    let answer = '';
    try {
        const res = await fetch(`/api/chats/${state.chatId}/messages`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message: text, agent }), signal: state.abort.signal,
        });
        if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            throw new Error(err.error || `Request failed (${res.status})`);
        }
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        for (;;) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            let idx;
            while ((idx = buffer.indexOf('\n\n')) >= 0) {
                const raw = buffer.slice(0, idx);
                buffer = buffer.slice(idx + 2);
                const event = (raw.match(/^event: (.*)$/m) || [])[1];
                const data = JSON.parse((raw.match(/^data: (.*)$/m) || [])[1] || 'null');
                if (event === 'meta') {
                    applyMeta(el, data);
                    md.innerHTML = '<div class="thinking"><i class="fa-solid fa-circle-notch fa-spin"></i> Writing answer…</div>';
                } else if (event === 'token') {
                    answer += data;
                    renderAnswer(el, answer);
                    md.classList.add('cursor');
                } else if (event === 'citations') {
                    applyCitationCheck(el, data);
                }
                const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 160;
                if (nearBottom) box.scrollTop = box.scrollHeight;
            }
        }
    } catch (err) {
        if (err.name === 'AbortError') answer += '\n\n_Stopped._';
        else answer += `\n\n**Error:** ${err.message}`;
        renderAnswer(el, answer);
    } finally {
        md.classList.remove('cursor');
        state.streaming = false;
        state.abort = null;
        updateSendButton();
        loadChatList().then(() => {
            const active = document.querySelector(`.chat-item[data-id="${state.chatId}"] span`);
            if (active) $('#chat-title').textContent = active.textContent;
        });
    }
}

/* ---------------- Data drawer ---------------- */
function openDrawer(open) {
    $('#drawer').classList.toggle('hidden', !open);
    $('#drawer-backdrop').classList.toggle('hidden', !open);
    if (open) loadDatasets();
}
$('#open-data-btn').addEventListener('click', () => openDrawer(true));
$('#close-drawer').addEventListener('click', () => openDrawer(false));
$('#drawer-backdrop').addEventListener('click', () => openDrawer(false));
$('#toggle-sidebar').addEventListener('click', () => $('#sidebar').classList.toggle('open'));

function renderSummary(s) {
    const box = $('#kb-summary');
    if (!s.summary) { box.innerHTML = `<div>${escapeHtml(s.message)}</div>`; return; }
    const k = s.summary;
    box.innerHTML = `
        <div><b style="color:var(--text)">Knowledge base</b> · ${escapeHtml(s.state === 'building' ? s.message : 'built ' + (k.built_at || '').replace('T', ' '))}</div>
        <div class="grid">
            <div class="stat"><b>${k.reviews.toLocaleString()}</b>reviews</div>
            <div class="stat"><b>${k.products.toLocaleString()}</b>products</div>
            <div class="stat"><b>${k.features}</b>product features</div>
            <div class="stat"><b>${k.graph.nodes.toLocaleString()}</b>graph nodes</div>
            <div class="stat"><b>${k.graph.edges.toLocaleString()}</b>graph edges</div>
            <div class="stat"><b>${k.vectors.toLocaleString()}</b>vectors</div>
        </div>
        <ul>
            <li>Embeddings: ${escapeHtml(k.embedding_backend)}</li>
            ${k.topic_source ? `<li>Features from: ${escapeHtml(k.topic_source)}</li>` : ''}
            ${k.sales_periods ? `<li>${k.sales_periods} sales periods · ${k.trends} trends · ${k.customer_sets} churn-labelled customer sets</li>` : ''}
            ${(k.notes || []).map((n) => `<li>${escapeHtml(n)}</li>`).join('')}
        </ul>`;
}

async function loadDatasets() {
    const data = await api('/api/datasets');
    state.datasets = data.datasets;
    state.kinds = data.kinds;
    state.roles = data.roles;
    const list = $('#dataset-list');
    if (!data.datasets.length) { list.innerHTML = '<div class="sub">No datasets yet.</div>'; return; }
    list.innerHTML = data.datasets.map((d) => {
        const badge = d.status === 'ready' ? `<span class="badge">${d.kind}</span>` :
            `<span class="badge ${d.status}">${d.status}</span>`;
        const roles = Object.entries(d.roles || {}).map(([r, c]) => `<span class="role">${r}: <b>${escapeHtml(c)}</b></span>`).join('');
        const sampled = d.total_rows > d.rows ? ` (sampled from ${d.total_rows.toLocaleString()})` : '';
        return `<div class="dataset" data-id="${d.id}">
            <div class="dataset-head"><i class="fa-regular fa-file-lines"></i><span class="name" title="${escapeHtml(d.name)}">${escapeHtml(d.name)}</span>${badge}</div>
            <div class="sub">${d.status === 'ready' ? `${d.rows.toLocaleString()} rows${sampled} · ${d.columns.length} columns${d.user_override ? ' · mapping edited' : ''}` : escapeHtml(d.error || 'Waiting to be parsed…')}</div>
            ${roles ? `<div class="roles">${roles}</div>` : ''}
            <div class="dataset-actions">
                ${d.status === 'ready' ? '<button class="small-btn" data-act="edit"><i class="fa-solid fa-sliders"></i> Edit mapping</button>' : ''}
                <button class="small-btn danger" data-act="delete"><i class="fa-solid fa-trash"></i> Remove</button>
            </div>
            <div class="override-slot"></div>
        </div>`;
    }).join('');
}

$('#dataset-list').addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-act]');
    if (!btn) return;
    const card = btn.closest('.dataset');
    const ds = state.datasets.find((d) => d.id === card.dataset.id);
    if (btn.dataset.act === 'delete') {
        if (!confirm(`Remove dataset "${ds.name}"?`)) return;
        await api(`/api/datasets/${ds.id}`, { method: 'DELETE' });
        toast('Dataset removed; rebuilding knowledge base');
        loadDatasets();
    } else if (btn.dataset.act === 'edit') {
        const slot = card.querySelector('.override-slot');
        if (slot.innerHTML) { slot.innerHTML = ''; return; }
        const opts = (sel) => '<option value="">(none)</option>' + ds.columns.map((c) => `<option ${c === sel ? 'selected' : ''}>${escapeHtml(c)}</option>`).join('');
        slot.innerHTML = `<div class="override">
            <label class="full">Dataset kind<select data-kind>${state.kinds.map((k) => `<option ${k === ds.kind ? 'selected' : ''}>${k}</option>`).join('')}</select></label>
            ${state.roles.map((r) => `<label>${r}<select data-role="${r}">${opts(ds.roles[r])}</select></label>`).join('')}
            <div class="full"><button class="small-btn" data-act="save"><i class="fa-solid fa-check"></i> Save & re-index</button></div>
        </div>`;
    } else if (btn.dataset.act === 'save') {
        const roles = {};
        card.querySelectorAll('[data-role]').forEach((s) => { if (s.value) roles[s.dataset.role] = s.value; });
        try {
            await api(`/api/datasets/${ds.id}`, { method: 'PATCH', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ kind: card.querySelector('[data-kind]').value, roles }) });
            toast('Mapping saved; re-indexing');
            loadDatasets();
        } catch (err) { toast(err.message, true); }
    }
});

async function uploadFiles(files) {
    if (!files.length) return;
    const fd = new FormData();
    for (const f of files) fd.append('files', f);
    toast(`Uploading ${files.length} file(s)…`);
    try {
        const res = await api('/api/datasets', { method: 'POST', body: fd });
        toast(`Added ${res.added.length} dataset(s). Detecting schema and indexing…`);
        loadDatasets();
    } catch (err) { toast(err.message, true); }
}
$('#file-input').addEventListener('change', (e) => { uploadFiles([...e.target.files]); e.target.value = ''; });
const dz = $('#dropzone');
['dragenter', 'dragover'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add('drag'); }));
['dragleave', 'drop'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove('drag'); }));
dz.addEventListener('drop', (e) => uploadFiles([...e.dataTransfer.files]));

$('#reset-btn').addEventListener('click', async () => {
    if (!confirm('Remove all datasets and reload the bundled sample data?')) return;
    await api('/api/datasets/reset', { method: 'POST' });
    toast('Reset; rebuilding with sample data');
    loadDatasets();
});

/* ---------------- Init ---------------- */
(async function init() {
    await loadAgents();
    await loadChatList();
    pollStatus();
    updateSendButton();
})();
