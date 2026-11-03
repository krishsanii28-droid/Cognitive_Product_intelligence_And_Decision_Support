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
            el.querySelector('.markdown').innerHTML = renderMarkdown(m.content);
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
    if (meta.agents) el.querySelector('.agent-chips').innerHTML = meta.agents.map((n) => `<span class="chip">${escapeHtml(n)}</span>`).join('');
    const chartsEl = el.querySelector('.charts');
    (meta.charts || []).forEach((spec) => chartsEl.appendChild(buildChart(spec)));
    if ((meta.sources && meta.sources.length) || (meta.paths && meta.paths.length)) {
        const d = document.createElement('details');
        d.className = 'sources';
        d.innerHTML = `<summary><i class="fa-solid fa-diagram-project"></i> Sources & GraphRAG reasoning
                (${(meta.sources || []).length} snippets, ${(meta.paths || []).length} graph paths)</summary>
            <div class="sources-body">
                ${meta.entities && meta.entities.length ? `<div><h5>Graph entities reached</h5>${meta.entities.map((e) => `<span class="chip">${escapeHtml(e)}</span>`).join(' ')}</div>` : ''}
                ${meta.paths && meta.paths.length ? `<div><h5>Reasoning paths</h5>${meta.paths.map((p) => `<div class="path">${escapeHtml(p)}</div>`).join('')}</div>` : ''}
                ${meta.sources && meta.sources.length ? `<div><h5>Retrieved evidence</h5>${meta.sources.map((s) => `
                    <div class="snippet"><b>[${s.ref}]</b>${escapeHtml(s.text)}
                    <div class="meta">${escapeHtml(s.kind)} · similarity ${s.score}${Object.entries(s.meta || {}).map(([k, v]) => ` · ${escapeHtml(k)}: ${escapeHtml(v)}`).join('')}</div></div>`).join('')}</div>` : ''}
            </div>`;
        el.querySelector('.assistant-body').appendChild(d);
    }
}

/* ---------------- Charts ---------------- */
function buildChart(spec) {
    const card = document.createElement('div');
    card.className = 'chart-card';
    card.innerHTML = `<h4>${escapeHtml(spec.title)}</h4><div class="canvas-wrap"><canvas></canvas></div>`;
    const ctx = card.querySelector('canvas');
    let config;
    if (spec.type === 'bubble') {
        config = {
            type: 'bubble',
            data: { datasets: spec.datasets.map((d, i) => ({ ...d, backgroundColor: PALETTE[i % PALETTE.length] + 'aa', borderColor: PALETTE[i % PALETTE.length] })) },
            options: { maintainAspectRatio: false, plugins: { legend: { position: 'bottom', labels: { boxWidth: 10, font: { size: 11 } } } },
                scales: { x: { title: { display: true, text: spec.x_label } }, y: { title: { display: true, text: spec.y_label } } } },
        };
    } else if (spec.type === 'line') {
        const datasets = spec.datasets.map((d, i) => {
            if (d.band) return { label: d.label, data: d.data, borderColor: 'transparent', backgroundColor: 'rgba(16,185,129,0.12)', pointRadius: 0, fill: d.label.includes('lower') ? '-1' : false };
            const color = i === 0 ? '#38bdf8' : '#10b981';
            return { label: d.label, data: d.data, borderColor: color, backgroundColor: color, borderDash: d.dashed ? [6, 4] : [], tension: 0.25, pointRadius: 2, spanGaps: false };
        });
        config = { type: 'line', data: { labels: spec.labels, datasets },
            options: { maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
                plugins: { legend: { position: 'bottom', labels: { boxWidth: 10, font: { size: 11 }, filter: (item) => !item.text.includes('band') } } } } };
    } else {
        const values = spec.datasets[0].data;
        const colors = values.map((v, i) => spec.signed ? (v < 0 ? '#ef4444' : '#10b981') : PALETTE[0]);
        config = { type: 'bar',
            data: { labels: spec.labels, datasets: spec.datasets.map((d) => ({ ...d, backgroundColor: colors, borderRadius: 4, maxBarThickness: 28 })) },
            options: { maintainAspectRatio: false, indexAxis: spec.horizontal ? 'y' : 'x', plugins: { legend: { display: false } },
                scales: { x: { ticks: { font: { size: 11 }, callback: function (v) { const l = this.getLabelForValue ? this.getLabelForValue(v) : v; return typeof l === 'string' && l.length > 22 ? l.slice(0, 20) + '…' : l; } } },
                          y: { ticks: { font: { size: 11 }, callback: function (v) { const l = this.getLabelForValue ? this.getLabelForValue(v) : v; return typeof l === 'string' && l.length > 26 ? l.slice(0, 24) + '…' : l; } } } } } };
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
                    md.innerHTML = renderMarkdown(answer);
                    md.classList.add('cursor');
                }
                const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 160;
                if (nearBottom) box.scrollTop = box.scrollHeight;
            }
        }
    } catch (err) {
        if (err.name === 'AbortError') answer += '\n\n_Stopped._';
        else answer += `\n\n**Error:** ${err.message}`;
        md.innerHTML = renderMarkdown(answer);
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
