"""Flask server for the Cognitive Product Intelligence chat platform."""
import json
import logging
import os
import shutil
import threading
import traceback

from flask import Flask, Response, jsonify, render_template, request, stream_with_context

import chat_store
import config
import ingest
from agents import AgentCoordinator
from knowledge import KnowledgeBase
from llm import GeminiLLM

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
log = logging.getLogger('app')

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 ** 3  # 2 GB uploads

ALLOWED_EXT = ('.csv', '.tsv', '.json', '.jsonl', '.xlsx', '.xls', '.txt')


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def load_settings():
    try:
        with open(config.SETTINGS_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):
        return {'focus_brand': None}


def save_settings(settings):
    with open(config.SETTINGS_PATH, 'w', encoding='utf-8') as f:
        json.dump(settings, f, indent=2)


# ---------------------------------------------------------------------------
# Knowledge-base builds run in a background thread
# ---------------------------------------------------------------------------

class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = {'state': 'empty', 'message': 'No datasets loaded yet.'}
        self.coordinator = None
        self.kb = None
        self.llm = GeminiLLM()
        self._pending = False
        self._thread = None

    def status(self):
        s = dict(self.state)
        s['llm'] = self.llm.status()
        s['summary'] = self.kb.summary() if self.kb else None
        return s

    def rebuild(self):
        """Request a rebuild; coalesces requests made while a build is running."""
        with self.lock:
            if self._thread and self._thread.is_alive():
                self._pending = True
                return
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def _progress(self, msg):
        log.info(msg)
        self.state = {'state': 'building', 'message': msg}

    def _run(self):
        while True:
            try:
                self._build_once()
            except Exception as e:
                log.error('Build failed: %s', traceback.format_exc())
                self.state = {'state': 'error', 'message': f'{type(e).__name__}: {e}'}
            with self.lock:
                if not self._pending:
                    return
                self._pending = False

    def _build_once(self):
        entries = ingest.load_registry()
        # Parse new datasets first; joinable keys from already-parsed datasets are kept when sampling
        for e in entries:
            if e['status'] in ('pending', 'error'):
                self._progress(f"Parsing {e['name']}")
                try:
                    ingest.ingest_entry(e, preferred_keys=ingest.collect_key_values(exclude_id=e['id']))
                except Exception as ex:
                    log.error('Ingest failed for %s: %s', e['name'], ex)
                    ingest.update_entry(e['id'], status='error', error=f'{type(ex).__name__}: {ex}')
        entries = [e for e in ingest.load_registry() if e['status'] == 'ready']
        if not entries:
            self.kb, self.coordinator = None, None
            self.state = {'state': 'empty', 'message': 'No datasets loaded yet. Upload a file to begin.'}
            return
        kb = KnowledgeBase().build(entries, progress=self._progress, llm=self.llm)
        self.kb = kb
        self.coordinator = AgentCoordinator(kb, self.llm, load_settings)
        # Warm the agent analyses so the first chat answer is fast
        for key in ('voice', 'competitor', 'trend', 'forecast', 'recommendation'):
            self._progress(f'Running {self.coordinator.agents[key].name}')
            self.coordinator.analysis(key)
        self.state = {'state': 'ready', 'message': 'Knowledge base ready.'}


engine = Engine()


def load_samples():
    for name in sorted(os.listdir(config.SAMPLE_DIR)):
        path = os.path.join(config.SAMPLE_DIR, name)
        if os.path.isfile(path):
            ingest.register_file(path, original_name=name)


# ---------------------------------------------------------------------------
# Pages & status
# ---------------------------------------------------------------------------

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/status')
def status():
    return jsonify(engine.status())


@app.route('/api/agents')
def agents():
    if engine.coordinator:
        return jsonify(engine.coordinator.agent_list())
    from agents import AGENT_CLASSES
    return jsonify([{'key': 'auto', 'name': 'Auto (all agents collaborate)', 'icon': 'fa-wand-magic-sparkles',
                     'description': 'Routes your question to the right specialist agents'}] +
                   [{'key': c.key, 'name': c.name, 'icon': c.icon, 'description': c.description} for c in AGENT_CLASSES])


@app.route('/api/topics')
def topics():
    """The review groups with their readable names, typical reviews and sentiment split."""
    kb = engine.kb
    if not kb:
        return jsonify({'topics': [], 'source': None})
    items = sorted(kb.topic_info.values(), key=lambda t: -t['reviews'])
    return jsonify({'topics': items, 'source': kb.topic_source})


@app.route('/api/settings', methods=['GET', 'POST'])
def settings():
    if request.method == 'POST':
        s = load_settings()
        body = request.get_json() or {}
        if 'focus_brand' in body:
            s['focus_brand'] = body['focus_brand'] or None
        save_settings(s)
    s = load_settings()
    s['brands'] = engine.kb.brands() if engine.kb else []
    return jsonify(s)


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

@app.route('/api/datasets', methods=['GET'])
def list_datasets():
    return jsonify({'datasets': ingest.load_registry(), 'kinds': ingest.KINDS, 'roles': list(ingest.ROLES)})


@app.route('/api/datasets', methods=['POST'])
def upload_datasets():
    files = request.files.getlist('files') or request.files.getlist('file')
    if not files:
        return jsonify({'error': 'No file uploaded'}), 400
    added = []
    for f in files:
        name = os.path.basename(f.filename or '')
        if not name:
            continue
        if not name.lower().endswith(ALLOWED_EXT) and 'json' not in name.lower():
            return jsonify({'error': f'Unsupported file type: {name}. Use CSV, TSV, JSON, JSONL or Excel.'}), 400
        tmp = os.path.join(config.UPLOAD_DIR, f'_incoming_{os.getpid()}_{threading.get_ident()}')
        f.save(tmp)
        entry = ingest.register_file(tmp, original_name=name)
        os.remove(tmp)
        added.append(entry)
    engine.rebuild()
    return jsonify({'added': added})


@app.route('/api/datasets/<ds_id>', methods=['DELETE'])
def delete_dataset(ds_id):
    if not ingest.remove_dataset(ds_id):
        return jsonify({'error': 'Dataset not found'}), 404
    engine.rebuild()
    return jsonify({'ok': True})


@app.route('/api/datasets/<ds_id>', methods=['PATCH'])
def override_dataset(ds_id):
    body = request.get_json() or {}
    try:
        ingest.apply_override(ds_id, kind=body.get('kind'), roles=body.get('roles'))
    except KeyError:
        return jsonify({'error': 'Dataset not found'}), 404
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    ingest.update_entry(ds_id, status='pending')  # re-parse with the corrected schema
    engine.rebuild()
    return jsonify({'ok': True})


@app.route('/api/datasets/reset', methods=['POST'])
def reset_datasets():
    for e in ingest.load_registry():
        ingest.remove_dataset(e['id'])
    shutil.rmtree(config.CACHE_DIR, ignore_errors=True)
    os.makedirs(config.CACHE_DIR, exist_ok=True)
    save_settings({'focus_brand': None})
    load_samples()
    engine.rebuild()
    return jsonify({'ok': True})


# ---------------------------------------------------------------------------
# Chats
# ---------------------------------------------------------------------------

@app.route('/api/chats', methods=['GET'])
def chats():
    return jsonify(chat_store.list_chats())


@app.route('/api/chats', methods=['POST'])
def new_chat():
    return jsonify(chat_store.create())


@app.route('/api/chats/<chat_id>', methods=['GET'])
def get_chat(chat_id):
    chat = chat_store.get(chat_id)
    return (jsonify(chat), 200) if chat else (jsonify({'error': 'Chat not found'}), 404)


@app.route('/api/chats/<chat_id>', methods=['DELETE'])
def delete_chat(chat_id):
    return jsonify({'ok': chat_store.delete(chat_id)})


def _sse(event, data):
    return f'event: {event}\ndata: {json.dumps(data, default=str)}\n\n'


@app.route('/api/chats/<chat_id>/messages', methods=['POST'])
def send_message(chat_id):
    chat = chat_store.get(chat_id)
    if not chat:
        return jsonify({'error': 'Chat not found'}), 404
    body = request.get_json() or {}
    question = (body.get('message') or '').strip()
    agent_key = body.get('agent') or 'auto'
    if not question:
        return jsonify({'error': 'Message is empty'}), 400
    coordinator = engine.coordinator
    if not coordinator or engine.state['state'] != 'ready':
        return jsonify({'error': f"Knowledge base not ready: {engine.state['message']}"}), 409
    if agent_key != 'auto' and agent_key not in coordinator.agents:
        return jsonify({'error': f'Unknown agent {agent_key}'}), 400

    history = [{'role': m['role'], 'content': m['content']} for m in chat['messages']]
    chat['messages'].append({'role': 'user', 'content': question, 'agent': agent_key})
    if chat['title'] == 'New chat':
        chat['title'] = question[:60]
    chat_store.save(chat)

    def generate():
        answer, meta = [], {}
        try:
            for event, payload in coordinator.respond(question, agent_key, history):
                if event == 'meta':
                    meta = payload
                elif event == 'citations':
                    meta['citation_check'] = payload
                elif event == 'token':
                    answer.append(payload)
                yield _sse(event, payload)
        except Exception as e:
            log.error('Answer failed: %s', traceback.format_exc())
            msg = f'\n\n**Error while answering:** {type(e).__name__}: {e}'
            answer.append(msg)
            yield _sse('token', msg)
            yield _sse('done', {})
        finally:
            chat['messages'].append({'role': 'assistant', 'content': ''.join(answer), 'agent': agent_key, 'meta': meta})
            chat_store.save(chat)

    return Response(stream_with_context(generate()), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})


def start():
    if not ingest.load_registry():
        load_samples()
    engine.rebuild()


if __name__ == '__main__':
    start()
    app.run(debug=False, port=5000, threaded=True)
