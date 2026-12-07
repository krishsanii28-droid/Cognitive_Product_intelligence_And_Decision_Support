"""Shared helpers for the NICEDT-2027 revision experiments.

All experiments run on the unchanged paper-version code (branch paper-nicedt-2027) and the same
registered datasets the app loads (data/registry.json: the 10,000-review / 10,000-product
All Beauty sample). Nothing in the application code or data is modified.
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results')
os.makedirs(RESULTS, exist_ok=True)


def build_kb():
    import ingest
    from knowledge import KnowledgeBase
    entries = [e for e in ingest.load_registry() if e['status'] == 'ready']
    t = time.perf_counter()
    kb = KnowledgeBase().build(entries, progress=lambda m: None)
    return kb, round(time.perf_counter() - t, 2)


def gemini_json(model, system, user, max_wait_hours=30):
    """One JSON-mode Gemini call at temperature 0. When the free-tier daily quota is used up it waits
    (checking every 15 minutes) until the quota resets instead of failing; other errors back off and retry."""
    import re
    from google import genai
    from google.genai import types
    import config
    # 5-minute limit per request: dropped connections otherwise hang the run indefinitely
    client = genai.Client(api_key=config.GEMINI_API_KEY, http_options=types.HttpOptions(timeout=300_000))
    cfg = types.GenerateContentConfig(system_instruction=system, temperature=0.0, response_mime_type='application/json')
    deadline = time.time() + max_wait_hours * 3600
    errors = 0
    while time.time() < deadline:
        try:
            r = client.models.generate_content(model=model, contents=user, config=cfg)
            return json.loads(re.sub(r'^```(json)?|```$', '', (r.text or '').strip()).strip())
        except Exception as e:
            msg = str(e)
            if '402' in msg or 'prepayment' in msg.lower():
                raise SystemExit('The project behind GEMINI_API_KEY has prepaid billing with no credit (402). '
                                 'Remove billing from that project to return to the free tier, or add credit.')
            if 'PerDay' in msg:
                print(time.strftime('%H:%M'), 'daily quota used up; waiting 15 min', flush=True)
                time.sleep(900)
                continue
            errors += 1
            print(time.strftime('%H:%M'), 'retry', errors, type(e).__name__, msg[:160], flush=True)
            if errors >= 6:
                return None
            time.sleep(30 * errors)
    return None


def save_json(name, obj):
    path = os.path.join(RESULTS, name)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
    print('saved', os.path.relpath(path, ROOT))
    return path
