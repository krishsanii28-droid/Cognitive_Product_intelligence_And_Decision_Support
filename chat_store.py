"""Conversation persistence (one JSON file per chat)."""
import json
import os
import threading
import uuid
from datetime import datetime

import config

_lock = threading.Lock()


def _path(chat_id):
    if not chat_id.isalnum():
        raise ValueError('invalid chat id')
    return os.path.join(config.CHAT_DIR, f'{chat_id}.json')


def _now():
    return datetime.now().isoformat(timespec='seconds')


def create(title='New chat'):
    chat = {'id': uuid.uuid4().hex[:12], 'title': title, 'created': _now(), 'updated': _now(), 'messages': []}
    save(chat)
    return chat


def get(chat_id):
    try:
        with open(_path(chat_id), 'r', encoding='utf-8') as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):
        return None


def save(chat):
    with _lock:
        chat['updated'] = _now()
        with open(_path(chat['id']), 'w', encoding='utf-8') as f:
            json.dump(chat, f, indent=1, default=str)


def delete(chat_id):
    try:
        os.remove(_path(chat_id))
        return True
    except (FileNotFoundError, ValueError):
        return False


def list_chats():
    chats = []
    for name in os.listdir(config.CHAT_DIR):
        if name.endswith('.json'):
            chat = get(name[:-5])
            if chat:
                chats.append({'id': chat['id'], 'title': chat['title'], 'updated': chat['updated']})
    return sorted(chats, key=lambda c: c['updated'], reverse=True)
