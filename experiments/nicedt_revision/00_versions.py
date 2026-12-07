"""A5: exact library / model versions of the environment the experiments ran in (venv2, the PyCharm interpreter).
Output: results/00_versions.json
"""
import importlib.metadata as md
import platform
import subprocess

from common import save_json

import config

PKGS = ['networkx', 'faiss-cpu', 'sentence-transformers', 'transformers', 'torch', 'vaderSentiment', 'prophet',
        'cmdstanpy', 'xgboost', 'scikit-learn', 'pandas', 'numpy', 'Flask', 'google-genai']
cpu = ''
try:
    cpu = subprocess.run(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_Processor).Name'],
                         capture_output=True, text=True, timeout=60).stdout.strip()
    ram = subprocess.run(['powershell', '-NoProfile', '-Command',
                          '[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)'],
                         capture_output=True, text=True, timeout=60).stdout.strip()
    osname = subprocess.run(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_OperatingSystem).Caption'],
                            capture_output=True, text=True, timeout=60).stdout.strip()
except Exception:
    ram = osname = ''
save_json('00_versions.json', {
    'python': platform.python_version(),
    'os': osname or f'{platform.system()} {platform.version()}', 'cpu': cpu, 'ram_gb': ram,
    'packages': {p: md.version(p) for p in PKGS},
    'llm': {'provider': 'Google Gemini API (google-genai SDK)', 'model': config.GEMINI_MODEL,
            'answer_temperature': 0.3, 'source': 'llm.py GeminiLLM.stream default; model from .env GEMINI_MODEL'},
    'embedding_model': config.EMBEDDING_MODEL, 'embedding_dim': 384, 'embed_max_tokens': config.EMBED_MAX_TOKENS,
    'max_rows_per_file': config.MAX_ROWS, 'forecast_horizon_months': config.FORECAST_HORIZON,
    'random_seeds': {'reservoir_sampling': 42, 'kmeans': 42, 'xgboost': 42, 'churn_train_test_split': 42,
                     'synthetic_test_data': 7},
})
