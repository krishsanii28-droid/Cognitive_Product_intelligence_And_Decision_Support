"""Central configuration. Values can be overridden with environment variables or a .env file."""
import os

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env'))
except ImportError:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get('CPI_DATA_DIR') or os.path.join(BASE_DIR, 'data')
UPLOAD_DIR = os.path.join(DATA_DIR, 'uploads')
PROCESSED_DIR = os.path.join(DATA_DIR, 'processed')
CACHE_DIR = os.path.join(DATA_DIR, 'cache')
CHAT_DIR = os.path.join(DATA_DIR, 'chats')
REGISTRY_PATH = os.path.join(DATA_DIR, 'registry.json')
SETTINGS_PATH = os.path.join(DATA_DIR, 'settings.json')
SAMPLE_DIR = os.path.join(BASE_DIR, 'sample_data')

for _d in (DATA_DIR, UPLOAD_DIR, PROCESSED_DIR, CACHE_DIR, CHAT_DIR):
    os.makedirs(_d, exist_ok=True)

# Large files are sampled down to this many rows per dataset at ingestion time.
MAX_ROWS = int(os.environ.get('MAX_ROWS', '10000'))

# LLM (Google Gemini)
GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')
GEMINI_MODEL = os.environ.get('GEMINI_MODEL', 'gemini-2.5-flash')

# Local sentence-transformers embedding model
EMBEDDING_MODEL = os.environ.get('EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
EMBED_MAX_TOKENS = int(os.environ.get('EMBED_MAX_TOKENS', '128'))

# Forecast horizon in periods (months)
FORECAST_HORIZON = int(os.environ.get('FORECAST_HORIZON', '3'))
