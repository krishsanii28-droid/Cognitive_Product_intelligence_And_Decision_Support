import os
import json
from datetime import datetime, timedelta

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# File names the user might place in the directory
FILES = {
    'reviews': os.path.join(BASE_DIR, 'reviews.json'),
    'competitors': os.path.join(BASE_DIR, 'competitors.json'),
    'trends': os.path.join(BASE_DIR, 'trends.json'),
    'sales': os.path.join(BASE_DIR, 'sales.json')
}

def generate_sample_reviews():
    return [
        {"id": 1, "customer": "Alice Smith", "feature": "User Interface", "rating": 5, "text": "The new layout is extremely clean and intuitive. I can find everything in two clicks!", "sentiment": 0.95, "date": "2026-08-01"},
        {"id": 2, "customer": "Bob Jones", "feature": "API Performance", "rating": 2, "text": "API response times have degraded signficantly since the last release. High latency on query endpoints.", "sentiment": -0.65, "date": "2026-08-03"},
        {"id": 3, "customer": "Charlie Brown", "feature": "Pricing", "rating": 3, "text": "Decent feature set, but the tier changes make it expensive for small startups.", "sentiment": -0.1, "date": "2026-08-04"},
        {"id": 4, "customer": "David Miller", "feature": "User Interface", "rating": 4, "text": "Good visuals but sometimes sluggish on mobile browsers. Desktop version is superb.", "sentiment": 0.5, "date": "2026-08-05"},
        {"id": 5, "customer": "Eva Green", "feature": "Integrations", "rating": 5, "text": "Slack and Teams integrations work flawlessly. Huge time saver for our product team.", "sentiment": 0.9, "date": "2026-08-06"},
        {"id": 6, "customer": "Frank Castle", "feature": "Customer Support", "rating": 1, "text": "Waited 3 days for a simple ticket resolution. Support team was unresponsive.", "sentiment": -0.85, "date": "2026-08-07"},
        {"id": 7, "customer": "Grace Hopper", "feature": "API Performance", "rating": 5, "text": "Webhooks are incredibly reliable. Rebuilt our ingestion pipeline on top of them.", "sentiment": 0.8, "date": "2026-08-08"},
        {"id": 8, "customer": "Henry Cavill", "feature": "Security", "rating": 4, "text": "SAML and SSO authentication setups are easy to configure, though documentation could be cleaner.", "sentiment": 0.4, "date": "2026-08-09"}
    ]

def generate_sample_competitors():
    return [
        {"competitor": "Synthetix Corp", "product": "SyncSuite Pro", "price": 120, "main_feature": "AI-Powered Autocompletion", "rating": 4.2, "market_share": 25.0},
        {"competitor": "Acuity Analytics", "product": "Acuity PM", "price": 85, "main_feature": "Advanced Cohort Analysis", "rating": 3.9, "market_share": 18.5},
        {"competitor": "NexusFlow", "product": "NexusFlow Prime", "price": 150, "main_feature": "Real-time Stream Integration", "rating": 4.6, "market_share": 12.0},
        {"competitor": "Self (Our Platform)", "product": "Cognitive Intel Suite", "price": 99, "main_feature": "Multi-agent Reasoning & GraphRAG", "rating": 4.4, "market_share": 15.5}
    ]

def generate_sample_trends():
    return [
        {"trend": "Low-Code Integrations", "date": "2026-07-01", "keywords": ["low-code", "no-code", "integration"], "volume": 12500, "impact": 8},
        {"trend": "Privacy-First Analytics", "date": "2026-07-15", "keywords": ["GDPR", "privacy", "zero-knowledge"], "volume": 9800, "impact": 9},
        {"trend": "Generative Reporting", "date": "2026-08-01", "keywords": ["AI report", "LLM dashboard", "conversational analytics"], "volume": 24000, "impact": 10},
        {"trend": "Real-Time Collaboration", "date": "2026-08-10", "keywords": ["multiplayer edit", "live feed", "team spaces"], "volume": 11200, "impact": 7}
    ]

def generate_sample_sales():
    return [
        {"month": "2025-09", "revenue": 45000, "units_sold": 450, "active_customers": 400, "churn_rate": 0.035},
        {"month": "2025-10", "revenue": 48000, "units_sold": 480, "active_customers": 420, "churn_rate": 0.030},
        {"month": "2025-11", "revenue": 52000, "units_sold": 520, "active_customers": 450, "churn_rate": 0.028},
        {"month": "2025-12", "revenue": 50000, "units_sold": 500, "active_customers": 460, "churn_rate": 0.045},
        {"month": "2026-01", "revenue": 55000, "units_sold": 550, "active_customers": 490, "churn_rate": 0.025},
        {"month": "2026-02", "revenue": 58000, "units_sold": 580, "active_customers": 520, "churn_rate": 0.022},
        {"month": "2026-03", "revenue": 62000, "units_sold": 620, "active_customers": 550, "churn_rate": 0.020},
        {"month": "2026-04", "revenue": 60000, "units_sold": 600, "active_customers": 560, "churn_rate": 0.038},
        {"month": "2026-05", "revenue": 65000, "units_sold": 650, "active_customers": 600, "churn_rate": 0.024},
        {"month": "2026-06", "revenue": 70000, "units_sold": 700, "active_customers": 640, "churn_rate": 0.021},
        {"month": "2026-07", "revenue": 72000, "units_sold": 720, "active_customers": 670, "churn_rate": 0.019},
        {"month": "2026-08", "revenue": 75000, "units_sold": 750, "active_customers": 700, "churn_rate": 0.018}
    ]

def initialize_data_files():
    """Create sample JSON files if they do not exist."""
    generators = {
        'reviews': generate_sample_reviews,
        'competitors': generate_sample_competitors,
        'trends': generate_sample_trends,
        'sales': generate_sample_sales
    }
    
    for key, path in FILES.items():
        if not os.path.exists(path):
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(generators[key](), f, indent=4)

def load_dataset(dataset_name):
    """Load a specific dataset, or fallback to generated values."""
    initialize_data_files()
    path = FILES.get(dataset_name)
    if not path or not os.path.exists(path):
        return []
    
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading {dataset_name} JSON file: {e}")
        generators = {
            'reviews': generate_sample_reviews,
            'competitors': generate_sample_competitors,
            'trends': generate_sample_trends,
            'sales': generate_sample_sales
        }
        return generators[dataset_name]()

def save_dataset(dataset_name, data):
    """Save user-uploaded or modified data to the correct file path."""
    path = FILES.get(dataset_name)
    if not path:
        return False
    try:
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=4)
        return True
    except Exception as e:
        print(f"Error saving {dataset_name} JSON: {e}")
        return False
