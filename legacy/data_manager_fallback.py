def generate_sample_reviews():
    return [
        {"id": 1, "customer": "Alice Smith", "feature": "Application & Feel", "rating": 5, "text": "This hair treatment goes on so smooth and makes my skin feel incredibly soft.", "sentiment": 0.95, "date": "2026-08-01", "product_title": "Scented Hair Spray", "brand": "Howard Products", "asin": "B00YQ6X8EO"},
        {"id": 2, "customer": "Bob Jones", "feature": "Scent & Fragrance", "rating": 2, "text": "The odor is offputting. Smells like charcoal mixed with chemicals.", "sentiment": -0.65, "date": "2026-08-03", "product_title": "Detox Cleanser", "brand": "Yes To", "asin": "B07PNNCSP9"},
        {"id": 3, "customer": "Pricing", "feature": "Pricing & Value", "rating": 3, "text": "Good value pack, but a little expensive compared to other drugstore brands.", "sentiment": -0.1, "date": "2026-08-04", "product_title": "Leather Conditioner", "brand": "Howard Products", "asin": "B01CUPMQZE"},
        {"id": 4, "customer": "David Miller", "feature": "Application & Feel", "rating": 4, "text": "A bit greasy on application, but dries quickly and works really fine.", "sentiment": 0.5, "date": "2026-08-05", "product_title": "Charcoal Cleanser", "brand": "Yes To", "asin": "B076WQZGPM"},
        {"id": 5, "customer": "Eva Green", "feature": "Ingredients & Safety", "rating": 5, "text": "All natural ingredients. No skin irritation or redness at all.", "sentiment": 0.9, "date": "2026-08-06", "product_title": "Organic Cleanser", "brand": "Yes To", "asin": "B07PNNCSP9"}
    ]

def generate_sample_competitors():
    return [
        {"competitor": "Self (Our Platform)", "product": "Yes To Detox Cleanser", "price": 19.99, "main_feature": "Scent & Fragrance", "rating": 4.5, "market_share": 35.0},
        {"competitor": "Howard Products", "product": "Leather Spray Pack", "price": 24.99, "main_feature": "Application & Feel", "rating": 4.8, "market_share": 25.0},
        {"competitor": "Brand 3", "product": "Generic Oil Conditioner", "price": 14.99, "main_feature": "Application & Feel", "rating": 3.9, "market_share": 18.0}
    ]

def generate_sample_trends():
    return [
        {"trend": "Organic Scent Formula", "date": "2026-08-01", "keywords": ["scent", "beauty", "care"], "volume": 320, "impact": 8},
        {"trend": "Organic Charcoal Formula", "date": "2026-08-01", "keywords": ["charcoal", "beauty", "care"], "volume": 180, "impact": 6}
    ]

def generate_sample_sales():
    return [
        {"month": "2026-05", "revenue": 12000, "units_sold": 400, "active_customers": 380, "churn_rate": 0.025},
        {"month": "2026-06", "revenue": 14500, "units_sold": 480, "active_customers": 450, "churn_rate": 0.021},
        {"month": "2026-07", "revenue": 16000, "units_sold": 530, "active_customers": 490, "churn_rate": 0.018},
        {"month": "2026-08", "revenue": 18500, "units_sold": 600, "active_customers": 550, "churn_rate": 0.015}
    ]

def generate_fallbacks():
    return {
        'reviews': generate_sample_reviews(),
        'competitors': generate_sample_competitors(),
        'trends': generate_sample_trends(),
        'sales': generate_sample_sales()
    }
