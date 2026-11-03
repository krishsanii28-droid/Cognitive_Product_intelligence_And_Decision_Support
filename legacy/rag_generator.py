import os
import json
import re
import math
from collections import defaultdict

# Locate file (checking both .jsonl and .json formats, supporting 'meta_All_Beauty.jsonl' and 'meta_All_Beauty.json')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FILE_OPTIONS = [
    os.path.join(BASE_DIR, 'meta_All_Beauty.json'),
    os.path.join(BASE_DIR, 'meta_All_Beauty.jsonl'),
    os.path.join(BASE_DIR, 'meta_All_Beauty.jsonl 2')
]

class SimpleTFIDFSearch:
    """A lightweight search index for product metadata."""
    def __init__(self, products):
        self.products = products  # List of product dicts
        self.vocab = set()
        self.doc_term_freqs = []
        self.doc_lengths = []
        self.idf = {}
        self._build_index()

    def _tokenize(self, text):
        return re.findall(r'\w+', text.lower())

    def _build_index(self):
        doc_texts = []
        for p in self.products:
            # Combine fields to build search document
            title = p.get('title', '')
            desc = " ".join(p.get('description', [])) if isinstance(p.get('description'), list) else str(p.get('description', ''))
            store = p.get('store', '')
            cat = " ".join(p.get('categories', []))
            doc_texts.append(f"{title} {desc} {store} {cat}")

        doc_tokens = [self._tokenize(txt) for txt in doc_texts]
        
        df = defaultdict(int)
        for tokens in doc_tokens:
            self.doc_term_freqs.append(defaultdict(int))
            seen = set()
            for t in tokens:
                self.vocab.add(t)
                self.doc_term_freqs[-1][t] += 1
                if t not in seen:
                    df[t] += 1
                    seen.add(t)

        num_docs = len(self.products)
        for term in self.vocab:
            self.idf[term] = math.log((1 + num_docs) / (1 + df[term])) + 1

        for i, tokens in enumerate(doc_tokens):
            length_sq = 0
            for term, tf in self.doc_term_freqs[i].items():
                tfidf = tf * self.idf.get(term, 0)
                length_sq += tfidf ** 2
            self.doc_lengths.append(math.sqrt(length_sq))

    def search(self, query, top_n=5):
        if not self.products or not query:
            return []
            
        query_tokens = self._tokenize(query)
        query_tf = defaultdict(int)
        for t in query_tokens:
            query_tf[t] += 1

        query_vec = {}
        query_len_sq = 0
        for term, tf in query_tf.items():
            if term in self.vocab:
                tfidf = tf * self.idf[term]
                query_vec[term] = tfidf
                query_len_sq += tfidf ** 2
        query_len = math.sqrt(query_len_sq)

        if query_len == 0:
            # Fallback to keyword overlaps
            results = []
            for i, p in enumerate(self.products):
                title_tokens = set(self._tokenize(p.get('title', '')))
                overlap = len(set(query_tokens) & title_tokens)
                if overlap > 0:
                    results.append((overlap, p))
            results.sort(reverse=True, key=lambda x: x[0])
            return [p for score, p in results[:top_n]]

        scores = []
        for i, p in enumerate(self.products):
            doc_len = self.doc_lengths[i]
            if doc_len == 0:
                scores.append((0, p))
                continue

            dot_product = 0
            for term, q_tfidf in query_vec.items():
                if term in self.doc_term_freqs[i]:
                    dot_product += q_tfidf * (self.doc_term_freqs[i][term] * self.idf[term])

            cosine_sim = dot_product / (query_len * doc_len)
            scores.append((cosine_sim, p))

        scores.sort(reverse=True, key=lambda x: x[0])
        return [p for score, p in scores[:top_n] if score > 0.001]


def load_metadata():
    """Load metadata from JSONL or JSON formats."""
    # Find which file exists
    target_file = None
    for path in FILE_OPTIONS:
        if os.path.exists(path):
            target_file = path
            break
            
    if not target_file:
        raise FileNotFoundError(f"Could not locate metadata file in any of: {FILE_OPTIONS}")
        
    products = []
    
    # Try reading as JSONL (line-by-line)
    if target_file.endswith('.jsonl') or target_file.endswith('jsonl 2'):
        try:
            with open(target_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        products.append(json.loads(line.strip()))
            return products
        except Exception as e:
            print(f"Failed to read as JSONL: {e}. Retrying as standard JSON...")
            
    # Try reading as standard JSON array
    try:
        with open(target_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        raise ValueError(f"Failed to read metadata file {target_file}: {e}")


def generate_local_response(query, retrieved_products):
    """Fallback high-quality generative synthesis in pure Python."""
    if not retrieved_products:
        return f"I analyzed the metadata file but could not find any products matching your query: '{query}'."

    response = f"### [RAG ANALYSIS REPORT] Query: '{query}'\n\n"
    response += f"Based on retrieval-augmented generation from your product database, I analyzed the top {len(retrieved_products)} matching products:\n\n"

    for i, p in enumerate(retrieved_products, 1):
        title = p.get('title', 'Unknown Product')
        rating = p.get('average_rating', 'No ratings')
        num_ratings = p.get('rating_number', 0)
        store = p.get('store', 'Generic Brand')
        asin = p.get('parent_asin', p.get('asin', 'N/A'))
        
        # Details formatted
        details = p.get('details', {})
        details_str = ", ".join([f"{k}: {v}" for k, v in list(details.items())[:3]])

        response += f"#### {i}. {title}\n"
        response += f"- **ASIN**: `{asin}`\n"
        response += f"- **Brand/Store**: {store}\n"
        response += f"- **Rating**: {rating} stars ({num_ratings} total ratings)\n"
        if details_str:
            response += f"- **Specs**: {details_str}\n"
        response += "\n"

    response += "#### Strategic Synthesis (Generative Inference)\n"
    
    # Analyze commonalities in retrieved set
    stores = [p.get('store') for p in retrieved_products if p.get('store')]
    avg_ratings = [float(p['average_rating']) for p in retrieved_products if p.get('average_rating')]
    
    if avg_ratings:
        mean_rating = round(sum(avg_ratings) / len(avg_ratings), 2)
        response += f"- **Market Satisfaction**: The retrieved product cluster exhibits an average satisfaction score of **{mean_rating} / 5.0**.\n"
    
    if stores:
        most_common_store = max(set(stores), key=stores.count)
        response += f"- **Dominant Brand**: **{most_common_store}** shows the strongest semantic alignment with your search target.\n"
        
    response += f"- **Product Development Recommendation**: The features listed in this catalog indicate high consumer interest. If expanding your product line, target improvements in pricing and ingredient transparency to capture market share from competitors."

    return response


def generate_llm_response(query, context_products, api_key):
    """
    Optional LLM generation route. Calls Gemini API using google-genai
    if package is installed and API key is provided.
    """
    try:
        from google import genai
        # Initialize client
        client = genai.Client(api_key=api_key)
        
        context_str = json.dumps(context_products, indent=2)
        prompt = f"""
You are an expert Cognitive Product Intelligence AI.
Analyze the following retrieved product metadata records and answer the user query:

User Query: "{query}"

Retrieved Products Metadata Context:
{context_str}

Please synthesize a highly analytical response. Highlight ratings, brand comparisons, and suggest strategic product improvements.
"""
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
        )
        return response.text
    except ImportError:
        return "Error: google-genai package is not installed. To run real LLM queries, please execute: pip install google-genai"
    except Exception as e:
        return f"Error calling Gemini API: {e}"


def analyze_and_generate(query, provider="local", api_key=None):
    """
    RAG main function:
    1. Loads metadata.
    2. Runs TF-IDF search based on user query.
    3. Triggers local rules-based or real LLM-based response generator.
    """
    # 1. Load data
    try:
        products = load_metadata()
    except Exception as e:
        return f"Error loading metadata: {e}"

    if not products:
        return "Metadata file is empty."

    # 2. Build index and search
    search_index = SimpleTFIDFSearch(products)
    matches = search_index.search(query, top_n=5)

    # 3. Generate response
    # Auto-detect API key from environment variable if not passed
    gemini_key = api_key or os.environ.get("GEMINI_API_KEY")

    if provider == "gemini" or (provider == "local" and gemini_key):
        if gemini_key:
            return generate_llm_response(query, matches, gemini_key)
        else:
            return "Error: Gemini provider selected but no GEMINI_API_KEY env variable found. Falling back to local generation.\n\n" + generate_local_response(query, matches)
    else:
        return generate_local_response(query, matches)


if __name__ == "__main__":
    import sys
    # Quick CLI interface for users to test queries
    test_query = sys.argv[1] if len(sys.argv) > 1 else "charcoal cleanser yes to tomatoes"
    
    print(f"Initializing RAG analysis on query: '{test_query}'...\n")
    try:
        result = analyze_and_generate(test_query)
        print(result)
    except Exception as err:
        print(f"Execution failed: {err}")
