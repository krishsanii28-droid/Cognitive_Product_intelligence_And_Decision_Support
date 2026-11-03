import os
import unittest
import json
import data_manager
from graphrag import GraphRAGEngine, SimpleVectorSearch, KnowledgeGraph
from agents import AgentCoordinator

class TestProductIntelligencePlatform(unittest.TestCase):

    def setUp(self):
        # Setup files inside the data manager context
        data_manager.initialize_data_files()
        self.coordinator = AgentCoordinator()

    def test_data_manager_initialization(self):
        """Verify default JSON files are correctly generated and populated."""
        for key, path in data_manager.FILES.items():
            self.assertTrue(os.path.exists(path), f"Sample database {key}.json missing.")
            
        reviews = data_manager.load_dataset('reviews')
        self.assertGreater(len(reviews), 0, "Failed to load generated reviews.")
        self.assertEqual(reviews[0]['customer'], "Alice Smith")

    def test_simple_vector_search(self):
        """Verify vector similarity indexing logic returns exact semantic matches."""
        docs = [
            {"id": "d1", "text": "The layout is extremely clean and responsive UI."},
            {"id": "d2", "text": "Latencies on the API gateway route query are high."}
        ]
        search_engine = SimpleVectorSearch(docs)
        
        # Test query matching "layout" or "UI"
        results = search_engine.search("clean UI", top_n=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]['id'], "d1")
        
        # Test query matching "latencies"
        results_api = search_engine.search("API latencies", top_n=1)
        self.assertEqual(len(results_api), 1)
        self.assertEqual(results_api[0]['id'], "d2")

    def test_knowledge_graph_traversal(self):
        """Verify graph node linking and neighbor listings work correctly."""
        kg = KnowledgeGraph()
        kg.add_node("n1", "Product", "Suite")
        kg.add_node("n2", "Feature", "Auth")
        kg.add_edge("n1", "n2", "HAS")
        
        neighbors = kg.get_neighbors("n1")
        self.assertEqual(len(neighbors), 1)
        self.assertEqual(neighbors[0][0], "n2")
        self.assertEqual(neighbors[0][1], "HAS")

    def test_graphrag_retrieval(self):
        """Verify GraphRAGEngine correctly links retrieved vectors with graph paths."""
        engine = GraphRAGEngine()
        context = engine.query("API Performance latency")
        
        # We expect at least the API Performance feature or Bob Jones' review node to be touched
        self.assertIn("reviews", context)
        self.assertIn("competitors", context)
        self.assertIn("graph_paths", context)
        self.assertGreater(len(context["graph_paths"]), 0, "No traversal path was recorded for query.")

    def test_agent_coordinator_analysis(self):
        """Verify that the full multi-agent reasoning feed executes correctly."""
        analysis = self.coordinator.run_full_pipeline()
        
        # Check all agent logs exist
        self.assertEqual(len(analysis["feed"]), 5)
        self.assertIn("voice", analysis)
        self.assertIn("competitor", analysis)
        self.assertIn("trend", analysis)
        self.assertIn("forecast", analysis)
        self.assertIn("recommendation", analysis)
        
        # Recommendations output structure
        recs = analysis["recommendation"]["metrics"]["recommendations"]
        self.assertGreater(len(recs), 0)
        self.assertIn("title", recs[0])
        self.assertIn("priority", recs[0])

    def test_agent_qa_answering(self):
        """Verify coordinator answer query provides explainable agent Q&A feeds."""
        qa_res = self.coordinator.answer_query("Pricing compared to Synthetix")
        self.assertIn("query", qa_res)
        self.assertIn("context", qa_res)
        self.assertIn("response", qa_res)
        self.assertTrue("Competitor Intelligence Agent" in qa_res["response"])

if __name__ == '__main__':
    unittest.main()
