import tempfile
import unittest
from unittest.mock import Mock

from matching_agent import MatchingAgent, demo
from rag.chunking import structure_chunks
from rag.rag_pipeline import ResumeIndex, reciprocal_rank_fusion


def vectors(texts):
    return [
        [1.0, 0.0] if "react" in t.lower() or "frontend" in t.lower() else [0.0, 1.0]
        for t in texts
    ]


class Retrieval(unittest.TestCase):
    def test_sections(self):
        rows = structure_chunks(
            "C1", "Skills: React\nProjects\n" + "x" * 1800, "C1.txt"
        )
        self.assertEqual(
            [r["section"] for r in rows], ["Skills", "Projects", "Projects"]
        )
        self.assertEqual(rows[-1]["source_file"], "C1.txt")
        self.assertEqual(len({r["chunk_id"] for r in rows}), 3)

    def test_duplicate_votes(self):
        self.assertEqual(
            reciprocal_rank_fusion([["a", "a", "b"]]),
            reciprocal_rank_fusion([["a", "b"]]),
        )

    def test_full_inventory_without_hits(self):
        results = ResumeIndex(demo()).search("unlistedtechnology")
        self.assertEqual(len(results), 100)
        self.assertFalse(any(results.values()))

    def test_chroma_hybrid_and_reuse(self):
        docs = demo()
        docs["John"] = "Skills: React\nProjects: Built React dashboards."
        agent = MatchingAgent(docs)
        embed = Mock(side_effect=vectors)
        with tempfile.TemporaryDirectory() as folder:
            agent.index.enable_vectors(folder, embed, "fixture")
            self.assertEqual(agent.index.collection.count(), 101)
            self.assertIn("John", list(agent.rag_search("frontend"))[:10])
            self.assertIn("Retrieved: John /", agent.chat("React"))
            state = agent.graph.get_state(agent.config).values
            embed.reset_mock()
            self.assertIn("John", agent.chat("compare top 10"))
            embed.assert_not_called()
            agent.chat("Increase minimum to 5 years")
            embed.assert_not_called()
            self.assertIsNone(agent.chat("done"))
            self.assertEqual(len(state["chunk_ids"]["John"]), 2)
            self.assertEqual(set(state["retrieved"]), set(docs))
            self.assertEqual(len({row["id"] for row in state["shortlist"]}), 10)
            second = ResumeIndex(docs)
            embed.reset_mock()
            second.enable_vectors(folder, embed, "fixture")
            embed.assert_not_called()
            self.assertEqual(second.search("React"), state["chunk_ids"])

    def test_updated_inventory_is_isolated(self):
        with tempfile.TemporaryDirectory() as folder:
            original = ResumeIndex({"A": "React"})
            original.enable_vectors(folder, vectors, "fixture")
            changed = ResumeIndex({"B": "Python"})
            changed.enable_vectors(folder, vectors, "fixture")
            self.assertNotEqual(original.collection.name, changed.collection.name)
            self.assertEqual(list(changed.search("Python")), ["B"])
            self.assertEqual(list(original.search("React")), ["A"])
            with self.assertRaises(ValueError):
                changed.enable_vectors(folder, vectors, "fixture", name="company_docs")

    def test_incomplete_vector_query_reranks_stored_embeddings(self):
        index = ResumeIndex({"A": "Python", "B": "React", "C": "React"})
        index.collection = Mock()
        index.collection.query.return_value = {
            "ids": [["A#0000"]],
            "distances": [[1.0]],
        }
        index.collection.get.return_value = {
            "ids": ["C#0000", "A#0000", "B#0000"],
            "embeddings": [[2, 0], [0, 1], [1, 0]],
        }
        index.last_query = None
        index.embed = Mock(side_effect=vectors)
        self.assertEqual(list(index.search("frontend")), ["B", "C", "A"])
        index.embed.assert_called_once_with(["frontend"])
