import unittest
from importlib.util import find_spec
from unittest.mock import patch

from matching_agent import MatchingAgent, demo, extract_requirements


class Conversations(unittest.TestCase):
    def setUp(self):
        self.agent = MatchingAgent(demo())

    def ask(self, query):
        result = self.agent.chat(query)
        self.state = self.agent.graph.get_state(self.agent.config).values
        return result

    def test_compare(self):
        self.ask("Find me candidates with React and 3+ years experience")
        self.assertEqual(len(self.state["shortlist"]), 10)
        self.assertEqual(len(self.state["retrieved"]), 100)
        self.assertEqual(
            self.ask("Compare the top 3 matches side by side")
            .splitlines()[0]
            .count("|"),
            3,
        )
        self.assertEqual(len(self.state["history"]), 4)

    def test_why(self):
        self.ask("React required, nice-to-have TypeScript")
        self.assertIn(
            "John ranks above Jane", self.ask("Why did John rank higher than Jane?")
        )

    def test_raise_minimum(self):
        self.ask("React and 3 years")
        self.assertIn("Jane #2 →", self.ask("increase to 5+ years"))
        self.assertEqual(self.state["shortlist"][0]["id"], "John")

    def test_change_priority(self):
        self.ask("React")
        self.ask("require AWS")
        self.assertIn("aws", self.state["requirements"]["must"])
        self.ask("make AWS optional")
        self.assertEqual(self.state["requirements"]["nice"], ["aws"])
        self.ask("remove AWS")
        self.assertEqual(self.state["requirements"]["must"], ["react"])

    def test_questions(self):
        self.assertIn("Borderline", self.ask("React and TypeScript and 3 years"))
        self.assertIn("typescript", self.ask("Generate interview questions for Jane"))
        self.assertIn("Specify", self.ask("Interview questions for unknown"))

    def test_reset(self):
        self.ask("React and 3 years")
        self.ask("Find Python developers")
        self.assertEqual(self.state["requirements"], extract_requirements("Python"))
        self.assertIn("supported skill", self.ask("something else"))

    @unittest.skipUnless(find_spec("langgraph"), "LangGraph unavailable")
    def test_interrupt_resume(self):
        self.assertIn("Screened 100", self.agent.chat("React"))
        graph = self.agent.graph
        config = self.agent.config
        initial = graph.get_state(config).values
        self.assertEqual(len(initial["shortlist"]), 10)

        with patch.object(
            self.agent, "rag_search", wraps=self.agent.rag_search
        ) as search:
            self.assertIn("Jane", self.agent.chat("compare top 3"))
            search.assert_not_called()
            self.assertIn("Minimum years 5", self.agent.chat("require 5 years"))
            search.assert_called_once()

        updated = graph.get_state(config).values
        self.assertEqual(updated["requirements"]["must"], ["react"])
        self.assertEqual(updated["requirements"]["years"], 5)
        self.assertEqual(len(updated["history"]), 6)
        self.assertIsNone(self.agent.chat("done"))
        self.assertEqual(graph.get_state(config).next, ())

    def test_project_example_beats_longer_skill_list(self):
        self.agent = MatchingAgent(
            {"A": "Skills include React, Java, Python and SQL. Built React apps."}
        )
        self.ask("React")
        self.assertEqual(self.state["shortlist"][0]["examples"], ["react"])

    def test_replacement_search_rechecks_every_resume(self):
        profiles = {f"Dev{i}": "React" for i in range(10)}
        self.agent = MatchingAgent({**profiles, "Analyst": "SQL"})
        self.ask("React")
        self.assertIn("Analyst entered at #1", self.ask("Find SQL developers"))

    def test_negated_skill(self):
        self.agent = MatchingAgent({"A": "No React experience."})
        self.ask("React")
        self.assertEqual(self.state["shortlist"][0]["gaps"], ["react"])

    def test_report_uses_supplied_state(self):
        self.ask("React")
        saved = dict(self.state)
        self.ask("Find Python developers")
        result = self.agent.report(
            {**saved, "query": "compare top 3", "action": "inspect"}
        )
        self.assertIn("Jane", result["answer"])
        self.assertIn("John", result["answer"])

    @unittest.skipUnless(find_spec("langgraph"), "LangGraph unavailable")
    def test_restore_and_isolate_threads(self):
        self.agent.chat("React")
        saver = self.agent.checkpointer
        other = MatchingAgent(demo(), thread_id="second", checkpointer=saver)
        self.assertIn("Start with a job description", other.chat("compare top 3"))
        other.chat("Find Python developers")

        restored = MatchingAgent(demo(), thread_id="screening", checkpointer=saver)
        with patch.object(restored, "rag_search") as search:
            self.assertIn("Jane", restored.chat("compare top 3"))
            self.assertIn("John", restored.compare_candidates(["Jane", "John"]))
            search.assert_not_called()
        self.assertEqual(
            other.graph.get_state(other.config).values["requirements"]["must"],
            ["python"],
        )
        self.assertIsNone(restored.chat("done"))
        with self.assertRaises(RuntimeError):
            restored.chat("React")
