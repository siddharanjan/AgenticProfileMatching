import unittest
from unittest.mock import Mock

from core.llm import RecruiterParser
from matching_agent import MatchingAgent, demo
from tools.agent_tools import tool_message


class StructuredParsing(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.agent = MatchingAgent(demo(), parser=RecruiterParser(self.model))
        self.original = {
            "mandatory_skills": ["React", "REACT"],
            "preferred_skills": ["AWS"],
            "minimum_experience_years": 3,
            "other_requirements": ["Portfolio"],
        }

    def ask(self, text, intent, result=None):
        self.model.with_structured_output.return_value.invoke.side_effect = [
            {"intent": intent},
            result,
        ]
        return self.agent.chat(text)

    def test_partial_edit(self):
        answer = self.ask(
            "React 3+ years, AWS preferred, portfolio", "search", self.original
        )
        self.assertIn("Manual review only (unscored): portfolio", answer)
        self.ask(
            "Make AWS mandatory",
            "edit",
            {
                "mandatory_skills": ["AWS"],
                "preferred_skills": [],
                "minimum_experience_years": None,
                "other_requirements": [],
                "remove_skills": [],
                "remove_other": [],
            },
        )
        state = self.agent.graph.get_state(self.agent.config).values
        self.assertEqual(
            state["requirements"], {"must": ["react", "aws"], "nice": [], "years": 3}
        )
        self.assertEqual(state["other_requirements"], ["portfolio"])
        self.assertTrue(state["jd"].startswith("React"))

    def test_invalid_response_preserves_previous_search(self):
        self.ask("React", "search", self.original)
        for bad in (
            {"minimum_experience_years": -3},
            {"preferred_skills": ["React"]},
            {"unexpected": 1},
        ):
            result = self.ask("New JD", "search", self.original | bad)
            self.assertIn("Specify", result)
            saved = self.agent.graph.get_state(self.agent.config).values
            self.assertEqual(saved["jd"], "React")

    def test_conversational_intents(self):
        self.ask("React", "search", self.original)
        bound = self.model.bind_tools.return_value
        bound.invoke.return_value = tool_message(
            "compare_candidates", {"candidate_ids": ["#1", "#2"]}
        )
        self.assertIn("Jane", self.ask("Side by side top 3", "compare"))
        self.assertIn("ranks above", self.ask("Jane versus John", "explain"))
        bound.invoke.return_value = tool_message(
            "generate_interview_questions", {"candidate_id": "Jane"}
        )
        self.assertIn("contribution", self.ask("What should I ask Jane?", "interview"))
        self.assertIn("Strengths", self.ask("Tell me about Jane", "candidate"))
        self.assertIn("Reply yes", self.ask("Approve", "approve"))
        self.assertIn("clarify", self.ask("hmm", "clarify"))
