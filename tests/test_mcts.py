"""Offline tests: the search, the paper's formulas and the code runner. No model needed."""

import json
import math

import pytest

from src.client import AISuiteClient, LLMError
from src.constants import PROBLEMS_DATA_FILE
from src.evaluator import CodeTester, extract_code_delimiters, get_problem
from src.mcts import MCTS, Node
from src.prompt_templates import create_reflection_prompt

WRONG = "```python\ndef isPalindrome(x):\n    return True\n```"
RIGHT = "```python\ndef isPalindrome(x):\n    return str(x) == str(x)[::-1]\n```"

LINKED = """
def to_values(node):
    values = []
    while node:
        values.append(node.val)
        node = node.next
    return values

def build(values):
    head = None
    for value in reversed(values):
        head = ListNode(value, head)
    return head
"""
SOLUTIONS = {
    "isPalindrome": "def isPalindrome(x): return str(x) == str(x)[::-1]",
    "romanToInt": """
def romanToInt(s):
    v = [dict(I=1, V=5, X=10, L=50, C=100, D=500, M=1000)[c] for c in s]
    return sum(-a if a < b else a for a, b in zip(v, v[1:] + [0]))""",
    "twoSum": """
def twoSum(nums: List[int], target: int) -> List[int]:
    return next([i, j] for i in range(len(nums)) for j in range(i + 1, len(nums)) if nums[i] + nums[j] == target)""",
    "addTwoNumbers": LINKED + """
def addTwoNumbers(l1: ListNode, l2: ListNode) -> ListNode:
    a, b = (int(''.join(map(str, to_values(n)[::-1]))) for n in (l1, l2))
    return build([int(c) for c in str(a + b)[::-1]])""",
    "longestPalindrome": """
def longestPalindrome(s):
    subs = (s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1))
    return max((x for x in subs if x == x[::-1]), key=len)""",
    "maxArea": """
def maxArea(h):
    return max(min(h[i], h[j]) * (j - i) for i in range(len(h)) for j in range(i + 1, len(h)))""",
    "mergeKLists": LINKED + """
def mergeKLists(lists: List[Optional[ListNode]]) -> Optional[ListNode]:
    return build(sorted(v for node in lists for v in to_values(node)))""",
    "findMedianSortedArrays": """
def findMedianSortedArrays(a, b):
    import statistics
    return statistics.median(a + b)""",
    "isMatch": """
def isMatch(s, p):
    import re
    return re.fullmatch(p, s) is not None""",
}


class FakeLLM:
    """Plays back answers, and scores an answer by the code it contains"""
    model, system_prompt = "fake", "system"

    def __init__(self, answers, scores=None):
        self.answers, self.scores, self.prompts = list(answers), scores, []

    def respond(self, prompt, print_response=False):
        self.prompts.append(prompt)
        if "Output a score between" in prompt:
            score = self.scores.pop(0) if self.scores else (80 if "[::-1]" in prompt else -50)
            return json.dumps({"analysis": "ok", "score": score})
        if "provide critical feedback" in prompt:
            return "Negative numbers are not palindromes."
        return self.answers.pop(0)


@pytest.fixture(autouse=True)
def no_log_files(monkeypatch):
    monkeypatch.setattr("src.execution_logger.MCTSExecutionLogger.finalize_and_save", lambda *a, **k: "")


def node(name, rewards, parent=None):
    result = Node(name, "isPalindrome", parent=parent)
    result.q_list = list(rewards)
    if parent:
        parent.add_child(result)
    return result


def test_every_problem_can_be_solved():
    with open(PROBLEMS_DATA_FILE) as f:
        ids = [problem["id"] for problem in json.load(f)["problems"]]
    assert set(ids) == set(SOLUTIONS)
    for problem_id in ids:
        result = CodeTester().run_evaluation(SOLUTIONS[problem_id], get_problem(problem_id))
        assert result["accuracy"] == 1.0, (problem_id, result["errors"])


def test_runner_reports_failures():
    problem, tester = get_problem("isPalindrome"), CodeTester()
    cases = {
        "def isPalindrome(x): return True": "wrong_answer",
        "def isPalindrome(x): return 1 / 0": "runtime_error",
        "def isPalindrome(x) return": "compilation_error",
        "def other(x): return True": "missing_function",
        "": "no_code_provided",
    }
    for code, error_type in cases.items():
        result = tester.run_evaluation(code, problem)
        assert result["errors"][0]["error_type"] == error_type
        assert result["accuracy"] < 1
    assert tester.run_evaluation("def isPalindrome(x): print('noise'); return str(x) == str(x)[::-1]", problem)["accuracy"] == 1


def test_timeout_keeps_finished_tests():
    code = "def isPalindrome(x):\n    while x == 10: pass\n    return x == 121"
    result = CodeTester().run_evaluation(code, get_problem("isPalindrome"), timeout_seconds=2)
    assert (result["passed"], result["errors"][0]["error_type"]) == (2, "timeout")


def test_crash_message_reaches_the_reflection_prompt():
    problem = get_problem("isPalindrome")
    result = CodeTester().run_evaluation("def isPalindrome(x): return 1 / 0", problem)
    assert "ZeroDivisionError" in create_reflection_prompt(problem, "answer", result)


def test_q_value_matches_equation_2():
    assert node("a", [10, 40, 70]).calculate_q_value() == (10 + 40) / 2


def test_backpropagation_reaches_every_ancestor():
    grandparent = node("g", [0])
    parent = node("p", [20], grandparent)
    node("c", [80], parent)
    assert parent.backed_up_q() == 50          # (20 + 80) / 2
    assert grandparent.backed_up_q() == 25     # (0 + 50) / 2


def test_uct_formula():
    parent = node("p", [0, 0, 0])
    child = node("c", [10, 10], parent)
    assert child.calculate_uct() == pytest.approx(10 + 1.414 * math.sqrt(math.log(4) / 2))


def test_full_expansion_needs_both_conditions():
    mcts = MCTS(FakeLLM([]))
    parent = node("p", [50])
    for i in range(3):
        node(str(i), [10], parent)
    assert mcts._can_refine_node(parent)       # limit reached, but no child is better
    parent.children[0].q_list = [60]
    assert not mcts._can_refine_node(parent)


def test_full_score_suppression():
    mcts = MCTS(FakeLLM([]))
    assert mcts._parse_reward('{"score": 95}') == 95
    assert mcts._parse_reward('{"score": 100}') == 50


def test_search_refines_until_solved():
    llm = FakeLLM([WRONG, RIGHT])
    mcts = MCTS(llm, max_iter=8)
    result = mcts.fit("isPalindrome")
    assert result["solved"] and result["rollouts"] == 1
    assert len(mcts.nodes["root.wa"].q_list) + len(mcts.nodes["root.dk"].q_list) == 3  # parent sampled again


def test_search_uses_every_rollout_without_early_stop():
    mcts = MCTS(FakeLLM([WRONG] + [RIGHT] * 4), max_iter=4, stop_when_solved=False)
    assert mcts.fit("isPalindrome")["rollouts"] == 4


def test_search_never_sees_the_hidden_test():
    problem = get_problem("isPalindrome")
    llm = FakeLLM([WRONG, WRONG, WRONG])
    MCTS(llm, max_iter=2).fit("isPalindrome")
    hidden = problem["tests"][-1]
    assert not any(f"Input {hidden['input']}" in prompt for prompt in llm.prompts)


def test_unreadable_scores_do_not_enter_the_parent_samples():
    llm = FakeLLM([WRONG, WRONG], scores=[-50, -60, "x", "x", "x", 0])
    mcts = MCTS(llm, max_iter=1)
    mcts.fit("isPalindrome")
    assert all(-100 <= reward <= 100 for n in mcts.nodes.values() for reward in n.q_list)


def test_model_errors_are_not_answers():
    client = AISuiteClient(model="ollama:does-not-exist")
    client.client = None
    with pytest.raises(LLMError):
        client.respond("hi")


def test_thinking_is_ignored():
    text = "<think>```python\nbad\n```</think>```python\ngood\n```"
    assert extract_code_delimiters(text) == "good"


def test_picks_the_block_with_the_requested_function():
    text = "```python\ndef helper(): pass\n```\n```python\ndef twoSum(a, b): pass\n```\n```python\nprint(1)\n```"
    assert extract_code_delimiters(text, "twoSum") == "def twoSum(a, b): pass"
    assert extract_code_delimiters(text, "missing") == "def helper(): pass"
