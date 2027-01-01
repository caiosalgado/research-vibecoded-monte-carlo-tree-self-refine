#!/usr/bin/env python3
"""
Core functions for automated code evaluation
Essential components only
"""

import json
import re
from .code_runner import run_tests
from .constants import DEFAULT_TIMEOUT_SECONDS, PROBLEMS_DATA_FILE


def get_problem(problem_id, data_file=PROBLEMS_DATA_FILE):
    """Get problem data by ID"""
    with open(data_file, 'r') as f:
        data = json.load(f)
    
    for problem in data['problems']:
        if problem['id'] == problem_id:
            return problem
    
    raise ValueError(f"Problem with ID '{problem_id}' not found")


# TODO: Remove this function, since we are using the prompt template file now.
# TODO: Before removing, make sure they are the same. This version is the right one.
def create_evaluation_prompt(problem_data):
    """Create structured prompt with hidden last test case"""
    visible_tests = problem_data['tests'][:-1]  # Hide last test
    
    # Format visible test cases
    test_cases_str = ""
    for i, test in enumerate(visible_tests, 1):
        test_cases_str += f"Test {i}: Input {test['input']} → Expected Output: {test['expected']}\n"
    
    prompt = f"""Solve this coding problem:

**Problem:** {problem_data['title']}

**Description:** {problem_data['description']}

**Constraints:** {problem_data['constraints']}

**Visible Test Cases:**
{test_cases_str}
**Note:** There is 1 additional hidden test case for evaluation.

**CRITICAL FORMATTING:** Provide your solution in this EXACT format:
```python
{problem_data['function_signature']}
    # Your implementation here
    pass
```

Respond with ONLY the function code block. No explanations, no additional text."""
    
    return prompt


def extract_code_delimiters(response, function_name=None):
    """
    Extract code from structured response

    When function_name is given and there are several code blocks, the last one
    that defines that function wins. Otherwise the first block is used.
    """
    from .regex_patterns import regex_extract_code_from_markdown
    
    # Some local models put their reasoning in the response
    response = response.split('</think>')[-1]

    if function_name:
        blocks = [f"```python{block}" for block in response.split("```python")[1:]]
        for block in reversed(blocks):
            code = regex_extract_code_from_markdown(block)
            if code and re.search(rf"def\s+{re.escape(function_name)}\s*\(", code):
                return code

    # Try regex patterns first
    code = regex_extract_code_from_markdown(response)
    if code:
        return code
    
    # Fallback: try to find function definition
    lines = response.split('\n')
    code_lines = []
    in_function = False
    
    for line in lines:
        if line.strip().startswith('def '):
            in_function = True
        if in_function:
            code_lines.append(line)
            
    return '\n'.join(code_lines) if code_lines else ""


class CodeTester:
    """Runs a candidate solution against the tests of a problem"""

    def run_evaluation(self, code, problem_data, test_type='all', timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS):
        """
        Run evaluation on the generated code

        Args:
            code: Python code string to evaluate
            problem_data: Problem data from JSON
            test_type: 'all' or 'partial' (excludes the last, hidden test)
            timeout_seconds: Timeout for all tests together

        Returns:
            Dictionary with test results
        """
        tests = problem_data['tests']
        if test_type == 'partial':
            tests = tests[:-1]

        results = {
            'total': len(tests),
            'passed': 0,
            'failed': 0,
            'errors': [],
            'accuracy': 0.0,
            'test_type': test_type
        }
        if not tests:
            return results

        if not code or not code.strip():
            results['failed'] = results['total']
            results['errors'].append({
                'error_type': 'no_code_provided',
                'error_message': 'No code was provided or extracted from the response',
                'input': 'N/A',
                'expected': 'Valid Python function',
                'actual': 'Empty or None'
            })
            return results

        outcomes = run_tests(code, problem_data['id'], tests, timeout_seconds)
        results['errors'] = [outcome for outcome in outcomes if not outcome['passed']]
        results['failed'] = len(results['errors'])
        results['passed'] = results['total'] - results['failed']
        results['accuracy'] = results['passed'] / results['total']
        return results
