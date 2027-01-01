#!/usr/bin/env python3
"""
Run generated code in a separate Python process and compare it with test cases.

The child process only receives the inputs, never the expected answers. It is a
separate process with a timeout, NOT a security sandbox: it can still touch your
files and network, so only run models you trust.
"""

import json
import os
import subprocess
import sys

# Problems whose arguments are linked lists: "args" converts each argument,
# "nested" converts each item of the first argument.
LINKED_LIST_PROBLEMS = {"addTwoNumbers": "args", "mergeKLists": "nested"}


def run_tests(code, function_name, tests, timeout_seconds=5.0):
    """Return one dict per test: passed, actual, and error_type/error_message on failure."""
    payload = json.dumps({
        "code": code,
        "function": function_name,
        "inputs": [test["input"] for test in tests],
        "linked": LINKED_LIST_PROBLEMS.get(function_name),
    })
    timed_out, stderr = False, ""
    try:
        process = subprocess.run(
            [sys.executable, "-I", os.path.abspath(__file__)],
            input=payload, capture_output=True, text=True, timeout=timeout_seconds,
        )
        stdout, stderr = process.stdout, process.stderr
    except subprocess.TimeoutExpired as error:
        timed_out = True
        stdout = (error.stdout or b"")
        stdout = stdout.decode(errors="replace") if isinstance(stdout, bytes) else stdout

    replies = []
    for line in stdout.splitlines():
        try:
            replies.append(json.loads(line))
        except json.JSONDecodeError:
            break  # line cut off by the timeout

    results = []
    for index, test in enumerate(tests):
        result = {"test_index": index, "input": test["input"], "expected": test["expected"],
                  "actual": None, "passed": False}
        if index < len(replies):
            reply = replies[index]
            if "error" in reply:
                result.update(error_type=reply["error_type"], error_message=reply["error"])
            else:
                result["actual"] = reply["actual"]
                accepted = [test["expected"], *test.get("also_accepted", [])]
                result["passed"] = reply["actual"] in accepted
                if not result["passed"]:
                    result.update(error_type="wrong_answer", error_message="Wrong answer")
        elif timed_out:
            result.update(error_type="timeout",
                          error_message=f"Timed out after {timeout_seconds} seconds")
        else:
            result.update(error_type="runtime_error",
                          error_message=(stderr.strip().splitlines() or ["Process ended early"])[-1])
        results.append(result)
    return results


def _child():
    """Child side: read the job from stdin, write one JSON line per test."""
    import typing

    job = json.load(sys.stdin)
    # Keep the real stdout for results, so prints in the generated code can't corrupt them
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)

    class ListNode:
        def __init__(self, val=0, next=None):
            self.val, self.next = val, next

    def to_linked(values):
        head = None
        for value in reversed(values):
            head = ListNode(value, head)
        return head

    def to_plain(value):
        if value is None and job["linked"]:
            return []
        if hasattr(value, "val") and hasattr(value, "next"):
            items = []
            while value is not None:
                items.append(value.val)
                value = value.next
                if len(items) > 100_000:
                    raise ValueError("linked list has a cycle")
            return items
        return value

    namespace = {name: getattr(typing, name) for name in
                 ("Any", "Deque", "Dict", "List", "Optional", "Set", "Tuple", "Union")}
    namespace.update(ListNode=ListNode, __name__="solution")

    load_error = None
    function = None
    try:
        exec(job["code"], namespace)
        function = namespace.get(job["function"])
        if function is None and "Solution" in namespace:
            function = getattr(namespace["Solution"](), job["function"], None)
        if function is None:
            load_error = ("missing_function", f"Function '{job['function']}' is not defined")
    except BaseException as error:
        load_error = ("compilation_error", f"{type(error).__name__}: {error}")

    for arguments in job["inputs"]:
        if load_error:
            reply = {"error_type": load_error[0], "error": load_error[1]}
        else:
            try:
                if job["linked"] == "args":
                    arguments = [to_linked(item) for item in arguments]
                elif job["linked"] == "nested":
                    arguments = [[to_linked(item) for item in arguments[0]]]
                reply = {"actual": to_plain(function(*arguments))}
                json.dumps(reply)
            except BaseException as error:
                reply = {"error_type": "runtime_error", "error": f"{type(error).__name__}: {error}"}
        out.write(json.dumps(reply) + "\n")
        out.flush()


if __name__ == "__main__":
    _child()
