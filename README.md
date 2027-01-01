# Monte Carlo Tree Self-Refine for code

An implementation of the **MCT Self-Refine (MCTSr)** algorithm from [Accessing GPT-4 level Mathematical Olympiad Solutions via Monte Carlo Tree Self-refine with LLaMa-3 8B](https://arxiv.org/abs/2406.07394) (Zhang et al., 2024).

The paper uses it for math. This project applies the same search to coding problems, with local models through Ollama. It does not reproduce the paper's benchmarks.

## Run it

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
uv sync
uv run pytest                    # offline tests, no model needed
ollama pull gemma3:4b
uv run python solve.py twoSum --model ollama:gemma3:4b --rollouts 4
uv run python solve.py --all --model ollama:gemma3:4b
```

Each run saves the full search tree as JSON in `results/`.

> **Careful:** code written by the model runs on your computer. It runs in a separate process with a timeout, but that is not a security sandbox.

## How it works

Each node of the tree is one answer to the problem.

1. **Start** with two answers: "I don't know" and a first attempt by the model.
2. **Select** the node with the highest UCT value that is not fully expanded.
3. **Self-refine:** the model criticizes that answer, then writes a better one.
4. **Self-evaluate:** the model scores the answer from -100 to 100. The parent is scored again too.
5. **Backpropagate** the value to every ancestor and update UCT.
6. Repeat until an answer passes the visible tests or the rollouts run out.

The last test of each problem is hidden from the search. It is only used to check the final answer.

## Compared with the paper

| Paper | Here |
|---|---|
| Q is the average of the minimum and the mean reward (eq. 2) | Same |
| A parent's Q is averaged with its best child (eq. 3) | Same, and it reaches every ancestor |
| UCT selection (eq. 4) | Same form, with `ln(N + 1)` and c = 1.414. The paper does not give c |
| A node is fully expanded when it reaches the child limit and a child beats it | Same, with a limit of 3 |
| Rewards above 95 are reduced by a constant | Same. The paper does not give the constant, so 50 is my choice |
| The parent's reward is sampled again with each child | Same |
| Reward comes only from the model's own judgement | **Different:** the model also sees the results of the visible tests |
| Stops on rollouts, depth or repeated answers | **Different:** stops on rollouts or when the visible tests pass |
| Best answer chosen by Q | **Different:** visible tests first, then Q |
| Math datasets with LLaMA-3 8B | **Different:** 9 LeetCode problems, any Ollama model |

Two things to keep in mind:

- Rewards go from -100 to 100, so with c = 1.414 the search mostly exploits. Change `UCT_EXPLORATION_CONSTANT` in `src/constants.py` to explore more.
- Nine well-known problems are enough to see the algorithm work, not to measure a model.

## Results

One run per model on 1 January 2027, with up to 4 rollouts, on an M1 Ultra. A problem counts as solved only if it passes all tests, hidden one included.

| Model | First answer | After the search |
|---|---|---|
| `gemma3:4b` | 7/9 | 9/9 |
| `gemma3:1b` | 0/9 | 2/9 |

With `gemma3:4b`, the search fixed `maxArea` in 3 rollouts and `mergeKLists` in 1. This is a single run on nine problems, so expect the numbers to move.

The files from June 2025 in `results/` came from an older version. Two of the three `mergeKLists` tests had malformed inputs, so a correct solution could not pass them. Don't use those numbers for that problem.

## Files

- `solve.py`: run the search
- `src/mcts.py`: the algorithm
- `src/prompt_templates.py`: answer, reward, reflection and refinement prompts
- `src/code_runner.py`: runs the generated code against the tests
- `benchmark_challenges.py`: the same problems without search, as a baseline
