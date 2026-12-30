# Reading the code, and Git basics

## Reading order for mpt/core.py
1. `moments`: average and covariance of each asset's returns (the two inputs to everything).
2. `stats`: for a set of weights `w`, return is `w @ mu` and risk is `sqrt(w @ cov @ w)`. The covariance term is diversification.
3. `_solve`: the shared optimizer. Weights sum to 1, each between 0 and a cap. SLSQP adjusts them step by step.
4. `max_sharpe`, `min_variance`, `top_n`, `equal_weight`: strategies. Each returns a vector of weights.
5. `frontier`: loop over target returns, minimise risk for each.
6. `backtest`: fit each strategy on early rows only, judge on later rows. This is the part that keeps you honest.

## mpt/interactions.py in one paragraph
Cut time into slices in which the same assets are present. `group_totals` adds up, per game, each asset's minutes and value while every other asset was also present. `with_without` turns those totals into "A's rate with B on minus with B off". `bootstrap_ci` redraws whole games to see how much that moves. `ridge_fit` and `grouped_cv` fit and test a model with all teammates at once.

## Git in ten minutes
Git saves snapshots of your folder. Think of three places: your **working folder**, the **staging area** (what goes in the next snapshot), and the **history**. GitHub is a copy of the history online.

| Command | What it does |
|---|---|
| `git status` | What changed since the last snapshot. Use it constantly. |
| `git add <file>` | Put a change in the next snapshot. |
| `git commit -m "message"` | Save the snapshot with a note. |
| `git log --oneline` | The history. |
| `git switch -c my-change` | Start a branch: a safe copy to experiment on. |
| `git push -u origin my-change` | Upload the branch to GitHub. |
| `git diff` | Show exactly what changed. |

Workflow: branch, change one thing, run `pytest`, commit, push, open a pull request on GitHub, merge. The green check on the pull request is `.github/workflows/tests.yml` running the tests for you.

## Maintenance habits
- One idea per commit; say why, not just what.
- Never fix a bug without adding a test that would have caught it.
- Keep `requirements.txt` current, and keep results in the README tied to code that still runs.
- Do not commit passwords or tokens.
