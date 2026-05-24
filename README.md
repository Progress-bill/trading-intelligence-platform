# Trading System

A fintech-oriented trading intelligence platform for chart analysis, pattern review, and model-assisted trade setup evaluation. The project is built as a single repository root with the backend and frontend kept together, which makes it easier to develop, test, and present as one product.

## Project Pitch

This platform helps traders and fintech teams review market screenshots, detect recurring chart structures, compare setups against historical patterns, and train the system using feedback from real analysis decisions. It is designed to support disciplined research, faster pattern recognition, and a more structured trading workflow.

## Why It Stands Out

- Combines image-based chart analysis with a feedback loop for continuous learning.
- Supports similarity review, backtracking, and multi-timeframe analysis.
- Keeps analysis output, training data, and review history organized for repeatable workflow.
- Presents well as a fintech product because it focuses on decision support, pattern intelligence, and trade research rather than only raw chart rendering.

## Core Capabilities

- Upload and analyze trading screenshots.
- Compare a chart against similar historical examples.
- Review backtrack logs and approvals.
- Train models from rated setups and analysis results.
- Run multi-timeframe analysis to strengthen trade context.
- Generate annotated outputs for human review.

## Repository Layout

- Backend: Python application files in the repository root, including `app.py`, `training.py`, `analysis.py`, and related modules.
- Frontend: Flask templates in `templates/` and static assets in `static/`.
- Data: Runtime and training data live under `data/` and `dataset/`.

## GitHub Description

Trading intelligence platform for chart analysis, pattern similarity review, backtracking, and ML-assisted trade setup evaluation.

## GitHub Setup

1. Create a repository on GitHub.
2. Add it as a remote:

```bash
git remote add origin <your-github-repo-url>
```

3. Commit and push:

```bash
git add .
git commit -m "Initial project structure"
git branch -M main
git push -u origin main
```

## Local Run

Use the existing Flask app entrypoint in `app.py` and the provided PowerShell launch scripts if you want to run the project locally.