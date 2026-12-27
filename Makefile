.PHONY: sync lint test test-live issue2195 gate reports build

sync:
	uv sync --locked

lint:
	uv run ruff check .

test:
	uv run pytest -q -m "not live"

test-live:
	uv run pytest -q -m live

issue2195:
	uv run pytest -q tests/issue_2195

gate:
	uv run python experiments/check_gate.py
	uv run python experiments/render_findings.py

reports:
	uv run python experiments/run_bounds.py
	uv run python experiments/run_replay.py
	uv run python experiments/run_reversals.py
	uv run python experiments/run_stabilization.py
	uv run python experiments/run_sensitivity.py
	uv run python experiments/run_issue_2195.py
	uv run python experiments/check_gate.py
	uv run python experiments/render_findings.py

build:
	uv build
