HOST ?= 127.0.0.1
PORT ?= 8000

.PHONY: web install prepare train geometry evaluate clean-logs help

## Start the web UI (default target): make, or make HOST=0.0.0.0 PORT=9000
web: install
	uv run gsbench web --host $(HOST) --port $(PORT)

## Install the Python dependencies into .venv, at the versions pinned in uv.lock
install:
	uv sync --locked

## Prepare the scenes in the inbox
prepare: install
	uv run gsbench prepare

## Train every method in METHODS on every scene in SCENES (see .env)
train: install
	uv run gsbench train

## Extract the surface of the trained METHODS on SCENES as a point cloud, for the ETH3D geometry evaluation
geometry: install
	uv run gsbench geometry

## Score those surfaces against ETH3D's laser scans (builds ETH3D's tool in Docker on first use)
evaluate: install
	uv run gsbench evaluate

## Delete the web UI job logs in <OUTPUT_DIR>/logs
clean-logs: install
	find "$$(uv run python -c 'from gsbench.config import Settings; print(Settings().output_dir / "logs")')" -maxdepth 1 -type f -name '*.log' -delete 2>/dev/null || true

## List the commands with their description
help:
	@awk '/^## / { doc = substr($$0, 4); next } /^[a-zA-Z_-]+:/ && doc { sub(/:.*/, ""); printf "  make %-12s %s\n", $$0, doc } { doc = "" }' $(MAKEFILE_LIST)
