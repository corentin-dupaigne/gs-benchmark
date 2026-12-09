HOST ?= 127.0.0.1
PORT ?= 8000

.PHONY: web install prepare train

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
