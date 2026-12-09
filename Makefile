HOST ?= 127.0.0.1
PORT ?= 8000

.PHONY: web prepare train

## Start the web UI (default target): make, or make HOST=0.0.0.0 PORT=9000
web:
	uv run gsbench web --host $(HOST) --port $(PORT)

## Prepare the scenes in the inbox
prepare:
	uv run gsbench prepare

## Train every method in METHODS on every scene in SCENES (see .env)
train:
	uv run gsbench train
