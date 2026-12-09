"""Web UI: prepare the inbox, start trainings, follow their logs.

Jobs are queued and run one at a time (there is one GPU) by a background thread.
"""

import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from queue import Queue
from typing import IO, Annotated, Callable

from fastapi import FastAPI, Form, Request
from fastapi.responses import PlainTextResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from gsbench import prepare, train
from gsbench.config import Settings


@dataclass
class Job:
    title: str
    log: Path
    work: Callable[[IO[str]], None]  # writes its output to the log; raises on failure
    status: str = "queued"  # queued, running, done or failed


jobs: list[Job] = []
queue: Queue[Job] = Queue()


def worker() -> None:
    while True:
        job = queue.get()
        job.status = "running"
        job.log.parent.mkdir(parents=True, exist_ok=True)
        with job.log.open("w") as log:
            try:
                job.work(log)
                job.status = "done"
            except Exception as error:
                print(f"error: {error}", file=log)
                job.status = "failed"


def add_job(title: str, work: Callable[[IO[str]], None], settings: Settings) -> None:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    job = Job(title, settings.output_dir / "logs" / f"{stamp} {title.replace('/', '-')}.log", work)
    jobs.append(job)
    queue.put(job)


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=worker, daemon=True).start()
    yield


app = FastAPI(title="gsbench", lifespan=lifespan)
templates = Jinja2Templates(directory=Path(__file__).parent / "templates")


@app.get("/")
def index(request: Request):
    settings = Settings()
    inbox = prepare.scan_inbox(settings.inbox_dir)
    return templates.TemplateResponse(request, "index.html", {
        "settings": settings,
        "inbox": inbox,
        "missing": prepare.missing_archives(inbox),
        "scenes": train.prepared_scenes(settings.dataset_dir),
        "methods": train.supported_methods(),
        "jobs": list(enumerate(jobs)),
        "busy": any(job.status in ("queued", "running") for job in jobs),
    })


@app.post("/prepare")
def start_prepare():
    settings = Settings()

    def work(log: IO[str]) -> None:
        prepare.prepare_all(settings, log=lambda message: print(message, file=log, flush=True))

    add_job("prepare", work, settings)
    return RedirectResponse("/", status_code=303)


@app.post("/train")
def start_training(methods: Annotated[list[str], Form()] = [], scenes: Annotated[list[str], Form()] = []):
    settings = Settings()
    for run in train.plan(methods, scenes, settings):

        def work(log: IO[str], run: train.Run = run) -> None:
            if code := train.run(run, settings.backend, log):
                raise RuntimeError(f"nerfbaselines exited with code {code}")

        add_job(f"train {run.method}/{run.scene}", work, settings)
    return RedirectResponse("/", status_code=303)


@app.get("/jobs/{index}/log", response_class=PlainTextResponse)
def job_log(index: int) -> str:
    log = jobs[index].log
    return log.read_text() if log.exists() else ""
