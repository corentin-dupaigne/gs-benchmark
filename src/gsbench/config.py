"""Settings, read from the project's .env file (see .env.example)."""

from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, BeforeValidator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]

# A path in .env is relative to the project root.
ProjectPath = Annotated[Path, AfterValidator(lambda path: ROOT / path)]

def split_words(value: str | list[str]) -> list[str]:
    """A list in .env is written "a, b" or "a b". (Defaults are already lists.)"""
    return value.replace(",", " ").split() if isinstance(value, str) else value


WordList = Annotated[list[str], NoDecode, BeforeValidator(split_words)]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_ignore_empty=True, extra="forbid")

    dataset_dir: ProjectPath = ROOT / "dataset"
    inbox_dir: ProjectPath = ROOT / "dataset" / "Inbox"
    output_dir: ProjectPath = ROOT / "outputs"
    downscale_factor: int = 4
    test_every: int = 8
    methods: WordList = ["gaussian-splatting", "mip-splatting"]
    scenes: WordList = []  # empty: every prepared scene
    backend: str = "docker"

    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings, env_settings, dotenv_settings, file_secret_settings):
        # Only the .env file: variables exported in the shell are ignored.
        return init_settings, dotenv_settings
