import logging
from pathlib import Path


class Logger(logging.Logger):
    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.setLevel(logging.INFO)
        self.propagate = False
        console_handler = ConsoleHandler()
        self.addHandler(console_handler)

    def _get_additional_info(self, kwargs):
        additional_info = ""
        for key, value in kwargs.items():
            additional_info += f"({key}: {value}) "
        return additional_info.strip()


class ConsoleHandler(logging.StreamHandler):
    def __init__(self) -> None:
        super().__init__()
        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(message)s (%(filename)s:%(lineno)d)"
        )
        self.setFormatter(formatter)


class FileHandler(logging.FileHandler):
    def __init__(
        self,
        filename: Path,
        mode: str = "a",
        encoding: str | None = "utf-8",
    ) -> None:
        super().__init__(filename, mode=mode, encoding=encoding)

        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(message)s (%(filename)s:%(lineno)d)"
        )
        self.setFormatter(formatter)


custom_logger = logging.getLogger(__name__)
if not custom_logger.handlers:
    custom_logger = Logger(__name__)


def set_level(level: str):
    if level == "DEBUG":
        level = logging.DEBUG
    else:
        level = logging.INFO

    custom_logger.setLevel(level)
    for handler in custom_logger.handlers:
        handler.setLevel(level)

    custom_logger.info(f"Logging level set to {level}")


def add_logger_file_handler(dir_path: str):
    dir = Path(dir_path) / "logs"
    dir.mkdir(parents=True, exist_ok=True)
    filename = dir / "run.log"
    file_handler = FileHandler(filename)
    custom_logger.addHandler(file_handler)
    custom_logger.info(f"File handler added. Logging to {filename}")


