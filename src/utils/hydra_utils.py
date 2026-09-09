import os

from hydra.core.hydra_config import HydraConfig
from omegaconf.errors import MissingMandatoryValue

from src.logger import custom_logger


class EnvVar:
    def __init__(self, key: str, default=None):
        self.key = key
        self.default = default

    def get(self) -> str:
        return str(os.environ.get(self.key, self.default))

    def __str__(self):
        return str(os.environ.get(self.key, self.default))

    def __repr__(self):
        return str(self)


RUN_ID = EnvVar("RUN_ID", "UNSET")
RUN_DIR = EnvVar("RUN_DIR", "UNSET")
UNIQUE_ID = EnvVar("UNIQUE_ID", "UNSET")


def get_hydra_run_id() -> str:
    if HydraConfig.initialized():
        try:
            return HydraConfig.get().job.id
        except (MissingMandatoryValue, AttributeError):
            pass
    return ""


def setup_run_id(rank) -> tuple[str, str]:
    if rank <= 0:
        hydra_id = get_hydra_run_id()
        custom_logger.info(f"{hydra_id = }")

        if hydra_id:
            RUN_ID = f"{os.environ.get('UNIQUE_ID')}_{hydra_id}"
        else:
            RUN_ID = str(os.environ.get("UNIQUE_ID"))

        if HydraConfig.initialized():
            RUN_DIR = HydraConfig.get().runtime.output_dir
        else:
            RUN_DIR = os.getcwd()

        os.environ["RUN_ID"] = RUN_ID
        os.environ["RUN_DIR"] = RUN_DIR

    else:
        RUN_ID = "UNSET"
        RUN_DIR = "UNSET"

    return RUN_ID, RUN_DIR
