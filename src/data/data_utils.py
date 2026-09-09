from omegaconf import DictConfig, OmegaConf

from src.data.babylm import BabylmDataset
from src.logger import custom_logger


def get_dataset(config: DictConfig, tokenizer, eval: bool = False):
    datasets_config = config["dataset"]
    dataset_name = datasets_config["name"]
    eval_prefix = "eval" if eval else "train"
    path = datasets_config[eval_prefix]["path"]
    dataset_config = datasets_config.get("config", {})
    if "config" in datasets_config[eval_prefix]:
        config1 = OmegaConf.create(dataset_config)
        config2 = OmegaConf.create(datasets_config[eval_prefix]["config"])
        dataset_config = OmegaConf.merge(config1, config2)

    if dataset_name.lower() == "babylm":
        return BabylmDataset(tokenizer=tokenizer, evaluate=eval, path=path, **dataset_config)

    raise ValueError(f"Unknown dataset: {dataset_name}")
