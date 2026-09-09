from omegaconf import DictConfig
from transformers import DataCollatorForLanguageModeling, PreTrainedTokenizerBase


def get_data_collator(config: DictConfig, tokenizer: PreTrainedTokenizerBase):
    collator_config = config["data_collator"]
    mlm = collator_config.get("mlm", True)
    mlm_probability = collator_config.get("mlm_probability", 0.4)

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=mlm, mlm_probability=mlm_probability
    )

    return data_collator
