from omegaconf import DictConfig, OmegaConf

from src.logger import custom_logger
from src.models.modern_bert import (
    ModernBertConfigCustom,
    ModernBertForMaskedLMCustom,
    ModernBertForMaskedLMLoRA,
)


def get_model(config: DictConfig, tokenizer=None):
    model_name = config["model"]["name"]

    if model_name.lower() == "modern_bert":
        repetition_factor = config["model"].get("repetition_config", {}).get("factor", 1)
        repetition_schema = (
            config["model"].get("repetition_config", {}).get("schema", "layer_repetition")
        )
        memory_efficient_repetition = (
            config["model"].get("repetition_config", {}).get("memory_efficient", False)
        )
        model_config = ModernBertConfigCustom(
            **config["model"].get("config", {}),
            lora_config={},
            repetition_factor=repetition_factor,
            repetition_schema=repetition_schema,
            memory_efficient_repetition=memory_efficient_repetition,
            auto_map={
                "AutoConfig": "modern_bert.ModernBertConfigCustom",
                "AutoModelForMaskedLM": "modern_bert.ModernBertForMaskedLMCustom",
                "AutoModel": "modern_bert.ModernBertModelCustom",
            },
        )
        if tokenizer is not None:
            model_config.vocab_size = len(tokenizer.get_vocab())

        model = ModernBertForMaskedLMCustom(model_config)
    elif model_name.lower() == "modern_bert_lora":
        repetition_factor = config["model"].get("repetition_config", {}).get("factor", 1)
        repetition_schema = (
            config["model"].get("repetition_config", {}).get("schema", "layer_repetition")
        )
        memory_efficient_repetition = (
            config["model"].get("repetition_config", {}).get("memory_efficient", False)
        )
        lora_config = config.get("lora_config", OmegaConf.create({}))
        custom_logger.info("Creating ModernBERT with LoRA")
        model_config = ModernBertConfigCustom(
            **config["model"].get("config", {}),
            lora_config=OmegaConf.to_container(lora_config, resolve=True),
            repetition_factor=repetition_factor,
            repetition_schema=repetition_schema,
            memory_efficient_repetition=memory_efficient_repetition,
            auto_map={
                "AutoConfig": "modern_bert.ModernBertConfigCustom",
                "AutoModelForMaskedLM": "modern_bert.ModernBertForMaskedLMLoRA",
                "AutoModel": "modern_bert.ModernBertModelCustom",
            },
        )
        if tokenizer is not None:
            model_config.vocab_size = len(tokenizer.get_vocab())
        model = ModernBertForMaskedLMLoRA(model_config)

    else:
        raise ValueError(f"Unknown model name: {model_name}")

    return model
