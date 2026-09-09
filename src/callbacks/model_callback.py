from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from src.logger import custom_logger


class ModelCallback(TrainerCallback):
    def __init__(self, callback_config):
        self.callback_config = callback_config

    def on_epoch_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ) -> TrainerControl:
        epoch = int(state.epoch) + 1
        if str(epoch) not in self.callback_config:
            return control

        epoch_config = self.callback_config[str(epoch)]
        model = kwargs.get("model")
        if model is None:
            return control

        actual_model = model.module if hasattr(model, "module") else model

        if "inject_lora" in epoch_config:
            lora_config = epoch_config["inject_lora"]
            if getattr(actual_model.config, "lora_config", None):
                custom_logger.warning(
                    f"Epoch {epoch}: LoRA already injected (config.lora_config is set). "
                    "Skipping inject_lora to avoid double-injection."
                )
            else:
                custom_logger.info(f"Epoch {epoch}: injecting LoRA from model.callback")
                actual_model._inject_lora(lora_config)
                actual_model.config.lora_config = dict(lora_config)

        return control
