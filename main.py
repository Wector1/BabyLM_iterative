import os
import uuid

os.environ["UNIQUE_ID"] = str(uuid.uuid4())[:8]

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from transformers import TrainingArguments

from src.callbacks.model_callback import ModelCallback
from src.data.data_collate_utils import get_data_collator
from src.data.data_utils import get_dataset
from src.logger import add_logger_file_handler, custom_logger, set_level
from src.models.model_utils import get_model
from src.tokenizers.tokenizers_utils import get_tokenizer
from src.trainer import IterativeTrainer
from src.utils.hydra_utils import setup_run_id
from src.utils.utils import seed_all


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(config: DictConfig) -> None:
    ###############
    #   LOGGING   #
    ###############
    set_level(config["logging"].get("level", "INFO").upper())
    run_id, run_dir = setup_run_id(rank=0)
    add_logger_file_handler(run_dir)

    ############
    #   SEED   #
    ############
    if config.get("seed", None) is not None:
        seed_all(config.seed)

    ###############
    #  TOKENIZER  #
    ###############
    tokenizer = get_tokenizer(config)
    custom_logger.info(f"Vocab size: {len(tokenizer.get_vocab())}")

    ############
    #   DATA   #
    ############
    custom_logger.info("Reading data...")
    train_dataset = get_dataset(config, tokenizer, eval=False)
    eval_dataset = get_dataset(config, tokenizer, eval=True)
    data_collator = get_data_collator(config, tokenizer)
    custom_logger.info("Data read")

    #############
    #   MODEL   #
    #############
    custom_logger.info("Loading model...")
    model = get_model(config, tokenizer)
    model_config = getattr(model, "config", None) or getattr(
        getattr(model, "model", None), "config", None
    )

    if config["model"].get("compile", False):
        custom_logger.info("Compiling model...")
        model = torch.compile(model)
        custom_logger.info("Model compiled")

    custom_logger.info("Model loaded")

    ##############
    #  TRAINING  #
    ##############

    torch.set_float32_matmul_precision("high")

    training_args_config = config.get("training_args", {})
    actual_scheduler_type = training_args_config.get("lr_scheduler_type", "cosine")
    hf_scheduler_type = "cosine" if actual_scheduler_type == "cosine_two_phase" else actual_scheduler_type

    training_args = TrainingArguments(
        output_dir=run_dir,
        num_train_epochs=training_args_config.get("num_train_epochs", 10),
        learning_rate=training_args_config.get("learning_rate", 0.0003),
        weight_decay=training_args_config.get("weight_decay", 0.01),
        lr_scheduler_type=hf_scheduler_type,
        warmup_steps=training_args_config.get("warmup_steps", 500),
        per_device_train_batch_size=training_args_config.get("per_device_train_batch_size", 64),
        per_device_eval_batch_size=training_args_config.get("per_device_eval_batch_size", 64),
        metric_for_best_model=training_args_config.get("metric_for_best_model", "eval_loss"),
        greater_is_better=training_args_config.get("greater_is_better", False),
        save_total_limit=training_args_config.get("save_total_limit", 2),
        load_best_model_at_end=training_args_config.get("load_best_model_at_end", True),
        logging_steps=training_args_config.get("logging_steps", 100),
        eval_strategy="epoch",
        save_strategy="epoch",
        bf16=training_args_config.get("bf16", False),
        ddp_find_unused_parameters=training_args_config.get("ddp_find_unused_parameters", True),
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=training_args_config.get("dataloader_num_workers", 2),
        dataloader_persistent_workers=training_args_config.get(
            "dataloader_persistent_workers", True
        ),
        lr_scheduler_kwargs=OmegaConf.to_container(
            training_args_config.get("lr_scheduler_kwargs", {}), resolve=True
        )
        if training_args_config.get("lr_scheduler_kwargs") is not None
        else None,
    )

    custom_code_file = training_args_config.get("custom_code_file", None)
    if custom_code_file is not None:
        training_args.custom_code_file = custom_code_file
    if actual_scheduler_type == "cosine_two_phase":
        training_args.actual_scheduler_type = "cosine_two_phase"

    callbacks = []
    if "model" in config and "callback" in config["model"]:
        from omegaconf import OmegaConf as OC

        callback_config = OC.to_container(config["model"]["callback"], resolve=True)
        callbacks.append(ModelCallback(callback_config))

    trainer = IterativeTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        callbacks=callbacks,
    )

    trainer.train()


if __name__ == "__main__":
    main()
