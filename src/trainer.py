import shutil
from pathlib import Path

from transformers import Trainer, TrainerCallback

from src.optimization.scheduler_utils import get_scheduler


class _RepetitionWeightSyncCallback(TrainerCallback):
    def on_optimizer_step(self, args, state, control, **kwargs):
        model = kwargs.get("model")
        if model is None:
            return control
        actual_model = model.module if hasattr(model, "module") else model
        if getattr(actual_model, "needs_repetition_sync", False):
            actual_model.sync_repetition_weights()
        return control


class IterativeTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_callback(_RepetitionWeightSyncCallback())

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels", None)
        outputs = model(**inputs, labels=labels)
        loss = outputs.loss
        if return_outputs:
            return loss, outputs
        return loss

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        actual_model = model.module if hasattr(model, "module") else model
        if getattr(actual_model, "needs_repetition_sync", False):
            actual_model.sync_repetition_gradients()
        return loss

    def create_scheduler(self, num_training_steps, optimizer=None):
        scheduler_type = getattr(self.args, "actual_scheduler_type", None) or str(
            self.args.lr_scheduler_type
        )
        if scheduler_type == "cosine_two_phase":
            self.lr_scheduler = get_scheduler(
                optimizer=optimizer or self.optimizer,
                lr_scheduler_type="cosine_two_phase",
                num_training_steps=num_training_steps,
                num_warmup_steps=self.args.warmup_steps,
                num_train_epochs=self.args.num_train_epochs,
                **(self.args.lr_scheduler_kwargs or {}),
            )
            return self.lr_scheduler
        return super().create_scheduler(num_training_steps, optimizer)

    def save_model(self, output_dir, _internal_call=False):
        super().save_model(output_dir, _internal_call=_internal_call)
        custom_code_file = getattr(self.args, "custom_code_file", None)
        if custom_code_file is not None:
            src_path = Path(custom_code_file)
            if src_path.exists():
                dst_path = Path(output_dir) / src_path.name
                if not dst_path.exists():
                    shutil.copy2(src_path, dst_path)
