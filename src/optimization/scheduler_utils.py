import math

from torch.optim.lr_scheduler import LambdaLR
from transformers import get_cosine_schedule_with_warmup
from transformers.optimization import SchedulerType


def _cosine_two_phase_lr_lambda(
    current_step: int,
    warmup_steps_1: int,
    phase1_steps: int,
    warmup_steps_2: int,
    phase2_steps: int,
) -> float:
    if current_step < warmup_steps_1:
        return current_step / warmup_steps_1
    if current_step < phase1_steps:
        progress = (current_step - warmup_steps_1) / (phase1_steps - warmup_steps_1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    if current_step < phase1_steps + warmup_steps_2:
        return (current_step - phase1_steps) / warmup_steps_2
    progress = min((current_step - phase1_steps - warmup_steps_2) / phase2_steps, 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def get_cosine_two_phase_schedule_with_warmup(
    optimizer,
    num_warmup_steps_1: int,
    num_training_steps_phase1: int,
    num_warmup_steps_2: int,
    num_training_steps: int,
    lr_2: float,
    last_epoch: int = -1,
) -> LambdaLR:
    lr_1 = optimizer.defaults["lr"]

    phase1_steps = num_training_steps_phase1
    phase2_total = num_training_steps - phase1_steps
    phase2_cosine_steps = phase2_total - num_warmup_steps_2

    def lr_lambda(current_step: int) -> float:
        scale_1 = 1.0
        scale_2 = lr_2 / lr_1

        ratio = _cosine_two_phase_lr_lambda(
            current_step,
            num_warmup_steps_1,
            phase1_steps,
            num_warmup_steps_2,
            phase2_cosine_steps,
        )

        if current_step < phase1_steps:
            return ratio * scale_1
        return ratio * scale_2

    return LambdaLR(optimizer, lr_lambda, last_epoch=last_epoch)


def get_scheduler(
    optimizer,
    lr_scheduler_type: SchedulerType | str,
    num_training_steps: int,
    num_warmup_steps: int,
    num_train_epochs: float | None = None,
    **kwargs,
) -> LambdaLR:
    if isinstance(lr_scheduler_type, str) and lr_scheduler_type == "cosine_two_phase":
        lr_2 = kwargs.pop("lr_2")
        warmup_steps_2 = kwargs.pop("warmup_steps_2", 0)
        k = kwargs.pop("k", None)
        k_epochs = kwargs.pop("k_epochs", None)

        if k is not None and k_epochs is not None:
            raise ValueError("Specify either 'k' or 'k_epochs', not both.")

        if k is not None:
            k_steps = int(k)
        elif k_epochs is not None:
            if num_train_epochs is None or num_train_epochs <= 0:
                raise ValueError(
                    "num_train_epochs must be provided and positive when using k_epochs."
                )
            steps_per_epoch = num_training_steps / num_train_epochs
            k_steps = int(k_epochs * steps_per_epoch)
        else:
            raise ValueError(
                "Either 'k' or 'k_epochs' must be provided for cosine_two_phase scheduler."
            )

        return get_cosine_two_phase_schedule_with_warmup(
            optimizer,
            num_warmup_steps_1=num_warmup_steps,
            num_training_steps_phase1=k_steps,
            num_warmup_steps_2=warmup_steps_2,
            num_training_steps=num_training_steps,
            lr_2=lr_2,
            **kwargs,
        )

    scheduler_type = (
        SchedulerType(lr_scheduler_type)
        if isinstance(lr_scheduler_type, str)
        else lr_scheduler_type
    )

    if scheduler_type == SchedulerType.COSINE:
        return get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
            **kwargs,
        )

    raise ValueError(f"Unknown scheduler type: {scheduler_type}")
