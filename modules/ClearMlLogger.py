from pytorch_lightning.loggers.logger import Logger
from pytorch_lightning.utilities import rank_zero_only
from clearml import Task
import torch

class ClearMlLogger(Logger):

    def __init__(self, task: Task):
        self.task = task

    @property
    def name(self):
        return "ClearML Logger"

    @property
    def version(self):
        return self.task.id

    @rank_zero_only
    def log_hyperparams(self, params: dict):
        current_parameters = self.task.get_parameters()
        if current_parameters is None or len(current_parameters) == 0: self.task.set_parameters(params)
        else:
            for key, value in params.items(): self.task.set_parameter(key, value)

    @rank_zero_only
    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        logger = self.task.get_logger()
        for name, value in metrics.items():
            if name.endswith('loss'): logger.report_scalar('Loss', name, value, step) # pyright: ignore[reportArgumentType]
            elif name.startswith('lr'): logger.report_scalar('Learning Rate', name, value, step) # pyright: ignore[reportArgumentType]
            else: logger.report_scalar(name.capitalize(), name, value, step) # pyright: ignore[reportArgumentType]

    @rank_zero_only
    def log_image(self, image: torch.Tensor, title, series, step: int):
        logger = self.task.get_logger()
        logger.report_image(title, series, step, image=image.detach().cpu().permute([1, 2, 0]).numpy(), delete_after_upload=True)

    def report_histogram(self, *args, **kwargs):
        logger = self.task.get_logger()
        logger.report_histogram(*args, **kwargs)

    @rank_zero_only
    def save(self):
        # Optional. Any code necessary to save logger data goes here
        pass

    @rank_zero_only
    def finalize(self, status):
        # Optional. Any code that needs to be run after training
        # finishes goes here
        self.task.flush()
