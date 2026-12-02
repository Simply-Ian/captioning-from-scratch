from pytorch_lightning.loggers.logger import Logger
from pytorch_lightning.utilities import rank_zero_only

class ClearMlLogger(Logger):
    """
    TODO:
    - report LR, train loss, train metrics each N steps
    - report val_loss, metrics and output example compared to GT each N steps
    - report hyperparameters, including batch size
    """
    @property
    def name(self):
        return "ClearML Logger"

    @property
    def version(self):
        # Return the experiment version, int or str.
        return "0.1"

    @rank_zero_only
    def log_hyperparams(self, params):
        # params is an argparse.Namespace
        # your code to record hyperparameters goes here

        # TODO: hyperparameter accumulation to avoid overwriting or set parameters one by one
        pass

    @rank_zero_only
    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        # metrics is a dictionary of metric names and values
        # your code to record metrics goes here
        pass

    @rank_zero_only
    def save(self):
        # Optional. Any code necessary to save logger data goes here
        pass

    @rank_zero_only
    def finalize(self, status):
        # Optional. Any code that needs to be run after training
        # finishes goes here
        pass