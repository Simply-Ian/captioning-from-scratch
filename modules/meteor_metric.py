import torch
import nltk
from nltk.translate.meteor_score import single_meteor_score
from torchmetrics import Metric

nltk.download('wordnet', quiet=True)

# TODO: тесты, добавить вычисление в код модели
class Meteor(Metric):
    is_differentiable = False
    higher_is_better = True
    full_state_update = False

    def __init__(self):
        super().__init__()
        self.add_state('accum_score', default=torch.tensor(0.0), dist_reduce_fx='sum')
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, pred: list[str], target: list[str]):
        """
        Parameters:
        ---------------
        pred, target: списки предсказанных и gt описаний. Каждое описание преставляет собой 
        строку, в которой токены разделены пробелами, без <BOS> и <EOS>
        """
        for pred_sentence, target_sentence in zip(pred, target):
            self.accum_score += single_meteor_score(target_sentence.split(' '), pred_sentence.split(' '))
        self.total += len(target)

    def compute(self): 
        return self.accum_score.float() / self.total.float() # pyright: ignore[reportAttributeAccessIssue]