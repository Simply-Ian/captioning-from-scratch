from unittest import TestCase
from modules.meteor_metric import Meteor, single_meteor_score
import torch

class TestMeteor(TestCase):

    def test_averaging(self):
        pred = [
            'It is a guide to action which ensures that the military always obeys the commands of the party',
            'non matching hypothesis',
            "The quick brown fox jumps over the lazy dog"
        ]
        gt = [
            'It is a guide to action that ensures that the military will forever heed Party commands',
            'this is a cat',
            "A fast brown fox leaps over a lazy dog"
        ]
        metric = Meteor()
        expected_metric_val = torch.tensor([single_meteor_score(i.split(' '), j.split(' ')) for i, j in zip(gt, pred)]).mean()

        metric.update(pred, gt)
        metric_val = metric.compute()

        self.assertAlmostEqual(metric_val.item(), expected_metric_val.item(), places=3)