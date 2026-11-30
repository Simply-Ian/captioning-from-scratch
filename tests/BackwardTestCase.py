import unittest
import torch
from abc import ABC

@unittest.skip('Абстрактный класс, определяющий проверку градиентов')
class BackwardTestCase(unittest.TestCase, ABC):
    """
    Представляет тест-кейс, который может вызвать для результата прямого
    прохода модуля функцию ошибки и посчитать градиенты по весам модуля.
    Проверяет, что градиенты по праметрам модели после этого не равны нулю.
    """

    def _assertNonZeroGradients(self, model: torch.nn.Module, *inputs):
        """
        Parameters
        --------------
        model: ожидает, что модель в режиме обучения и не заморожена
        """
        self.assertTrue(any(i.requires_grad for i in model.parameters()), "Все веса модели заморожены")
        result = model(*inputs)

        loss = result.square().mean()
        loss.backward()

        for param in model.parameters():
            if param.grad is None: continue
            self.assertGreater(param.grad.abs().mean(), 1e-8)