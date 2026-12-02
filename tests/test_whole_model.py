import torch
import torchvision
from modules import CaptioningModel, Config
from BackwardTestCase import BackwardTestCase

WORD_EMBEDDING_SIZE = 32
IMAGE_SIDE = 96

class TestCaptioningModel(BackwardTestCase):
    """
    MobileNetV3 как бэкбон, игрушечный словарь, случайные эмбеддинги
    """
    __unittest_skip__ = False

    backbone: torch.nn.Module
    vocabulary: dict[str, int]
    emb_mx: torch.Tensor
    config: Config

    @classmethod
    def setUpClass(cls) -> None:
        cls.backbone = torchvision.models.mobilenet_v3_small().features
        cls.backbone.pop(12)
        cls.backbone.requires_grad_(False).eval()

        known_tokens = "Mary had a lamb".split(' ')
        cls.vocabulary = {known_tokens[i]: i for i in range(len(known_tokens))}
        cls.emb_mx = torch.randn((len(known_tokens), WORD_EMBEDDING_SIZE))
        cls.config = Config(
            EMBEDDING_SIZE=IMAGE_SIDE, # берем MobileNet без последнего блока
            PATCHES_NUM=9, # Размер изображения должен быть 96x96
            WORD_EMBEDDING_SIZE=WORD_EMBEDDING_SIZE,
            KQ_SIZE=32,
            VOCABULARY_SIZE=len(cls.vocabulary),
            LONGEST_DESCRIPTION_LEN = 20
        )

    def setUp(self) -> None:
        self.model = CaptioningModel(self.backbone, self.vocabulary, self.emb_mx, self.config)

    def test_forward_pass(self):
        """
        Проверяем прямой проход модели в том виде, в каком он будет выполняться при тренировке: предсказание
        следующего токена для каждого токена входной последовательности; input is batched
        """
        batch_size = 5
        seq_len = 7
        image = torch.rand((batch_size, 3, IMAGE_SIDE, IMAGE_SIDE))
        prev_tokens = torch.randint(0, len(self.vocabulary), (batch_size, seq_len))
        prev_tokens[:, 0] = len(self.vocabulary) + CaptioningModel.BOS_TOKEN_OFFSET
        prev_tokens[:, -1] = len(self.vocabulary) + CaptioningModel.EOS_TOKEN_OFFSET
        prev_tokens[..., -1, -2] = len(self.vocabulary) + CaptioningModel.PAD_TOKEN_OFFSET
        expected_output_size = len(self.vocabulary) + len(self.model.special_tokens)

        result = self.model(image, prev_tokens)
        self.assertEqual(result.shape, (batch_size, seq_len, expected_output_size))
        self.assertGreater(result.abs().mean().item(), 1e-6)
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(
            torch.allclose(result.sum(dim=-1), torch.ones((batch_size, seq_len)), atol=1e-5)
        )

        self._assertNonZeroGradients(self.model, image, prev_tokens)

    def test_predict_caption(self):
        """
        Проверяем режим инференса модели - предсказание заголовка к единственной картинке токен за токеном        
        """
        self.model.eval()
        image = torch.rand((1, 3, IMAGE_SIDE, IMAGE_SIDE))
        max_len = 25

        result = self.model.predict_caption(image, max_len)

        self.assertLessEqual(len(result.split(' ')), max_len)