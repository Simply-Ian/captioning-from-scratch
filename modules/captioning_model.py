import torch
from .config import Config
from .encoder import *
from .decoder import *

# Последние три эмбеддинга (не в диапазоне индексов словаря) - специальные
class CaptioningModel(torch.nn.Module):

    def __init__(
        self,
        backbone: torch.nn.Module, 
        vocabulary: dict[str, int], 
        embedding_mx: torch.Tensor,
        config: Config
    ):
        super().__init__()
        self.backbone = backbone
        self.vocabulary = vocabulary
        self.back_vocabulary = list(vocabulary.keys()) # Для конвертации "индекс -> токен". dict начиная с Python 3.7 сохраняет позицию вставки

        self.bos_emb = torch.nn.Parameter(torch.empty((1, config.WORD_EMBEDDING_SIZE)))
        self.eos_emb = torch.nn.Parameter(torch.empty((1, config.WORD_EMBEDDING_SIZE)))
        self.unk_emb = torch.nn.Parameter(torch.empty((1, config.WORD_EMBEDDING_SIZE)))
        for p in (self.bos_emb, self.eos_emb, self.unk_emb): torch.nn.init.kaiming_normal_(p)
        # TODO: нужен эмбеддинг для <PAD>?
        self.special_embeddings = {
            config.bos_token: self.bos_emb,
            config.eos_token: self.eos_emb,
            config.unk_token: self.unk_emb
        }

        self.encoder = TransformerEncoder([
            EncoderBlock(config.EMBEDDING_SIZE, config.KQ_SIZE, 3, 2*config.EMBEDDING_SIZE),
            EncoderBlock(config.EMBEDDING_SIZE, config.KQ_SIZE, 5, 2*config.EMBEDDING_SIZE),
            EncoderBlock(config.EMBEDDING_SIZE, config.KQ_SIZE, 7, 2*config.EMBEDDING_SIZE)
        ],
        config.PATCHES_NUM,
        config.EMBEDDING_SIZE)

        self.decoder = TransformerDecoder([
                DecoderBlock(config.WORD_EMBEDDING_SIZE, config.KQ_SIZE, config.EMBEDDING_SIZE, 3, 2*config.EMBEDDING_SIZE),
                DecoderBlock(config.WORD_EMBEDDING_SIZE, config.KQ_SIZE, config.EMBEDDING_SIZE, 5, 2*config.EMBEDDING_SIZE),
                DecoderBlock(config.WORD_EMBEDDING_SIZE, config.KQ_SIZE, config.EMBEDDING_SIZE, 7, 2*config.EMBEDDING_SIZE)
            ],
            config.WORD_EMBEDDING_SIZE,
            config.VOCABULARY_SIZE + len(self.special_embeddings), # Индексы специальных токенов - последние 3
            config.LONGEST_DESCRIPTION_LEN
        )

        self.embedding = torch.nn.Embedding.from_pretrained(embedding_mx, freeze=True)

        self.config = config

    def forward(self, x: torch.Tensor, prev_tokens: torch.Tensor):
        """
        Напрямую вызывать этот метод извне лучше только для обучения. Для инференса есть `predict_caption()`, 
        который пропускает изображение через энкодер лишь единожды и генерует последовательность токенов один за другим.
        Этот метод при каждом вызове пропускает изображения через энкодер и генерирует описания целиком на основе gt-описаний
        с помощью masked self-attention.
        :param x: батч изображений размера B x H x W x C
        :param prev_tokens: batch of word embeddings that encodes descriptions of the passed images. Each sequence must
            begin with <BOS> and end with <EOS>. B x Lw x Ew
        :returns: батч предсказанных последовательностей размера B x L x V, где V - размерность словаря. Каждый вектор 
        размерности L хранит вероятности токенов (после softmax)
        """
        x = self.backbone(x) # B x C' x H' x W'
        x = self.__tokenize(x) # B x L x E
        encoder_out = self.encoder(x) # B x L x E
        return self.decoder(prev_tokens, encoder_out) # B x L x V

    def __tokenize(self, fmap: torch.Tensor) -> torch.Tensor:
        """
        Режет изображение на патчи 1x1 и вытягивает патчи в вектор.
        // MobileNet уменьшает ширину и высоту в 32 раза, на выходе дает 576 каналов (96, если убрать последний блок)
        :param fmap: карта признаков. B x C x H x W
        """
        depth = fmap.shape[1]
        surface_area = fmap.shape[2] * fmap.shape[3]
        # каждые C значений - один пиксел
        return fmap\
            .permute([0, 2, 3, 1])\
            .reshape((-1, surface_area, depth))\
            .contiguous() 

    def predict_caption(self, x: torch.Tensor, max_length_words=None) -> str:
        """
        Предсказывает описание для картинки
        :param x: предобработанное изображение в формате 1 x H x W x C, RGB.
        :return: строковое описание
        """
        decoded_words = []

        x = self.backbone(x) # B x H' x W' x C'
        x = self.__tokenize(x) # B x L x E
        encoder_out = self.encoder(x) # B x L x E

        previous_tokens_embeddings = [
            self.bos_emb
        ]
        token_decoded = ''
        while token_decoded != self.config.eos_token and (max_length_words is None or len(decoded_words) < max_length_words):
            previous_tokens_embs_tensor = torch.cat(previous_tokens_embeddings).unsqueeze(dim=0) # pyright: ignore[reportArgumentType] # 1 x L x Ew
            token_emb, token_decoded = self.__predict_next_token(encoder_out, previous_tokens_embs_tensor)
            previous_tokens_embeddings.append(token_emb) # pyright: ignore[reportArgumentType]
            decoded_words.append(token_decoded) 

        return ' '.join(decoded_words)

    def __predict_next_token(self, encoder_out: torch.Tensor, previous_tokens: torch.Tensor) -> tuple[torch.Tensor, str]:
        """
        Предсказывает следующий токен из описания одной отдельно взятой картинки: получает распределение вероятностей от декодера, жадно декодирует его в строку
        :param encoder_out: выход энкодера 1 x L x E
        :param previous_tokens: предыдущие токены последовательности 1 x prev_len x Ew, где Ew - размерность текстового предобученного эмбеддинга
        :return: строковое представление и эмбеддинг следующего токена
        """
        distribution = self.decoder(previous_tokens, encoder_out)
        token_idx = distribution[0, -1].argmax()
        # Обработка специальных токенов
        if token_idx > self.config.VOCABULARY_SIZE - 1: return list(self.special_embeddings.items())[token_idx - self.config.VOCABULARY_SIZE][::-1]

        token_emb = self.embedding(token_idx).reshape((1, -1))
        token_decoded = self.back_vocabulary[token_idx]
        # 1 x Ew, str
        return token_emb, token_decoded
