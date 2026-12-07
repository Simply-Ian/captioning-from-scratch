import torch
from .config import Config
from .encoder import *
from .decoder import *

class ExtendedEmbeddingWrapper(torch.nn.Embedding):

    def __init__(self, weight: torch.Tensor, additional_rows: int, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.weight = torch.nn.Parameter(weight)
        self.additional_rows = torch.nn.Parameter(torch.empty((additional_rows, self.embedding_dim)))
        torch.nn.init.kaiming_normal_(self.additional_rows, nonlinearity='relu', mode='fan_out')

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        Parameters:
        -------------------
        input: тензор B x Lw, каждый элемент батча - последовательность индексов токенов в словаре
        """
        input = input.to(self.weight.device)
        is_special = input >= self.num_embeddings
        base_input = input.clamp(max=self.num_embeddings - 1)
        extra_input = (input - self.num_embeddings).clamp(min=0, max=self.additional_rows.shape[0] - 1)
        base = super().forward(base_input)
        extra = self.additional_rows[extra_input]
        return torch.where(is_special.unsqueeze(-1), extra, base)
    
# Последние четыре эмбеддинга (не в диапазоне индексов словаря) - специальные
class CaptioningModel(torch.nn.Module):
    PAD_TOKEN_OFFSET = 0
    BOS_TOKEN_OFFSET = 1
    EOS_TOKEN_OFFSET = 2
    UNK_TOKEN_OFFSET = 3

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
        self.special_tokens = ['<PAD>', config.bos_token, config.eos_token, config.unk_token]

        self.encoder = TransformerEncoder([
            EncoderBlock(config.EMBEDDING_SIZE, config.KQ_SIZE, 5, 2*config.EMBEDDING_SIZE, config.DROPOUT_RATE),
            EncoderBlock(config.EMBEDDING_SIZE, config.KQ_SIZE, 5, 2*config.EMBEDDING_SIZE, config.DROPOUT_RATE),
            EncoderBlock(config.EMBEDDING_SIZE, config.KQ_SIZE, 5, 2*config.EMBEDDING_SIZE, config.DROPOUT_RATE),
            EncoderBlock(config.EMBEDDING_SIZE, config.KQ_SIZE, 5, 2*config.EMBEDDING_SIZE, config.DROPOUT_RATE)
        ],
        config.PATCHES_NUM,
        config.EMBEDDING_SIZE, 
        config.DROPOUT_RATE)

        self.decoder = TransformerDecoder([
                DecoderBlock(config.WORD_EMBEDDING_SIZE, config.KQ_SIZE, config.EMBEDDING_SIZE, 5, 2*config.EMBEDDING_SIZE, config.DROPOUT_RATE),
                DecoderBlock(config.WORD_EMBEDDING_SIZE, config.KQ_SIZE, config.EMBEDDING_SIZE, 5, 2*config.EMBEDDING_SIZE, config.DROPOUT_RATE),
                DecoderBlock(config.WORD_EMBEDDING_SIZE, config.KQ_SIZE, config.EMBEDDING_SIZE, 5, 2*config.EMBEDDING_SIZE, config.DROPOUT_RATE),
                DecoderBlock(config.WORD_EMBEDDING_SIZE, config.KQ_SIZE, config.EMBEDDING_SIZE, 5, 2*config.EMBEDDING_SIZE, config.DROPOUT_RATE)
            ],
            config.WORD_EMBEDDING_SIZE,
            config.EMBEDDING_SIZE,
            self.known_tokens_number, # Индексы специальных токенов - последние 3
            config.LONGEST_DESCRIPTION_LEN, 
            config.DROPOUT_RATE
        )

        self.embedding = ExtendedEmbeddingWrapper(embedding_mx, 4, config.VOCABULARY_SIZE, config.WORD_EMBEDDING_SIZE)
        self.config = config

    def forward(self, x: torch.Tensor, prev_tokens: torch.Tensor):
        """
        Напрямую вызывать этот метод извне лучше только для обучения. Для инференса есть `predict_caption()`, 
        который пропускает изображение через энкодер лишь единожды и генерует последовательность токенов один за другим.
        Этот метод при каждом вызове пропускает изображения через энкодер и генерирует описания целиком на основе gt-описаний
        с помощью masked self-attention.
        :param x: батч изображений размера B x H x W x C
        :param prev_tokens: batch of sequences of token indices that encodes descriptions of the passed images. Each sequence must
            begin with <BOS> and end with <EOS>. B x Lw
        :returns: батч предсказанных последовательностей размера B x L x V, где V - размерность словаря. Каждый вектор 
        размерности L хранит вероятности токенов (после softmax)
        """
        x = self.backbone(x) # B x C' x H' x W'
        x = self.__tokenize_fmap(x) # B x L x E
        encoder_out = self.encoder(x) # B x L x E

        padding_mask = (prev_tokens == self.config.VOCABULARY_SIZE + self.PAD_TOKEN_OFFSET)
        prev_embeddings = self.embedding(prev_tokens)
        return self.decoder(prev_embeddings, encoder_out, padding_mask=padding_mask) # B x L x V

    def __tokenize_fmap(self, fmap: torch.Tensor) -> torch.Tensor:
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
        x = self.__tokenize_fmap(x) # B x L x E
        encoder_out = self.encoder(x) # B x L x E

        previous_tokens_idx = [
            torch.tensor(self.config.VOCABULARY_SIZE + self.BOS_TOKEN_OFFSET)
        ]
        token_decoded = ''
        while token_decoded != self.config.eos_token and (max_length_words is None or len(decoded_words) < max_length_words):
            previous_tokens_idx_tensor = torch.tensor(previous_tokens_idx).unsqueeze(dim=0) # pyright: ignore[reportArgumentType] # 1 x L x Ew
            token_idx, token_decoded = self.__predict_next_token(encoder_out, previous_tokens_idx_tensor)
            previous_tokens_idx.append(token_idx) # pyright: ignore[reportArgumentType]
            decoded_words.append(token_decoded) 

        return ' '.join(decoded_words)

    def __predict_next_token(self, encoder_out: torch.Tensor, prev_tokens: torch.Tensor) -> tuple[torch.Tensor, str]:
        """
        Предсказывает следующий токен из описания одной отдельно взятой картинки: получает распределение вероятностей от 
        декодера, жадно декодирует его в строку
        :param encoder_out: выход энкодера 1 x L x E
        :param prev_tokens: предыдущие токены последовательности 1 x prev_len x Ew, где Ew - размерность текстового предобученного эмбеддинга
        :return: строковое представление и эмбеддинг следующего токена
        """
        padding_mask = (prev_tokens == self.config.VOCABULARY_SIZE + self.PAD_TOKEN_OFFSET)
        prev_embeddings = self.embedding(prev_tokens)
        distribution = self.decoder(prev_embeddings, encoder_out, padding_mask=padding_mask)
        token_idx = distribution[0, -1].argmax()
        token_decoded = self.decode_token_index(token_idx)
        # 1 x Ew, str
        return token_idx, token_decoded

    def decode_token_index(self, token_idx: int) -> str:
        # Обработка специальных токенов
        if token_idx > self.config.VOCABULARY_SIZE - 1: 
            spec_token_idx = token_idx - self.config.VOCABULARY_SIZE
            return self.special_tokens[spec_token_idx]

        token_decoded = self.back_vocabulary[token_idx]
        return token_decoded

    @property
    def known_tokens_number(self):
        return len(self.vocabulary) + len(self.special_tokens)