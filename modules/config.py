from dataclasses import dataclass

@dataclass
class Config:
    # Размерность векторов значений в блоках внимания
    EMBEDDING_SIZE: int
    # Размерность предобученных векторных представлений слов
    WORD_EMBEDDING_SIZE: int
    # Размерность векторов ключей и запросов
    KQ_SIZE: int
    # Количество токенов, в которые преобразуется карта признаков
    PATCHES_NUM: int
    # Размер готового словаря
    VOCABULARY_SIZE: int
    # Длина самого длинного описания в обучающем датасете, токенов
    LONGEST_DESCRIPTION_LEN: int
    DROPOUT_RATE: float

    eos_token = '<EOS>'
    bos_token = '<BOS>'
    unk_token = '<UNK>'
    pad_token = '<PAD>'