import torch

def collate_items(x: list[tuple[torch.Tensor, list[int]]], pad_encoding: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Parameters
    ----------------
    x: Список кортежей "картинка - описание". Картинка в формате torch.Tensor C x H x W, 
    описание в формате списка индексов токенов

    Returns
    ----------------
    Тензор изображений B x C x H x W, тензор описаний B x L x 1, где L - длина самой 
    длинной последовательности. Более короткие последовательности дополняются 
    pad_encoding до этой длины
    """

    pictures = [item[0] for item in x]
    sequences = [item[1] for item in x]

    max_seq_len = max(len(i) for i in sequences)
    sequences = [i + [pad_encoding]*(max_seq_len - len(i)) for i in sequences]
    sequences = [torch.tensor(i) for i in sequences]
    return torch.stack(pictures), torch.stack(sequences)