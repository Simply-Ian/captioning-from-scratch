"""
Analyses the overall captions of photos, tokenizes them and packs embeddings for the encountered words into a file.
Creates two files: vocab.json for vocabulary (token - idx mapping) and emb12k.pt for embedding matrix.

Neither vocabulary, nor embedding matrix include special tokens.
Usage: python 3 extract_embeddings.py <captions_file> -o <vocab file> <embeddings file>
"""
import torch
import json
import sys

def preprocess_caption(caption: str):
    erased_chars = ['\"', '\n']
    for c in erased_chars: caption = caption.replace(c, '')
    return caption.replace('-', ' - ').lower()

def create_vectors_map(vec_fp: str, required_tokens: set):
    """
    Returns
    ----------------
    Словарь "слово - позиция в файле, с которой начинается запись вектора"
    """
    FILE = open(vec_fp, 'r')
    FILE.readline()
    embeddings = []
    vocab = dict()
    token_idx = 0
    while True:
        line = FILE.readline()
        if line == '': break
        line_parts = line.split(' ')
        token = line_parts[0].lower()
        if token not in required_tokens: continue

        vocab[token] = token_idx
        embeddings.append(torch.tensor([float(i) for i in line_parts[1:]]))
        token_idx += 1
        required_tokens.remove(token) # Защита от токенов, отличающихся только заглавной/строчной буквой
    return vocab, torch.stack(embeddings)

captions_fp = sys.argv[1]
vocab_fp, emb_fp = sys.argv[sys.argv.index('-o') + 1:]

token_set = set()
with open(captions_fp, 'r') as FILE:
    FILE.readline()
    while True:
        caption = FILE.readline()
        if caption == '': break
        caption = preprocess_caption(caption[caption.index(',') + 1:])
        tokens = [i for i in caption.split(' ') if i]
        token_set |= set(tokens)

vocab, emb_mx = create_vectors_map('wiki-news-300d-1M-subword.vec', token_set.copy())

with open(vocab_fp, 'w') as FILE:
    json.dump(vocab, FILE)
torch.save(emb_mx, emb_fp)

print(f'Extracted {len(token_set)} unique tokens from captions. Embeddings for {len(emb_mx)} of them found')