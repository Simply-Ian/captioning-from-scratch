def preprocess_caption(caption: str):
    erased_chars = ['\"', '\n', '~', '=', '*', '@', '#']
    for c in erased_chars: caption = caption.replace(c, '')
    return caption.lower()

def tokenize(caption: str):
    splitters = ".,();:\"'/[]!?#+-" + ''.join(map(str, range(0, 10)))
    splitters_with_space = [f' {s} ' for s in splitters]
    for s, r in zip(splitters, splitters_with_space):
        caption = caption.replace(s, r)
    return [i for i in caption.split(' ') if i]