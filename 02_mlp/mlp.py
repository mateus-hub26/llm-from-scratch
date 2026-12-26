import torch
import torch.nn.functional as F
import torch.nn as nn

def build_vocab(txt):
    chars = sorted(set(txt))
    stoi = {}
    itos = {}

    for i, c in enumerate(chars):
        stoi[c] = i
        itos[i] = c

    def encode(texto):
        out = []
        for caractere in texto:
            out.append(stoi[caractere])
        return out

    def decode(numbers):
        out = []
        for n in numbers:
            out.append(itos[n])
        return "".join(out)

    return encode, decode

def get_batch(data, batch_size, block_size):
    ix = torch.randint(0, len(data)- block_size, (batch_size,))
    t = torch.arange(block_size)
    pos = ix[:, None] + t
    x = data[pos]
    y = data[ix + block_size]
    return x,y


if __name__ == "__main__":
    with open("input.txt", encoding="utf-8") as f:
        txt = f.read()
    encode, decode = build_vocab(txt)
    ids =  torch.tensor(encode(txt))
    n_treino = int(0.9*len(ids)) 
    train_ids = ids[:n_treino]
    val_ids = ids[n_treino:]

    block_size = 8
    batch_size = 4
    data = torch.arange(100)
    x, y = get_batch(data,batch_size, block_size)
    print(x.shape, y.shape)
    print(x)
    print(y)