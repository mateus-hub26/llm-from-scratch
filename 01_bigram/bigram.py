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


def cont_bigram(texto):
    pares = zip(texto[:-1], texto[1:])
    cont_par = {}
    for par in pares:
        if par not in cont_par:
            cont_par[par] = 1
        else:
            cont_par[par] += 1
    return cont_par

def calc_loss(P, ids):
    probs = P[ids[:-1], ids[1:]]
    perda = -torch.log(probs).mean()
    return perda

def softmax(W):
    W = torch.exp(W)
    W = W / W.sum(dim = 1, keepdim= True)
    return W


if __name__ == "__main__":
    with open("input.txt", encoding="utf-8") as f:
        txt = f.read()
    encode , decode = build_vocab(txt)
    V = len(set(txt))
    ids = torch.tensor(encode(txt))
    n_treino = int(0.9*len(ids))
    train_ids = ids[:n_treino]
    val_ids = ids[n_treino:]
    
    contagens = cont_bigram(txt[:n_treino])
    ordenado = sorted(contagens.items(), key=lambda s: s[1], reverse=True)
    N = torch.zeros(V,V, dtype=torch.int32)

    for (a,b), n in contagens.items():
        N[encode(a)[0],encode(b)[0]] = n

    P = N.float() + 1
    P = P / P.sum(dim=1, keepdim=True)

    torch.manual_seed(42)
    model = nn.Embedding(V, V)
    opt = torch.optim.SGD(model.parameters(), lr = 50)
    
    lr = 50
    x = train_ids[:-1]
    y = train_ids[1:]

    batch_size = 4096

    for passo in range(200):
        ix = torch.randint(0, len(x), (batch_size,))
        logits = model(x[ix])
        loss = F.cross_entropy(logits,y[ix])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if passo % 20 == 0:
            print(passo, loss.item())

