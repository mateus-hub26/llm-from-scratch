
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

if __name__ == "__main__":
    with open("input.txt", encoding="utf-8") as f:
        txt = f.read()
    import torch
    encode , decode = build_vocab(txt)
    V = len(sorted(set(txt)))
    contagens = cont_bigram(txt)
    ordenado = sorted(contagens.items(), key=lambda s: s[1], reverse=True)
    N = torch.zeros(V,V, dtype=torch.int32)

    for (a,b), n in contagens.items():
        N[encode(a)[0],encode(b)[0]] = n

    P = N.float()
    P = P / P.sum(dim=1, keepdim=True)
    ids = torch.tensor(encode(txt))
    probs = P[ids[:-1],ids[1:]]
    loss = -torch.log(probs).mean()
    print(loss)