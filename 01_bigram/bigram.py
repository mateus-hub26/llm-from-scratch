with open("input.txt", encoding="utf-8") as f:
    txt = f.read()
chars = sorted(set(txt))
V = len(chars)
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
    contagens = cont_bigram(txt)
    print(sum(contagens.values()))
    ordenado = sorted(contagens.items(), key=lambda s: s[1], reverse=True)
    print(ordenado[:5])
