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

class MLP(nn.Module):
    def __init__(self,V ,block_size,n_emb,n_hidden):
        super().__init__()
        self.embedding = nn.Embedding(V,n_emb)
        self.oculta = nn.Linear(n_emb * block_size,n_hidden)
        self.saida = nn.Linear(n_hidden,V)

    def forward(self,x):
        x = self.embedding(x)
        x = x.view(x.shape[0],-1)
        x = self.oculta(x)
        x = torch.tanh(x)
        x = self.saida(x)
        return x

if __name__ == "__main__":
    with open("input.txt", encoding="utf-8") as f:
        txt = f.read()
    encode, decode = build_vocab(txt)
    ids =  torch.tensor(encode(txt))
    n_treino = int(0.9*len(ids)) 
    train_ids = ids[:n_treino]
    val_ids = ids[n_treino:]
    block_size = 8
    V = len(set(txt))
    model = MLP(V,block_size,n_emb=24,n_hidden=128)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for passo in range(5000):
        x, y = get_batch(train_ids,batch_size = 256, block_size = block_size)
        logits = model(x)
        loss = F.cross_entropy(logits,y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if(passo % 500 == 0):
            print("treino:" ,loss.item())
            with torch.no_grad():
                xv, yv = get_batch(val_ids, batch_size=20000, block_size=block_size)
                logitsv = model(xv)
                loss_val = F.cross_entropy(logitsv,yv)
                print("val:", loss_val.item())
