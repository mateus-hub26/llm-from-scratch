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
    y = data[pos + 1]
    return x,y

class Head(nn.Module):
    def __init__(self,n_emb,head_size,block_size):
        super().__init__()
        self.query = nn.Linear(n_emb, head_size, bias=False)
        self.key = nn.Linear(n_emb, head_size, bias=False)
        self.value = nn.Linear(n_emb, head_size, bias=False)
        self.head_size = head_size
        self.register_buffer("mascara",torch.tril(torch.ones(block_size,block_size)))

    def forward(self,x):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        scores = q @ k.transpose(-2,-1)
        scores = scores / self.head_size ** 0.5
        T = x.shape[1]
        scores = scores.masked_fill(self.mascara[:T, :T] == 0, float("-inf"))
        pesos = F.softmax(scores, dim=-1)
        return pesos @ v

class MultiHead(nn.Module):
    def __init__(self, n_emb, n_heads, block_size):
        super().__init__()
        head_size = n_emb // n_heads
        self.heads = nn.ModuleList([Head(n_emb, head_size, block_size) for _ in range(n_heads)])
        self.proj = nn.Linear(n_emb, n_emb)

    def forward(self, x):
        saidas = [h(x) for h in self.heads]
        x = torch.cat(saidas, dim=-1)
        return self.proj(x)


class FeedForward(nn.Module):
    def __init__(self, n_emb):
        super().__init__()
        self.expande = nn.Linear(n_emb, n_emb * 4)
        self.reduz = nn.Linear(n_emb * 4, n_emb)

    def forward(self, x):
        x = self.expande(x)          # expande
        x = F.gelu(x)          # gelu
        x = self.reduz(x)          # reduz
        return x

class Block(nn.Module):
    def __init__(self, n_emb, n_heads, block_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_emb)
        self.attn = MultiHead(n_emb,n_heads,block_size)
        self.ln2 = nn.LayerNorm(n_emb)
        self.ff = FeedForward(n_emb)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self, V, n_emb, n_heads, n_blocos, block_size):
        super().__init__()
        self.tok_emb = nn.Embedding(V, n_emb)
        self.pos_emb = nn.Embedding(block_size, n_emb)
        self.blocos = nn.Sequential(*[Block(n_emb, n_heads, block_size) for _ in range(n_blocos)])
        self.ln_f = nn.LayerNorm(n_emb)
        self.saida = nn.Linear(n_emb, V)

    def forward(self, x):
        T = x.shape[1]
        tok = self.tok_emb(x)                     # (B, T, n_emb)
        pos = self.pos_emb(torch.arange(T))       # (T, n_emb)
        x = pos + tok    # junta o que é com onde está
        x = self.blocos(x)          # passa pelos blocos
        x = self.ln_f(x)          # normaliza
        return self.saida(x)       # scores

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
    torch.manual_seed(42)
    model = GPT(V=V, n_emb=24, n_heads=4, n_blocos=3, block_size=block_size)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for passo in range(5000):
        x, y = get_batch(train_ids,batch_size = 256, block_size = block_size)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, V), y.view(-1))  
        opt.zero_grad()
        loss.backward()
        opt.step()
        if(passo % 500 == 0):
            print("treino:" ,loss.item())
            with torch.no_grad():
                xv, yv = get_batch(val_ids, batch_size=2000, block_size=block_size)
                logitsv = model(xv)
                loss_val = F.cross_entropy(logitsv.view(-1, V), yv.view(-1))                
                print("val:", loss_val.item())
