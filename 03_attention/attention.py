import torch
import torch.nn.functional as F
import torch.nn as nn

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

if __name__ == "__main__":
    torch.manual_seed(42)
    head = Head(n_emb=24, head_size=16, block_size=8)

    x = torch.randn(4, 8, 24)
    saida1 = head(x)

    x2 = x.clone()
    x2[:, 7, :] = torch.randn(4, 24)    # muda só o último caractere
    saida2 = head(x2)

    curto = head(x[:, :3])   

    mh = MultiHead(n_emb=24, n_heads=4, block_size=8)
    s1 = mh(x)
    s2 = mh(x2)
    print(s1.shape) #(4,8,24)
    print(torch.allclose(s1[:, :7], s2[:, :7], atol=1e-6))
    print(torch.allclose(s1[:, 7], s2[:, 7], atol=1e-6))
    print(sum(p.numel() for p in mh.parameters()))

