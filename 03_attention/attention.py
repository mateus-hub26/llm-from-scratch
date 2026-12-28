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

if __name__ == "__main__":
    torch.manual_seed(42)
    head = Head(n_emb=24, head_size=16, block_size=8)

    x = torch.randn(4, 8, 24)
    saida1 = head(x)

    x2 = x.clone()
    x2[:, 7, :] = torch.randn(4, 24)    # muda só o último caractere
    saida2 = head(x2)

    curto = head(x[:, :3])   
    print(curto.shape)
    print(torch.allclose(curto, saida1[:, :3], atol=1e-6))