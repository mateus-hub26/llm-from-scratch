*Building lenguage models from scratch in PyTorch, step by step: bigram -> MLP -> GPT*

All code was typed by me. I used an AI tutor for hints, concept explanations and code review, but not to generate code.

## Data


The bigram model is trained on Tiny Shakespeare (~1.1M characters).

Download it into `01_bigram/`:

```bash

cd 01_bigram

curl-o input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```
