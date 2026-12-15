"""
GPU-accelerated GPT training and inference in PyTorch, preserving the
microgpt architecture and hyperparameter design from @karpathy.
"""

import os
import random
import time
import torch
import torch.nn.functional as F

random.seed(42)
torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type == 'cuda':
    torch.cuda.manual_seed_all(42)
    print(f"using device: cuda ({torch.cuda.get_device_name(0)})")
else:
    print("using device: cpu")

# Let there be a Dataset `docs`: list[str] of documents (e.g. a list of names)
if not os.path.exists('input.txt'):
    import urllib.request
    names_url = 'https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt'
    urllib.request.urlretrieve(names_url, 'input.txt')
with open('input.txt', encoding='utf-8') as f:
    docs = [line.strip() for line in f if line.strip()]
random.shuffle(docs)
print(f"num docs: {len(docs)}")

# Let there be a Tokenizer to translate strings to sequences of integers ("tokens") and back
uchars = sorted(set(''.join(docs)))
BOS = len(uchars)
vocab_size = len(uchars) + 1
print(f"vocab size: {vocab_size}")

# Initialize the parameters on the target device (CPU or CUDA GPU)
n_layer = 1
n_embd = 16
block_size = 16
n_head = 4
head_dim = n_embd // n_head

def make_param(nout, nin, std=0.08):
    """Create a normally initialized learnable matrix parameter on the target device."""
    return torch.nn.Parameter(torch.randn(nout, nin, device=device) * std)

state_dict = {
    'wte': make_param(vocab_size, n_embd),
    'wpe': make_param(block_size, n_embd),
    'lm_head': make_param(vocab_size, n_embd),
}
for i in range(n_layer):
    state_dict[f'layer{i}.attn_wq'] = make_param(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wk'] = make_param(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wv'] = make_param(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wo'] = make_param(n_embd, n_embd)
    state_dict[f'layer{i}.mlp_fc1'] = make_param(4 * n_embd, n_embd)
    state_dict[f'layer{i}.mlp_fc2'] = make_param(n_embd, 4 * n_embd)
params = list(state_dict.values())
print(f"num params: {sum(p.numel() for p in params)}")

# Pre-encode all documents into padded tensors on device to avoid CPU-GPU transfer overhead
char_to_id = {ch: idx for idx, ch in enumerate(uchars)}
encoded_x = []
encoded_y = []
for doc in docs:
    tokens = [BOS] + [char_to_id[ch] for ch in doc] + [BOS]
    n = min(block_size, len(tokens) - 1)
    encoded_x.append(tokens[:n] + [BOS] * (block_size - n))
    encoded_y.append(tokens[1:n + 1] + [-100] * (block_size - n))
X = torch.tensor(encoded_x, dtype=torch.long, device=device)
Y = torch.tensor(encoded_y, dtype=torch.long, device=device)

def rmsnorm(x):
    """Apply root-mean-square normalization across the last dimension."""
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5)

def gpt(idx):
    """Compute causal next-token logits for token index batch `idx` of shape (B, T)."""
    B, T = idx.shape
    pos = torch.arange(T, device=idx.device)
    x = state_dict['wte'][idx] + state_dict['wpe'][pos]
    x = rmsnorm(x)

    causal_mask = torch.triu(
        torch.ones(T, T, device=idx.device, dtype=torch.bool), diagonal=1
    )

    for li in range(n_layer):
        # 1) Multi-head causal Attention block
        x_residual = x
        x = rmsnorm(x)
        q = F.linear(x, state_dict[f'layer{li}.attn_wq']).view(B, T, n_head, head_dim).transpose(1, 2)
        k = F.linear(x, state_dict[f'layer{li}.attn_wk']).view(B, T, n_head, head_dim).transpose(1, 2)
        v = F.linear(x, state_dict[f'layer{li}.attn_wv']).view(B, T, n_head, head_dim).transpose(1, 2)
        attn_logits = (q @ k.transpose(-2, -1)) * (head_dim ** -0.5)
        attn_logits = attn_logits.masked_fill(causal_mask, float('-inf'))
        attn_weights = F.softmax(attn_logits, dim=-1)
        x_attn = (attn_weights @ v).transpose(1, 2).contiguous().view(B, T, n_embd)
        x = F.linear(x_attn, state_dict[f'layer{li}.attn_wo']) + x_residual

        # 2) MLP block
        x_residual = x
        x = rmsnorm(x)
        x = F.linear(x, state_dict[f'layer{li}.mlp_fc1'])
        x = F.relu(x)
        x = F.linear(x, state_dict[f'layer{li}.mlp_fc2']) + x_residual

    return F.linear(x, state_dict['lm_head'])

# Let there be Adam, the blessed optimizer
learning_rate, beta1, beta2, eps_adam = 0.01, 0.85, 0.99, 1e-8
optimizer = torch.optim.Adam(params, lr=learning_rate, betas=(beta1, beta2), eps=eps_adam)

# Vectorized mini-batch training on GPU
batch_size = 64
num_steps = 100000
if device.type == 'cuda':
    torch.cuda.synchronize()
t0 = time.perf_counter()

for step in range(num_steps):
    ix = torch.randint(0, len(docs), (batch_size,), device=device)
    logits = gpt(X[ix])
    loss = F.cross_entropy(logits.view(-1, vocab_size), Y[ix].view(-1), ignore_index=-100)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    lr_t = learning_rate * (1 - step / num_steps)
    for group in optimizer.param_groups:
        group['lr'] = lr_t
    optimizer.step()

    if step == 0 or (step + 1) % 50 == 0 or step == num_steps - 1:
        print(f"step {step+1:4d} / {num_steps:4d} | loss {loss.item():.4f} | lr {lr_t:.6f}")

if device.type == 'cuda':
    torch.cuda.synchronize()
print(f"training finished in {time.perf_counter() - t0:.2f}s")

# Inference: may the model babble back to us
temperature = 0.5
print("\n--- inference (new, hallucinated names) ---")
with torch.no_grad():
    for sample_idx in range(20):
        tokens = [BOS]
        sample = []
        for _ in range(block_size):
            idx = torch.tensor([tokens], dtype=torch.long, device=device)
            logits = gpt(idx)[0, -1]
            probs = F.softmax(logits / temperature, dim=-1)
            token_id = torch.multinomial(probs, num_samples=1).item()
            if token_id == BOS:
                break
            sample.append(uchars[token_id])
            tokens.append(token_id)
        print(f"sample {sample_idx+1:2d}: {''.join(sample)}")