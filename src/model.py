from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn
from pathlib import Path


@dataclass
class ModelConfig:
    n_embd = 768
    n_layers = 12
    init_std = 0.02
    n_heads = 12
    context_length = 1024
    vocab_size = 50304  # from the GPT2 paper with <|endoftext|> token

def softmax(x: Tensor, dim: int, temperature: float = 1.0, eps: float = 1e-8):
    """
    it takes a tensor and returns the softmaxed version with temperature implemented
    """
    if temperature < 0:
        raise ValueError("temperature cannot be less than 0")
    if temperature < eps:
        idx = x.argmax(dim, keepdim=True) # ties are rare due to two floats
        return torch.zeros_like(x).scatter_(dim,idx, 1.0)
    return torch.softmax(x / temperature, dim=dim)



class MultiHeadCausalAttention(nn.Module):
    def __init__(self, n_heads: int, n_embd: int, context_length: int) -> None:
        super().__init__()
        assert n_embd % n_heads == 0
        self.n_heads = n_heads
        self.n_embd = n_embd
        self.c_attn = nn.Linear(n_embd, n_embd * 3)
        self.c_proj = nn.Linear(n_embd, n_embd)
        self.c_proj.SCALED_INIT = 1 # type: ignore TODO: remove

    def forward(self, x: Tensor):
        # get the Q, K, V for each head
        qkv = self.c_attn(x)
        # split into q, k, v
        q, k, v = qkv.split(self.n_embd, dim=-1)
        q = rearrange(q, " ... seq (h dim) -> ... h seq dim", h=self.n_heads)
        k = rearrange(k, " ... seq (h dim) -> ... h seq dim", h=self.n_heads)
        v = rearrange(v, " ... seq (h dim) -> ... h seq dim", h=self.n_heads)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        # concat the head dims
        final = rearrange(attn, "... h seq dim -> ... seq (h dim)")
        # map
        return self.c_proj(final)


class FeedForward(nn.Module):
    def __init__(self, input_features: int) -> None:
        super().__init__()
        self.input_features = input_features
        self.c_fc = nn.Linear(input_features, 4 * input_features)
        self.gelu = nn.GELU(approximate="tanh")  # TODO: remove approx. after
        self.c_proj = nn.Linear(4 * input_features, input_features)
        self.c_proj.SCALED_INIT = 1 # type: ignore TODO: remove

    def forward(self, x: Tensor):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)

        return x


class Block(nn.Module):
    def __init__(self, n_embd, n_heads, context_length) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_embd = n_embd
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadCausalAttention(
            n_heads=n_heads, n_embd=n_embd, context_length=context_length
        )
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = FeedForward(n_embd)

    def forward(self, x: Tensor):

        x_norm = self.ln_1(x)
        v = self.attn(x_norm)
        # residual
        x = v + x
        x_norm = self.ln_2(x)
        x_proj = self.mlp(x_norm)
        # residual
        x = x + x_proj

        return x


class GPT2(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        n_embd = self.n_embd = config.n_embd
        n_layers = self.n_layers = config.n_layers
        n_heads = self.n_heads = config.n_heads
        vocab_size = self.vocab_size = config.vocab_size
        context_length = self.context_length = config.context_length
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(context_length, n_embd)
        self.h = nn.ModuleList(
            Block(n_embd=n_embd, n_heads=n_heads, context_length=context_length)
            for _ in range(n_layers)
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        # Weight tying
        self.wte.weight = self.lm_head.weight
        # init weights
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            std = self.config.init_std
            if hasattr(module, "SCALED_INIT"):
                std = self.config.init_std / ((2 * self.n_layers)**0.5) # 2 for the 2 residual branches
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)



    def forward(self, x: Tensor, targets: Tensor | None=None):

        _, S = x.size()
        assert S <= self.config.context_length

        pos = torch.arange(0, S, device=x.device)
        pos_embd = self.wpe.forward(pos) # (S, E)
        tok_embd = self.wte.forward(x) # (B, S, E)
        embd = pos_embd + tok_embd # (B, S, E)
        for block in self.h:
            embd = block.forward(embd) # (B, S, E)
        embd = self.ln_f.forward(embd)
        logits = self.lm_head.forward(embd) # (B, S, vocab_size)

        loss = None
        if targets is not None:
            ce_logits = rearrange(logits, "B S vocab_size -> (B S) vocab_size")
            targets = rearrange(targets, "B S -> (B S)")
            loss = F.cross_entropy(ce_logits, targets, ignore_index=-100)
        return (logits, loss)

    @classmethod
    def from_pretrained(cls, path: Path, map_location: str = "cpu"):

        # by default torch load tries to send tensors into the device where the state was saved e.g. 'cuda:0'
        loaded_state = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(loaded_state["config"])
        model.load_state_dict(loaded_state["model"])

        return model


    def generate(self, x: Tensor, max_length: int):
        assert x.size(-1) <= self.config.context_length
        generator = torch.Generator(device=x.device)
        with torch.no_grad():
            for _ in range(max_length):
                # only the recent tokens up to sequence length
                x = x[..., -self.context_length:]
                with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16):
                    logits, _ = self.forward(x)

                # softmax
                logits = logits[:, -1, :] # look at only the last prediction of each seq
                probs = torch.softmax(logits, dim=-1)

                # topk
                probs, idx = torch.topk(probs, 50)
                # sample
                samples = torch.multinomial(probs, 1, generator=generator)
                token_ids = torch.gather(idx, dim=-1, index=samples) # (B, 1)
                x = torch.concat([x, token_ids], dim=-1)

        return x

        

            
            




