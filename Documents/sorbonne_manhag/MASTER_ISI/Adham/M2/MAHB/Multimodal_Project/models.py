"""Image–caption classifiers shared by H1, H2 and H3."""
import torch
from torch import nn
import torch.nn.functional as F


class ImgEnc(nn.Module):
    """The TP's one-channel CNN. Adaptive pooling handles 224 x 224."""
    def __init__(self, dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
            nn.Flatten(), nn.Linear(256, dim), nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)


class TextEnc(nn.Module):
    """Learn a word embedding table from the generator's training captions."""
    def __init__(self, captions, dim=32):
        super().__init__()
        words = [s.lower().replace(".", "").split() for s in captions]
        vocab = {w: i+1 for i, w in enumerate(sorted(set(sum(words, []))))}
        tokens = [torch.tensor([vocab[w] for w in sent]) for sent in words]
        self.register_buffer("templates", nn.utils.rnn.pad_sequence(tokens, batch_first=True))
        self.embedding = nn.Embedding(len(vocab)+1, dim, padding_idx=0)

    def forward(self, ids):
        tokens = self.templates[ids]
        counts = tokens.ne(0).sum(1, keepdim=True).clamp_min(1)
        return self.embedding(tokens).sum(1) / counts


class FusionNet(nn.Module):
    """The TP's concat + MLP. Mask branches after projection to remove biases."""
    def __init__(self, image, text, dim):
        super().__init__()
        self.image, self.text = image, text
        self.head = nn.Sequential(nn.Linear(dim*2, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, image, text, mask=None):
        zi, zt = self.image(image), self.text(text)
        if mask is not None:
            zi, zt = zi * mask[:, :1], zt * mask[:, 1:]
        return self.head(torch.cat([zi, zt], dim=1)).squeeze(1)


class H1Net(FusionNet):
    """Learn both encoders from scratch."""
    uses_clip = False

    def __init__(self, captions, dim=32):
        super().__init__(ImgEnc(dim), TextEnc(captions, dim), dim)


class CLIPFusionNet(FusionNet):
    """Train projections and the MLP on 512-dimensional frozen features."""
    uses_clip = True

    def __init__(self, dim=32):
        def projection():
            return nn.Sequential(nn.Linear(512, dim), nn.ReLU())
        super().__init__(projection(), projection(), dim)


class ResidualAdapter(nn.Module):
    """Initialize as an identity mapping so H3 starts with the H1 features."""
    def __init__(self, width):
        super().__init__()
        self.down = nn.Linear(512, width)
        self.up = nn.Linear(width, 512)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return x + self.up(F.gelu(self.down(x)))


class AdapterFusionNet(CLIPFusionNet):
    """Only add a small residual bottleneck before each original projection."""
    def __init__(self, width=16, dim=32):
        super().__init__(dim)
        self.image = nn.Sequential(ResidualAdapter(width), self.image)
        self.text = nn.Sequential(ResidualAdapter(width), self.text)
