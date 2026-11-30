"""Mini Vision Transformer para imágenes RGB del protocolo común."""
import torch
from torch import nn


def image_to_patches(images, patch_size):
    """Convierte NCHW en lotes de parches ordenados por filas."""
    batch, channels, height, width = images.shape
    if height % patch_size or width % patch_size:
        raise ValueError('La imagen debe ser divisible en parches completos')
    patches = images.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
    return patches.permute(0, 2, 3, 1, 4, 5).reshape(batch, -1, channels * patch_size**2)


class MiniVisionTransformer(nn.Module):
    """Un encoder con atención multicabeza y un token para clasificar la foto."""

    def __init__(self, image_size, patch_size, dimension, heads, feedforward, classes):
        super().__init__()
        self.patch_size = patch_size
        self.grid = image_size // patch_size
        length = self.grid**2 + 1
        self.embedding = nn.Linear(3 * patch_size**2, dimension)
        self.class_token = nn.Parameter(torch.zeros(1, 1, dimension))
        self.positions = nn.Parameter(torch.empty(1, length, dimension))
        nn.init.trunc_normal_(self.positions, std=0.02)
        self.attention_norm = nn.LayerNorm(dimension)
        self.attention = nn.MultiheadAttention(dimension, heads, batch_first=True)
        self.feedforward_norm = nn.LayerNorm(dimension)
        self.feedforward = nn.Sequential(
            nn.Linear(dimension, feedforward),
            nn.GELU(),
            nn.Linear(feedforward, dimension),
        )
        self.output_norm = nn.LayerNorm(dimension)
        self.classifier = nn.Linear(dimension, classes)

    def encode(self, images, return_attention=False):
        patches = self.embedding(image_to_patches(images, self.patch_size))
        class_tokens = self.class_token.expand(len(images), -1, -1)
        tokens = torch.cat((class_tokens, patches), dim=1) + self.positions

        # Q, K y V proceden de los mismos tokens normalizados.
        normalized = self.attention_norm(tokens)
        mixed, weights = self.attention(
            normalized, normalized, normalized,
            need_weights=return_attention, average_attn_weights=False,
        )
        tokens = tokens + mixed
        tokens = tokens + self.feedforward(self.feedforward_norm(tokens))
        return tokens, weights

    def forward(self, images):
        tokens, _ = self.encode(images)
        return self.classifier(self.output_norm(tokens[:, 0]))


def multiply_adds(model):
    """Aproxima las operaciones de las proyecciones, la atención y la FFN."""
    patches = model.grid**2
    length = patches + 1
    dimension = model.embedding.out_features
    patch_projection = patches * model.embedding.in_features * dimension
    attention_projections = 4 * length * dimension**2
    attention_matrices = 2 * length**2 * dimension
    feedforward = 2 * length * dimension * model.feedforward[0].out_features
    classification = dimension * model.classifier.out_features
    return patch_projection + attention_projections + attention_matrices + feedforward + classification
