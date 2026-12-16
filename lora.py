import math

from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):

    def __init__(self, base_layer, rank, alpha, dropout=0.0):
        super().__init__()
        self.base_layer = base_layer.requires_grad_(False)
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)

        weight = base_layer.weight
        self.lora_A = nn.Parameter(weight.new_empty(rank, base_layer.in_features))
        self.lora_B = nn.Parameter(weight.new_zeros(base_layer.out_features, rank))

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs):
        projected = F.linear(self.dropout(inputs), self.lora_A)
        update = F.linear(projected, self.lora_B)
        return self.base_layer(inputs) + self.scale * update


def weight_delta(lora_A, lora_B, rank, alpha):
    return (alpha / rank) * (lora_B @ lora_A)
