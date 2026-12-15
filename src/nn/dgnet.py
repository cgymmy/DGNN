import torch.nn as nn
import torch
from collections import OrderedDict

from .layers import ParallelLinear


class DGNet(nn.Module):
    def __init__(self, num_modules, input_size: int = 2, hidden_size: int = 50, output_size: int = 1, num_layers: int = 2, act: str = 'tanh', initialization: str = "legacy_normal"):
        super().__init__()

        self.num_modules = num_modules
        self.input_size = input_size
        self.output_size = output_size
        self.num_layers = num_layers
        self.activations = {
            'tanh': torch.tanh,
            'sigmoid': torch.sigmoid,
            'gelu': torch.nn.functional.gelu,
            'relu': torch.nn.functional.relu,
            'elu': torch.nn.functional.elu,
        }

        if act not in self.activations:
            raise ValueError(f"Unsupported activation function: {act}")

        self.act = act
        self.layers = nn.ModuleList()
        self.layers.append(ParallelLinear(num_modules, input_size, hidden_size, initialization))
        for _ in range(num_layers - 1):
            self.layers.append(ParallelLinear(num_modules, hidden_size, hidden_size, initialization))
        self.layers.append(ParallelLinear(num_modules, hidden_size, output_size, initialization))

    def features(self, x):
        """Evaluate the element-local basis before the affine readout."""
        for i in range(self.num_layers):
            x = self.layers[i](x)
            x = self.activations[self.act](x)
        return x

    def forward(self, x):
        return self.layers[self.num_layers](self.features(x))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Load both the original layout and prior refactor checkpoints."""

        first_key = "layers.0.weight"
        expected = tuple(self.layers[0].weight.shape)
        transposed = (expected[0], expected[2], expected[1])
        if first_key in state_dict and tuple(state_dict[first_key].shape) == transposed and transposed != expected:
            converted = OrderedDict()
            for key, value in state_dict.items():
                converted[key] = (
                    value.transpose(1, 2).contiguous()
                    if key.endswith(".weight") and value.ndim == 3
                    else value
                )
            state_dict = converted
        try:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        except TypeError:  # PyTorch versions before the assign argument
            return super().load_state_dict(state_dict, strict=strict)
