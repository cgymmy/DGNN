import torch
import torch.nn as nn


class ParallelLinear(nn.Module):
    def __init__(self, num_modules, in_features, out_features, initialization="legacy_normal"):
        super().__init__()
        self.num_modules = num_modules
        self.in_features = in_features
        self.out_features = out_features
        self.initialization = initialization
        # Preserve the original DGNN parameter layout [module, out, in].
        # LBFGS is sensitive enough that the mathematically equivalent
        # transposed-layout/bmm implementation follows a different trajectory.
        self.weight = nn.Parameter(torch.empty(num_modules, out_features, in_features))
        self.bias = nn.Parameter(torch.empty(num_modules, out_features))
        self.reset_parameters()

    def reset_parameters(self):
        if self.initialization == "legacy_normal":
            with torch.no_grad():
                self.weight.copy_(torch.randn_like(self.weight))
                self.bias.copy_(
                    torch.randn(
                        self.num_modules,
                        self.out_features,
                        device=self.bias.device,
                        dtype=self.bias.dtype,
                    )
                )
        elif self.initialization == "xavier_zero_bias":
            for module in range(self.num_modules):
                nn.init.xavier_uniform_(self.weight[module])
            nn.init.zeros_(self.bias)
        else:
            raise ValueError(
                "initialization must be 'legacy_normal' or 'xavier_zero_bias'"
            )

    def forward(self, x):
        # x shape: [N, ..., in_features] (例如 [N, n, m, 2])
        original_shape = x.shape
        if original_shape[0] != self.num_modules:
            raise ValueError(
                f"ParallelLinear expects {self.num_modules} element modules on axis 0, "
                f"but received {original_shape[0]}. Do not use nn.DataParallel: it splits this axis."
            )
        if original_shape[-1] != self.in_features:
            raise ValueError(f"Expected {self.in_features} input features, got {original_shape[-1]}")
        x_flat = x.reshape(original_shape[0], -1, original_shape[-1])  # [N, L, in_features]
        output = torch.einsum("noi,nli->nlo", self.weight, x_flat)
        output += self.bias.unsqueeze(1)
        return output.reshape(*original_shape[:-1], -1)
