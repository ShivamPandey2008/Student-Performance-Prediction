

import torch
import torch.nn as nn


class WideAndDeep(nn.Module):
    def __init__(self, n_features):
        super().__init__()

        self.deep_stack = nn.Sequential(
            nn.Linear(n_features, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU()
        )

        self.output_layer = nn.Linear(n_features + 8, 1)

    def forward(self, X_wide, X_deep):
        deep_output = self.deep_stack(X_deep)

        wide_and_deep = torch.cat(
            [X_wide, deep_output], dim=1
        )

        prediction = self.output_layer(wide_and_deep)

        return prediction



    

        