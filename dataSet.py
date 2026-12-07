
import torch


class WideAndDeepDataset(torch.utils.data.Dataset):
    """"The main purpose is to organize your input features and target values
      so PyTorch can retrieve one student's data at a time during training."""
    def __init__(self, X_wide, X_deep, y):
        self.X_wide = torch.as_tensor(X_wide, dtype=torch.float32)
        self.X_deep = torch.as_tensor(X_deep, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)

        if self.y.ndim == 1:
            self.y = self.y.reshape(-1, 1)

        if not (
            len(self.X_wide) == len(self.X_deep) == len(self.y)
        ):
            raise ValueError("Input and target lengths must match.")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        input_dict = {
            "X_wide": self.X_wide[idx],
            "X_deep": self.X_deep[idx]
        }

        return input_dict, self.y[idx]
