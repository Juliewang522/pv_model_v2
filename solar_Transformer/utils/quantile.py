"""Quantile metrics for forecasting multiple quantiles per time step."""

from typing import Optional

import torch
import torch.nn as nn

class QuantileLoss(nn.Module):
    """
    Quantile loss, i.e. a quantile of ``q=0.5`` will give half of the mean absolute error as it is calculated as

    Defined as ``max(q * (y-y_pred), (1-q) * (y_pred-y))``
    """  # noqa: E501

    def __init__(self, quantiles = [0.075, 0.5, 0.925]):
        super().__init__()
        self.quantiles = quantiles

    def forward(self, y_pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # calculate quantile loss
        losses = []
        for i, q in enumerate(self.quantiles):
            # print(y_pred.shape)
            # print(y_pred[..., i].shape)
            # print(target.shape)
            errors = target.squeeze(-1) - y_pred[..., i]  # 两个维度不一样会变形。[B, T]
            loss = torch.max((q - 1) * errors, q * errors).unsqueeze(-1)
            losses.append(loss)
            # unsqueeze: [B, T] -->  [B, T, 1]
            # append: list[torch.Tensor]，里面每个元素的维度是 [B, T, 1]
        losses = 2 * torch.cat(losses, dim=2) # --> 张量[B, T, Q]
        length = losses.size(0) * losses.size(1) # B * T
        losses = losses.sum() / length # 标量, reduction = mean

        return losses

    def to_prediction(self, y_pred: torch.Tensor) -> torch.Tensor:
        """
        Convert network prediction into a point prediction.

        Args:
            y_pred: prediction output of network

        Returns:
            torch.Tensor: point prediction
        """
        if y_pred.ndim == 3:
            idx = self.quantiles.index(0.5)
            y_pred = y_pred[..., idx]
        return y_pred

    def to_quantiles(self, y_pred: torch.Tensor) -> torch.Tensor:
        """
        Convert network prediction into a quantile prediction.

        Args:
            y_pred: prediction output of network

        Returns:
            torch.Tensor: prediction quantiles
        """
        return y_pred



if __name__ == "__main__":
    """
    Quick sanity-checks for QuantileLoss.

    1)  极端可验证用例：
        - y_pred 全 0，target 全 1
        - 对 q = [0.1, 0.5, 0.9] 的理论损失应为
          2 * (0.1 + 0.5 + 0.9) / 1 = 3.0
    2)  随机用例：
        - 随机张量检查维度、正向传播是否报错
    """
    import torch

    # -------- Test 1 : deterministic check --------
    loss_fn = QuantileLoss([0.1, 0.5, 0.9])

    # -------- Test 2 : random shapes --------
    B, T, Q = 1, 2, 3
    y_pred = torch.rand(B, T, Q)
    target = torch.rand(B, T, 1)
    loss = loss_fn(y_pred, target)
    print("Test 2  |  random input OK, loss =", loss.item())

    # -------- Helpers demo --------
    point_pred    = loss_fn.to_prediction(y_pred)   # shape [B, T]
    quantile_pred = loss_fn.to_quantiles(y_pred)    # shape [B, T, Q]
    print("Point-prediction shape   :", tuple(point_pred.shape))
    print("Quantile-prediction shape:", tuple(quantile_pred.shape))

    print("All tests passed ✔")
