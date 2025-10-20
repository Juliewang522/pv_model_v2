import torch

class TriangularCausalMask():
    def __init__(self, B, L, device="cpu"):
        mask_shape = [B, 1, L, L]
        with torch.no_grad():
            self._mask = torch.triu(torch.ones(mask_shape, dtype=torch.bool), diagonal=1).to(device)

    @property
    def mask(self):
        return self._mask

if __name__ == '__main__':
    import torch

    B = 2  # 批次大小为 2
    L = 5  # 序列长度
    mask_obj = TriangularCausalMask(B, L)
    mask = mask_obj.mask  # [B, 1, L, L]

    print("🔍 mask.shape:", mask.shape)  # 应为 [2, 1, 5, 5]
    print("🔍 mask[0, 0] 内容（int 显示）:")
    print(mask[0, 0].int())
    print("🔍 mask[1, 0] 内容（int 显示）:")
    print(mask[1, 0].int())

    # 构造期望的单个 mask（用于比较）
    expected = torch.tensor([
        [False,  True,  True,  True,  True],
        [False, False,  True,  True,  True],
        [False, False, False,  True,  True],
        [False, False, False, False, True],
        [False, False, False, False, False],
    ], dtype=torch.bool)

    assert mask.shape == (2, 1, L, L), "❌ Mask 形状错误"
    for b in range(B):
        assert torch.equal(mask[b, 0], expected), f"❌ 第 {b} 个样本的 mask 错误"

    print("✅ B=2 的 TriangularCausalMask 测试通过")

