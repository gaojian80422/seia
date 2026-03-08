"""
PyTorch 环境 bringup 测试。
验证 PyTorch 安装正确、GPU 可用、基本张量运算正常。
"""
import pytest
import torch


def test_pytorch_import():
    """验证 PyTorch 可导入且版本合理"""
    assert torch.__version__ is not None
    major = int(torch.__version__.split(".")[0])
    assert major >= 2, f"需要 PyTorch 2.0+，当前版本: {torch.__version__}"


def test_cuda_available():
    """验证 CUDA 可用"""
    assert torch.cuda.is_available(), "CUDA 不可用"
    assert torch.cuda.device_count() > 0, "未检测到 GPU"


def test_tensor_ops_cpu():
    """验证 CPU 上基本张量运算"""
    a = torch.randn(64, 64)
    b = torch.randn(64, 64)
    c = a @ b
    assert c.shape == (64, 64)
    assert torch.isfinite(c).all()


def test_tensor_ops_gpu():
    """验证 GPU 上基本张量运算"""
    if not torch.cuda.is_available():
        pytest.skip("CUDA 不可用")
    device = torch.device("cuda")
    a = torch.randn(64, 64, device=device)
    b = torch.randn(64, 64, device=device)
    c = a @ b
    assert c.device.type == "cuda"
    assert c.shape == (64, 64)
    assert torch.isfinite(c).all()


def test_autograd_local():
    """验证局部梯度计算（预测编码需要逐节点局部梯度）"""
    w = torch.randn(8, 4, requires_grad=True)
    x = torch.randn(4)
    prediction = w @ x
    target = torch.randn(8)
    prediction_error = ((prediction - target) ** 2).sum()
    prediction_error.backward()
    assert w.grad is not None
    assert w.grad.shape == (8, 4)
    assert torch.isfinite(w.grad).all()


def test_gpu_cpu_transfer():
    """验证 GPU/CPU 之间数据传输"""
    if not torch.cuda.is_available():
        pytest.skip("CUDA 不可用")
    cpu_tensor = torch.randn(32, 32)
    gpu_tensor = cpu_tensor.cuda()
    assert gpu_tensor.device.type == "cuda"
    back_to_cpu = gpu_tensor.cpu()
    assert back_to_cpu.device.type == "cpu"
    assert torch.allclose(cpu_tensor, back_to_cpu)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
