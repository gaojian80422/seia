"""
SEIANode 种子节点。

单个带预测接口的 MLP 节点，是系统的最小功能单元。
结构：encoder(Linear+ReLU) → [prediction_interface: 固定宽度] → decoder(Linear) → prediction
详见 spec §3.3："初始为单层线性变换 + 非线性激活"。

学习规则：局部梯度下降，Δw = -lr × ∂(prediction_error²)/∂w。
每个节点拥有独立 optimizer，不跨节点。详见 spec §2.1。
"""
import torch
import torch.nn as nn

from src.config import SEIAConfig


class SEIANode:
    """种子节点——不继承 nn.Module，避免被纳入全局 parameters()。

    内部持有 encoder、decoder 子模块和独立 optimizer。
    """

    def __init__(self, config: SEIAConfig):
        self.config = config

        # 编码侧：observation_frame → prediction_interface
        # "初始为单层线性变换 + 非线性激活"（spec §3.3）
        self.encoder = nn.Sequential(
            nn.Linear(config.observation_frame_width, config.prediction_interface_width),
            nn.Tanh(),
        )

        # 解码侧：prediction_interface → observation_frame（预测下一帧）
        # "初始为单层线性变换"（spec §3.3）
        self.decoder = nn.Linear(
            config.prediction_interface_width, config.observation_frame_width
        )

        # 独立 optimizer——每个节点局部更新，禁止跨节点（详见 spec §2.1）
        all_params = list(self.encoder.parameters()) + list(self.decoder.parameters())
        self.optimizer = torch.optim.Adam(all_params, lr=config.learning_rate)

        # 追踪最近一次前向传播的激活量（FM 计算需要）
        self._last_activation_count: int = 0

    def forward(self, observation_frame: torch.Tensor) -> torch.Tensor:
        """前向传播：观察帧 → 预测（下一帧的预测）。

        Args:
            observation_frame: 形状 (observation_frame_width,) 的输入帧

        Returns:
            prediction: 形状 (observation_frame_width,) 的预测输出
        """
        # 编码：提取特征到预测接口
        prediction_interface = self.encoder(observation_frame)

        # 记录激活量：预测接口激活 + 解码侧输出激活
        self._last_activation_count = (
            self.config.prediction_interface_width
            + self.config.observation_frame_width
        )

        # 解码：从预测接口生成对下一帧的预测
        prediction = self.decoder(prediction_interface)
        return prediction

    def encode(self, observation_frame: torch.Tensor) -> torch.Tensor:
        """仅编码：观察帧 → PI 表示。用于横向连接。

        Args:
            observation_frame: 形状 (observation_frame_width,) 的输入帧

        Returns:
            pi_output: 形状 (prediction_interface_width,) 的 PI 编码
        """
        return self.encoder(observation_frame)

    def decode(self, pi_representation: torch.Tensor) -> torch.Tensor:
        """仅解码：PI 表示 → 预测。用于横向连接融合后解码。

        Args:
            pi_representation: 形状 (prediction_interface_width,) 的 PI 编码

        Returns:
            prediction: 形状 (observation_frame_width,) 的预测输出
        """
        # 记录激活量
        self._last_activation_count = (
            self.config.prediction_interface_width
            + self.config.observation_frame_width
        )
        return self.decoder(pi_representation)

    def compute_prediction_error(
        self,
        prediction: torch.Tensor,
        actual_next_frame: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """计算预测误差（MSE），支持掩码（详见 spec §14 掩码机制）。

        详见 spec §2.1.1：每个节点预测它将收到的输入信号，然后只传递预测误差。

        Args:
            prediction: 节点的预测输出
            actual_next_frame: 实际的下一帧
            mask: 可选掩码向量，1=有观察值产生误差，0=需预测不产生误差

        Returns:
            prediction_error: 标量，MSE 预测误差
        """
        element_errors = (prediction - actual_next_frame) ** 2
        if mask is not None:
            element_errors = element_errors * mask
            return element_errors.sum() / mask.sum()
        return element_errors.mean()

    def local_update(self, prediction_error: torch.Tensor) -> float:
        """局部梯度下降更新。

        Δw = -lr × ∂(prediction_error²)/∂w，逐节点局部计算。
        不跨节点，不使用全局 loss。

        Args:
            prediction_error: compute_prediction_error 返回的标量

        Returns:
            loss_value: 本步的 prediction_error 标量值（用于记录）
        """
        self.optimizer.zero_grad()
        prediction_error.backward()
        self.optimizer.step()
        return prediction_error.item()

    @property
    def param_count(self) -> int:
        """节点总参数量（FM 计算需要）。"""
        count = sum(p.numel() for p in self.encoder.parameters())
        count += sum(p.numel() for p in self.decoder.parameters())
        return count

    @property
    def activation_count(self) -> int:
        """最近一次前向传播的激活量（FM 计算需要）。"""
        return self._last_activation_count

    def get_state(self) -> dict:
        """保存节点完整状态（永不归零，详见 spec §16）。

        Returns:
            state: 包含模型参数和 optimizer 状态的字典
        """
        return {
            "encoder": self.encoder.state_dict(),
            "decoder": self.decoder.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": {
                "prediction_interface_width": self.config.prediction_interface_width,
                "observation_frame_width": self.config.observation_frame_width,
                "learning_rate": self.config.learning_rate,
            },
        }

    def load_state(self, state: dict) -> None:
        """加载节点状态（持续演化，永不归零）。

        Args:
            state: get_state() 返回的字典
        """
        self.encoder.load_state_dict(state["encoder"])
        self.decoder.load_state_dict(state["decoder"])
        self.optimizer.load_state_dict(state["optimizer"])
