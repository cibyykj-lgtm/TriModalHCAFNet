import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


def norm3d(channels: int, kind: str = "batch"):
    if kind == "group":
        return nn.GroupNorm(8, channels)
    return nn.BatchNorm3d(channels)


# ============================================================
# 1. 3D CNN 编码器（带残差连接）
# ============================================================
class ConvBlock3D(nn.Module):
    """3D卷积块 + 残差连接"""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, norm="batch"):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = norm3d(out_ch, norm)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = norm3d(out_ch, norm)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, 1, stride=stride, bias=False),
                norm3d(out_ch, norm)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out, inplace=True)


class Encoder3D(nn.Module):
    """3D CNN编码器 — 任意输入尺寸通过AdaptiveAvgPool3d统一到 (channels,6,7,6)

    输入: (B, 1, D, H, W)  例如 (B, 1, 113, 137, 113)
    输出: (B, 128, 6, 7, 6)
    """
    def __init__(self, norm="batch"):
        super().__init__()
        self.layer1 = ConvBlock3D(1, 32, stride=2, norm=norm)
        self.layer2 = ConvBlock3D(32, 64, stride=2, norm=norm)
        self.layer3 = ConvBlock3D(64, 128, stride=2, norm=norm)
        self.pool = nn.AdaptiveAvgPool3d((6, 7, 6))     # →(128, 6, 7, 6)  252 tokens

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x)
        return x


# ============================================================
# 2. 交叉注意力模块
# ============================================================
class CrossAttention(nn.Module):
    def __init__(self, channels: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        assert channels % num_heads == 0

        self.q_proj = nn.Linear(channels, channels)
        self.k_proj = nn.Linear(channels, channels)
        self.v_proj = nn.Linear(channels, channels)
        self.out_proj = nn.Linear(channels, channels)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(channels * 2, channels),
            nn.Dropout(dropout)
        )
        self.attn_dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5
        self.last_attn_weights: Optional[torch.Tensor] = None

    def forward(self, query_feat, kv_feat):
        B, C, D, H, W = query_feat.shape
        N = D * H * W
        q = query_feat.flatten(2).permute(0, 2, 1)
        k = kv_feat.flatten(2).permute(0, 2, 1)
        v = kv_feat.flatten(2).permute(0, 2, 1)
        residual = q
        q_n, k_n, v_n = self.norm1(q), self.norm1(k), self.norm1(v)

        Q = self.q_proj(q_n).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        K = self.k_proj(k_n).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        V = self.v_proj(v_n).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)
        self.last_attn_weights = attn.detach()

        out = torch.matmul(attn, V)
        out = out.permute(0, 2, 1, 3).reshape(B, N, C)
        out = self.out_proj(out)
        out = out + residual
        out = out + self.ffn(self.norm2(out))
        return out.permute(0, 2, 1).reshape(B, C, D, H, W)


# ============================================================
# 3. HCAFM — 层级交叉注意力融合模块
# ============================================================
class HCAFM(nn.Module):
    """双向交叉注意力融合：两个模态互相Query，可学习系数加权融合"""
    def __init__(self, channels=128, num_heads=4, num_layers=3, dropout=0.1,
                 norm="batch"):
        super().__init__()
        self.num_layers = num_layers
        self.cross_attn_a2b = nn.ModuleList([
            CrossAttention(channels, num_heads, dropout) for _ in range(num_layers)
        ])
        self.cross_attn_b2a = nn.ModuleList([
            CrossAttention(channels, num_heads, dropout) for _ in range(num_layers)
        ])
        self.alphas = nn.ParameterList([
            nn.Parameter(torch.tensor([0.5])) for _ in range(num_layers)
        ])
        self.fusion_proj = nn.Sequential(
            nn.Conv3d(channels * 2, channels, 1),
            norm3d(channels, norm),
            nn.ReLU(inplace=True)
        )

    def forward(self, feat_a, feat_b):
        for i in range(self.num_layers):
            a_att = self.cross_attn_a2b[i](feat_a, feat_b)
            b_att = self.cross_attn_b2a[i](feat_b, feat_a)
            a = torch.sigmoid(self.alphas[i])
            feat_a = feat_a + a * a_att
            feat_b = feat_b + a * b_att
        return self.fusion_proj(torch.cat([feat_a, feat_b], dim=1))

    def get_attention_maps(self):
        maps = {}
        for i in range(self.num_layers):
            maps[f"layer{i}_a2b"] = self.cross_attn_a2b[i].last_attn_weights
            maps[f"layer{i}_b2a"] = self.cross_attn_b2a[i].last_attn_weights
        return maps


# ============================================================
# 4. TriModalHCAFNet — 三模态层级交叉注意力融合网络（主模型）
# ============================================================
class TriModalHCAFNet(nn.Module):
    """三模态层级交叉注意力融合网络

    Stage 1 (结构融合): 灰质(GM) ↔ 白质(WM) — 挖掘结构影像间互补信息
    Stage 2 (功能融合): 融合结构特征 ↔ PET — 融合结构与功能信息

    输入: gm, wm, pet — 每个 (B, 1, D, H, W)
    输出: logits — (B, num_classes)
    """
    def __init__(self, num_classes=3, channels=128, num_heads=4,
                 num_ca_layers=3, dropout=0.3, norm="batch"):
        super().__init__()
        # 三个独立编码器
        self.encoder_gm = Encoder3D(norm)
        self.encoder_wm = Encoder3D(norm)
        self.encoder_pet = Encoder3D(norm)

        # Stage 1: 结构模态融合 (GM ↔ WM)
        self.struct_hcafm = HCAFM(channels, num_heads, num_ca_layers, 0.1, norm)

        # Stage 2: 结构-功能融合 (Struct ↔ PET)
        self.func_hcafm = HCAFM(channels, num_heads, num_ca_layers, 0.1, norm)

        self.gap = nn.AdaptiveAvgPool3d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward_features(self, gm, wm, pet):
        f_gm = self.encoder_gm(gm)
        f_wm = self.encoder_wm(wm)
        f_pet = self.encoder_pet(pet)

        # 层级融合
        f_struct = self.struct_hcafm(f_gm, f_wm)      # Stage 1
        f_fused = self.func_hcafm(f_struct, f_pet)     # Stage 2

        return self.gap(f_fused).flatten(1)

    def forward(self, gm, wm, pet):
        return self.classifier(self.forward_features(gm, wm, pet))

    def get_attention_weights(self, gm, wm, pet):
        """提取两阶段注意力权重（用于可视化）"""
        f_gm = self.encoder_gm(gm)
        f_wm = self.encoder_wm(wm)
        f_pet = self.encoder_pet(pet)

        f_struct = self.struct_hcafm(f_gm, f_wm)
        _ = self.func_hcafm(f_struct, f_pet)

        return {
            "structural": self.struct_hcafm.get_attention_maps(),
            "functional": self.func_hcafm.get_attention_maps(),
        }


# ============================================================
# 5. 消融变体
# ============================================================
class SingleModalityModel(nn.Module):
    """单模态基线 — 只使用三种模态中的一种

    modality: 'gm' | 'wm' | 'pet'
    统一接口 forward(gm, wm, pet)，内部只用指定模态
    """
    def __init__(self, num_classes=3, channels=128, modality='gm', dropout=0.3):
        super().__init__()
        self.modality = modality
        self.encoder = Encoder3D()
        self.gap = nn.AdaptiveAvgPool3d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(channels, 128),
            nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, gm, wm, pet):
        x = {'gm': gm, 'wm': wm, 'pet': pet}[self.modality]
        return self.classifier(self.gap(self.encoder(x)))


class DualModalHCAFNet(nn.Module):
    """双模态交叉注意力 — 用于消融对比 (GM + PET)

    与原 HCAFNet 等价，统一接口 forward(gm, wm, pet)，只用 gm 和 pet
    """
    def __init__(self, num_classes=3, channels=128, num_heads=4,
                 num_ca_layers=3, dropout=0.3):
        super().__init__()
        self.encoder_a = Encoder3D()   # GM
        self.encoder_b = Encoder3D()   # PET
        self.hcafm = HCAFM(channels, num_heads, num_ca_layers, 0.1)
        self.gap = nn.AdaptiveAvgPool3d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(channels, 128),
            nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, gm, wm, pet):
        f_a = self.encoder_a(gm)
        f_b = self.encoder_b(pet)
        fused = self.hcafm(f_a, f_b)
        return self.classifier(self.gap(fused))


class EarlyFusion3Model(nn.Module):
    """三模态早期融合 — 直接拼接三个模态特征（无交叉注意力）"""
    def __init__(self, num_classes=3, channels=128, dropout=0.3):
        super().__init__()
        self.encoder_gm = Encoder3D()
        self.encoder_wm = Encoder3D()
        self.encoder_pet = Encoder3D()
        self.gap = nn.AdaptiveAvgPool3d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(channels * 3, 128),
            nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, gm, wm, pet):
        f_gm = self.encoder_gm(gm)
        f_wm = self.encoder_wm(wm)
        f_pet = self.encoder_pet(pet)
        fused = torch.cat([f_gm, f_wm, f_pet], dim=1)
        return self.classifier(self.gap(fused))


class SingleLayerTriModalModel(nn.Module):
    """三模态单层交叉注意力 — 用于消融（验证多层层级的效果）"""
    def __init__(self, num_classes=3, channels=128, num_heads=4, dropout=0.3):
        super().__init__()
        self.encoder_gm = Encoder3D()
        self.encoder_wm = Encoder3D()
        self.encoder_pet = Encoder3D()
        self.struct_hcafm = HCAFM(channels, num_heads, 1, 0.1)
        self.func_hcafm = HCAFM(channels, num_heads, 1, 0.1)
        self.gap = nn.AdaptiveAvgPool3d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(channels, 128),
            nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, gm, wm, pet):
        f_gm = self.encoder_gm(gm)
        f_wm = self.encoder_wm(wm)
        f_pet = self.encoder_pet(pet)
        f_struct = self.struct_hcafm(f_gm, f_wm)
        f_fused = self.func_hcafm(f_struct, f_pet)
        return self.classifier(self.gap(f_fused))


# ============================================================
# 验证
# ============================================================
if __name__ == "__main__":
    import sys, os
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}\n")

    B = 2
    gm = torch.randn(B, 1, 113, 137, 113).to(device)
    wm = torch.randn(B, 1, 113, 137, 113).to(device)
    pet = torch.randn(B, 1, 113, 137, 113).to(device)

    models = [
        ("TriModal-HCAFNet (3层)", TriModalHCAFNet(num_ca_layers=3).to(device)),
        ("TriModal-SingleLayer", SingleLayerTriModalModel().to(device)),
        ("DualModal-HCAF (GM+PET)", DualModalHCAFNet().to(device)),
        ("EarlyFusion3 (拼接)", EarlyFusion3Model().to(device)),
        ("SingleMod-GM", SingleModalityModel(modality='gm').to(device)),
        ("SingleMod-PET", SingleModalityModel(modality='pet').to(device)),
    ]

    for name, m in models:
        p = sum(x.numel() for x in m.parameters())
        with torch.no_grad():
            o = m(gm, wm, pet)
        print(f"[{name:30s}] params={p:>12,}  out={o.shape}")

    print("\n✅ 所有模型验证通过！")
