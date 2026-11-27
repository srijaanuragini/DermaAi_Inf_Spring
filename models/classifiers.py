"""
DermAI Classification Model Architectures:
1. ResNet-18 Transfer Learning Classifier (Baseline Model)
2. MobileNet-V2 Transfer Learning Classifier (Architectural Comparison Model)
3. MobileNet-V3-Large Transfer Learning Classifier (Weekend Task Model 1)
4. EfficientNet-B0 Transfer Learning Classifier (Weekend Task Model 2)

All models target the dermatological classes of PAD-UFES-20:
ACK, BCC, MEL, NEV, SCC, SEK (or dynamically configured num_classes).
"""

from typing import Tuple, Dict, Any, Optional
import torch
import torch.nn as nn
import torchvision.models as models

NUM_CLASSES = 6
CLASS_NAMES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]


class DermAIResNet18(nn.Module):
    """
    ResNet-18 Backbone with a custom Diagnostic Classification Head.
    Input: (B, 3, 224, 224) RGB tensor
    Output: (B, num_classes) logits
    """
    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        dropout: float = 0.3
    ):
        super().__init__()
        self.num_classes = num_classes
        self.model_name = "resnet18"
        
        # Load weights
        if pretrained:
            weights = models.ResNet18_Weights.DEFAULT
        else:
            weights = None
        self.backbone = models.resnet18(weights=weights)
        
        # Replace the final fully connected layer (512 -> num_classes)
        in_features = self.backbone.fc.in_features  # 512
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def extract_feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts spatial feature maps from layer4 (before global average pooling).
        Used for Grad-CAM Class Activation Mapping and Weakly-Supervised Localization.
        Returns: (B, 512, 7, 7) tensor
        """
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        return x

    def freeze_backbone(self) -> None:
        """Freeze all feature extraction layers, leaving only the classifier trainable."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.backbone.fc.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self) -> None:
        """Unfreeze all layers for full end-to-end fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def unfreeze_top_layers(self) -> None:
        """Freeze layers 1-3, unfreeze layer 4 and fc head for fine-tuning high-level features."""
        self.freeze_backbone()
        for param in self.backbone.layer4.parameters():
            param.requires_grad = True

    def get_parameter_counts(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_parameters": total, "trainable_parameters": trainable}


class DermAIMobileNetV2(nn.Module):
    """
    MobileNet-V2 Backbone with Inverted Residual Blocks and custom Classification Head.
    Input: (B, 3, 224, 224) RGB tensor
    Output: (B, num_classes) logits
    """
    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        dropout: float = 0.3
    ):
        super().__init__()
        self.num_classes = num_classes
        self.model_name = "mobilenet_v2"

        if pretrained:
            weights = models.MobileNet_V2_Weights.DEFAULT
        else:
            weights = None
        self.backbone = models.mobilenet_v2(weights=weights)

        # Replace classifier (1280 -> num_classes)
        in_features = self.backbone.classifier[1].in_features  # 1280
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def extract_feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extracts spatial feature maps from the final convolutional block.
        Returns: (B, 1280, 7, 7) tensor
        """
        return self.backbone.features(x)

    def freeze_backbone(self) -> None:
        """Freeze feature extractor, train classifier head only."""
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self) -> None:
        """Unfreeze all layers for end-to-end fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def unfreeze_top_layers(self, num_blocks: int = 3) -> None:
        """Freeze early layers, unfreeze final inverted residual blocks and classifier head."""
        self.freeze_backbone()
        total_blocks = len(self.backbone.features)
        for i in range(max(0, total_blocks - num_blocks), total_blocks):
            for param in self.backbone.features[i].parameters():
                param.requires_grad = True

    def get_parameter_counts(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_parameters": total, "trainable_parameters": trainable}


class DermAIMobileNetV3Large(nn.Module):
    """
    MobileNet-V3-Large Backbone with Hardswish activations and custom classification head.
    Input: (B, 3, 224, 224) RGB tensor
    Output: (B, num_classes) logits
    """
    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        dropout: float = 0.2
    ):
        super().__init__()
        self.num_classes = num_classes
        self.model_name = "mobilenet_v3_large"

        if pretrained:
            weights = models.MobileNet_V3_Large_Weights.DEFAULT
        else:
            weights = None
        self.backbone = models.mobilenet_v3_large(weights=weights)

        # Replace final classification layer in backbone.classifier
        # classifier: Sequential(Linear(960, 1280), Hardswish(), Dropout(0.2), Linear(1280, 1000))
        in_features = self.backbone.classifier[3].in_features  # 1280
        self.backbone.classifier[3] = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def extract_feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone.features(x)

    def freeze_backbone(self) -> None:
        """Freeze feature extractor, train classifier head only."""
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self) -> None:
        """Unfreeze all layers for end-to-end fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def unfreeze_top_layers(self, num_blocks: int = 3) -> None:
        """Freeze early layers, unfreeze final feature blocks and classifier head."""
        self.freeze_backbone()
        total_blocks = len(self.backbone.features)
        for i in range(max(0, total_blocks - num_blocks), total_blocks):
            for param in self.backbone.features[i].parameters():
                param.requires_grad = True

    def get_parameter_counts(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_parameters": total, "trainable_parameters": trainable}


class DermAIEfficientNetB0(nn.Module):
    """
    EfficientNet-B0 Backbone with MBConv blocks and custom classification head.
    Input: (B, 3, 224, 224) RGB tensor
    Output: (B, num_classes) logits
    """
    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        dropout: float = 0.2
    ):
        super().__init__()
        self.num_classes = num_classes
        self.model_name = "efficientnet_b0"

        if pretrained:
            weights = models.EfficientNet_B0_Weights.DEFAULT
        else:
            weights = None
        self.backbone = models.efficientnet_b0(weights=weights)

        # Replace final classification layer in backbone.classifier
        # classifier: Sequential(Dropout(0.2), Linear(1280, 1000))
        in_features = self.backbone.classifier[1].in_features  # 1280
        self.backbone.classifier[1] = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def extract_feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone.features(x)

    def freeze_backbone(self) -> None:
        """Freeze feature extractor, train classifier head only."""
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self) -> None:
        """Unfreeze all layers for end-to-end fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def unfreeze_top_layers(self, num_blocks: int = 2) -> None:
        """Freeze early layers, unfreeze final MBConv blocks and classifier head."""
        self.freeze_backbone()
        total_blocks = len(self.backbone.features)
        for i in range(max(0, total_blocks - num_blocks), total_blocks):
            for param in self.backbone.features[i].parameters():
                param.requires_grad = True

    def get_parameter_counts(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_parameters": total, "trainable_parameters": trainable}


class DermAIDenseNet121(nn.Module):
    """
    DenseNet-121 Backbone with Dense Connectivity Blocks and custom classification head.
    Input: (B, 3, 224, 224) RGB tensor
    Output: (B, num_classes) logits
    """
    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        dropout: float = 0.2
    ):
        super().__init__()
        self.num_classes = num_classes
        self.model_name = "densenet121"

        if pretrained:
            weights = models.DenseNet121_Weights.DEFAULT
        else:
            weights = None
        self.backbone = models.densenet121(weights=weights)

        # Replace classification layer (1024 -> num_classes)
        in_features = self.backbone.classifier.in_features  # 1024
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def extract_feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        """Extract spatial feature maps from the final denseblock / norm5 (B, 1024, 7, 7)."""
        features = self.backbone.features(x)
        out = torch.relu(features)
        return out

    def freeze_backbone(self) -> None:
        """Freeze feature extractor, train classification head only."""
        for param in self.backbone.features.parameters():
            param.requires_grad = False
        for param in self.backbone.classifier.parameters():
            param.requires_grad = True

    def unfreeze_backbone(self) -> None:
        """Unfreeze all layers for end-to-end fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def unfreeze_top_layers(self) -> None:
        """Freeze early layers, unfreeze final denseblock4, norm5, and classifier head."""
        self.freeze_backbone()
        for param in self.backbone.features.denseblock4.parameters():
            param.requires_grad = True
        for param in self.backbone.features.norm5.parameters():
            param.requires_grad = True

    def get_parameter_counts(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_parameters": total, "trainable_parameters": trainable}


class TransformerEncoderBlock(nn.Module):
    """Pre-LayerNorm Transformer Encoder Block with Multi-Head Self-Attention and MLP."""
    def __init__(self, embed_dim: int = 256, num_heads: int = 8, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Pre-LN Self-Attention with residual connection
        normed = self.norm1(x)
        attn_out, attn_weights = self.attn(normed, normed, normed, need_weights=True)
        x = x + attn_out
        # Pre-LN MLP with residual connection
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class DermAIVisionTransformer(nn.Module):
    """
    Vision Transformer (ViT) for Dermatological Lesion Classification.
    Processes 224x224 RGB images into 16x16 non-overlapping patches, applies learnable
    class token and 1D positional encodings, followed by stacked Transformer encoder blocks.
    """
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        num_classes: int = NUM_CLASSES,
        embed_dim: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1
    ):
        super().__init__()
        self.num_classes = num_classes
        self.model_name = "vision_transformer"
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2  # 14x14 = 196
        self.embed_dim = embed_dim

        # Patch Embedding projection via Conv2d
        self.patch_embed = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

        # Learnable Class token & 1D positional embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches + 1, embed_dim) * 0.02)
        self.pos_drop = nn.Dropout(p=dropout)

        # Stacked Transformer Encoder blocks
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(embed_dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(depth)
        ])

        # Diagnostic Classification Head
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        # Weight initialization
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        # (B, 3, 224, 224) -> (B, embed_dim, 14, 14) -> (B, 196, embed_dim)
        patches = self.patch_embed(x).flatten(2).transpose(1, 2)

        # Prepend [CLS] token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, patches), dim=1)  # (B, 197, embed_dim)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        # Forward through transformer blocks
        for block in self.blocks:
            x, _ = block(x)

        # Extract [CLS] token representation
        cls_out = self.norm(x[:, 0])
        logits = self.head(cls_out)
        return logits

    def extract_attention_maps(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extracts self-attention maps from the final transformer block for visualization."""
        B = x.shape[0]
        patches = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, patches), dim=1) + self.pos_embed
        x = self.pos_drop(x)

        last_attn = None
        for block in self.blocks:
            x, attn_weights = block(x)
            last_attn = attn_weights

        # last_attn shape: (B, 197, 197). CLS attention to all 196 patches:
        cls_attn = last_attn[:, 0, 1:].reshape(B, 1, 14, 14)
        return x, cls_attn

    def extract_feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        """Extract spatial token embeddings formatted as feature maps (B, embed_dim, 14, 14)."""
        B = x.shape[0]
        patches = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, patches), dim=1) + self.pos_embed

        for block in self.blocks:
            x, _ = block(x)

        # Return spatial patch representations (excluding CLS)
        spatial_tokens = x[:, 1:].transpose(1, 2).reshape(B, self.embed_dim, 14, 14)
        return spatial_tokens

    def freeze_backbone(self) -> None:
        """Freeze patch embedding and early transformer blocks."""
        for param in self.patch_embed.parameters():
            param.requires_grad = False
        self.cls_token.requires_grad = False
        self.pos_embed.requires_grad = False
        for block in self.blocks[:-1]:
            for param in block.parameters():
                param.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for param in self.parameters():
            param.requires_grad = True

    def unfreeze_top_layers(self) -> None:
        self.freeze_backbone()
        for param in self.blocks[-1].parameters():
            param.requires_grad = True
        for param in self.head.parameters():
            param.requires_grad = True

    def get_parameter_counts(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_parameters": total, "trainable_parameters": trainable}


class DermAIEnsemble(nn.Module):
    """
    Multi-Architecture Ensemble for Dermatological Lesion Diagnosis.
    Combines predictions from multiple diverse model paradigms:
    - MobileNetV3-Large (Lightweight inverted residuals)
    - EfficientNet-B0 (Compound depth/width scaling)
    - DenseNet-121 (Dense feature reuse)
    - Vision Transformer (Long-range self-attention)
    Computes soft-voting ensemble probabilities: P_ens(y=i|x) = sum_m w_m * P_m(y=i|x).
    """
    def __init__(
        self,
        models_dict: Dict[str, nn.Module],
        weights: Optional[Dict[str, float]] = None,
        num_classes: int = NUM_CLASSES
    ):
        super().__init__()
        self.num_classes = num_classes
        self.model_name = "ensemble"
        self.model_keys = list(models_dict.keys())
        self.sub_models = nn.ModuleDict(models_dict)

        # Normalize weights
        if weights is None:
            uniform_w = 1.0 / len(self.model_keys)
            self.weights = {k: uniform_w for k in self.model_keys}
        else:
            total_w = sum(weights.values())
            self.weights = {k: weights[k] / total_w for k in self.model_keys}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Computes weighted average of softmax probabilities across all constituent models,
        and converts back to log-scale pseudo-logits for downstream loss and metric parity.
        """
        combined_probs = torch.zeros((x.shape[0], self.num_classes), device=x.device)

        for name, model in self.sub_models.items():
            w = self.weights[name]
            logits = model(x)
            probs = torch.softmax(logits, dim=1)
            combined_probs = combined_probs + (w * probs)

        # Convert back to pseudo-logits: log(P + eps)
        pseudo_logits = torch.log(combined_probs.clamp(min=1e-7))
        return pseudo_logits

    def predict_detailed(self, x: torch.Tensor) -> Dict[str, Any]:
        """Returns both ensemble and individual constituent model probability outputs."""
        individual_probs = {}
        combined_probs = torch.zeros((x.shape[0], self.num_classes), device=x.device)

        for name, model in self.sub_models.items():
            w = self.weights[name]
            with torch.no_grad():
                logits = model(x)
                probs = torch.softmax(logits, dim=1)
            individual_probs[name] = probs
            combined_probs = combined_probs + (w * probs)

        return {
            "ensemble_probabilities": combined_probs,
            "individual_probabilities": individual_probs,
            "weights": self.weights
        }

    def get_parameter_counts(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_parameters": total, "trainable_parameters": trainable}


def create_classifier(
    model_name: str,
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.2
) -> nn.Module:
    """Factory function for CNN, Vision Transformer, and Ensemble classifier instantiations."""
    name = model_name.lower().replace("-", "").replace("_", "")
    if name == "resnet18":
        return DermAIResNet18(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
    elif name in ["mobilenetv2", "mobilenet"]:
        return DermAIMobileNetV2(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
    elif name in ["mobilenetv3", "mobilenetv3large"]:
        return DermAIMobileNetV3Large(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
    elif name in ["efficientnetb0", "efficientnet"]:
        return DermAIEfficientNetB0(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
    elif name in ["densenet121", "densenet"]:
        return DermAIDenseNet121(num_classes=num_classes, pretrained=pretrained, dropout=dropout)
    elif name in ["vit", "visiontransformer"]:
        return DermAIVisionTransformer(num_classes=num_classes, dropout=dropout)
    else:
        raise ValueError(
            f"Unsupported model architecture: {model_name}. "
            f"Supported: 'resnet18', 'mobilenet_v2', 'mobilenet_v3_large', 'efficientnet_b0', 'densenet121', 'vision_transformer'."
        )


