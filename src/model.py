import torch
import torch.nn as nn
import timm

class Custom2DCNN(nn.Module):
    """
    VGG-like Custom 2D CNN baseline for audio classification.
    Expects input shape: [B, 1, F, T] (typically [B, 1, 128, 125])
    """
    def __init__(self):
        super(Custom2DCNN, self).__init__()
        
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # Out: [B, 32, 64, 62] (approx)
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # Out: [B, 64, 32, 31]
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # Out: [B, 128, 16, 15]
            
            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # Out: [B, 256, 8, 7]
        )
        
        # Global average pool to handle variable sequence lengths gracefully
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classification head
        self.fc = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1)  # Outputs logits for binary classification
        )

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

class ResNet18dModel(nn.Module):
    """
    Pretrained ResNet18d from timm adapted for 1-channel Log-Mel spectrogram input.
    """
    def __init__(self, pretrained=True):
        super(ResNet18dModel, self).__init__()
        self.model = timm.create_model(
            "resnet18d", 
            pretrained=pretrained, 
            in_chans=1, 
            num_classes=1
        )

    def forward(self, x):
        return self.model(x)

class EfficientNetB0Model(nn.Module):
    """
    Pretrained EfficientNet-B0 from timm adapted for 1-channel Log-Mel spectrogram input.
    """
    def __init__(self, pretrained=True):
        super(EfficientNetB0Model, self).__init__()
        self.model = timm.create_model(
            "efficientnet_b0", 
            pretrained=pretrained, 
            in_chans=1, 
            num_classes=1
        )

    def forward(self, x):
        return self.model(x)

def get_model(model_name, pretrained=True):
    """Factory function to get model instance."""
    if model_name.lower() == "cnn":
        return Custom2DCNN()
    elif model_name.lower() == "resnet18d":
        return ResNet18dModel(pretrained=pretrained)
    elif model_name.lower() == "efficientnet_b0":
        return EfficientNetB0Model(pretrained=pretrained)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

if __name__ == "__main__":
    # Test shape compatibility
    x = torch.randn(2, 1, 128, 125)
    for name in ["cnn", "resnet18d", "efficientnet_b0"]:
        try:
            m = get_model(name, pretrained=False)
            out = m(x)
            print(f"{name} output shape: {out.shape}")
        except Exception as e:
            print(f"Error initializing/forwarding {name}: {e}")
