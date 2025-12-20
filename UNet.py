import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """(Convolution => ReLU) * 2, optionally followed by Dropout."""
    def __init__(self, in_channels, out_channels, dropout_p=0.0):
        super(DoubleConv, self).__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1), # bias=True by default
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1), # bias=True by default
            nn.ReLU(inplace=True)
        ]
        if dropout_p > 0:
            layers.append(nn.Dropout2d(dropout_p))
        self.double_conv = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    """Downscaling with MaxPool then DoubleConv."""
    def __init__(self, in_channels, out_channels, dropout_p=0.0):
        super(Down, self).__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels, dropout_p=dropout_p)
        )
        
    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    """Upscaling (bilinear) then DoubleConv."""
    def __init__(self, in_channels, out_channels, dropout_p=0.0):
        super(Up, self).__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = DoubleConv(in_channels, out_channels, dropout_p=dropout_p) # in_channels is for concatenated features
        
    def forward(self, x1, x2): # x1 from previous up layer, x2 from skip connection
        x1 = self.up(x1)
        # Pad x1 to the size of x2
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    """1x1 convolution for output layer."""
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        
    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    """
    Deeper U-Net with MC Dropout support and dual output for prediction and aleatoric uncertainty.
    Upsampling is always bilinear.
    """
    def __init__(self, n_channels=3, n_classes=1, base=36, dropout_p=0.0):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.base = base

        self.inc = DoubleConv(n_channels, base, dropout_p=dropout_p)
        self.down1 = Down(base, base * 2, dropout_p=dropout_p)
        self.down2 = Down(base * 2, base * 4, dropout_p=dropout_p)
        self.down3 = Down(base * 4, base * 8, dropout_p=dropout_p)
        self.down4 = Down(base * 8, base * 16, dropout_p=dropout_p)
        self.down5 = Down(base * 16, base * 32, dropout_p=dropout_p)
        
        self.up1 = Up(base * 32 + base * 16, base * 16, dropout_p=dropout_p)
        self.up2 = Up(base * 16 + base * 8, base * 8, dropout_p=dropout_p)
        self.up3 = Up(base * 8 + base * 4, base * 4, dropout_p=dropout_p)
        self.up4 = Up(base * 4 + base * 2, base * 2, dropout_p=dropout_p)
        self.up5 = Up(base * 2 + base, base, dropout_p=dropout_p)

        self.outc = OutConv(base, n_classes) # Prediction head
        self.out_uncertainty = OutConv(base, n_classes) # Aleatoric uncertainty head
        # Aleatoric uncertainty typically needs to be positive.
        # Sigmoid outputs (0,1). Consider Softplus for variance: F.softplus(self.out_uncertainty(x))
        self.uncertainty_activation = nn.Sigmoid() 

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x6 = self.down5(x5)

        x = self.up1(x6, x5)
        x = self.up2(x, x4)
        x = self.up3(x, x3)
        x = self.up4(x, x2)
        x = self.up5(x, x1)

        logits = self.outc(x)
        aleatoric_uncertainty_raw = self.out_uncertainty(x)
        aleatoric_uncertainty = self.uncertainty_activation(aleatoric_uncertainty_raw)
        
        return logits, aleatoric_uncertainty

