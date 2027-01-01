import torch
import math

class CNNBlock(torch.nn.Module):

    def __init__(self, in_ch, h_ch, out_ch, stride = 1):
        super().__init__()

        self.norm_0 = torch.nn.InstanceNorm2d(in_ch, affine=True)

        self.conv0 = torch.nn.Conv2d(in_ch, h_ch, kernel_size=3, stride=stride, padding=1)
        self.act0  = torch.nn.SiLU()

        self.conv1 = torch.nn.Conv2d(h_ch, out_ch, kernel_size=1, stride=1, padding=0)
        self.act1  = torch.nn.SiLU()

        # Gain sqrt(2) compensates for the signal loss through the upcoming SiLU
        torch.nn.init.orthogonal_(self.conv0.weight, gain=math.sqrt(2))
        torch.nn.init.zeros_(self.conv0.bias)   

        # Gain 1.0 (or even smaller, like 0.1) is best for the end of a residual branch
        # so it doesn't blow up the variance when added to the shortcut
        torch.nn.init.orthogonal_(self.conv1.weight, gain=1.0)
        torch.nn.init.zeros_(self.conv1.bias)   

        if in_ch != out_ch or stride != 1:
            self.conv_bp = torch.nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, padding=0)
            # Shortcut connections should preserve the signal exactly
            torch.nn.init.orthogonal_(self.conv_bp.weight, gain=1.0)
            torch.nn.init.zeros_(self.conv_bp.bias)
        else:
            self.conv_bp = None
            

    def forward(self, x):
        x = self.norm_0(x)

        y = self.conv0(x)
        y = self.act0(y)

        y = self.conv1(y)

        if self.conv_bp is not None:
            y = y + self.conv_bp(x)
        else:
            y = y + x

        y = self.act1(y)

        return y



class FeatureStage(torch.nn.Module):
    def __init__(self, in_ch, out_ch, stride = 1):
        super().__init__()

        self.residual_0 = CNNBlock(in_ch, out_ch, out_ch, stride)
        self.residual_1 = CNNBlock(out_ch, out_ch, out_ch, 1)

    def forward(self, x):
        y = self.residual_0(x)
        y = self.residual_1(y)

        return y



class TinyCNNModel(torch.nn.Module):
    def __init__(self, in_ch = 3, num_features = 128):
        super().__init__()

        self.conv_in = torch.nn.Conv2d(in_ch, 32, kernel_size=3, stride=2, padding=1)
        self.act     = torch.nn.SiLU()

        self.b0 = FeatureStage(32, 32, stride=2)
        self.b1 = FeatureStage(32, 64, stride=1)
        self.b2 = FeatureStage(64, 96, stride=2)


        self.conv_agg   = torch.nn.Conv2d(32 + 64 + 96, 2*num_features, kernel_size=1, stride=1, padding=0)

        # Two output heads, features and detector

        self.conv_out_z_0 = torch.nn.Conv2d(2*num_features, num_features, kernel_size=3, stride=1, padding=1)
        self.conv_out_z_1 = torch.nn.Conv2d(num_features, num_features, kernel_size=1, stride=1, padding=0)

        self.conv_out_d_0 = torch.nn.Conv2d(2*num_features, num_features, kernel_size=3, stride=1, padding=1)
        self.conv_out_d_1 = torch.nn.Conv2d(num_features, 1, kernel_size=1, stride=1, padding=0)

        # Gain sqrt(2) because it feeds directly into SiLU
        torch.nn.init.orthogonal_(self.conv_in.weight, gain=math.sqrt(2))
        torch.nn.init.zeros_(self.conv_in.bias)


        # Gain sqrt(2) because it feeds directly into SiLU
        torch.nn.init.orthogonal_(self.conv_agg.weight, gain=math.sqrt(2))
        torch.nn.init.zeros_(self.conv_agg.bias)

        # Gain 1.0 because this is a final projection layer mapping to the metric space
        torch.nn.init.orthogonal_(self.conv_out_z_0.weight, gain=1.0)
        torch.nn.init.zeros_(self.conv_out_z_0.bias)    

        torch.nn.init.orthogonal_(self.conv_out_z_1.weight, gain=1.0)
        torch.nn.init.zeros_(self.conv_out_z_1.bias)    

        torch.nn.init.orthogonal_(self.conv_out_d_0.weight, gain=1.0)
        torch.nn.init.zeros_(self.conv_out_d_0.bias)    

        torch.nn.init.orthogonal_(self.conv_out_d_1.weight, gain=1.0)
        torch.nn.init.zeros_(self.conv_out_d_1.bias)    




    def forward(self, x):

        z_ = self.conv_in(x)
        z_ = self.act(z_)

        z0 = self.b0(z_)
        z1 = self.b1(z0)
        z2 = self.b2(z1)


        target_size = z0.shape[-2:]
        z1 = torch.nn.functional.interpolate(z1, size=target_size, mode="bilinear", align_corners=False)
        z2 = torch.nn.functional.interpolate(z2, size=target_size, mode="bilinear", align_corners=False)
        

        z_all = torch.concatenate([z0, z1, z2], dim=1)
        z_all = self.conv_agg(z_all)
        z_all = self.act(z_all)


        z = self.conv_out_z_0(z_all)
        z = self.act(z)
        z = self.conv_out_z_1(z)

        d = self.conv_out_d_0(z_all)
        d = self.act(d)
        d = self.conv_out_d_1(d)    

        return z, d

