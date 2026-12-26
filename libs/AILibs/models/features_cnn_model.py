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




class FeaturesCNNModel(torch.nn.Module):
    def __init__(self, in_ch = 3, num_features = 64):
        super().__init__()

        fq_count = num_features//4  

        self.conv_in  = torch.nn.Conv2d(in_ch, fq_count, kernel_size=7, stride=1, padding=7//2)
        self.act_in   = torch.nn.SiLU()

        
        self.b0 = CNNBlock(fq_count, 2*fq_count,  fq_count, 2)
        self.b1 = CNNBlock(fq_count, 2*fq_count,  fq_count, 2)
        self.b2 = CNNBlock(fq_count, 2*fq_count,  fq_count, 2)
        self.b3 = CNNBlock(fq_count, 2*fq_count,  fq_count, 2)  


        self.conv_out_0 = torch.nn.Conv2d(num_features, 2*num_features, kernel_size=1, stride=1, padding=0)
        self.act_out    = torch.nn.SiLU()

        self.conv_out_z = torch.nn.Conv2d(2*num_features, num_features, kernel_size=1, stride=1, padding=0)

        self.conv_out_d = torch.nn.Conv2d(2*num_features, 1, kernel_size=1, stride=1, padding=0)

        
        torch.nn.init.orthogonal_(self.conv_in.weight, gain=math.sqrt(2))
        torch.nn.init.zeros_(self.conv_in.bias)

        torch.nn.init.orthogonal_(self.conv_out_0.weight, gain=math.sqrt(2))
        torch.nn.init.zeros_(self.conv_out_0.bias)    

        torch.nn.init.orthogonal_(self.conv_out_z.weight, gain=1)
        torch.nn.init.zeros_(self.conv_out_z.bias)    

        torch.nn.init.orthogonal_(self.conv_out_d.weight, gain=1)
        torch.nn.init.zeros_(self.conv_out_d.bias)    





    def forward(self, x):

        z_in = self.conv_in(x)
        z_in = self.act_in(z_in)

        z0 = self.b0(z_in)
        z1 = self.b1(z0)
        z2 = self.b2(z1)
        z3 = self.b3(z2)


        target_size = z0.shape[-2:]


        z1 = torch.nn.functional.interpolate(z1, size=target_size, mode="bilinear", align_corners=False)
        z2 = torch.nn.functional.interpolate(z2, size=target_size, mode="bilinear", align_corners=False)
        z3 = torch.nn.functional.interpolate(z3, size=target_size, mode="bilinear", align_corners=False)


        z = torch.concatenate([z0, z1, z2, z3], dim=1)

        z = self.conv_out_0(z)
        z = self.act_out(z) 

        z_out = self.conv_out_z(z)
        d_out = self.conv_out_d(z)

        return z_out, d_out

