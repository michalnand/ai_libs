
import torch
import torch.nn.functional as F


def harris_detector(features, k=0.04, kernel_size=5, sigma=1.0):
    """
    Multi-channel Harris detector.

    Args:
        features: (B, C, H, W)
        k: Harris detector constant
        kernel_size: Gaussian smoothing kernel size
        sigma: Gaussian standard deviation

    Returns:
        Harris response: (B, H, W)
    """

    B, C, H, W = features.shape

    # Sobel filters
    sobel_x = features.new_tensor([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ]).view(1, 1, 3, 3) / 8.0

    sobel_y = sobel_x.transpose(-1, -2)

    # Apply independently to each channel
    Ix = F.conv2d(
        features,
        sobel_x.expand(C, 1, 3, 3),
        padding=1,
        groups=C
    )

    Iy = F.conv2d(
        features,
        sobel_y.expand(C, 1, 3, 3),
        padding=1,
        groups=C
    )

    # Structure tensor: aggregate across channels
    Ixx = (Ix * Ix).sum(dim=1, keepdim=True)
    Iyy = (Iy * Iy).sum(dim=1, keepdim=True)
    Ixy = (Ix * Iy).sum(dim=1, keepdim=True)

    # Gaussian kernel
    coords = torch.arange(
        kernel_size,
        device=features.device,
        dtype=features.dtype
    ) - kernel_size // 2

    g = torch.exp(-coords.square() / (2 * sigma ** 2))
    g = g / g.sum()

    gaussian = (g[:, None] * g[None, :]).view(
        1, 1, kernel_size, kernel_size
    )

    # Smooth structure tensor
    pad = kernel_size // 2

    #Ixx = F.conv2d(Ixx, gaussian, padding=pad)
    #Iyy = F.conv2d(Iyy, gaussian, padding=pad)
    #Ixy = F.conv2d(Ixy, gaussian, padding=pad)     

    # Harris response
    det = Ixx * Iyy - Ixy.square()
    trace = Ixx + Iyy

    response = det - k * trace.square()

    return response[:, 0]
