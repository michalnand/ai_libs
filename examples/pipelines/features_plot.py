import os
import cv2
from sklearn.decomposition import PCA
import AILibs
import torch 
import numpy  
import os   

from keypoints_selection import *


import torch

import torch

import torch

def get_outlier_mask(
    features: torch.Tensor,
    top_percent: float = 5.0,
):
    """
    Args:
        features: (B, C, H, W) dense feature map.
        top_percent: Percentage of pixels to select as outliers.

    Returns:
        mask: (B, H, W) boolean mask.
        indices: (B, K) flattened spatial indices.
    """
    B, C, H, W = features.shape

    x = features.permute(0, 2, 3, 1).reshape(B, H * W, C)

    mean = x.mean(dim=1, keepdim=True)
    distances = torch.linalg.vector_norm(x - mean, dim=-1)

    k = max(1, int(H * W * top_percent / 100))

    indices = torch.topk(distances, k=k, dim=1).indices

    mask = torch.zeros_like(distances, dtype=torch.bool)
    mask.scatter_(1, indices, True)

    return mask.reshape(B, H, W), indices



dataset_root_path = "/Users/michal/datasets/imagenet_subtrain/"
dataset = AILibs.DatasetImages(dataset_root_path)

experiment_path = "results/images_features_128/"    

if not os.path.exists(experiment_path + "/eda/"):
    os.makedirs(experiment_path + "/eda/")  
    



model = torch.load(experiment_path + "model_final.pt", map_location="cpu", weights_only=False)
model.eval()

print(model)





def render_images(n_samples):
    result_path = experiment_path + "/eda/sample_images_b/"

    if not os.path.exists(result_path):
        os.makedirs(result_path)

    for n in range(n_samples):
        # obtain features
        x = dataset.get_batch(1)
        
        x = numpy.array(x)/255.0
        
        
        x_t = torch.from_numpy(x).float()            
        z = model(x_t)


        kp, indices = get_outlier_mask(z)
        
        
        z  = z[0].float().detach().cpu().numpy()
        kp  = kp[0].float().detach().cpu().numpy()

        print(z.shape, kp.shape)
        print(indices)
        print("\n\n")
        
      

        # obtain 3 most relevant components
        z_fl = z.reshape((z.shape[0], z.shape[1]*z.shape[2]))
        pca = PCA(n_components=3)
        z_pca = pca.fit_transform(z_fl.T).T
        z_pca = z_pca.reshape((z_pca.shape[0], z.shape[1], z.shape[2]))

        
        # normalise to 0 .. 1 range
        z_pca_min = numpy.min(z_pca)
        z_pca_max = numpy.max(z_pca)

        z_pca = (z_pca - z_pca_min)/(z_pca_max - z_pca_min)


        x = numpy.moveaxis(x[0], 0, 2)     
    
        z_pca = numpy.moveaxis(z_pca, 0, 2)    
        z_pca = cv2.resize(z_pca, (x.shape[1], x.shape[0]))

    
        spacing = numpy.ones((x.shape[0], 10, 3))

        kp_rgb = cv2.cvtColor(kp,cv2.COLOR_GRAY2RGB)
        kp_rgb = cv2.resize(kp_rgb, (x.shape[1], x.shape[0]))


        res_img = numpy.concatenate([x, spacing, z_pca, spacing, kp_rgb], axis=1)

        cv2.imwrite(result_path + "vis_" + str(n) + ".png", numpy.array(res_img*255, dtype=numpy.uint8))
        
render_images(16)     

