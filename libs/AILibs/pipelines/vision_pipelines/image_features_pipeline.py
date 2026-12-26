import json
import torch
import numpy
import time

from pathlib import Path

from .augmentations import *
from .loss_self_supervised import *

class ImageFeaturesPipeline:

    def __init__(self, config):
        self.dataset    = config.dataset

        self.num_steps  = config.num_steps
        self.batch_size = config.batch_size

        self.width      = config.width
        self.height     = config.height

        self.num_points = config.num_points
        self.model      = config.model

        # Auto-decide device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)

        # loss term weights
        self.w_sim      = config.w_sim
        self.w_ssl      = config.w_ssl
        self.w_kp       = config.w_kp

        # create path if not exists
        self.result_path = Path(config.result_path)
        self.result_path.mkdir(parents=True, exist_ok=True)
        
        self.log_file = self.result_path / "training_log.jsonl"
        # Clear/Create log file on startup
        with open(self.log_file, 'w') as f:
            pass 

        self.ssl_loss_func = SIGRegLoss()

        print(self.model)

    def run_training(self):
        # Calculate interval to save model 10 times during training
        save_interval = max(1, self.num_steps // 10)

        steps_per_second = 0.0
        k = 0.1
        for step in range(self.num_steps):

            if (step%10) == 0:
                log_enabled = True
            else:
                log_enabled = False

            time_start = time.time()
            x = self.dataset.get_batch(self.batch_size)
            metrics = self.train_batch(x, log_enabled)
            time_stop = time.time() 


            steps_per_second = (1.0 - k)*steps_per_second + k/(time_stop - time_start)

            # Add step counter to metrics
            if log_enabled:
                log_result={}
                log_result["step"]            = step
                log_result["step_per_second"] = round(steps_per_second, 2)

                log_result.update(metrics)

                # JSONL Logging: flush every line
                with open(self.log_file, 'a') as f:
                    str_out = json.dumps(log_result)
                    f.write(str_out + '\n')
                    print(str_out)

            # Save model 10x per training + at final step
            if (step > 0 and step % save_interval == 0) or step == self.num_steps - 1:
                model_save_path = self.result_path / f"model_step_{step}.pt"
                # Saves the entire model architecture + weights
                torch.save(self.model, model_save_path)


        model_save_path = self.result_path / f"model_final.pt"
        torch.save(self.model, model_save_path)


    def train_batch(self, x, log_enabled):
        batch_size = len(x)

        #for i in range(len(x)):
        #    print("x_uint = ", x[i].shape, x[i].dtype, x[i].min(), x[i].max())
        
        x = crop_augmentation(x, 32, 0.5)  

        # all images to fixed size
        x = resize_augmentation(x, self.width, self.height)

        # convert x from uint8 to float32
        x = numpy.array(x, dtype=numpy.float32)/255.0
        x = torch.from_numpy(x).to(self.device)

        # simple colors augmentation, contrast, noise
        x0 = photometric_augmentations(x)
        x1 = photometric_augmentations(x)

        # geometric augmentations
        M, M_inv = generate_affine_matrices(batch_size)
        x1 = affine_augmentation(x1, M_inv.to(self.device))

        x0 = x0.float().to(self.device) 
        x1 = x1.float().to(self.device)

        # obtain  features and keypoints logits
        z0, d0 = self.model(x0) 
        z1, d1 = self.model(x1)

        
        # matching points - transformations invariance term
        zs0_inv, zs1_inv, valid_mask, p0, p1 = self._sample_matching_features(z0, z1, M.to(self.device), self.num_points)

        # similarity loss term (Fix: Average over channels before applying mask)
        diff = ((zs0_inv - zs1_inv)**2).mean(dim=-1) # Shape: (B, K)
        valid_count = valid_mask.sum().clamp(min=1)
        loss_sim = (diff * valid_mask).sum() / valid_count

        # self supervised regularization (Fix: Apply ONLY to valid points, on both views)
        # zs0_inv[valid_mask] flattens the valid points into shape (N_valid, C)
        valid_zs0_inv = zs0_inv[valid_mask]
        valid_zs1_inv = zs1_inv[valid_mask]

       
        # keypoints prediciton loss
        # select most distinctive points as good targets    
        _, z0_pos, z0_neg = self._get_distinctiveness_indices(z0, 4)
        _, z1_pos, z1_neg = self._get_distinctiveness_indices(z1, 4)

        z0_targets = 0.5 + 0.5 * (z0_pos.float() - z0_neg.float())
        z1_targets = 0.5 + 0.5 * (z1_pos.float() - z1_neg.float())

        z0_targets = z0_targets.detach()
        z1_targets = z1_targets.detach()


        loss_func = torch.nn.BCEWithLogitsLoss()
        loss_keypoints = loss_func(d0, z0_targets) + loss_func(d1, z1_targets)


        # self supervised regularization
        loss_ssl = self.ssl_loss_func(valid_zs0_inv) + self.ssl_loss_func(valid_zs1_inv)
        
       
        # final loss
        loss = self.w_sim * loss_sim + self.w_ssl * loss_ssl + self.w_kp * loss_keypoints

        # optimization
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Compute metrics for logging
        if log_enabled:
            with torch.no_grad():
                # Mean, and Standard deviation across features
                z_mag = (valid_zs0_inv**2).mean().item()
                z_std = valid_zs0_inv.std(dim=0).mean().item()

                
                # Ratio of points that fell inside the valid frame
                valid_ratio = valid_mask.float().mean().item()
                valid_count = valid_mask.sum().item()

                if valid_count > 1: 
                    # Positive match similarity
                    pos_cos = torch.nn.functional.cosine_similarity(valid_zs0_inv, valid_zs1_inv, dim=-1).mean().item()
        
                    # Negative match similarity via random batch permutation
                    perm_idx = torch.randperm(valid_count, device=valid_zs0_inv.device)
                    neg_cos = torch.nn.functional.cosine_similarity(valid_zs0_inv, valid_zs1_inv[perm_idx], dim=-1).mean().item()

                    # Pairs eulcidean distances
                    d_pos    = ((valid_zs0_inv - valid_zs1_inv)**2).mean(dim=-1)
                    d_neg    = ((valid_zs0_inv - valid_zs1_inv[perm_idx])**2).mean(dim=-1)

                    pos_dist        = d_pos.mean().item()
                    neg_dist        = d_neg.mean().item()
                    pos_dist_std    = d_pos.std().item()
                    neg_dist_std    = d_neg.std().item()  

                    spectrum        = self._compute_variance_spectrum(valid_zs0_inv)
                else:
                    pos_cos         = 0.0
                    neg_cos         = 0.0

                    pos_dist        = 0.0 
                    neg_dist        = 0.0
                    pos_dist_std    = 0.0
                    neg_dist_std    = 0.0
                    spectrum        = {"exp_var_1s" : -1,  "exp_var_2s" : -1, "exp_var_3s" : -1}

            log_result = {
                "loss_total": round(loss.item(), 5),
                "loss_sim": round(loss_sim.item(), 5),
                "loss_keypoints" : round(loss_keypoints.item(), 5),
                "loss_ssl": round(loss_ssl.item(), 5),

                "z_mag": round(z_mag, 5),   
                "z_std": round(z_std, 5),



                "pos_cos": round(pos_cos, 5),
                "neg_cos": round(neg_cos, 5),

                "pos_dist": round(pos_dist, 5),
                "neg_dist": round(neg_dist, 5),

                "pos_dist_std": round(pos_dist_std, 5),
                "neg_dist_std": round(neg_dist_std, 5),

                **self._get_keypoint_metrics(d0, z0_targets),
                **spectrum,

                "valid_ratio": round(valid_ratio, 3),
                "valid_count": round(valid_count, 3)
            }   
        else:
            log_result = None

        return log_result




    def _sample_matching_features(self, z0, z1, M, num_points):
        # z0, z1 shape: (B, C, H_f, W_f)
        B, C, H_f, W_f = z0.shape

        # 1. Sample random coordinates P0 in range [-0.7, 0.7] to keep points mostly in-bounds
        p0 = torch.empty((B, num_points, 2), device=z0.device).uniform_(-0.7, 0.7)

        # 2. Convert P0 to homogeneous coordinates (B, num_points, 3, 1)
        p0_hom = torch.ones((B, num_points, 3, 1), device=z0.device)
        p0_hom[:, :, :2, 0] = p0

        # 3. Project points to transformed coordinate space: P1 = M @ P0
        p1_hom = torch.bmm(M, p0_hom.squeeze(-1).permute(0, 2, 1)).permute(0, 2, 1)
        p1 = p1_hom[:, :, :2]

        # 4. Extract features using grid_sample (expects grid shape: B, 1, K, 2)
        grid_p0 = p0.unsqueeze(1)
        grid_p1 = p1.unsqueeze(1) 

        feat0 = torch.nn.functional.grid_sample(z0, grid_p0, align_corners=False).squeeze(2).permute(0, 2, 1) # (B, K, C)
        feat1 = torch.nn.functional.grid_sample(z1, grid_p1, align_corners=False).squeeze(2).permute(0, 2, 1) # (B, K, C)

        # 5. Mask out points that landed outside valid normalized image frame [-1, 1]
        valid_mask = (p1[:, :, 0].abs() <= 1.0) & (p1[:, :, 1].abs() <= 1.0) # (B, K)

        return feat0, feat1, valid_mask, p0, p1


    def _compute_variance_spectrum(self, z):
        """
        Computes the number of features required to explain 68%, 95%, and 99.7% 
        of the variance in a batch of representations.
        
        Args:
            z (torch.Tensor): Feature batch of shape (Batch_Size, Dimensions).
            
        Returns:
            dict: Number of dimensions required for each variance threshold.
        """
        z = z.detach()

        # 1. Center the batch data (mean of 0 along the batch dimension)
        z_centered = z - z.mean(dim=0, keepdim=True)

        # 2. Compute singular values (S is returned in descending order)
        # Using svdvals is much faster than torch.svd or torch.linalg.svd
        S = torch.linalg.svdvals(z_centered)
        
        # 3. Variance is proportional to the square of singular values (eigenvalues)
        eigenvalues = S ** 2
        
        # 4. Compute cumulative explained variance ratio
        cum_var_ratio = torch.cumsum(eigenvalues, dim=0) / eigenvalues.sum()
        
        # 5. Helper function to find the minimum number of components for a threshold
        def get_n_features(threshold: float) -> int:
            # Find the first index where cumulative variance is >= threshold
            idx = (cum_var_ratio >= threshold).nonzero(as_tuple=True)[0]
            if len(idx) > 0:
                return idx[0].item() + 1 # +1 because indices are 0-based
            return z.shape[1] # Fallback to max dimensions if threshold isn't cleanly met
            
        return {
            "exp_var_1s": get_n_features(0.68),   # 68% variance
            "exp_var_2s": get_n_features(0.95),   # 95% variance
            "exp_var_3s": get_n_features(0.997)   # 99.7% variance
        }

    @torch.no_grad()
    def _get_keypoint_metrics(self, logits, targets):
        probs = logits.sigmoid()
        preds = probs > 0.5

        valid = targets != 0.5
        gt_pos = targets == 1.0
        gt_neg = targets == 0.0

        tp = (preds & gt_pos & valid).sum()
        fp = (preds & gt_neg & valid).sum()
        fn = (~preds & gt_pos & valid).sum()
        tn = (~preds & gt_neg & valid).sum()

        eps = 1e-8

        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        accuracy = (tp + tn) / (tp + tn + fp + fn + eps)

        return {
            "kp_accuracy": round(accuracy.item(), 5),
            "kp_precision": round(precision.item(), 5),
            "kp_recall": round(recall.item(), 5),
            "kp_f1": round(f1.item(), 5),
            "kp_positive_rate": round(preds.float().mean().item(), 5),
            "kp_target_positive_rate": round(gt_pos.sum().float().div(valid.sum().clamp_min(1)).item(), 5),
            "kp_mean_probability": round(probs.mean().item(), 5),
        }


    def _get_distinctiveness_indices(se, 4lf, z, radius=4):
        """
        Args:
            z: (B, C, H, W) feature tensor

        Returns:
            pos_points: (B, 1, H, W) binary mask
            neg_points: (B, 1, H, W) binary mask
        """
        B, C, H, W = z.shape

        # 7x7 Laplacian of Gaussian kernel
        log_kernel = torch.tensor([
            [0,  0,  1,  1,  1,  0,  0],
            [0,  1,  2,  2,  2,  1,  0],
            [1,  2,  3,  3,  3,  2,  1],
            [1,  2,  3, -48, 3,  2,  1],
            [1,  2,  3,  3,  3,  2,  1],
            [0,  1,  2,  2,  2,  1,  0],
            [0,  0,  1,  1,  1,  0,  0],
        ], device=z.device, dtype=z.dtype)

        log_kernel = log_kernel / log_kernel.abs().sum()
        log_kernel = log_kernel.view(1, 1, 7, 7).expand(C, 1, 7, 7)

        # LoG response independently for each feature channel
        response = torch.nn.functional.conv2d(z, log_kernel, padding=3, groups=C)

        # Pixel-level distinctiveness energy
        energy = response.square().mean(dim=1, keepdim=True)

        # Non-maximum suppression
        local_max = torch.nn.functional.max_pool2d(energy, kernel_size=2 * radius + 1, stride=1, padding=radius)

        pos_points = (energy >= local_max) & (energy > 0)

        # Sample random negatives in a 7x7 neighborhood around positives
        pos_indices = pos_points[:, 0].flatten(1).nonzero(as_tuple=True)

        # Convert flattened indices to spatial coordinates
        batch_indices, flat_indices = pos_indices

        pos_y = flat_indices // W
        pos_x = flat_indices % W

        # Random offsets in [-3, 3]
        offsets = torch.randint(-3, 4, (len(batch_indices), 2), device=z.device)

        neg_y = (pos_y + offsets[:, 0]).clamp(0, H - 1)
        neg_x = (pos_x + offsets[:, 1]).clamp(0, W - 1)

        neg_points = torch.zeros(B, H * W, device=z.device, dtype=torch.bool)

        neg_indices = batch_indices * (H * W) + neg_y * W + neg_x

        neg_points.flatten().scatter_(0, neg_indices, True)

        neg_points = neg_points.view(B, 1, H, W)

        return energy, pos_points, neg_points