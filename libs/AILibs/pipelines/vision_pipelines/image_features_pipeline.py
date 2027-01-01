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
        self.kp_candidates_ratio = config.kp_candidates_ratio

        self.model      = config.model

        # Auto-decide device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.learning_rate)

        # loss term weights
        self.w_sim      = config.w_sim
        self.w_kp       = config.w_kp
        self.w_ssl      = config.w_ssl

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


        x = crop_augmentation(x, 32, 0.5)  

        # all images to fixed size
        x = resize_augmentation(x, self.width, self.height)

        # convert x from uint8 to float32
        x = numpy.array(x, dtype=numpy.float32)/255.0
        x = torch.from_numpy(x).to(self.device)

        # simple colors augmentation, contrast, noise ...
        xa = photometric_augmentations(x)
        xb = photometric_augmentations(x)

        # geometric augmentations
        M, M_inv = generate_affine_matrices(batch_size)
        xb = affine_augmentation(xb, M_inv.to(self.device))

        M = M.to(self.device)

        xa = xa.float().to(self.device) 
        xb = xb.float().to(self.device)

        # obtain  features and keypoints logits from model
        za, ka = self.model(xa) 
        zb, kb = self.model(xb)

        
        # matching points - transformations invariance term
        za_s, zb_s, valid_mask, p0, p1 = self._sample_matching_features(za, zb, M, self.num_points)

        # similarity loss term (Fix: Average over channels before applying mask)
        diff = ((za_s - zb_s)**2).mean(dim=-1) # Shape: (B, K)
        valid_count = valid_mask.sum().clamp(min=1)
        loss_sim = (diff * valid_mask).sum() / valid_count

        # za_s[valid_mask] flattens the valid points into shape (N_valid, C)
        valid_za_s = za_s[valid_mask]
        valid_zb_s = zb_s[valid_mask]

        # self supervised regularization term, sigreg loss
        loss_ssl = self.ssl_loss_func(valid_za_s) + self.ssl_loss_func(valid_zb_s)



        # keypoints loss

        sigma_boundary = 1.5
        # obtain sparse candidates, corners like points in feature space
        _, candidates_mask, _ = self._get_distinctiveness_indices(za)

        # filter only points with less correlations
        kp_gt       = self._select_diverse_candidates(candidates_mask.float(), za).detach()
        kp_gt_blurr = self._blurr_mask(kp_gt, sigma=sigma_boundary).detach()


        loss_func   = torch.nn.BCEWithLogitsLoss()
        loss_kp     = loss_func(ka, kp_gt_blurr)
        
        

        # final loss
        loss = self.w_sim * loss_sim + self.w_ssl * loss_ssl + self.w_kp * loss_kp

        # optimization
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Compute metrics for logging
        if log_enabled:
            with torch.no_grad():
                # Ratio of points that fell inside the valid frame
                valid_ratio = valid_mask.float().mean().item()
                valid_count = valid_mask.sum().item()

                if valid_count > 1: 
                    z_features_metrics = self._features_metrics(valid_za_s, valid_zb_s, "z_")
                else:
                    z_features_metrics = {}

                '''
                if za_c.shape[0] > 0 and za_c.shape[0] == zb_c.shape[0]:
                    kp_features_metrics = self._features_metrics(za_c, zb_c, "kp_z_")
                else:
                    kp_features_metrics = {}

                kp_count = za_c.shape[0]
                kp_ratio = kp_count/(za.shape[0]*za.shape[2]*za.shape[3])
                '''
                
            log_result = {
                "loss_total": round(loss.item(), 5),
                "loss_sim": round(loss_sim.item(), 5),
                "loss_keypoints" : round(loss_kp.item(), 5),
                "loss_ssl": round(loss_ssl.item(), 5),

                **z_features_metrics,
                #**kp_features_metrics,
                **self._get_keypoint_metrics(ka, kp_gt),

                "valid_ratio": round(valid_ratio, 3),
                "valid_count": round(valid_count, 3),

                #"kp_ratio": round(kp_ratio, 3),
                #"kp_count": round(kp_count, 3)
                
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

   



    def _select_diverse_candidates(self, candidates_mask, z, p=10.0):
        B, C, H, W = z.shape
        device = z.device

        # 1. Extract sparse candidate positions across the entire batch
        p_pos = torch.where(candidates_mask[:, 0] > 0.5)

        # Convert positions to flattened spatial indices
        batch_idx = p_pos[0]
        spatial_idx = p_pos[1] * W + p_pos[2]

        # 2. Extract only candidate features: (N, C)
        z_selected = z.permute(0, 2, 3, 1)[batch_idx, p_pos[1], p_pos[2]]

        # 3. Normalize selected features only
        z_selected = torch.nn.functional.normalize(z_selected, p=2, dim=1)

        # 4. Pairwise cosine similarity across ALL candidates: (N, N)
        similarity = z_selected @ z_selected.T

        # 5. Average similarity to all other candidates
        scores = (similarity.sum(dim=1) - 1.0) / max(z_selected.shape[0] - 1, 1)

        # 6. Select least correlated points
        num_keep = max(1, round(z_selected.shape[0] * p / 100))

        selected = torch.topk(scores, k=num_keep, largest=False).indices

        # 7. Reconstruct binary mask
        selected_mask = torch.zeros_like(candidates_mask)

        selected_mask[batch_idx[selected], 0, p_pos[1][selected], p_pos[2][selected]] = 1.0

        return selected_mask


    def _blurr_mask(self, Kp, sigma=1.5):
        kernel_size = int(6 * sigma + 1)
        kernel_size = kernel_size + 1 if kernel_size % 2 == 0 else kernel_size

        coords = torch.arange(kernel_size, device=Kp.device, dtype=Kp.dtype) - kernel_size // 2

        kernel = torch.exp(-coords.pow(2) / (2 * sigma ** 2))
        kernel2d = kernel[:, None] * kernel[None, :]
        kernel2d = kernel2d / kernel2d.max()
        kernel2d = kernel2d.reshape(1, 1, kernel_size, kernel_size)

        return torch.nn.functional.conv2d(Kp, kernel2d, padding=kernel_size // 2).clamp(0, 1)


    def _compute_variance_spectrum(self, z, prefix=""):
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
            prefix + "exp_var_1s": get_n_features(0.68),   # 68% variance
            prefix + "exp_var_2s": get_n_features(0.95),   # 95% variance
            prefix + "exp_var_3s": get_n_features(0.997)   # 99.7% variance
        }

    @torch.no_grad()
    def _get_keypoint_metrics(self, logits, kp_positive, kp_negative):
        probs = logits.sigmoid()
        preds = probs > 0.5

        valid = (kp_positive > 0) | (kp_negative > 0)
        gt_pos = kp_positive > 0
        gt_neg = kp_negative > 0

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
            "kp_positive_rate": round((preds & valid).sum().float().div(valid.sum().clamp_min(1)).item(), 5),
            "kp_mean_probability": round(probs[valid].mean().item() if valid.any() else 0.0, 5)
        }

    def _get_distinctiveness_indices(self, z, radius=4):
        """
        Args:
            z: (B, C, H, W) feature tensor

        Returns:
            energy: (B, 1, H, W) distinctiveness energy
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

        # Enforce zero DC response
        log_kernel[3, 3] -= log_kernel.sum()

        log_kernel = log_kernel / log_kernel.abs().sum()
        log_kernel = log_kernel.view(1, 1, 7, 7).expand(C, 1, 7, 7)

        # Replicate padding
        z_padded = torch.nn.functional.pad(z, (3, 3, 3, 3), mode='replicate')

        # LoG response independently for each feature channel
        response = torch.nn.functional.conv2d(z_padded, log_kernel, padding=0, groups=C)

        # Pixel-level distinctiveness energy
        energy = response.square().mean(dim=1, keepdim=True)

        # Non-maximum suppression
        local_max = torch.nn.functional.max_pool2d(energy, kernel_size=2 * radius + 1, stride=1, padding=radius)

        # Reject plateaus: compare against immediate neighbors
        patches = torch.nn.functional.unfold(energy, kernel_size=3, padding=1).view(B, 9, H, W)

        patches[:, 4] = -float('inf')

        neighbor_max = patches.max(dim=1, keepdim=True)[0]

        # Isolated local maxima only
        pos_points = ((energy >= local_max) & (energy > neighbor_max) & (energy > 1e-10))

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

        

    def _features_metrics(self, za, zb, prefix = ""):


        result = {}

        result[prefix + "mag"] = round((za**2).mean().item(), 5)
        result[prefix + "std"] = round(za.std(dim=0).mean().item(), 5)

        # Positive match similarity
        pos_cos = torch.nn.functional.cosine_similarity(za, zb, dim=-1).mean().item()

        # Negative match similarity via random batch permutation
        perm_idx = torch.randperm(za.shape[0], device=za.device)
        neg_cos = torch.nn.functional.cosine_similarity(za, zb[perm_idx], dim=-1).mean().item()

        # Pairs euclidean distances 
        d_pos = ((za - zb)**2).mean(dim=-1).mean().item()
        d_neg = ((za - zb[perm_idx])**2).mean(dim=-1).mean().item()

        # SVD spectrum variance
        spectrum = self._compute_variance_spectrum(za, prefix)


        result[prefix + "pos_cos"]  = round(pos_cos, 5)
        result[prefix + "neg_cos"]  = round(neg_cos, 5)
        result[prefix + "d_pos"]    = round(d_pos, 5)
        result[prefix + "d_neg"]    = round(d_neg, 5)
        result[prefix + "spectrum"] = spectrum


        return result