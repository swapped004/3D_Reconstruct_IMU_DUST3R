"""FoundationStereo (Wen et al., CVPR 2025): rectified stereo pair -> disparity of the left image.

Thin wrapper around the official code (github.com/NVlabs/FoundationStereo), following its
scripts/run_demo.py. The repository must be cloned (repo_dir) and a checkpoint folder downloaded,
e.g. <weights>/23-51-11/{model_best_bp2.pth, cfg.yaml}.

Attention fix (fix_attention=True, default):
    The released code first called flash_attn_func with Q, K, V shaped (batch, seq, heads, dim),
    which is flash-attn's layout, so attention ran along the disparity axis as in the paper.
    Later the call was replaced by torch's scaled_dot_product_attention without changing the
    layout; that function expects (batch, heads, seq, dim), so the current code attends across
    the 4 heads instead of across disparities (repo issue #239, open PR #241). The fix transposes
    to torch's layout. It also removes the need for flash-attn, which does not run on a T4 anyway.
    Set fix_attention=False to run the repository's code unchanged.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

__all__ = ['FoundationStereoRunner']


def _attention_forward_fixed(self, query, key, value, attn_mask=None, window_size=(-1, -1)):
    """FlashMultiheadAttention.forward with Q, K, V in torch's (batch, heads, seq, dim) layout."""
    B, L, _ = query.shape
    S = key.shape[1]
    q = self.q_proj(query).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
    k = self.k_proj(key).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
    v = self.v_proj(value).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    return self.out_proj(out.transpose(1, 2).reshape(B, L, -1))


class FoundationStereoRunner:
    """Loads the model once; disparity(left, right) runs it on one rectified pair."""

    def __init__(self, repo_dir, ckpt_path, valid_iters=32, fix_attention=True, hierarchical=False,
                 fp16=True, device='cuda'):
        """
        repo_dir:      cloned FoundationStereo repository (contains core/, Utils.py, depth_anything/)
        ckpt_path:     .../<model>/model_best_bp2.pth, with cfg.yaml in the same folder
        valid_iters:   refinement iterations (the demo uses 32; 16 is about twice as fast)
        fix_attention: see the module docstring
        hierarchical:  coarse-to-fine inference (the repo suggests it for images over ~1000 px)
        fp16:          mixed precision (T4: fp16 yes, bf16 no)
        """
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        from omegaconf import OmegaConf
        import core.submodule as submodule
        from core.foundation_stereo import FoundationStereo
        from core.utils.utils import InputPadder

        attn = submodule.FlashMultiheadAttention
        if not hasattr(attn, '_forward_repo'):
            attn._forward_repo = attn.forward                  # remember the repository's version
        attn.forward = _attention_forward_fixed if fix_attention else attn._forward_repo

        cfg = OmegaConf.load(os.path.join(os.path.dirname(ckpt_path), 'cfg.yaml'))
        if 'vit_size' not in cfg:
            cfg['vit_size'] = 'vitl'
        cfg['valid_iters'] = valid_iters
        cfg['hiera'] = int(hierarchical)
        cfg['scale'] = 1.0
        self.model = FoundationStereo(cfg)
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        self.model.load_state_dict(ckpt['model'])
        del ckpt
        self.model.to(device).eval()

        self.InputPadder = InputPadder
        self.device, self.valid_iters, self.hierarchical, self.fp16 = device, valid_iters, hierarchical, fp16
        self.fix_attention, self.vit_size = fix_attention, cfg['vit_size']

    @torch.no_grad()
    def disparity(self, left, right):
        """left, right: rectified images, (H, W) grayscale or (H, W, 3) RGB, uint8.

        Returns (H, W) float32 disparity of the left image in pixels (x_right = x_left - disparity).
        NaN where there is no valid match: disparity <= 0, or the match would fall outside the right image.
        """
        def tensor(img):
            img = np.repeat(img[..., None], 3, axis=2) if img.ndim == 2 else img
            return torch.as_tensor(img).to(self.device).float()[None].permute(0, 3, 1, 2)   # 0-255, as in the demo

        a, b = tensor(left), tensor(right)
        H, W = a.shape[-2:]
        padder = self.InputPadder(a.shape, divis_by=32, force_square=False)
        a, b = padder.pad(a, b)
        with torch.autocast('cuda', enabled=self.fp16):
            if self.hierarchical:
                disp = self.model.run_hierachical(a, b, iters=self.valid_iters, test_mode=True, small_ratio=0.5)
            else:
                disp = self.model.forward(a, b, iters=self.valid_iters, test_mode=True)
        disp = padder.unpad(disp.float()).cpu().numpy().reshape(H, W).astype(np.float32)

        x = np.arange(W, dtype=np.float32)[None, :]
        disp[(disp <= 0) | (x - disp < 0)] = np.nan            # no match / not visible in the right image
        return disp

    def close(self):
        """Free the GPU memory."""
        del self.model
        torch.cuda.empty_cache()
