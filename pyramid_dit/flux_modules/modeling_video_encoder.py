import torch
import torch.nn as nn
import os

from transformers import VideoMAEModel

from typing import Optional, Union, List


class VideoEncoderWithMask(nn.Module):
    """
    Video encoder that matches the text encoder interface.
    Uses VideoMAE to extract video features for video-to-audio generation.
    """
    def __init__(self, model_path, torch_dtype, model_name="pyramid_flux"):
        super().__init__()
        
        # Determine pooled dimension based on model
        if model_name == "pyramid_flux":
            pooled_dim = 768
        elif model_name == "pyramid_mmdit":
            pooled_dim = 2048
        else:
            pooled_dim = 768  # Default to flux
        
        # Load VideoMAE encoder
        video_encoder_path = os.path.join(model_path, 'video_encoder')
        
        # Try to load from local path first, otherwise download from Hugging Face
        if os.path.exists(video_encoder_path):
            print(f"Loading VideoMAE from {video_encoder_path}")
            self.encoder = VideoMAEModel.from_pretrained(
                video_encoder_path,
                torch_dtype=torch_dtype
            )
        else:
            print("VideoMAE not found locally. Downloading from Hugging Face...")
            print("This will download ~330MB. Using MCG-NJU/videomae-base")
            self.encoder = VideoMAEModel.from_pretrained(
                "MCG-NJU/videomae-base",
                torch_dtype=torch_dtype
            )
            # Optionally save for future use
            # self.encoder.save_pretrained(video_encoder_path)
        
        # Get encoder hidden dimension
        encoder_dim = self.encoder.config.hidden_size  # 768 for base model
        
        # Project to required 4096 dimensions (joint_attention_dim)
        # Initialize with same dtype as encoder
        self.proj_to_4096 = nn.Linear(encoder_dim, 4096)
        self.proj_to_4096 = self.proj_to_4096.to(dtype=torch_dtype)
        
        # Pooler for global embeddings (pooled_projection_dim)
        self.pooler = nn.Linear(encoder_dim, pooled_dim)
        self.pooler = self.pooler.to(dtype=torch_dtype)
        
        self._freeze()
    
    def _freeze(self):
        for param in self.parameters():
            param.requires_grad = False
    
    def forward(self, video_input: Union[List, torch.Tensor], device: Optional[torch.device] = None):
        """
        Args:
            video_input: Video input
                - List of video tensors: [video1, video2, ...]
                - Single tensor: [batch, channels, frames, height, width]
            device: Target device
        
        Returns:
            tuple: (prompt_embeds, prompt_attention_mask, pooled_prompt_embeds)
                - prompt_embeds: [batch, seq_len, 4096]
                - prompt_attention_mask: [batch, seq_len]
                - pooled_prompt_embeds: [batch, 768] (Flux) or [batch, 2048] (MMDiT)
        """
        with torch.no_grad():
            # Handle input format
            if isinstance(video_input, list):
                # If list of tensors, stack them
                if isinstance(video_input[0], torch.Tensor):
                    video_batch = torch.stack(video_input)
                else:
                    video_batch = video_input
            else:
                video_batch = video_input
            
            # Ensure video is a tensor
            if not isinstance(video_batch, torch.Tensor):
                raise ValueError(f"Expected tensor or list of tensors, got {type(video_batch)}")
            
            # Move to device and match dtype
            encoder_dtype = next(self.encoder.parameters()).dtype
            if device is not None:
                video_batch = video_batch.to(device)
            # Convert to match encoder dtype
            video_batch = video_batch.to(dtype=encoder_dtype)
            
            # VideoMAE expects: [batch, num_frames, channels, height, width]
            # If input is [batch, channels, frames, height, width], permute
            if video_batch.dim() == 5:
                b, c, t, h, w = video_batch.shape
                video_batch = video_batch.permute(0, 2, 1, 3, 4)  # [b, t, c, h, w]
            
            # Extract features from VideoMAE
            outputs = self.encoder(
                pixel_values=video_batch,
                output_hidden_states=True
            )
            
            # Get sequence embeddings: [batch, num_patches, hidden_dim]
            features = outputs.last_hidden_state  # [batch, seq_len, encoder_dim]
            
            # Project to 4096 dimensions (required by DiT)
            prompt_embeds = self.proj_to_4096(features)  # [batch, seq_len, 4096]
            
            # Create attention mask (all valid patches)
            batch_size, seq_len = prompt_embeds.shape[:2]
            prompt_attention_mask = torch.ones(
                (batch_size, seq_len),
                dtype=torch.float32,
                device=device if device else prompt_embeds.device
            )
            
            # Pooled embeddings (use CLS token at index 0, or mean pooling)
            # VideoMAE has CLS token at the beginning
            pooled = features[:, 0]  # CLS token [batch, encoder_dim]
            # Alternative: pooled = features.mean(dim=1)  # Mean pooling
            
            pooled_prompt_embeds = self.pooler(pooled)  # [batch, 768 or 2048]
            
            return prompt_embeds, prompt_attention_mask, pooled_prompt_embeds

