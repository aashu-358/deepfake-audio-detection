import unittest
import numpy as np
import torch
import os
import sys

# Ensure project root is in path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import src.config as config
from src.model import get_model
from src.dataset import DeepfakeAudioDataset
from src.predict_helper import predict_spectrogram

class TestPipeline(unittest.TestCase):
    def test_model_shapes(self):
        """Test that all three architectures return [B, 1] logits for input shape [B, 1, F, T]."""
        batch_size = 4
        # At 16000Hz, 4s duration, 512 hop: 4 * 16000 // 512 = 125 frames
        # librosa usually pads, resulting in 126 frames. Let's test with 125 and 126
        for t_frames in [125, 126]:
            x = torch.randn(batch_size, 1, config.N_MELS, t_frames)
            
            for model_name in ["cnn", "resnet18d", "efficientnet_b0"]:
                try:
                    model = get_model(model_name, pretrained=False)
                    out = model(x)
                    self.assertEqual(out.shape, (batch_size, 1))
                except Exception as e:
                    self.fail(f"Model {model_name} failed with shape {x.shape}: {e}")

    def test_crop_pad_spectrogram(self):
        """Test spectrogram cropping and padding logic."""
        # Initialize a dataset helper with dummy files
        dataset = DeepfakeAudioDataset(split="training", cache=False, is_train=False)
        target_len = dataset.target_len
        
        # Test Case 1: Short spectrogram (needs padding)
        short_spec = np.random.randn(config.N_MELS, target_len - 20)
        padded = dataset.crop_pad_spectrogram(short_spec)
        self.assertEqual(padded.shape, (config.N_MELS, target_len))
        # Check that padding was done with -80.0
        np.testing.assert_almost_equal(padded[:, -20:], -80.0)
        
        # Test Case 2: Long spectrogram (needs cropping)
        long_spec = np.random.randn(config.N_MELS, target_len + 50)
        
        # Center crop (is_train=False)
        cropped_center = dataset.crop_pad_spectrogram(long_spec)
        self.assertEqual(cropped_center.shape, (config.N_MELS, target_len))
        
        # Random crop (is_train=True)
        dataset.is_train = True
        cropped_random = dataset.crop_pad_spectrogram(long_spec)
        self.assertEqual(cropped_random.shape, (config.N_MELS, target_len))

    def test_sliding_window_inference(self):
        """Test that sliding window helper averages outputs correctly and handles short inputs."""
        model = get_model("cnn", pretrained=False)
        device = torch.device("cpu")
        
        # Long spectrogram (T = 300 frames, should create 4 windows: 0..125, 62..187, 124..249, 175..300)
        spec_long = np.random.randn(config.N_MELS, 300)
        avg_prob, probs = predict_spectrogram(spec_long, model, device)
        
        self.assertTrue(0.0 <= avg_prob <= 1.0)
        self.assertEqual(len(probs), 4)
        
        # Short spectrogram (T = 50 frames, should pad and return 1 window)
        spec_short = np.random.randn(config.N_MELS, 50)
        avg_prob_short, probs_short = predict_spectrogram(spec_short, model, device)
        
        self.assertTrue(0.0 <= avg_prob_short <= 1.0)
        self.assertEqual(len(probs_short), 1)

if __name__ == "__main__":
    unittest.main()
