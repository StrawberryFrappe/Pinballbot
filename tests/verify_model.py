import sys
import os
import torch
import numpy as np

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from player.model import ActorCritic

def test_model():
    print("Initializing ActorCritic...")
    model = ActorCritic(state_dim=7, n_actions=3)
    print("Model initialized successfully.")
    
    print("\nModel Architecture:")
    print(model)
    
    # Test forward pass with dummy data
    batch_size = 4
    dummy_diff = torch.randn(batch_size, 1, 84, 84)
    dummy_state = torch.randn(batch_size, 7)
    
    print(f"\nTesting forward pass with batch size {batch_size}...")
    logits, value = model(dummy_diff, dummy_state)
    
    print(f"Logits shape: {logits.shape} (Expected: [{batch_size}, 3])")
    print(f"Value shape: {value.shape} (Expected: [{batch_size}])")
    
    assert logits.shape == (batch_size, 3)
    assert value.shape == (batch_size,)
    print("\nForward pass successful!")

if __name__ == "__main__":
    test_model()
