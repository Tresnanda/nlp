"""
Simple test script to verify model loading
"""
import torch
from model_loader import ModelLoader

def test_model_loading():
    print("="*50)
    print("Testing Model Loading")
    print("="*50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    loader = ModelLoader(device=device)
    
    # Test POS model
    print("\n1. Testing POS Model...")
    try:
        loader.load_pos_model('bilstm_crf_fasttext_char.pt')
        print("✓ POS model loaded successfully!")
        
        # Test prediction
        result = loader.predict_pos("Apple Inc. is located in California")
        print(f"  Sample prediction: {result['tokens'][:3]} -> {result['pos_tags'][:3]}")
    except Exception as e:
        print(f"✗ POS model failed: {e}")
    
    # Test NER model
    print("\n2. Testing NER Model...")
    try:
        loader.load_ner_model('ner_model_best.pt')
        print("✓ NER model loaded successfully!")
        
        # Test prediction
        result = loader.predict_ner("Apple Inc. is located in California")
        print(f"  Sample prediction: {result['tokens'][:3]} -> {result['ner_tags'][:3]}")
    except Exception as e:
        print(f"✗ NER model failed: {e}")
    
    # Test NER+POS model
    print("\n3. Testing NER+POS Model...")
    try:
        loader.load_ner_pos_model('ner_pos_model_best.pt')
        print("✓ NER+POS model loaded successfully!")
        
        # Test prediction
        result = loader.predict_ner_with_pos("Apple Inc. is located in California")
        print(f"  Sample prediction: {result['tokens'][:3]} -> {result['ner_tags'][:3]}")
    except Exception as e:
        print(f"✗ NER+POS model failed: {e}")
    
    print("\n" + "="*50)
    print("Test Complete!")
    print("="*50)

if __name__ == '__main__':
    test_model_loading()
