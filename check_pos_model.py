import torch

# Load the POS model checkpoint to inspect its structure
checkpoint = torch.load('bilstm_crf_fasttext_char.pt', map_location='cpu')

print("Checkpoint keys:", checkpoint.keys() if isinstance(checkpoint, dict) else "Not a dict - direct state_dict")
print("\nCheckpoint type:", type(checkpoint))

if isinstance(checkpoint, dict):
    for key, value in checkpoint.items():
        if key == 'vocab_data' and value is not None:
            print(f"\nvocab_data keys: {value.keys()}")
        elif isinstance(value, dict):
            print(f"\n{key} type: dict, keys: {list(value.keys())[:5]}...")
        else:
            print(f"\n{key} type: {type(value)}")
