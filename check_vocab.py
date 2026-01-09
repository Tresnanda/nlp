import pickle

with open('pos_vocab.pkl', 'rb') as f:
    vocab = pickle.load(f)

print("Keys in vocabulary:", vocab.keys())
print("\nChecking special tokens:")
print("word2idx keys (first 10):", list(vocab['word2idx'].keys())[:10])
print("char2idx keys (first 10):", list(vocab['char2idx'].keys())[:10])
print("tag2idx keys:", list(vocab['tag2idx'].keys())[:10])

# Check for PAD token variations
print("\nLooking for PAD tokens:")
for key in vocab['word2idx']:
    if 'pad' in key.lower():
        print(f"  Found in word2idx: '{key}'")
        
for key in vocab['char2idx']:
    if 'pad' in key.lower():
        print(f"  Found in char2idx: '{key}'")
