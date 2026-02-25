import json
import os

# Check files exist
train_exists = os.path.exists('CUAD_v1/train_cuad.json')
dev_exists = os.path.exists('CUAD_v1/dev_cuad.json')

print(f"Train file exists: {train_exists}")
print(f"Dev file exists: {dev_exists}")

if train_exists and dev_exists:
    with open('CUAD_v1/train_cuad.json') as f:
        train = json.load(f)
    with open('CUAD_v1/dev_cuad.json') as f:
        dev = json.load(f)
    
    train_qas = sum(len(p.get('qas', [])) for d in train['data'] for p in d.get('paragraphs', []))
    dev_qas = sum(len(p.get('qas', [])) for d in dev['data'] for p in d.get('paragraphs', []))
    
    print(f"\nTrain set: {len(train['data'])} docs, {train_qas} QAs")
    print(f"Dev set: {len(dev['data'])} docs, {dev_qas} QAs")
    print(f"\nReady to train!")
