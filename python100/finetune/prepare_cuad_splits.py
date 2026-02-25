import json
import random

# Load CUAD
with open('CUAD_v1/CUAD_v1.json') as f:
    data = json.load(f)

# Random split (80/20)
random.seed(42)
all_data = data.get('data', [])
random.shuffle(all_data)
split_idx = int(len(all_data) * 0.8)
train_data = all_data[:split_idx]
dev_data = all_data[split_idx:]

# Save splits
with open('CUAD_v1/train_cuad.json', 'w') as f:
    json.dump({'data': train_data}, f)
    
with open('CUAD_v1/dev_cuad.json', 'w') as f:
    json.dump({'data': dev_data}, f)

print(f'Train set: {len(train_data)} documents, {sum(len(p.get("qas", [])) for p in train_data)} QAs')
print(f'Dev set: {len(dev_data)} documents, {sum(len(p.get("qas", [])) for p in dev_data)} QAs')
