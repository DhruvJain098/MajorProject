"""
Extract unique clause questions from CUAD dataset
"""

import json

# Load CUAD data
with open('./CUAD_v1/CUAD_v1.json', 'r') as f:
    data = json.load(f)

# Extract unique questions (clauses)
questions = set()
question_mapping = {}

for doc in data['data']:
    for paragraph in doc['paragraphs']:
        for qa in paragraph['qas']:
            q = qa['question']
            if q not in questions:
                questions.add(q)
                # Simplify to clause name by extracting the part in quotes
                if '"' in q:
                    clause_name = q.split('"')[1]
                    question_mapping[clause_name] = q

# Sort and print
print(f"Total unique questions: {len(questions)}\n")
print("Clause Names and Questions:")
print("-" * 80)
for i, (clause, full_q) in enumerate(sorted(question_mapping.items()), 1):
    print(f"{i}. Clause: {clause}")
    print(f"   Question: {full_q}")
    print()
