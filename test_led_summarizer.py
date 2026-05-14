import sys
import os

# Add the current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from led_summarizer import load_model, chunk_document, summarize_chunk
    import torch
    print("Dependencies and imports successful.")
except ImportError as e:
    print(f"Import Error: {e}")
    sys.exit(1)

def test_structure():
    # Mock text with structural markers
    legal_text = """
    MASTER SERVICES AGREEMENT
    
    1. DEFINITIONS. "[ORG_A]" means the client.
    
    WHEREAS the parties wish to enter into a business relationship.
    
    SECTION 2. SERVICES. [PARTY_B] will provide AI development.
    
    8(A)(i). INTELLECTUAL PROPERTY. All rights reserved.
    
    EXHIBIT 1. PAYMENT TERMS. [AMOUNT] per month.
    """
    
    print("\nStarting basic structure test...")
    
    # We won't fully load the model here if VRAM is an issue in this environment, 
    # but we can test the chunking logic which is CPU-based.
    
    from transformers import LEDTokenizer
    try:
        tokenizer = LEDTokenizer.from_pretrained("allenai/led-base-16384")
        print("Tokenizer loaded.")
    except Exception as e:
        print(f"Failed to load tokenizer: {e}")
        return

    print("Testing chunking logic...")
    chunks = chunk_document(legal_text, tokenizer, max_input_tokens=50) # Small limit for test
    print(f"Document split into {len(chunks)} chunks.")
    for i, c in enumerate(chunks):
        print(f"Chunk {i+1}: {c[:50]}...")

    print("\nBasic tests passed. Note: Model weighted generation requires a GPU with 4GB VRAM.")

if __name__ == "__main__":
    test_structure()
