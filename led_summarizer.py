import re
import torch
from transformers import LEDTokenizer, LEDForConditionalGeneration, pipeline

_LED_MODEL = None
_LED_TOKENIZER = None

def load_model():
    """
    Loads LED-base-16384 with memory-efficient settings (Singleton).
    - Uses fp16 to reduce VRAM usage.
    - Specifically targets CUDA if available for maximum speed.
    """
    global _LED_MODEL, _LED_TOKENIZER
    
    if _LED_MODEL is not None and _LED_TOKENIZER is not None:
        return _LED_TOKENIZER, _LED_MODEL

    model_name = "allenai/led-base-16384"
    print(f"Loading {model_name}...")
    
    _LED_TOKENIZER = LEDTokenizer.from_pretrained(model_name)
    
    # Check for GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Targeting device for LED: {device}")

    # torch_dtype=torch.float16 is critical for 4GB VRAM
    # device_map="auto" is still best practice for memory management, 
    # but we can force it to prioritize the GPU.
    _LED_MODEL = LEDForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True
    )
    
    print(f"LED Model loaded on: {_LED_MODEL.device}")
    return _LED_TOKENIZER, _LED_MODEL

def clean_legal_noise(text: str) -> str:
    """
    Step 1: Clean the text BEFORE summarization to reduce hallucinations.
    """
    # Remove classification noise
    text = re.sub(r"\b(CLASSIFIED|UNCLASSIFIED|REDACTED)\b", "", text, flags=re.I)

    # Remove repeated separators
    text = re.sub(r"[=▬\-]{3,}", "\n", text)

    # Normalize whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()

def chunk_document(text, tokenizer, max_input_tokens=2500):
    """
    Refined structural chunking for legal documents.
    Prevents hallucinations by ensuring context is small enough for accurate attention.
    """
    # Structural markers: Recitals, Sections, Exhibits, and hierarchical numbering
    # e.g., "SECTION 1", "WHEREAS", "1.1", "8(a)(i)"
    split_pattern = r"(?i)(\n\s*(?:WHEREAS|SECTION|ARTICLE|EXHIBIT|SCHEDULE|AMENDMENT|RECITAL)\s+[^\n]+|(?:\n\s*(?:\d+\.|\(\d+\)|[A-Z]\.|\([A-Z]\))))"
    
    raw_segments = re.split(split_pattern, text)
    chunks = []
    current_chunk = ""
    
    for segment in raw_segments:
        candidate = current_chunk + segment
        tokens = tokenizer.encode(candidate, add_special_tokens=False)
        
        if len(tokens) > max_input_tokens:
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
            current_chunk = segment
        else:
            current_chunk = candidate
            
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
        
    return chunks

def summarize_chunk(chunk, tokenizer, model, max_output_tokens=384):
    """
    Summarizes a legal chunk with strict parameters to prevent hallucinations.
    """
    prompt_prefix = (
        "You are a legal contract summarizer.\n\n"
        "Rules:\n"
        "- Summarize only what is explicitly stated in the amendment subparagraphs.\n"
        "- Do not invent, infer, interpret, explain, or clarify any term.\n"
        "- Do not add definitions, background, intent, or commentary.\n"
        "- Preserve all legal obligations, rights, conditions, scope, and applicability exactly as written.\n"
        "- If the same rule or amendment appears multiple times, summarize it once.\n"
        "- Do not repeat obligations.\n"
        "- Do not introduce new parties.\n"
        "- Do not modify or reinterpret entity references.\n"
        "- Ignore classification labels, formatting artifacts, OCR noise, and redaction markers.\n\n"
        "Task:\n"
        "Produce a single concise legal summary of the following anonymized contract section.\n\n"
        "Text:\n"
        "<<<\n"
    )
    input_text = f"{prompt_prefix}{chunk}\n>>>"
    
    inputs = tokenizer(input_text, return_tensors="pt", max_length=16384, truncation=True)
    input_ids = inputs.input_ids.to(model.device)
    attention_mask = inputs.attention_mask.to(model.device)
    
    # Global attention on the first token is mandatory for LED stability
    global_attention_mask = torch.zeros_like(attention_mask)
    global_attention_mask[:, 0] = 1
    
    with torch.no_grad():
        summary_ids = model.generate(
            input_ids,
            attention_mask=attention_mask,
            global_attention_mask=global_attention_mask,
            max_length=max_output_tokens,
            min_length=64,
            num_beams=4,
            length_penalty=2.0,
            early_stopping=True,
            no_repeat_ngram_size=3,
            repetition_penalty=1.2, # Prevents looping hallucinations
            do_sample=False # Force deterministic output
        )
    
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

def merge_summaries(summaries: list, tokenizer, model) -> str:
    """
    Step 6: Safer aggregation via second-pass merge.
    Prevents duplication and drift across independently summarized chunks.
    """
    merged_prompt = (
        "You are given factual summaries of sections of the same legal agreement.\n"
        "Merge them into a single concise summary.\n"
        "Do NOT add new information.\n"
        "Do NOT repeat the same obligation.\n\n"
        + "\n".join(summaries)
    )
    # Using a slightly smaller max_output_tokens for the final merge
    return summarize_chunk(merged_prompt, tokenizer, model, max_output_tokens=256)

def summarize_document(text):
    """
    Redesigned pipeline for fact-preservation with pre-cleaning and merge-pass.
    """
    text = clean_legal_noise(text)
    tokenizer, model = load_model()
    
    print(f"Status: Processing document...")
    chunks = chunk_document(text, tokenizer)
    print(f"Status: Split into {len(chunks)} structural chunks.")
    
    chunk_summaries = []
    for i, chunk in enumerate(chunks):
        print(f"Status: Summarizing chunk {i+1}/{len(chunks)}...")
        summary = summarize_chunk(chunk, tokenizer, model)
        chunk_summaries.append(summary)
        
    # Final aggregation via second-pass merge
    print(f"Status: Merging chunk summaries...")
    final_summary = merge_summaries(chunk_summaries, tokenizer, model)
    return final_summary

def summarize_file(input_path, output_path=None):
    """
    Reads a file, summarizes it, and optionally saves the result to a text file.
    """
    if not os.path.exists(input_path):
        print(f"Error: File {input_path} not found.")
        return None

    print(f"Reading file: {input_path}")
    with open(input_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    summary = summarize_document(text)
    
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(summary)
        print(f"Success: Summary saved to {output_path}")
    
    return summary

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Legal Document Summarizer (LED)")
    parser.add_argument("--input", type=str, help="Path to the input text file")
    parser.add_argument("--output", type=str, help="Path to save the summary (e.g., summary.txt)")
    
    args = parser.parse_args()
    
    if args.input:
        summarize_file(args.input, args.output)
    else:
        # Fallback to mock test if no input provided
        print("No input file provided. Running with mock example...")
        mock_contract = """
        AGREEMENT
        1. PARTIES. This agreement is between [PARTY_A] and [PARTY_B].
        WHEREAS [PARTY_A] wishes to engage [PARTY_B] for legal services.
        SECTION 2. OBLIGATIONS. [PARTY_B] shall provide 24/7 support.
        SECTION 3. TERMINATION. This can be terminated by 30 days notice.
        EXHIBIT A. FEES. Total fee is [AMOUNT].
        """
        result = summarize_document(mock_contract)
        print("\n--- FINAL SUMMARY ---")
        print(result)
