import os
from typing import Optional
from openai import OpenAI

class DocumentSummarizer:
    """
    Service class to handle document summarization using an LLM.
    Abstraction layer allows for easy switching between OpenAI, Claude, or local LLMs.
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4o"):
        # Default to OpenAI, but can be easily extended
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        
        if self.api_key:
            self.client = OpenAI(api_key=self.api_key)
        else:
            # Fallback/Mock mode if no API key is provided for prototype
            self.client = None

    def summarize(self, anonymized_text: str) -> str:
        """
        Summarizes the provided anonymized text.
        IMPORTANT: This function only receives text that has already been anonymized.
        """
        if not anonymized_text:
            return "No text provided for summarization."

        prompt = (
            "You are a helpful assistant. Please provide a concise summary of the following document. "
            "Note: The document has been anonymized to protect privacy. Placeholders like [PERSON], [ORG], etc., "
            "are used in place of sensitive information. Maintain these placeholders in your summary.\n\n"
            f"Document Content:\n{anonymized_text}"
        )

        if not self.client:
            return f"[MOCK SUMMARY] As no API key was provided, here is a mock summary of the anonymized text: {anonymized_text[:100]}..."

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a precise summarization assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.5,
                max_tokens=500
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"Error during summarization: {str(e)}"
