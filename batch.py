from typing import List
from anonymizer import LegalDocumentAnonymizer, AnonymizationContext

def anonymize_documents(docs: List[str], debug=False) -> List[str]:
    """
    Anonymize multiple documents with shared entity consistency.
    """
    context = AnonymizationContext()
    anonymizer = LegalDocumentAnonymizer(context, debug=debug)

    return [anonymizer.anonymize(doc) for doc in docs]
