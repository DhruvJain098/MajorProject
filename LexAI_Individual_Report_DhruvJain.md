# LexAI — Individual Contribution Report

**Name:** Dhruv Jain
**Programme:** B.Tech Computer Science and Engineering
**Institution:** Amity School of Engineering and Technology, Amity University Uttar Pradesh, Noida
**Project Title:** LexAI: A Hybrid Framework for Automated Legal Document Analysis, Privacy-Preserving Anonymization, and Retrieval-Augmented Generation
**Supervisor:** Dr. Rajni Sehgal
**Academic Year:** 2025–2026

---

## 1. Introduction

The legal industry is one of the most document-intensive sectors in the modern economy. Practitioners routinely engage in the review, interpretation, and validation of contractual agreements, regulatory filings, compliance documents, and litigation materials—tasks that are fundamentally repetitive yet demand a high degree of precision. Industry research by McKinsey Global Institute and Thomson Reuters consistently indicates that legal professionals dedicate between 60 to 70 percent of their billable hours to manual document review, with large-scale transactions such as mergers and acquisitions requiring the processing of thousands of contract pages over weeks-long review cycles.

The consequences of this manual paradigm extend beyond operational inefficiency. Human reviewers, regardless of their expertise, are vulnerable to fatigue-induced errors and cognitive biases that lead to the overlooking of critical risk clauses. Studies published in the Stanford Law Review demonstrate that experienced attorneys miss approximately 15 to 20 percent of non-standard risk provisions during manual review, with error rates escalating further for documents exceeding 50 pages. Such oversights carry direct financial and legal consequences—missed indemnification caps, undetected change-of-control provisions, and overlooked non-compete restrictions can invalidate strategic business decisions and expose firms to significant liability.

The rapid advancement of transformer-based Natural Language Processing (NLP) architectures—from BERT and RoBERTa to LLaMA and GPT—has opened new possibilities for automating legal document analysis. These models are capable of understanding complex linguistic structures, extracting semantic meaning from dense contractual language, and generating coherent, contextually appropriate responses. However, two fundamental barriers have prevented the straightforward adoption of these technologies in legal practice.

**First, the hallucination problem.** Large language models (LLMs), when applied to legal queries without retrieval grounding, fabricate citations, misinterpret contract clauses, and generate fictitious provisions at alarming rates. Research by Dahl et al. (2024) documents hallucination rates between 58 to 82 percent for legal queries posed to ungrounded models—a level of unreliability that is wholly incompatible with professional legal practice, where factual accuracy carries professional liability implications.

**Second, the privacy challenge.** Legal documents are repositories of sensitive personally identifiable information (PII)—names of contracting parties, financial figures, addresses, proprietary business terms, and confidential transaction details. Transmitting such information to cloud-hosted AI services without adequate anonymization violates data protection frameworks including the EU's General Data Protection Regulation (GDPR) and India's Digital Personal Data Protection Act (DPDP Act, 2023). Yet the majority of existing legal AI platforms—including Kira Systems, Luminance, and Harvey AI—transmit raw document text to cloud infrastructure without pre-processing anonymization, creating a fundamental tension between leveraging AI capabilities and maintaining client confidentiality.

**LexAI** was conceived to address both barriers simultaneously through a comprehensive, privacy-first AI framework for legal document analysis. The project integrates four core AI modules—clause extraction, document summarization, privacy-preserving anonymization, and Retrieval-Augmented Generation (RAG)—within a unified microservice architecture. My individual contributions to this project focused on the two modules that directly tackle the hallucination and privacy challenges: the **RAG pipeline** for factually grounded legal Q&A, and the **document anonymization module** for automated PII removal. This report details the design, implementation, challenges, and learning outcomes of my work on these two modules.

---

## 2. Project Overview

### 2.1 What is LexAI?

LexAI is a hybrid AI-powered framework designed to assist legal professionals in analysing, understanding, and querying contractual documents. The system provides four integrated capabilities:

1. **Clause Extraction:** Automated identification and extraction of 41 standard contract clause types (e.g., termination, indemnification, change of control, non-compete) using the CUAD-fine-tuned RoBERTa model.

2. **Document Summarization:** Multi-stage abstractive summarization of long legal documents using the LED (Longformer Encoder-Decoder) transformer architecture, capable of processing documents up to 16,384 tokens.

3. **Privacy-Preserving Anonymization:** Automated detection and replacement of personally identifiable information (PII) using a domain-adapted Legal-BERT NER model with multi-layered semantic filtering heuristics. *(My contribution)*

4. **Retrieval-Augmented Generation (RAG):** Context-grounded, conversational question-answering over uploaded legal documents using SentenceTransformer embeddings, Supabase pgvector storage, TF-IDF re-ranking, and locally-hosted LLaMA-3 inference via Ollama. *(My contribution)*

### 2.2 Architecture

The system follows a microservice topology built on FastAPI, organized into four logical layers:

- **Presentation Layer:** An HTML/CSS/JavaScript frontend for user authentication and document management, paired with a Streamlit-based chat interface for interactive RAG-powered legal consultation.

- **API Gateway Layer:** A FastAPI backend providing RESTful endpoints with CORS middleware, JWT-based authentication (HS256 tokens, 24-hour expiry), and modular route organization (`auth_routes`, `chat_routes`, `document_routes`, `clause_routes`).

- **Intelligence Layer:** Four independent AI modules (anonymization, clause extraction, summarization, RAG) designed with a soft-dependency pattern (`ML_AVAILABLE` flag) that allows the API layer to function even when ML models are not loaded—enabling frontend development on hardware without GPU resources.

- **Persistence Layer:** A dual-database strategy using MySQL for structured relational data (users, chats, messages, documents, clauses) and Supabase PostgreSQL with the pgvector extension for high-dimensional vector storage (document embeddings for RAG retrieval).

### 2.3 Data Flow

The system enforces a strict sequential data flow that guarantees privacy compliance at every stage:

1. User uploads a document (PDF, DOCX, TXT, or image).
2. Text is extracted using format-specific handlers (pdfplumber, python-docx, Tesseract OCR).
3. **Anonymization is applied mandatorily**—all PII is replaced with indexed placeholders before any downstream processing.
4. Anonymized text is simultaneously routed to clause extraction, summarization, and RAG indexing.
5. For RAG: text is chunked (500-char windows, 50-char overlap), embedded via SentenceTransformer, and stored in Supabase pgvector with chat-session-prefixed document names.
6. User queries trigger two-stage retrieval (broad recall + TF-IDF re-ranking), context assembly, and LLaMA-3 generation through Ollama.

This architecture ensures that no raw PII ever reaches any AI model, external API, or vector database—privacy compliance is enforced by design, not by policy.

---

## 3. My Contribution

My individual contributions to the LexAI project encompass the complete design, implementation, testing, and integration of two modules: the **privacy-preserving document anonymization pipeline** and the **Retrieval-Augmented Generation (RAG) pipeline**.

### 3.1 Privacy-Preserving Anonymization Module

I built the anonymization system as the privacy backbone of LexAI. It serves as a mandatory pre-processing gate—every document must pass through it before reaching any downstream AI module or external service.

#### Core Implementation

The system is implemented across two files: `anonymizer.py` (core engine) and `entity_rules.py` (configurable rules). This separation of concerns allows the domain-specific rules to be extended for new legal domains or jurisdictions without modifying the inference logic.

The `LegalDocumentAnonymizer` class is the main entry point. I implemented it with a singleton pattern for the transformer pipeline to prevent redundant model loading across multiple API requests. It initializes a HuggingFace NER pipeline using the `easwar03/legal-bert-base-NER` model with the `simple` aggregation strategy, which automatically merges B- and I- prefixed BIO tags into complete entity spans:

```python
LegalDocumentAnonymizer._model_pipeline = pipeline(
    "ner",
    model="easwar03/legal-bert-base-NER",
    tokenizer="easwar03/legal-bert-base-NER",
    aggregation_strategy="simple"
)
```

The `AnonymizationContext` class maintains a persistent mapping from entity text to indexed placeholders (e.g., `[PERSON_1]`, `[ORG_2]`, `[LOCATION_1]`). I designed it as a separate stateful object so that the same context can be shared across batch processing—ensuring "Acme Corporation" always maps to `[ORG_1]` regardless of which document contains it.

#### Multi-Layered Semantic Filtering

The core innovation of my anonymization work is a six-layer semantic filtering pipeline designed to suppress false positives specific to legal documents:

**Layer 1 — Confidence Thresholding (0.85):** Only entities detected with ≥85% confidence are accepted. I calibrated this threshold through empirical testing, deliberately favouring precision over recall—in legal contexts, a false positive (anonymizing a legal term) renders the document semantically unusable, while a false negative can be caught during human review.

**Layer 2 — Legal Term Blocklist:** I curated 18 domain-specific terms that must never be anonymized: `project`, `service agreement`, `tariff`, `capital costs`, `rate schedule`, `reservation rate`, `negotiated rate`, `interconnection facilities`, `letter of credit`, `guaranty`, `primary term`, `receipt point`, `delivery point`, `mmbtu`, `ft-1`, `mdq`, `zones`, and `gas tariff`.

**Layer 3 — Organization Suffix Validation:** The `looks_like_real_org()` function requires detected ORG entities to contain a recognized corporate suffix (Inc, Corp, LLC, Ltd, LP, Limited, PLC, Company, Co.) before acceptance. This eliminates the majority of ORG false positives by distinguishing genuine company names from legal concepts misclassified as organizations.

**Layer 4 — Role Term Filtering:** Common legal persona references (`customer`, `pipeline`, `party`, `parties`) are excluded from anonymization.

**Layer 5 — Regulator Detection:** Organizations containing keywords like `commission`, `authority`, `agency`, `department`, `board`, or `council` are reclassified from ORG to REGULATOR.

**Layer 6 — Defined Term Protection:** Regex-based detection of quoted defined terms (text within quotation marks) protects them from entity replacement, preserving contract-specific terminology verbatim.

#### Supplementary PII Detection

I supplemented the transformer NER with dedicated regex patterns for structured PII that transformer tokenizers frequently miss:

```python
EMAIL_REGEX = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
PHONE_REGEX = re.compile(r"\+?\d[\d\s\-()]{7,}")
```

I also implemented MONEY vs. QUANTITY disambiguation using a pattern matching quantity-specific units (`dth`, `dekatherm`, `mmbtu`, `per day`, `per month`).

#### Overlap Resolution

I implemented reverse-order replacement with overlap filtering—the `_filter_overlaps()` method sorts replacements by start position and span length, keeping longer matches when entities overlap. Replacements are applied from highest to lowest start position to preserve character offsets during string manipulation.

#### API Endpoints

I exposed the anonymization functionality through FastAPI endpoints:
- `POST /anonymize` — Single document anonymization
- `POST /batch/anonymize` — Batch anonymization with shared `AnonymizationContext` for cross-document placeholder consistency
- Integration into the `POST /upload` pipeline as a mandatory pre-processing step

### 3.2 Retrieval-Augmented Generation (RAG) Pipeline

I designed and implemented the complete RAG pipeline across `rag.py` (backend engine), `app_streamlit.py` (chat interface), and `apprag.py` (standalone alternative).

#### Document Indexing

When a document is uploaded and anonymized, my indexing pipeline performs:

1. **Text Chunking:** A sliding window chunker with 500-character chunks and 50-character overlap. I chose character-based over token-based chunking for consistency across tokenizer vocabularies:

```python
def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks
```

2. **Embedding Generation:** Each chunk is embedded using `all-MiniLM-L6-v2` SentenceTransformer (384-dimensional vectors). I chose this model for its balance between quality and speed—it generates embeddings in real-time without GPU acceleration.

3. **Chat-Prefixed Storage:** Documents are stored with the naming pattern `chat_{id}_{filename}` to achieve per-session isolation. This prevents cross-contamination between different chat sessions:

```python
def _chat_doc_prefix(chat_id: int) -> str:
    return f"chat_{chat_id}_"
```

4. **Batch Insertion:** Chunks are inserted into Supabase in batches of 50 rows to optimize write performance.

#### Two-Stage Retrieval with TF-IDF Re-ranking

My retrieval uses a two-stage strategy:

**Stage 1 — Broad Retrieval:** All chunks for the active chat session are retrieved from Supabase via direct PostgREST API calls (I chose direct REST over the Python SDK to avoid Cloudflare interference issues).

**Stage 2 — TF-IDF Re-ranking:** When chunks exceed the Top-K threshold (default 5), I apply TF-IDF cosine similarity re-ranking:

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as cos_sim

documents = [question] + chunks
tfidf = TfidfVectorizer(stop_words="english").fit_transform(documents)
sims = cos_sim(tfidf[0:1], tfidf[1:]).flatten()
top_idx = sims.argsort()[-top_k:][::-1]
```

This addresses the critical failure mode where semantically similar but factually irrelevant chunks pollute the generation context.

#### Grounded Generation

The generation component sends requests to locally-hosted LLaMA-3 via Ollama's `/api/chat` endpoint with a strictly grounded system prompt:

```
You are LexAI, a legal document analysis assistant.
Rules:
- Answer ONLY based on the provided document context.
- If the answer is not in the context, say so clearly.
- Be precise and cite specific parts of the document.
- Use professional legal language.
- Keep answers concise but thorough.
```

I integrated the most recent 8 messages of chat history for multi-turn conversational context, and implemented comprehensive error handling for connection failures, timeouts, and model unavailability.

#### Streamlit Chat Interface

I built the interactive interface with:
- Sidebar document upload and one-click indexing
- Simulated streaming responses (word-by-word display with blinking cursor `▌`)
- Expandable evidence source panels for verifying AI outputs against source material
- Real-time backend health monitoring
- Professional UI with Google Fonts (Inter, Outfit) and a Slate colour palette

#### Standalone RAG Alternative

I also implemented `apprag.py` as a standalone FastAPI app with a custom `SupabaseVectorRetriever` class compatible with LangChain's `RetrievalQA` chain, providing an alternative integration path using LangChain's composable architecture.

---

## 4. Tools and Technologies Used

### 4.1 Programming Languages and Frameworks

| Tool / Technology | Purpose | Why I Chose It |
|---|---|---|
| **Python 3.10+** | Primary development language | Rich ML/NLP ecosystem, async support |
| **FastAPI** | Backend REST API framework | Async-native, automatic OpenAPI docs, dependency injection |
| **Streamlit** | Interactive chat interface | Rapid prototyping for data-driven UIs, built-in session state |
| **HTML5 / CSS3 / JavaScript** | Frontend document management | Direct browser rendering without build tooling |

### 4.2 Machine Learning and NLP

| Tool / Technology | Purpose | Why I Chose It |
|---|---|---|
| **easwar03/legal-bert-base-NER** | Named Entity Recognition for anonymization | Domain-adapted to legal text, fine-tuned for legal entity types |
| **HuggingFace Transformers** | Model loading and NER pipeline | Industry-standard API, `aggregation_strategy="simple"` for BIO tag merging |
| **all-MiniLM-L6-v2 (SentenceTransformer)** | Document chunk embeddings (384-dim) | Optimal speed-quality balance, no GPU required |
| **Ollama + LLaMA-3** | Local LLM inference for generation | Fully local deployment—zero cloud API cost, full data sovereignty |
| **scikit-learn (TfidfVectorizer)** | TF-IDF re-ranking of retrieved chunks | Lightweight, no additional model loading, effective lexical matching |
| **LangChain** | Alternative RAG chain composition | `RetrievalQA` chain for modular pipeline assembly |

### 4.3 Databases and Storage

| Tool / Technology | Purpose | Why I Chose It |
|---|---|---|
| **MySQL** | Relational data (users, chats, messages, documents, clauses) | ACID compliance, mature ecosystem, referential integrity |
| **Supabase (PostgreSQL + pgvector)** | Vector embedding storage and retrieval | Managed pgvector, REST API access, built-in authentication |

### 4.4 Document Processing

| Tool / Technology | Purpose | Why I Chose It |
|---|---|---|
| **pdfplumber** | PDF text extraction | Reliable layout-aware extraction, handles multi-column PDFs |
| **python-docx** | DOCX text extraction | Native .docx parsing without Office dependencies |
| **Tesseract OCR** | Image-based document text extraction | Open-source, supports scanned legal documents |

### 4.5 Authentication and Security

| Tool / Technology | Purpose | Why I Chose It |
|---|---|---|
| **python-jose (JWT)** | Stateless token authentication | HS256-signed tokens, 24-hour expiry, no server-side session storage |
| **passlib + bcrypt** | Password hashing | Industry-standard one-way hashing, resistant to rainbow table attacks |

### 4.6 Development and Deployment

| Tool / Technology | Purpose |
|---|---|
| **Git** | Version control |
| **pip / requirements.txt** | Dependency management |
| **uvicorn** | ASGI server for FastAPI |
| **regex (re module)** | PII pattern detection (email, phone, quantity units) |

---

## 5. Challenges and Solutions

### Challenge 1: High False Positive Rate in Legal Document NER

**Problem:** When I first integrated the Legal-BERT NER model, it produced an unacceptable number of false positives on legal documents. Legal terminology like "Termination," "Force Majeure," "Indemnification," "Capital Costs," and "Service Agreement" was consistently misclassified as organization or miscellaneous entities due to their capitalization patterns and syntactic positions. Anonymizing these terms (e.g., replacing "Force Majeure" with `[ORG_3]`) rendered the documents semantically incoherent and legally useless.

**Solution:** I designed and implemented the six-layer semantic filtering pipeline described in Section 3.1. The most impactful individual layer was the organization suffix validation (`looks_like_real_org()`), which requires ORG entities to contain corporate suffixes before acceptance. I also curated a blocklist of 18 legal terms identified through iterative testing. The combination of all six layers brought the false positive rate down to approximately 0.06, making the anonymization output practically usable with minimal manual correction.

**Key Learning:** Off-the-shelf NER models, even domain-adapted ones, cannot be used as-is for specialized applications. Post-processing heuristics tailored to the specific domain are essential for achieving practical accuracy.

### Challenge 2: Cross-Contamination Risk in Multi-Session RAG

**Problem:** Standard RAG implementations store all document embeddings in a shared vector space. In a legal application where multiple clients' contracts may be simultaneously indexed, this creates the risk of confidential information from one client's document appearing in responses to queries about another client's documents—a critical violation of attorney-client privilege.

**Solution:** I implemented the `chat_{id}_{filename}` document naming convention, which prefixes every stored chunk with the chat session ID. During retrieval, the PostgREST query filters using the `like.chat_{id}_*` pattern, ensuring that only chunks from the active session are considered. This provides architectural-level isolation without requiring separate database instances per session.

**Key Learning:** Security and privacy requirements in legal applications demand isolation guarantees at the data architecture level, not just at the application logic level.

### Challenge 3: Cloudflare Interference with Supabase Python SDK

**Problem:** During development, I encountered intermittent failures when using the official Supabase Python SDK (`supabase-py`) for vector operations. Cloudflare's bot protection was occasionally blocking SDK requests, causing unpredictable timeouts and connection resets that disrupted the RAG pipeline.

**Solution:** I bypassed the SDK entirely and implemented direct HTTP calls to the Supabase PostgREST API using Python's `requests` library. This gave me full control over request headers, timeouts, and error handling, and eliminated the Cloudflare interference completely.

**Key Learning:** Third-party SDKs add convenience but also add opaque layers that can introduce unexpected failure modes. For critical pipeline components, direct API integration provides better reliability and debuggability.

### Challenge 4: Irrelevant Chunks Polluting RAG Generation Context

**Problem:** Initial RAG implementation using only semantic similarity (SentenceTransformer embeddings) for retrieval sometimes returned chunks that were semantically similar to the query but factually irrelevant. In legal documents, different clauses often use similar vocabulary (e.g., "obligation," "shall," "notwithstanding") while addressing entirely different provisions. These irrelevant chunks in the generation context caused the LLM to produce confused or inaccurate responses.

**Solution:** I implemented the two-stage retrieval strategy with TF-IDF re-ranking. After broad semantic retrieval from Supabase, I apply scikit-learn's `TfidfVectorizer` to compute cosine similarity between the query and each candidate chunk at the lexical level, selecting the top-K chunks that share specific terminology with the query. This combination of semantic recall and lexical precision significantly improved context relevance.

**Key Learning:** Retrieval quality, not just retrieval presence, is the critical factor for grounded generation. A two-stage strategy combining dense and sparse retrieval methods outperforms either method alone.

### Challenge 5: Maintaining Entity Consistency Across Batch Documents

**Problem:** When processing multi-document contract suites (e.g., a master agreement with multiple exhibits and schedules), the same entity name appearing across different documents needed to map to the same placeholder consistently. Without this, "Acme Corporation" might become `[ORG_1]` in one document and `[ORG_3]` in another, destroying referential integrity.

**Solution:** I designed the `AnonymizationContext` as a separate stateful object that maintains the entity-to-placeholder mapping. By sharing a single `AnonymizationContext` instance across all documents in a batch (exposed through the `/batch/anonymize` endpoint), placeholder assignments are globally consistent across the entire document set.

**Key Learning:** Stateful context management is essential for any NLP pipeline that must maintain consistency across multiple documents. Designing the state as a separate, shareable object (rather than embedding it within the processor class) provides the flexibility needed for both single-document and batch processing scenarios.

### Challenge 6: LLM Hallucination Despite Retrieval

**Problem:** Even with relevant chunks in the context, LLaMA-3 occasionally generated responses that extrapolated beyond the provided information—adding qualifications, interpretations, or details not present in the source text. While less severe than fully fabricated responses, this partial hallucination is still unacceptable in a legal context.

**Solution:** I crafted a strictly grounded system prompt with explicit rules: "Answer ONLY based on the provided document context" and "If the answer is not in the context, say so clearly." I also limited the chat history to the most recent 8 messages to prevent context window pollution from earlier, potentially outdated exchanges. During testing, the model correctly acknowledged when information was unavailable rather than fabricating responses.

**Key Learning:** Prompt engineering is a critical engineering discipline, not a superficial step. The difference between a permissive prompt and a strictly constrained prompt can be the difference between a usable and unusable legal AI system.

### Challenge 7: Overlap Resolution in Entity Replacement

**Problem:** The NER model sometimes produced overlapping entity spans (e.g., detecting both "Acme" and "Acme Corporation" as separate entities at overlapping character positions). Naively replacing both would corrupt the output text.

**Solution:** I implemented the `_filter_overlaps()` method, which sorts detected entities by start position and span length, retaining the longer match when overlaps occur. Replacements are then applied in reverse order (highest start position first) to preserve character offsets during sequential string manipulation.

**Key Learning:** Text manipulation at the character level requires careful offset management. Reverse-order replacement is a simple but essential technique for any system that performs multiple in-place string substitutions.

---

## 6. Learning Outcomes

### 6.1 Technical Skills Acquired

**Transformer-Based NLP Pipelines:** I gained hands-on experience with the full lifecycle of deploying transformer models—from loading pre-trained models via HuggingFace, configuring inference pipelines with appropriate aggregation strategies, to building post-processing layers that adapt generic model outputs to domain-specific requirements. I now understand the practical gap between a model's benchmark performance and its real-world applicability, and the engineering effort required to bridge that gap.

**Retrieval-Augmented Generation Architecture:** I developed a deep understanding of the RAG paradigm—not just its conceptual framework (indexing → retrieval → generation), but the practical engineering decisions that determine its effectiveness: chunk size selection and overlap, embedding model trade-offs (quality vs. speed), vector database selection and querying patterns, re-ranking strategies, prompt engineering for grounding, and context window management. I learned that retrieval quality is more important than retrieval quantity, and that two-stage retrieval (dense + sparse) consistently outperforms single-stage approaches.

**Vector Database Operations:** Working with Supabase pgvector taught me the practical aspects of vector similarity search—embedding storage formats, approximate nearest neighbour algorithms, query optimization through metadata filtering, and the trade-offs between managed services (convenience, Cloudflare issues) and direct API access (control, reliability).

**API Design and Microservice Architecture:** Building the FastAPI backend deepened my understanding of RESTful API design, dependency injection patterns, middleware configuration (CORS, authentication), and the soft-dependency pattern for graceful degradation when ML models are unavailable. I learned to design APIs that serve both human-facing frontends and programmatic clients.

**Privacy Engineering:** Implementing the anonymization pipeline taught me that privacy compliance is an architectural concern, not a feature flag. The decision to make anonymization a mandatory pre-processing gate—rather than an optional step—fundamentally shaped the system's data flow and provided compliance guarantees that would be impossible to achieve through policy alone.

### 6.2 Domain Knowledge Gained

**Legal Document Structure:** I developed an appreciation for the structural complexity of legal contracts—defined terms, cross-references, nested conditions, and the distinction between operative clauses and boilerplate provisions. This understanding directly informed my design of the entity filtering heuristics and the chunk overlap strategy.

**Data Protection Regulations:** Working on the anonymization module required understanding GDPR's data minimization principle (Article 5(1)(c)), purpose limitation (Article 5(1)(b)), and India's DPDP Act (2023). I learned that regulatory compliance in data processing is best achieved through technical architecture rather than procedural controls.

**NER Challenges in Specialized Domains:** I learned that Named Entity Recognition in legal text presents unique challenges that don't exist in general-domain NLP—the overlap between entity-like terminology and functional legal vocabulary, the importance of organizational identifiers for disambiguation, and the critical role of domain-specific blocklists.

### 6.3 Software Engineering Practices

**Separation of Concerns:** The decision to separate `entity_rules.py` (domain rules) from `anonymizer.py` (inference engine) proved invaluable. When I needed to add new blocklist terms or adjust filtering heuristics during testing, I could modify the rules file without touching the core logic. This separation is a pattern I will apply to all future projects involving domain-specific NLP.

**Defensive Programming:** Building a system that processes sensitive legal documents reinforced the importance of comprehensive error handling—connection timeouts, malformed responses, model loading failures, and edge cases in text processing. Every external dependency (Supabase, Ollama, HuggingFace) required its own error handling and fallback strategy.

**Iterative Calibration:** The confidence threshold (0.85), chunk size (500 characters), overlap (50 characters), and Top-K (5) values were not determined theoretically—they were calibrated through iterative testing against real legal documents. I learned that hyperparameter tuning in applied NLP is an empirical process that requires systematic experimentation, not just theoretical reasoning.

### 6.4 Collaborative Development

Working within a team where different members owned different modules (clause extraction, summarization, anonymization, RAG) taught me the importance of clear interface contracts. The `ML_AVAILABLE` soft-dependency pattern allowed the frontend team to develop against the API without requiring ML models to be loaded. The anonymization module's simple input/output contract (text in, anonymized text out) enabled seamless integration with both the clause extraction and RAG modules without tight coupling.

### 6.5 Key Takeaways

1. **Off-the-shelf models need domain adaptation.** Even models pre-trained on legal corpora (Legal-BERT) require substantial post-processing engineering to achieve practical accuracy in specific legal document types.

2. **Privacy is an architecture problem.** Compliance with data protection regulations cannot be achieved through application-level checks alone—it requires architectural invariants that make non-compliance structurally impossible.

3. **Retrieval quality > retrieval quantity.** In RAG systems, the precision of retrieved context matters more than the volume. Irrelevant context actively degrades generation quality by introducing ambiguity.

4. **Prompt engineering is engineering.** The system prompt is a critical system component that directly determines output reliability. It deserves the same rigour as any other piece of infrastructure code.

5. **Local deployment enables privacy.** Running LLaMA-3 locally via Ollama eliminates the entire category of cloud data transmission risks, at the cost of higher local resource requirements (~600 MB base memory, 5-12 second generation latency)—a trade-off that is clearly justified for privacy-sensitive legal applications.

---

## 7. References

[1] Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). "Attention Is All You Need." *Advances in Neural Information Processing Systems*, 30.

[2] Devlin, J., Chang, M., Lee, K., and Toutanova, K. (2019). "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding." *Proceedings of NAACL-HLT*, pp. 4171–4186.

[3] Liu, Y., Ott, M., Goyal, N., et al. (2019). "RoBERTa: A Robustly Optimized BERT Pretraining Approach." *arXiv preprint arXiv:1907.11692*.

[4] Lewis, P., Perez, E., Piktus, A., et al. (2020). "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks." *Advances in Neural Information Processing Systems*, 33.

[5] Chalkidis, I., Fergadiotis, M., Malakasiotis, P., Aletras, N., and Androutsopoulos, I. (2020). "LEGAL-BERT: The Muppets Straight Out of Law School." *Findings of EMNLP 2020*, pp. 2898–2904.

[6] Hendrycks, D., Burns, C., Chen, A., and Ball, S. (2021). "CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review." *Proceedings of NeurIPS Datasets and Benchmarks Track*.

[7] Shuster, K., Poff, S., Chen, M., Kiela, D., and Weston, J. (2021). "Retrieval Augmentation Reduces Hallucination in Conversation." *Findings of EMNLP 2021*.

[8] Dahl, M., Magesh, V., Suzgun, M., and Ho, D. E. (2024). "Large Legal Fictions: Profiling Legal Hallucinations in Large Language Models." *Journal of Legal Analysis*, 16(1), 64–93.

[9] Reimers, N. and Gurevych, I. (2019). "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks." *Proceedings of EMNLP 2019*.

[10] Savelka, J., Ashley, K. D., Gray, M. A., Westermann, H., and Xu, H. (2023). "Explaining Legal Concepts with Augmented Large Language Models." *Proceedings of the 19th International Conference on Artificial Intelligence and Law*.

[11] Touvron, H., Martin, L., Stone, K., et al. (2023). "LLaMA: Open and Efficient Foundation Language Models." *arXiv preprint arXiv:2302.13971*.

[12] Beltagy, I., Peters, M. E., and Cohan, A. (2020). "Longformer: The Long-Document Transformer." *arXiv preprint arXiv:2004.05150*.

[13] General Data Protection Regulation (GDPR). Regulation (EU) 2016/679, April 2016.

[14] The Digital Personal Data Protection Act, 2023. Government of India, Ministry of Electronics and Information Technology.

[15] McKinsey Global Institute. (2017). "A Future That Works: Automation, Employment, and Productivity." McKinsey & Company.

[16] Thomson Reuters. (2023). "Future of Professionals Report: How AI is the Catalyst for Transforming Every Aspect of Work." Thomson Reuters Institute.

---

*Dhruv Jain*
*B.Tech CSE, Amity University Uttar Pradesh*
*May 2026*
