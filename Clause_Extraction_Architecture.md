# Chapter: Two-Headed Extractive QA Architecture for Legal Clause Extraction

## 1. Introduction
The review and analysis of legal contracts is a labor-intensive, error-prone, and highly specialized task. Contracts often span hundreds of pages, filled with dense boilerplate language and highly nuanced legal phrasing. In the LexAI system, the automated extraction of key legal clauses is powered by a state-of-the-art Natural Language Processing (NLP) architecture. Specifically, the system utilizes an Extractive Question Answering (QA) framework built upon the RoBERTa architecture, fine-tuned on the Contract Understanding Atticus Dataset (CUAD).

Unlike Generative AI models (such as GPT-4 or LLaMA) which autoregressively generate new text word-by-word, an Extractive QA model is designed to highlight and extract verbatim contiguous spans of text directly from the source document. This ensures zero "hallucination," a critical requirement in the legal domain where altering a single word can change the entire legal meaning of a contract.

---

## 2. Theoretical Background: The RoBERTa Backbone

The underlying foundation of the extraction engine is **RoBERTa-base** (A Robustly Optimized BERT Pretraining Approach). Originally developed to improve upon Google’s BERT architecture, RoBERTa is a Bidirectional Transformer consisting of 12 layers, 12 attention heads, and a hidden dimension size of $d = 768$, totaling approximately 125 million parameters.

### Why RoBERTa over BERT?
RoBERTa introduces several critical optimizations that make it exceptionally well-suited for complex legal language:
1. **Dynamic Masking:** Unlike BERT, which masks tokens once during preprocessing, RoBERTa dynamically changes the masking pattern during training. This forces the model to learn more robust contextual representations.
2. **Removal of Next Sentence Prediction (NSP):** BERT was trained to predict if sentence B follows sentence A. RoBERTa drops this objective, allowing it to process full continuous sequences, which is vital for understanding run-on legal sentences.
3. **Larger Byte-Pair Encoding (BPE):** It utilizes a larger BPE vocabulary, allowing it to tokenize complex legal terminology more efficiently without breaking words into overly fragmented sub-words.

Given a tokenized input sequence of length $n$, the RoBERTa transformer outputs a high-dimensional contextual representation for every token:
$$H \in \mathbb{R}^{n \times d}$$
Where $H_i$ is the 768-dimensional contextual vector representing the $i$-th sub-word token. Because the transformer is bidirectional, $H_i$ is fully aware of the surrounding context (both preceding and succeeding words).

---

## 3. The 2-Headed Span Prediction Architecture

To convert the bidirectional language model into an Extractive QA engine, the original language modeling head is discarded and replaced with two parallel linear classification layers, commonly referred to as the "2 heads".

### 3.1 Mathematical Formulation
The two heads are defined by their weight matrices:
1. **Start Position Head:** Parameterized by weights $W_{start} \in \mathbb{R}^{d \times 1}$
2. **End Position Head:** Parameterized by weights $W_{end} \in \mathbb{R}^{d \times 1}$

For every token $i$ in the sequence, the model computes unnormalized logits indicating the likelihood of token $i$ being the precise start or end of the target clause:
$$S_i = H_i \cdot W_{start} \quad \text{and} \quad E_i = H_i \cdot W_{end}$$

A softmax function is then applied over the entire sequence length $n$ to convert these logits into true probability distributions:
$$P_{start}(i) = \frac{\exp(S_i)}{\sum_{k=0}^{n-1} \exp(S_k)} \quad \text{and} \quad P_{end}(j) = \frac{\exp(E_j)}{\sum_{k=0}^{n-1} \exp(E_k)}$$

### 3.2 Span Selection and Scoring
During inference, the model must identify the optimal contiguous text span $(i, j)$ such that the start index $i$ is less than or equal to the end index $j$, and the total length $(j - i)$ does not exceed a predefined maximum length (e.g., 512 tokens).
Assuming conditional independence between the start and end predictions given the input sequence, the joint probability score for a candidate span is:
$$\text{Score}(i, j) = P_{start}(i) \times P_{end}(j)$$
The model scans all valid pairs of $(i, j)$ and selects the span that maximizes this score.

### 3.3 Handling "NOT PRESENT" Clauses (The Null Span)
In any given contract, the vast majority of the 41 possible clause types will not exist. Therefore, the model must confidently predict when a clause is absent. Extractive QA architectures achieve this by utilizing the special `[CLS]` token (always located at index 0).

During training, if a clause is absent, the model is penalized unless it points both the Start and End heads to the `[CLS]` token. Consequently, during inference, the probability of the clause being completely absent is calculated as:
$$P_{\text{null}} = P_{start}(0) \times P_{end}(0)$$

In the LexAI pipeline, the algorithm compares the best valid text span score against $P_{\text{null}}$ and applies a strict confidence threshold (e.g., `Score > 0.50`) to determine if the clause is officially tagged as `PRESENT` or `NOT PRESENT` in the database.

---

## 4. Processing Pipeline and Sliding Window Mechanics

One of the most significant bottlenecks in applying Transformer models to legal tech is the strict sequence length limit. The core mechanism of RoBERTa—Self-Attention—has a time and memory complexity of $O(N^2)$, where $N$ is the sequence length. Consequently, the architecture is hard-capped at $N = 512$ sub-word tokens. 

Commercial legal contracts, however, frequently exceed 20,000 tokens. To circumvent this hard constraint without losing critical contextual information, the LexAI pipeline implements an advanced **Sliding Window Tokenization Strategy with Offset Mapping**.

### 4.1 The $O(N^2)$ Constraint and Window Chunking
Instead of truncating the document (which would destroy the vast majority of the contract), the raw text is dynamically split into an array of overlapping windows (chunks). 
For example, assuming a maximum window size of 512 tokens and a designated `doc_stride` (overlap) of 128 tokens, a 1,500-token document is chunked as follows:
* **Window 1:** Tokens `[0 : 512]`
* **Window 2:** Tokens `[384 : 896]` *(overlaps with Window 1 by 128 tokens)*
* **Window 3:** Tokens `[768 : 1280]` *(overlaps with Window 2 by 128 tokens)*
* **Window 4:** Tokens `[1152 : 1500]`

### 4.2 The Rationale for Overlapping Strides
The overlap (stride) is structurally critical for Extractive QA. If a critical clause (e.g., *Liquidated Damages*) spans from token index 500 to 530, splitting the document exactly at 512 with zero overlap would artificially slice the clause in half. The model would fail to recognize the fragmented text in either Window 1 or Window 2. The 128-token overlap ensures that no matter where a clause is located in the original document, it will be fully encapsulated within the boundaries of at least one sliding window.

### 4.3 Query Contextualization via Special Tokens
For every single generated window, the specific clause prompt (e.g., *"Highlight the parts of this contract related to Liquidated Damages..."*) must be prepended. The tokenizer uses special sequence separator tokens to differentiate the prompt from the contract chunk:
`[CLS] <Prompt Tokens> [SEP] <Chunk Tokens> [SEP]`
This exact structure is fed into the RoBERTa model independently for every window.

### 4.4 Offset Mapping and Re-alignment
When the model predicts a span, it returns the *token indices* relative to that specific window (e.g., tokens `[45 : 80]` in Window 2). However, LexAI must display the actual string characters to the end-user. 
To solve this, the pipeline utilizes **Offset Mapping**—an array that maps every sub-word token back to its original `(start_char, end_char)` integer indices in the raw, un-chunked document string. 

### 4.5 Global Aggregation and Maxima Selection
Because the model runs a forward pass on every window independently, it generates candidate spans $(i, j)$ and associated Confidence Scores for *each* window. 
The pipeline collects all predictions across all windows and performs global aggregation:
1. It discards spans that point to the prompt instead of the document context.
2. It discards spans that artificially cross the edge boundaries of a window.
3. It compares the valid candidate scores against the Null Span probability ($P_{\text{null}}$).
4. Finally, it selects the single global maximum span across all windows as the definitive extracted clause.

---

## 5. Training Methodology: The CUAD Dataset

The LexAI extraction model (`Rakib/roberta-base-on-cuad`) achieves its high domain-specific accuracy through rigorous fine-tuning on the **Contract Understanding Atticus Dataset (CUAD)**.

### 5.1 Dataset Topology
The CUAD dataset was developed by legal experts and AI researchers to serve as the gold standard for automated contract review.
* **Corpus Source:** 510 commercial contracts scraped from the SEC's EDGAR database.
* **Annotation Scale:** Over 13,000 expert annotations, created and peer-reviewed by highly trained law students and legal professionals.
* **Ontology:** The dataset classifies text into 41 distinct legal categories, including *Anti-Assignment, Audit Rights, Change of Control, Governing Law, Liquidated Damages*, and *Non-Compete*.

### 5.2 The Fine-Tuning Objective
During the fine-tuning phase, the model's weights ($W_{start}$, $W_{end}$, and the ~125M RoBERTa parameters) are optimized using **Cross-Entropy Loss**. Let the human-annotated ground truth span be $(y_{start}, y_{end})$. The joint loss function minimized via backpropagation is the negative log-likelihood of the correct tokens:

$$\mathcal{L} = -\frac{1}{N} \sum_{k=1}^{N} \left( \log P_{start}^{(k)}(y_{start}^{(k)}) + \log P_{end}^{(k)}(y_{end}^{(k)}) \right)$$

Because the dataset is heavily imbalanced (most clauses are absent in any single contract), the model is heavily exposed to negative examples ($y_{start} = 0, y_{end} = 0$). This forces the model to learn a strong bias toward predicting the `[CLS]` token unless the attention heads heavily activate upon recognizing specific legal triggers. 

### 5.3 Evaluation Metrics
Due to the extreme class imbalance, standard accuracy or F1-scores are misleading metrics for CUAD models. Instead, the model is evaluated using the **Area Under the Precision-Recall Curve (AUPR)**. The 2-headed RoBERTa architecture achieves a robust AUPR by effectively minimizing False Positives—only highlighting text when the dot product of the contextual embeddings $H_i$ and the classification heads significantly exceeds the baseline probability of the null token.

---

## 6. Integration into LexAI
Within the LexAI backend (`clause_extraction.py`), the model is initialized into a dedicated `pipeline("question-answering")` object. To prevent blocking the main FastAPI server, the extraction process is dispatched to an asynchronous background thread (`threading.Thread`) immediately after a document is uploaded. 

As the model iterates over the 41 clause types, it executes the sliding window inference, applies post-processing heuristics to clean up token artifacts (e.g., removing stray `[SEP]` or padding tokens), and systematically writes the results to the MySQL database. This ensures that the user interface remains highly responsive while the computationally heavy 2-headed extraction engine processes the contract in the background.
