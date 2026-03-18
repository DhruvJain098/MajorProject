```mermaid
graph TD
    %% Styling
    classDef frontend fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef backend fill:#fff3e0,stroke:#f57c00,stroke-width:2px;
    classDef model fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;
    classDef database fill:#fce4ec,stroke:#c2185b,stroke-width:2px,shape:cylinder;

    %% Nodes
    User([User Uploads & Queries])
    UI[Frontend Interface<br>HTML/JS/CSS]:::frontend
    
    subgraph "Backend System (FastAPI)"
        API[API Router]:::backend
        Auth[Auth Module<br>JWT/bcrypt]:::backend
        Ingest[Document Ingestion<br>Parsers]:::backend
        Anon[Anonymizer<br>Legal-BERT]:::backend
    end

    subgraph "Model & AI Layer"
        Extract[Clause Extraction<br>RoBERTa]:::model
        Chunk[Chunking & Embedding<br>SentenceTransformer]:::model
        Retrieve[TF-IDF Re-Ranking]:::model
        LLM[Ollama Generation<br>LLaMA-3]:::model
    end

    subgraph "Databases"
        DB_SQL[(MySQL Database)]:::database
        DB_Vector[(Supabase pgvector)]:::database
    end

    %% Connections
    User -->|Upload/Ask| UI
    UI <-->|API Calls| API
    
    API <--> Auth
    API <--> DB_SQL
    API --> Ingest
    
    Ingest --> Anon
    Anon --> Extract
    Anon --> Chunk
    
    Extract -.->|Extracted Clauses| UI
    
    Chunk --> DB_Vector
    DB_Vector <--> Retrieve
    Retrieve --> LLM
    
    LLM -.->|Generated Answers| UI
```
