import graphviz
import os

os.environ["PATH"] += os.pathsep + r"C:\Program Files\Graphviz\bin"  # Assuming Graphviz might be here, if not it will fail and we'll see.

dot = graphviz.Digraph(comment='LexAI Architecture', format='png')
dot.attr(rankdir='TB', size='10,10', fontname='Helvetica', splines='ortho')

# Styles
dot.attr('node', shape='box', style='rounded,filled', fillcolor='lightblue', fontname='Helvetica')

# Frontend
with dot.subgraph(name='cluster_frontend') as c:
    c.attr(style='filled', color='lightgrey', label='Frontend Application')
    c.node('UI', 'Frontend Interface\n(HTML/JS/CSS)', fillcolor='lightyellow')
    c.node('User', 'User Uploads & Queries', fillcolor='white', shape='ellipse')
    c.edge('User', 'UI')

# Backend
with dot.subgraph(name='cluster_backend') as c:
    c.attr(style='dashed', color='gray', label='Backend Process Area\nFastAPI Server')
    c.node('API', 'FastAPI Handlers')
    c.node('Auth', 'Auth (JWT/bcrypt)')
    c.node('Ingest', 'Document Ingestion\n(pdfplumber / python-docx)')
    c.node('Anon', 'Anonymizer\n(Legal-BERT NER)')
    c.edge('API', 'Auth')
    c.edge('API', 'Ingest')
    c.edge('Ingest', 'Anon')

# Model Layer
with dot.subgraph(name='cluster_ai') as c:
    c.attr(style='dashed', color='gray', label='Model & AI Layer')
    c.node('Extract', 'Clause Extraction\n(RoBERTa CUAD)', fillcolor='lightgreen')
    c.node('Chunk', 'Chunking & Embedding\n(SentenceTransformer)', fillcolor='lightgreen')
    c.node('Retrieve', 'TF-IDF Re-ranking')
    c.node('LLM', 'Ollama\n(LLaMA-3 / Mistral-7B)', fillcolor='lightgreen')
    
    c.edge('Chunk', 'DB_Vector', style='dashed')
    c.edge('DB_Vector', 'Retrieve', style='dashed')
    c.edge('Retrieve', 'LLM')

# Databases
dot.attr('node', shape='cylinder', fillcolor='orange')
dot.node('DB_MySQL', 'MySQL Database')
dot.node('DB_Vector', 'Supabase\n(pgvector)')

# Connections
dot.edge('UI', 'API', xlabel='API Calls')
dot.edge('API', 'DB_MySQL', dir='both')
dot.edge('Anon', 'Extract')
dot.edge('Anon', 'Chunk')
dot.edge('Extract', 'UI', xlabel='Extracted Clauses', style='dotted', color='blue')
dot.edge('LLM', 'UI', xlabel='Generated Answers', style='dotted', color='blue')

dot.render('architecture_diagram', directory=r'C:\Users\Admin\Desktop\MajorProject\assets', cleanup=True)
print("Diagram generated at C:\\Users\\Admin\\Desktop\\MajorProject\\assets\\architecture_diagram.png")
