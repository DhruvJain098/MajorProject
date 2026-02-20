"""Test Supabase insert — detailed error output."""
import os, traceback
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))
from supabase import create_client

sb = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))

print("=== Test: Insert a simple row ===")
row = {
    "document_name": "__test__",
    "chunk_index": 0,
    "chunk_text": "hello world test chunk",
}
try:
    result = sb.table("rag_chunks").insert(row).execute()
    print(f"SUCCESS: {result.data}")
    # cleanup
    sb.table("rag_chunks").delete().eq("document_name", "__test__").execute()
except Exception as e:
    print(f"ERROR TYPE: {type(e).__name__}")
    print(f"ERROR: {e}")
    traceback.print_exc()

print("\n=== Test: Select all rows ===")
try:
    result = sb.table("rag_chunks").select("*").limit(3).execute()
    print(f"Rows: {len(result.data)}")
    if result.data:
        print(f"Columns: {list(result.data[0].keys())}")
        for r in result.data:
            print(f"  {r}")
    else:
        print("Table is empty")
except Exception as e:
    print(f"SELECT ERROR: {e}")
