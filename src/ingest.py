import os
from dotenv import load_dotenv
from pinecone import Pinecone
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.embeddings.bedrock import BedrockEmbedding
from botocore.config import Config
from llama_index.core import Settings
from llama_index.llms.bedrock import Bedrock
import time
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import set_global_handler

load_dotenv()
set_global_handler("langfuse")

# 0. THE GHOST BLOCK (Stops OpenAI default errors)
os.environ["OPENAI_API_KEY"] = "sk-placeholder"

# 1. Setup Bedrock Models
retry_config = Config(
    retries={"max_attempts": 10, "mode": "standard"}
)

# Initialize LLM so Settings.llm isn't empty
llm = Bedrock(
    model="global.anthropic.claude-sonnet-4-6", 
    region_name="us-east-1",
    context_size=200000  # Claude 3.5/4.6 Sonnet has a 200k context window
)

embed_model = BedrockEmbedding(
    model_name="amazon.titan-embed-text-v2:0",
    region_name="us-east-1",
    context_size=8192,
    vector_dimension=1024,
    botocore_config=retry_config
)

# 2. Set Global Settings
Settings.llm = llm
Settings.embed_model = embed_model
Settings.chunk_size = 512
Settings.chunk_overlap = 50
Settings.transformations = [
    SentenceSplitter(chunk_size=512, chunk_overlap=50)
]       

# 3. Setup Pinecone (Check your spelling: simba vs simab!)
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
pinecone_index = pc.Index("simba-on-cloud") 

# 4. Load & Ingest
print("📂 Loading Science PDFs...")
documents = SimpleDirectoryReader("./data").load_data()

vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# 5. The "Controlled" Ingest
print("🧠 Converting text to vectors with Throttling...")

# Initialize the index empty first
index = VectorStoreIndex.from_documents(
    [], 
    storage_context=storage_context,
)

# Manually loop through docs to control the pace
for doc in documents:
    print(f"🧬 Processing: {doc.metadata.get('file_name')}")
    try:
        index.insert(doc)
        print(f"✅ Finished {doc.metadata.get('file_name')}")
        time.sleep(2) # Give AWS Bedrock 2 seconds to "reset" its quota bucket
    except Exception as e:
        print(f"❌ Failed on {doc.metadata.get('file_name')}: {e}")
        

print("✅ SUCCESS: SIMBA's Knowledge Base is updated!")