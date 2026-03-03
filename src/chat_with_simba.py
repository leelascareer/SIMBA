import os
from dotenv import load_dotenv
from pinecone import Pinecone
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.pinecone import PineconeVectorStore
from llama_index.embeddings.bedrock import BedrockEmbedding
from llama_index.llms.bedrock import Bedrock
from llama_index.core import Settings
from llama_index.core import PromptTemplate
from llama_index.core import set_global_handler
from llama_index.core import global_handler


load_dotenv()
LANGFUSE_PUBLIC_KEY= os.getenv("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY=os.getenv("LANGFUSE_SECRET_KEY")
LANGFUSE_HOST=os.getenv("LANGFUSE_BASE_URL")

set_global_handler("langfuse")


# 1. Setup the "Brain" (Claude 3.5 Sonnet / 4.6)
llm = Bedrock(
    model="global.anthropic.claude-sonnet-4-6", 
    region_name="us-east-1",
    context_size=8192
)

# 2. Setup the "Searcher" (Titan V2)
embed_model = BedrockEmbedding(
    model_name="amazon.titan-embed-text-v2:0",
    region_name="us-east-1",
    context_size=8192
)

Settings.llm = llm
Settings.embed_model = embed_model
# 3. Connect to Pinecone
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
pinecone_index = pc.Index("simba-on-cloud")
vector_store = PineconeVectorStore(pinecone_index=pinecone_index)

# 4. Link everything
index = VectorStoreIndex.from_vector_store(
    vector_store, 
    embed_model=embed_model
)

# 5. Define the "SIMBA Persona"
text_qa_template_str = (
    "Context information is below.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Given the context information and not prior knowledge, "
    "answer the query as an expert Science Teacher for Class 10/12. "
    "Be precise, professional, and encouraging. Use bullet points for complex steps. "
    "If the answer is not in the context, politely explain that it's not in the notes "
    "but provide a brief general scientific explanation.\n"
    "Query: {query_str}\n"
    "Answer: "
)

text_qa_template = PromptTemplate(text_qa_template_str)

# 6. Apply it to your Query Engine
query_engine = index.as_query_engine(
    text_qa_template=text_qa_template,
    streaming=True,
    similarity_top_k=3 # Look at the best 3 snippets from your PDFs
)

#query_engine = index.as_query_engine(llm=llm)
#query_engine = index.as_query_engine(similarity_top_k=3, streaming=True)

print("\n🦁 SIMBA: Hello! I've indexed your Grade 10 materials.")
print("(Type 'exit' or 'quit' to stop the session)\n")

# 🔄 The Continuous Chat Loop
while True:
    user_query = input("🎓 Ask SIMBA a question: ")
    
    if user_query.lower() in ['exit', 'quit']:
        print("🦁 SIMBA: Goodbye! Keep learning.")
        break
        
    if not user_query.strip():
        continue

    print("\n🔍 SIMBA is searching the vault...")
    response = query_engine.query(user_query)
    print(f"\n🦁 SIMBA says: {response}\n")
    print("-" * 30)

    # Print the sources to see if Heredity.pdf is even there
    for node in response.source_nodes:
        print(f"Source: {node.metadata.get('file_name')} | Score: {node.score:.4f}")

global_handler.flush()