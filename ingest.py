from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# Sample text
text = """
RAG (Retrieval-Augmented Generation) is a method where LLMs retrieve 
relevant context from vector stores like FAISS to produce accurate answers.
"""

# Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
docs = splitter.split_text(text)

# Create embeddings
emb = OpenAIEmbeddings(api_key="<Key>")

# Build FAISS store
faiss_store = FAISS.from_texts(docs, emb)

# Save FAISS index
faiss_store.save_local("faiss_index")

print("FAISS index created and saved.")
