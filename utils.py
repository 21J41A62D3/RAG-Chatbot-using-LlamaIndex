# utils.py
from llama_index.core import SimpleDirectoryReader
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import VectorStoreIndex

# Function to load all text and pdf files from the /data folder
def load_documents(data_path):
    print("📂 Loading documents from:", data_path)
    documents = SimpleDirectoryReader(data_path).load_data()
    return documents

# Function to create index
def create_index(documents, embed_model=None):
    index = VectorStoreIndex.from_documents(documents, embed_model=embed_model)
    return index

