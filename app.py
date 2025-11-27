from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.huggingface import HuggingFaceLLM
from utils import load_documents, create_index
import torch

def main():
    try:
        # Step 1: Load data
        documents = load_documents("data")

        # Step 2: Embedding model (MiniLM)
        embed_model = HuggingFaceEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")

        # Step 3: Load local LLM (small model for CPU)
        print("🧠 Loading local model...")
        model_name = "gpt2"

        llm = HuggingFaceLLM(model_name=model_name, device_map="cpu", generate_kwargs={"max_new_tokens": 100, "temperature": 0.7})

        # Step 4: Build the index
        index = create_index(documents, embed_model=embed_model)

        # Step 5: Create query engine
        print("💬 Creating query engine...")
        query_engine = index.as_query_engine(llm=llm)

        # Step 6: Interactive query loop
        print("-----------------------------------")
        print("Offline Knowledge Chatbot is ready!")
        print("Type 'exit' to quit.")
        while True:
            query = input("🧍 You: ").strip()
            if query.lower() == 'exit':
                print("Goodbye!")
                break
            if not query:
                continue
            try:
                response = query_engine.query(query)
                print(f"🤖 Bot: {response}")
            except Exception as e:
                print(f"Error processing query: {e}")

    except Exception as e:
        print(f"Error initializing chatbot: {e}")

if __name__ == "__main__":
    main()
