#modules/embedder.py
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OpenAIEmbeddings
from dotenv import load_dotenv

# Ensure environment variables like OPENAI_API_KEY are loaded
load_dotenv()

class Embedder:
    def __init__(self):
        self.model = OpenAIEmbeddings(model="text-embedding-3-small")
    
    def chunk_text(self, text, chunk_size=300, chunk_overlap=50):
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        return text_splitter.split_text(text)
    
    def embed_chunks(self, chunks):
        return self.model.embed_documents(chunks)
    
    def embed_query(self, query):
        return self.model.embed_query(query)
    