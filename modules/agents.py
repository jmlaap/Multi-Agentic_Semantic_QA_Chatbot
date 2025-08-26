#modules/agents.py
import openai
import os
from dotenv import load_dotenv
from typing import List, Dict, Any, Optional
import numpy as np
from .embedder import Embedder
from .retriever import find_best_chunks
from .vectorstore import QdrantVectorStore
from datetime import datetime
from qdrant_client import QdrantClient

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

class BaseAgent:
    """Base class for all agents"""
    def __init__(self, name: str, model: str = "gpt-3.5-turbo"):
        self.name = name
        self.model = model
    
    def process(self, input_data: Any) -> Any:
        """Process input and return output - to be implemented by subclasses"""
        raise NotImplementedError

class ResearchAgent(BaseAgent):
    """Agent responsible for retrieving relevant context"""
    
    def __init__(self):
        super().__init__("Research Agent")
        self.embedder = Embedder()
        self.chunk_embeddings = None
        self.chunks = None
        self.vector_store = None
        self.conversations_store = None
        self.vector_size = 0
        self._qdrant_client: Optional[QdrantClient] = None
    
    def load_knowledge_base(self, context: str, persistent_location: Optional[str] = None):
        """Load and embed the knowledge base and initialize vector stores"""
        chunks = self.embedder.chunk_text(context)
        self.chunk_embeddings = self.embedder.embed_chunks(chunks)
        self.chunks = chunks
        self.vector_size = len(self.chunk_embeddings[0]) if self.chunk_embeddings else 0
        # Initialize a single embedded client for the process
        location = persistent_location or ":memory:"
        if location != ":memory:":
            os.makedirs(location, exist_ok=True)
        self._qdrant_client = QdrantClient(path=location)
        # Initialize document store (knowledge) using shared client
        self.vector_store = QdrantVectorStore(
            collection_name="knowledge_chunks",
            vector_size=self.vector_size,
            location=location,
            client=self._qdrant_client
        )
        if self.chunk_embeddings and self.vector_store.count() == 0:
            self.vector_store.upsert_texts(self.chunks, self.chunk_embeddings)
        # Initialize conversations store using the same client
        self.conversations_store = QdrantVectorStore(
            collection_name="conversations",
            vector_size=self.vector_size,
            location=location,
            client=self._qdrant_client
        )
        # Always clear conversations on restart
        try:
            self.conversations_store.clear()
        except Exception:
            pass
    
    def retrieve_conversation_snippets(self, query_embedding: List[float], session_id: Optional[str], top_k: int = 3) -> List[str]:
        if not (self.conversations_store and session_id):
            return []
        try:
            return self.conversations_store.query_by_vector(query_embedding, top_k=top_k, session_id=session_id)
        except Exception:
            return []
    
    def process(self, query: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Retrieve relevant context for the query, including prior conversation turns if session_id provided"""
        query_embedding = self.embedder.embed_query(query)
        # Conversations first (if any), then documents
        prior_turns = self.retrieve_conversation_snippets(query_embedding, session_id, top_k=3)
        doc_chunks = []
        if self.vector_store and query_embedding:
            try:
                doc_chunks = self.vector_store.query_by_vector(query_embedding, top_k=5)
            except Exception:
                doc_chunks = find_best_chunks(query_embedding, self.chunk_embeddings, self.chunks, top_n=5)
        else:
            doc_chunks = find_best_chunks(query_embedding, self.chunk_embeddings, self.chunks, top_n=5)
        relevant_chunks = prior_turns + doc_chunks
        
        return {
            "query": query,
            "relevant_context": relevant_chunks,
            "num_chunks": len(relevant_chunks),
            "session_id": session_id or ""
        }

class AnalysisAgent(BaseAgent):
    """Agent responsible for analyzing and extracting insights from context"""
    
    def __init__(self):
        super().__init__("Analysis Agent")
    
    def process(self, research_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze the retrieved context and extract key insights"""
        context = "\n\n".join(research_data["relevant_context"])
        query = research_data["query"]
        
        analysis_prompt = f"""
        Analyze the following context and extract key insights relevant to the question.
        
        Question: {query}
        
        Context:
        {context}
        
        Please provide:
        1. Key facts and information
        2. Potential contradictions or uncertainties
        3. Missing information that might be needed
        4. Confidence level in the available information
        
        Analysis:
        """
        
        response = openai.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": analysis_prompt}],
        )
        
        analysis = response.choices[0].message.content
        
        return {
            **research_data,
            "analysis": analysis,
            "analysis_agent": self.name
        }

class SynthesisAgent(BaseAgent):
    """Agent responsible for synthesizing information into a coherent answer"""
    
    def __init__(self):
        super().__init__("Synthesis Agent")
    
    def process(self, analysis_data: Dict[str, Any]) -> Dict[str, Any]:
        """Synthesize the analysis into a final answer"""
        query = analysis_data["query"]
        context = "\n\n".join(analysis_data["relevant_context"])
        analysis = analysis_data["analysis"]
        
        synthesis_prompt = f"""
        Based on the analysis provided, synthesize a comprehensive answer to the question.
        
        Question: {query}
        
        Context:
        {context}
        
        Analysis:
        {analysis}
        
        Please provide a well-structured answer that:
        1. Directly addresses the question
        2. Incorporates relevant context
        3. Acknowledges any uncertainties
        4. Is clear and concise
        
        Answer:
        """
        
        response = openai.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": synthesis_prompt}],
        )
        
        answer = response.choices[0].message.content
        
        return {
            **analysis_data,
            "final_answer": answer,
            "synthesis_agent": self.name
        }

class ValidationAgent(BaseAgent):
    """Agent responsible for validating the final answer"""
    
    def __init__(self):
        super().__init__("Validation Agent")
    
    def process(self, synthesis_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate the synthesized answer for accuracy and completeness"""
        query = synthesis_data["query"]
        answer = synthesis_data["final_answer"]
        context = "\n\n".join(synthesis_data["relevant_context"])
        
        validation_prompt = f"""
        Validate the following answer for the given question.
        
        Question: {query}
        
        Answer: {answer}
        
        Context used:
        {context}
        
        Please evaluate:
        1. Factual accuracy (does the answer align with the context?)
        2. Completeness (does it fully address the question?)
        3. Clarity (is the answer clear and well-structured?)
        4. Confidence level (how confident are you in this answer?)
        5. Any potential issues or improvements
        
        Validation:
        """
        
        response = openai.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": validation_prompt}],
        )
        
        validation = response.choices[0].message.content
        
        return {
            **synthesis_data,
            "validation": validation,
            "validation_agent": self.name
        }

class CoordinatorAgent(BaseAgent):
    """Main coordinator that manages the workflow of other agents"""
    
    def __init__(self):
        super().__init__("Coordinator Agent")
        self.research_agent = ResearchAgent()
        self.analysis_agent = AnalysisAgent()
        self.synthesis_agent = SynthesisAgent()
        self.validation_agent = ValidationAgent()
        self.persistent_location = None
    
    def setup_knowledge_base(self, context: str, persistent_location: Optional[str] = None):
        """Setup the knowledge base for the research agent"""
        self.persistent_location = persistent_location
        self.research_agent.load_knowledge_base(context, persistent_location=persistent_location)
    
    def process(self, query: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """Coordinate the multi-agent workflow"""
        print(f"🤖 {self.name}: Starting multi-agent workflow for query: '{query}'")
        
        # Step 1: Research
        print(f"🔍 {self.research_agent.name}: Retrieving relevant context...")
        research_result = self.research_agent.process(query, session_id=session_id)
        print(f"   Found {research_result['num_chunks']} relevant chunks")
        
        # Step 2: Analysis
        print(f"🧠 {self.analysis_agent.name}: Analyzing context...")
        analysis_result = self.analysis_agent.process(research_result)
        
        # Step 3: Synthesis
        print(f"📝 {self.synthesis_agent.name}: Synthesizing answer...")
        synthesis_result = self.synthesis_agent.process(analysis_result)
        
        # Step 4: Validation
        print(f"✅ {self.validation_agent.name}: Validating answer...")
        final_result = self.validation_agent.process(synthesis_result)
        
        # Store this turn in conversations store if available
        try:
            if self.research_agent.conversations_store and self.research_agent.vector_size:
                turn_text = f"Q: {query}\nA: {final_result['final_answer']}"
                turn_vec = self.research_agent.embedder.embed_chunks([turn_text])
                payloads = [{
                    "session_id": session_id or "",
                    "type": "turn",
                    "timestamp": datetime.utcnow().isoformat()
                }]
                self.research_agent.conversations_store.upsert_texts([turn_text], turn_vec, payloads=payloads)
        except Exception:
            pass
        
        print(f"🎉 {self.name}: Multi-agent workflow completed!")
        
        return final_result 