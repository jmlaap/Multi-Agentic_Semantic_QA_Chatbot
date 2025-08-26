# test_with_deepeval.py
from modules.retriever import find_best_chunks
from modules.embedder import Embedder
from modules.gpt_answer import get_answer_with_context
from modules.vectorstore import QdrantVectorStore
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric, ContextualPrecisionMetric, ContextualRecallMetric
from deepeval.test_case import LLMTestCase
import json

# 1. Define test cases here
# Each test case should have a 'query' and an 'expected_answer'
test_cases = [
    {
        "query": "What is the primary sense sharks use to detect prey?",
        "expected_answer": "Sharks primarily use electroreception through their ampullae of Lorenzini to detect prey."
    },
    {
        "query": "How do sharks demonstrate observational learning?",
        "expected_answer": "Juvenile lemon sharks can use observational learning in their investigation of novel objects in their environment."
    },
    {
        "query": "What is the function of the ampullae of Lorenzini in sharks?",
        "expected_answer": "The ampullae of Lorenzini allow sharks to sense electric fields in the water, helping them locate prey."
    },
    {
        "query": "Why are sharks important to marine ecosystems?",
        "expected_answer": "Sharks are apex predators that help maintain the balance of marine ecosystems by controlling the population of other species."
    },
    {
        "query": "What are the main threats to shark populations?",
        "expected_answer": "The main threats to sharks include overfishing, shark finning, habitat alteration, pollution, and coastal development."
    },
    {
        "query": "How do sharks breathe while sleeping?",
        "expected_answer": "Sharks that can breathe while not swimming use their spiracles to force water over their gills. Species that need to swim continuously go through sleep swimming, where the shark is essentially unconscious but continues swimming."
    },
    {
        "query": "What is the difference between filter-feeding and carnivorous sharks?",
        "expected_answer": "Filter-feeding sharks like whale sharks and basking sharks feed on plankton using specialized gill rakers, while carnivorous sharks hunt and eat other animals. Filter feeders have small teeth since they don't need them for feeding."
    },
    {
        "query": "How do sharks' teeth work?",
        "expected_answer": "Shark teeth are embedded in the gums and are constantly replaced throughout life. Multiple rows of replacement teeth grow in a groove and move forward like a conveyor belt. Tooth shape depends on diet - crushing teeth for mollusks, needle-like for fish, and serrated for larger prey."
    },
    {
        "query": "What conservation measures exist for sharks?",
        "expected_answer": "Conservation measures include shark sanctuaries, fishing bans, CITES protection for endangered species, shark finning prohibitions, and protected species designations in various countries."
    },
    {
        "query": "How do sharks maintain buoyancy?",
        "expected_answer": "Sharks rely on a large liver filled with oil containing squalene and their cartilage, which is about half the normal density of bone. They also use dynamic lift while swimming to maintain depth."
    }
]

# 2. Initialize the simpler pipeline
context = open("context.txt").read()
embedder = Embedder()
chunks = embedder.chunk_text(context)
chunk_embeddings = embedder.embed_chunks(chunks)

# Initialize Qdrant and upsert chunks
vector_size = len(chunk_embeddings[0]) if chunk_embeddings else 0
qdrant = QdrantVectorStore(collection_name="knowledge_chunks", vector_size=vector_size)
if chunk_embeddings:
    qdrant.upsert_texts(chunks, chunk_embeddings)

# 3. Initialize DeepEval metrics
faithfulness = FaithfulnessMetric()
relevancy = AnswerRelevancyMetric()
precision_metric = ContextualPrecisionMetric()
recall_metric = ContextualRecallMetric()

# 4. Run tests and collect results
results = []
for i, case in enumerate(test_cases):
    print(f"\n=== Test Case {i+1} ===")
    print(f"Query: {case['query']}")
    print(f"Expected: {case['expected_answer']}")
    
    # Get relevant context (prefer Qdrant)
    query_embedding = embedder.embed_query(case['query'])
    try:
        relevant_chunks = qdrant.query_by_vector(query_embedding, top_k=3)
    except Exception:
        relevant_chunks = find_best_chunks(query_embedding, chunk_embeddings, chunks, top_n=3)
    
    # Generate answer
    prediction = get_answer_with_context(case['query'], relevant_chunks)
    print(f"Prediction: {prediction}")

    # Create LLMTestCase for DeepEval
    test_case = LLMTestCase(
        input=case["query"],
        actual_output=prediction,
        expected_output=case["expected_answer"],
        retrieval_context=relevant_chunks
    )

    f_score = faithfulness.measure(test_case)
    r_score = relevancy.measure(test_case)
    p_score = precision_metric.measure(test_case)
    rc_score = recall_metric.measure(test_case)
    print(f"Faithfulness: {f_score:.2f}")
    print(f"Relevancy: {r_score:.2f}")
    print(f"Contextual Precision: {p_score:.2f}")
    print(f"Contextual Recall: {rc_score:.2f}")
    results.append({
        "query": case["query"],
        "expected": case["expected_answer"],
        "prediction": prediction,
        "faithfulness": f_score,
        "relevancy": r_score,
        "contextual_precision": p_score,
        "contextual_recall": rc_score
    })

# 5. Print summary
if results:
    avg_faithfulness = sum(r["faithfulness"] for r in results) / len(results)
    avg_relevancy = sum(r["relevancy"] for r in results) / len(results)
    avg_precision = sum(r["contextual_precision"] for r in results) / len(results)
    avg_recall = sum(r["contextual_recall"] for r in results) / len(results)
    print("\n=== SUMMARY ===")
    print(f"Average Faithfulness: {avg_faithfulness:.2f}")
    print(f"Average Relevancy: {avg_relevancy:.2f}")
    print(f"Average Contextual Precision: {avg_precision:.2f}")
    print(f"Average Contextual Recall: {avg_recall:.2f}")

# 6. Save results to a file
with open("deepeval_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n=== DETAILED RESULTS ===")
for i, result in enumerate(results):
    print(f"\nTest {i+1}: {result['query']}")
    print(f"Expected: {result['expected']}")
    print(f"Prediction: {result['prediction'][:200]}...")
    print(f"Faithfulness: {result['faithfulness']:.3f}")
    print(f"Relevancy: {result['relevancy']:.3f}")
    print(f"Contextual Precision: {result['contextual_precision']:.3f}")
    print(f"Contextual Recall: {result['contextual_recall']:.3f}")

print("\nDone. Results saved to 'deepeval_results.json'")