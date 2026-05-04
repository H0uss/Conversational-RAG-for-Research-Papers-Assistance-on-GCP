# test_rag.py
from rag.chain import answer
from rag.conversational_chain import ConversationalRAG

print("=" * 60)
print("TEST 1: Single-turn RAG")
print("=" * 60)

result = answer(
    "What is BSACS-FL ?",
    top_k=4
)
print("ANSWER:", result["answer"])
print("\nSOURCES:")
for s in result["sources"]:
    print(f"  - {s['source']} p.{s['page']}  (score: {s['score']})")

print("\n" + "=" * 60)
print("TEST 2: Multi-turn conversation")
print("=" * 60)

rag = ConversationalRAG()

r1 = rag.ask("What is BSACS-FL ?")
print("Q1: What is BSACS-FL ??")
print("A1:", r1["answer"][:300], "...")

r2 = rag.ask("How does it work ?")
print("\nQ2: How does it handle online vs offline serving?")
print("A2:", r2["answer"], "...")  # Gemini uses prior context

r3 = rag.ask("Based on how it works, how can we improve it ")
print("\nQ3: What are the cost implications?")
print("A3:", r3["answer"][:300], "...")