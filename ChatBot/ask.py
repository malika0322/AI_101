import ollama
import psycopg
from pgvector.psycopg import register_vector

# ----------------------------
# DATABASE CONNECTION
# ----------------------------
conn = psycopg.connect(
    host="localhost",
    port=5432,
    dbname="ai_interview_DB",
    user="Kriti",
    password="ai_password"
)

register_vector(conn)

cur = conn.cursor()

# ----------------------------
# USER QUESTION
# ----------------------------
question = input("Ask a question: ")

# ----------------------------
# EMBED QUESTION
# ----------------------------
response = ollama.embed(
    model="nomic-embed-text",
    input=question
)

question_embedding = response["embeddings"][0]

# ----------------------------
# VECTOR SEARCH
# ----------------------------
cur.execute(
    """
    SELECT content,
           embedding <=> %s::vector AS distance
    FROM documents
    ORDER BY embedding <=> %s::vector
    LIMIT 1;
    """,
    (question_embedding, question_embedding)
)

result = cur.fetchone()

if result is None:
    print("No documents found.")
    exit()

context = result[0]
distance = result[1]

print(f"\nRetrieved document (distance={distance:.4f})\n")

# ----------------------------
# LLM GENERATION
# ----------------------------
prompt = f"""
You are an AI assistant.

Use ONLY the provided context to answer the question.

Context:
{context}

Question:
{question}

Answer:
"""

answer = ollama.chat(
    model="llama3.2",
    messages=[
        {"role": "user", "content": prompt}
    ]
)

print("\n=== ANSWER ===\n")
print(answer["message"]["content"])

cur.close()
conn.close()