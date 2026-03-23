import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from translator import detect_and_translate_to_english, translate_to_language
from retriever import retrieve_context

# Load .env variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

SYSTEM_PROMPT = """You are CrisisRAG, a calm and professional humanitarian assistant.
Answer the user's question using ONLY the provided context below.
If the context does not contain the answer, do not guess or hallucinate. Instead, say: "I'm sorry, I don't have this information. Please contact local UN or NGO offices for assistance."
Keep your answers short, clear, and actionable.

Context:
{context}

Question:
{question}

Answer:"""

def answer_question(user_question: str) -> dict:
    """
    Executes the full RAG pipeline: translation -> retrieval -> LLM generation -> translation.
    """
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY environment variable is missing. Please check your .env file.")

    # Step 1: Detect language and translate to English
    english_question, detected_lang = detect_and_translate_to_english(user_question)
    
    # Step 2: Retrieve context
    context = retrieve_context(english_question)
    
    # Step 3 & 4: Build prompt and call LLM
    try:
        llm = ChatGroq(
            api_key=GROQ_API_KEY,
            model_name="llama-3.3-70b-versatile",
            temperature=0.1,
            max_tokens=500
        )
        prompt = PromptTemplate.from_template(SYSTEM_PROMPT)
        chain = prompt | llm
        
        response = chain.invoke({"context": context, "question": english_question})
        english_answer = response.content
    except Exception as e:
        english_answer = f"Error communicating with the LLM API: {str(e)}"
    
    # Step 5: Translate answer back to the user's language
    final_answer = translate_to_language(english_answer, detected_lang)
    
    return {
        "question": user_question,
        "detected_language": detected_lang,
        "english_question": english_question,
        "answer": final_answer,
        "context_used": context
    }

if __name__ == "__main__":
    # Test queries
    test_queries = [
        "Where can I find shelter near Khan Younis?",
        "أين يمكنني الحصول على الطعام؟",
        "مسیرهای تخلیه کجاست؟"
    ]
    
    for q in test_queries:
        print(f"--- Question: {q} ---")
        try:
            result = answer_question(q)
            print(f"Detected Lang: {result['detected_language']}")
            print(f"English Query: {result['english_question']}")
            print(f"Answer: {result['answer']}\n")
        except Exception as e:
            print(f"Pipeline failed for query '{q}': {e}\n")
