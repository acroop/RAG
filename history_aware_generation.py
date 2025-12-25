from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_groq import ChatGroq

load_dotenv()

persistent_directory = "db/chroma"
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embeddings,
    collection_metadata={"hnsw:space": "cosine"}
)

model = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
   )

chat_history = []

def ask_question(user_question):
    print(f"You asked: {user_question}")

    # Step 1: Make question clear with chat history
    if chat_history:
        # Make standalone question
        messages = [
            SystemMessage(content="Given the chat history, rephrase the last question to be standalone.Just return the rephrased question."),
        ] + chat_history + [
            HumanMessage(content=f"New question: {user_question}")
        ]

        result = model.invoke(messages)
        search_question = result.content.strip()
        print(f"Searchinf for: {search_question}")
    else:
        search_question = user_question

    # Step 2: Retrieve relevant documents
    retriever = db.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(search_question)

    print(f"Found {len(docs)} relevant documents.")

    for i, doc in enumerate(docs, 1):
        # Showing 1st 2 lines of each document
        lines = doc.page_content.split('\n')
        print(f"Document {i}:\n{lines[0]}\n{lines[1]}\n")

    # Step 3: Generate answer
    combined_input = f"""Based on the following documents answer the question: {search_question}
    Documents:
    {chr(10).join([f"-{doc.page_content}" for doc in docs])}
    Please provide a clear helpful answer using only the information from the documents. If you don't find the answer, say "The provided documents do not contain the answer."
    """

    messages = [
        SystemMessage(content="You are a helpful assistant that answers questions based on provided documents and conversation history."),
    ] + chat_history + [
        HumanMessage(content=combined_input)
    ]

    answer = model.invoke(messages)
    print(f"AI Answer: {answer.content}")

    # Step 4: Update chat history
    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=answer.content))

    print(f"Answer: {answer.content}")
    return answer

# Simple chat loop
def chat():
    print("Ask questions: Type 'exit' to quit.")
    while True:
        user_input = input("You: ")
        if user_input.lower() == 'exit':
            print("Exiting chat. Goodbye!")
            break
        ask_question(user_input)


if __name__ == "__main__":
    chat()