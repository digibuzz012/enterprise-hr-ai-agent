from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key=os.getenv("GROQ_API_KEY")
)

# This list holds the conversation history
chat_history = []

# Prompt template with memory slot
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant. Remember the conversation history."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])

chain = prompt | llm

def chat(question):
    response = chain.invoke({
        "chat_history": chat_history,
        "question": question
    })
    
    # Save to memory
    chat_history.append(HumanMessage(content=question))
    chat_history.append(AIMessage(content=response.content))
    
    return response.content

# Have a conversation
print("Turn 1:", chat("My name is Naila and I teach computer science"))
print("---")
print("Turn 2:", chat("What is my profession?"))
print("---")
print("Turn 3:", chat("What is my name?"))