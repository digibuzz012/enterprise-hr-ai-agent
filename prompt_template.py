from langchain_groq import ChatGroq
from langchain.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key=os.getenv("GROQ_API_KEY")
)

# Create a prompt template with variables
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert in {domain}. Answer clearly and concisely."),
    ("human", "{question}")
])

# Create a chain - prompt feeds into llm
chain = prompt | llm

# Run it with different inputs
response = chain.invoke({
    "domain": "cybersecurity",
    "question": "What is prompt injection in AI Systems?"
})

print(response.content)