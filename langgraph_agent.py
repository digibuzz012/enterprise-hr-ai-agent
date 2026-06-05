from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv
import os

load_dotenv()

# Build HR knowledge base from PDF
loader = PyPDFLoader("hr_policy.pdf")
documents = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(documents)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Tool 1: HR Policy
@tool
def hr_policy_tool(question: str) -> str:
    """Use this to answer any HR policy related questions."""
    docs = retriever.invoke(question)
    context = "\n".join([d.page_content for d in docs])
    return f"Based on HR policy:\n{context}"

# Tool 2: Calculator
@tool
def calculator_tool(expression: str) -> str:
    """Use this to perform mathematical calculations."""
    try:
        result = eval(expression)
        return f"Result: {result}"
    except:
        return "Could not calculate that."

# LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key=os.getenv("GROQ_API_KEY")
)

# Create agent with tools
tools = [hr_policy_tool, calculator_tool]
agent = create_react_agent(llm, tools)

# Test with different questions
questions = [
    "How many annual leave days do PASDEC employees get?",
    "What is 24 multiplied by 12?",
    "What is the maternity leave policy at PASDEC?",
]

for q in questions:
    print(f"\nQ: {q}")
    response = agent.invoke({"messages": [("human", q)]})
    print(f"A: {response['messages'][-1].content}")
    print("---")