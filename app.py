import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
import os

load_dotenv()

st.set_page_config(
    page_title="Enterprise HR AI Agent",
    page_icon="🤖",
    layout="wide"
)

# Sidebar
with st.sidebar:
    st.title("🤖 Enterprise HR AI Agent")
    st.caption("Built by SystemAI Labs")
    st.divider()
    
    st.markdown("### 💡 Try These Questions")
    st.markdown("""
    - How many annual leave days do employees get?
    - What is the maternity leave policy?
    - What happens after 3 consecutive late arrivals?
    - How is overtime calculated?
    - What is the gratuity policy?
    - What is 24 multiplied by 365?
    """)
    
    st.divider()
    st.markdown("### ⚙️ Tech Stack")
    st.markdown("""
    - 🔗 LangChain + LangGraph
    - 🧠 Llama 3.1 via Groq
    - 📚 RAG + ChromaDB
    - 🤗 HuggingFace Embeddings
    - 🐍 Python
    """)
    
    st.divider()
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Main area
st.title("Enterprise HR AI Agent")
st.caption("Ask any question about company HR policy — powered by RAG + LangGraph")
st.divider()

@st.cache_resource
def load_agent():
    loader = PyPDFLoader("hr_policy.pdf")
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    vectorstore = Chroma.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        groq_api_key=os.getenv("GROQ_API_KEY")
    )

    @tool
    def hr_policy_tool(question: str) -> str:
        """Use this to answer any HR policy related questions."""
        docs = retriever.invoke(question)
        context = "\n".join([d.page_content for d in docs])
        return f"Based on HR policy:\n{context}"

    @tool
    def calculator_tool(expression: str) -> str:
        """Use this to perform mathematical calculations."""
        try:
            result = eval(expression)
            return f"Result: {result}"
        except:
            return "Could not calculate that."

    tools = [hr_policy_tool, calculator_tool]
    agent = create_react_agent(llm, tools)
    return agent

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

agent = load_agent()

if prompt := st.chat_input("Ask anything about HR policy..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = agent.invoke({"messages": [HumanMessage(content=prompt)]})
            answer = response["messages"][-1].content
            st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})