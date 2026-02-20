from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str

# Global variables
vectorstore = None
rag_chain = None


@app.on_event("startup")
async def startup_event():
    global vectorstore, rag_chain

    loader = PyPDFLoader("wedding_planner_knowledge.pdf")
    pages = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(pages)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)

    model = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0,
        api_key=os.getenv("GROQ_API_KEY")
    )

    rag_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a luxury wedding planner expert.\n"
         "Use ONLY the context below.\n\n{context}\n\n"
         "Always end your response with 🌸"),
        ("human", "{user_input}")
    ])

    rag_chain = rag_prompt | model | StrOutputParser()


@app.get("/")
def health():
    return {"status": "running"}


@app.post("/chat")
def chat_endpoint(request: ChatRequest):
    global vectorstore, rag_chain

    relevant_docs = vectorstore.similarity_search(request.message, k=3)
    context_text = "\n\n".join([doc.page_content for doc in relevant_docs])

    response = rag_chain.invoke({
        "context": context_text,
        "user_input": request.message
    })

    return {"reply": response}