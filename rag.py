from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_chroma import Chroma

from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langchain_core.chat_history import BaseChatMessageHistory

from langchain_community.chat_message_histories import ChatMessageHistory

from langchain_core.runnables.history import RunnableWithMessageHistory

from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.retrievers import ContextualCompressionRetriever, MultiQueryRetriever
from langchain_community.document_compressors import FlashrankRerank


store = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:

    if session_id not in store:
        store[session_id] = ChatMessageHistory()

    return store[session_id]


def create_vectorstore(pdf_path):

    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="chroma_db"
    )

    return vectorstore


def create_rag_chain(vectorstore):

    base_retriever  = vectorstore.as_retriever(
        search_kwargs={"k": 20}
    )
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0
    )
    multi_query_retriever = (
    MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm
    )
)
    
    compressor = FlashrankRerank()
    compression_retriever = (
    ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=multi_query_retriever
    )
)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert career advisor. Answer only using the resume context provided.\n\nContext:\n{context}"
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        (
            "human",
            "{input}"
        )
    ])

    document_chain = create_stuff_documents_chain(llm, prompt)

    retrieval_chain = create_retrieval_chain(compression_retriever, document_chain)

    conversational_chain = RunnableWithMessageHistory(
        retrieval_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer"
    )

    return conversational_chain
