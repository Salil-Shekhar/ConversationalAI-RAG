from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langgraph.graph import MessagesState, StateGraph, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
import os
import bs4

# ----------------------------
# Setup LangChain & VectorStore
# ----------------------------
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load embeddings
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
vector_store = InMemoryVectorStore(embeddings)

# Load sample docs
loader = WebBaseLoader(
    web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
    bs_kwargs=dict(parse_only=bs4.SoupStrainer(class_=("post-content", "post-title", "post-header")))
)
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
all_splits = text_splitter.split_documents(docs)
_ = vector_store.add_documents(documents=all_splits)

# ----------------------------
# Setup Google Gemini LLM
# ----------------------------
from langchain.chat_models import init_chat_model
llm = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

# ----------------------------
# Define Tool with debug and docstring
# ----------------------------
@tool(response_format="content_and_artifact")
def retrieve(query: str):
    """
    Retrieve information related to a query from the vector store.
    Returns top 2 similar documents.
    """
    print(f"DEBUG: retrieve tool called with query: {query}")
    retrieved_docs = vector_store.similarity_search(query, k=2)
    print(f"DEBUG: retrieve returned {len(retrieved_docs)} documents")
    serialized = "\n\n".join(
        (f"Source: {doc.metadata}\nContent: {doc.page_content}") for doc in retrieved_docs
    )
    return serialized, retrieved_docs

# ----------------------------
# LangGraph Nodes with debug
# ----------------------------
def query_or_respond(state: MessagesState):
    print("DEBUG: Entered node -> query_or_respond")
    llm_with_tools = llm.bind_tools([retrieve])
    response = llm_with_tools.invoke(state["messages"])
    print("DEBUG: query_or_respond generated a response")
    return {"messages": [response]}

tools_node = ToolNode([retrieve])

def generate(state: MessagesState):
    print("DEBUG: Entered node -> generate")
    recent_tool_messages = []
    for message in reversed(state["messages"]):
        if message.type == "tool":
            recent_tool_messages.append(message)
        else:
            break
    tool_messages = recent_tool_messages[::-1]
    print(f"DEBUG: generate found {len(tool_messages)} tool messages")

    docs_content = "\n\n".join(doc.content for doc in tool_messages)
    system_message_content = (
        "You are an assistant for question-answering tasks. "
        "Use the following retrieved context to answer. "
        "If you don't know, say you don't know. "
        "Keep the answer short (≤3 sentences)."
        "\n\n"
        f"{docs_content}"
    )

    conversation_messages = [
        msg for msg in state["messages"]
        if msg.type in ("human", "system") or (msg.type == "ai" and not msg.tool_calls)
    ]
    prompt = [SystemMessage(system_message_content)] + conversation_messages
    response = llm.invoke(prompt)
    print("DEBUG: generate node produced final response")
    return {"messages": [response]}

# ----------------------------
# Build Graph
# ----------------------------
graph_builder = StateGraph(MessagesState)
graph_builder.add_node(query_or_respond)
graph_builder.add_node(tools_node)
graph_builder.add_node(generate)

graph_builder.set_entry_point("query_or_respond")
graph_builder.add_conditional_edges(
    "query_or_respond", tools_condition, {END: END, "tools": "tools"}
)
graph_builder.add_edge("tools", "generate")
graph_builder.add_edge("generate", END)

memory = MemorySaver()
graph = graph_builder.compile(checkpointer=memory)

# ----------------------------
# FastAPI App
# ----------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change this to your frontend URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str
    thread_id: str

@app.post("/chat")
async def chat(req: ChatRequest):
    print(f"DEBUG: Received user message: {req.message}")
    config = {"configurable": {"thread_id": req.thread_id}}
    outputs = graph.stream(
        {"messages": [{"role": "user", "content": req.message}]},
        config=config,
        stream_mode="values"
    )
    final_response = None
    for step in outputs:
        final_response = step["messages"][-1].content
    print(f"DEBUG: Final AI response: {final_response}")
    return {"response": final_response}
