
import streamlit as st
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS

from langchain.schema import HumanMessage

st.title("RAG Chatbot (FAISS + LangChain)")

query = st.text_input("Ask a question")

if query:
    emb=OpenAIEmbeddings()
    store=FAISS.load_local("faiss_index", emb, allow_dangerous_deserialization=True)
    docs=store.similarity_search(query, k=3)
    context="\n".join([d.page_content for d in docs])

    llm=ChatOpenAI(model="gpt-4o-mini")
    prompt=f"Use the context to answer.\nContext:{context}\nQuestion:{query}"
    resp=llm([HumanMessage(content=prompt)])
    st.write(resp.content)
