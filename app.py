import os
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader

from analyzer import (
    extract_resume_skills,
    generate_role_skills,
    calculate_ats,
    generate_suggestions
)

from rag import (
    create_vectorstore,
    create_rag_chain
)

st.set_page_config(
    page_title="Resume Copilot",
    layout="wide"
)

st.title("📄 Resume Copilot")

role = st.text_input(
    "Enter Target Job Role",
    placeholder="AI Engineer"
)

uploaded_file = st.file_uploader(
    "Upload Resume",
    type="pdf"
)

if uploaded_file:

    os.makedirs("uploads", exist_ok=True)

    pdf_path = f"uploads/{uploaded_file.name}"

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    loader = PyPDFLoader(pdf_path)

    docs = loader.load()

    resume_text = "\n".join(
        doc.page_content
        for doc in docs
    )

    with st.spinner("Analyzing Resume..."):

        resume_skills = extract_resume_skills(resume_text)

        required_skills = generate_role_skills(role)

        ats = calculate_ats(resume_skills, required_skills)

        suggestions = generate_suggestions(role, ats["missing"])

        vectorstore = create_vectorstore(pdf_path)

        rag_chain = create_rag_chain(vectorstore)

    # store rag_chain in session state so it persists across reruns
    st.session_state["rag_chain"] = rag_chain

    st.header("ATS Analysis")

    st.metric("ATS Score", f"{ats['score']}%")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Resume Skills")
        for skill in resume_skills:
            st.success(skill)

    with col2:
        st.subheader("Required Skills")
        for skill in required_skills:
            st.info(skill)

    with col3:
        st.subheader("Missing Skills")
        for skill in ats["missing"]:
            st.error(skill)

    st.subheader("Suggestions")

    st.markdown(suggestions)

    st.divider()

    st.header("Resume Chat")

    # initialise chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # display previous messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # new user input
    question = st.chat_input("Ask about your resume")

    if question and "rag_chain" in st.session_state:

        st.session_state.messages.append(
            {"role": "user", "content": question}
        )

        with st.chat_message("user"):
            st.markdown(question)

        response = st.session_state["rag_chain"].invoke(
            {"input": question},
            config={"configurable": {"session_id": "resume_session"}}
        )

        answer = response["answer"]

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

        with st.chat_message("assistant"):
            st.markdown(answer)
