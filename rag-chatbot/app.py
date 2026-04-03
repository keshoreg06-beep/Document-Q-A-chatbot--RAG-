import streamlit as st
import time
from modules.pdf_parser import extract_text_from_pdf, get_pdf_metadata
from modules.chunker import get_text_chunks, get_chunk_stats
from modules.vector_store import build_faiss_index, search_index
from modules.generator import generate_answer, generate_document_summary

# PAGE CONFIG
st.set_page_config(
    page_title="DocChat — RAG PDF Chatbot",
    page_icon="📄",
    layout="wide"
)

# SESSION STATE INITIALIZATION
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False
if "doc_summary" not in st.session_state:
    st.session_state.doc_summary = ""
if "question_count" not in st.session_state:
    st.session_state.question_count = 0

# SIDEBAR
with st.sidebar:
    st.title("DocChat")
    st.caption("Chat with any PDF using RAG + AI")
    
    # Mode Indicator
    import os
    from modules.generator import gemini_model
    if gemini_model:
        st.success("🟢 Mode: Gemini 1.5 Flash (API)")
    else:
        st.warning("🟡 Mode: Local Fallback (Extractive QA)")
        st.info("Note: First run downloads a ~500MB QA model.")
    
    uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])
    
    if uploaded_file and not st.session_state.pdf_processed:
        if st.button("Process Document"):
            with st.spinner("Processing your document..."):
                try:
                    # 1. Extract Text
                    text = extract_text_from_pdf(uploaded_file)
                    if not text:
                        st.error("Could not extract text from this PDF. Try another file.")
                    else:
                        # 2. Get Metadata
                        metadata = get_pdf_metadata(uploaded_file)
                        
                        # 3. Chunk Text
                        chunks = get_text_chunks(text)
                        
                        # 4. Show Metrics
                        stats = get_chunk_stats(chunks)
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Total Chunks", stats["total_chunks"])
                        col2.metric("Avg Chunk Len", stats["avg_chunk_length"])
                        col3.metric("Max Chunk Len", stats["max_length"])
                        
                        # 5. Build Index
                        index, stored_chunks = build_faiss_index(chunks)
                        st.session_state.faiss_index = index
                        st.session_state.chunks = stored_chunks
                        
                        # 6. Generate Summary
                        summary = generate_document_summary(text)
                        st.session_state.doc_summary = summary
                        
                        st.session_state.pdf_processed = True
                        st.success("Document ready! Start chatting.")
                        st.rerun()
                except Exception as e:
                    st.error(f"Error processing document: {str(e)}")
                    st.session_state.pdf_processed = False

    if st.session_state.pdf_processed:
        # Show stats
        st.metric("Questions Asked", st.session_state.question_count)
        
        st.markdown("---")
        if st.button("Clear & Upload New PDF"):
            # Reset all session state keys
            st.session_state.chat_history = []
            st.session_state.faiss_index = None
            st.session_state.chunks = []
            st.session_state.pdf_processed = False
            st.session_state.doc_summary = ""
            st.session_state.question_count = 0
            st.rerun()

# MAIN PANEL
if not st.session_state.pdf_processed:
    st.info("Please upload a PDF from the sidebar to begin chatting.")
else:
    # 1. Document Summary Expander
    with st.expander("📄 Document Summary"):
        st.markdown(st.session_state.doc_summary)
    
    st.divider()

    # 2. Render Chat History
    for message in st.session_state.chat_history:
        with st.chat_message("user"):
            st.markdown(message["user"])
        with st.chat_message("assistant"):
            st.markdown(message["assistant"])

    # 3. Chat Input
    if user_input := st.chat_input("Ask anything about your document..."):
        # Append and Display User Message Immediately
        with st.chat_message("user"):
            st.markdown(user_input)
        
        # Increment question count
        st.session_state.question_count += 1
        
        # Searching and Generating
        with st.spinner("Searching document and generating answer..."):
            # a. Retrieve Chunks
            retrieved_chunks = search_index(
                user_input, 
                st.session_state.faiss_index, 
                st.session_state.chunks, 
                top_k=4
            )
            
            # b. Generate Answer
            answer = generate_answer(
                user_input, 
                retrieved_chunks, 
                st.session_state.chat_history
            )
            
            # c. Display Assistant Message
            with st.chat_message("assistant"):
                st.markdown(answer)
                
                # Show source chunks in an expander
                if retrieved_chunks:
                    with st.expander("🔍 View source chunks used"):
                        for i, chunk in enumerate(retrieved_chunks):
                            st.info(f"Source Chunk {i+1}:\n\n> {chunk}")
            
            # d. Append to Chat History
            st.session_state.chat_history.append({
                "user": user_input,
                "assistant": answer
            })
            
            # Rerun to update the sidebar question counter
            st.rerun()
