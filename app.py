import os
import streamlit as st
import dotenv
from chatbot.load_data import loading_data
from chatbot.split_text import split_text
from chatbot.embed_text import loading_embeddings
from chatbot.pinecone_setup import initializing_pinecone, uploading_data_to_pinecone
from chatbot.model import load_groq
from chatbot.util import download_nltk
from chatbot.retrieval import retrieve_context
from chatbot.prompt import build_prompt_template
from huggingface_hub import login
# from langchain.chains.retrieval_qa.base import RetrievalQA

from streamlit_lottie import st_lottie
import requests
import re
import time
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langchain_core.documents import Document

# from langchain.chains import create_retrieval_chain
# from langchain.chains.combine_documents import create_stuff_documents_chain
# from langchain_core.prompts import ChatPromptTemplate

os.environ["PYTORCH_JIT"] = "0"  # Avoids internal torch class issues
os.environ["STREAMLIT_WATCH_DIRECTORIES"] = (
    "false"  # Disables problematic path inspection
)

# Disable file watcher for better performance
os.environ["STREAMLIT_SERVER_ENABLE_FILE_WATCHER"] = "false"


def load_lottieurl(url: str):
    """Load Lottie animation from URL with error handling"""
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            return r.json()
    except requests.exceptions.RequestException as e:
        st.warning(f"Could not load animation: {e}")
    return None


def apply_custom_css():
    st.markdown(
        """
        <style>
        /* Main App Background */
        .stApp {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #e3e7ea 0%, #d2d6db 25%, #c5cacf 50%, #dfe3e6 75%, #f5f7f9 100%);
            color: #1f2937 !important;
        }

        /* Header Styling */
        .main-header {
            background: linear-gradient(90deg, #ff6b6b, #4ecdc4);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 3.2rem;
            font-weight: 900;
            text-align: center;
            margin-bottom: 2.2rem;
            letter-spacing: 1px;
        }

        .sub-header {
            font-size: 1.3rem;
            color: #374151;
            text-align: center;
            margin-bottom: 2rem;
            font-weight: 600;
            background: rgba(255, 255, 255, 0.85);
            padding: 1.2rem;
            border-radius: 14px;
            box-shadow: 0 4px 25px rgba(0,0,0,0.12);
            border: 1px solid rgba(255,255,255,0.6);
        }

        /* Glass Cards */
        .info-card {
            background: rgba(255, 255, 255, 0.9);
            backdrop-filter: blur(14px);
            padding: 2.2rem;
            border-radius: 18px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.12);
            border: 1px solid rgba(255,255,255,0.7);
            margin-bottom: 1.5rem;
        }

        /* Input Fields */
        .stTextInput > div > div > input {
            background: rgba(255,255,255,0.85);
            border: 2px solid #d1d5db;
            border-radius: 12px;
            padding: 0.85rem;
            font-size: 1.05rem;
            color: #111827;
            box-shadow: 0 3px 10px rgba(0, 0, 0, 0.10);
            transition: 0.25s ease-in-out;
        }

        .stTextInput > div > div > input:focus {
            border-color: #4ecdc4;
            box-shadow: 0 0 0 3px rgba(78,205,196,0.3);
            background: #ffffff;
        }

        /* Buttons */
        .stButton > button {
            background: linear-gradient(45deg, #4ecdc4, #3db4a9);
            color: white;
            border: none;
            border-radius: 25px;
            padding: 0.9rem 2.4rem;
            font-size: 1.1rem;
            font-weight: 600;
            box-shadow: 0 5px 20px rgba(0,0,0,0.15);
            transition: 0.3s ease;
        }

        .stButton > button:hover {
            transform: translateY(-3px);
            box-shadow: 0 8px 30px rgba(0,0,0,0.2);
            background: linear-gradient(45deg, #3db4a9, #4ecdc4);
        }

        /* Success Message */
        .stSuccess {
            background: linear-gradient(45deg, #4ecdc4, #2fa397);
            padding: 1rem;
            border-radius: 12px;
            color: #ffffff;
        }

        /* Warning Box */
        .stWarning {
            background: linear-gradient(45deg, #ffe8a3, #ffcf91);
            color: #7a4f00;
            padding: 1rem;
            border-radius: 12px;
        }

        /* Response Box */
        .response-box {
            background: rgba(255, 255, 255, 0.95);
            backdrop-filter: blur(16px);
            padding: 1.8rem;
            border-radius: 18px;
            box-shadow: 0 10px 35px rgba(0,0,0,0.13);
            border: 1px solid rgba(230,230,230,0.8);
            margin-top: 1.2rem;
            color: #1f2937;
        }

        /* Stats Containers */
        .stats-container {
            display: flex;
            justify-content: space-evenly;
            margin: 2.2rem 0;
        }

        .stat-item {
            background: rgba(255,255,255,0.92);
            padding: 1.2rem;
            border-radius: 12px;
            box-shadow: 0 4px 25px rgba(0,0,0,0.12);
            text-align: center;
            flex: 1;
            margin: 0 0.7rem;
        }

        .stat-number {
            font-size: 2.4rem;
            font-weight: 800;
            color: #2d3748;
        }

        .stat-label {
            font-size: 1rem;
            color: #4a5568;
        }

        /* Loading Animation */
        @keyframes pulse {
            0% { opacity: 1; }
            50% { opacity: 0.5; }
            100% { opacity: 1; }
        }
        .loading-text {
            animation: pulse 1.6s infinite;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )



# def build_rag_pipeline(llm, retriever):
#     """Build RAG pipeline with error handling"""
#     try:
#         qa_chain = RetrievalQA.from_chain_type(
#             llm=llm,
#             retriever=retriever,
#             return_source_documents=True,
#             chain_type="stuff",
#         )
#         return qa_chain
#     except Exception as e:
#         st.error(f"Error building RAG pipeline: {e}")
#         return None

def build_rag_pipeline(llm, retriever):
    """Build RAG pipeline with error handling using modern LangChain modules"""
    try:
           
        # Create the prompt template
        system_prompt = (
            "Use the given context to answer the question. "
            "If you don't know the answer, say you don't know. "
            "Use three sentences maximum and keep the answer concise.\n\n"
            "Context: {context}"
        )
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])
        
        # Create the document combination chain
        question_answer_chain = create_stuff_documents_chain(llm, prompt)
        
        # Create the retrieval chain
        rag_chain = create_retrieval_chain(retriever, question_answer_chain)
        
        return rag_chain
        
    except Exception as e:
        st.error(f"Error building RAG pipeline: {e}")
        return None

def clean_response(response):
    """Clean and format the response"""
    # Remove the template pattern from response
    pattern = r"""You are a helpful assistant who provides information about job opportunities specifically targeted towards women\.\n\nStrictly use only the provided context below to answer the user's query\.\n\nIf the answer is not available in the context, reply: "I couldn't find a suitable opportunity at the moment\."\nDo NOT make up, guess, or add any information not present in the context\.\nKeep your answers clear,\s*concise, and relevant to the question\.\nContext: Here are some of the top companies offering job opportunities for women:"""

    cleaned_response = re.sub(pattern, "", response, flags=re.MULTILINE | re.DOTALL)
    return cleaned_response.strip()


def display_header():
    """Display the app header with animation"""
    # Load and display Lottie animation
    lottie_chat = load_lottieurl(
        "https://assets7.lottiefiles.com/packages/lf20_qp1q7mct.json"
    )
    if lottie_chat:
        st_lottie(lottie_chat, height=200, key="chat")

    st.markdown(
        '<div class="main-header">🌟Job Finder AI 🌟</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sub-header">🚀 Discover amazing career opportunities ! 💼✨</div>',
        unsafe_allow_html=True,
    )


def initialize_session_state():
    """Initialize session state variables"""
    if "data_loaded" not in st.session_state:
        st.session_state.data_loaded = False
    if "model_loaded" not in st.session_state:
        st.session_state.model_loaded = False
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "chunks_count" not in st.session_state:
        st.session_state.chunks_count = 0


def display_features():
    """Display app features"""
    st.markdown("### 🎯 What I Can Help You With:")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        *🔍 Job Search*
        - Women-focused positions
        - Remote opportunities
        - Internships & entry-level
        """)

    with col2:
        st.markdown("""
        *🏢 Company Insights*
        - Women-friendly workplaces
        - Diversity & inclusion
        - Career growth paths
        """)

    with col3:
        st.markdown("""
        *💡 Career Guidance*
        - Industry trends
        - Skill requirements
        - Application tips
        """)


def main():
    st.set_page_config(
        page_title="Job Finder AI",
        page_icon="🌟",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    apply_custom_css()
    initialize_session_state()
    display_header()

    # Load environment variables
    dotenv.load_dotenv()

    # Check for required environment variables
    required_vars = ["HF_TOKEN", "PINECONE_API_KEY", "PINECONE_INDEX"]
    missing_vars = [var for var in required_vars if not os.getenv(var)]

    if missing_vars:
        st.error(
            f"❌ Missing required environment variables: {', '.join(missing_vars)}"
        )
        st.stop()

    # Display features
    display_features()

    # Job websites URLs
    URLs = [
        "https://www.herkey.com/jobs",
        "https://powertofly.com/jobs",
        "https://leanin.org/circles",
        "https://internshala.com/internships/work-from-home-internships/women/",
        "https://www.womenwhocode.com/jobs",
        "https://www.womentech.net/jobs",
        "https://internshala.com/jobs-for-women/",
        "https://apna.co/jobs/female-jobs-in-lucknow",
    ]

    # Initialize components
    try:
        download_nltk()

        # Login to Hugging Face
        hf_token = os.getenv("HF_TOKEN")
        login(hf_token)

        # Initialize embeddings and Pinecone
        embeddings = loading_embeddings()
        pinecone_api_key = os.getenv("PINECONE_API_KEY")
        pinecone_index = os.getenv("PINECONE_INDEX")

        pc, index = initializing_pinecone(pinecone_api_key, pinecone_index, embeddings)

        # Load and process data (only once)
        if not st.session_state.data_loaded:
            with st.spinner("🔄 Loading job data from websites..."):
                progress_bar = st.progress(0)

                # Load data
                progress_bar.progress(25)
                data = loading_data(URLs)

                # Split text
                progress_bar.progress(50)
                chunks = split_text(data)
                st.session_state.chunks_count = len(chunks)

                # Upload to Pinecone
                progress_bar.progress(75)
                uploading_data_to_pinecone(index, chunks, embeddings)

                progress_bar.progress(100)
                st.session_state.data_loaded = True

                st.success(f"✅ Successfully loaded {len(chunks)} job listings!")
                time.sleep(1)
                st.rerun()

        # Load model (only once)
        if not st.session_state.model_loaded:
            with st.spinner("🤖 Loading AI model..."):
                llm = load_groq()
                prompt_template = build_prompt_template()
                st.session_state.llm = llm
                st.session_state.prompt_template = prompt_template
                st.session_state.model_loaded = True
                st.success("✅ AI model loaded successfully!")
                time.sleep(1)
                st.rerun()

        # Display stats
        if st.session_state.data_loaded:
            st.markdown("### 📊 Current Database Stats")
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Job Listings", st.session_state.chunks_count, delta="Active")
            with col2:
                st.metric("Data Sources", len(URLs), delta="Updated")
            with col3:
                st.metric("AI Status", "Ready", delta="Online")

        # Chat interface
        st.markdown("---")
        st.markdown("### 💬 Ask Your Job-Related Questions")

        # Display chat history
        if st.session_state.chat_history:
            st.markdown("#### Previous Conversations:")
            for i, (question, answer) in enumerate(
                st.session_state.chat_history[-3:]
            ):  # Show last 3
                with st.expander(f"Q{i + 1}: {question[:50]}..."):
                    st.write(f"*Q:* {question}")
                    st.write(f"*A:* {answer}")

        # Input field
        user_query = st.text_input(
            "Your Question:",
            placeholder="e.g., 'Show me remote jobs in tech' or 'What companies hire women developers?'",
            key="user_input",
        )

        # Query processing
        if (
            user_query
            and st.session_state.data_loaded
            and st.session_state.model_loaded
        ):
            with st.spinner("🔍 Searching for relevant opportunities..."):
                try:
                    # Retrieve context
                    context = retrieve_context(
                        user_query, index=index, embeddings=embeddings
                    )

                    # Generate response
                    full_prompt = st.session_state.prompt_template.format(
                        context=context, question=user_query
                    )

                    response = st.session_state.llm.invoke(full_prompt)

                    if isinstance(response, BaseMessage):
                        response = response.content

                    # Clean response
                    cleaned_response = clean_response(response)

                    # Display response
                    st.markdown("### 🎯 Here's What I Found:")
                    st.markdown(
                        f'<div class="response-box">{cleaned_response}</div>',
                        unsafe_allow_html=True,
                    )

                    # Add to chat history
                    st.session_state.chat_history.append((user_query, cleaned_response))

                    # Feedback buttons
                    col1, col2 = st.columns(2)
                    with col1:
                        if st.button("👍 Helpful", key="helpful"):
                            st.success("Thanks for your feedback!")
                    with col2:
                        if st.button("👎 Not Helpful", key="not_helpful"):
                            st.info("We'll work on improving our responses!")

                except Exception as e:
                    st.error(f"❌ Error processing your query: {e}")

        elif user_query and not st.session_state.data_loaded:
            st.warning("⏳ Please wait for data to load before asking questions.")

        elif user_query and not st.session_state.model_loaded:
            st.warning("⏳ Please wait for the AI model to load.")

    except Exception as e:
        st.error(f"❌ Application error: {e}")
        st.info("Please check your environment variables and try again.")


if _name_ == "_main_":
    main()