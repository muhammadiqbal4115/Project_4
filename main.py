import os
import json
import time
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory

# load env
load_dotenv()

ENV_GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()


# Streamlit page config

st.set_page_config(
    page_title="Groq Chatbot (With Memory)",
    page_icon="🤖",
    layout="centered"
)

# --------------------------------------------------------------------------
# Dark theme styling
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>

    .stApp {
        background-color: #0F1117;
        color: #E5E7EB;
    }

    .block-container {
        padding-top: 1.5rem;
    }

    h1, h2, h3 {
        color: #93C5FD;
    }

    p, span, label, div {
        color: #E5E7EB;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #131722;
        border-right: 1px solid #262B3A;
    }
    [data-testid="stSidebar"] * {
        color: #E5E7EB !important;
    }

    /* Buttons */
    .stButton>button {
        width: 100%;
        background-color: #1E3A8A;
        color: white;
        border-radius: 10px;
        height: 3em;
        font-size: 18px;
        font-weight: bold;
        border: none;
    }

    .stButton>button:hover {
        background-color: #2C4CA8;
        color: white;
    }

    /* Metric cards / containers */
    .metric-card {
        background-color: #1A1D27;
        padding: 15px;
        border-radius: 12px;
        box-shadow: 0px 2px 8px rgba(0,0,0,0.4);
        border: 1px solid #2A2E3A;
        color: #E5E7EB;
    }

    /* Chat message bubbles */
    [data-testid="stChatMessage"] {
        background-color: #1A1D27;
        border: 1px solid #2A2E3A;
        border-radius: 12px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
    }
    [data-testid="stChatMessage"] p {
        color: #E5E7EB !important;
    }

    /* Chat input box */
    [data-testid="stChatInput"] {
        background-color: #1A1D27 !important;
        border: 1px solid #2A2E3A !important;
        border-radius: 10px !important;
    }
    [data-testid="stChatInput"] textarea {
        background-color: #1A1D27 !important;
        color: #E5E7EB !important;
    }

    /* Text inputs / textareas / selects / sliders */
    .stTextInput input, .stTextArea textarea, .stSelectbox > div > div {
        background-color: #1A1D27 !important;
        color: #E5E7EB !important;
        border: 1px solid #2A2E3A !important;
        border-radius: 8px !important;
    }
    .stSlider [data-baseweb="slider"] {
        color: #93C5FD !important;
    }

    /* Divider */
    hr {
        border-color: #262B3A !important;
    }

    /* Success / Error / Info / Warning boxes */
    .stSuccess, .stError, .stWarning, .stInfo {
        border-radius: 10px !important;
    }

    /* Download buttons */
    .stDownloadButton > button {
        background-color: #1A1D27 !important;
        color: #E5E7EB !important;
        border: 1px solid #2A2E3A !important;
        border-radius: 8px !important;
    }
    .stDownloadButton > button:hover {
        background-color: #262B3A !important;
    }

    /* Checkbox label */
    .stCheckbox label p {
        color: #E5E7EB !important;
    }
    .e1yxiy6j6{
    display: none;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


st.title("🤖 Conversational AI Chatbot")
st.caption("Built with Streamlit + Langchain + Groq Cloud API")

# Default system prompt (used by Reset button)
DEFAULT_SYSTEM_PROMPT = "You are a helpful AI Assistant. Be Clear, correct and concise"

# Tone preset definitions — appended on top of the base system prompt
TONE_PRESETS = {
    "Friendly": "Speak in a warm, encouraging, and casual tone. Use simple, approachable language.",
    "Strict": "Speak in a firm, no-nonsense, professional tone. Be direct and to the point, with no fluff.",
    "Teacher": "Speak like a patient teacher. Explain concepts step-by-step with simple examples, and check understanding.",
}

# Initialize system prompt in session state (so Reset button can modify it)
if "system_prompt_text" not in st.session_state:
    st.session_state.system_prompt_text = DEFAULT_SYSTEM_PROMPT


# Sidebar control

with st.sidebar:
    st.header("⚙️ Controls")

    api_key_input = st.text_input(
        "Groq API Key (optional)",
        type="password"
    )
    GROQ_API_KEY = api_key_input.strip() if api_key_input.strip() else ENV_GROQ_API_KEY
    # st.write(f"Key loaded: {ENV_GROQ_API_KEY[:8]}..." if ENV_GROQ_API_KEY else "No key found in .env")

    model_name = st.selectbox(
        "Choose Model",
        [
            "openai/gpt-oss-120b",
            "llama-3.3-70b-versatile",
            "qwen/qwen3.6-27b",
            "groq/compound",
            "llama-3.3-70b-versatile",
        ],
        index=1
    )

    tone_preset = st.selectbox(
        "Tone Preset",
        ["Friendly", "Strict", "Teacher"],
        index=0
    )

    temperature = st.slider(
        "Temperature (Creativity)",
        min_value=0.0,
        max_value=1.0,
        value=0.4,
        step=0.1
    )

    max_tokens = st.slider(
        "Max Tokens (Reply length)",
        min_value=64,
        max_value=1024,
        value=256,
        step=64
    )

    system_prompt = st.text_area(
        "System Prompt (Rules for the bot)",
        key="system_prompt_text",
        height=140
    )

    if st.button("↩️ Reset System Prompt"):
        st.session_state.system_prompt_text = DEFAULT_SYSTEM_PROMPT
        st.rerun()

    typing_effect = st.checkbox("Enable typing effect", value=True)

    st.divider()

    if st.button(" 🧹 Clear Chat "):
        st.session_state.pop("history_store", None)
        st.session_state.pop("download_cache", None)
        st.rerun()


## API Key Guard
if not GROQ_API_KEY:
    st.error("🔑 Groq API Key is missing. Add it in your .env or paste it in the sidebar")
    st.stop()

# chat history store
if "history_store" not in st.session_state:
    st.session_state.history_store = {}

SESSION_ID = "default_session"


def get_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in st.session_state.history_store:
        st.session_state.history_store[session_id] = InMemoryChatMessageHistory()
    return st.session_state.history_store[session_id]


# Build the final system prompt: base prompt + tone preset instructions
def build_final_system_prompt(base_prompt: str, tone: str) -> str:
    tone_instruction = TONE_PRESETS.get(tone, "")
    if tone_instruction:
        return f"{base_prompt}\n\nTone instructions: {tone_instruction}"
    return base_prompt


# Build LLM + Prompt + Chain

llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model=model_name,
    temperature=temperature,
    max_tokens=max_tokens
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "{system_prompt}"),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ]
)

chain = prompt | llm | StrOutputParser()

chat_with_history = RunnableWithMessageHistory(
    chain,
    get_history,
    input_messages_key="input",
    history_messages_key="history"
)


def generate_response(user_text: str):
    """Calls the model with the current system prompt + tone, streams a typing effect, and returns the text."""
    final_system_prompt = build_final_system_prompt(system_prompt, tone_preset)
    with st.chat_message("assistant"):
        placeholder = st.empty()
        try:
            response_text = chat_with_history.invoke(
                {"input": user_text, "system_prompt": final_system_prompt},
                config={"configurable": {"session_id": SESSION_ID}},
            )
        except Exception as e:
            st.error(f"Model Error: {e}")
            response_text = ""

        if typing_effect and response_text:
            typed = ""
            for ch in response_text:
                typed += ch
                placeholder.markdown(typed)
                time.sleep(0.005)
        else:
            placeholder.write(response_text)
    return response_text


## render old messages
history_obj = get_history(SESSION_ID)

for msg in history_obj.messages:
    role = getattr(msg, "type", "")
    if role == "human":
        st.chat_message("user").write(msg.content)
    else:
        st.chat_message("assistant").write(msg.content)

# user input + model response

user_input = st.chat_input("Type your message....")

if user_input:
    st.chat_message("user").write(user_input)
    generate_response(user_input)


# Regenerate Response button
# Removes the last AI reply and the last user message from history,
# then re-asks the model the same last user question.
st.divider()
col1, col2 = st.columns(2)

with col1:
    if st.button("🔁 Regenerate Response"):
        hist = get_history(SESSION_ID)
        if len(hist.messages) >= 2:
            last_human_msg = None
            # Find and remove the last assistant message, capture the last human message
            for m in reversed(hist.messages):
                if getattr(m, "type", "") == "human":
                    last_human_msg = m.content
                    break

            if last_human_msg:
                # Drop the trailing assistant message (and the human message we'll resend)
                # so RunnableWithMessageHistory doesn't duplicate it.
                while hist.messages and getattr(hist.messages[-1], "type", "") != "system":
                    last_type = getattr(hist.messages[-1], "type", "")
                    hist.messages.pop()
                    if last_type == "human":
                        break
                generate_response(last_human_msg)
                st.rerun()
        else:
            st.warning("No previous response to regenerate yet.")

with col2:
    st.caption("Regenerates the last AI reply using the current model/tone settings.")


# Download chat history

st.divider()
st.subheader("⬇️ Download Chat History")

export_data = []
txt_lines = []

for m in get_history(SESSION_ID).messages:
    role = getattr(m, "type", "")
    if role == "human":
        export_data.append({"role": "user", "text": m.content})
        txt_lines.append(f"User: {m.content}")
    else:
        export_data.append({"role": "assistant", "text": m.content})
        txt_lines.append(f"Assistant: {m.content}")
    txt_lines.append("")  # blank line between turns

txt_export = "\n".join(txt_lines)

dl_col1, dl_col2 = st.columns(2)

with dl_col1:
    st.download_button(
        label="Download chat_history.json",
        data=json.dumps(export_data, ensure_ascii=False, indent=2),
        file_name="chat_history.json",
        mime="application/json",
    )

with dl_col2:
    st.download_button(
        label="Download chat_history.txt",
        data=txt_export,
        file_name="chat_history.txt",
        mime="text/plain",
    )