import streamlit as st
from src.chatbot import chatbot_response

st.set_page_config(page_title="Hybrid Chatbot", page_icon="🤖", layout="centered")

st.title("🤖 Hybrid Chatbot")
st.markdown("Type your message below and chat with the bot!")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Chat container (scrollable)
chat_container = st.container()

with chat_container:
    for sender, msg in st.session_state["messages"]:
        if sender == "user":
            st.markdown(f"""
            <div style="
                display:flex; justify-content:flex-end; margin:5px 0;">
                <div style="
                    background:#d1ffd1;
                    padding:10px 15px;
                    border-radius:15px 15px 0px 15px;
                    max-width:70%;
                    word-wrap:break-word;">
                    🧑 {msg}
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style="
                display:flex; justify-content:flex-start; margin:5px 0;">
                <div style="
                    background:#f1f1f1;
                    padding:10px 15px;
                    border-radius:15px 15px 15px 0px;
                    max-width:70%;
                    word-wrap:break-word;">
                    🤖 {msg}
                </div>
            </div>
            """, unsafe_allow_html=True)

# Callback function for sending messages
def submit_message():
    user_input = st.session_state["input"]
    if user_input.strip() != "":
        # Add user message
        st.session_state["messages"].append(("user", user_input))

        # Get bot response
        bot_response = chatbot_response(user_input)
        st.session_state["messages"].append(("bot", bot_response))

        # Clear input box
        st.session_state["input"] = ""

# Input box with callback
st.text_input("You:", key="input", on_change=submit_message)
