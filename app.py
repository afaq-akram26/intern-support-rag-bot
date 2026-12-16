import logging

import streamlit as st

from rag import Bot

st.set_page_config(page_title="Intern Support AI Bot", page_icon="🤖")
st.title("🤖 Intern Support AI Bot")


@st.cache_resource(show_spinner="Building the knowledge base...")
def get_bot():
    return Bot()


def show(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.write(source)


try:
    bot = get_bot()
except Exception as error:
    logging.exception("Startup failed")
    st.error(f"Could not build the knowledge base: {error}")
    st.stop()

if st.sidebar.button("Clear chat"):
    st.session_state.messages = []
messages = st.session_state.setdefault("messages", [])
for m in messages:
    show(m)

if question := st.chat_input("Ask about your internship"):
    show({"role": "user", "content": question})
    try:
        with st.spinner("Searching..."):
            reply, sources = bot.answer(question, messages)
        result = {"role": "assistant", "content": reply, "sources": sources}
        messages += [{"role": "user", "content": question}, result]
        show(result)
    except Exception as error:
        logging.exception("Request failed")
        st.error(f"Something went wrong: {error}")
