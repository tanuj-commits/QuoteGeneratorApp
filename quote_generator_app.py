# quote_generator_app.py
"""
Quote Generator (Streamlit + OpenAI Responses API)

- Uses the Responses API via the official OpenAI Python client:
  from openai import OpenAI
- The app asks the model to always output an "ASSUMPTIONS:" block first,
  then "QUOTE:" so the app can display assumptions and the quote.
"""

import streamlit as st
import os
import json
import re
from xml.sax.saxutils import escape as xml_escape

# NOTE: uses the modern OpenAI Python client
# pip install --upgrade openai streamlit
from openai import OpenAI

st.set_page_config(page_title="Quote Generator", layout="centered")

st.title("Quote Generator")
st.markdown(
    "Enter a short idea or phrase and choose length, type and mood. "
    "The app will ask the OpenAI Responses API to **clarify assumptions** and then generate a single philosophical quote."
)

# Sidebar: API key and model settings
st.sidebar.header("API Key & Settings (local / demo)")
api_key_input = st.sidebar.text_input(
    "OpenAI API key (kept only in session)", type="password",
    help="For local use paste your key here. For deployment, use Streamlit secrets or environment variables."
)

st.sidebar.markdown(
    "Prefer using an environment variable or `st.secrets` in production for better security."
)

model = st.sidebar.selectbox(
    "Model (Responses API)",
    options=["gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"], index=0,
    help="Pick a Responses-capable model. 'gpt-4o' is a good general default."
)

temperature = st.sidebar.slider("Creativity (temperature)", 0.0, 1.5, 0.8, 0.1)
# word_length will be an integer
st.sidebar.info("Responses API uses `max_output_tokens` to cap generation length.")

# Main inputs
st.header("Inputs")
user_input = st.text_area("User Input (text to inspire the quote)", height=120, placeholder="e.g. 'change, loss, resilience'")

length_words = st.number_input(
    "Desired length (words)",
    min_value=5, max_value=200, value=20, step=1,
    help="Approximate target length (words). The model will try to match this; the app enforces a soft limit."
)

quote_type = st.selectbox("Type of Quote", ["Motivational", "Demotivational"])
mood = st.text_input("Mood of the quote (short text)", placeholder="e.g. 'calm', 'angry', 'wistful'")

generate = st.button("Generate Quote")

# Helper functions
def count_words(text: str) -> int:
    return len([w for w in re.split(r"\s+", text.strip()) if w])

def trim_to_words(text: str, n: int) -> str:
    words = [w for w in re.split(r"\s+", text.strip()) if w]
    if len(words) <= n:
        return " ".join(words)
    trimmed = " ".join(words[:n]).rstrip(" ,.;:")
    return trimmed + "..."

def parse_assumptions_and_quote(raw: str):
    """
    Expecting model to return:
    ASSUMPTIONS:
    - ...
    - ...
    QUOTE:
    <the quote text here>
    """
    # Normalize line endings
    txt = raw.strip()
    # Try to split by markers
    assumptions = ""
    quote = ""
    # Case-insensitive search for markers
    m_ass = re.search(r"ASSUMPTIONS\s*:\s*(.*?)\n\s*QUOTE\s*:\s*(.*)", txt, flags=re.IGNORECASE | re.DOTALL)
    if m_ass:
        assumptions = m_ass.group(1).strip()
        quote = m_ass.group(2).strip()
    else:
        # fallback: look for "QUOTE:" marker only
        m_q = re.search(r"QUOTE\s*:\s*(.*)", txt, flags=re.IGNORECASE | re.DOTALL)
        if m_q:
            quote = m_q.group(1).strip()
            # everything before that is assumptions or preface
            pos = m_q.start()
            assumptions = txt[:pos].strip()
        else:
            # last resort: treat entire text as quote
            quote = txt
            assumptions = "(none provided)"
    return assumptions, quote

def make_xml(quote_text: str, qtype: str, mood_text: str) -> str:
    # Escape for XML
    q_escaped = xml_escape(quote_text)
    t_escaped = xml_escape(qtype)
    m_escaped = xml_escape(mood_text)
    return f'<quote type="{t_escaped}" mood="{m_escaped}">{q_escaped}</quote>'

def make_json(quote_text: str, qtype: str, mood_text: str, assumptions_text: str) -> str:
    obj = {
        "quote": quote_text,
        "type": qtype,
        "mood": mood_text,
        "assumptions": assumptions_text
    }
    return json.dumps(obj, ensure_ascii=False, indent=2)

# When generate pressed
if generate:
    if not user_input.strip():
        st.error("Please provide a short text in 'User Input' to inspire the quote.")
    else:
        # Acquire API key
        api_key = None
        # If user used env var (preferred), read it
        if api_key_input:
            api_key = api_key_input.strip()
        else:
            api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            st.error("No OpenAI API key found. Paste it in the sidebar or set OPENAI_API_KEY in your environment.")
        else:
            # Prepare prompt / instructions for Responses API
            # We instruct the model to always include ASSUMPTIONS and QUOTE markers for reliable parsing.
            instructions = (
                "You are a talented writer of short philosophical quotes. "
                "Always begin your response with a clearly labeled ASSUMPTIONS: section (bullet points or short lines) that lists any assumptions you made. "
                "If you require a clarification from the user, include a single line starting with 'CLARIFY:' inside ASSUMPTIONS. "
                "After ASSUMPTIONS, output a line 'QUOTE:' and then the requested single philosophical quote only. "
                "Do NOT include extra commentary beyond ASSUMPTIONS and QUOTE. "
                "Make the quote match the user's input parameters (type and mood) and target the requested word length approximately."
            )

            # Build the 'input' that gives the model specifics
            input_text = (
                f"Context: Create one philosophical quote.\n"
                f"User Input: {user_input}\n"
                f"Target length (words): {length_words}\n"
                f"Type: {quote_type}\n"
                f"Mood: {mood}\n\n"
                "Requirements:\n"
                "- The quote must be philosophical in tone and match the Type (Motivational/Demotivational) and Mood.\n"
                "- Target approximately the specified word count (±3 words). Keep it to one sentence if possible.\n"
                "- Begin with ASSUMPTIONS: then QUOTE: as described in instructions.\n"
            )

            # Create low-level OpenAI client and call Responses API
            try:
                st.info("Calling OpenAI Responses API...")
                client = OpenAI(api_key=api_key)

                # Map desired words to a rough token cap for max_output_tokens (soft)
                # Rough heuristic: tokens ~= words * 1.5 ; we multiply to give some margin
                max_output_tokens = max(60, int(length_words * 6))

                resp = client.responses.create(
                    model=model,
                    instructions=instructions,
                    input=input_text,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                )

                # The Python client exposes a convenient aggregated text property
                out_text = getattr(resp, "output_text", None)
                if out_text is None:
                    # fallback: try to extract from content
                    # Different client builds may store contents differently
                    # Try resp.output[0].content[0].text etc.
                    try:
                        out_items = resp.output
                        # Find any text content
                        combined = []
                        for item in out_items:
                            # item might be dict-like
                            if hasattr(item, "get"):
                                for k in ("content", "text"):
                                    if k in item:
                                        combined.append(str(item[k]))
                            else:
                                combined.append(str(item))
                        out_text = "\n".join(combined)
                    except Exception:
                        out_text = str(resp)

                assumptions_text, quote_text = parse_assumptions_and_quote(out_text)

                # Word-count enforcement (soft). If too long, trim and show note
                actual_words = count_words(quote_text)
                trimmed = False
                if actual_words > length_words + 3:
                    quote_text_trimmed = trim_to_words(quote_text, length_words)
                    trimmed = True
                else:
                    quote_text_trimmed = quote_text

                # Build formats
                plain = quote_text_trimmed
                xml = make_xml(plain, quote_type, mood)
                json_out = make_json(plain, quote_type, mood, assumptions_text)

                st.success("Quote generated")

                # Display outputs in tabs
                tab1, tab2, tab3 = st.tabs(["Plain Text", "XML", "JSON"])
                with tab1:
                    st.markdown("**Assumptions:**")
                    st.write(assumptions_text)
                    st.markdown("---")
                    st.subheader("Quote (Plain)")
                    st.write(plain)
                    st.download_button("Download .txt", plain, file_name="quote.txt")

                with tab2:
                    st.subheader("Quote (XML)")
                    st.code(xml, language="xml")
                    st.download_button("Download .xml", xml, file_name="quote.xml")

                with tab3:
                    st.subheader("Quote (JSON)")
                    st.code(json_out, language="json")
                    st.download_button("Download .json", json_out, file_name="quote.json")

                if trimmed:
                    st.warning(f"The generated quote was longer than {length_words} words and was trimmed to approximately {length_words} words.")

                # Show raw model output (optional)
                with st.expander("Show raw model output (for debugging)"):
                    st.text_area("Raw API output", value=out_text, height=240)

            except Exception as e:
                st.exception(f"OpenAI API request failed: {e}")
