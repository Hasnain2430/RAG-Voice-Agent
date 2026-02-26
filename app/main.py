"""Main Streamlit application for RAG Voice Agent."""

import streamlit as st
import time
import warnings
warnings.filterwarnings("ignore")

from app.utils.config import Config


def init_session_state():
    """Initialize session state variables."""
    if "conversation_history" not in st.session_state:
        st.session_state.conversation_history = []
    if "is_processing" not in st.session_state:
        st.session_state.is_processing = False
    if "rag_pipeline" not in st.session_state:
        st.session_state.rag_pipeline = None
    if "tts_service" not in st.session_state:
        st.session_state.tts_service = None
    if "last_responses" not in st.session_state:
        st.session_state.last_responses = None
    if "audio_playing" not in st.session_state:
        st.session_state.audio_playing = None
    if "last_query" not in st.session_state:
        st.session_state.last_query = None
    if "voice_query" not in st.session_state:
        st.session_state.voice_query = None
    if "query_input" not in st.session_state:
        st.session_state.query_input = ""
    if "last_tts_audio" not in st.session_state:
        st.session_state.last_tts_audio = {}


def get_rag_pipeline():
    """Get or initialize the RAG pipeline."""
    if st.session_state.rag_pipeline is None:
        from app.services.rag_pipeline import RAGPipeline
        st.session_state.rag_pipeline = RAGPipeline()
        st.session_state.rag_pipeline.initialize()
    return st.session_state.rag_pipeline


def get_tts_service():
    """Get or initialize the TTS service."""
    if st.session_state.tts_service is None:
        from app.services.text_to_speech import TextToSpeechService
        st.session_state.tts_service = TextToSpeechService()
    return st.session_state.tts_service


def render_header():
    """Render the application header."""
    st.set_page_config(
        page_title="RAG Voice Agent",
        page_icon="🤖",
        layout="wide",
    )

    st.title("🤖 RAG Voice Agent")
    st.markdown(
        """
        Ask questions and get answers from your knowledge base!
        This agent uses RAG (Retrieval-Augmented Generation) with
        multi-model comparison.

        **Powered by:** Gemini | Kimi | DeepSeek
        """
    )
    st.divider()


def check_api_keys():
    """Check if all required API keys are configured."""
    config = Config()
    validation = config.validate()

    # At minimum, we need Pinecone and at least one LLM
    if not validation["pinecone"]:
        st.error("Missing Pinecone API key. Please configure it in your .env file.")
        return False

    if not any([validation["gemini"], validation["kimi"], validation["deepseek"]]):
        st.error("At least one LLM API key is required (Gemini, Kimi, or DeepSeek).")
        return False

    # Show warnings for missing optional keys
    missing = [k for k, v in validation.items() if not v and k != "pinecone"]
    if missing:
        st.warning(f"Some LLMs unavailable (missing keys): {', '.join(missing)}")

    return True


def get_stt_service():
    """Get or initialize the STT service."""
    from app.services.speech_to_text import get_stt_service as _get
    return _get()


def _single_box_voice_component():
    """One box: type or speak (live transcription in same box), then Ask. Uses Streamlit v2 component if available."""
    try:
        comp = st.components.v2.component
    except AttributeError:
        return None
    HTML = """
    <div class="voice-box">
      <div class="voice-row">
        <textarea id="qinput" rows="3" placeholder="Type or click the mic and speak — text appears here as you talk."></textarea>
      </div>
      <div class="voice-row buttons">
        <button type="button" id="micBtn">🎤 Speak</button>
        <button type="button" id="askBtn">🔍 Ask</button>
      </div>
    </div>
    """
    CSS = """
    .voice-box { font-family: inherit; }
    .voice-row { margin-bottom: 8px; }
    #qinput { width: 100%; padding: 10px; border-radius: 8px; border: 1px solid #ccc; font-size: 1rem; resize: vertical; box-sizing: border-box; }
    .buttons { display: flex; gap: 8px; }
    #micBtn, #askBtn { padding: 8px 16px; border-radius: 8px; cursor: pointer; font-size: 1rem; }
    #micBtn { background: #f0f0f0; border: 1px solid #ccc; }
    #askBtn { background: #ff4b4b; color: white; border: none; }
    """
    JS = r"""
    export default function(component) {
      const { setTriggerValue, parentElement } = component;
      const input = parentElement.querySelector('#qinput');
      const micBtn = parentElement.querySelector('#micBtn');
      const askBtn = parentElement.querySelector('#askBtn');
      if (!input || !micBtn || !askBtn) return;
      const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SpeechRecognition) {
        micBtn.textContent = '🎤 (Unsupported)';
        micBtn.disabled = true;
      } else {
        const recognition = new SpeechRecognition();
        recognition.continuous = true;
        recognition.interimResults = true;
        recognition.lang = 'en-US';
        let finalText = '';
        recognition.onresult = function(e) {
          let interim = '';
          for (let i = e.resultIndex; i < e.results.length; i++) {
            var t = e.results[i][0].transcript;
            if (e.results[i].isFinal) finalText += t;
            else interim += t;
          }
          input.value = (finalText + interim).trim();
        };
        recognition.onstart = function() { finalText = input.value.trim() + (input.value.trim() ? ' ' : ''); };
        let listening = false;
        micBtn.onclick = function() {
          if (listening) {
            recognition.stop();
            micBtn.textContent = '🎤 Speak';
          } else {
            input.value = '';
            finalText = '';
            recognition.start();
            micBtn.textContent = '⏹ Stop';
          }
          listening = !listening;
        };
        recognition.onend = function() { listening = false; micBtn.textContent = '🎤 Speak'; };
      }
      askBtn.onclick = function() {
        const text = (input.value || '').trim();
        if (text) setTriggerValue('submit', text);
      };
    }
    """
    try:
        voice_box = comp("voice_question_box", html=HTML, css=CSS, js=JS)
        return voice_box
    except Exception:
        return None


def render_voice_input():
    """Single question entry: ONE box for type + live voice (or fallback to one box + mic)."""
    st.subheader("🎤 Ask a Question")

    # Try v2 component: one box with live transcription + Ask
    try:
        voice_comp = _single_box_voice_component()
        if voice_comp is not None:
            result = voice_comp(on_submit_change=lambda: None)
            if getattr(result, "submit", None):
                return str(result.submit).strip()
    except Exception:
        pass

    # Fallback: one text input + Ask; mic below fills that same box (no second box)
    col1, col2 = st.columns([4, 1])
    with col1:
        user_query = st.text_input(
            "Question",
            placeholder="Type here or use the mic below — then click Ask.",
            key="query_input",
            label_visibility="collapsed",
        )
    with col2:
        submit_button = st.button("🔍 Ask", type="primary", use_container_width=True)

    st.caption("Or click the mic, speak, then stop — your words will appear in the box above.")
    try:
        from audio_recorder_streamlit import audio_recorder
        audio_bytes = audio_recorder(text="🎤 Speak", pause_threshold=2.0, sample_rate=16000, icon_size="2x")
        if audio_bytes:
            with st.spinner("Transcribing…"):
                stt = get_stt_service()
                result = stt.transcribe(audio_bytes)
                if result.error:
                    st.error(f"Transcription error: {result.error}")
                elif result.text and result.text.strip():
                    st.session_state["query_input"] = result.text.strip()
                    st.rerun()
                else:
                    st.warning("No speech detected. Try again.")
    except Exception as e:
        st.caption(f"Voice unavailable: {e}")

    with st.expander("💡 Sample Questions", expanded=False):
        sample_questions = [
            "What are the tuition fees for Year 7?",
            "What curriculum does the school follow?",
            "Does the school offer IB programme?",
            "What sports facilities are available?",
            "What is the school's phone number?",
            "How do I apply for admission?",
            "What extracurricular activities are offered?",
        ]
        cols = st.columns(2)
        for i, q in enumerate(sample_questions):
            with cols[i % 2]:
                if st.button(q, key=f"sample_{i}", use_container_width=True):
                    return q

    return user_query.strip() if submit_button and user_query and user_query.strip() else None


def play_audio(audio_data: bytes, label: str = ""):
    """Play audio using Streamlit's native player (reliable playback)."""
    if audio_data:
        st.audio(audio_data, format="audio/mp3", autoplay=True)


def render_response_card(
    model_name: str,
    response,
    color: str,
    tts_service,
    card_key_prefix: str = "",
    pre_generated_audio: bytes | None = None,
):
    """Render a single response card. Uses pre_generated_audio if set so Listen plays instantly."""
    emoji_map = {"Gemini": "🔵", "Kimi": "🟣", "DeepSeek": "🟢"}
    emoji = emoji_map.get(model_name, "⚪")

    st.markdown(f"### {emoji} {model_name}")

    if response is None:
        st.info("Not configured")
        return

    if response.error:
        st.error(f"Error: {response.error[:100]}...")
        st.caption(f"⏱️ Time: {response.response_time:.2f}s")
        return

    # Display response
    st.markdown(response.response_text)
    st.caption(f"⏱️ Response time: {response.response_time:.2f}s")

    # Listen: play pre-generated audio immediately (no spinner)
    tts_key = f"tts_{card_key_prefix}_{model_name}"
    if st.button(f"🔊 Listen", key=tts_key):
        audio_to_play = pre_generated_audio
        if not audio_to_play:
            tts_result = tts_service.synthesize_to_bytes(response.response_text)
            if tts_result.error:
                st.error(f"TTS Error: {tts_result.error}")
            else:
                audio_to_play = tts_result.audio_data
        if audio_to_play:
            play_audio(audio_to_play, model_name)


def render_responses(query: str):
    """Render the 3-column response layout."""
    st.subheader("📝 Responses")
    st.markdown(f"**Your question:** {query}")
    st.divider()

    # Get services
    pipeline = get_rag_pipeline()
    tts = get_tts_service()

    # Create placeholders for real-time updates
    col1, col2, col3 = st.columns(3)

    with col1:
        gemini_placeholder = st.empty()
        gemini_placeholder.markdown("### 🔵 Gemini\n⏳ Processing...")

    with col2:
        kimi_placeholder = st.empty()
        kimi_placeholder.markdown("### 🟣 Kimi\n⏳ Processing...")

    with col3:
        deepseek_placeholder = st.empty()
        deepseek_placeholder.markdown("### 🟢 DeepSeek\n⏳ Processing...")

    # Execute RAG query
    start_time = time.time()

    with st.spinner("Retrieving context and querying LLMs..."):
        result = pipeline.query(query)

    total_time = time.time() - start_time

    # Store for conversation history and for re-display on rerun (e.g. when clicking Listen)
    st.session_state.last_responses = result
    st.session_state.last_query = query

    # Pre-generate TTS for all three responses so "Listen" plays instantly (no spinner)
    with st.spinner("Preparing audio..."):
        tts_audio = {}
        for model_name, resp in [
            ("Gemini", result.llm_responses.gemini),
            ("Kimi", result.llm_responses.kimi),
            ("DeepSeek", result.llm_responses.deepseek),
        ]:
            if resp and not resp.error and resp.response_text:
                r = tts.synthesize_to_bytes(resp.response_text)
                if r.audio_data:
                    tts_audio[model_name] = r.audio_data
        st.session_state.last_tts_audio = tts_audio

    # Update columns with results
    with col1:
        gemini_placeholder.empty()
        with col1:
            render_response_card(
                "Gemini", result.llm_responses.gemini, "blue", tts, "resp",
                pre_generated_audio=st.session_state.last_tts_audio.get("Gemini"),
            )

    with col2:
        kimi_placeholder.empty()
        with col2:
            render_response_card(
                "Kimi", result.llm_responses.kimi, "purple", tts, "resp",
                pre_generated_audio=st.session_state.last_tts_audio.get("Kimi"),
            )

    with col3:
        deepseek_placeholder.empty()
        with col3:
            render_response_card(
                "DeepSeek", result.llm_responses.deepseek, "green", tts, "resp",
                pre_generated_audio=st.session_state.last_tts_audio.get("DeepSeek"),
            )

    # Show retrieval info
    st.divider()
    with st.expander("📊 Query Statistics", expanded=False):
        st.markdown(f"""
        - **Context chunks retrieved:** {len(result.context_chunks)}
        - **Retrieval time:** {result.retrieval_time:.2f}s
        - **Total time:** {result.total_time:.2f}s
        """)

        # Show sources
        if result.context_metadata:
            st.markdown("**Sources used:**")
            for i, meta in enumerate(result.context_metadata[:3], 1):
                st.markdown(f"{i}. {meta.get('title', 'Unknown')} ({meta.get('section', '')})")

    # Add to conversation history
    best_response = result.llm_responses.get_fastest_response()
    if best_response and not best_response.error:
        st.session_state.conversation_history.append({
            "role": "user",
            "content": query
        })
        st.session_state.conversation_history.append({
            "role": "assistant",
            "model": best_response.model_name,
            "content": best_response.response_text
        })


def render_response_cards_only(query: str, result):
    """Render the 3-column response layout from stored result (no RAG run). Keeps UI when user clicks Listen."""
    st.subheader("📝 Responses")
    st.markdown(f"**Your question:** {query}")
    st.divider()

    tts = get_tts_service()
    tts_audio = st.session_state.get("last_tts_audio") or {}
    col1, col2, col3 = st.columns(3)

    with col1:
        render_response_card(
            "Gemini", result.llm_responses.gemini, "blue", tts, "resp",
            pre_generated_audio=tts_audio.get("Gemini"),
        )

    with col2:
        render_response_card(
            "Kimi", result.llm_responses.kimi, "purple", tts, "resp",
            pre_generated_audio=tts_audio.get("Kimi"),
        )

    with col3:
        render_response_card(
            "DeepSeek", result.llm_responses.deepseek, "green", tts, "resp",
            pre_generated_audio=tts_audio.get("DeepSeek"),
        )

    st.divider()
    with st.expander("📊 Query Statistics", expanded=False):
        st.markdown(f"""
        - **Context chunks retrieved:** {len(result.context_chunks)}
        - **Retrieval time:** {result.retrieval_time:.2f}s
        - **Total time:** {result.total_time:.2f}s
        """)
        if result.context_metadata:
            st.markdown("**Sources used:**")
            for i, meta in enumerate(result.context_metadata[:3], 1):
                st.markdown(f"{i}. {meta.get('title', 'Unknown')} ({meta.get('section', '')})")


def render_conversation_history():
    """Render the conversation history section."""
    if st.session_state.conversation_history:
        with st.expander("📜 Conversation History", expanded=False):
            for i, turn in enumerate(st.session_state.conversation_history):
                if turn["role"] == "user":
                    st.markdown(f"**🧑 You:** {turn['content']}")
                else:
                    model = turn.get('model', 'Assistant')
                    st.markdown(f"**🤖 {model}:** {turn['content'][:200]}...")
                if i < len(st.session_state.conversation_history) - 1:
                    st.divider()

            if st.button("🗑️ Clear History"):
                st.session_state.conversation_history = []
                pipeline = get_rag_pipeline()
                pipeline.clear_memory()
                st.rerun()


def render_sidebar():
    """Render the sidebar with settings."""
    with st.sidebar:
        st.header("⚙️ Settings")

        # Voice selection
        st.subheader("🔊 Voice Settings")
        from app.services.text_to_speech import AVAILABLE_VOICES
        voice = st.selectbox(
            "TTS Voice:",
            options=list(AVAILABLE_VOICES.keys()),
            format_func=lambda x: AVAILABLE_VOICES[x],
            index=0
        )
        tts = get_tts_service()
        tts.set_voice(voice)

        st.divider()

        # API Status
        st.subheader("🔌 API Status")
        config = Config()
        validation = config.validate()

        for api, status in validation.items():
            icon = "✅" if status else "❌"
            st.markdown(f"{icon} {api.capitalize()}")

        st.divider()

        # About
        st.subheader("ℹ️ About")
        st.markdown("""
        **RAG Voice Agent**

        An AI-powered assistant that uses:

        - 🔍 **RAG** for accurate retrieval
        - 🤖 **3 LLMs** for diverse responses
        - 🔊 **TTS** for voice output
        """)


def main():
    """Main application entry point."""
    render_header()
    init_session_state()

    # Check API keys
    if not check_api_keys():
        st.stop()

    # Render sidebar
    render_sidebar()

    # Voice/Text input
    query = render_voice_input()

    # Process new query and show responses; or re-show last responses (so Listen doesn't clear the page)
    if query:
        render_responses(query)
    elif st.session_state.get("last_query") and st.session_state.get("last_responses"):
        render_response_cards_only(
            st.session_state.last_query,
            st.session_state.last_responses
        )

    # Show conversation history
    render_conversation_history()

    # Footer
    st.divider()
    st.caption(
        "RAG Voice Agent | "
        "Powered by Gemini, Kimi, and DeepSeek"
    )


if __name__ == "__main__":
    main()
