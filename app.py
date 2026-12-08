import base64
import sys
import os
import time
import logging
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from threading import Lock
from utils.logger import setup_logging

from action_engine import ActionEngine, Catalog, OrderRepository
from conversation_runtime import ConversationRuntime, MAX_AUDIO_PAYLOAD, SpeechRecognitionBusy

logger = logging.getLogger(__name__)
APP_ROOT = Path(__file__).resolve().parent
_DEFAULT_SERVICE = object()
_startup_lock = Lock()
MAX_PRIVATE_AUDIO_BYTES = 4 * 1024 * 1024

# PIPELINE CONFIGURATION
ENABLE_ALGORITHMIC = True
ENABLE_SEMANTIC = True
ENABLE_LLM = True

MIN_CONFIDENCE = 0.5                                # Default Minimum confidence to accept intent
ALGORITHMIC_THRESHOLD = 0.65                        # Min confidence for algorithmic layer to skip next layers
SEMANTIC_THRESHOLD = 0.5                            # Min confidence for semantic layer to skip LLM layer

SEMANTIC_MODEL = "all-mpnet-base-v2"                # Options: "all-MiniLM-L6-v2"

LLM_MODEL = "llama3.2:3b-instruct-q4_K_M"           # Options: "gpt-oss:120b-cloud", "gemma3:4b-it-qat"

ENABLE_LOGGING = True
TEST_MODE = False

# TTS Configuration
TTS_MODEL = "tts_models/en/ljspeech/vits"
TTS_OUTPUT_DIR = "./static/audio"

# ASR Configuration
ASR_MODEL = "tiny.en"
ENABLE_AUDIO_PREPROCESSING = True                   # Noise reduction, Normalization, Silence trimming

def initialize_intent_recognizer():
    """Initialize intent recognizer with error handling"""
    try:
        from intentRecognizer import IntentRecognizer

        recognizer = IntentRecognizer(
            enable_logging=ENABLE_LOGGING,
            enable_algorithmic=ENABLE_ALGORITHMIC,
            enable_semantic=ENABLE_SEMANTIC,
            enable_llm=ENABLE_LLM,
            algorithmic_threshold=ALGORITHMIC_THRESHOLD,
            semantic_threshold=SEMANTIC_THRESHOLD,
            semantic_model=SEMANTIC_MODEL,
            llm_model=LLM_MODEL,
            device="auto", # "cuda" , "cpu" , "auto" (for semantic model)
            min_confidence=MIN_CONFIDENCE,
            test_mode=TEST_MODE
        )

        return recognizer

    except ValueError as e:
        logger.error(f"Intent Recognizer Configuration Error: {e}\n")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Intent Recognizer Initialization Error: {e}\n")
        sys.exit(1)

def initialize_tts_service():
    """Initialize TTS service with error handling"""
    try:
        from ttsModule import TTSService

        tts = TTSService(
            model_name=TTS_MODEL,
            device="auto", # "cuda" , "cpu" , "auto"
            enable_logging=ENABLE_LOGGING,
            output_dir=TTS_OUTPUT_DIR,
        )

        return tts

    except ImportError as e:
        logger.error(f"\nTTS Import Error: {e}")
        logger.error("Install with: pip install -r requirements.txt\n")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\nTTS Initialization Error: {e}\n")
        sys.exit(1)


def initialize_asr_service(*, log_transcripts=True):
    """Initialize ASR service with error handling"""
    try:
        from asrModule import ASRService

        asr = ASRService(
            model_size=ASR_MODEL,
            device="auto", # "cuda" , "cpu" , "auto"
            enable_logging=ENABLE_LOGGING and log_transcripts,
            enable_preprocessing=ENABLE_AUDIO_PREPROCESSING
        )

        return asr

    except ImportError as e:
        logger.error("\nASR Error: Dependencies not installed")
        logger.error("Install with: pip install openai-whisper")
        if ENABLE_AUDIO_PREPROCESSING:
            logger.info("For preprocessing: pip install librosa soundfile noisereduce\n")
        sys.exit(1)
    except Exception as e:
        logger.error(f"\nASR Initialization Error: {e}\n")
        sys.exit(1)


def perform_system_warmup(intent_recognizer, tts_service, *, private_audio=False):
    """Warm up Local LLM and TTS components to eliminate cold start latency"""

    logger.info("Performing system warmup")
    warmup_start = time.time()

    if intent_recognizer:
        try:
            if ENABLE_LLM and not LLM_MODEL.endswith('-cloud'):
                intent_recognizer.recognize_intent("sample text", [])
        except Exception as e:
            logger.warning(f"Warning: Intent recognizer warmup query failed: {e}")

    if tts_service:
        try:
            if private_audio:
                generate_tts_audio(tts_service, "System warmup", private=True)
            else:
                warmup_audio = tts_service.generate_speech("System warmup", output_filename="warmup.wav")
                if warmup_audio and os.path.exists(warmup_audio):
                    os.unlink(warmup_audio)
        except Exception as e:
            logger.warning(f"\nWarning: TTS warmup failed: {e}")

    total_warmup_time = time.time() - warmup_start
    if intent_recognizer:
        intent_recognizer.reset_statistics()
    if tts_service:
        tts_service.reset_statistics()
    logger.info(f"Total System Warm-up Time: {total_warmup_time:.2f}s")

def generate_tts_audio(tts, response, *, private=False):
    """Generate either connection-only audio or a legacy static WAV URL."""
    if not (tts and response):
        return None

    try:
        if private:
            temp_root = Path(gettempdir()).resolve()
            if temp_root.is_relative_to((APP_ROOT / "static").resolve()):
                return None
            with TemporaryDirectory(dir=temp_root, prefix="voice-assistant-audio-") as directory:
                path = Path(directory) / "response.wav"
                if tts.generate_speech(text=response, output_filename=str(path)):
                    with path.open("rb") as audio:
                        data = audio.read(MAX_PRIVATE_AUDIO_BYTES + 1)
                    if 0 < len(data) <= MAX_PRIVATE_AUDIO_BYTES:
                        return "data:audio/wav;base64," + base64.b64encode(data).decode("ascii")
            return None
        audio_filename = f"response_{int(time.time() * 1000)}.wav"
        audio_path = tts.generate_speech(text=response, output_filename=audio_filename)

        if audio_path:
            return f"/static/audio/{audio_filename}"
    except Exception:
        logger.warning("TTS generation failed")

    return None

def _statistics(intent_recognizer, tts_service, asr_service):
    stats = intent_recognizer.get_statistics()

    stats.pop('intent_distribution', None)
    stats.pop('average_confidence', None)

    if tts_service:
        stats['tts'] = tts_service.get_statistics()

    if asr_service:
        stats['asr'] = asr_service.get_statistics()

    organized = {
        "overview": {
            "total_queries": stats.pop('total_queries_processed', 0),
            "pipeline": stats.pop('pipeline_configuration', {}),
            "layer_usage": stats.pop('layer_usage', {})
        },
        "layers": {k: v for k, v in stats.items() if k.endswith('_layer')},
        "services": {k: v for k, v in stats.items() if k in ['tts', 'asr']}
    }

    organized['layers'].get('algorithmic_layer', {}).pop('patterns_evaluated', None)

    return organized


def _action_engine_enabled(environ):
    value = environ.get("ACTION_ENGINE_ENABLED", "false").strip().lower()
    if value in ("true", "1"):
        return True
    if value in ("false", "0"):
        return False
    raise ValueError("ACTION_ENGINE_ENABLED must be true, false, 1, or 0")


def _order_database_path(environ):
    raw = environ.get("ACTION_ENGINE_DB_PATH", ".action-engine/orders.sqlite3").strip()
    if not raw or raw == ":memory:":
        raise ValueError("ACTION_ENGINE_DB_PATH must identify a database file")
    path = (APP_ROOT / Path(raw).expanduser()).resolve()
    private_directory = APP_ROOT / ".action-engine"
    if path.is_relative_to((APP_ROOT / "static").resolve()):
        raise ValueError("The action engine database must be outside static/")
    if path.is_relative_to(APP_ROOT) and not path.is_relative_to(private_directory):
        raise ValueError("Use .action-engine/ for a database inside the repository")
    if path.is_dir() or path == private_directory:
        raise ValueError("ACTION_ENGINE_DB_PATH must identify a database file")
    return path


def create_app(
    *, environ=None, recognizer=None,
    tts_service=_DEFAULT_SERVICE, asr_service=_DEFAULT_SERVICE, warmup=False,
):
    """Build the Socket.IO app with optional injected services for model-free tests."""
    from flask import Flask, abort, jsonify, request
    from flask_cors import CORS
    from flask_socketio import SocketIO

    if environ is None:
        from dotenv import load_dotenv

        load_dotenv()
        environ = os.environ

    secret_key = environ.get("SECRET_KEY")
    if not secret_key:
        raise ValueError("SECRET_KEY must be set in .env")
    enabled = _action_engine_enabled(environ)
    engine = None
    if enabled:
        if not ENABLE_LLM or TEST_MODE:
            raise ValueError("The action engine requires LLM response generation")
        path = _order_database_path(environ)
        path.parent.mkdir(parents=True, exist_ok=True)
        engine = ActionEngine(Catalog(), OrderRepository(path))

    app = Flask(__name__, static_folder='static', static_url_path='/static')
    app.config.update(SECRET_KEY=secret_key, ACTION_ENGINE_ENABLED=enabled)
    # The enabled runtime uses native locks and blocking model/SQLite calls.
    socketio = SocketIO(
        app, async_mode="threading" if enabled else None, max_http_buffer_size=MAX_AUDIO_PAYLOAD,
        cors_allowed_origins=None if enabled else "*", manage_session=False,
    )
    if not enabled:
        CORS(app)
    else:
        @app.before_request
        def restrict_static_files():
            if request.endpoint == "static":
                static_root = Path(app.static_folder).resolve()
                path = (static_root / request.view_args["filename"]).resolve()
                if not path.is_relative_to(static_root):
                    abort(404)

    if recognizer is None:
        recognizer = initialize_intent_recognizer()
    if tts_service is _DEFAULT_SERVICE:
        tts_service = initialize_tts_service()
    if asr_service is _DEFAULT_SERVICE:
        # The ASR service can log a preview before turn text has been redacted.
        asr_service = initialize_asr_service(log_transcripts=not enabled)
    if warmup:
        perform_system_warmup(recognizer, tts_service, private_audio=enabled)

    asr_lock = Lock()
    tts_lock = Lock()

    def transcribe(audio):
        if not enabled:
            return asr_service.transcribe_audio_data(audio)
        if not asr_lock.acquire(blocking=False):
            raise SpeechRecognitionBusy
        try:
            return asr_service.transcribe_audio_data(audio)
        finally:
            asr_lock.release()

    def speak(response):
        if not enabled:
            return generate_tts_audio(tts_service, response)
        if not tts_lock.acquire(blocking=False):
            return None
        try:
            return generate_tts_audio(tts_service, response, private=True)
        finally:
            tts_lock.release()

    def emit_to_connection(event, payload, sid):
        socketio.emit(event, payload, to=sid)

    runtime = ConversationRuntime(
        recognizer.recognize_intent, transcribe if asr_service else None, speak, emit_to_connection, engine
    )

    @socketio.on("connect")
    def handle_connect(auth=None):
        runtime.connect(request.sid)

    @socketio.on("disconnect")
    def handle_disconnect(reason=None):
        runtime.disconnect(request.sid)

    def handler(event):
        def receive(payload=None, *extra):
            return runtime.handle(request.sid, event, [] if extra else payload)
        return receive

    for event in ("voice_input", "text_input", "clear_history", "confirm_checkout", "cancel_checkout"):
        socketio.on_event(event, handler(event))

    @app.route("/")
    def index():
        return app.send_static_file("index.html")

    @app.route("/statistics")
    def get_statistics():
        return jsonify(_statistics(recognizer, tts_service, asr_service))

    return app


def __getattr__(name):
    """Preserve module-level app/socketio entry points without eager model imports."""
    if name not in ("app", "socketio"):
        raise AttributeError(name)
    with _startup_lock:
        if name not in globals():
            application = create_app(warmup=True)
            globals().update(app=application, socketio=application.extensions["socketio"])
        return globals()[name]


if __name__ == "__main__":
    setup_logging(level=logging.INFO)
    warnings.filterwarnings("ignore", category=UserWarning, module="jieba")
    warnings.filterwarnings("ignore", message=".*is deprecated.*")
    app = create_app(warmup=True)
    socketio = app.extensions["socketio"]
    if app.config["ACTION_ENGINE_ENABLED"]:
        socketio.run(app, host="127.0.0.1", port=5000, allow_unsafe_werkzeug=True)
    else:
        socketio.run(app, debug=True, host="0.0.0.0", port=5000, log_output=True)
