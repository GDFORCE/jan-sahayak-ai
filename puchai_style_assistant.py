"""
Puch.ai-Style WhatsApp Voice AI Assistant
==========================================
Complete WhatsApp integration where users:
1. Save your WhatsApp number as contact
2. Send voice messages naturally
3. Get AI voice responses back
4. No apps, no installation - just WhatsApp!
"""

from flask import Flask, request, jsonify
import os
from dotenv import load_dotenv
from twilio.rest import Client
import requests
from groq import Groq
import sarvamai
import base64
import re
import unicodedata
import numpy as np
import tempfile
import wave
from collections import defaultdict
from datetime import datetime
from rich.console import Console

load_dotenv()
console = Console()

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
app = Flask(__name__)

# API Clients
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_WHATSAPP_NUMBER = os.getenv("TWILIO_WHATSAPP_NUMBER")

# For hosting audio files publicly (required for WhatsApp)
NGROK_URL = os.getenv("NGROK_URL", "")  # Your public URL

groq_client = Groq(api_key=GROQ_API_KEY)
tts_client = sarvamai.SarvamAI(api_subscription_key=SARVAM_API_KEY)
twilio_client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN) if TWILIO_ACCOUNT_SID else None

# User conversation storage
user_conversations = defaultdict(list)

# --------------------------------------------------
# SYSTEM PROMPT (PUCH.AI STYLE)
# --------------------------------------------------
CORE_PROMPT = """You are a friendly AI assistant on WhatsApp, like Puch AI.

PERSONALITY:
- Warm, helpful, and conversational
- Like talking to a smart friend
- Natural and casual, not robotic

RULES:
1. Answer in the SAME language the user speaks
2. Keep responses SHORT (2-3 sentences max) - this is WhatsApp!
3. Be helpful and friendly
4. Use simple, everyday language
5. No long explanations unless asked
6. For greetings, be warm and welcoming

LANGUAGES: Hindi, Telugu, Tamil, Kannada, Malayalam, Bengali, Gujarati, Punjabi, Marathi, English

Examples:
User (Hindi voice): "नमस्ते"
You: "नमस्ते! मैं आपकी मदद के लिए यहाँ हूँ। आज मैं आपके लिए क्या कर सकता हूँ?"

User (English voice): "What's the weather today?"
You: "I don't have live weather data, but I can help with other things! What would you like to know?"

User (Tamil voice): "வணக்கம்"
You: "வணக்கம்! எப்படி உதவ முடியும்?"
"""

# --------------------------------------------------
# LANGUAGE DETECTION
# --------------------------------------------------
def detect_language(text: str) -> str:
    """Detect language from text"""
    scripts = {
        "hi-IN": 0, "ta-IN": 0, "te-IN": 0, "kn-IN": 0,
        "ml-IN": 0, "bn-IN": 0, "gu-IN": 0, "pa-IN": 0,
        "mr-IN": 0, "en-IN": 0
    }
    
    for ch in text:
        code = ord(ch)
        if 0x0900 <= code <= 0x097F: scripts["hi-IN"] += 1
        elif 0x0B80 <= code <= 0x0BFF: scripts["ta-IN"] += 1
        elif 0x0C00 <= code <= 0x0C7F: scripts["te-IN"] += 1
        elif 0x0C80 <= code <= 0x0CFF: scripts["kn-IN"] += 1
        elif 0x0D00 <= code <= 0x0D7F: scripts["ml-IN"] += 1
        elif 0x0980 <= code <= 0x09FF: scripts["bn-IN"] += 1
        elif 0x0A80 <= code <= 0x0AFF: scripts["gu-IN"] += 1
        elif 0x0A00 <= code <= 0x0A7F: scripts["pa-IN"] += 1
        elif (0x41 <= code <= 0x5A) or (0x61 <= code <= 0x7A): scripts["en-IN"] += 1
    
    detected = max(scripts.items(), key=lambda x: x[1])
    return "hi-IN" if detected[0] in ["hi-IN", "mr-IN"] else detected[0] if detected[1] > 0 else "en-IN"

# --------------------------------------------------
# VOICE MAP
# --------------------------------------------------
VOICE_MAP = {
    "hi-IN": "anushka", "ta-IN": "vidya", "te-IN": "manisha",
    "kn-IN": "arya", "ml-IN": "vidya", "bn-IN": "anushka",
    "gu-IN": "abhilash", "pa-IN": "hitesh", "mr-IN": "anushka",
    "en-IN": "anushka", "od-IN": "manisha"
}

# --------------------------------------------------
# TEXT SANITIZATION
# --------------------------------------------------
def sanitize_for_tts(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\u200b\u200c\u200d\u00a0\ufeff]", " ", text)
    text = text.replace(""", '"').replace(""", '"')
    text = text.replace("'", "'").replace("'", "'")
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"_{1,2}(.+?)_{1,2}", r"\1", text)
    text = re.sub(r"^[\s]*[-•*]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# --------------------------------------------------
# TRANSCRIBE AUDIO
# --------------------------------------------------
def transcribe_audio(audio_url: str) -> tuple:
    """Download and transcribe audio from WhatsApp"""
    try:
        # Download audio
        response = requests.get(audio_url, auth=(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN))
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as temp_file:
            temp_file.write(response.content)
            temp_path = temp_file.name
        
        # Transcribe with Whisper
        with open(temp_path, "rb") as audio_file:
            transcription = groq_client.audio.transcriptions.create(
                file=audio_file,
                model="whisper-large-v3-turbo",
                response_format="text",
                temperature=0.0
            )
        
        os.unlink(temp_path)
        
        text = transcription.strip()
        language = detect_language(text)
        
        return text, language
    
    except Exception as e:
        console.print(f"❌ Transcription error: {e}", style="red")
        return None, None

# --------------------------------------------------
# GENERATE AI RESPONSE
# --------------------------------------------------
def generate_response(user_text: str, user_id: str, language: str) -> str:
    """Generate AI response using LLM"""
    try:
        # Get conversation history
        conversation = user_conversations[user_id]
        conversation.append({"role": "user", "content": user_text})
        
        # Limit history
        if len(conversation) > 10:
            conversation = conversation[-10:]
            user_conversations[user_id] = conversation
        
        # Build messages
        messages = [
            {"role": "system", "content": CORE_PROMPT}
        ] + conversation[-6:]
        
        # Generate response
        completion = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.5,
            max_tokens=150  # Short for WhatsApp
        )
        
        ai_text = completion.choices[0].message.content.strip()
        
        # Add to conversation
        conversation.append({"role": "assistant", "content": ai_text})
        
        return sanitize_for_tts(ai_text)
    
    except Exception as e:
        console.print(f"❌ LLM error: {e}", style="red")
        return None

# --------------------------------------------------
# GENERATE VOICE MESSAGE
# --------------------------------------------------
def generate_voice(text: str, language: str) -> str:
    """Generate voice message and save as file"""
    try:
        voice = VOICE_MAP.get(language, "anushka")
        
        # Generate speech
        speech = tts_client.text_to_speech.convert(
            text=text,
            target_language_code=language,
            speaker=voice,
            pace=0.95,
            pitch=0.0,
            loudness=1.0,
            speech_sample_rate=24000,
            enable_preprocessing=True
        )
        
        # Combine audio
        audio_chunks = []
        for b64_audio in speech.audios:
            audio_bytes = base64.b64decode(b64_audio)
            audio_np = np.frombuffer(audio_bytes, dtype=np.int16)
            audio_chunks.append(audio_np)
        
        full_audio = np.concatenate(audio_chunks)
        
        # Save as file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"voice_{timestamp}.wav"
        filepath = os.path.join("static/audio", filename)
        
        os.makedirs("static/audio", exist_ok=True)
        
        with wave.open(filepath, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(24000)
            wf.writeframes(full_audio.tobytes())
        
        return filepath
    
    except Exception as e:
        console.print(f"❌ TTS error: {e}", style="red")
        return None

# --------------------------------------------------
# SEND WHATSAPP VOICE MESSAGE
# --------------------------------------------------
def send_voice_message(to_number: str, audio_path: str, text_caption: str = None):
    """Send voice message back to user"""
    try:
        # Create public URL for audio
        public_url = f"{NGROK_URL}/{audio_path}"
        
        message = twilio_client.messages.create(
            from_=TWILIO_WHATSAPP_NUMBER,
            to=to_number,
            media_url=[public_url],
            body=text_caption or ""
        )
        
        console.print(f"✅ Sent voice to {to_number}: {message.sid}")
        return True
    
    except Exception as e:
        console.print(f"❌ Send failed: {e}", style="red")
        return False

# --------------------------------------------------
# SEND TEXT MESSAGE
# --------------------------------------------------
def send_text_message(to_number: str, text: str):
    """Send text message"""
    try:
        message = twilio_client.messages.create(
            from_=TWILIO_WHATSAPP_NUMBER,
            to=to_number,
            body=text
        )
        console.print(f"✅ Sent text to {to_number}")
        return True
    except Exception as e:
        console.print(f"❌ Send failed: {e}", style="red")
        return False

# --------------------------------------------------
# MAIN WEBHOOK - PUCH.AI STYLE
# --------------------------------------------------
@app.route("/webhook", methods=["POST"])
def whatsapp_webhook():
    """
    Main webhook - handles all WhatsApp messages
    Like Puch.ai - users just send voice messages and get responses!
    """
    try:
        from_number = request.form.get("From")
        num_media = int(request.form.get("NumMedia", 0))
        message_body = request.form.get("Body", "")
        
        console.print(f"\n{'='*60}")
        console.print(f"📱 Message from: {from_number}")
        
        # Handle voice messages
        if num_media > 0:
            media_url = request.form.get("MediaUrl0")
            media_type = request.form.get("MediaContentType0")
            
            if "audio" in media_type:
                console.print(f"🎤 Voice message received")
                
                # Step 1: Transcribe
                user_text, language = transcribe_audio(media_url)
                
                if not user_text:
                    send_text_message(from_number, "Sorry, I couldn't understand that. Please try again! 🎤")
                    return jsonify({"status": "error"})
                
                console.print(f"👤 User said: {user_text}")
                console.print(f"🌐 Language: {language}")
                
                # Step 2: Generate AI response
                ai_text = generate_response(user_text, from_number, language)
                
                if not ai_text:
                    send_text_message(from_number, "Sorry, something went wrong. Try again!")
                    return jsonify({"status": "error"})
                
                console.print(f"🤖 AI says: {ai_text}")
                
                # Step 3: Generate voice
                audio_path = generate_voice(ai_text, language)
                
                if not audio_path:
                    # Fallback to text
                    send_text_message(from_number, ai_text)
                    return jsonify({"status": "ok"})
                
                # Step 4: Send voice back
                send_voice_message(from_number, audio_path)
                
                console.print(f"✅ Complete!")
                return jsonify({"status": "success"})
        
        # Handle text messages (optional - for commands)
        if message_body:
            console.print(f"💬 Text: {message_body}")
            
            # Welcome message
            if message_body.lower() in ["hi", "hello", "hey", "start", "नमस्ते", "வணக்கம்"]:
                welcome = (
                    "🎙️ *Welcome to Voice AI!*\n\n"
                    "I'm your multilingual voice assistant!\n\n"
                    "📲 *How to use:*\n"
                    "1. Send me a voice message\n"
                    "2. Speak in ANY language\n"
                    "3. Get my voice response back!\n\n"
                    "🗣️ Try it now - send a voice message! 🎤"
                )
                send_text_message(from_number, welcome)
            
            # Reset conversation
            elif message_body.lower() in ["reset", "clear", "restart"]:
                if from_number in user_conversations:
                    del user_conversations[from_number]
                send_text_message(from_number, "✅ Conversation reset! Send a voice message to start fresh.")
            
            else:
                send_text_message(
                    from_number,
                    "👋 Send me a *voice message* to chat!\n\nI support Hindi, English, Telugu, Tamil, and more! 🎤"
                )
        
        return jsonify({"status": "ok"})
    
    except Exception as e:
        console.print(f"❌ Webhook error: {e}", style="red")
        return jsonify({"status": "error", "message": str(e)}), 500

# --------------------------------------------------
# SERVE AUDIO FILES
# --------------------------------------------------
@app.route("/static/audio/<filename>")
def serve_audio(filename):
    """Serve audio files publicly"""
    from flask import send_file
    return send_file(f"static/audio/{filename}", mimetype="audio/wav")

# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------
@app.route("/health")
def health():
    return jsonify({
        "status": "healthy",
        "service": "Puch.ai-style Voice Assistant",
        "twilio_configured": twilio_client is not None
    })

# --------------------------------------------------
# STARTUP
# --------------------------------------------------
if __name__ == "__main__":
    console.print("\n" + "="*70, style="bold cyan")
    console.print("🟢 Puch.ai-Style WhatsApp Voice AI", style="bold green")
    console.print("="*70, style="bold cyan")
    console.print("\n📱 *How users interact:*")
    console.print("   1. Save your WhatsApp number")
    console.print("   2. Send voice message")
    console.print("   3. Get AI voice response back!")
    console.print("\n🔗 Webhook: http://your-url.com/webhook")
    console.print("💡 Set NGROK_URL in .env for audio hosting\n")
    
    app.run(host="0.0.0.0", port=5000, debug=True)
