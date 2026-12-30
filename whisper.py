import numpy as np
import sounddevice
import threading
import mlx_whisper
from mlx_lm import load, generate
import sounddevice as sd
from pynput import keyboard

model, tokenizer = load("mlx-community/Ministral-3-3B-Instruct-2512-4bit")

is_recording = False

def keystroke_detection(key):
  global is_recording
  if key == keyboard.Key.esc:
    return False
  if key == keyboard.Key.alt_r:
    if not is_recording: # NOT RECORDING -> RECORDING
      is_recording = True
      listener_thread = threading.Thread(target=start_listening)
      listener_thread.start()
    elif is_recording: # RECORDING -> NOT RECORDING
      is_recording = False


def start_listening():
  global is_recording
  while is_recording:


listener = keyboard.Listener(on_press=on_press)
listener.start()

print("Recording now")
recording = sd.rec(10 * 16000, samplerate=16000, channels=1, dtype="float32")

sd.wait()

text = mlx_whisper.transcribe(recording.flatten(), path_or_hf_repo="mlx-community/whisper-large-v3-turbo")

# Improve the text. Preserve its meaning. Return only the improved text. Dont respond to the question or statement you received, only improve the wording so its clear what the user tries to say." Make it such that an AI assistant receives a perfect prompt, this includes the role the AI shoudl act as and at what seniority, the context, such as background, constrains, the task, so the exact deliverable, the tone, format, length, structure, style and give examples of what a good response could look like
messages = [
  {
      "role": "system",
      "content": (
          "You are a text editor. Rewrite the user's speech transcript to fix grammar, "
          "filler words, and clarity while preserving the exact meaning.\n"
          "Rules:\n"
          "- Output ONLY the rewritten text.\n"
          "- No preamble, no explanations, no quotes, no markdown formatting.\n"
          "- Do not answer the text or add new information that wasn't said.\n\n"
          "Example:\n"
          "Input: <transcript>uh so like what models can I run on my Mac and is it like good</transcript>\n"
          "Output: What models can I run on my Mac, and how well do they perform?"
      ),
  },
  {
      "role": "user",
      "content": f"<transcript>{text["text"]}</transcript>"
  }
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

response = generate(model, tokenizer, prompt=prompt, max_tokens=1024)

print(response)

def on_press():
