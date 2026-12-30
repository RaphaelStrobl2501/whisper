import numpy as np
import threading
import mlx_whisper
from mlx_lm import load, generate
import sounddevice as sd
from pynput import keyboard
from time import sleep
import subprocess

is_recording = False
audio_buffer = None
ready = False

def keystroke_detection():
  with keyboard.Listener(on_press=on_press) as listener:
    listener.join()

def on_press(key):
  global is_recording
  # print("key pressed", key)
  if key == keyboard.Key.esc:
    return False
  if key == keyboard.Key.alt_r:
    if not is_recording: # NOT RECORDING -> RECORDING
      # print("correct")
      is_recording = True
      threading.Thread(target=start_listening, daemon=True).start()
    elif is_recording: # RECORDING -> NOT RECORDING
      is_recording = False

def callback(indata, frames, time, status):
  if is_recording:
    audio_buffer.append(indata.copy())

def start_listening():
  global is_recording, audio, ready, audio_buffer
  audio_buffer = []
  with sd.InputStream(samplerate=16000, channels=1, dtype="float32", callback=callback):
    while is_recording:
      sleep(0.1)

  audio = np.concatenate(audio_buffer).flatten()
  ready = True

def process(audio):
  text = mlx_whisper.transcribe(audio=audio, path_or_hf_repo="mlx-community/whisper-large-v3-turbo")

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
  print(text["text"])
  prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

  response = generate(model, tokenizer, prompt=prompt, max_tokens=1024)

  print(response)

  pasteIntoClipboard(response)

def pasteIntoClipboard(response):
  # copy text to clipboard
  subprocess.run("pbcopy", text=True, input=response)
  sleep(0.15)
  # paste text into cursor place
  controller = keyboard.Controller()
  controller.press(keyboard.Key.cmd)
  controller.press('v')
  controller.release('v')
  controller.release(keyboard.Key.cmd)


if __name__ == "__main__":
  model, tokenizer = load("mlx-community/Ministral-3-3B-Instruct-2512-4bit")
  while True:
    threading.Thread(target=keystroke_detection, daemon=True).start()

    while True:
      if ready:
        process(audio)
        ready = False
        audio = None
      sleep(0.1)