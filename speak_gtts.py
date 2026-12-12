import os
import platform
import subprocess

from gtts import gTTS

text = input("Input text: ")

# Use gTTS with English language
tts = gTTS(text=text, lang='en', slow=False)

# Save to out.mp3 and play it
tts.save("out.mp3")

# Play the audio file with a player for the current platform
system = platform.system()
if system == "Windows":
    os.startfile("out.mp3")
elif system == "Darwin":
    subprocess.run(["afplay", "out.mp3"])
else:
    subprocess.run(["mpv", "--really-quiet", "out.mp3"])