import os
import urllib.request
import time
import socket
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import soundfile as sf
import noisereduce as nr
try:
    from transformers import pipeline
except ImportError:
    print("WARNING: transformers not available. Speech recognition will be skipped.")
    pipeline = None

AUDIO_URL = "https://archive.org/download/testmp3testfile/mpthreetest.mp3"

DATA_DIR = "dataset"
AUDIO_PATH = os.path.join(DATA_DIR, "input_audio.wav")

# This makes sure the dataset folder exists before we try to save anything in it
os.makedirs(DATA_DIR, exist_ok=True)

# In this block, we check if the audio file is already present
# If it is missing, the code automatically downloads it
# This removes the need for manual setup

def download_with_retry(url, filepath, max_retries=3, timeout=10):
    """Download file with retry logic and better error handling."""
    for attempt in range(max_retries):
        try:
            print(f"Attempting download (attempt {attempt + 1}/{max_retries})...")
            # Set socket timeout
            socket.setdefaulttimeout(timeout)
            urllib.request.urlretrieve(url, filepath)
            print("Download complete.")
            return True
        except socket.gaierror as e:
            print(f"DNS/Network error: {e}")
            if attempt < max_retries - 1:
                print(f"Retrying in {2 ** attempt} seconds...")
                time.sleep(2 ** attempt)
            else:
                print("ERROR: Could not resolve host. Check your internet connection.")
                return False
        except urllib.error.URLError as e:
            print(f"URL error: {e}")
            if attempt < max_retries - 1:
                print(f"Retrying in {2 ** attempt} seconds...")
                time.sleep(2 ** attempt)
            else:
                print("ERROR: Failed to download from URL.")
                return False
        except Exception as e:
            print(f"Unexpected error: {e}")
            if attempt < max_retries - 1:
                print(f"Retrying in {2 ** attempt} seconds...")
                time.sleep(2 ** attempt)
            else:
                return False
    return False

try:
    if not os.path.exists(AUDIO_PATH):
        print("Dataset not found. Downloading audio...")
        if not download_with_retry(AUDIO_URL, AUDIO_PATH):
            print("\nERROR: Failed to download dataset after multiple attempts.")
            print("Possible solutions:")
            print("1. Check your internet connection")
            print("2. Verify the URL is accessible:", AUDIO_URL)
            print("3. Try downloading manually and place the file at:", AUDIO_PATH)
            print("4. Use a different audio file by modifying AUDIO_URL in the script")
            exit(1)
    else:
        print("Dataset found. Proceeding...")
except Exception as e:
    print("ERROR: Failed to download dataset.")
    print("Reason:", e)
    exit(1)

# Now we load the audio file from disk
# We also check if the file is valid and not empty

try:
    audio, sr = librosa.load(AUDIO_PATH, sr=None)
    if audio.size == 0:
        raise ValueError("Loaded audio is empty.")
except Exception as e:
    print("ERROR: Failed to load audio file.")
    print("Reason:", e)
    exit()

# These values help us understand the basic properties of the audio
# This is useful to show that the file was loaded correctly

duration = librosa.get_duration(y=audio, sr=sr)

print(f"\nSampling Rate: {sr}")
print(f"Duration: {duration:.2f} seconds")
print(f"Audio Shape: {audio.shape}")

# We display the raw waveform so we can visually see how the audio looks before any processing

plt.figure(figsize=(10, 3))
librosa.display.waveshow(audio, sr=sr)
plt.title("Raw Audio Waveform")
plt.show()

# Some audio files are stereo, meaning they have more than one channel
# Most speech models work with mono audio, so we convert it if needed

try:
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
except Exception as e:
    print("ERROR: Channel normalization failed.")
    print("Reason:", e)
    exit()

print("\nConverted to Mono")

plt.figure(figsize=(10, 3))
librosa.display.waveshow(audio, sr=sr)
plt.title("Mono Audio")
plt.show()

# Different audio files can have different sampling rates
# We resample everything to 16 kHz because it is standard for speech recognition models

try:
    TARGET_SR = 16000
    audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
    sr = TARGET_SR
except Exception as e:
    print("ERROR: Resampling failed.")
    print("Reason:", e)
    exit()

print(f"\nResampled to {sr} Hz")

# Here we normalize the amplitude so that all values stay within a fixed range
# This prevents very loud or very quiet audio from affecting later steps

try:
    max_amp = np.max(np.abs(audio))
    if max_amp == 0:
        raise ValueError("Audio amplitude is zero.")
    audio = audio / max_amp
except Exception as e:
    print("ERROR: Amplitude normalization failed.")
    print("Reason:", e)
    exit()

print("Amplitude Normalized")

plt.figure(figsize=(10, 3))
librosa.display.waveshow(audio, sr=sr)
plt.title("Normalized Audio")
plt.show()

# Real audio usually contains silence at the beginning or end
# Removing silence helps the model focus only on the useful speech parts

try:
    audio_trimmed, _ = librosa.effects.trim(audio, top_db=20)
    if audio_trimmed.size == 0:
        raise ValueError("Audio became empty after silence removal.")
except Exception as e:
    print("ERROR: Silence removal failed.")
    print("Reason:", e)
    exit()

print("Silence Removed")

plt.figure(figsize=(10, 3))
librosa.display.waveshow(audio_trimmed, sr=sr)
plt.title("Trimmed Audio")
plt.show()

# Noise reduction is applied to reduce background sounds
# We take a small portion as noise reference and clean the full signal

try:
    noise_sample = audio_trimmed[:int(0.5 * sr)]
    audio_denoised = nr.reduce_noise(y=audio_trimmed, y_noise=noise_sample, sr=sr)
except Exception as e:
    print("ERROR: Noise reduction failed.")
    print("Reason:", e)
    exit()

print("Noise Reduced")

plt.figure(figsize=(10, 3))
librosa.display.waveshow(audio_denoised, sr=sr)
plt.title("Denoised Audio")
plt.show()

# After all preprocessing steps, we save the cleaned audio
# This file is later used for feature extraction and transcription

try:
    CLEAN_AUDIO_PATH = os.path.join(DATA_DIR, "clean_audio.wav")
    sf.write(CLEAN_AUDIO_PATH, audio_denoised, sr)
except Exception as e:
    print("ERROR: Failed to save preprocessed audio.")
    print("Reason:", e)
    exit()

print("\nFinal preprocessed audio saved.")

# MFCCs are commonly used features in speech processing
# They convert the audio signal into a compact numerical representation

try:
    mfccs = librosa.feature.mfcc(y=audio_denoised, sr=sr, n_mfcc=13)
except Exception as e:
    print("ERROR: Feature extraction failed.")
    print("Reason:", e)
    exit()

print(f"\nMFCC Shape: {mfccs.shape}")

plt.figure(figsize=(10, 4))
librosa.display.specshow(mfccs, x_axis='time')
plt.colorbar()
plt.title("MFCC Features")
plt.show()

# Now we load a pretrained speech recognition model
# This model converts spoken audio into text

if pipeline is None:
    print("\nWARNING: Speech recognition skipped (transformers not available).")
    print("To enable speech recognition, install PyTorch and transformers:")
    print("  pip install torch transformers")
    result = {"text": "[Speech recognition not available - install PyTorch and transformers]"}
else:
    try:
        print("\nLoading Speech Recognition Model...")
        print("Note: This may take a while on first run as the model needs to be downloaded.")
        asr = pipeline("automatic-speech-recognition", model="openai/whisper-small")
        result = asr(CLEAN_AUDIO_PATH)
    except Exception as e:
        print("ERROR: Speech recognition failed.")
        print("Reason:", e)
        print("\nPossible solutions:")
        print("1. Install PyTorch: pip install torch")
        print("2. Check your internet connection (model needs to be downloaded)")
        print("3. Try a different model or use a local model")
        result = {"text": f"[Speech recognition failed: {e}]"}

print("\nRaw Transcription:")
print(result["text"])

# The raw text may contain extra symbols or inconsistent formatting
# We clean it so the final output looks neat and readable

try:
    clean_text = result["text"].lower()
    clean_text = "".join(char for char in clean_text if char.isalnum() or char.isspace())
    clean_text = " ".join(clean_text.split())
except Exception as e:
    print("ERROR: Text preprocessing failed.")
    print("Reason:", e)
    exit()

print("\nFinal Cleaned Transcription:")
print(clean_text)