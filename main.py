import os
import torch
import streamlit as st
import google.generativeai as genai
from diffusers import StableDiffusionPipeline
from dotenv import load_dotenv
from PIL import Image
import pyttsx3

# ----------------------------------
# 🌱 Load environment variables
# ----------------------------------
#load_dotenv()
GEMINI_API_KEY = "AIzaSyAVUT5QF0I59wsSIlxm_GBiJsgNgw2FXLw"
genai.configure(api_key=GEMINI_API_KEY)

# ----------------------------------
# 🧠 Load Stable Diffusion locally
# ----------------------------------
@st.cache_resource
def load_model():
    model_id = "runwayml/stable-diffusion-v1-5"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
    pipe = pipe.to(device)
    return pipe

pipe = load_model()

# ----------------------------------
# 🎨 Image Generation (Local SD)
# ----------------------------------
def generate_image(prompt):
    try:
        image = pipe(prompt).images[0]
        image_path = "generated_image.png"
        image.save(image_path)
        return image_path
    except Exception as e:
        st.error(f"Image generation failed: {e}")
        return None

# ----------------------------------
# 📖 Story Generation (Gemini)
# ----------------------------------
def generate_story(scenario):
    prompt = f"""
    You are a creative storyteller. 
    Write a short and vivid story (8–10 lines) inspired by this idea:
    "{scenario}"
    The story should be cinematic, emotional, and descriptive.
    """
    try:
        model = genai.GenerativeModel("gemini-2.0-flash")
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        st.error(f"Gemini story generation failed: {e}")
        return ""

# ----------------------------------
# 🔊 Text to Speech (Free local engine)
# ----------------------------------
def text_to_speech(story_text):
    try:
        engine = pyttsx3.init()
        engine.save_to_file(story_text, "story_audio.mp3")
        engine.runAndWait()
        return "story_audio.mp3"
    except Exception as e:
        st.error(f"Audio generation failed: {e}")
        return None

# ----------------------------------
# 🖥️ Streamlit App
# ----------------------------------
def main():
    st.set_page_config(page_title="StoryScape AI", page_icon="🎨", layout="wide")
    st.title("🎨 StoryScape AI — From Words to Worlds 🌍✨")
    st.markdown("Type a creative idea and see it turn into **AI art, story, and sound!**")

    scenario = st.text_area("📝 Enter your scenario or idea:", height=120, 
                            placeholder="Example: A futuristic city floating in the clouds...")

    if st.button("✨ Generate Story & Art"):
        if not scenario.strip():
            st.warning("Please enter a scenario first!")
            return

        with st.spinner("Generating story... 📖"):
            story = generate_story(scenario)

        with st.spinner("Generating image... 🎨"):
            image_path = generate_image(scenario)

        with st.spinner("Generating voiceover... 🔊"):
            audio_file = text_to_speech(story)

        st.subheader("🖼️ Generated Art")
        if image_path and os.path.exists(image_path):
            st.image(image_path, use_container_width=True)
        else:
            st.warning("No image generated.")

        st.subheader("📖 Story")
        st.write(story or "No story generated.")

        st.subheader("🔊 Audio Narration")
        if audio_file and os.path.exists(audio_file):
            st.audio(audio_file)
        else:
            st.warning("No audio available.")

        st.success("✅ Story generation complete!")

# ----------------------------------
if __name__ == "__main__":
    main()
