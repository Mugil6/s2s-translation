import streamlit as st
import torch
import torchaudio
import torch.nn as nn
from transformers import T5Model
from peft import PeftModel
import time
import os

st.set_page_config(page_title="Clinical S2S Dashboard", layout="wide")
device = "cpu"

@st.cache_resource
def load_base_acoustic():
    hubert = torch.hub.load("bshall/hubert:main", "hubert_soft").to(device).eval()
    acoustic = torch.hub.load("bshall/acoustic-model:main", "hubert_soft").to(device).eval()
    hifigan = torch.hub.load("bshall/hifigan:main", "hifigan_hubert_soft").to(device).eval()
    return hubert, acoustic, hifigan

@st.cache_resource
def load_translation_brain(path):
    base = T5Model.from_pretrained("t5-small").to(device)
    model = PeftModel.from_pretrained(base, path).to(device).eval()
    in_b = nn.Linear(256, 512).to(device)
    out_b = nn.Linear(512, 256).to(device)
    in_b.load_state_dict(torch.load(f"{path}/projection.pt", map_location=device))
    out_b.load_state_dict(torch.load(f"{path}/output_bridge.pt", map_location=device))
    return model, in_b, out_b

st.title("🏥 Clinical S2S: Live Bidirectional Translation")
tab1, tab2 = st.tabs(["⚡ Live Translator", "📊 Official Benchmarks"])

with tab1:
    mode = st.radio("Direction", ["Patient ➔ Doctor (Bhojpuri to Hindi)", "Doctor ➔ Patient (Hindi to Bhojpuri)"])
    hubert, acoustic, hifigan = load_base_acoustic()
    
    # Lazy Load selected brain
    path = "./S2S_LoRA_Weights" if "Patient" in mode else "./Reverse_LoRA_Weights"
    brain, in_b, out_b = load_translation_brain(path)

    audio_in = st.audio_input("Record/Upload Clinical Audio")
    
    if audio_in:
        with st.spinner("Calculating Acoustic Mapping..."):
            # 1. Get Audio Duration
            with open("temp.wav", "wb") as f:
                f.write(audio_in.getbuffer())
            wav, sr = torchaudio.load("temp.wav")
            audio_duration = wav.shape[1] / sr
            
            # 2. Measure Inference Time
            start_time = time.time()
            
            if wav.shape[0] > 1: wav = wav.mean(dim=0, keepdim=True)
            if sr != 16000: wav = torchaudio.functional.resample(wav, sr, 16000)

            with torch.no_grad():
                units = hubert.units(wav.unsqueeze(0))
                proj = in_b(units)
                outputs = brain(inputs_embeds=proj, decoder_inputs_embeds=proj)
                math_out = out_b(outputs.last_hidden_state)
                mel = acoustic.generate(math_out).transpose(1, 2)
                out_wav = hifigan(mel).squeeze()
            
            end_time = time.time()
            inference_time = end_time - start_time
            live_rtf = inference_time / audio_duration
            
            # 3. Output
            torchaudio.save("out.wav", out_wav.unsqueeze(0).cpu(), 16000)
            st.audio("out.wav")
            
            # 4. Display Live Metrics
            c1, c2, c3 = st.columns(3)
            c1.metric("Audio Duration", f"{audio_duration:.2f}s")
            c2.metric("Inference Time", f"{inference_time:.2f}s")
            c3.metric("Live RTF (on CPU)", f"{live_rtf:.3f}")
            
            st.caption(f"Note: This RTF is calculated on shared Streamlit CPU. For A100 GPU benchmarks, see the next tab.")

with tab2:
    st.header("Research Benchmarks (NVIDIA A100)")
    st.markdown("""
    While the Live Translator runs on shared cloud CPUs, our research benchmarks were conducted on dedicated GPU hardware to measure peak clinical viability. 
    """)
    st.table({
        "Metric": ["Real-Time Factor (RTF)", "Latency Multiplier", "Training MSE Loss"],
        "Value": ["0.291", "3.4x Faster than Baseline", "0.1642"]
    })