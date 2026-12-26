# Run: pip install streamlit torch transformers pandas
#      streamlit run app.py
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@st.cache_resource
def load():
    return AutoTokenizer.from_pretrained("gpt2"), AutoModelForCausalLM.from_pretrained("gpt2").eval()


st.title("Next-Token Probability Explorer")
prompt = st.text_area("Prompt", "The latest news is")
temp = st.slider("Temperature", 0.1, 2.0, 1.0, 0.1)
top_n = st.slider("Top-N", 5, 30, 10)

if prompt.strip():
    tok, model = load()
    ids = tok(prompt, return_tensors="pt", truncation=True, max_length=1024).input_ids
    with torch.no_grad():
        logits = model(ids).logits[0, -1]

    def probs(t):
        return torch.softmax(logits / t, dim=-1)

    def entropy(p):
        return -(p * torch.log2(p.clamp_min(1e-12))).sum().item()

    p = probs(temp)
    values, index = p.topk(top_n)
    df = pd.DataFrame({"token": [repr(tok.decode([i])) for i in index.tolist()],
                       "probability": values.tolist()})
    st.metric("Predictive entropy (bits)", f"{entropy(p):.2f}")
    st.bar_chart(df, x="token", y="probability")
    st.dataframe(df)
    st.subheader("Entropy at different temperatures")
    st.table(pd.DataFrame({"temperature": [0.5, 1.0, 1.5],
                           "entropy": [entropy(probs(t)) for t in (0.5, 1.0, 1.5)]}))
    st.caption("High probability does not mean the text is factually correct.")
