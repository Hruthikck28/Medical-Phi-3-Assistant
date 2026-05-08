import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

print("1/3: Waking up the base model...")
# We load this using 'mps' (Metal Performance Shaders) which activates your Mac's hardware acceleration!
base_model_id = "microsoft/Phi-3-mini-4k-instruct"
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id, 
    device_map="auto", 
    torch_dtype=torch.float16
)
tokenizer = AutoTokenizer.from_pretrained(base_model_id)

print("2/3: Downloading YOUR custom medical brain...")
adapter_repo = "hruthikck/Medical-Phi-3-Adapter"
model = PeftModel.from_pretrained(base_model, adapter_repo)

print("3/3: Launching the Medical AI Interface...")

# The function that generates answers
def answer_medical_question(message, history):
    # Format the prompt exactly how we trained it
    prompt = f"<|user|>\n{message}<|end|>\n<|assistant|>\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    # Generate the response
    outputs = model.generate(
        **inputs, 
        max_new_tokens=256, 
        temperature=0.3, # Keep it low for factual medical answers
        do_sample=True
    )
    
    # Clean up the output text
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    clean_response = response.split("<|assistant|>\n")[-1].strip()
    return clean_response

# Build the Web UI
demo = gr.ChatInterface(
    fn=answer_medical_question,
    title="⚕️ Medical-Phi-3 Assistant",
    description="A fine-tuned LLM specialized in medical Q&A, trained via SFT and DPO.",
    examples=["What are the common side effects of Lisinopril?", "Explain how an mRNA vaccine works."]
)

if __name__ == "__main__":
    demo.launch()