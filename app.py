import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# Page Config
st.set_page_config(page_title="AI Recipe Chef", page_icon="👨‍🍳", layout="centered")

# 1. Cache the AI Model (So it only loads once!)
@st.cache_resource
def load_ai_chef():
    base_model_name = "Qwen/Qwen2.5-3B"
    adapter_path = "./adapter_model" 
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map="auto" 
    )
    model = PeftModel.from_pretrained(base_model, adapter_path)
    return tokenizer, model

# 2. Load the models into memory
try:
    with st.spinner("Heating up the ovens... (Loading AI Model)"):
        tokenizer, model = load_ai_chef()
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

# 3. The Generation Logic
def cook_meal(ingredients):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Step 1: Title
    title_prompt = f"Invent a short, delicious restaurant menu title for a dish using these ingredients: {ingredients}.\nTitle:"
    title_inputs = tokenizer(title_prompt, return_tensors="pt").to(device)
    
    with torch.no_grad():
        title_outputs = model.generate(**title_inputs, max_new_tokens=15, temperature=0.8)
    generated_title = tokenizer.decode(title_outputs[0], skip_special_tokens=True).split("Title:")[-1].strip().split("\n")[0].replace('"', '')
    
    # Step 2: Recipe
    recipe_prompt = f"Title: {generated_title} Ingredients: {ingredients} \n\nRecipe: "
    recipe_inputs = tokenizer(recipe_prompt, return_tensors="pt").to(device)
    
    with torch.no_grad():
        recipe_outputs = model.generate(**recipe_inputs, max_new_tokens=350, temperature=0.7, top_p=0.9, repetition_penalty=1.15, pad_token_id=tokenizer.eos_token_id)
        
    recipe_only = tokenizer.decode(recipe_outputs[0], skip_special_tokens=True).split("Recipe: ")[-1].strip()
    
    # Step 3: Anti-Spam
    spam_triggers = ["This recipe is made available", "Please note that", "If you like this recipe", "Follow us on", "Disclaimer"]
    clean_recipe = recipe_only
    for trigger in spam_triggers:
        if trigger in clean_recipe:
            clean_recipe = clean_recipe.split(trigger)[0].strip()
            
    if "Enjoy!" in clean_recipe:
        clean_recipe = clean_recipe.split("Enjoy!")[0].strip() + "\n\nEnjoy!"
        
    return generated_title, clean_recipe

# 4. The Interactive UI
st.title("👨‍🍳 What's in your fridge?")
st.markdown("*Powered by a custom-trained Qwen 2.5 AI.*")

ingredients = st.text_area("List your ingredients:", placeholder="e.g., chicken breasts, garlic, heavy cream, spinach...")

if st.button("Cook my meal! 🍳", type="primary"):
    if not ingredients:
        st.warning("Please enter some ingredients first!")
    else:
        with st.spinner("The AI Chef is brainstorming and cooking..."):
            title, recipe = cook_meal(ingredients)
            
            st.success("Meal Ready!")
            st.subheader(title)
            st.write(recipe)