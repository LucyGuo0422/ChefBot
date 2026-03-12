import streamlit as st
import pandas as pd
import spacy
import os
import gdown
from annoy import AnnoyIndex
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import re

torch.set_default_dtype(torch.float32)
torch.backends.cuda.matmul.allow_tf32 = False

# Workaround: patch torch.autocast to handle unsupported device types (e.g. 'meta')
_OrigAutocast = torch.autocast
class _SafeAutocast(_OrigAutocast):
    def __init__(self, device_type, *args, **kwargs):
        if device_type not in ("cpu", "cuda", "mps"):
            device_type = "cpu"
            kwargs["enabled"] = False
        super().__init__(device_type, *args, **kwargs)
torch.autocast = _SafeAutocast

# Load models
try:
    nlp = spacy.load("en_core_web_lg")
except OSError:
    print("Downloading spaCy model 'en_core_web_lg'...")
    from spacy.cli import download
    download("en_core_web_lg")
    nlp = spacy.load("en_core_web_lg")

model_name = "Qwen/Qwen3-0.6B"

# Load Qwen model directly
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
# model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float32,
    device_map="cpu"
)


# Download & Load Ingredient Data
GDRIVE_FILE_URL = "https://drive.google.com/uc?id=1-qf8ZIrBlsEixBJULmXyDJk4M4ktRurH"
CSV_FILE = "processed_ingredients_with_id.csv"

@st.cache_data
def load_ingredient_data():
    if not os.path.exists(CSV_FILE):  
        gdown.download(GDRIVE_FILE_URL, CSV_FILE, quiet=False)
    return pd.read_csv(CSV_FILE)["processed"].dropna().unique().tolist()

ingredient_list = load_ingredient_data()

# Compute Embeddings (Filter out zero vectors)
@st.cache_resource
def compute_embeddings():
    filtered_ingredients = []
    vectors = []

    for ing in ingredient_list:
        vec = nlp(ing.lower()).vector
        if np.any(vec):  # Exclude zero vectors
            filtered_ingredients.append(ing)
            vectors.append(vec)

    return np.array(vectors, dtype=np.float32), filtered_ingredients

ingredient_vectors, filtered_ingredient_list = compute_embeddings()

# Build Annoy Index (Fast Approximate Nearest Neighbors)
@st.cache_resource
def build_annoy_index():
    dim = ingredient_vectors.shape[1]
    index = AnnoyIndex(dim, metric="angular")  #  Uses angular distance (1 - cosine similarity)
    
    for i, vec in enumerate(ingredient_vectors):
        index.add_item(i, vec)
    
    index.build(50)  #  More trees = better accuracy
    return index
annoy_index = build_annoy_index()

#  Direct Cosine Similarity Search (Most Accurate)
def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)) if np.any(vec1) and np.any(vec2) else 0

def direct_search_alternatives(ingredient):
    # Step 1: Get the vector embedding for the input ingredient
    input_vec = nlp(ingredient.lower()).vector
    if not np.any(input_vec):
        return ["No embedding found for this ingredient"]

    # Step 2: Compute cosine similarity with every ingredient (skip exact match only)
    input_lower = ingredient.lower().strip()
    similarities = []
    for i, ing in enumerate(filtered_ingredient_list):
        ing_lower = ing.lower().strip()
        # Skip only the exact same ingredient name
        if input_lower == ing_lower:
            continue
        sim = cosine_similarity(input_vec, ingredient_vectors[i])
        similarities.append((ing, sim))

    # Step 3: Sort by similarity score in descending order
    similarities.sort(key=lambda x: x[1], reverse=True)

    # Step 4: Return the top-3 most similar ingredients
    return [ing for ing, score in similarities[:3]]

#  Annoy Search (Fixed for Correct Cosine Similarity)
def annoy_search_alternatives(ingredient):
    # Step 1: Get the pre-built Annoy index
    index = build_annoy_index()

    # Step 2: Get the vector embedding for the input ingredient
    input_vec = nlp(ingredient.lower()).vector
    if not np.any(input_vec):
        return ["No embedding found for this ingredient"]

    # Step 3: Use Annoy's nearest neighbor search to find top neighbors
    # Request extra neighbors in case the ingredient itself appears in results
    input_lower = ingredient.lower().strip()
    neighbor_indices = index.get_nns_by_vector(input_vec, 10)

    # Step 4: Return the top-3 nearest neighbors (excluding exact match)
    results = []
    for idx in neighbor_indices:
        ing = filtered_ingredient_list[idx]
        if ing.lower().strip() != input_lower:
            results.append(ing)
        if len(results) == 3:
            break
    return results

#  Generate Recipe
def generate_recipe(ingredients, cuisine):
    messages = [
        {"role": "system", "content": (
            "You are a creative chef who makes surprising fusion dishes. Rules:\n"
            "- ONLY use the ingredients the user provides. Do NOT add new ingredients.\n"
            "- Combine the ingredients in unexpected ways, such as using unusual cooking methods "
            "(e.g. caramelizing, smoking, pickling, torching) or pairing flavors that are not traditionally combined.\n"
            "- Do NOT use emojis. Do NOT use Markdown formatting like **, *, #, or _. Plain text only.\n"
            "- Follow this exact format:\n\n"
            "Title: <a creative dish name>\n\n"
            "Ingredients:\n- <each ingredient with quantity>\n\n"
            "Instructions:\n1. <step-by-step with times and temperatures>"
        )},
        {"role": "user", "content": (
            f"Using ONLY these ingredients: {', '.join(ingredients.split(', '))}\n"
            f"Cuisine style: {cuisine}\n\n"
            f"Create a creative and unconventional recipe. Do not add any ingredients not listed above."
        )}
    ]
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(input_text, return_tensors="pt")
    input_ids = inputs["input_ids"].to("cpu")
    attention_mask = inputs["attention_mask"].to("cpu")
    outputs = model.generate(input_ids, attention_mask=attention_mask,
                             max_new_tokens=500, num_return_sequences=1,
                             repetition_penalty=1.2, temperature=0.9, top_k=50, top_p=0.7, do_sample=True, num_beams=1)
    # Decode only the newly generated tokens (skip the input prompt tokens)
    generated_ids = outputs[0][input_ids.shape[-1]:]
    recipe_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    # Remove Markdown formatting symbols
    recipe_text = re.sub(r'\*\*|__', '', recipe_text)   
    recipe_text = re.sub(r'\*|_', '', recipe_text)      
    recipe_text = re.sub(r'#{1,6}\s*', '', recipe_text) 
    return recipe_text

#  AI Chat Follow-up
def generate_chat_response(recipe, chat_history, user_question):
    history_text = ""
    for role, msg in chat_history:
        if role == "user":
            history_text += f"User: {msg}\n"
        else:
            history_text += f"Chef: {msg}\n"

    messages = [
        {"role": "system", "content": (
            "You are a helpful cooking assistant. The user has just generated a recipe and wants to ask "
            "follow-up questions about it. Answer based on the recipe provided. Be concise and helpful. "
            "Do NOT use emojis. Do NOT use Markdown formatting like **, *, #, or _. Plain text only.\n\n"
            f"Here is the recipe:\n{recipe}"
        )},
    ]
    for role, msg in chat_history:
        messages.append({"role": role, "content": msg})
    messages.append({"role": "user", "content": user_question})

    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(input_text, return_tensors="pt")
    input_ids = inputs["input_ids"].to("cpu")
    attention_mask = inputs["attention_mask"].to("cpu")
    outputs = model.generate(input_ids, attention_mask=attention_mask,
                             max_new_tokens=200, num_return_sequences=1,
                             repetition_penalty=1.2, temperature=0.7, top_k=50, top_p=0.9, do_sample=True, num_beams=1)
    generated_ids = outputs[0][input_ids.shape[-1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    response = re.sub(r'\*\*|__', '', response)
    response = re.sub(r'\*|_', '', response)
    response = re.sub(r'#{1,6}\s*', '', response)
    return response

#  Streamlit App UI
st.title("🤖🧑🏻‍🍳 ChefBot: AI Recipe Chatbot")
ingredients = st.text_input("🥑🥦🥕 Ingredients (comma-separated):")
cuisine = st.selectbox("Select a cuisine:", ["Any", "Asian", "Indian", "Middle Eastern", "Mexican",  "Western", "Mediterranean", "African"])
if st.button("Generate Recipe", use_container_width=True) and ingredients:
    try:
        with st.spinner("Generating recipe..."):
            st.session_state["recipe"] = generate_recipe(ingredients, cuisine)
            st.session_state["chat_history"] = []  # Clear chat when new recipe is generated
    except Exception as e:
        st.error(f"Error generating recipe: {e}")

if "recipe" in st.session_state:
    st.markdown("### 🍽️ Generated Recipe:")
    st.text_area("Recipe:", st.session_state["recipe"], height=200)

    st.download_button(label="📂 Save Recipe", 
                       data=st.session_state["recipe"], 
                       file_name="recipe.txt", 
                       mime="text/plain")

    #  Alternative Ingredient Section
    st.markdown("---")
    st.markdown("## 🔍 Find Alternative Ingredients")

    ingredient_to_replace = st.text_input("Enter an ingredient:")
    search_method = st.radio("Select Search Method:", ["Annoy (Fastest)", "Direct Search (Best Accuracy)"], index=0)

    if st.button("🔄 Find Alternatives", use_container_width=True) and ingredient_to_replace:
        search_methods = {
            "Annoy (Fastest)": annoy_search_alternatives,
            "Direct Search (Best Accuracy)": direct_search_alternatives
        }
        alternatives = search_methods[search_method](ingredient_to_replace)
        st.markdown(f"### 🌿 Alternatives for **{ingredient_to_replace.capitalize()}**:")
        st.markdown(f"➡️ {' ⟶ '.join(alternatives)}")

    #  AI Chat Follow-up Section
    st.markdown("---")
    st.markdown("## 💬 Ask About Your Recipe")
    st.caption("Ask follow-up questions like: 'Can I use an air fryer?', 'How do I make it spicier?', 'What wine pairs with this?'")

    # Initialize chat history in session state
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    # Display existing chat history
    for role, msg in st.session_state["chat_history"]:
        if role == "user":
            st.chat_message("user").write(msg)
        else:
            st.chat_message("assistant").write(msg)

    # Chat input
    user_question = st.chat_input("Ask a question about your recipe...")
    if user_question:
        st.chat_message("user").write(user_question)
        with st.spinner("Thinking..."):
            response = generate_chat_response(
                st.session_state["recipe"],
                st.session_state["chat_history"],
                user_question
            )
        st.chat_message("assistant").write(response)
        st.session_state["chat_history"].append(("user", user_question))
        st.session_state["chat_history"].append(("assistant", response))

print(torch.__version__)
print(torch.device("mps") if torch.backends.mps.is_available() else "no mps")