import os
import pandas as pd
import numpy as np
from scipy.stats import entropy
from openai import OpenAI

from collections import Counter
import string
import re

# Initialize OpenAI client using environment variable
# Set API key from OPENAI
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

class Config:
    def __init__(self, content_template, system_msg, temperature=1.5, max_tokens=4):
        self.content_template = content_template
        self.system_msg = system_msg
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.color_palette = {
            'english': '#029E73',  
            'german': '#CC78BC',   
            'high_error': '#E63946',
            'llm': '#4A4A4A'
        }

    def make_user_prompt(self, sentence):
        return {
            "role": "user",
            "content": self.content_template.format(sentence=sentence)
        }


# Slower because it generates n=100 outputs and then calculates the frequency (instead of directly using logprobs) 
def get_gpt4_freqs(prompt, config, n=100):
    """
    Generates word frequency distributions and calculates entropy for a given input sentence through the GPT API.
    Parameters:
    - prompt (str): The input sentence for which predictions are generated.
    - n (int): Number of completions to generate for frequency estimation (default is 100).
    """
    completion = client.chat.completions.create(
        model="gpt-4o",
        messages=[config.system_msg, config.make_user_prompt(prompt)],
        logprobs=False,
        max_tokens=config.max_tokens, 
        n=n, 
        temperature=config.temperature,
        stop = ["\n", " "]
    ) 
    
    output_words = []
    for i in range(n):
        word = completion.choices[i].message.content
        if word is not None:
            clean_word = word.strip().translate(str.maketrans('', '', string.punctuation)).lower()
            output_words.append(clean_word) 
    
    word_counts = Counter(output_words)
    output_probs = {word: count / n for word, count in word_counts.items()}
    output_entropy = entropy(list(output_probs.values()), base=2)
    
    return output_probs, output_entropy


def store_freq_predictions(df, config, pred_function=get_gpt4_freqs, entropy_col='entropy_freq', probs_col='probs_freq'):
    """
    Appends the model-predicted entropies and probabilities (using get_gpt4_freqs) to the DataFrame.
    Adds columns: entropy_col, probs_col.
    """
    df[entropy_col] = np.nan
    df[probs_col] = None

    for index, row in df.iterrows():
        print("Processing sentence (freqs):", row['sentence'])
        sentence = row['sentence']
        model_probs, model_entropy = pred_function(sentence, config)
        if model_probs:
            df.at[index, entropy_col] = model_entropy
            df.at[index, probs_col] = model_probs
        else:
            print(f"No valid tokens found for sentence: {sentence}")
    return df

def logprobs_completions(sentence, config):
    """
    Generates word probability distributions and calculates entropy for a given input sentence through the GPT API.
    
    Parameters:
    - sentence (str): The input sentence for which predictions are generated.
    - config (Config): Configuration object containing model parameters.

    Returns:
    - clean_probs (dict): A dictionary containing normalized word probabilities.
    - model_entropy (float): The entropy of the probability distribution for the input sentence.
    """
    system_msg = config.system_msg # Input the prompt (formatting to include the specific sentence) 
    user_prompt = { "role": "user", "content": config.content_template.format(sentence=sentence) } # Generate the output response 
    
    # Generate the output response
    response = client.chat.completions.create(
        model="gpt-4o", # model from the available through the API
        messages=[system_msg, user_prompt], # system instructions + prompt
        max_tokens=config.max_tokens, # Number of tokens the model can complete with (>1 to account for multi-token words)
        temperature=config.temperature, # Controls randomness of response
        logprobs=True, # Output logprobs associated with each token
        top_logprobs=20 # Number of tokens for which to output their prob (max=20)
    )
    
    # Access the logprobs
    top_logprobs = response.choices[0].logprobs.content[0].top_logprobs
    
    # Create a dictionary to store the logprobs associated with each token 
    word_probs = {}
    
    # Iterate through the 20 most probable tokens and their logprobs
    for top_logprob in top_logprobs:
        word = top_logprob.token # Extract the token
        logprob = top_logprob.logprob # Extract its logprob
        prob = np.exp(logprob) # Convert the logprob to probability
        word_probs[word] = prob # Add to the dictionary 
    
    # Clean the probabilities: remove non-valid words and merge tokens that are the same word
    
    # Create a new empty dictionary to store the final probabilities
    clean_probs = {}
    
    # Iterate through the raw probability dictionary 
    for word, prob in word_probs.items():
        
        # Normalize casing: Convert to lowercase
        normalized_word = word.lower().strip()

        # Remove non-alphabetic characters (punctuation, digits...)
        normalized_word = re.sub(r'[^a-zA-ZäöüÄÖÜß]', '', normalized_word)

        # If the word is valid (non-empty), aggregate probabilities in the final dictionary
        if normalized_word:
            if normalized_word in clean_probs:
                clean_probs[normalized_word] += prob
            else:
                clean_probs[normalized_word] = prob
    
    total_prob = sum(clean_probs.values())
    
    # If total probability is not 0, normalize by dividing each probability by the total
    if total_prob > 0:
        for word in clean_probs:
            clean_probs[word] /= total_prob
    
    # Compute entropy from the final probabilities 
    model_entropy = entropy(list(clean_probs.values()), base=2)
    
    # Return predicted probabilities and entropy for each sentence
    return clean_probs, model_entropy


def store_predictions(df, config, pred_function = logprobs_completions, entropy_col='predicted entropy', probs_col='predicted probs'):
    '''
    Appends the model-predicted entropies to the human-obtained entropies DataFrame.
    
    Parameters:
    - df (DataFrame): dataframe to which we want to map the predicted probabilities
    - config (Config): Configuration object containing model parameters.
    - pred_function (function): function used to generate model probabilities
    - entropy_col (str): name of the new column to store the predicted entropies
    - probs_col (str): name of the new column to store the predicted probabilities
    
    Returns:
    - df (DataFrame): the original dataframe with new columns appended. 
    '''
    
    
    # Create empty columns to store the predicted tokens and their probability, and the predicted entropy
    df[entropy_col] = np.nan
    df[probs_col] = None
    
    # Iterate through all of the sentences in the DataFrame
    for index, row in df.iterrows():
        print("Processing sentence:", row['sentence'])
        sentence = row['sentence']

        # Get the model predicted probability distribution and entropy for that sentence with the chosen function
        model_probs, model_entropy = pred_function(sentence, config)

        # Append the predicted probability and entropy to the empty columns in our original dataframe
        if model_probs:
            df.at[index, entropy_col] = model_entropy
            df.at[index, probs_col] = model_probs
            
        # Skip the sentence if model_probs is None (no valid tokens) 
        else:
            print(f"No valid tokens found for sentence: {sentence}")
    
    # Return the dataframe with new columns 
    return df

# Function to calculate the human-obtained probabilities and entropy for each sentence in a dataset
def get_human_entropy(df, sentence_col='sentence', response_col='sp_response'):
    '''Calculate the probability of word completions and entropy
    of each sentence in a dataframe based on human responses'''
    
    print("Calculating human-obtained probabilities and entropy...")

    rows = []
    ## Iterate over all sentences in the preprocessed data
    for sentence in df[sentence_col].unique():
        
        ## Filter the DataFrame for the specific sentence 
        sentence_df = df[df[sentence_col] == sentence]
        
        ## Count the number of times each different word was answered for that sentence
        word_counts = sentence_df[response_col].value_counts()
        
        ## Obtain the probability of each word by calculating the frequency 
        human_p = word_counts / word_counts.sum()
        
        ## Use this probability to calculate entropy
        sentence_entropy = entropy(human_p, base=2)

        ## Append the current sentence's data to the list of rows
        rows.append({
            "sentence": sentence_df['sentence'].iloc[0],
            "words": [human_p.index.tolist()],
            "probability": [human_p.values.tolist()],
            "entropy": sentence_entropy
            })

    # Convert into a DataFrame
    human_probs_df = pd.DataFrame(rows)

    print("Finished calculating human-obtained probabilities and entropy.")

    # Return the final dataframe
    return human_probs_df

def plot_entropy_comparison(
    df,
    color,
    config,
    fig,
    gs,
    x_col="entropy",
    y_col="entropy_freq",
    label_x="Human entropy (bits)",
    label_y="GPT-4o entropy (bits)",
    title=None,
    fontsize=16,
    highlight_errors=True
):
    errors = df[y_col] - df[x_col]
    bias = errors.mean()
    mae = np.mean(np.abs(errors))

    max_pos_idx = errors.idxmax()
    max_neg_idx = errors.idxmin()
    highlight_mask = df.index.isin([max_pos_idx, max_neg_idx])

    # Create axes
    ax_joint = fig.add_subplot(gs[1:, :-1])
    ax_xhist = fig.add_subplot(gs[0, :-1], sharex=ax_joint)
    ax_yhist = fig.add_subplot(gs[1:, -1], sharey=ax_joint)

    # Scatter
    ax_joint.scatter(
        df[x_col], df[y_col],
        alpha=0.6, color=color
    )

    # Identity line
    max_e = max(df[x_col].max(), df[y_col].max())
    ax_joint.plot([0, max_e], [0, max_e], "k--", linewidth=1)

    if highlight_errors: 

        # Highlight extreme errors
        ax_joint.scatter(
            df.loc[highlight_mask, x_col],
            df.loc[highlight_mask, y_col],
            s=120,
            facecolors="none",
            edgecolors=config.color_palette["high_error"],
            linewidth=2,
            zorder=5,
            label="Largest errors"
        )

    # Marginals
    ax_xhist.hist(df[x_col], bins=30, color=color, alpha=0.7)
    ax_yhist.hist(df[y_col], bins=30, orientation="horizontal",
                  color=config.color_palette["llm"], alpha=0.7)

    ax_xhist.axis("off")
    ax_yhist.axis("off")

    # Labels
    ax_joint.set_xlabel(label_x, fontsize=fontsize)
    ax_joint.set_ylabel(label_y, fontsize=fontsize)
    if title:
        ax_joint.set_title(title, fontsize=fontsize + 2)
        ax_joint.legend(fontsize=fontsize - 2, loc="upper left")
    
    ax_joint.tick_params(axis='both', which='major', labelsize=fontsize)

    # Metrics annotation
    ax_joint.text(
        0.05, 0.9,
        f"Bias = {bias:.2f} bits\nMAE = {mae:.2f} bits",
        transform=ax_joint.transAxes,
        ha="left", va="top",
        fontsize=fontsize - 2,
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none")
    )
        

    return ax_joint

### Hugging Face models functions
def get_hf_model_entropy(prompt, temperature = 1.0, top_p = 1.0, top_k=70):
    '''
    Calculate the entropy of a sentence using a pre-trained LM.
    
    Parameteres:
    - Prompt (str): The input sentence.
    - Temperature (float): Temperature scaling for logits (controls randomness).
    - Top_p (float): Nucleus sampling threshold (0 < top_p < 1).
    - Top_k (int): Number of top tokens to consider.
    
    Returns: 
    - clean_probs (dict): Dictionary of predicted probabilities for each end-word.
    - model_entropy (float): Entropy of the sentence based on the predictions
    '''
    
    # Tokenize the input sentence
    inputs = tokenizer(prompt, return_tensors='pt', add_special_tokens=False) #Convert the prompt into numeric tokens
    input_ids = inputs['input_ids']

    # Get the model outputs
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    # Check if the sentence ends with <mask>
    if tokenizer.mask_token_id and tokenizer.mask_token_id in input_ids:
        # Get the index of the <mask> token
        mask_token_index = torch.where(input_ids == tokenizer.mask_token_id)[1]
        # Get the logits for the <mask> token
        logits_last_word = logits[0, mask_token_index, :].squeeze()  # Shape: (vocab_size, )
    else:
        # Get the logits for the last word
        logits_last_word = logits[0, -1, :]  # Shape: (vocab_size, )

    # Get the top-k words
    topk_logits, topk_indices = torch.topk(logits_last_word, top_k)
    topk_tokens = [tokenizer.decode([idx.item()]) for idx in topk_indices]
    
    # Apply temperature scaling
    scaled_logits = topk_logits / temperature
    
    # Apply top-p (nucleus) sampling
    sorted_indices = torch.argsort(scaled_logits, descending=True)
    cumulative_probs = torch.cumsum(torch.softmax(scaled_logits, dim=-1), dim=-1)
    top_p_mask = cumulative_probs <= top_p
    top_p_indices = sorted_indices[top_p_mask]

    # Get the final tokens and their probabilities
    final_tokens = [topk_tokens[idx] for idx in top_p_indices]
    final_probs = torch.softmax(scaled_logits[top_p_indices], dim=-1).cpu().numpy()
    
    # Normalize and clean the probabilities
    token_probs = dict(zip(final_tokens, final_probs))
    clean_probs = {}
    
    for token, prob in token_probs.items():
        # Normalize casing: convert to lowercase
        normalized_token = token.lower().strip()
        
        # Remove non-alphabetic characters (punctuation, digits, etc.)
        normalized_token = re.sub(r'[^a-zA-Z]', '', normalized_token)
        
        # If the token is valid (non-empty), aggregate probabilities in the final dictionary
        if normalized_token:
            if normalized_token in clean_probs:
                clean_probs[normalized_token] += prob
            else:
                clean_probs[normalized_token] = prob
        
    # Normalize the probabilities
    total_prob = sum(clean_probs.values())
    if total_prob > 0:
        for token in clean_probs:
            clean_probs[token] /= total_prob
    
    # Compute entropy from the final probabilities
    model_entropy = entropy(list(clean_probs.values()), base=2)
    
    # Return predicted probabilities and entropy for the sentence
    return clean_probs, model_entropy

def store_hf_predictions(df, pred_function = get_hf_model_entropy, temperature = 1.0, top_p = 1.0):
    '''
    Stores the model-predicted entropies in the human-obtained entropies DataFrame.
    
    Parameters:
    - df (DataFrame): dataframe to which we want to map the predicted probabilities
    - pred_function (function): function used to generate model probabilities
    
    Returns:
    - df (DataFrame): the original dataframe with new columns appended. 
    '''
    
    # Create empty columns to store the predicted tokens and their probability, and the predicted entropy
    df['predicted entropy'] = np.nan
    df['predicted probs'] = None
    
    # Iterate through all of the sentences in the DataFrame
    for index, row in df.iterrows():
        print("Processing sentence:", row['sentence'])
        sentence = row['sentence']

        # Get the model predicted probability distribution and entropy for that sentence with the chosen function
        model_probs, model_entropy = pred_function(sentence, temperature, top_p)

        # Append the predicted probability and entropy to the empty columns in our original dataframe
        if model_probs:
            df.at[index, "predicted entropy"] = model_entropy
            df.at[index, "predicted probs"] = model_probs
            
        # Skip the sentence if model_probs is None (no valid tokens) 
        else:
            print(f"No valid tokens found for sentence: {sentence}")
    
    # Return the dataframe with new columns 
    return df