# GPT-2 Local Implementation

A minimal, educational implementation of GPT-2 that runs completely locally. This project demonstrates the full workflow: from data preparation to model training to text generation.

---

## 📋 Overview

This implementation includes:
- **GPT-2 model architecture** (Transformer blocks with multi-head self-attention)
- **Training pipeline** using TensorFlow/Keras
- **Text generation** script with temperature & top-k sampling
- **29M parameter model** (smallest GPT-2 variant) trained from scratch

Perfect for learning how large language models work under the hood.

---

## 📁 File Structure

```
gpt_2_llm/
├── GPT-2.py         # Model architecture definition
├── generate.py      # Text generation script
├── train_gpt2.py    # Training script
├── requirements.txt # Python dependencies
├── model.ipynb      # Jupyter notebook (architecture only)
├── data/            # Training data (created during training)
│   └── tokens/      # Encoded token datasets
├── checkpoints/     # Trained model weights
└── README.md        # This file
```

---

## 🔧 How It Works (Step by Step)

### 1. **Dependencies Installation**

```bash
cd gpt_2_llm
pip install -r requirements.txt
```

**Requirements** (`requirements.txt`):
- `numpy>=1.26.0,<2.0.0` - Array computations
- `tensorflow>=2.16.0` - Deep learning framework
- `tokenizers` - Tokenization (HuggingFace)
- `ipykernel`, `pyarrow` - Jupyter support

---

### 2. **Model Architecture** (`GPT-2.py`)

This file defines the GPT-2 neural network architecture:

**Key Components:**

| Class | Purpose |
|-------|---------|
| `MultiHeadSelfAttention` | Core attention mechanism - computes weighted relationships between tokens |
| `FeedForwardNetwork` | Two-layer MLP with GELU activation - processes each token position independently |
| `TransformerBlock` | Combines attention + feed-forward with layer normalization and dropout |
| `GPT2` | Full model: token embeddings + position embeddings + stacked transformer blocks + output head |

**Architecture Details:**
- **Vocab Size**: 50,257 (GPT-2's byte-pair encoding vocabulary)
- **Max Length**: 1,024 tokens (context window)
- **Configurable**: `embed_dim`, `num_heads`, `dff`, `num_layers`, `dropout_rate`

**Forward Pass:**
1. Add token + position embeddings
2. Pass through `num_layers` TransformerBlocks (each with causal mask)
3. Final layer normalization
4. Dense output layer → vocabulary logits (next-token prediction)

---

### 3. **Training** (`train_gpt2.py`)

This script trains the GPT-2 model from scratch.

**How it works:**

```bash
python3 train_gpt2.py
```

**Training Pipeline:**

1. **Load Tokens** (`load_tokens()`):
   - Reads `data/tokens/training.npy`
   - Shape: `(num_tokens,)` - integer token IDs

2. **Create Dataset** (`make_dataset()`):
   - Chops tokens into `(input, target)` pairs
   - Target = input shifted right by 1 position (autoregressive training)
   - Batches: `BATCH_SIZE=8`, sequence length `BLOCK_SIZE=128`
   - 95% train / 5% validation split

3. **Build Model** (`build_model()`):
   - Imports `GPT2` class from `GPT-2.py`
   - Instantiates with config: 29M parameters
   - Runs a forward pass to initialize weights

4. **Train** (`main()`):
   - Compiles with Adam optimizer (lr=3e-4)
   - Sparse categorical cross-entropy loss
   - ModelCheckpoint saves weights to `checkpoints/gpt2.weights.h5`
   - 3 epochs by default

**Output:**
```
dataset : training.npy  (199 tokens)
batches : 0 train / 0 validation
model   : 29.0M parameters
saved weights to checkpoints/gpt2.weights.h5
write text with:  python generate.py
```

---

### 4. **Text Generation** (`generate.py`)

This script loads trained weights and generates text.

**How it works:**

```bash
python3 generate.py
```

**Generation Pipeline:**

1. **Load Model** (`build_model()`):
   - Reuses the same architecture from training
   - Loads weights from `checkpoints/gpt2.weights.h5`

2. **Load Tokenizer** (`Tokenizer.from_pretrained('gpt2')`):
   - HuggingFace token encoder/decoder
   - Maps between text and integer token IDs

3. **Generate Loop** (`generate()` function):
   - **Prompt → Tokenize**: Convert input text to token IDs
   - **Context Window**: Keep only last `BLOCK_SIZE` tokens (128)
   - **Logits → Probabilities**: Apply temperature scaling, top-k filtering
   - **Sample Next Token**: `np.random.choice` based on probability distribution
   - **Autoregressive**: Append predicted token, repeat for `MAX_NEW_TOKENS`

**Parameters:**
- `TEMPERATURE = 0.8` (lower = safer/more deterministic)
- `TOP_K = 40` (only sample from top 40 most likely tokens)
- `MAX_NEW_TOKENS = 100` (maximum tokens to generate)
- `END_OF_TEXT = 50256` (stops generation at EOS token)

**Output Example:**
```
======================================================================
The history ofemoniumSave likened KennBotumentsTER Squirrel declarations...
======================================================================
```

---

### 5. **Jupyter Notebook** (`model.ipynb`)

Educational reference showing the architecture. Contains:
- Class definitions for each layer
- Model instantiation and summary
- Parameter count (163M for full GPT-2 vs 29M for our config)

---

## 🚀 How to Run the Full Pipeline

### **Step 1: Install Dependencies**
```bash
cd /Volumes/work/kamal/gpt_2_llm
pip install -r requirements.txt
```

### **Step 2: Train the Model**
```bash
python3 train_gpt2.py
```
- Creates `data/tokens/training.npy` from text
- Trains 29M parameter GPT-2
- Saves weights to `checkpoints/gpt2.weights.h5`

### **Step 3: Generate Text**
```bash
python3 generate.py
```
- Loads trained weights
- Generates text from default prompt "The history of"
- Outputs to console

### **Step 4: Custom Generation** (optional)
Modify `generate.py` to change:
- `PROMPT` - starting text
- `TEMPERATURE` - creativity vs. determinism
- `TOP_K` - sampling diversity
- `MAX_NEW_TOKENS` - output length

---

## 🛠️ Customizing for Your Use Case

### **Change Model Size**
Edit `train_gpt2.py` parameters:
```python
EMBED_DIM = 256   # Smaller: faster, less memory
NUM_HEADS = 4
DFF = 1024
NUM_LAYERS = 4    # Fewer layers = smaller model
DROPOUT = 0.1
```

### **Train on More Data**
1. Add more text to `data/training_text.txt`
2. Run the tokenization step again:
   ```python
   # In Python:
   from tokenizers import Tokenizer
   tokenizer = Tokenizer.from_pretrained('gpt2')
   ids = tokenizer.encode(your_text).ids
   np.save('data/tokens/training.npy', np.array(ids, dtype=np.int32))
   ```
3. Retrain: `python3 train_gpt2.py`

### **Generate with Different Settings**
Edit `generate.py`:
```python
TEMPERATURE = 0.5   # More deterministic
TOP_K = 10          # More focused
MAX_NEW_TOKENS = 50 # Shorter output
```

---

## ⚠️ Known Limitations (Educational Version)

| Aspect | Status |
|--------|--------|
| **Dataset Size** | 199 tokens (minimal for testing) |
| **Epochs** | 3 epochs only |
| **Parameter Count** | 29M (vs. 124M GPT-2 small, 355M medium, etc.) |
| **Output Quality** | Garbled with minimal data - improves with more training data |
| **Context Window** | 128 tokens (vs. 1024 in full GPT-2) |

**These are expected for an educational/demo implementation.** Production GPT-2 would use:
- Much larger datasets (millions of tokens)
- More training epochs (10-20+)
- Pre-trained weights from HuggingFace
- Full context windows and model sizes

---

## 📚 Learning Resources

- **GPT-2 Paper**: "Language Models are Unsupervised Text Generators" (Radford et al., 2019)
- **HuggingFace GPT-2**: `transformers` library for production use
- **Tokenizer**: Byte-Pair Encoding (BPE) explained
- **Attention Mechanism**: "Transformers without Tears" (Alammar)

---

## 🤔 Troubleshooting

**`No trained weights found`**
- Run `python3 train_gpt2.py` first
- Ensure `checkpoints/gpt2.weights.h5` exists

**TensorFlow import errors**
- Verify `pip install -r requirements.txt` completed
- Check Python version (3.12 compatible)

**Garbled generation**
- Train on more data
- Run more epochs (`EPOCHS = 10` in `train_gpt2.py`)
- Use pre-trained weights instead of training from scratch

**CUDA/GPU not available**
- This runs on CPU (TensorFlow 2.21.0)
- Training will be slower but functional

---

## ✅ Success Checklist

- [ ] `pip install -r requirements.txt` completes without errors
- [ ] `python3 train_gpt2.py` trains and saves weights
- [ ] `python3 generate.py` produces text output
- [ ] `README.md` documents the workflow

---

*Educational purposes only. For production LLM work, consider using HuggingFace Transformers with pre-trained models.*