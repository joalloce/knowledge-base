# PyTorch Basics

Tensors, automatic differentiation, and building neural networks — the practical engine behind modern AI research.

## Why PyTorch

PyTorch is the dominant framework for AI research and increasingly for production. Its "define-by-run" approach (dynamic computation graph) makes debugging natural — it's just Python.

## Tensors

Tensors are PyTorch's equivalent of NumPy arrays, with two critical additions: GPU acceleration and automatic differentiation.

### Creating Tensors

```python
import torch

# From data
t = torch.tensor([1.0, 2.0, 3.0])
T = torch.tensor([[1, 2], [3, 4]], dtype=torch.float32)

# Common constructors
torch.zeros(3, 4)
torch.ones(2, 3)
torch.eye(3)
torch.arange(0, 10, 2)
torch.linspace(0, 1, 5)
torch.empty(3, 4)                    # Uninitialized
torch.rand(3, 4)                     # Uniform [0, 1)
torch.randn(3, 4)                    # Standard normal
torch.full((2, 3), 7.0)

# Like another tensor (same device, dtype)
torch.zeros_like(t)
torch.randn_like(T)
```

### Device Management

```python
# Check availability
torch.cuda.is_available()            # NVIDIA GPU
torch.backends.mps.is_available()    # Apple Silicon GPU

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Move tensors
t = t.to(device)
t = t.cuda()                         # Shorthand for NVIDIA
t = t.cpu()                          # Back to CPU

# Create on device directly
t = torch.randn(3, 4, device=device)
```

### Operations

```python
# Element-wise (same as NumPy)
a + b, a * b, a / b, a ** 2
torch.exp(a), torch.log(a), torch.sqrt(a)

# Matrix operations
A @ B                                # Matrix multiply
torch.matmul(A, B)                   # Same thing
torch.mm(A, B)                       # 2D only (no batch)
torch.bmm(batch_A, batch_B)          # Batched 3D only

# Reductions
t.sum(), t.mean(), t.std()
t.sum(dim=0)                         # Sum along axis 0
t.max(dim=1)                         # Returns (values, indices)
t.argmax(dim=-1)                     # Index of max

# Reshaping
t.view(3, 4)                         # Reshape (must be contiguous)
t.reshape(3, 4)                      # Reshape (always works)
t.unsqueeze(0)                       # Add dimension: (n,) → (1, n)
t.squeeze(0)                         # Remove dimension of size 1
t.permute(1, 0, 2)                   # Reorder dimensions
t.transpose(0, 1)                    # Swap two dimensions
t.contiguous()                       # Make memory contiguous

# Concatenation
torch.cat([t1, t2], dim=0)           # Concatenate along axis
torch.stack([t1, t2], dim=0)         # Stack as new dimension
```

## Autograd (Automatic Differentiation)

PyTorch tracks operations on tensors and can compute gradients automatically.

```python
# Enable gradient tracking
x = torch.tensor([2.0, 3.0], requires_grad=True)

# Forward pass: compute some function
y = x ** 2 + 3 * x + 1
loss = y.sum()

# Backward pass: compute gradients
loss.backward()

# Gradients are stored on the tensors
print(x.grad)  # dy/dx = 2x + 3 → [7.0, 9.0]
```

### Key Autograd Concepts

| Concept | Description |
|---------|-------------|
| `requires_grad=True` | Tells PyTorch to track operations on this tensor |
| `.backward()` | Computes gradients via backpropagation |
| `.grad` | Stores the computed gradient |
| `torch.no_grad()` | Context manager to disable gradient tracking (inference) |
| `.detach()` | Returns a new tensor detached from the computation graph |
| `grad_fn` | Reference to the operation that created the tensor |

### Practical Patterns

```python
# Inference mode (fastest, no gradient tracking)
with torch.no_grad():
    predictions = model(input_data)

# Alternative: inference_mode (even faster, stricter)
with torch.inference_mode():
    predictions = model(input_data)

# Zeroing gradients (required before each backward pass)
optimizer.zero_grad()   # or model.zero_grad()

# Gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

## Building Models with nn.Module

```python
import torch.nn as nn

class SimpleClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.layer2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.layer2(x)
        return x

model = SimpleClassifier(768, 256, 10)
model = model.to(device)
```

### Common Layers

| Layer | Purpose | Typical Use |
|-------|---------|-------------|
| `nn.Linear(in, out)` | Fully connected layer | Every network |
| `nn.Embedding(num, dim)` | Lookup table | Token embeddings |
| `nn.LayerNorm(dim)` | Layer normalization | Transformers |
| `nn.Dropout(p)` | Regularization | Between layers |
| `nn.ReLU()` / `nn.GELU()` | Activation | Between linear layers |
| `nn.Softmax(dim)` | Probability output | Classification head |
| `nn.MultiheadAttention(d, h)` | Multi-head attention | Transformer blocks |
| `nn.TransformerEncoderLayer` | Full Transformer layer | Encoder models |

### Model Inspection

```python
# Count parameters
total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Parameters: {total:,} total, {trainable:,} trainable")

# List named parameters
for name, param in model.named_parameters():
    print(f"{name}: {param.shape}")

# Model summary (install torchinfo)
from torchinfo import summary
summary(model, input_size=(1, 768))
```

## Training Loop

```python
# Setup
model = SimpleClassifier(768, 256, 10).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
criterion = nn.CrossEntropyLoss()
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

# Training
model.train()
for epoch in range(num_epochs):
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)

        # Forward
        logits = model(batch_x)
        loss = criterion(logits, batch_y)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

# Evaluation
model.eval()
with torch.no_grad():
    for batch_x, batch_y in val_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        logits = model(batch_x)
        predictions = logits.argmax(dim=-1)
```

### Optimizers

| Optimizer | When to Use |
|-----------|-------------|
| `SGD` | Baselines, convex problems |
| `Adam` | General purpose |
| `AdamW` | Transformer training (decoupled weight decay) |
| `Adafactor` | Memory-efficient Adam alternative (large models) |

### Loss Functions

| Loss | Use Case |
|------|----------|
| `nn.CrossEntropyLoss()` | Classification (logits → labels) |
| `nn.BCEWithLogitsLoss()` | Binary/multi-label classification |
| `nn.MSELoss()` | Regression |
| `nn.CosineEmbeddingLoss()` | Embedding similarity learning |
| `nn.TripletMarginLoss()` | Contrastive learning (anchor, positive, negative) |

## DataLoader

```python
from torch.utils.data import Dataset, DataLoader

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "label": torch.tensor(self.labels[idx])
        }

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True,          # Shuffle for training
    num_workers=4,         # Parallel data loading
    pin_memory=True,       # Faster CPU→GPU transfer
    drop_last=True         # Drop incomplete last batch
)
```

## Saving and Loading

```python
# Save model weights only (recommended)
torch.save(model.state_dict(), "model.pt")

# Load weights
model = SimpleClassifier(768, 256, 10)
model.load_state_dict(torch.load("model.pt", map_location=device))

# Save full checkpoint (for resuming training)
torch.save({
    "epoch": epoch,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "loss": loss,
}, "checkpoint.pt")

# Load checkpoint
checkpoint = torch.load("checkpoint.pt", map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
```

## Mixed Precision Training

Uses float16 for speed while keeping float32 for numerical stability:

```python
from torch.amp import autocast, GradScaler

scaler = GradScaler()

for batch_x, batch_y in train_loader:
    optimizer.zero_grad()

    with autocast(device_type="cuda"):      # Forward in float16
        logits = model(batch_x)
        loss = criterion(logits, batch_y)

    scaler.scale(loss).backward()           # Scaled backward
    scaler.unscale_(optimizer)              # Unscale for clipping
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)                  # Optimizer step
    scaler.update()                         # Update scale factor
```

**Speedup:** 1.5-3x on modern GPUs (A100, H100) with minimal accuracy impact.

## Debugging Tips

| Issue | Diagnosis |
|-------|-----------|
| `RuntimeError: size mismatch` | Print shapes at each step: `print(x.shape)` |
| NaN loss | Check for division by zero, log of zero; reduce learning rate |
| GPU out of memory | Reduce batch size; use gradient accumulation; use mixed precision |
| Slow training | Profile with `torch.profiler`; check data loading bottleneck |
| Gradients all zero | Check if `requires_grad=True`; check for detached tensors |
