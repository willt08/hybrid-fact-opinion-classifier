import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from transformers import AutoTokenizer, AutoModel
import warnings

warnings.filterwarnings("ignore")


class HybridFactOpinionClassifier(nn.Module):
    """
    Inverted tree architecture for fact/opinion classification
    Upper layers: GELU activation for probabilistic feature extraction
    Lower layers: ELU activation for discrete decision boundaries
    """

    def __init__(self, input_dim=768, hidden_dims=[512, 256, 128], num_classes=2):
        super().__init__()

        # Upper layers with GELU (feature extraction)
        self.feature_layers = nn.ModuleList()
        prev_dim = input_dim

        for i, hidden_dim in enumerate(hidden_dims[:2]):  # First 2 layers use GELU
            self.feature_layers.append(nn.Linear(prev_dim, hidden_dim))
            self.feature_layers.append(nn.BatchNorm1d(hidden_dim))
            self.feature_layers.append(nn.GELU())
            self.feature_layers.append(nn.Dropout(0.3))
            prev_dim = hidden_dim

        # Lower layers with ELU (decision making)
        self.decision_layers = nn.ModuleList()

        for hidden_dim in hidden_dims[2:]:  # Remaining layers use ELU
            self.decision_layers.append(nn.Linear(prev_dim, hidden_dim))
            self.decision_layers.append(nn.BatchNorm1d(hidden_dim))
            self.decision_layers.append(nn.ELU(alpha=1.0))
            self.decision_layers.append(nn.Dropout(0.2))
            prev_dim = hidden_dim

        # Final classification layer
        self.classifier = nn.Linear(prev_dim, num_classes)

        # Attention mechanism for context understanding
        self.attention = nn.MultiheadAttention(input_dim, num_heads=8, batch_first=True)

    def forward(self, x, mask=None):
        # Apply self-attention for contextual understanding
        if len(x.shape) == 3:  # If sequence input
            attended, _ = self.attention(x, x, x, key_padding_mask=mask)
            x = attended.mean(dim=1)  # Global average pooling

        # Upper layers: GELU-based feature extraction
        for layer in self.feature_layers:
            x = layer(x)

        # Lower layers: ELU-based decision making
        for layer in self.decision_layers:
            x = layer(x)

        # Final classification
        logits = self.classifier(x)
        return logits


class FactOpinionDataset:
    """
    Dataset handler for fact/opinion classification
    """

    def __init__(self):
        # Example training data
        self.data = [
            # Facts (label: 0)
            ("The Earth orbits the Sun.", 0),
            ("Water boils at 100°C at sea level.", 0),
            ("Paris is the capital of France.", 0),
            ("The speed of light is 299,792,458 m/s.", 0),
            ("Humans have 46 chromosomes.", 0),
            # Opinions (label: 1)
            ("The sky is pretty.", 1),
            ("Chocolate ice cream is the best flavor.", 1),
            ("Classical music is more sophisticated than pop.", 1),
            ("Summer is the most enjoyable season.", 1),
            ("Dogs make better pets than cats.", 1),
            # Ambiguous cases
            ("The sky is blue.", 0),  # Fact (usually)
            ("The sky looks beautiful today.", 1),  # Opinion
            ("This painting is from the Renaissance period.", 0),  # Fact
            ("This painting is a masterpiece.", 1),  # Opinion
        ]

    def get_data(self):
        texts, labels = zip(*self.data)
        return list(texts), list(labels)


class ContextualEmbedder:
    """
    Convert text to contextual embeddings using pre-trained models
    """

    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    def encode(self, texts):
        encoded = self.tokenizer(
            texts, padding=True, truncation=True, return_tensors="pt", max_length=128
        )

        with torch.no_grad():
            outputs = self.model(**encoded)
            # Use CLS token representation
            embeddings = outputs.last_hidden_state[:, 0, :]

        return embeddings


def train_model(model, train_data, train_labels, epochs=50, lr=0.001):
    """
    Train the hybrid model
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    model.train()

    for epoch in range(epochs):
        optimizer.zero_grad()

        # Forward pass
        outputs = model(train_data)
        loss = criterion(outputs, train_labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}")

    return model


def evaluate_statement(model, embedder, statement):
    """
    Evaluate whether a statement is fact or opinion
    """
    model.eval()

    # Encode the statement
    embedding = embedder.encode([statement])

    # Get prediction
    with torch.no_grad():
        logits = model(embedding)
        probs = F.softmax(logits, dim=1)
        prediction = torch.argmax(logits, dim=1).item()

    return {
        "statement": statement,
        "prediction": "Fact" if prediction == 0 else "Opinion",
        "confidence": probs[0, prediction].item(),
        "fact_probability": probs[0, 0].item(),
        "opinion_probability": probs[0, 1].item(),
    }


def main():
    print("Initializing Hybrid Fact-Opinion Classifier...")
    print("=" * 50)

    # Initialize components
    dataset = FactOpinionDataset()
    texts, labels = dataset.get_data()

    print("Loading contextual embedder...")
    embedder = ContextualEmbedder()

    print("Encoding training data...")
    embeddings = embedder.encode(texts)
    labels_tensor = torch.tensor(labels, dtype=torch.long)

    # Initialize model
    input_dim = embeddings.shape[1]
    model = HybridFactOpinionClassifier(input_dim=input_dim)

    print(f"\nModel Architecture:")
    print(f"- Upper layers (GELU): Extract factual features")
    print(f"- Lower layers (ELU): Make discrete decisions")
    print(f"- Input dimension: {input_dim}")

    # Train model
    print("\nTraining model...")
    model = train_model(model, embeddings, labels_tensor, epochs=50)

    # Test on example statements
    print("\n" + "=" * 50)
    print("Testing on example statements:")
    print("=" * 50)

    test_statements = [
        "The sky is pretty.",
        "The sky is blue.",
        "Water freezes at 0°C.",
        "Pizza tastes amazing.",
        "The Earth is approximately 4.5 billion years old.",
        "Modern art is overrated.",
        "The sun rises in the east.",
        "Coffee is the best beverage.",
        "Gravity accelerates objects at 9.8 m/s² on Earth.",
        "The weather is perfect today.",
    ]

    for statement in test_statements:
        result = evaluate_statement(model, embedder, statement)
        print(f"\nStatement: '{result['statement']}'")
        print(f"Classification: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(
            f"Probabilities - Fact: {result['fact_probability']:.2%}, "
            f"Opinion: {result['opinion_probability']:.2%}"
        )


if __name__ == "__main__":
    main()
