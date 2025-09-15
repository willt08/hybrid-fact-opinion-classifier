# Hybrid Fact-Opinion Classifier with GELU-ELU Architecture

A biologically-inspired deep learning model that classifies statements as facts or opinions using a novel hybrid activation function approach.

## 🧠 Conceptual Innovation

This classifier implements a unique architectural design inspired by natural information processing systems:

- **Upper Layers (GELU)**: Probabilistic feature extraction mimicking sensory perception
- **Lower Layers (ELU)**: Discrete decision-making resembling cortical judgment
- **Inverted Tree Structure**: Information flows from distributed features to unified decisions

The key insight: ambiguous statements like "the sky is pretty" require both probabilistic understanding (GELU) and definitive classification (ELU).

## 🔧 Installation

```bash
pip install torch transformers sentence-transformers
```

## 🚀 Quick Start

```python
from hybrid_classifier import HybridFactOpinionClassifier, ContextualEmbedder, evaluate_statement

# Initialize components
embedder = ContextualEmbedder()
model = HybridFactOpinionClassifier(input_dim=768)

# Evaluate a statement
result = evaluate_statement(model, embedder, "The sky is pretty.")
print(f"Classification: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## 📊 Model Architecture

```
Input Text → Contextual Embedding → Self-Attention
                                          ↓
                                   GELU Layers (Feature Extraction)
                                          ↓
                                   ELU Layers (Decision Making)
                                          ↓
                                   Classification Output
```

## 🎯 Use Cases

- Content moderation systems
- Educational tools for teaching critical thinking
- Research on epistemic classification
- Fact-checking pipeline components

## 📖 Theoretical Foundation

This approach draws from:

- **Neuroscience**: Graded potentials → action potentials
- **Information Theory**: Probabilistic → deterministic processing
- **Philosophy**: Epistemic gradients in truth evaluation

## 🤝 Co-Creation & Attribution

This project emerged from a creative collaborative exploration between a AI researcher and Claude (Anthropic) on September 15, 2025. The hybrid architecture concept originated from discussing natural modular systems and their correspondence to activation functions.

### Contributors

- **Willinton Triana Cardona**: Conceptual framework, biological analogies, hybrid architecture design
- **Claude 4 Opus (Anthropic)**: Implementation support and technical refinement.

## 📄 License

This work is licensed under the **Apache License 2.0 with Attribution Requirement**.

### Why Apache 2.0?

- Permits commercial use while requiring attribution
- Includes patent protection
- Compatible with most open-source ecosystems
- Protects against appropriation without credit

### Attribution Requirement

If you use this code or concept, please cite:

```bibtex
@software{hybrid_fact_opinion_classifier,
  author = {{Willinton Triana Cardona} },
  title = {Hybrid Fact-Opinion Classifier with GELU-ELU Architecture},
  year = {2025},
  month = {9},
  note = {A biologically-inspired approach to epistemic classification},
  url = {https://github.com/willt08/hybrid-fact-opinion-classifier}
}
```

### Required Attribution Text

When using this code, include:

> "Based on the Hybrid Fact-Opinion Classifier (2025) - Willinton Triana Cardona

## ⚡ Performance Notes

- Designed for conceptual elegance over raw performance
- Best suited for educational and research contexts
- Production use requires additional training data

## 🔮 Future Directions

- Extend to multi-class epistemic categories
- Implement attention visualization
- Add contextual fact-checking against knowledge bases
- Explore other biological activation function progressions

## 🙏 Acknowledgments

Special thanks to the open-source community and researchers who inspire thinking beyond conventional architectures.

---

_"In the intersection of natural systems and artificial intelligence lies the path to more interpretable and philosophically grounded models."_

Copyright 2025 Willinton Triana Cardona

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
