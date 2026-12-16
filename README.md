# Millia: LoRA fine-tuning and persona steering on Qwen2.5

Can a small language model take on a consistent personality? This project tries two approaches with a character called Millia, a cheerful AI assistant:

1. **LoRA fine-tuning:** train a small adapter on example conversations.
2. **Persona vectors:** find the direction in the model's activations that separates Millia's replies from the base model's, then add it during generation.

## Method

**Fine-tuning.** Qwen2.5-1.5B-Instruct is trained with LoRA (rank 8, alpha 16, attention projections only) on 72 question-and-answer pairs for 5 epochs. This trains 2.18M parameters, 0.14% of the model. Loss is computed only on Millia's replies.

**Persona vectors.** For 57 prompts, each with a Millia reply and a base-model reply:

- average the hidden states over the reply tokens at every layer
- subtract the base-model average from the Millia average
- average that difference over all prompts to get one vector per layer

**Steering.** A forward hook adds the vector, times a strength, to a chosen layer's output during generation. The notebooks try a range of strengths, and both single-layer and multi-layer steering.

## Results so far

- **Training loss** fell from 3.00 to 2.21. There is no held-out set, so this does not show how well the persona generalizes.
- **Direction consistency:** with Qwen2.5-0.5B and no adapter, the average pairwise cosine similarity between the 57 difference vectors rises from 0.14 at the embedding layer to 0.31 in the middle layers (13 and 14). It is highest, 0.34, at the final layer. The prompts share a common direction, but only partly.
- **Steering** has only been checked by reading a few sampled outputs. Higher strengths sometimes sound more casual, but the model often still describes itself as a generic AI language model.

## Limitations

- The dataset is small.
- There is no quantitative measure of persona strength or of response quality under steering.
- Sampled outputs vary between runs.

Next steps: a held-out prompt set, a persona score, and a comparison of prompting, LoRA and steering on the same prompts.

## Notebooks

| Notebook | Purpose |
|---|---|
| `Assistant/Millia_LoRA_Training.ipynb` | Trains and saves the LoRA adapter |
| `Assistant/Milliaver2.ipynb` | Chat with the fine-tuned model |
| `Assistant/Millia_persona_calculator.ipynb` | Persona vectors from the fine-tuned model, and steering |
| `Assistant/Persona_vector_Millia.ipynb` | Persona vectors from the base 0.5B model, and steering |
| `Assistant/Millia.ipynb` | First version, using the 0.5B model |
| `Expert Study/` | Small experiments: a warm vs. detached steering vector, and a tiny mixture-of-experts model |
| `Test/` | Early tests and base-model replies |

## Running it

```bash
pip install torch transformers peft datasets accelerate numpy matplotlib jupyter
```

Start with `Millia_LoRA_Training.ipynb`, because the trained adapter is not included in this repository. It is written for Apple silicon (`mps`); change the device line to run it elsewhere. Run each notebook from its own folder, since file paths are relative.

Built by Karin Roley.
