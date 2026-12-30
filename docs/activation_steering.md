# Activation Steering Explained

## What Is Activation Steering?
Inside a transformer language model, each decoder layer outputs a hidden-state tensor of shape `[batch_size, sequence_length, hidden_size]`. These internal activations encode semantic concepts, including **writing tone** (e.g., friendly vs. formal).

Instead of adding instructions to the prompt, activation steering shifts those internal activations during text generation.

## Step 1: Building the Steering Vector
Given paired examples for a **Target Tone** (e.g., *Friendly*) and a **Contrast Tone** (e.g., *Formal*), we pass each example through the model and record the hidden state of the final token at decoder layer $L$:

$$\text{Steering Vector} = \text{Average Activation of Target Tone} - \text{Average Activation of Contrast Tone}$$

Optionally, we L2-normalize the vector so its magnitude is `1.0`, making the **Steering Strength** slider consistent across different layers.

## Step 2: Applying the Steering Vector During Generation
During `model.generate(...)`, a PyTorch **forward hook** (`SteeringHook`) intercepts the output of layer $L$ at every forward pass and adds the scaled vector:

$$\text{Steered Activation} = \text{Original Activation} + (\text{Steering Strength} \times \text{Steering Vector})$$

- **Positive strength** (e.g. `+1.5`) pushes the model toward the Target Tone.
- **Zero strength** (`0.0`) leaves the model unchanged.
- **Negative strength** (e.g. `-1.5`) pushes the model toward the Contrast Tone.
- After generation finishes (or if an error occurs), the hook is immediately removed so future generations are unaffected.
