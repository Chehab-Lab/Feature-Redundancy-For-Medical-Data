from transformers import AutoImageProcessor, AutoModel
import open_clip
from PIL import Image
import torch
import os


def get_encoder(encoder_id, device="cuda"):
    # Where to download the models, None = default Hugging Face cache
    cache_dir = os.environ.get("FRFMD_MODELS_CACHE")
    # BioMedCLIP uses OpenCLIP instead of Hugging Face Transformers
    if "biomedclip" in encoder_id.lower():
        encoder, _, image_processor = open_clip.create_model_and_transforms(f"hf-hub:{encoder_id}", cache_dir=cache_dir)
        encoder = encoder.to(device)
    # Google ViT, OpenAI CLIP, DINOv3 and RAD-DINO
    else:
        image_processor = AutoImageProcessor.from_pretrained(encoder_id, cache_dir=cache_dir)
        encoder = AutoModel.from_pretrained(encoder_id, cache_dir=cache_dir).to(device)
    encoder.eval()
    return encoder, image_processor


def get_hidden_states(encoder, X):

    # Output of the embedding layer, then the output of every transformer block
    with torch.inference_mode():

        # OpenAI CLIP
        if hasattr(encoder, "vision_model"):
            return encoder.vision_model(pixel_values=X, output_hidden_states=True).hidden_states

        # BioMedCLIP: the timm trunk has no hidden states, collect them block by block
        elif hasattr(encoder, "visual"):
            trunk = encoder.visual.trunk
            x = trunk.norm_pre(trunk.patch_drop(trunk._pos_embed(trunk.patch_embed(X))))
            hidden_states = [x]
            for block in trunk.blocks:
                x = block(x)
                hidden_states.append(x)
            return hidden_states

        # Google ViT, DINOv3 and RAD-DINO
        else:
            return encoder(pixel_values=X, output_hidden_states=True).hidden_states


def get_features(encoder, X, layer, device="cuda", pooling="cls"):

    hidden_states = get_hidden_states(encoder, X.to(device))

    # layer = transformer block number, without the embedding layer:
    # 1 = first block, n_layers = last block, negative = from the end (-1 = last)
    n_layers = len(hidden_states) - 1
    if not (1 <= layer <= n_layers or -n_layers <= layer <= -1):
        raise ValueError(f"layer must be in 1..{n_layers} or -{n_layers}..-1, got {layer}")

    # hidden_states[0] is the embedding layer, so block k is hidden_states[k]
    output = hidden_states[layer]

    if pooling == "mean":
        output = output.mean(dim=1)
    elif pooling == "max":
        output = output.max(dim=1).values
    elif pooling == "cls":
        output = output[:, 0, :]
        
    return output


def get_transform(image_processor):

    # Hugging Face processors take a PIL image and return a batch
    if hasattr(image_processor, "preprocess"):
        return lambda image: image_processor(images=image, return_tensors="pt")["pixel_values"][0]

    # OpenCLIP transforms already take a PIL image and return a tensor
    return image_processor


def test_encoder(encoder_id):

    # Load the model
    encoder, _ = get_encoder(encoder_id)

    # Create dummy images
    size = 518 if "rad-dino" in encoder_id.lower() else 224
    X = torch.rand(2, 3, size, size)

    # Last transformer block
    features = get_features(encoder, X, layer=-1)

    print(
        f"{encoder_id}: "
        f"input {tuple(X.shape)} -> "
        f"features {tuple(features.shape)}"
    )

    return features


def test_get_hidden_states(encoder_id, device="cuda"):

    # Load the model
    encoder, image_processor = get_encoder(encoder_id, device)

    # Create dummy images, preprocessed by the encoder's image processor
    transform = get_transform(image_processor)
    images = [Image.fromarray(torch.randint(0, 256, (256, 256, 3), dtype=torch.uint8).numpy()) for _ in range(2)]
    X = torch.stack([transform(image) for image in images])

    hidden_states = get_hidden_states(encoder, X.to(device))

    # 1. Embedding layer + at least one transformer block
    n_layers = len(hidden_states) - 1
    assert n_layers >= 1, f"Expected the embedding layer and the blocks, got {len(hidden_states)} hidden states"

    # 2. Every hidden state is (images, tokens, output_size), same shape everywhere
    n_tokens, output_size = hidden_states[0].shape[1:]
    for i, h in enumerate(hidden_states):
        assert h.shape == (2, n_tokens, output_size), f"Hidden state {i} has shape {tuple(h.shape)}"

    print(
        f"{encoder_id}: "
        f"{len(hidden_states)} hidden states of shape {tuple(hidden_states[0].shape)} -> OK"
    )

    return hidden_states


def test_get_features(encoder_id, layer=-1, device="cuda"):

    # Load the model
    encoder, image_processor = get_encoder(encoder_id, device)

    # Create dummy images, preprocessed by the encoder's image processor
    transform = get_transform(image_processor)
    images = [Image.fromarray(torch.randint(0, 256, (256, 256, 3), dtype=torch.uint8).numpy()) for _ in range(2)]
    X = torch.stack([transform(image) for image in images])

    features = get_features(encoder, X, layer, device=device)

    print(
        f"{encoder_id}: "
        f"input {tuple(X.shape)} -> "
        f"layer {layer} features {tuple(features.shape)}"
    )

    return features