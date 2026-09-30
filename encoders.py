from transformers import AutoImageProcessor, AutoModel
import open_clip
import torch
import os


def get_encoder(encoder_id, device=None):

    # Choose GPU if available, otherwise CPU
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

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

    encoder.eval() #switch to evaluation mode: dropout and batchnorm are altered accordingly,
                   #but does not stop tracking gradients.

    return encoder, image_processor


def get_features(encoder, X, layer):

    #X must be: (batch_size, channels, height, width) the images
    if len(X.shape) != 4:
        raise Exception("The function expects a tensor of 4 dimensions.")

    #Put the images on the same device as the model
    device = next(encoder.parameters()).device
    X = X.to(device)

    features = []

    # Save the output of the selected layer
    def hook(module, input, output):
        features.append(output)

    # Attach the hook
    handle = layer.register_forward_hook(hook)

    try:
        with torch.no_grad():

            # OpenAI CLIP: vision model only, skip the projection to the joint space
            if hasattr(encoder, "vision_model"):
                encoder.vision_model(pixel_values=X)

            # BioMedCLIP: vision trunk only, skip the projection head
            elif hasattr(encoder, "visual"):
                encoder.visual.trunk(X)

            # Google ViT, DINOv3, RAD-DINO
            else:
                encoder(pixel_values=X)

    finally:
        # Always remove the hook
        handle.remove()

    output = features[0]

    # Some transformer layers return a tuple
    if isinstance(output, tuple):
        output = output[0]

    # For transformer output: (B, tokens, hidden_size)
    # take token 0 = CLS token
    if len(output.shape) == 3:
        output = output[:, 0, :]

    return output


def get_layers(encoder):

    # OpenAI CLIP
    if hasattr(encoder, "vision_model"):
        return encoder.vision_model.encoder.layers

    # BioMedCLIP
    elif hasattr(encoder, "visual"):
        return encoder.visual.trunk.blocks

    # Current Hugging Face ViT
    elif hasattr(encoder, "layers"):
        return encoder.layers

    # Older Hugging Face ViT / RAD-DINO structures
    elif hasattr(encoder, "encoder") and hasattr(encoder.encoder, "layer"):
        return encoder.encoder.layer

    # DINOv3
    elif hasattr(encoder, "model") and hasattr(encoder.model, "layer"):
        return encoder.model.layer

    # Fallback
    else:
        block_lists = [
            m for m in encoder.modules()
            if isinstance(m, torch.nn.ModuleList)
        ]

        if not block_lists:
            raise Exception("Could not find the transformer layers.")

        return max(block_lists, key=len)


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

    layer = get_layers(encoder)[-1]

    features = get_features(encoder, X, layer)

    print(
        f"{encoder_id}: "
        f"input {tuple(X.shape)} -> "
        f"features {tuple(features.shape)}"
    )

    return features