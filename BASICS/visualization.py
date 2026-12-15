import torch
import numpy as np
from typing import Optional, List, Dict, Any


def plot_loss_curve(train_losses: List[float], val_losses: Optional[List[float]] = None, save_path: Optional[str] = None) -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(train_losses, label="Train Loss", alpha=0.8)
    if val_losses:
        ax.plot(val_losses, label="Val Loss", alpha=0.8)
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_lr_curve(lr_history: List[float], save_path: Optional[str] = None) -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(lr_history, label="Learning Rate", color="orange")
    ax.set_xlabel("Step")
    ax.set_ylabel("LR")
    ax.set_title("Learning Rate Schedule")
    ax.legend()
    ax.grid(True, alpha=0.3)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_grad_norm(grad_norm_history: List[float], save_path: Optional[str] = None) -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(grad_norm_history, label="Gradient Norm", color="red")
    ax.set_xlabel("Step")
    ax.set_ylabel("Gradient Norm")
    ax.set_title("Gradient Norm Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_perplexity(val_losses: List[float], save_path: Optional[str] = None) -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    perplexities = [float(np.exp(loss)) for loss in val_losses]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(perplexities, label="Perplexity", color="green")
    ax.set_xlabel("Eval Step")
    ax.set_ylabel("Perplexity")
    ax.set_title("Validation Perplexity")
    ax.legend()
    ax.grid(True, alpha=0.3)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_attention_heatmap(attn_weights: torch.Tensor, save_path: Optional[str] = None) -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    weights = attn_weights.detach().cpu().numpy()
    if weights.ndim == 4:
        weights = weights[0, 0]
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(weights, cmap="viridis", aspect="auto")
    ax.set_xlabel("Key Position")
    ax.set_ylabel("Query Position")
    ax.set_title("Attention Weights")
    plt.colorbar(im, ax=ax)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_token_probabilities(probs: torch.Tensor, top_k: int = 20, save_path: Optional[str] = None) -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    probs = probs.detach().cpu().numpy()
    top_indices = np.argsort(probs)[-top_k:]
    top_probs = probs[top_indices]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(top_k), top_probs)
    ax.set_yticks(range(top_k))
    ax.set_yticklabels([str(i) for i in top_indices])
    ax.set_xlabel("Probability")
    ax.set_ylabel("Token ID")
    ax.set_title(f"Top-{top_k} Token Probabilities")
    ax.invert_yaxis()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_embedding_pca(embeddings: torch.Tensor, labels: Optional[List[str]] = None, save_path: Optional[str] = None) -> Any:
    try:
        from sklearn.decomposition import PCA
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    emb = embeddings.detach().cpu().numpy()
    pca = PCA(n_components=2)
    emb_2d = pca.fit_transform(emb)
    fig, ax = plt.subplots(figsize=(10, 8))
    scatter = ax.scatter(emb_2d[:, 0], emb_2d[:, 1], alpha=0.6, s=10)
    if labels:
        for i, label in enumerate(labels[:len(emb_2d)]):
            ax.annotate(label, (emb_2d[i, 0], emb_2d[i, 1]), fontsize=6, alpha=0.7)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Embedding PCA")
    ax.grid(True, alpha=0.3)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_activation_histogram(activations: torch.Tensor, save_path: Optional[str] = None) -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    act = activations.detach().cpu().numpy().flatten()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(act, bins=100, density=True, alpha=0.7)
    ax.set_xlabel("Activation Value")
    ax.set_ylabel("Density")
    ax.set_title("Activation Distribution")
    ax.grid(True, alpha=0.3)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_weight_distribution(model: torch.nn.Module, save_path: Optional[str] = None) -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    all_weights = []
    all_names = []
    for name, param in model.named_parameters():
        if param.requires_grad and param.dim() >= 2:
            all_weights.append(param.detach().cpu().numpy().flatten())
            all_names.append(name)
    all_weights = np.concatenate(all_weights)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(all_weights, bins=100, density=True, alpha=0.7)
    ax.set_xlabel("Weight Value")
    ax.set_ylabel("Density")
    ax.set_title("Weight Distribution")
    ax.grid(True, alpha=0.3)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_gradient_histogram(model: torch.nn.Module, save_path: Optional[str] = None) -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    all_grads = []
    for name, param in model.named_parameters():
        if param.grad is not None and param.requires_grad:
            all_grads.append(param.grad.detach().cpu().numpy().flatten())
    if not all_grads:
        return None
    all_grads = np.concatenate(all_grads)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(all_grads, bins=100, density=True, alpha=0.7)
    ax.set_xlabel("Gradient Value")
    ax.set_ylabel("Density")
    ax.set_title("Gradient Distribution")
    ax.grid(True, alpha=0.3)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig


def plot_loss_landscape(model: torch.nn.Module, dataloader, device, loss_range: float = 1.0, steps: int = 50, save_path: Optional[str] = None) -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    try:
        from sklearn.decomposition import PCA
    except ImportError:
        return None
    model.eval()
    params = torch.cat([p.detach().flatten() for p in model.parameters() if p.requires_grad])
    base_loss = None
    with torch.no_grad():
        for batch in dataloader:
            input_ids, targets = batch
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            outputs = model(input_ids, targets=targets)
            base_loss = outputs["loss"].item()
            break
    if base_loss is None:
        return None
    pca = PCA(n_components=2)
    random_dirs = torch.randn(steps * 2, params.shape[0], device=params.device)
    random_dirs = random_dirs / random_dirs.norm(dim=-1, keepdim=True)
    losses = np.zeros((steps, steps))
    for i in range(steps):
        for j in range(steps):
            offset = (i - steps // 2) * random_dirs[2 * i] * loss_range + (j - steps // 2) * random_dirs[2 * j + 1] * loss_range
            new_params = params + offset
            with torch.no_grad():
                for p, new_p in zip(model.parameters(), model.parameters()):
                    if p.requires_grad:
                        p.copy_(new_p.view(p.shape))
            with torch.no_grad():
                for batch in dataloader:
                    input_ids, targets = batch
                    input_ids = input_ids.to(device)
                    targets = targets.to(device)
                    outputs = model(input_ids, targets=targets)
                    losses[i, j] = outputs["loss"].item()
                    break
    with torch.no_grad():
        for p, orig_p in zip(model.parameters(), model.parameters()):
            pass
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.contourf(losses, levels=20, cmap="viridis")
    ax.set_xlabel("Direction 1")
    ax.set_ylabel("Direction 2")
    ax.set_title("Loss Landscape")
    plt.colorbar(im, ax=ax)
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return fig