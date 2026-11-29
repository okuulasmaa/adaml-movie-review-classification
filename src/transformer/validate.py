import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from sklearn.metrics import f1_score

from src.visualize import plot_confusion_matrix, visualize_features
from src.utils import create_padding_mask


def validate(transformer, valid_loader, device="cpu", verbose=False):
    transformer.eval()

    loss_fn = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0

    all_labels = []
    all_preds = []
    all_cls_tokens = []

    with torch.no_grad():
        for tokens, lengths, labels in tqdm(valid_loader, desc="Validating"):
            tokens, lengths, labels = tokens.to(device), lengths.to(device), labels.to(device)

            mask = create_padding_mask(lengths, tokens.shape[1], device)
            outputs = transformer(tokens, mask)
            loss = loss_fn(outputs, labels)

            total_loss += loss.item()
            preds = torch.argmax(outputs, 1)
            correct += (preds == labels).sum().item()

            all_labels.extend(labels.cpu())
            all_preds.extend(preds.cpu()) 

            if verbose:
                cls_representation = transformer.get_cls_representation(tokens, mask).cpu().numpy()
                all_cls_tokens.append(cls_representation)

    total = len(valid_loader.dataset)
    accuracy = correct / total
    f1 = f1_score(all_labels, all_preds, average='macro')

    if verbose:
        plot_confusion_matrix(all_preds, all_labels, np.unique(all_labels))
        show_legend = True if len(np.unique(all_labels)) <= 10 else False
        visualize_features(np.vstack(all_cls_tokens), all_labels, show_legend=show_legend)

    return total_loss, accuracy, f1