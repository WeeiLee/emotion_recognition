import torch
import torch.nn.functional as F
from transformers import Trainer

# entrenador personalizado con distintos pesos de clase para mejorar algun característica de entrenamiento
class ImbalancedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")

        weights = None
        if self.class_weights is not None:
            weights = torch.tensor(
                self.class_weights,
                dtype=torch.float32,
                device=logits.device,
            )

        loss = F.cross_entropy(logits, labels, weight=weights)

        return (loss, outputs) if return_outputs else loss