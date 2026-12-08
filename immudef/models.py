# -*- coding: utf-8 -*-
"""Loading and using the models: the Beta-VAE (latent coordinates) and the three classifiers."""
import pickle

import joblib
import numpy as np
import pandas as pd
import torch

from . import vae_model as _vae_model


def resolve_device(device="auto"):
    """device: "auto" (the GPU when there is one), "cuda" or "cpu"."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class _ModelUnpickler(pickle.Unpickler):
    """Map the class name stored in a .pth file to the BetaVAE of this package.

    The models were trained with `python vae_model.py` and saved with torch.save(model), so the class is
    stored as __main__.BetaVAE.
    """

    def find_class(self, module, name):
        if name == "BetaVAE" and module in ("__main__", "vae_model", "QImmuDef_VAE.vae", "immune_score.vae_model"):
            return _vae_model.BetaVAE
        return super().find_class(module, name)


class _pickle_module:                                  # interface needed by torch.load(pickle_module=...)
    Unpickler = _ModelUnpickler
    load = staticmethod(pickle.load)


def load_vae(path, device):
    """Read a whole BetaVAE object saved with torch.save(model)."""
    model = torch.load(path, map_location=device, weights_only=False, pickle_module=_pickle_module)
    model.eval()
    return model


@torch.no_grad()
def latent_coordinates(model, x, mode="sample", seed=42):
    """Tensor[ samples x 619 features ] -> ndarray[ samples x 2 ] with the latent coordinates x, y.

    mode = "sample": the same as the notebooks. model(x) returns (reconstruction, mu, logvar) and one sample is
                     drawn from N(mu, sigma^2) (mu + eps * std). The coordinates carry random noise (std =
                     exp(logvar / 2), median about 0.02-0.10, up to about 0.2) that is fixed by the seed; the
                     random numbers differ between the GPU and the CPU and depend on how many samples are
                     scored in one call.
    mode = "mu":     the mean mu is used as the coordinate; completely deterministic.
    """
    torch.manual_seed(seed)
    mu, logvar = model(x)[1:3]
    return (model.reparameterize(mu, logvar) if mode == "sample" else mu).cpu().numpy()


class Ensemble:
    """The three classifiers (SVM, logistic regression, XGBoost) and their LabelEncoder."""

    def __init__(self, files):
        self.label_encoder = joblib.load(files["label_encoder"])
        self.classes = [str(c) for c in self.label_encoder.classes_]
        self.svm = joblib.load(files["svm"])
        self.log_reg = joblib.load(files["log_reg"])
        self.xgb = joblib.load(files["xgb"])

    def predict(self, X):
        """The class predicted by each model: DataFrame[ samples x (SVM, Logistic, XGBoost) ]."""
        return pd.DataFrame({"SVM": self.label_encoder.inverse_transform(self.svm.predict(X)),
                             "Logistic": self.label_encoder.inverse_transform(self.log_reg.predict(X)),
                             "XGBoost": self.label_encoder.inverse_transform(self.xgb.predict(X))}, index=X.index)

    def mean_prob(self, X):
        """Mean of the predicted probabilities of the three models: DataFrame[ samples x classes ]."""
        p = [m.predict_proba(X) for m in (self.svm, self.log_reg, self.xgb)]
        return pd.DataFrame({c: np.mean([p[0][:, i], p[1][:, i], p[2][:, i]], axis=0) for i, c in enumerate(self.classes)},
                            index=X.index)
