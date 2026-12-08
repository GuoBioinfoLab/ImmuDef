# -*- coding: utf-8 -*-
"""ImmuDef: Defense Immune Score (DImmuScore) and immune status from the RNA-seq counts of a single sample.

    read counts -> ssGSEA (MSigDB C7, same core as GSVA) -> 2,814 immune features on the 0-1 scale
                -> 619-dimensional Defense Immune Score -> latent coordinates of the Beta-VAE
                -> Defense Immune Score in latent space (DImmuScore) -> immune status (4 classes)

No plotting, and no training data or 1e6 grid points are needed. See README.md.
"""
__version__ = "1.0.0"
