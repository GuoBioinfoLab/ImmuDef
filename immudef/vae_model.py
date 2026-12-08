# -*- coding: utf-8 -*-
"""Definition of the Beta-VAE (the same class as QImmuDef_VAE/vae.py).

Data/*.pth stores the whole model object (torch.save(model)), so the class has to be importable when it is
read. models.load_vae() maps the class name stored in the file to this definition.
"""
import torch
import torch.nn as nn


class BetaVAE(nn.Module):
    def __init__(self, input_dim, latent_dim, encoder_layers, decoder_layers):
        super(BetaVAE, self).__init__()

        # Build encoder layers dynamically based on encoder_layers list
        encoder_layer_list = []
        current_input_dim = input_dim
        for units in encoder_layers:
            encoder_layer_list.append(nn.Linear(current_input_dim, units))
            encoder_layer_list.append(nn.ReLU())
            current_input_dim = units
        self.encoder = nn.Sequential(*encoder_layer_list)

        # Latent space
        self.mu_layer = nn.Linear(current_input_dim, latent_dim)
        self.logvar_layer = nn.Linear(current_input_dim, latent_dim)

        # Build decoder layers dynamically based on decoder_layers list
        decoder_layer_list = []
        current_input_dim = latent_dim
        for units in decoder_layers:
            decoder_layer_list.append(nn.Linear(current_input_dim, units))
            decoder_layer_list.append(nn.ReLU())
            current_input_dim = units
        decoder_layer_list.append(nn.Linear(current_input_dim, input_dim))  # Output layer without activation
        self.decoder = nn.Sequential(*decoder_layer_list)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        encoded = self.encoder(x)
        mu = self.mu_layer(encoded)
        logvar = self.logvar_layer(encoded)
        z = self.reparameterize(mu, logvar)
        decoded = self.decoder(z)
        return decoded, mu, logvar
