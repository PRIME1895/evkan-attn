"""Deep Evidential Regression loss functions and NIG moment conversions (Amini et al., 2020)."""

from __future__ import annotations

import math

import torch


def nig_nll_loss(
    y: torch.Tensor,
    gamma: torch.Tensor,
    nu: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Negative log-likelihood of the Student-t marginal under a Normal-Inverse-Gamma prior.

    Matches Amini et al. (NeurIPS 2020) Eq. (8):
        L_NLL = 0.5*log(pi/nu) - alpha*log(Omega)
                + (alpha + 0.5)*log((y - gamma)^2 * nu + Omega)
                + lgamma(alpha) - lgamma(alpha + 0.5)
    where Omega = 2 * beta * (1 + nu).
    """
    two_beta_one_nu = 2.0 * beta * (1.0 + nu)
    nll = (
        0.5 * torch.log(math.pi / nu)
        - alpha * torch.log(two_beta_one_nu)
        + (alpha + 0.5) * torch.log(nu * (y - gamma).pow(2) + two_beta_one_nu)
        + torch.lgamma(alpha)
        - torch.lgamma(alpha + 0.5)
    )
    return nll


def evidential_reg_loss(
    y: torch.Tensor,
    gamma: torch.Tensor,
    nu: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """Evidence regularizer penalizing total evidence on prediction errors: |y - gamma|*(2*nu + alpha)."""
    return torch.abs(y - gamma) * (2.0 * nu + alpha)


def evidential_loss(
    y: torch.Tensor,
    gamma: torch.Tensor,
    nu: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    reg_weight: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute mean total evidential loss plus scalar NLL and regularizer diagnostics."""
    nll = nig_nll_loss(y, gamma, nu, alpha, beta).mean()
    reg = evidential_reg_loss(y, gamma, nu, alpha).mean()
    total = nll + reg_weight * reg
    return total, nll.detach(), reg.detach()


def nig_to_moments(
    gamma: torch.Tensor,
    nu: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert NIG parameters to (mean, aleatoric_var, epistemic_var) in current target scale."""
    denom = alpha - 1.0
    aleatoric_var = beta / denom
    epistemic_var = beta / (nu * denom)
    return gamma, aleatoric_var, epistemic_var
