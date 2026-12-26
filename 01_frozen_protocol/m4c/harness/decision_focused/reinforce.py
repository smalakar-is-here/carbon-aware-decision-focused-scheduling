"""Score-function estimator for the stochastic V4.1-FRZ forecast.

This implements the F30-F33 structure. The scheduling decoder is discrete and
is therefore never placed on an autograd path. Gradients enter through
log p_theta(Y|h) for the stochastic forecast sample.
"""
import torch
from torch.distributions import Normal


def sample_forecast(mu, sigma):
    sigma_t = torch.as_tensor(float(sigma), dtype=mu.dtype, device=mu.device)
    if torch.any(sigma_t <= 0):
        raise ValueError("sigma must be positive")
    dist = Normal(mu, sigma_t)
    y = dist.rsample()
    log_prob = dist.log_prob(y.detach()).sum()
    return y, log_prob


def reinforce_loss(q, log_prob, baseline=0.0):
    q_t = torch.as_tensor(float(q), dtype=log_prob.dtype, device=log_prob.device)
    b_t = torch.as_tensor(float(baseline), dtype=log_prob.dtype, device=log_prob.device)
    return (q_t.detach() - b_t.detach()) * log_prob


def gaussian_forecast_log_prob(mu, sigma, y):
    sigma_t = torch.as_tensor(float(sigma), dtype=mu.dtype, device=mu.device)
    dist = Normal(mu, sigma_t)
    return dist.log_prob(y.detach()).sum()
