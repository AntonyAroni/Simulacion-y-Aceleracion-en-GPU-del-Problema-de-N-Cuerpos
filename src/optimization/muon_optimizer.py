"""
Optimizadores Matriciales de Última Generación: Muon y Híbrido SOAP-Muon.

Referencias:
  - K. Jordan (2024), "Muon: An optimizer for hidden layers in neural networks" (Newton-Schulz)
  - G. Harari, Y. Zimmermann, B. Kozinsky et al. (2026), "Beyond Adam: SOAP and Muon for Faster,
    Label-Efficient Training of Machine Learning Interatomic Potentials", arXiv:2607.02499
  - A. Manolache & M. Niepert (NeurIPS 2026), "Equivariance Breaks the Learning Rate", arXiv:2609.08381
"""

from typing import Iterable
import torch
from torch.optim import Optimizer


@torch.no_grad()
def newton_schulz_orthogonalize(mat: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """
    Aproxima el factor polar ortogonal U V^T de una matriz 2D M = U Sigma V^T mediante
    iteraciones polinomiales quínticas de Newton-Schulz (coeficientes óptimos de Jordan, 2024):
        X_{k+1} = a X_k + (b A_k + c A_k^2) X_k,   A_k = X_k X_k^T
    Altamente eficiente en Tensor Cores de GPU y libre de SVD costoso.
    """
    assert mat.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    orig_dtype = mat.dtype
    x = mat.to(torch.float32)

    transposed = False
    if x.shape[0] > x.shape[1]:
        x = x.T
        transposed = True

    norm = torch.linalg.norm(x)
    if norm < eps:
        return torch.zeros_like(mat)
    x = x / (norm + eps)

    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x

    if transposed:
        x = x.T
    return x.to(orig_dtype)


class MuonOptimizer(Optimizer):
    """
    Optimizador Muon (MomentUm Orthogonalized by Newton-Schulz).
    Aplica ortogonalización espectral en matrices 2D ocultas (respetando la geometría de operadores
    lineales y bloques equivariantes) y AdamW en vectores 1D (sesgos y capas de normalización).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 2e-3,
        momentum: float = 0.92,
        betas: tuple[float, float] = (0.9, 0.999),
        ns_steps: int = 5,
        weight_decay: float = 1e-5,
        eps: float = 1e-8,
        nesterov: bool = True,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            betas=betas,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            eps=eps,
            nesterov=nesterov,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            beta1, beta2 = group["betas"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            eps = group["eps"]
            nesterov = group["nesterov"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                if p.ndim == 2 and min(p.shape) >= 2:
                    if len(state) == 0:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    buf.mul_(mu).add_(grad)
                    update_in = grad.add(buf, alpha=mu) if nesterov else buf
                    orth = newton_schulz_orthogonalize(update_in, steps=ns_steps)
                    # Escalamiento RMS-consistente entre filas y columnas: sqrt(max(m, n)) / sqrt(m*n)
                    scale = max(1.0, (p.shape[0] / p.shape[1]) ** 0.5) * 0.25
                    p.add_(orth, alpha=-lr * scale)
                else:
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    t = state["step"]
                    exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** t
                    bc2 = 1.0 - beta2 ** t
                    p.addcdiv_(exp_avg / bc1, torch.sqrt(exp_avg_sq / bc2) + eps, value=-lr)

        return loss


class SOAPMuonOptimizer(Optimizer):
    """
    Optimizador Híbrido SOAP-Muon (inspirado en Harari et al., arXiv:2607.02499, 2026).
    Combina:
      1. Precondicionamiento de segundo orden de Kronecker (SOAP: Q_L^T G Q_R) para alinear
         gradientes físicos contradictorios (posición vs. Hamiltoniano).
      2. Ortogonalización espectral suavizada por Newton-Schulz (Muon) sobre el paso en la base
         propia para igualar tamaños de paso efectivos entre bloques equivariantes.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 2e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        shampoo_beta: float = 0.95,
        muon_mix: float = 0.20,
        ns_steps: int = 5,
        precondition_frequency: int = 5,
        weight_decay: float = 1e-5,
        eps: float = 1e-8,
        max_precond_dim: int = 512,
    ) -> None:
        defaults = dict(
            lr=lr,
            betas=betas,
            shampoo_beta=shampoo_beta,
            muon_mix=muon_mix,
            ns_steps=ns_steps,
            precondition_frequency=precondition_frequency,
            weight_decay=weight_decay,
            eps=eps,
            max_precond_dim=max_precond_dim,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            s_beta = group["shampoo_beta"]
            muon_mix = group["muon_mix"]
            ns_steps = group["ns_steps"]
            precond_freq = group["precondition_frequency"]
            wd = group["weight_decay"]
            eps = group["eps"]
            max_dim = group["max_precond_dim"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]

                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                    if p.ndim == 2 and min(p.shape) >= 2 and max(p.shape) <= max_dim:
                        m_dim, n_dim = p.shape
                        state["use_hybrid"] = True
                        state["L"] = torch.eye(m_dim, device=p.device, dtype=p.dtype) * eps
                        state["R"] = torch.eye(n_dim, device=p.device, dtype=p.dtype) * eps
                        state["Q_L"] = torch.eye(m_dim, device=p.device, dtype=p.dtype)
                        state["Q_R"] = torch.eye(n_dim, device=p.device, dtype=p.dtype)
                    else:
                        state["use_hybrid"] = False

                state["step"] += 1
                step_t = state["step"]

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                if state["use_hybrid"]:
                    L_mat, R_mat = state["L"], state["R"]
                    L_mat.mul_(s_beta).add_(grad @ grad.T, alpha=1.0 - s_beta)
                    R_mat.mul_(s_beta).add_(grad.T @ grad, alpha=1.0 - s_beta)

                    if step_t == 1 or step_t % precond_freq == 0:
                        try:
                            eye_l = torch.eye(L_mat.shape[0], device=p.device, dtype=p.dtype) * eps
                            eye_r = torch.eye(R_mat.shape[0], device=p.device, dtype=p.dtype) * eps
                            _, state["Q_L"] = torch.linalg.eigh(L_mat + eye_l)
                            _, state["Q_R"] = torch.linalg.eigh(R_mat + eye_r)
                        except RuntimeError:
                            pass

                    q_l, q_r = state["Q_L"], state["Q_R"]
                    grad_eigen = q_l.T @ grad @ q_r

                    exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(grad_eigen, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad_eigen, grad_eigen, value=1.0 - beta2)

                    bc1 = 1.0 - beta1 ** step_t
                    bc2 = 1.0 - beta2 ** step_t

                    soap_step = (exp_avg / bc1) / (torch.sqrt(exp_avg_sq / bc2) + eps)

                    # Componente espectral ortogonalizada (Muon) escalada a la norma RMS de soap_step
                    orth_step = newton_schulz_orthogonalize(soap_step, steps=ns_steps)
                    rms_ratio = torch.linalg.norm(soap_step) / (torch.linalg.norm(orth_step) + eps)
                    blended_eigen = (1.0 - muon_mix) * soap_step + muon_mix * (orth_step * rms_ratio)

                    update = q_l @ blended_eigen @ q_r.T
                    p.add_(update, alpha=-lr)
                else:
                    exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** step_t
                    bc2 = 1.0 - beta2 ** step_t
                    p.addcdiv_(exp_avg / bc1, torch.sqrt(exp_avg_sq / bc2) + eps, value=-lr)

        return loss
