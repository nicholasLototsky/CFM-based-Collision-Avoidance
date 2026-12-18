import torch
from torch import nn, Tensor
import numpy as np
from pathlib import Path
import copy

class CFM():
    def __init__(self, h: int = 512, output_path: str = None, device="cuda", n_param=23, n_feat=13):
        self.n_training_samples = None
        self.dim = None
        self.h = h
        self.output_path = output_path
        self.model = None
        self.learningRateSchedule = warmup_cosine
        self.learningWarmupFraction = 0.05
        self.output = None
        self.optimizer = None
        self.std_data = None
        self.mean_data = None
        self.device = device
        self.n_param, self.n_feat = n_param, n_feat
        
    def model_init(self, dim: int, cond_dim: int = 0, learningRate=1e-3):
        self.dim = dim
        n_steps = (dim - self.n_param) // self.n_feat
        assert self.n_param + n_steps * self.n_feat == dim
        self.model = FlowMatch(n_param=self.n_param, n_feat=self.n_feat, n_steps=n_steps,
                                    cond_dim=cond_dim, h=self.h).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learningRate)
    
    def train(self, trainingData, conditioning_data = None, kinematic_loss_func = None, 
              kinematic_weight=1.0, epochs=1000, learningRate=5e-4, batch = 64, 
              print_status = True, parameter_loss_weights=1,
              lambda_function = None, lambda_call_interval=100, prev_checkpoint_path = None,
              context_noise = None, kinematic_loss_warmup = 1000):
        self.dim = trainingData.shape[1]
        self.n_training_samples = trainingData.shape[0]
        self.model_init(self.dim, cond_dim=conditioning_data.shape[1] if conditioning_data is not None else 0, learningRate=learningRate)
        
        if prev_checkpoint_path is not None:
            self.loadParameters(prev_checkpoint_path)
            
        warmup = int(self.learningWarmupFraction * epochs)
        sched = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda s: self.learningRateSchedule(s, warmup, epochs))
        residuals = np.zeros(epochs)
        kinematic_residuals = np.zeros(epochs)
        
        # Normalize the Training Data
        self.mean_data = torch.mean(trainingData, dim=0)
        self.mean_data = torch.zeros_like(self.mean_data)
        
        X_1 = (trainingData - self.mean_data).to(self.device)
        
        self.std_data = torch.tensor([10, 20, 20, 15000, 300, 360, 3000]).repeat(12).to(self.device)  # Set std_data to the known standard deviations of the parameters
        
        X_1 = X_1 / self.std_data
        
        
        # Normalize c
        c = conditioning_data if conditioning_data is not None else None
        if c is not None:
            self.mean_conditioning = torch.zeros_like(torch.mean(conditioning_data, dim = 0))

            self.std_conditioning = torch.tensor([20, 20, 15000, 300, 360, 3000])  # Set std_data to the known standard deviations of the parameters
            c = (conditioning_data) / self.std_conditioning
        c = c.to(self.device) if c is not None else None

        self.mean_conditioning = self.mean_conditioning.to(self.device) if c is not None else None
        self.std_conditioning = self.std_conditioning.to(self.device) if c is not None else None

        
        batch = min(batch, self.n_training_samples)
        w = (parameter_loss_weights if torch.is_tensor(parameter_loss_weights) else torch.ones(self.dim)).to(self.device)
        for i in range(epochs):
            idx = torch.randint(0, len(X_1), (batch,), device=self.device)

            X_1_batch = X_1[idx]
            c_batch = c[idx] if c is not None else None
            if context_noise is not None and c_batch is not None:
                c_batch = (context_noise(c_batch*self.std_conditioning + self.mean_conditioning)-self.mean_conditioning) / self.std_conditioning
            X_0 = torch.randn_like(X_1_batch).to(self.device)
            t = torch.rand(len(X_1_batch), 1).to(self.device)
            X_t = t * X_1_batch + (1 - t) * X_0
            
            drop = torch.rand(1) < self.model.dropout

            V = self.model(X_t, t, c_batch if not drop else None)
            loss = (V - (X_1_batch - X_0)) ** 2
            loss = (loss * w).mean()

            
            # Kinematic Residual
            if kinematic_loss_func is not None:
                z_hat = (X_t + (1 - t) * V) * self.std_data.to(self.device) + torch.ones_like(X_t) * self.mean_data.to(self.device)  # Add the mean trajectory back to the generated trajectory
                kinematic_loss = kinematic_loss_func(z_hat, t, c_batch* self.std_conditioning if c_batch is not None and not drop else None)
                total_loss = loss + kinematic_loss * (kinematic_weight if i >= kinematic_loss_warmup else 0)
                kinematic_residuals[i] = kinematic_loss.item()
            else:
                kinematic_loss = 0
                total_loss = loss
                kinematic_residuals[i] = 0
                
            residuals[i] = total_loss.item()
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            sched.step()
            if print_status:
                print(f"Epoch {i+1}/{epochs}, Loss: {total_loss.item()}, Kinematic Loss: {kinematic_loss.item() if kinematic_loss_func is not None else 0}")
                
            if lambda_function is not None and i % lambda_call_interval == 0 and i > 0:
                lambda_function()
            
        self.residuals = residuals
        self.kinematic_residuals = kinematic_residuals
        self.output = {
            "residuals": residuals,
            "kinematic_residuals": kinematic_residuals
        }
        if self.output_path is not None:
            self.writeOutputs(self.output_path)
        
        
    def writeOutputs(self, output_path: str):
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "mean_data": self.mean_data,
            "std_data": self.std_data,
            "residuals": self.residuals,
            "kinematic_residuals": self.kinematic_residuals,
            "mean_conditioning": self.mean_conditioning,
            "std_conditioning": self.std_conditioning
        }, path)
        
    def loadParameters(self, checkpoint_path: str):
        path = Path(checkpoint_path)
        checkpoint = torch.load(path, map_location=self.device, weights_only = False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.mean_data = checkpoint["mean_data"]
        self.std_data = checkpoint["std_data"]
        self.mean_conditioning = checkpoint["mean_conditioning"]
        self.std_conditioning = checkpoint["std_conditioning"]
        self.output = {
            "residuals": checkpoint.get("residuals", None),
            "kinematic_residuals": checkpoint.get("kinematic_residuals", None)
        }
        
        
    @torch.no_grad()
    def sample(self, x_0, c=None, n_steps=50):
        x = x_0.to(self.device)
        dt = 1.0 / n_steps
        c = c.to(self.device) if c is not None else None
        c = (c - self.mean_conditioning) / self.std_conditioning if c is not None else None
        for k in range(n_steps):
            t = torch.full((x.shape[0], 1), k * dt, device=self.device)
            v1 = self.model(x, t, c)
            x = x + dt * v1
        std_data = self.std_data.to(x.device)
        mean_data = self.mean_data.to(x.device)
        return x * std_data + mean_data

class FlowMatch(nn.Module):
    def __init__(self, n_param=0, n_feat=13, n_steps=50, cond_dim=0, h=256,
                layers=6, heads=8, n_freq=32, p=0.0, dropout=0.1):
        super().__init__()
        self.n_param, self.n_feat, self.n_steps, self.cond_dim = n_param, n_feat, n_steps, cond_dim
        self.dropout = dropout  # (your original had the typo "droupout")

        self.traj_in = nn.Linear(n_feat, h)
        self.traj_pos = nn.Parameter(torch.randn(1, n_steps, h) * 0.02)

        self.param_w = nn.Parameter(torch.randn(n_param, h) * 0.02)
        self.param_b = nn.Parameter(torch.randn(n_param, h) * 0.02)

        # --- time embedding / conditioning ---
        self.register_buffer("freqs", torch.exp(torch.linspace(0, np.log(1000), n_freq)))
        self.t_mlp = nn.Sequential(nn.Linear(2 * n_freq, h), nn.SiLU(), nn.Linear(h, h))
        if cond_dim > 0:
            self.c_mlp = nn.Sequential(nn.Linear(cond_dim, h), nn.SiLU(), nn.Linear(h, h))

        layer = nn.TransformerEncoderLayer(h, heads, 4 * h, p, activation="gelu",
                                        batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(h)

        self.param_out_w = nn.Parameter(torch.randn(n_param, h) * 0.02)
        self.param_out_b = nn.Parameter(torch.zeros(n_param))
        self.traj_out = nn.Linear(h, n_feat)

    def forward(self, x_t, t, c=None):
        B = x_t.shape[0]
        a = t * self.freqs
        emb = self.t_mlp(torch.cat([a.sin(), a.cos()], -1))                    # (B, h)

        xp = x_t[:, :self.n_param]                                             # (B, 23)
        xs = x_t[:, self.n_param:].reshape(B, self.n_steps, self.n_feat)       # (B, 50, 13)

        ptok = xp[:, :, None] * self.param_w + self.param_b                    # (B, 23, h)
        stok = self.traj_in(xs) + self.traj_pos                                # (B, 50, h)
        tok = torch.cat([ptok, stok], 1)                                       # (B, 73, h)

        use_ctx = c is not None
        if use_ctx:
            ce = self.c_mlp(c)
            emb = emb + ce
            tok = torch.cat([ce[:, None, :], tok], 1)

        out = self.enc(tok + emb[:, None, :])
        if use_ctx:
            out = out[:, 1:]
        out = self.norm(out)

        vp = (out[:, :self.n_param] * self.param_out_w).sum(-1) + self.param_out_b   # (B, 23)
        vs = self.traj_out(out[:, self.n_param:]).reshape(B, -1)                     # (B, 650)
        return torch.cat([vp, vs], 1)

class EMA:
    def __init__(self, model, decay=0.999):        
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
            

def warmup_cosine(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + np.cos(np.pi * prog))
