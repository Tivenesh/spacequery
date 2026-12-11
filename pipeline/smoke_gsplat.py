"""Blackwell (sm_120) smoke test: compile gsplat CUDA kernels, run forward+backward, loss must fall."""
import time, torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "device", torch.cuda.get_device_name(0),
      "cap", torch.cuda.get_device_capability(0), "arch_list", torch.cuda.get_arch_list())
t0 = time.time()
from gsplat import rasterization
print("gsplat imported", round(time.time() - t0, 1), "s")
torch.manual_seed(0)
N, W, H = 2000, 256, 192
means = torch.randn(N, 3, device="cuda") * 0.5; means[:, 2] += 3
params = dict(means=means, scales=torch.full((N, 3), -3.0, device="cuda"), quats=torch.randn(N, 4, device="cuda"),
              op=torch.zeros(N, device="cuda"), col=torch.rand(N, 3, device="cuda"))
for v in params.values(): v.requires_grad_(True)
K = torch.tensor([[200., 0, W / 2], [0, 200., H / 2], [0, 0, 1]], device="cuda")[None]
view = torch.eye(4, device="cuda")[None]
target = torch.zeros(1, H, W, 3, device="cuda"); target[:, 60:130, 80:180] = torch.tensor([0.9, 0.2, 0.1], device="cuda")
opt = torch.optim.Adam(params.values(), lr=0.02)
for i in range(150):
    img, a, _ = rasterization(params["means"], torch.nn.functional.normalize(params["quats"], dim=-1), params["scales"].exp(),
                              params["op"].sigmoid(), params["col"].sigmoid(), view, K, W, H)
    loss = (img - target).abs().mean(); opt.zero_grad(); loss.backward(); opt.step()
    if i in (0, 149): print("step", i, "loss", round(loss.item(), 4))
torch.cuda.synchronize(); print("OK sm_120 forward+backward, peak MiB", torch.cuda.max_memory_allocated() >> 20)
