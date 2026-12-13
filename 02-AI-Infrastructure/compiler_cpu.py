"""Optional CPU Inductor parity experiment. Compilation needs a supported C++ toolchain."""
import torch


def activation(x):
    return torch.nn.functional.silu(x)*x


if __name__=="__main__":
    torch.set_num_threads(1)
    compiled=torch.compile(activation,backend="inductor",fullgraph=True)
    for size in (17,65):
        x=torch.linspace(-3,3,size*5,dtype=torch.float32).reshape(5,size).T
        torch.testing.assert_close(compiled(x),activation(x),rtol=1e-5,atol=1e-6)
    print("CPU Inductor fullgraph parity: [17,5] and [65,5] transposed float32")
