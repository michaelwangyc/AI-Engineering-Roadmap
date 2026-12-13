"""Optional CUDA/Triton forward kernels; run on a supported GPU with pytorch and triton."""
import torch
import triton
import triton.language as tl


@triton.jit
def rows(x, w, y, width: tl.constexpr, block: tl.constexpr, norm: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, block)
    live = col < width
    value = tl.load(x + row*width+col, mask=live, other=0.).to(tl.float32)
    if norm:
        weight = tl.load(w+col, mask=live, other=0.)
        output = value * tl.rsqrt(tl.sum(value*value, axis=0)/width+1e-5) * weight
    else:
        value = tl.where(live, value, -float("inf"))
        numerator = tl.exp(value-tl.max(value, axis=0))
        output = numerator/tl.sum(numerator, axis=0)
    tl.store(y+row*width+col, output, mask=live)


if __name__ == "__main__":
    torch.manual_seed(17)
    for width in (1, 17, 1024, 1025):
        x = torch.randn(32,width,device="cuda")
        w = torch.randn(width,device="cuda")
        for norm in (False,True):
            y = torch.empty_like(x)
            rows[(len(x),)](x,w,y,width,triton.next_power_of_2(width),norm)
            expected = torch.nn.functional.rms_norm(x,(width,),w,1e-5) if norm else x.softmax(-1)
            torch.testing.assert_close(y,expected,atol=2e-5,rtol=2e-5)
    print("CUDA row-operator parity passed")
