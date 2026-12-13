"""Portable references; the tiled loop exposes partial tiles and K accumulation."""
import numpy as np


def tiled(a,b,tile=16):
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[0] or tile<1:
        raise ValueError("incompatible matrices or tile")
    m,k=a.shape
    n=b.shape[1]
    out=np.zeros((m,n),dtype=np.result_type(a,b))
    for i in range(0,m,tile):
        for j in range(0,n,tile):
            for t in range(0,k,tile):
                out[i:i+tile,j:j+tile] += a[i:i+tile,t:t+tile] @ b[t:t+tile,j:j+tile]
    return out


def softmax(x):
    weights=np.exp(x-x.max(axis=-1,keepdims=True))
    return weights/weights.sum(axis=-1,keepdims=True)


def rmsnorm(x,weight,eps=1e-5):
    return x*weight/np.sqrt((x*x).mean(axis=-1,keepdims=True)+eps)
