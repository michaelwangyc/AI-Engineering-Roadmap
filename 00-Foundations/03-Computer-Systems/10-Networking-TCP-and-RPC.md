# 10 · Networking TCP and RPC

[English](10-Networking-TCP-and-RPC.md) · [简体中文](10-Networking-TCP-and-RPC.CN.md) · [Index](README.md) · [← Asynchronous IO](09-Asynchronous-IO.md) · [Distributed Systems Fundamentals →](11-Distributed-Systems-Fundamentals.md)

## Problem and prerequisites

RPC converts a local call into serialization, transport, remote execution and reply. TCP provides an ordered byte stream; applications still need message framing and request identity. Retries can duplicate work after a lost reply.

Prerequisite reading · [Asynchronous IO](09-Asynchronous-IO.md)

**Learning objective.** After deriving the example and running the intervention, answer this transfer question independently. A 1 Gbit/s link transfers a 125 kB decimal payload. Compute ideal serialization time.

## Derivation and worked example

For a sequential request and response, add propagation in both directions and serialization time for all transferred bytes. Bits per second must be converted to bytes per second before dividing. A cold TCP or TLS connection adds handshake delays; simultaneous multiplexed calls can share setup but contend for the same capacity.

On an established connection with 2 ms RTT, 1000 request bytes plus 3000 response bytes at 1 MB/s add 4 ms. A 1 ms handler gives 7 ms total before queueing.

```math
T\approx RTT+(b_{req}+b_{resp})/R+t_{service}
```

```math
T=0.002+(1000+3000)/10^6+0.001=0.007\;\mathrm{s}
```

## Implement and check the prediction

Reproduce the worked example in Python. Predict the result before executing the last line. The shared module contains this implementation. [cpu_lab.py](cpu_lab.py)

```python

def rpc_seconds(rtt,request,reply,rate,service):
    return rtt+(request+reply)/rate+service

print(rpc_seconds(.002,1000,3000,1e6,.001))
```

## Controlled experiment and engineering implications

Double bandwidth. Serialization time halves, while RTT and handler cost stay fixed. A tiny call dominated by RTT would see a smaller proportional improvement.

```python
print(rpc_seconds(.002,1000,3000,2e6,.001))
```

Run both regression checks from the chapter directory and compare the two conditions in the [measured output](Results.md).

```bash
python3 -m unittest test_examples.WorkedExamples.test_rpc_seconds_baseline test_examples.WorkedExamples.test_rpc_seconds_intervention
```

## Interview and independent check

**Independent exercise.** A 1 Gbit/s link transfers a 125 kB decimal payload. Compute ideal serialization time.

Does TCP guarantee a retried operation runs once?

[Answer and engineering trade-off](Interview-Answers.md#lesson-10)

[Primary reading](https://www.rfc-editor.org/rfc/rfc9293)
