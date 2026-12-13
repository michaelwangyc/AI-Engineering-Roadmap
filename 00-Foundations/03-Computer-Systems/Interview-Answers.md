# Interview answers

## Lesson 01

[Computer Architecture](01-Computer-Architecture.md)

Thermal throttling and dynamic clocks change frequency. Sample counters during the actual workload and include off-CPU intervals for user latency.

**Exercise answer.** Time scales by 1.25/1.2≈1.042, so elapsed execution grows by about 4.2%.

## Lesson 02

[CPU and Instruction Execution](02-CPU-and-Instruction-Execution.md)

A superscalar core can execute independent instructions on different units. Dependent chains expose latency even if peak throughput is high.

**Exercise answer.** If the stall stops progress of the stream and cannot be hidden, eleven becomes thirteen.

## Lesson 03

[Memory Hierarchy](03-Memory-Hierarchy.md)

Independent outstanding requests overlap. This serial latency model describes a dependency chain more closely than a stream with prefetching.

**Exercise answer.** 1+.2(5+.2×80)=5.2 ns. The L1 hit lookup is paid exactly once.

## Lesson 04

[Cache and Memory Access](04-Cache-and-Memory-Access.md)

Only if reused working sets and access order suit cache capacity and associativity. Validate with counters and matched problem sizes.

**Exercise answer.** Start addresses 8 through 56 are in line zero, and address 64 starts line one, giving two cold lines.

## Lesson 05

[Virtual Memory and Paging](05-Virtual-Memory-and-Paging.md)

It increases TLB reach per entry but may waste space through internal fragmentation and complicate allocation.

**Exercise answer.** Reach is 256 KiB. Conflicts, competing address spaces and the actual page access pattern can reduce effective coverage.

## Lesson 06

[Operating Systems](06-Operating-Systems.md)

Estimates can be wrong and long jobs may starve. Aging and service classes trade some mean latency for fairness.

**Exercise answer.** Zero under the stated idle single-server assumptions. Prefix sums require correction for idle periods with staggered arrivals.

## Lesson 07

[Processes and Threads](07-Processes-and-Threads.md)

Each process can account for the same shared resident pages. Proportional accounting divides their footprint among mappings.

**Exercise answer.** Two new pages add 8 KiB assuming each write needs exactly one private page. Metadata and huge pages may alter observed memory.

## Lesson 08

[Concurrency and Synchronization](08-Concurrency-and-Synchronization.md)

If updates can be combined after independent work, private state avoids contention. Include merge cost and ordering requirements.

**Exercise answer.** A reads and releases, B reads and releases, then both write one. The whole dependency must be protected.

## Lesson 09

[Asynchronous IO](09-Asynchronous-IO.md)

Propagate cancellation where supported, release slots and clean up pending operations. Already-issued external work may still finish.

**Exercise answer.** Three waves become four, so completion time jumps from 12 to 16 ms. This is a scheduling boundary, not slower per-item service.

## Lesson 10

[Networking TCP and RPC](10-Networking-TCP-and-RPC.md)

A reply can be lost after commit. Use a durable idempotency key and store the operation result atomically with the effect.

**Exercise answer.** 125,000 bytes equal one million bits, giving 1 ms before propagation, protocol headers and queueing.

## Lesson 11

[Distributed Systems Fundamentals](11-Distributed-Systems-Fundamentals.md)

Intersection provides visibility opportunity. Correct selection of versions, concurrent writes, failures and read repair depend on the protocol.

**Exercise answer.** At most one if the remaining four are reachable and can acknowledge. Stronger write quorums trade availability for overlap.

## Lesson 12

[Storage Systems](12-Storage-Systems.md)

Measure useful and device bytes with matched access order, cold and warm caches, and decompression CPU cost.

**Exercise answer.** Two 4096-byte reads for 128 useful bytes gives 64×, before filesystem or device optimizations.

## Lesson 13

[Performance Measurement and Profiling](13-Performance-Measurement-and-Profiling.md)

Concurrent work overlaps and nested intervals double-count inclusive time. Examine the critical path and exclusive durations.

**Exercise answer.** The remaining 40% sets a 2.5× ceiling under fixed-work assumptions.

## Lesson 14

[Parallel Computing Fundamentals](14-Parallel-Computing-Fundamentals.md)

Floating-point addition rounds after each operation and is not associative. Changing tree shape changes rounding history.

**Exercise answer.** Binary addition still creates a chain of three dependent levels. Additional workers cannot shorten the span.

## Lesson 15

[Arithmetic Intensity and Roofline](15-Arithmetic-Intensity-and-Roofline.md)

It can reuse loaded operands across operations and reduce transferred bytes. Register pressure or poor locality at another level may offset the benefit.

**Exercise answer.** Use the same convention for both the workload and the peak arithmetic rate. Otherwise the ceiling and measured efficiency use inconsistent units.

## Lesson 16

[Systems Experiment and Interview](16-Systems-Experiment-and-Interview.md)

Check actual bytes, arithmetic, overlap, queueing and peak assumptions. A result faster than the bound signals inconsistent units, scope or counts.

**Exercise answer.** Vary bytes moved at fixed arithmetic and then vary the serial portion independently. Compare slopes and intercepts with measured traces, controlling warm-up and concurrency.
