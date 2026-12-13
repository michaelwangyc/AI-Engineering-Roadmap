"""Replay both conditions for each lesson. Output is computed at runtime."""
import cpu_lab as lab


def main():
    print("01 baseline", lab.cpu_seconds(800_000_000,3,3e9))
    print("01 intervention", lab.cpu_seconds(1e9,1.5,3e9))
    print("02 baseline", lab.pipeline_cycles(8,4))
    print("02 intervention", lab.pipeline_cycles(1,4))
    print("03 baseline", lab.memory_time(1,.1,5,.2,80))
    print("03 intervention", lab.memory_time(1,0,5,.2,80))
    print("04 baseline", lab.touched_lines(range(0,512,64),64))
    print("04 intervention", lab.touched_lines(range(0,64,8),64))
    print("05 baseline", lab.translate(8205,4096,{2:7}))
    print("05 intervention", lab.translate(8191,4096,{1:4}))
    print("06 baseline", lab.fifo_response([8,2]))
    print("06 intervention", lab.fifo_response([2,8]))
    print("07 baseline", lab.resident_model(100,5,4))
    print("07 intervention", lab.resident_model(100,5,1))
    print("08 baseline", lab.replay_increment([(0,'read'),(1,'read'),(0,'write'),(1,'write')]))
    print("08 intervention", lab.replay_increment([(0,'read'),(0,'write'),(1,'read'),(1,'write')]))
    print("09 baseline", lab.io_waves(10,3,4))
    print("09 intervention", lab.io_waves(10,1,4))
    print("10 baseline", lab.rpc_seconds(.002,1000,3000,1e6,.001))
    print("10 intervention", lab.rpc_seconds(.002,1000,3000,2e6,.001))
    print("11 baseline", lab.minimum_overlap(5,3,3))
    print("11 intervention", lab.minimum_overlap(5,2,3))
    print("12 baseline", lab.read_amplification(1,4096,16,128))
    print("12 intervention", lab.read_amplification(1,4096,1,128))
    print("13 baseline", lab.overall_speedup(.6,3))
    print("13 intervention", lab.overall_speedup(.6,1))
    print("14 baseline", lab.reduction_stages(8))
    print("14 intervention", lab.reduction_stages(7))
    print("15 baseline", lab.roofline(100,20,2))
    print("15 intervention", lab.roofline(100,20,8))
    print("16 baseline", lab.stage_bound(2e9,1e8,1e11,1e10,.003))
    print("16 intervention", lab.stage_bound(2e9,1e8,2e11,1e10,.003))


if __name__ == "__main__":
    main()
