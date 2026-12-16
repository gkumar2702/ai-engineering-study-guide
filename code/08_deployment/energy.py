"""Energy per request, and how many requests a data centre's power supply can serve.

Measured inputs (with sources):
  - Accelerator energy per output token for Qwen 3 32B on one NVIDIA B200, from the
    ML.ENERGY study "Where Do the Joules Go?" (arXiv 2601.22076, Table 1):
      text conversation, reasoning off: 0.151 J/token at its largest batch (512),
                                        0.209 J/token at batch 128, mean 627 output tokens
      problem solving, reasoning on:    0.312 J/token at its largest batch (128),
                                        mean 7,035 output tokens
  - Full-stack factors from Google's measurement of the median Gemini Apps text prompt
    (arXiv 2508.15734, May 2025): accelerator 0.14 Wh, host CPU and DRAM 0.06 Wh,
    idle reserve machines 0.02 Wh, data-centre overhead 0.02 Wh; total 0.24 Wh.

Assumptions (change them; they are marked ASSUMED):
  - the agent workload, the share of a site's power that is in use on average,
    the electricity price, and the GPU rental price.
"""
from dataclasses import dataclass

# Full-stack factors derived from Google's breakdown
HOST_RATIO = 0.06 / 0.14      # host CPU + DRAM energy per unit of accelerator energy
IDLE_SHARE = 0.02 / 0.20      # idle reserve energy per unit of active (accelerator + host) energy
PUE = 1.09                    # Google fleet average; facility energy / IT energy

SITE_MW = 100                 # a large AI data centre's grid connection
AVG_LOAD = 0.6                # ASSUMED: average draw as a share of the connection
PRICE_KWH = 0.08              # ASSUMED: $ per kWh for a large industrial buyer
GPU_RENT_HOUR = 5.00          # ASSUMED: $ per hour to rent one B200-class GPU
GPU_WATTS = 1000              # B200-class GPU power at full load


def full_stack_wh(accel_wh, host_ratio=HOST_RATIO, idle_share=IDLE_SHARE, pue=PUE):
    """Accelerator energy -> energy at the data centre's meter."""
    active = accel_wh * (1 + host_ratio)
    return active * (1 + idle_share) * pue


@dataclass
class Workload:
    name: str
    calls: int                # model calls per user request
    out_tokens: int           # output tokens per call
    j_per_token: float        # accelerator joules per output token

    def accel_wh(self):
        return self.calls * self.out_tokens * self.j_per_token / 3600

    def wh(self):
        return full_stack_wh(self.accel_wh())


WORKLOADS = [
    Workload("chat answer, batch 512", 1, 627, 0.151),
    Workload("chat answer, batch 128", 1, 627, 0.209),
    Workload("reasoning answer", 1, 7035, 0.312),
    Workload("agent task, 20 calls", 20, 627, 0.209),   # ASSUMED: 20 chat-sized calls
]


def requests_per_day(wh_per_request, site_mw=SITE_MW, avg_load=AVG_LOAD):
    wh_per_day = site_mw * 1e6 * avg_load * 24
    return wh_per_day / wh_per_request


def electricity_share_of_gpu_hour(gpu_watts=GPU_WATTS, price_kwh=PRICE_KWH, rent=GPU_RENT_HOUR):
    """Electricity for one fully loaded GPU-hour, with host, idle reserve and PUE,
    as a share of what renting that GPU-hour costs."""
    kwh = full_stack_wh(gpu_watts) / 1000      # gpu_watts for one hour = gpu_watts Wh
    return kwh * price_kwh / rent, kwh * price_kwh


if __name__ == "__main__":
    print("Check: Google's accelerator energy 0.14 Wh -> full stack "
          f"{full_stack_wh(0.14):.3f} Wh (Google reports 0.24 Wh)")
    print(f"Full-stack factor: {full_stack_wh(1):.2f}x the accelerator energy\n")

    chat = WORKLOADS[0].wh()
    print(f"{'workload':<24}{'accel Wh':>10}{'total Wh':>10}{'x chat':>8}"
          f"{'requests/day at 100 MW':>26}")
    for w in WORKLOADS:
        print(f"{w.name:<24}{w.accel_wh():>10.3f}{w.wh():>10.3f}{w.wh() / chat:>8.1f}"
              f"{requests_per_day(w.wh()):>26,.0f}")

    print("\nA site serving 10 billion requests a day needs, on average:")
    for w in WORKLOADS:
        mw = 10e9 * w.wh() / 24 / 1e6
        print(f"  {w.name:<24}{mw:>8,.0f} MW")

    share, cost = electricity_share_of_gpu_hour()
    print(f"\nElectricity for one GPU-hour at full load: {full_stack_wh(GPU_WATTS) / 1000:.2f} kWh, "
          f"${cost:.3f}, {share:.1%} of a ${GPU_RENT_HOUR:.2f} rental")
    for price in (0.05, 0.15, 0.30):
        print(f"  at ${price:.2f}/kWh: {electricity_share_of_gpu_hour(price_kwh=price)[0]:.1%}")
