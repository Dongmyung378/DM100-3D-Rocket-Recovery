"""Quickstart example: run a certified DM100-R v7.0 RTLS or Wet-ASDS 6DOF mission."""

from __future__ import annotations

from dm100_3d import (
    DM100VehicleConfig,
    GncV2Config,
    PhysicsV2Config,
    Scenario3D,
    SimConfig3D,
    active_backend_name,
    run_flight_3d,
)


def main() -> None:
    print(f"Active DM100-R backend: {active_backend_name()}")
    veh = DM100VehicleConfig.dm100_r_v70()
    pv2 = PhysicsV2Config.dm100r_v70()
    gv2 = GncV2Config.dm100r_v70()
    summary, _ = run_flight_3d(
        scenario=Scenario3D(name="quickstart_rtls", seed=70001, physics_v2=pv2, gnc_v2=gv2),
        vehicle=veh,
        sim_config=SimConfig3D(
            record_replay=False, seed=70001, sensor_seed=71001, physics_v2=pv2, gnc_v2=gv2
        ),
    )
    print(f"Outcome: {summary['outcome']} | Flight time: {summary['flight_time_s']:.2f} s")
    print(f"Remaining prop: {summary['main_remaining_kg']:.1f} kg")
    print(f"v7.0 metrics: {summary.get('v70_physics_metrics')}")


if __name__ == "__main__":
    main()
