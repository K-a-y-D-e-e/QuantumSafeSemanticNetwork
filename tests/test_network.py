import pytest

from network.flows.flow import NetworkFlow
from network.nodes.node import NetworkNode
from network.simulation.analyzer import NetworkAnalyzer
from network.simulation.event_simulator import EventDrivenSimulator
from network.simulation.link import NetworkLink
from network.simulation.scheduler import PriorityScheduler
from network.simulation.simulator import NetworkSimulator

A, B = NetworkNode("A"), NetworkNode("B")


def packet(flow_id, priority, deadline_ms, arrival_time_us=0):
    flow = NetworkFlow(flow_id, A, B, priority, deadline_ms)
    return flow.create_packet(b"x" * 1000, arrival_time_us)


def test_link_delay():
    link = NetworkLink(bandwidth_mbps=10, propagation_delay_us=100)
    assert link.transmission_delay_us(1000) == pytest.approx(800)
    assert link.total_delay_us(1000) == pytest.approx(900)


def test_priority_order():
    packets = [packet(1, "LOW", 20), packet(2, "HIGH", 1), packet(3, "MEDIUM", 5)]
    ordered = PriorityScheduler().schedule(packets)
    assert [p["flow_id"] for p in ordered] == [2, 3, 1]


def test_event_simulation_timing_and_deadlines():
    link = NetworkLink(bandwidth_mbps=10, propagation_delay_us=100)
    packets = [packet(1, "LOW", 1, 50), packet(2, "HIGH", 1, 0), packet(3, "MEDIUM", 5, 50)]
    results = EventDrivenSimulator(link, PriorityScheduler()).simulate(packets)

    assert [r["flow_id"] for r in results] == [2, 3, 1]
    assert [r["completion_time_us"] for r in results] == pytest.approx([900, 1800, 2700])
    assert [r["deadline_met"] for r in results] == [True, True, False]

    summary = NetworkAnalyzer.analyze(results)
    assert summary["deadline_misses"] == 1
    assert summary["average_latency_us"] == pytest.approx((900 + 1750 + 2650) / 3)


def test_simulator_delivers_packet():
    source, destination = NetworkNode("S"), NetworkNode("D")
    simulator = NetworkSimulator()
    simulator.add_node(source)
    simulator.add_node(destination)
    sent = NetworkFlow(1, source, destination, "HIGH", 1).create_packet(b"MOVE")
    simulator.transmit(sent)
    assert destination.received_packets == [sent]
