"""Варінт 2: Стохастична модель Петрі для конвейора.
Python 3, (зі структури лекції 8).
Запуск: python conveyor.py
Тест: python conveyor.py --test
Трейсинг: python conveyor.py --trace
"""
from dataclasses import dataclass, field, replace
import heapq
import itertools
import random
from statistics import mean
import argparse
from typing import Callable

@dataclass(frozen=True)
class Parameters:
    interval1: float = 5
    deviation1: float = 1
    batch1: int = 5
    interval2: float = 20
    deviation2: float = 7
    batch2: int = 20
    section_size: int = 10
    section_period: float = 10
    horizon: float = 1000

    def __post_init__(self):
        if not (0 <= self.deviation1 < self.interval1 and
                0 <= self.deviation2 < self.interval2):
            raise ValueError("Arrival intervals must be positive.")
        if min(self.batch1, self.batch2, self.section_size,
               self.section_period, self.horizon) <= 0:
            raise ValueError("Batch sizes, periods and horizon must be positive.")

@dataclass
class Transition:
    name: str
    inputs: dict[str, int]
    outputs: dict[str, int]
    delay: Callable[[], float]
    priority: int = 0

@dataclass
class Result:
    horizon: float
    slots: int
    filled: int # успішні рішення під час прибуття на ділянку
    completed: int # секції, складання яких завершено до H
    empty: int
    q1_mean: float
    q2_mean: float
    q1_max: int
    q2_max: int
    q1_final: int
    q2_final: int
    arrivals1: int
    arrivals2: int
    trace: list[str] = field(default_factory=list)

    @property
    def p_empty(self):
        return self.empty / self.slots if self.slots else float("nan")

    @property
    def throughput(self):
        return self.completed / self.horizon

class PetriSimulator:
    """
    Часові переходи споживають вхідні токени негайно та повертають вихідні токени у запланований час завершення.
    Вищий пріоритет перемагає конфлікти.
    Усі одночасні виходи обробляються перед перевіркою вхідних умов.
    """
    def __init__(self, p: Parameters, seed: int = 0, trace: bool = False):
        self.p = p
        r1 = random.Random(seed)
        r2 = random.Random(seed + 100_000_007)
        self.mark = {f"P{i}": int(i in (1, 3, 5)) for i in range(1, 9)}
        self.transitions = [
            Transition("T1", {"P1": 1}, {"P1": 1, "P2": p.batch1},
                       lambda: r1.uniform(p.interval1-p.deviation1,
                                          p.interval1+p.deviation1)),
            Transition("T2", {"P3": 1}, {"P3": 1, "P4": p.batch2},
                       lambda: r2.uniform(p.interval2-p.deviation2,
                                          p.interval2+p.deviation2)),
            Transition("T3", {"P5": 1}, {"P5": 1, "P6": 1},
                       lambda: p.section_period),
            Transition("T4", {"P2": p.section_size, "P4": p.section_size, "P6": 1},
                       {"P7": 1}, lambda: p.section_period, priority=1),
            Transition("T5", {"P6": 1}, {"P8": 1}, lambda: 0.0),
        ]
        self.transitions.sort(key=lambda t: -t.priority)
        self.events = []
        self.sequence = itertools.count()
        self.started = {t.name: 0 for t in self.transitions}
        self.finished = dict(self.started)
        self.time = 0.0
        self.area = {"P2": 0.0, "P4": 0.0}
        self.maximum = {"P2": 0, "P4": 0}
        self.trace_enabled = trace
        self.trace = []

    def log(self, action, transition):
        if self.trace_enabled:
            self.trace.append(f"{self.time:8.2f} {action:5} {transition.name}"
                              f"  Q1={self.mark['P2']:3} Q2={self.mark['P4']:3}"
                              f"  slot={self.mark['P6']}")

    def enabled(self, t):
        return all(self.mark[p] >= w for p, w in t.inputs.items())

    def start_enabled(self):
        # T4 має вищий пріоритет, ніж T5; один і той самий токен P6 не можна використовувати двічі.
        while True:
            t = next((t for t in self.transitions if self.enabled(t)), None)
            if t is None:
                break
            for pos, weight in t.inputs.items():
                self.mark[pos] -= weight
            self.started[t.name] += 1
            heapq.heappush(self.events,
                           (self.time + t.delay(), next(self.sequence), t))
            self.log("start", t)

    def advance(self, time):
        for pos in self.area:
            self.area[pos] += self.mark[pos] * (time - self.time)
        self.time = time

    def finish_simultaneous(self):
        while self.events and self.events[0][0] == self.time:
            _, _, t = heapq.heappop(self.events)
            for pos, weight in t.outputs.items():
                self.mark[pos] += weight
            self.finished[t.name] += 1
            self.log("end", t)
        # Спостерігає короткочасний пік у черзі після вихідних даних і перед безпосередніми вхідними даними.
        for pos in self.maximum:
            self.maximum[pos] = max(self.maximum[pos], self.mark[pos])

    def run(self):
        self.start_enabled()
        # Інтервал спостереження [0, H): події в момент H не враховуються.
        while self.events and self.events[0][0] < self.p.horizon:
            self.advance(self.events[0][0])
            self.finish_simultaneous()
            self.start_enabled()
        self.advance(self.p.horizon)
        filled = self.started["T4"]
        empty = self.started["T5"]
        result = Result(
            self.p.horizon, self.finished["T3"], filled, self.mark["P7"],
            empty, self.area["P2"]/self.p.horizon,
            self.area["P4"]/self.p.horizon, self.maximum["P2"],
            self.maximum["P4"], self.mark["P2"], self.mark["P4"],
            self.finished["T1"]*self.p.batch1,
            self.finished["T2"]*self.p.batch2, self.trace
        )
        # Перевірки збереження (працюють також тоді, коли T4 ще виконується).
        assert result.slots == filled + empty
        assert result.arrivals1 == result.q1_final + filled*self.p.section_size
        assert result.arrivals2 == result.q2_final + filled*self.p.section_size
        assert 0 <= filled-result.completed <= 1
        assert all(m >= 0 for m in self.mark.values())
        return result

def simulate(p=Parameters(), seed=0, trace=False):
    return PetriSimulator(p, seed, trace).run()

def tests():
    # Детермінований еталон: на 10-й хвилині перший слот пропускається; 
    # на 20-й, 30-й та 40-й хвилинах слоти заповнюються; на 41-й хвилині
    # остання успішна збірка все ще триває.
    r = simulate(Parameters(deviation1=0, deviation2=0, horizon=41), trace=True)
    assert (r.slots, r.empty, r.filled, r.completed) == (4, 1, 3, 2)
    assert (r.q1_final, r.q2_final) == (10, 10)
    assert (r.q1_max, r.q2_max) == (20, 20)
    # Точна площа під детермінованими чергами на інтервалі [0, 41).
    assert abs(r.q1_mean - 410/41) < 1e-10
    assert abs(r.q2_mean - 110/41) < 1e-10
    # Протягом інтервалу спостереження не надходить жодного елемента type-2.
    r = simulate(Parameters(interval2=1000, deviation2=0, horizon=51))
    assert (r.slots, r.empty, r.filled) == (5, 5, 0)
    # Достатня кількість надходжень: у детермінованому прогоні немає пропущених ділянок.
    r = simulate(Parameters(interval1=2, deviation1=0, interval2=4,
                            deviation2=0, horizon=51))
    assert (r.slots, r.empty, r.filled) == (5, 0, 5)
    # Відтворюваність і збереження в обох конфігураціях.
    for size in (10, 20):
        p = Parameters(section_size=size, section_period=size)
        assert simulate(p, 42) == simulate(p, 42)
        for seed in range(10):
            simulate(p, seed)
    print("All deterministic and conservation tests passed.")

def print_pilot():
    print("Pilot: 4 runs, H=1000 min, seeds 0..3")
    print("Size period | P(empty) | mean Q1 | mean Q2 | max Q1* | max Q2* | products/min**")
    for size in (10, 20):
        p = Parameters(section_size=size, section_period=size)
        runs = [simulate(p, i) for i in range(4)]
        print(f"{size:4} {size:6} | {mean(r.p_empty for r in runs):8.4f} |"
              f" {mean(r.q1_mean for r in runs):7.2f} |"
              f" {mean(r.q2_mean for r in runs):7.2f} |"
              f" {mean(r.q1_max for r in runs):7.2f} |"
              f" {mean(r.q2_max for r in runs):7.2f} |"
              f" {mean(r.throughput*2*size for r in runs):14.4f}")
    print("* Average of per-run maxima; not an overall maximum.")
    print("** Completed items of both types per minute, accounting for assembly time.")

def verification():
    """У кожному випадку змінюється один вхідний параметр."""
    base = Parameters(horizon=1000)
    cases = [
        ("base", base),
        ("interval1=8", replace(base, interval1=8)),
        ("interval2=30", replace(base, interval2=30)),
        ("size=15", replace(base, section_size=15)),
        ("period=15", replace(base, section_period=15)),
    ]
    print("Verification: 4 runs per case, same seeds 0..3, H=1000 min")
    print("Case         | P(empty) | mean Q1 | mean Q2 | mean filled | mean empty")
    for name,p in cases:
        runs = [simulate(p, i) for i in range(4)]
        print(f"{name:12} | {mean(r.p_empty for r in runs):8.4f} |"
              f" {mean(r.q1_mean for r in runs):7.2f} |"
              f" {mean(r.q2_mean for r in runs):7.2f} |"
              f" {mean(r.filled for r in runs):11.2f} |"
              f" {mean(r.empty for r in runs):10.2f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.test:
        tests()
    elif args.verify:
        verification()
    elif args.trace:
        r = simulate(Parameters(deviation1=0, deviation2=0, horizon=41),
                     trace=True)
        print("\n".join(r.trace))
        print("slots, filled, empty, completed:", r.slots, r.filled,
              r.empty, r.completed)
    else:
        print_pilot()