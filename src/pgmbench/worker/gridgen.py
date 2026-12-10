# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Deterministic synthetic grid generator.

Runs inside a variant environment (only needs numpy + power_grid_model). Given the same case key,
both variants generate bit-identical input/update data; the orchestrator verifies this via a
fingerprint of the generated buffers.

Topologies (all nodes at 10.5 kV, node 0 is a stiff source "hub"):

* ``radial``: feeders of (at most) 20 nodes hanging off the hub. Tree -> no fill-in, ~O(N).
* ``light``:  radial + short tie lines at ~3% of the nodes, each connecting a node to the node 3 positions
             further down the same feeder: many small, local cycles of 4 lines that do not pass the hub.
* ``heavy``:  square lattice (wheelbarrow/transmission-like heavy meshing), fed from the hub at one
             corner and the middle of the first row. Large cycles, substantial LU fill-in.

Every non-hub node has a ``sym_load``; every 10th non-hub node also an ``asym_load``. ``load_scale`` scales all
loads (default 1: lightly loaded, few iterations; larger values push iterative methods towards more
iterations and convergence edge cases).
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
from power_grid_model import ComponentType, DatasetType, initialize_array

U_RATED = 10.5e3
FEEDER_LEN = 20
SQRT3 = math.sqrt(3.0)


def _topology(kind: str, n_nodes: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return (from_node, to_node) arrays of line endpoints. Node 0 is the hub."""
    n = n_nodes
    if n < 2:
        raise ValueError("need at least 2 nodes")
    if kind in ("radial", "light"):
        idx = np.arange(1, n)
        pos = idx - 1
        depth = pos % FEEDER_LEN
        pos // FEEDER_LEN
        frm = np.where(depth == 0, 0, idx - 1)
        to = idx
        if kind == "light":
            # local loop: node s -> node s+3 on the same feeder (cycle s, s+1, s+2, s+3: 4 lines)
            ok = (depth + 3 < FEEDER_LEN) & (idx + 3 < n)
            cand = idx[ok]
            if len(cand) == 0:
                raise ValueError("light mesh needs at least 5 nodes")
            n_ties = min(max(1, round(0.03 * n)), len(cand))
            starts = np.sort(rng.choice(cand, size=n_ties, replace=False))
            frm = np.concatenate([frm, starts])
            to = np.concatenate([to, starts + 3])
        return frm, to
    if kind == "heavy":
        m = n - 1
        side = max(2, math.ceil(math.sqrt(m)))
        ids = np.arange(1, n)
        _r, c = divmod(ids - 1, side)
        f_list, t_list = [], []
        right = (c + 1 < side) & (ids + 1 < n)
        f_list.append(ids[right])
        t_list.append(ids[right] + 1)
        down = ids + side < n
        f_list.append(ids[down])
        t_list.append(ids[down] + side)
        feed = sorted({1, 1 + min(side // 2, m - 1)})
        f_list.append(np.zeros(len(feed), dtype=ids.dtype))
        t_list.append(np.asarray(feed, dtype=ids.dtype))
        return np.concatenate(f_list), np.concatenate(t_list)
    raise ValueError(f"unknown topology {kind!r}")


def file_hash(path: str) -> str:
    with open(path, "rb") as f:
        data = f.read().replace(bytes([13, 10]), bytes([10]))  # line-ending independent
        return hashlib.sha256(data).hexdigest()[:16]


def generate_input(topology: str, n_nodes: int, calc: str, symmetric: bool, seed: int, load_scale: float = 1.0) -> dict:
    rng = np.random.default_rng([seed, n_nodes, ["radial", "light", "heavy"].index(topology)])
    frm, to = _topology(topology, n_nodes, rng)
    n_lines = len(frm)
    next_id = 0

    def ids(k: int) -> np.ndarray:
        nonlocal next_id
        out = np.arange(next_id, next_id + k, dtype=np.int32)
        next_id += k
        return out

    node = initialize_array(DatasetType.input, ComponentType.node, n_nodes)
    node["id"] = ids(n_nodes)
    node["u_rated"] = U_RATED

    line = initialize_array(DatasetType.input, ComponentType.line, n_lines)
    line["id"] = ids(n_lines)
    line["from_node"] = node["id"][frm]
    line["to_node"] = node["id"][to]
    line["from_status"] = 1
    line["to_status"] = 1
    r1 = 0.05 + 0.05 * rng.random(n_lines)
    line["r1"] = r1
    line["x1"] = 0.8 * r1
    line["c1"] = 1e-8
    line["tan1"] = 0.0
    line["r0"] = 3.0 * r1
    line["x0"] = 2.4 * r1
    line["c0"] = 0.5e-8
    line["tan0"] = 0.0
    line["i_n"] = 1000.0

    source = initialize_array(DatasetType.input, ComponentType.source, 1)
    source["id"] = ids(1)
    source["node"] = node["id"][0]
    source["status"] = 1
    source["u_ref"] = 1.0
    source["sk"] = 1e12

    load_nodes = node["id"][1:]
    n_loads = len(load_nodes)
    base_p = min(20e3, 5e6 / max(n_loads, 1)) * load_scale
    sym_load = initialize_array(DatasetType.input, ComponentType.sym_load, n_loads)
    sym_load["id"] = ids(n_loads)
    sym_load["node"] = load_nodes
    sym_load["status"] = 1
    sym_load["type"] = 0  # const power
    sym_load["p_specified"] = base_p * (0.5 + 0.5 * rng.random(n_loads))
    sym_load["q_specified"] = 0.3 * sym_load["p_specified"]

    asym_nodes = load_nodes[::10]
    n_asym = len(asym_nodes)
    asym_load = initialize_array(DatasetType.input, ComponentType.asym_load, n_asym)
    asym_load["id"] = ids(n_asym)
    asym_load["node"] = asym_nodes
    asym_load["status"] = 1
    asym_load["type"] = 0
    unbalance = np.array([0.2, 0.5, 0.3])
    asym_load["p_specified"] = base_p * unbalance[None, :] * (0.5 + rng.random((n_asym, 1)))
    asym_load["q_specified"] = 0.3 * asym_load["p_specified"]

    data = {
        ComponentType.node: node,
        ComponentType.line: line,
        ComponentType.source: source,
        ComponentType.sym_load: sym_load,
        ComponentType.asym_load: asym_load,
    }

    if calc == "se":

        def noise(shape):
            return 1.0 + 0.01 * rng.standard_normal(shape)

        appliances = np.concatenate([sym_load["id"], asym_load["id"], source["id"]])
        n_sens = len(appliances)
        term = np.concatenate(
            [np.full(n_loads + n_asym, 4, dtype=np.int8), np.array([2], dtype=np.int8)]
        )  # 4=load,2=source
        p_sym = np.concatenate(
            [
                sym_load["p_specified"],
                asym_load["p_specified"].sum(axis=1),
                # source: generator reference direction (positive = injected into the grid)
                [sym_load["p_specified"].sum() + asym_load["p_specified"].sum()],
            ]
        )
        if symmetric:
            vs = initialize_array(DatasetType.input, ComponentType.sym_voltage_sensor, 1)
            vs["u_measured"] = U_RATED
            vs["u_angle_measured"] = 0.0
            ps = initialize_array(DatasetType.input, ComponentType.sym_power_sensor, n_sens)
            ps["p_measured"] = p_sym * noise(n_sens)
            ps["q_measured"] = 0.3 * p_sym * noise(n_sens)
            ps["power_sigma"] = np.maximum(np.abs(p_sym) * 0.02, 1.0)
        else:
            vs = initialize_array(DatasetType.input, ComponentType.asym_voltage_sensor, 1)
            vs["u_measured"] = U_RATED / SQRT3
            # with magnitude-only voltage measurement, asym iterative_linear SE does not converge on this set
            vs["u_angle_measured"] = np.array([0.0, -2.0 * np.pi / 3.0, 2.0 * np.pi / 3.0])
            ps = initialize_array(DatasetType.input, ComponentType.asym_power_sensor, n_sens)
            p3 = np.concatenate(
                [
                    np.repeat(sym_load["p_specified"][:, None] / 3.0, 3, axis=1),
                    asym_load["p_specified"],
                    np.full((1, 3), p_sym[-1] / 3.0),
                ]
            )
            ps["p_measured"] = p3 * noise((n_sens, 3))
            ps["q_measured"] = 0.3 * p3 * noise((n_sens, 3))
            ps["power_sigma"] = np.maximum(np.abs(p_sym) * 0.02, 1.0)
        vs["id"] = ids(1)
        vs["measured_object"] = node["id"][0]
        vs["u_sigma"] = 50.0
        ps["id"] = ids(n_sens)
        ps["measured_object"] = appliances
        ps["measured_terminal_type"] = term
        data[ComponentType.sym_voltage_sensor if symmetric else ComponentType.asym_voltage_sensor] = vs
        data[ComponentType.sym_power_sensor if symmetric else ComponentType.asym_power_sensor] = ps

    if calc == "sc":
        fault = initialize_array(DatasetType.input, ComponentType.fault, 1)
        fault["id"] = ids(1)
        fault["status"] = 1
        fault["fault_object"] = node["id"][n_nodes // 2]
        fault["fault_type"] = 0 if symmetric else 1  # three_phase / single_phase_to_ground
        fault["fault_phase"] = 0 if symmetric else 1  # abc / a
        fault["r_f"] = 0.1
        fault["x_f"] = 0.0
        data[ComponentType.fault] = fault

    return data


def generate_update(input_data: dict, calc: str, symmetric: bool, batch_size: int, seed: int) -> dict:
    """Batch update with `batch_size` scenarios; every scenario updates all loads / sensors (or the fault)."""
    rng = np.random.default_rng([seed, batch_size, 7])
    if calc == "pf":
        loads = input_data[ComponentType.sym_load]
        n = len(loads)
        upd = initialize_array(DatasetType.update, ComponentType.sym_load, (batch_size, n))
        upd["id"] = loads["id"][None, :]
        scale = 0.8 + 0.4 * rng.random((batch_size, n))
        upd["p_specified"] = loads["p_specified"][None, :] * scale
        upd["q_specified"] = loads["q_specified"][None, :] * scale
        return {ComponentType.sym_load: upd}
    if calc == "se":
        comp = ComponentType.sym_power_sensor if symmetric else ComponentType.asym_power_sensor
        sens = input_data[comp]
        n = len(sens)
        upd = initialize_array(DatasetType.update, comp, (batch_size, n))
        upd["id"] = sens["id"][None, :]
        if symmetric:
            scale = 1.0 + 0.02 * rng.standard_normal((batch_size, n))
        else:
            scale = 1.0 + 0.02 * rng.standard_normal((batch_size, n, 3))
        upd["p_measured"] = sens["p_measured"][None, ...] * scale
        upd["q_measured"] = sens["q_measured"][None, ...] * scale
        return {comp: upd}
    if calc == "sc":
        fault = input_data[ComponentType.fault]
        nodes = input_data[ComponentType.node]["id"]
        upd = initialize_array(DatasetType.update, ComponentType.fault, (batch_size, 1))
        upd["id"] = fault["id"][0]
        upd["fault_object"] = rng.choice(nodes, size=(batch_size, 1))
        upd["r_f"] = 0.05 + 0.1 * rng.random((batch_size, 1))
        return {ComponentType.fault: upd}
    raise ValueError(calc)


def fingerprint(*datasets: dict | None) -> str:
    h = hashlib.sha256()
    for ds in datasets:
        if ds is None:
            h.update(b"<none>")
            continue
        for name in sorted(ds, key=str):
            arr = ds[name]
            h.update(str(name).encode())
            h.update(str(arr.shape).encode())
            # field by field: structured arrays are aligned and their padding bytes are uninitialised
            for field in arr.dtype.names:
                col = np.ascontiguousarray(arr[field])
                h.update(field.encode())
                h.update(str(col.dtype).encode())
                h.update(col.tobytes())
    return h.hexdigest()[:16]
