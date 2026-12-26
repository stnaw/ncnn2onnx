#!/usr/bin/env python3
"""
Direct NCNN (.param + .bin) -> ONNX (Opset 17) converter.

Design:
- Parses NCNN text .param and sequential binary .bin strictly (asserting exact
  byte consumption at EOF so weight stream misalignment is impossible).
- Internally preserves exact NCNN batch-less tensor ranks (1D..4D: [w], [h,w],
  [c,h,w], [c,d,h,w]) so axis-sensitive layers (Reshape, Permute, Concat, Slice,
  Crop, Softmax, SDPA, Gemm, MatMul, LayerNorm, Reduction, ExpandDims, Squeeze)
  map 1:1 with zero batch-axis offset bugs.
- Spatial 4D-only ONNX ops (Conv, ConvTranspose, Pool, Resize, BatchNorm,
  GroupNorm, InstanceNorm, DepthToSpace, SpaceToDepth) locally wrap 3D [c,h,w]
  tensors with Unsqueeze(0) / Squeeze(0).
- Graph boundary: inputs accept standard N=1 batched shapes (e.g. [1,C,H,W])
  and squeeze axis 0 into NCNN's internal shape; outputs optionally prepend N=1
  (default True when --add-batch is enabled).
"""

from __future__ import annotations

import argparse
import itertools
import math
import pathlib
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

__version__ = "0.1.0"
OPSET_VERSION = 17
IR_VERSION = 8
EXTERNAL_DATA_THRESHOLD = int(1.8 * 1024 * 1024 * 1024)

# 4D Permute lexicographic table (24 permutations of (0, 1, 2, 3))
_PERM4_TABLE: List[Tuple[int, int, int, int]] = list(itertools.permutations((0, 1, 2, 3)))
_PERM3_TABLE: List[Tuple[int, int, int]] = list(itertools.permutations((0, 1, 2)))
_PERM2_TABLE: List[Tuple[int, int]] = [(0, 1), (1, 0)]


def _align4(n: int) -> int:
    return (n + 3) & ~3


class ModelBinReader:
    """Sequential reader matching NCNN's ModelBinFromStdio::load(w, type)."""

    def __init__(self, data: bytes):
        self.data = data
        self.offset = 0
        self.size = len(data)

    def load(self, count: int, load_type: int = 0) -> np.ndarray:
        if count <= 0:
            return np.zeros((0,), dtype=np.float32)
        if load_type == 1:
            nbytes = count * 4
            if self.offset + nbytes > self.size:
                raise ValueError(f"Bin EOF in type=1 read: need {nbytes} at {self.offset}/{self.size}")
            arr = np.frombuffer(self.data, dtype=np.float32, count=count, offset=self.offset).copy()
            self.offset += nbytes
            return arr

        # load_type == 0: 4-byte tag header
        if self.offset + 4 > self.size:
            raise ValueError(f"Bin EOF reading tag at {self.offset}/{self.size}")
        tag = struct.unpack_from("<I", self.data, self.offset)[0]
        self.offset += 4

        if tag == 0x00000000 or tag == 0x0002C056:
            nbytes = count * 4
            if self.offset + nbytes > self.size:
                raise ValueError(f"Bin EOF in fp32 read: need {nbytes} at {self.offset}/{self.size}")
            arr = np.frombuffer(self.data, dtype=np.float32, count=count, offset=self.offset).copy()
            self.offset += nbytes
            return arr
        elif tag == 0x01306B47:
            # FP16
            raw_bytes = count * 2
            aligned = _align4(raw_bytes)
            if self.offset + aligned > self.size:
                raise ValueError(f"Bin EOF in fp16 read: need {aligned} at {self.offset}/{self.size}")
            arr = np.frombuffer(self.data, dtype=np.float16, count=count, offset=self.offset).astype(np.float32)
            self.offset += aligned
            return arr
        elif tag == 0x000D4B38:
            # INT8
            aligned = _align4(count)
            if self.offset + aligned > self.size:
                raise ValueError(f"Bin EOF in int8 read: need {aligned} at {self.offset}/{self.size}")
            arr = np.frombuffer(self.data, dtype=np.int8, count=count, offset=self.offset).astype(np.float32)
            self.offset += aligned
            return arr
        else:
            raise ValueError(f"Unknown NCNN ModelBin tag 0x{tag:08x} at offset {self.offset - 4}")


class ParamLayer:
    def __init__(self, ltype: str, name: str, bottoms: List[str], tops: List[str], params: Dict[int, Any]):
        self.ltype = ltype
        self.name = name
        self.bottoms = bottoms
        self.tops = tops
        self.params = params

    def get_int(self, key: int, default: int = 0) -> int:
        v = self.params.get(key)
        return default if v is None else int(v)

    def get_float(self, key: int, default: float = 0.0) -> float:
        v = self.params.get(key)
        return default if v is None else float(v)

    def get_array(self, key: int, is_float: bool = False) -> Optional[List[Any]]:
        # Array keys in NCNN .param are stored as -(key + 23300)
        akey = -(key + 23300)
        v = self.params.get(akey)
        if v is None:
            return None
        if is_float:
            return [float(x) for x in v]
        return [int(x) for x in v]


def parse_param_file(param_text: str) -> List[ParamLayer]:
    lines = [l.strip() for l in param_text.splitlines() if l.strip()]
    if len(lines) < 2 or lines[0] != "7767517":
        raise ValueError(f"Invalid NCNN param header: {lines[0] if lines else '<empty>'}")
    layers: List[ParamLayer] = []
    for line in lines[2:]:
        toks = line.split()
        ltype = toks[0]
        # Layer name can occasionally contain spaces (e.g. from ONNX tensor names like d[1, 2])
        nb_idx = 2
        while nb_idx + 1 < len(toks):
            if toks[nb_idx].isdigit() and toks[nb_idx + 1].isdigit():
                break
            nb_idx += 1
        name = " ".join(toks[1:nb_idx])
        nb, nt = int(toks[nb_idx]), int(toks[nb_idx + 1])
        bottoms = toks[nb_idx + 2 : nb_idx + 2 + nb]
        tops = toks[nb_idx + 2 + nb : nb_idx + 2 + nb + nt]
        params: Dict[int, Any] = {}
        for kv in toks[nb_idx + 2 + nb + nt :]:
            if "=" not in kv:
                continue
            k_s, v_s = kv.split("=", 1)
            k = int(k_s)
            if k <= -23300:
                parts = v_s.split(",")
                # First element is array length
                vals = parts[1:]
                params[k] = vals
            else:
                if "." in v_s or "e" in v_s or "E" in v_s:
                    params[k] = float(v_s)
                else:
                    params[k] = int(v_s)
        layers.append(ParamLayer(ltype, name, bottoms, tops, params))
    return layers


class NCNN2ONNXConverter:
    def __init__(
        self,
        param_text: str,
        bin_bytes: bytes,
        input_shapes: Optional[Dict[str, List[int]]] = None,
        output_names: Optional[List[str]] = None,
        add_batch: bool = True,
    ):
        self.layers = parse_param_file(param_text)
        self.bin = ModelBinReader(bin_bytes)
        self.input_shapes_override = input_shapes or {}
        self.explicit_outputs = output_names
        self.add_batch = add_batch

        self.nodes: List[onnx.NodeProto] = []
        self.initializers: List[onnx.TensorProto] = []
        self.graph_inputs: List[onnx.ValueInfoProto] = []
        self.graph_outputs: List[onnx.ValueInfoProto] = []

        # Map NCNN blob name -> current ONNX tensor name
        self.alias: Dict[str, str] = {}
        # Track NCNN-native (batch-less) shape of every ONNX tensor name
        self.shapes: Dict[str, List[int]] = {}
        self.counter = 0

    def _fresh(self, prefix: str = "t") -> str:
        self.counter += 1
        return f"_{prefix}_{self.counter}"

    def _resolve(self, blob: str) -> str:
        cur = blob
        seen = set()
        while cur in self.alias and cur not in seen:
            seen.add(cur)
            cur = self.alias[cur]
        return cur

    def _const(self, arr: np.ndarray, prefix: str = "c") -> str:
        name = self._fresh(prefix)
        arr_c = arr if arr.ndim == 0 else np.ascontiguousarray(arr)
        self.initializers.append(numpy_helper.from_array(arr_c, name=name))
        self.shapes[name] = list(arr_c.shape)
        return name

    def _emit(self, op_type: str, inputs: List[str], outputs: List[str], name: str = "", **attrs) -> None:
        self.nodes.append(helper.make_node(op_type, inputs, outputs, name=name or self._fresh(op_type), **attrs))

    def _unsqueeze0(self, x: str) -> str:
        ax = self._const(np.array([0], dtype=np.int64), "ax0")
        y = self._fresh("unsq0")
        self._emit("Unsqueeze", [x, ax], [y])
        if x in self.shapes:
            self.shapes[y] = [1] + list(self.shapes[x])
        return y

    def _squeeze0(self, x: str, out: Optional[str] = None) -> str:
        ax = self._const(np.array([0], dtype=np.int64), "ax0")
        y = out or self._fresh("sq0")
        self._emit("Squeeze", [x, ax], [y])
        if x in self.shapes and len(self.shapes[x]) >= 1:
            self.shapes[y] = list(self.shapes[x][1:])
        return y

    def _apply_activation(self, x: str, act_type: int, act_params: Optional[List[float]], out: str, name: str) -> str:
        if act_type == 0:
            return x
        if act_type == 1:
            self._emit("Relu", [x], [out], name=f"{name}_relu")
        elif act_type == 2:
            slope = float(act_params[0]) if act_params else 0.0
            self._emit("LeakyRelu", [x], [out], name=f"{name}_lrelu", alpha=slope)
        elif act_type == 3:
            lo = float(act_params[0]) if act_params and len(act_params) >= 1 else 0.0
            hi = float(act_params[1]) if act_params and len(act_params) >= 2 else 6.0
            lo_c = self._const(np.array(lo, dtype=np.float32), "clip_min")
            hi_c = self._const(np.array(hi, dtype=np.float32), "clip_max")
            self._emit("Clip", [x, lo_c, hi_c], [out], name=f"{name}_clip")
        elif act_type == 4:
            self._emit("Sigmoid", [x], [out], name=f"{name}_sig")
        elif act_type == 5:
            # Mish: x * tanh(softplus(x))
            sp, th = self._fresh("mish_sp"), self._fresh("mish_th")
            self._emit("Softplus", [x], [sp])
            self._emit("Tanh", [sp], [th])
            self._emit("Mul", [x, th], [out], name=f"{name}_mish")
        elif act_type == 6:
            # HardSwish: x * clip(alpha*x + beta, 0, 1)
            alpha = float(act_params[0]) if act_params and len(act_params) >= 1 else 1.0 / 6.0
            beta = float(act_params[1]) if act_params and len(act_params) >= 2 else 0.5
            hs = self._fresh("hswish_hs")
            self._emit("HardSigmoid", [x], [hs], alpha=alpha, beta=beta)
            self._emit("Mul", [x, hs], [out], name=f"{name}_hswish")
        else:
            raise NotImplementedError(f"Unsupported fused activation_type={act_type} in {name}")
        if x in self.shapes:
            self.shapes[out] = list(self.shapes[x])
        return out

    def convert(self) -> onnx.ModelProto:
        # Determine graph outputs (blobs produced but never consumed)
        consumed = set()
        produced_order: List[str] = []
        for l in self.layers:
            for b in l.bottoms:
                consumed.add(b)
            for t in l.tops:
                produced_order.append(t)

        if self.explicit_outputs:
            final_blobs = list(self.explicit_outputs)
        else:
            final_blobs = [b for b in produced_order if b not in consumed]

        # Dispatch every layer
        for layer in self.layers:
            self._dispatch(layer)

        # Verify exact .bin consumption
        if self.bin.offset != self.bin.size:
            raise ValueError(
                f"NCNN .bin byte mismatch: consumed {self.bin.offset} / {self.bin.size} bytes "
                f"(delta={self.bin.size - self.bin.offset})"
            )

        # Build graph outputs
        for blob in final_blobs:
            src = self._resolve(blob)
            shp = self.shapes.get(src)
            if self.add_batch and shp is not None:
                # Wrap output with leading batch=1 and expose under exact blob name
                out_name = blob if blob != src else self._fresh("out_b")
                if out_name != blob:
                    # Need output to have exact name `blob`; rename internal node output
                    self._rename_tensor(src, out_name)
                    src = out_name
                    out_name = blob
                ax = self._const(np.array([0], dtype=np.int64), "out_ax0")
                self._emit("Unsqueeze", [src, ax], [out_name], name=f"_out_batch_{blob}")
                out_shp = [1] + list(shp)
                self.graph_outputs.append(helper.make_tensor_value_info(out_name, TensorProto.FLOAT, out_shp))
            else:
                if src != blob:
                    self._emit("Identity", [src], [blob], name=f"_out_id_{blob}")
                self.graph_outputs.append(helper.make_tensor_value_info(blob, TensorProto.FLOAT, shp))

        self._optimize_batch1()

        graph = helper.make_graph(
            self.nodes,
            "ncnn2onnx",
            self.graph_inputs,
            self.graph_outputs,
            initializer=self.initializers,
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET_VERSION)])
        model.ir_version = IR_VERSION
        model.producer_name = "ncnn2onnx"
        model.producer_version = __version__
        return model

    def _rename_tensor(self, old: str, new: str) -> None:
        for n in self.nodes:
            for i, x in enumerate(n.input):
                if x == old:
                    n.input[i] = new
            for i, x in enumerate(n.output):
                if x == old:
                    n.output[i] = new
        for init in self.initializers:
            if init.name == old:
                init.name = new
        if old in self.shapes:
            self.shapes[new] = self.shapes.pop(old)

    def _optimize_batch1(self) -> None:
        """Whole-graph batch-1 promotion to eliminate redundant Squeeze(0)/Unsqueeze(0) pairs.

        NCNN layers operate on batch-less tensors, so per-layer emission wraps 4D-native
        ONNX ops (Conv, Pool, BatchNorm, Resize, etc.) in Unsqueeze(0) / Squeeze(0).
        On GPU backends (MNN Metal / Vulkan), those redundant Squeeze/Unsqueeze pairs
        cause severe overhead and layout thrashing.

        This pass walks the graph in topological order, tracking a `promoted` map
        (batchless tensor -> its leading-batch-1 tensor), lifts batch-1-safe ops
        directly onto promoted tensors, cancels matching Unsqueeze(0) ops, lazily
        materializes Squeeze(0) only at unpromoted boundaries, and runs DCE.
        """
        const_arrays: Dict[str, np.ndarray] = {
            init.name: numpy_helper.to_array(init) for init in self.initializers
        }
        shapes: Dict[str, List[int]] = {k: list(v) for k, v in self.shapes.items()}
        for vi in self.graph_inputs:
            dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
            if dims and all(d > 0 for d in dims):
                shapes[vi.name] = dims
        for name, arr in const_arrays.items():
            shapes[name] = list(arr.shape)

        graph_input_names = {vi.name for vi in self.graph_inputs}
        graph_output_names = {vi.name for vi in self.graph_outputs}
        init_names = set(const_arrays.keys())

        defined_tensors = set(graph_input_names) | set(init_names)
        promoted: Dict[str, str] = {}
        repl: Dict[str, str] = {}
        new_nodes: List[onnx.NodeProto] = []
        ax0_shared: Optional[str] = None

        def make_const(arr: np.ndarray, prefix: str) -> str:
            name = self._const(arr, prefix)
            const_arrays[name] = np.ascontiguousarray(arr)
            shapes[name] = list(arr.shape)
            defined_tensors.add(name)
            init_names.add(name)
            return name

        def get_ax0() -> str:
            nonlocal ax0_shared
            if ax0_shared is None:
                ax0_shared = make_const(np.array([0], dtype=np.int64), "opt_ax0")
            return ax0_shared

        def resolve_repl(t: str) -> str:
            seen = set()
            while t in repl and t not in seen:
                seen.add(t)
                t = repl[t]
            return t

        def ensure_unpromoted(t: str) -> str:
            if not t:
                return t
            t = resolve_repl(t)
            if t in defined_tensors:
                return t
            if t in promoted:
                p = promoted[t]
                new_nodes.append(
                    helper.make_node("Squeeze", [p, get_ax0()], [t], name=self._fresh("opt_sq0"))
                )
                defined_tensors.add(t)
                return t
            return t

        def get_attr_dict(node: onnx.NodeProto) -> Dict[str, Any]:
            attrs: Dict[str, Any] = {}
            for a in node.attribute:
                attrs[a.name] = helper.get_attribute_value(a)
            return attrs

        def broadcast_ok(sa: List[int], sb: List[int]) -> Optional[List[int]]:
            ra, rb = len(sa), len(sb)
            r = max(ra, rb)
            pa = [1] * (r - ra) + list(sa)
            pb = [1] * (r - rb) + list(sb)
            out: List[int] = []
            for da, db in zip(pa, pb):
                if da == db:
                    out.append(da)
                elif da == 1:
                    out.append(db)
                elif db == 1:
                    out.append(da)
                else:
                    return None
            return out

        def is_const_axes0(t: str) -> bool:
            if t not in const_arrays:
                return False
            arr = const_arrays[t].reshape(-1)
            return arr.size == 1 and int(arr[0]) == 0

        UNARY_OPS = {
            "Relu", "LeakyRelu", "Clip", "Sigmoid", "Tanh", "Softplus", "HardSigmoid",
            "Elu", "Erf", "Abs", "Neg", "Floor", "Ceil", "Sqrt", "Exp", "Log",
            "Sin", "Cos", "Tan", "Asin", "Acos", "Atan", "Reciprocal", "Round",
            "Identity", "Cast",
        }
        BINARY_OPS = {"Add", "Sub", "Mul", "Div", "Max", "Min", "Pow"}
        REDUCE_OPS = {
            "ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd",
            "ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp", "ReduceSumSquare",
        }

        def infer_orig_shapes(node: onnx.NodeProto) -> None:
            op = node.op_type
            ins = list(node.input)
            outs = list(node.output)
            if not outs or all(o in shapes for o in outs):
                return
            x0 = ins[0] if ins else ""
            s0 = shapes.get(x0)
            if op in UNARY_OPS or op in ("Softmax", "LayerNormalization", "PRelu"):
                if s0 is not None and outs[0] not in shapes:
                    shapes[outs[0]] = list(s0)
            elif op in BINARY_OPS and len(ins) >= 2:
                sa, sb = shapes.get(ins[0]), shapes.get(ins[1])
                if sa is not None and sb is not None and outs[0] not in shapes:
                    b = broadcast_ok(sa, sb)
                    if b is not None:
                        shapes[outs[0]] = b
            elif op == "Squeeze" and s0 is not None and len(ins) >= 2 and ins[1] in const_arrays:
                ax = {int(a) % len(s0) for a in const_arrays[ins[1]].reshape(-1)}
                shapes[outs[0]] = [d for i, d in enumerate(s0) if i not in ax]
            elif op == "Unsqueeze" and s0 is not None and len(ins) >= 2 and ins[1] in const_arrays:
                new_rank = len(s0) + const_arrays[ins[1]].size
                ax = sorted(int(a) % new_rank for a in const_arrays[ins[1]].reshape(-1))
                res = list(s0)
                for a in ax:
                    res.insert(a, 1)
                shapes[outs[0]] = res
            elif op == "Transpose" and s0 is not None:
                attrs = get_attr_dict(node)
                perm = attrs.get("perm")
                if perm is not None and len(perm) == len(s0):
                    shapes[outs[0]] = [s0[p] for p in perm]
            elif op == "Reshape" and s0 is not None and len(ins) >= 2 and ins[1] in const_arrays:
                tgt = [int(v) for v in const_arrays[ins[1]].reshape(-1)]
                if 0 not in tgt:
                    total = 1
                    for d in s0:
                        total *= d
                    neg_idx = [i for i, v in enumerate(tgt) if v == -1]
                    if len(neg_idx) == 0:
                        shapes[outs[0]] = tgt
                    elif len(neg_idx) == 1:
                        known = 1
                        for v in tgt:
                            if v > 0:
                                known *= v
                        if known > 0 and total % known == 0:
                            tgt[neg_idx[0]] = total // known
                            shapes[outs[0]] = tgt
            elif op in REDUCE_OPS and s0 is not None:
                attrs = get_attr_dict(node)
                keepdims = int(attrs.get("keepdims", 1))
                axes = None
                if op == "ReduceSum":
                    if len(ins) >= 2 and ins[1] in const_arrays:
                        axes = [int(a) for a in const_arrays[ins[1]].reshape(-1)]
                else:
                    if "axes" in attrs:
                        axes = [int(a) for a in attrs["axes"]]
                if axes is not None:
                    ax_set = {a % len(s0) for a in axes}
                    if keepdims:
                        shapes[outs[0]] = [1 if i in ax_set else d for i, d in enumerate(s0)]
                    else:
                        shapes[outs[0]] = [d for i, d in enumerate(s0) if i not in ax_set]
            elif op == "MatMul" and len(ins) >= 2:
                sa, sb = shapes.get(ins[0]), shapes.get(ins[1])
                if sa is not None and sb is not None and len(sa) >= 2 and len(sb) >= 2:
                    b = broadcast_ok(sa[:-2], sb[:-2])
                    if b is not None:
                        shapes[outs[0]] = b + [sa[-2], sb[-1]]

        for node in self.nodes:
            infer_orig_shapes(node)
            op = node.op_type
            ins = list(node.input)
            outs = list(node.output)

            # 1. Squeeze(x, axes)
            if op == "Squeeze" and len(ins) >= 2 and ins[1] in const_arrays:
                x_raw = ins[0]
                y = outs[0]
                axes_arr = const_arrays[ins[1]].reshape(-1)
                if x_raw in promoted:
                    # Shift non-negative axes by +1 on promoted tensor
                    new_axes = np.array([int(a) + 1 if int(a) >= 0 else int(a) for a in axes_arr], dtype=np.int64)
                    ax_c = make_const(new_axes, "opt_sq_ax")
                    y_b1 = self._fresh("b1")
                    new_nodes.append(helper.make_node("Squeeze", [promoted[x_raw], ax_c], [y_b1], name=node.name))
                    defined_tensors.add(y_b1)
                    promoted[y] = y_b1
                    if y in shapes:
                        shapes[y_b1] = [1] + list(shapes[y])
                    continue
                x_res = resolve_repl(x_raw)
                x_shp = shapes.get(x_res)
                if is_const_axes0(ins[1]) and x_shp is not None and len(x_shp) >= 1 and x_shp[0] == 1:
                    # x_res is already the batch-1 version of y!
                    promoted[y] = x_res
                    if y not in shapes:
                        shapes[y] = list(x_shp[1:])
                    continue

            # 2. Unsqueeze(x, axes)
            if op == "Unsqueeze" and len(ins) >= 2 and ins[1] in const_arrays:
                x_raw = ins[0]
                y = outs[0]
                if x_raw in promoted:
                    if is_const_axes0(ins[1]):
                        # promoted[x_raw] already has shape [1] + shape(x_raw) == shape(y)!
                        repl[y] = promoted[x_raw]
                        continue
                    axes_arr = const_arrays[ins[1]].reshape(-1)
                    new_axes = np.array([int(a) + 1 if int(a) >= 0 else int(a) for a in axes_arr], dtype=np.int64)
                    ax_c = make_const(new_axes, "opt_unsq_ax")
                    y_b1 = self._fresh("b1")
                    new_nodes.append(helper.make_node("Unsqueeze", [promoted[x_raw], ax_c], [y_b1], name=node.name))
                    defined_tensors.add(y_b1)
                    promoted[y] = y_b1
                    if y in shapes:
                        shapes[y_b1] = [1] + list(shapes[y])
                    continue

            # 3. Unary / activation ops
            if op in UNARY_OPS and ins and ins[0] in promoted:
                new_ins = [promoted[ins[0]]] + [ensure_unpromoted(t) for t in ins[1:]]
                y = outs[0]
                y_b1 = self._fresh("b1")
                new_nodes.append(helper.make_node(op, new_ins, [y_b1], name=node.name, **get_attr_dict(node)))
                defined_tensors.add(y_b1)
                promoted[y] = y_b1
                if y in shapes:
                    shapes[y_b1] = [1] + list(shapes[y])
                continue

            # 4. PRelu(x, slope)
            if op == "PRelu" and len(ins) == 2 and ins[0] in promoted and ins[1] not in promoted:
                sx, ss = shapes.get(ins[0]), shapes.get(ins[1])
                if sx is not None and ss is not None and len(ss) <= len(sx):
                    y = outs[0]
                    y_b1 = self._fresh("b1")
                    new_nodes.append(helper.make_node("PRelu", [promoted[ins[0]], ensure_unpromoted(ins[1])], [y_b1], name=node.name))
                    defined_tensors.add(y_b1)
                    promoted[y] = y_b1
                    if y in shapes:
                        shapes[y_b1] = [1] + list(shapes[y])
                    continue

            # 5. Binary elementwise ops
            if op in BINARY_OPS and len(ins) == 2:
                a, b = ins[0], ins[1]
                a_p, b_p = a in promoted, b in promoted
                if a_p or b_p:
                    sa, sb, sy = shapes.get(a), shapes.get(b), shapes.get(outs[0])
                    if sa is not None and sb is not None and sy is not None:
                        new_sa = ([1] + sa) if a_p else sa
                        new_sb = ([1] + sb) if b_p else sb
                        # When only one side is promoted, ensure unpromoted side doesn't exceed rank
                        rank_ok = True
                        if a_p and not b_p and len(sb) > len(sa):
                            rank_ok = False
                        if b_p and not a_p and len(sa) > len(sb):
                            rank_ok = False
                        if rank_ok and broadcast_ok(new_sa, new_sb) == [1] + sy:
                            na = promoted[a] if a_p else ensure_unpromoted(a)
                            nb = promoted[b] if b_p else ensure_unpromoted(b)
                            y = outs[0]
                            y_b1 = self._fresh("b1")
                            new_nodes.append(helper.make_node(op, [na, nb], [y_b1], name=node.name))
                            defined_tensors.add(y_b1)
                            promoted[y] = y_b1
                            shapes[y_b1] = [1] + list(sy)
                            continue

            # 6. Concat (all inputs promoted)
            if op == "Concat" and ins and all(t in promoted for t in ins):
                attrs = get_attr_dict(node)
                axis = int(attrs.get("axis", 0))
                attrs["axis"] = axis + 1 if axis >= 0 else axis
                y = outs[0]
                y_b1 = self._fresh("b1")
                new_nodes.append(helper.make_node("Concat", [promoted[t] for t in ins], [y_b1], name=node.name, **attrs))
                defined_tensors.add(y_b1)
                promoted[y] = y_b1
                if y in shapes:
                    shapes[y_b1] = [1] + list(shapes[y])
                continue

            # 7. Split
            if op == "Split" and ins and ins[0] in promoted:
                attrs = get_attr_dict(node)
                axis = int(attrs.get("axis", 0))
                attrs["axis"] = axis + 1 if axis >= 0 else axis
                new_ins = [promoted[ins[0]]] + [ensure_unpromoted(t) for t in ins[1:]]
                new_outs = [self._fresh("b1") for _ in outs]
                new_nodes.append(helper.make_node("Split", new_ins, new_outs, name=node.name, **attrs))
                for o, ob1 in zip(outs, new_outs):
                    defined_tensors.add(ob1)
                    promoted[o] = ob1
                    if o in shapes:
                        shapes[ob1] = [1] + list(shapes[o])
                continue

            # 8. Softmax / LayerNormalization
            if op in ("Softmax", "LayerNormalization") and ins and ins[0] in promoted:
                attrs = get_attr_dict(node)
                axis = int(attrs.get("axis", -1))
                attrs["axis"] = axis + 1 if axis >= 0 else axis
                new_ins = [promoted[ins[0]]] + [ensure_unpromoted(t) for t in ins[1:]]
                y = outs[0]
                y_b1 = self._fresh("b1")
                new_nodes.append(helper.make_node(op, new_ins, [y_b1], name=node.name, **attrs))
                defined_tensors.add(y_b1)
                promoted[y] = y_b1
                if y in shapes:
                    shapes[y_b1] = [1] + list(shapes[y])
                continue

            # 9. Transpose
            if op == "Transpose" and ins and ins[0] in promoted:
                attrs = get_attr_dict(node)
                perm = attrs.get("perm")
                if perm is not None:
                    attrs["perm"] = [0] + [int(p) + 1 for p in perm]
                    y = outs[0]
                    y_b1 = self._fresh("b1")
                    new_nodes.append(helper.make_node("Transpose", [promoted[ins[0]]], [y_b1], name=node.name, **attrs))
                    defined_tensors.add(y_b1)
                    promoted[y] = y_b1
                    if y in shapes:
                        shapes[y_b1] = [1] + list(shapes[y])
                    continue

            # 10. Slice
            if op == "Slice" and len(ins) >= 4 and ins[0] in promoted and ins[3] in const_arrays:
                axes_arr = const_arrays[ins[3]].reshape(-1)
                new_axes = np.array([int(a) + 1 if int(a) >= 0 else int(a) for a in axes_arr], dtype=np.int64)
                ax_c = make_const(new_axes, "opt_sl_ax")
                new_ins = [promoted[ins[0]], ensure_unpromoted(ins[1]), ensure_unpromoted(ins[2]), ax_c]
                new_ins += [ensure_unpromoted(t) for t in ins[4:]]
                y = outs[0]
                y_b1 = self._fresh("b1")
                new_nodes.append(helper.make_node("Slice", new_ins, [y_b1], name=node.name))
                defined_tensors.add(y_b1)
                promoted[y] = y_b1
                if y in shapes:
                    shapes[y_b1] = [1] + list(shapes[y])
                continue

            # 11. Pad
            if op == "Pad" and len(ins) >= 2 and ins[0] in promoted and ins[1] in const_arrays:
                pads = const_arrays[ins[1]].reshape(-1)
                if pads.size % 2 == 0:
                    r = pads.size // 2
                    new_pads = np.concatenate([[0], pads[:r], [0], pads[r:]]).astype(np.int64)
                    pads_c = make_const(new_pads, "opt_pad")
                    new_ins = [promoted[ins[0]], pads_c] + [ensure_unpromoted(t) for t in ins[2:]]
                    y = outs[0]
                    y_b1 = self._fresh("b1")
                    new_nodes.append(helper.make_node("Pad", new_ins, [y_b1], name=node.name, **get_attr_dict(node)))
                    defined_tensors.add(y_b1)
                    promoted[y] = y_b1
                    if y in shapes:
                        shapes[y_b1] = [1] + list(shapes[y])
                    continue

            # 12. Tile
            if op == "Tile" and len(ins) == 2 and ins[0] in promoted and ins[1] in const_arrays:
                reps = const_arrays[ins[1]].reshape(-1)
                new_reps = np.concatenate([[1], reps]).astype(np.int64)
                reps_c = make_const(new_reps, "opt_tile")
                y = outs[0]
                y_b1 = self._fresh("b1")
                new_nodes.append(helper.make_node("Tile", [promoted[ins[0]], reps_c], [y_b1], name=node.name))
                defined_tensors.add(y_b1)
                promoted[y] = y_b1
                if y in shapes:
                    shapes[y_b1] = [1] + list(shapes[y])
                continue

            # 13. Reshape
            if op == "Reshape" and len(ins) == 2 and ins[0] in promoted and ins[1] in const_arrays:
                tgt = const_arrays[ins[1]].reshape(-1)
                if 0 not in tgt:
                    new_tgt = np.concatenate([[1], tgt]).astype(np.int64)
                    tgt_c = make_const(new_tgt, "opt_rsh")
                    y = outs[0]
                    y_b1 = self._fresh("b1")
                    new_nodes.append(helper.make_node("Reshape", [promoted[ins[0]], tgt_c], [y_b1], name=node.name, **get_attr_dict(node)))
                    defined_tensors.add(y_b1)
                    promoted[y] = y_b1
                    if y in shapes:
                        shapes[y_b1] = [1] + list(shapes[y])
                    continue

            # 14. Reduce*
            if op in REDUCE_OPS and ins and ins[0] in promoted:
                attrs = get_attr_dict(node)
                if op == "ReduceSum":
                    if len(ins) >= 2 and ins[1] in const_arrays and const_arrays[ins[1]].size > 0:
                        axes_arr = const_arrays[ins[1]].reshape(-1)
                        new_axes = np.array([int(a) + 1 if int(a) >= 0 else int(a) for a in axes_arr], dtype=np.int64)
                        ax_c = make_const(new_axes, "opt_red_ax")
                        y = outs[0]
                        y_b1 = self._fresh("b1")
                        new_nodes.append(helper.make_node("ReduceSum", [promoted[ins[0]], ax_c], [y_b1], name=node.name, **attrs))
                        defined_tensors.add(y_b1)
                        promoted[y] = y_b1
                        if y in shapes:
                            shapes[y_b1] = [1] + list(shapes[y])
                        continue
                else:
                    axes = attrs.get("axes")
                    if axes is not None and len(axes) > 0:
                        attrs["axes"] = [int(a) + 1 if int(a) >= 0 else int(a) for a in axes]
                        y = outs[0]
                        y_b1 = self._fresh("b1")
                        new_nodes.append(helper.make_node(op, [promoted[ins[0]]], [y_b1], name=node.name, **attrs))
                        defined_tensors.add(y_b1)
                        promoted[y] = y_b1
                        if y in shapes:
                            shapes[y_b1] = [1] + list(shapes[y])
                        continue

            # 15. MatMul (batched matmul supports leading batch=1)
            if op == "MatMul" and len(ins) == 2:
                a, b = ins[0], ins[1]
                a_p, b_p = a in promoted, b in promoted
                sa, sb = shapes.get(a), shapes.get(b)
                if (a_p or b_p) and sa is not None and sb is not None and len(sa) >= 2 and len(sb) >= 2:
                    can_lift = (a_p and b_p) or (a_p and len(sb) == 2) or (b_p and len(sa) == 2)
                    if can_lift:
                        na = promoted[a] if a_p else ensure_unpromoted(a)
                        nb = promoted[b] if b_p else ensure_unpromoted(b)
                        y = outs[0]
                        y_b1 = self._fresh("b1")
                        new_nodes.append(helper.make_node("MatMul", [na, nb], [y_b1], name=node.name))
                        defined_tensors.add(y_b1)
                        promoted[y] = y_b1
                        if y in shapes:
                            shapes[y_b1] = [1] + list(shapes[y])
                        continue

            # Fallback: emit original node with resolved/unpromoted inputs
            new_ins = [ensure_unpromoted(t) for t in ins]
            new_node = helper.make_node(op, new_ins, outs, name=node.name, **get_attr_dict(node))
            new_nodes.append(new_node)
            for o in outs:
                if o:
                    defined_tensors.add(o)

        # Wire graph outputs
        for vi in self.graph_outputs:
            out_name = vi.name
            if out_name in repl:
                src = resolve_repl(out_name)
                can_rename = (
                    src not in graph_input_names
                    and src not in init_names
                    and src not in graph_output_names
                    and out_name not in defined_tensors
                )
                if can_rename:
                    for n in new_nodes:
                        for i, x in enumerate(n.input):
                            if x == src:
                                n.input[i] = out_name
                        for i, x in enumerate(n.output):
                            if x == src:
                                n.output[i] = out_name
                    for k, v in list(repl.items()):
                        if v == src:
                            repl[k] = out_name
                    defined_tensors.discard(src)
                    defined_tensors.add(out_name)
                else:
                    new_nodes.append(
                        helper.make_node("Identity", [src], [out_name], name=self._fresh("opt_out"))
                    )
                    defined_tensors.add(out_name)
            elif out_name not in defined_tensors:
                ensure_unpromoted(out_name)

        # Dead-node & dead-initializer elimination (backward from graph outputs)
        producer: Dict[str, int] = {}
        for idx, n in enumerate(new_nodes):
            for o in n.output:
                if o:
                    producer[o] = idx

        alive_nodes = set()
        stack = list(graph_output_names)
        visited_tensors = set(stack)
        while stack:
            t = stack.pop()
            if t in producer:
                ni = producer[t]
                if ni not in alive_nodes:
                    alive_nodes.add(ni)
                    for inp in new_nodes[ni].input:
                        if inp and inp not in visited_tensors:
                            visited_tensors.add(inp)
                            stack.append(inp)

        self.nodes = [n for idx, n in enumerate(new_nodes) if idx in alive_nodes]
        used_tensors = set(graph_output_names)
        for n in self.nodes:
            for inp in n.input:
                if inp:
                    used_tensors.add(inp)
        self.initializers = [init for init in self.initializers if init.name in used_tensors]

    def _dispatch(self, l: ParamLayer) -> None:
        lt = l.ltype
        if lt == "Input":
            self._op_input(l)
        elif lt == "Split":
            src = self._resolve(l.bottoms[0])
            for t in l.tops:
                self.alias[t] = src
        elif lt == "MemoryData":
            self._op_memory_data(l)
        elif lt in ("Convolution", "ConvolutionDepthWise"):
            self._op_conv(l, depthwise=(lt == "ConvolutionDepthWise"))
        elif lt in ("Deconvolution", "DeconvolutionDepthWise"):
            self._op_deconv(l, depthwise=(lt == "DeconvolutionDepthWise"))
        elif lt == "InnerProduct":
            self._op_inner_product(l)
        elif lt == "Gemm":
            self._op_gemm(l)
        elif lt == "MatMul":
            self._op_matmul(l)
        elif lt == "Pooling":
            self._op_pooling(l)
        elif lt == "ReLU":
            self._op_relu(l)
        elif lt == "Clip":
            self._op_clip(l)
        elif lt == "Sigmoid":
            self._op_unary_simple(l, "Sigmoid")
        elif lt == "TanH":
            self._op_unary_simple(l, "Tanh")
        elif lt == "Erf":
            self._op_unary_simple(l, "Erf")
        elif lt == "Swish":
            self._op_swish(l)
        elif lt == "HardSwish":
            self._op_hardswish(l)
        elif lt == "HardSigmoid":
            self._op_hardsigmoid(l)
        elif lt == "ELU":
            self._op_elu(l)
        elif lt == "GELU":
            self._op_gelu(l)
        elif lt == "PReLU":
            self._op_prelu(l)
        elif lt == "UnaryOp":
            self._op_unary(l)
        elif lt == "BinaryOp":
            self._op_binary(l)
        elif lt == "Eltwise":
            self._op_eltwise(l)
        elif lt == "Reshape":
            self._op_reshape(l)
        elif lt == "Permute":
            self._op_permute(l)
        elif lt == "Flatten":
            self._op_flatten(l)
        elif lt == "ExpandDims":
            self._op_expand_dims(l)
        elif lt == "Squeeze":
            self._op_squeeze(l)
        elif lt == "Concat":
            self._op_concat(l)
        elif lt == "Slice":
            self._op_slice_split(l)
        elif lt == "Crop":
            self._op_crop(l)
        elif lt == "Softmax":
            self._op_softmax(l)
        elif lt == "LayerNorm":
            self._op_layernorm(l)
        elif lt == "BatchNorm":
            self._op_batchnorm(l)
        elif lt == "GroupNorm":
            self._op_groupnorm(l)
        elif lt == "InstanceNorm":
            self._op_instancenorm(l)
        elif lt == "Scale":
            self._op_scale(l)
        elif lt == "SDPA":
            self._op_sdpa(l)
        elif lt == "Reorg":
            self._op_reorg(l)
        elif lt == "PixelShuffle":
            self._op_pixelshuffle(l)
        elif lt == "Interp":
            self._op_interp(l)
        elif lt == "Padding":
            self._op_padding(l)
        elif lt == "Reduction":
            self._op_reduction(l)
        elif lt == "ShuffleChannel":
            self._op_shuffle_channel(l)
        elif lt == "Tile":
            self._op_tile(l)
        elif lt == "Cast":
            # All internal tensors are FP32
            self.alias[l.tops[0]] = self._resolve(l.bottoms[0])
        elif lt == "Noop" or lt == "Dropout":
            self.alias[l.tops[0]] = self._resolve(l.bottoms[0])
        else:
            raise NotImplementedError(f"Unsupported NCNN layer: {lt} ({l.name})")

    # ------------------------------------------------------------------
    # Input & MemoryData
    # ------------------------------------------------------------------
    def _op_input(self, l: ParamLayer) -> None:
        blob = l.tops[0]
        if blob in self.input_shapes_override:
            ext_shape = list(self.input_shapes_override[blob])
            # Strip leading batch=1 for internal NCNN representation
            if len(ext_shape) >= 2 and ext_shape[0] == 1:
                ncnn_shape = ext_shape[1:]
                has_batch = True
            else:
                ncnn_shape = ext_shape
                has_batch = False
        else:
            w = l.get_int(0, 0)
            h = l.get_int(1, 0)
            d = l.get_int(11, 0)
            c = l.get_int(2, 0)
            if c > 0 and d > 0 and h > 0 and w > 0:
                ncnn_shape = [c, d, h, w]
            elif c > 0 and h > 0 and w > 0:
                ncnn_shape = [c, h, w]
            elif h > 0 and w > 0:
                ncnn_shape = [h, w]
            elif w > 0:
                ncnn_shape = [w]
            else:
                raise ValueError(f"Input '{blob}' has no shape in .param; pass --input-shape {blob}:...")
            has_batch = self.add_batch
            ext_shape = ([1] + ncnn_shape) if has_batch else list(ncnn_shape)

        self.graph_inputs.append(helper.make_tensor_value_info(blob, TensorProto.FLOAT, ext_shape))
        if has_batch:
            internal = self._fresh(f"in_{blob}")
            ax = self._const(np.array([0], dtype=np.int64), "in_ax0")
            self._emit("Squeeze", [blob, ax], [internal], name=f"_in_sq_{blob}")
            self.alias[blob] = internal
            self.shapes[internal] = list(ncnn_shape)
        else:
            self.shapes[blob] = list(ncnn_shape)

    def _op_memory_data(self, l: ParamLayer) -> None:
        w = l.get_int(0, 0)
        h = l.get_int(1, 0)
        d = l.get_int(11, 0)
        c = l.get_int(2, 0)
        if c > 0 and d > 0 and h > 0 and w > 0:
            shp = [c, d, h, w]
        elif c > 0 and h > 0 and w > 0:
            shp = [c, h, w]
        elif h > 0 and w > 0:
            shp = [h, w]
        elif w > 0:
            shp = [w]
        else:
            raise ValueError(f"MemoryData {l.name} has empty shape")
        total = int(np.prod(shp))
        arr = self.bin.load(total, 1).reshape(shp)
        cname = self._const(arr, f"mem_{l.name}")
        self.alias[l.tops[0]] = cname

    # ------------------------------------------------------------------
    # Convolution / Deconvolution
    # ------------------------------------------------------------------
    def _conv_pads_attrs(self, l: ParamLayer, kh: int, kw: int, dh: int, dw: int, sh: int, sw: int) -> Dict[str, Any]:
        pad_l = l.get_int(4, 0)
        pad_t = l.get_int(14, pad_l)
        pad_r = l.get_int(15, pad_l)
        pad_b = l.get_int(16, pad_t)
        attrs: Dict[str, Any] = {
            "kernel_shape": [kh, kw],
            "strides": [sh, sw],
            "dilations": [dh, dw],
        }
        if pad_l == -233:
            attrs["auto_pad"] = "SAME_UPPER"
        elif pad_l == -234:
            attrs["auto_pad"] = "SAME_LOWER"
        else:
            attrs["pads"] = [pad_t, pad_l, pad_b, pad_r]
        return attrs

    def _op_conv(self, l: ParamLayer, depthwise: bool = False) -> None:
        num_out = l.get_int(0, 0)
        kw = l.get_int(1, 0)
        kh = l.get_int(11, kw)
        dw = l.get_int(2, 1)
        dh = l.get_int(12, dw)
        sw = l.get_int(3, 1)
        sh = l.get_int(13, sw)
        bias_term = l.get_int(5, 0)
        wsize = l.get_int(6, 0)
        group = l.get_int(7, 1) if depthwise else 1
        act_type = l.get_int(9, 0)
        act_params = l.get_array(10, is_float=True)
        pad_val = l.get_float(18, 0.0)
        dyn_w = l.get_int(19, 0)

        x = self._resolve(l.bottoms[0])
        x_shp = self.shapes[x]
        assert len(x_shp) == 3, f"Conv {l.name} expects 3D NCNN blob, got {x_shp}"
        in_c, in_h, in_w = x_shp

        if dyn_w:
            w_name = self._resolve(l.bottoms[1])
            b_name = self._resolve(l.bottoms[2]) if len(l.bottoms) >= 3 else None
        else:
            w_arr = self.bin.load(wsize, 0).reshape(num_out, in_c // group, kh, kw)
            w_name = self._const(w_arr, f"w_{l.name}")
            b_name = None
            if bias_term:
                b_arr = self.bin.load(num_out, 1)
                b_name = self._const(b_arr, f"b_{l.name}")

        x4 = self._unsqueeze0(x)
        attrs = self._conv_pads_attrs(l, kh, kw, dh, dw, sh, sw)
        attrs["group"] = group

        # Non-zero pad_value requires explicit Pad node before Conv
        if pad_val != 0.0 and "pads" in attrs and any(p > 0 for p in attrs["pads"]):
            pt, pl, pb, pr = attrs["pads"]
            pads_c = self._const(np.array([0, 0, pt, pl, 0, 0, pb, pr], dtype=np.int64), "cpad")
            pv_c = self._const(np.array(pad_val, dtype=np.float32), "cpval")
            xp = self._fresh("cpad_out")
            self._emit("Pad", [x4, pads_c, pv_c], [xp], mode="constant")
            x4 = xp
            attrs["pads"] = [0, 0, 0, 0]

        conv_ins = [x4, w_name] + ([b_name] if b_name is not None else [])
        y4 = self._fresh("conv4")
        self._emit("Conv", conv_ins, [y4], name=l.name, **attrs)

        # Compute output spatial shape
        ke_h = dh * (kh - 1) + 1
        ke_w = dw * (kw - 1) + 1
        if "auto_pad" in attrs:
            out_h = (in_h + sh - 1) // sh
            out_w = (in_w + sw - 1) // sw
        else:
            pt, pl, pb, pr = attrs["pads"]
            if pad_val != 0.0:
                pt = l.get_int(14, l.get_int(4, 0))
                pl = l.get_int(4, 0)
                pb = l.get_int(16, pt)
                pr = l.get_int(15, pl)
            out_h = (in_h + pt + pb - ke_h) // sh + 1
            out_w = (in_w + pl + pr - ke_w) // sw + 1
        self.shapes[y4] = [1, num_out, out_h, out_w]

        out_blob = l.tops[0]
        if act_type != 0:
            y3 = self._squeeze0(y4)
            self._apply_activation(y3, act_type, act_params, out_blob, l.name)
        else:
            self._squeeze0(y4, out_blob)

    def _op_deconv(self, l: ParamLayer, depthwise: bool = False) -> None:
        num_out = l.get_int(0, 0)
        kw = l.get_int(1, 0)
        kh = l.get_int(11, kw)
        dw = l.get_int(2, 1)
        dh = l.get_int(12, dw)
        sw = l.get_int(3, 1)
        sh = l.get_int(13, sw)
        pad_l = l.get_int(4, 0)
        pad_t = l.get_int(14, pad_l)
        pad_r = l.get_int(15, pad_l)
        pad_b = l.get_int(16, pad_t)
        out_pad_r = l.get_int(18, 0)
        out_pad_b = l.get_int(19, 0)
        bias_term = l.get_int(5, 0)
        wsize = l.get_int(6, 0)
        group = l.get_int(7, 1) if depthwise else 1
        act_type = l.get_int(9, 0)
        act_params = l.get_array(10, is_float=True)

        x = self._resolve(l.bottoms[0])
        in_c, in_h, in_w = self.shapes[x]

        # NCNN Deconv weight layout: [group, out_c/g, in_c/g, kh, kw] -> ONNX [in_c, out_c/g, kh, kw]
        w_raw = self.bin.load(wsize, 0).reshape(group, num_out // group, in_c // group, kh, kw)
        w_onnx = np.transpose(w_raw, (0, 2, 1, 3, 4)).reshape(in_c, num_out // group, kh, kw)
        w_name = self._const(w_onnx, f"dw_{l.name}")
        b_name = None
        if bias_term:
            b_name = self._const(self.bin.load(num_out, 1), f"db_{l.name}")

        x4 = self._unsqueeze0(x)
        attrs: Dict[str, Any] = {
            "kernel_shape": [kh, kw],
            "strides": [sh, sw],
            "dilations": [dh, dw],
            "pads": [pad_t, pad_l, pad_b, pad_r],
            "output_padding": [out_pad_b, out_pad_r],
            "group": group,
        }
        ins = [x4, w_name] + ([b_name] if b_name is not None else [])
        y4 = self._fresh("deconv4")
        self._emit("ConvTranspose", ins, [y4], name=l.name, **attrs)

        ke_h = dh * (kh - 1) + 1
        ke_w = dw * (kw - 1) + 1
        out_h = (in_h - 1) * sh + ke_h - pad_t - pad_b + out_pad_b
        out_w = (in_w - 1) * sw + ke_w - pad_l - pad_r + out_pad_r
        self.shapes[y4] = [1, num_out, out_h, out_w]

        out_blob = l.tops[0]
        if act_type != 0:
            y3 = self._squeeze0(y4)
            self._apply_activation(y3, act_type, act_params, out_blob, l.name)
        else:
            self._squeeze0(y4, out_blob)

    # ------------------------------------------------------------------
    # InnerProduct / Gemm / MatMul
    # ------------------------------------------------------------------
    def _op_inner_product(self, l: ParamLayer) -> None:
        num_out = l.get_int(0, 0)
        bias_term = l.get_int(1, 0)
        wsize = l.get_int(2, 0)
        act_type = l.get_int(9, 0)
        act_params = l.get_array(10, is_float=True)

        in_feat = wsize // num_out
        w_arr = self.bin.load(wsize, 0).reshape(num_out, in_feat)
        w_name = self._const(w_arr, f"ip_w_{l.name}")
        b_name = self._const(self.bin.load(num_out, 1), f"ip_b_{l.name}") if bias_term else None

        x = self._resolve(l.bottoms[0])
        x_shp = self.shapes[x]
        # NCNN InnerProduct flattens input to [1, in_feat] and outputs 1D [num_out]
        if len(x_shp) != 2 or x_shp[1] != in_feat:
            s2 = self._const(np.array([1, in_feat], dtype=np.int64), "ip_s2")
            x2 = self._fresh("ip_x2")
            self._emit("Reshape", [x, s2], [x2])
            self.shapes[x2] = [1, in_feat]
            out_batch = 1
        else:
            x2 = x
            out_batch = x_shp[0]

        y2 = self._fresh("ip_y2")
        ins = [x2, w_name] + ([b_name] if b_name is not None else [])
        self._emit("Gemm", ins, [y2], name=l.name, transB=1)
        self.shapes[y2] = [out_batch, num_out]

        out_blob = l.tops[0]
        y_pre = self._squeeze0(y2) if out_batch == 1 else y2

        if act_type != 0:
            self._apply_activation(y_pre, act_type, act_params, out_blob, l.name)
        else:
            if y_pre != out_blob:
                self.alias[out_blob] = y_pre

    def _op_gemm(self, l: ParamLayer) -> None:
        alpha = l.get_float(0, 1.0)
        beta = l.get_float(1, 1.0)
        transA = l.get_int(2, 0)
        transB = l.get_int(3, 0)
        constA = l.get_int(4, 0)
        constB = l.get_int(5, 0)
        constC = l.get_int(6, 0)
        constM = l.get_int(7, 0)
        constN = l.get_int(8, 0)
        constK = l.get_int(9, 0)
        bcastC = l.get_int(10, 0)

        idx = 0
        if constA:
            shp_a = (constK, constM) if transA else (constM, constK)
            a_name = self._const(self.bin.load(constM * constK, 0).reshape(shp_a), f"ga_{l.name}")
        else:
            a_name = self._resolve(l.bottoms[idx])
            idx += 1

        if constB:
            shp_b = (constN, constK) if transB else (constK, constN)
            b_name = self._const(self.bin.load(constK * constN, 0).reshape(shp_b), f"gb_{l.name}")
        else:
            b_name = self._resolve(l.bottoms[idx])
            idx += 1

        c_name = None
        if constC:
            if bcastC == 0:
                c_arr = self.bin.load(1, 0).reshape(())
            elif bcastC == 1:
                c_arr = self.bin.load(constM, 0).reshape(constM, 1)
            elif bcastC == 2:
                c_arr = self.bin.load(1, 0).reshape(())
            elif bcastC == 3:
                c_arr = self.bin.load(constM * constN, 0).reshape(constM, constN)
            elif bcastC == 4:
                c_arr = self.bin.load(constN, 0).reshape(1, constN)
            else:
                raise NotImplementedError(f"Gemm constant_broadcast_type_C={bcastC}")
            c_name = self._const(c_arr, f"gc_{l.name}")
        elif idx < len(l.bottoms):
            c_name = self._resolve(l.bottoms[idx])

        a_shp = self.shapes[a_name]
        b_shp = self.shapes[b_name]
        m = a_shp[1] if transA else a_shp[0]
        n = b_shp[0] if transB else b_shp[1]

        out_blob = l.tops[0]
        ins = [a_name, b_name] + ([c_name] if c_name is not None else [])
        self._emit("Gemm", ins, [out_blob], name=l.name, alpha=alpha, beta=beta, transA=transA, transB=transB)
        self.shapes[out_blob] = [m, n]

    def _op_matmul(self, l: ParamLayer) -> None:
        transB = l.get_int(0, 0)
        a = self._resolve(l.bottoms[0])
        b = self._resolve(l.bottoms[1])
        a_shp = self.shapes[a]
        b_shp = self.shapes[b]
        if transB:
            perm = list(range(len(b_shp)))
            perm[-2], perm[-1] = perm[-1], perm[-2]
            bt = self._fresh("mm_bt")
            self._emit("Transpose", [b], [bt], perm=perm)
            b_shp = [b_shp[i] for i in perm]
            self.shapes[bt] = b_shp
            b = bt
        out_blob = l.tops[0]
        self._emit("MatMul", [a, b], [out_blob], name=l.name)
        if len(a_shp) == 1 and len(b_shp) == 1:
            self.shapes[out_blob] = []
        elif len(a_shp) == 1:
            self.shapes[out_blob] = b_shp[:-2] + [b_shp[-1]]
        elif len(b_shp) == 1:
            self.shapes[out_blob] = a_shp[:-1]
        else:
            batch = self._broadcast_shape(a_shp[:-2], b_shp[:-2])
            self.shapes[out_blob] = batch + [a_shp[-2], b_shp[-1]]

    # ------------------------------------------------------------------
    # Pooling
    # ------------------------------------------------------------------
    def _op_pooling(self, l: ParamLayer) -> None:
        ptype = l.get_int(0, 0)  # 0=MAX, 1=AVE
        kw = l.get_int(1, 0)
        kh = l.get_int(11, kw)
        sw = l.get_int(2, 1)
        sh = l.get_int(12, sw)
        pad_l = l.get_int(3, 0)
        pad_t = l.get_int(13, pad_l)
        pad_r = l.get_int(14, pad_l)
        pad_b = l.get_int(15, pad_t)
        global_pool = l.get_int(4, 0)
        pad_mode = l.get_int(5, 0)  # 0=FULL(ceil), 1=VALID(floor), 2=SAME_UPPER, 3=SAME_LOWER
        count_inc = l.get_int(6, 0)
        adaptive = l.get_int(7, 0)
        out_w_a = l.get_int(8, 0)
        out_h_a = l.get_int(18, out_w_a)

        x = self._resolve(l.bottoms[0])
        in_c, in_h, in_w = self.shapes[x]
        x4 = self._unsqueeze0(x)
        y4 = self._fresh("pool4")
        out_blob = l.tops[0]

        if global_pool or (adaptive and out_h_a == 1 and out_w_a == 1):
            op = "GlobalMaxPool" if ptype == 0 else "GlobalAveragePool"
            self._emit(op, [x4], [y4], name=l.name)
            self.shapes[y4] = [1, in_c, 1, 1]
            self._squeeze0(y4, out_blob)
            return

        if adaptive:
            # Adaptive pooling with out_h_a / out_w_a > 1 when divisible
            if in_h % out_h_a == 0 and in_w % out_w_a == 0:
                kh = sh = in_h // out_h_a
                kw = sw = in_w // out_w_a
                pad_t = pad_l = pad_b = pad_r = 0
                pad_mode = 1
            else:
                raise NotImplementedError(f"Non-divisible adaptive Pooling {l.name}: {in_h}x{in_w} -> {out_h_a}x{out_w_a}")

        if pad_mode == 1:
            # NCNN VALID pooling clamps kernel to available padded extent when
            # input + pad < kernel, producing a 1x1 output instead of 0x0.
            eff_h = in_h + pad_t + pad_b
            eff_w = in_w + pad_l + pad_r
            if eff_h < kh:
                kh = max(1, eff_h)
            if eff_w < kw:
                kw = max(1, eff_w)

        op = "MaxPool" if ptype == 0 else "AveragePool"
        attrs: Dict[str, Any] = {"kernel_shape": [kh, kw], "strides": [sh, sw]}
        if ptype == 1:
            # When AveragePool itself has zero pads, count_include_pad=1 is mathematically
            # identical and prevents ORT from mis-fusing a preceding explicit Pad(constant, 0)
            # into AveragePool(count_include_pad=0).
            has_zero_pads = pad_mode not in (2, 3) and (pad_t == 0 and pad_l == 0 and pad_b == 0 and pad_r == 0)
            attrs["count_include_pad"] = 1 if (count_inc or has_zero_pads) else 0

        if pad_mode == 2:
            attrs["auto_pad"] = "SAME_UPPER"
            out_h = (in_h + sh - 1) // sh
            out_w = (in_w + sw - 1) // sw
        elif pad_mode == 3:
            attrs["auto_pad"] = "SAME_LOWER"
            out_h = (in_h + sh - 1) // sh
            out_w = (in_w + sw - 1) // sw
        else:
            attrs["pads"] = [pad_t, pad_l, pad_b, pad_r]
            if pad_mode == 0:
                attrs["ceil_mode"] = 1
                out_h = math.ceil((in_h + pad_t + pad_b - kh) / sh) + 1
                out_w = math.ceil((in_w + pad_l + pad_r - kw) / sw) + 1
                # NCNN FULL mode clamps tail pad if (out_h - 1) * sh >= in_h + pad_t
                if (out_h - 1) * sh >= in_h + pad_t + pad_b:
                    out_h -= 1
                if (out_w - 1) * sw >= in_w + pad_l + pad_r:
                    out_w -= 1
            else:
                out_h = (in_h + pad_t + pad_b - kh) // sh + 1
                out_w = (in_w + pad_l + pad_r - kw) // sw + 1

        self._emit(op, [x4], [y4], name=l.name, **attrs)
        self.shapes[y4] = [1, in_c, out_h, out_w]
        self._squeeze0(y4, out_blob)

    # ------------------------------------------------------------------
    # Activations & Unary / Binary / Eltwise
    # ------------------------------------------------------------------
    def _op_unary_simple(self, l: ParamLayer, onnx_op: str) -> None:
        x = self._resolve(l.bottoms[0])
        out = l.tops[0]
        self._emit(onnx_op, [x], [out], name=l.name)
        self.shapes[out] = list(self.shapes[x])

    def _op_relu(self, l: ParamLayer) -> None:
        slope = l.get_float(0, 0.0)
        x = self._resolve(l.bottoms[0])
        out = l.tops[0]
        if slope == 0.0:
            self._emit("Relu", [x], [out], name=l.name)
        else:
            self._emit("LeakyRelu", [x], [out], name=l.name, alpha=slope)
        self.shapes[out] = list(self.shapes[x])

    def _op_clip(self, l: ParamLayer) -> None:
        lo = l.get_float(0, -3.40282347e38)
        hi = l.get_float(1, 3.40282347e38)
        x = self._resolve(l.bottoms[0])
        out = l.tops[0]
        lo_c = self._const(np.array(lo, dtype=np.float32), "clip_lo")
        hi_c = self._const(np.array(hi, dtype=np.float32), "clip_hi")
        self._emit("Clip", [x, lo_c, hi_c], [out], name=l.name)
        self.shapes[out] = list(self.shapes[x])

    def _op_swish(self, l: ParamLayer) -> None:
        x = self._resolve(l.bottoms[0])
        out = l.tops[0]
        s = self._fresh("swish_s")
        self._emit("Sigmoid", [x], [s])
        self._emit("Mul", [x, s], [out], name=l.name)
        self.shapes[out] = list(self.shapes[x])

    def _op_hardsigmoid(self, l: ParamLayer) -> None:
        alpha = l.get_float(0, 0.2)
        beta = l.get_float(1, 0.5)
        x = self._resolve(l.bottoms[0])
        out = l.tops[0]
        self._emit("HardSigmoid", [x], [out], name=l.name, alpha=alpha, beta=beta)
        self.shapes[out] = list(self.shapes[x])

    def _op_hardswish(self, l: ParamLayer) -> None:
        alpha = l.get_float(0, 0.2)
        beta = l.get_float(1, 0.5)
        x = self._resolve(l.bottoms[0])
        out = l.tops[0]
        hs = self._fresh("hswish_s")
        self._emit("HardSigmoid", [x], [hs], alpha=alpha, beta=beta)
        self._emit("Mul", [x, hs], [out], name=l.name)
        self.shapes[out] = list(self.shapes[x])

    def _op_elu(self, l: ParamLayer) -> None:
        alpha = l.get_float(0, 1.0)
        x = self._resolve(l.bottoms[0])
        out = l.tops[0]
        self._emit("Elu", [x], [out], name=l.name, alpha=alpha)
        self.shapes[out] = list(self.shapes[x])

    def _op_gelu(self, l: ParamLayer) -> None:
        fast = l.get_int(0, 0)
        x = self._resolve(l.bottoms[0])
        out = l.tops[0]
        if fast:
            # 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
            c05 = self._const(np.array(0.5, dtype=np.float32), "g05")
            c1 = self._const(np.array(1.0, dtype=np.float32), "g1")
            c3 = self._const(np.array(3.0, dtype=np.float32), "g3")
            ca = self._const(np.array(0.044715, dtype=np.float32), "ga")
            cs = self._const(np.array(math.sqrt(2.0 / math.pi), dtype=np.float32), "gs")
            x3, t1, t2, t3, t4, t5, t6 = [self._fresh("gt") for _ in range(7)]
            self._emit("Pow", [x, c3], [x3])
            self._emit("Mul", [x3, ca], [t1])
            self._emit("Add", [x, t1], [t2])
            self._emit("Mul", [t2, cs], [t3])
            self._emit("Tanh", [t3], [t4])
            self._emit("Add", [t4, c1], [t5])
            self._emit("Mul", [x, c05], [t6])
            self._emit("Mul", [t6, t5], [out], name=l.name)
        else:
            # (x * (erf(x / sqrt(2)) + 1)) * 0.5 — matches PyTorch ONNX export so MNNConvert fuses to GPU GELU
            c05 = self._const(np.array(0.5, dtype=np.float32), "g05")
            c1 = self._const(np.array(1.0, dtype=np.float32), "g1")
            csq2 = self._const(np.array(math.sqrt(2.0), dtype=np.float32), "gsq2")
            t1, t2, t3, t4 = [self._fresh("ge") for _ in range(4)]
            self._emit("Div", [x, csq2], [t1])
            self._emit("Erf", [t1], [t2])
            self._emit("Add", [t2, c1], [t3])
            self._emit("Mul", [x, t3], [t4])
            self._emit("Mul", [t4, c05], [out], name=l.name)
        self.shapes[out] = list(self.shapes[x])

    def _op_prelu(self, l: ParamLayer) -> None:
        num_slope = l.get_int(0, 1)
        slope = self.bin.load(num_slope, 1)
        x = self._resolve(l.bottoms[0])
        x_shp = self.shapes[x]
        if num_slope == 1:
            s_arr = slope.reshape(1)
        elif len(x_shp) == 3 and num_slope == x_shp[0]:
            s_arr = slope.reshape(num_slope, 1, 1)
        elif len(x_shp) == 2 and num_slope == x_shp[0]:
            s_arr = slope.reshape(num_slope, 1)
        else:
            s_arr = slope
        s_name = self._const(s_arr, f"prelu_{l.name}")
        out = l.tops[0]
        self._emit("PRelu", [x, s_name], [out], name=l.name)
        self.shapes[out] = list(x_shp)

    def _op_unary(self, l: ParamLayer) -> None:
        op_type = l.get_int(0, 0)
        x = self._resolve(l.bottoms[0])
        out = l.tops[0]
        simple = {
            0: "Abs", 1: "Neg", 2: "Floor", 3: "Ceil", 5: "Sqrt",
            7: "Exp", 8: "Log", 9: "Sin", 10: "Cos", 11: "Tan",
            12: "Asin", 13: "Acos", 14: "Atan", 15: "Reciprocal", 16: "Tanh",
            18: "Round",
        }
        if op_type in simple:
            self._emit(simple[op_type], [x], [out], name=l.name)
        elif op_type == 4:  # Square
            self._emit("Mul", [x, x], [out], name=l.name)
        elif op_type == 6:  # Rsqrt
            sq = self._fresh("rsqrt_sq")
            self._emit("Sqrt", [x], [sq])
            self._emit("Reciprocal", [sq], [out], name=l.name)
        elif op_type == 17:  # Log10
            lg = self._fresh("log10_ln")
            c = self._const(np.array(math.log(10.0), dtype=np.float32), "ln10")
            self._emit("Log", [x], [lg])
            self._emit("Div", [lg, c], [out], name=l.name)
        else:
            raise NotImplementedError(f"Unsupported NCNN UnaryOp op_type={op_type} ({l.name})")
        self.shapes[out] = list(self.shapes[x])

    def _broadcast_shape(self, a: List[int], b: List[int]) -> List[int]:
        ra, rb = len(a), len(b)
        r = max(ra, rb)
        pa = [1] * (r - ra) + list(a)
        pb = [1] * (r - rb) + list(b)
        return [max(x, y) for x, y in zip(pa, pb)]

    def _align_ncnn_binary(self, a: str, b: str) -> Tuple[str, str, List[int]]:
        """Handle NCNN's outer-axis 1D broadcast: [c,h,w] op [c] and [h,w] op [h]."""
        sa, sb = self.shapes[a], self.shapes[b]
        if len(sa) == 3 and len(sb) == 1 and sb[0] == sa[0] and sb[0] != 1 and sb[0] != sa[2]:
            shp = self._const(np.array([sb[0], 1, 1], dtype=np.int64), "bcast_c11")
            b2 = self._fresh("b_c11")
            self._emit("Reshape", [b, shp], [b2])
            self.shapes[b2] = [sb[0], 1, 1]
            return a, b2, list(sa)
        if len(sb) == 3 and len(sa) == 1 and sa[0] == sb[0] and sa[0] != 1 and sa[0] != sb[2]:
            shp = self._const(np.array([sa[0], 1, 1], dtype=np.int64), "bcast_c11")
            a2 = self._fresh("a_c11")
            self._emit("Reshape", [a, shp], [a2])
            self.shapes[a2] = [sa[0], 1, 1]
            return a2, b, list(sb)
        if len(sa) == 2 and len(sb) == 1 and sb[0] == sa[0] and sb[0] != 1:
            shp = self._const(np.array([sb[0], 1], dtype=np.int64), "bcast_h1")
            b2 = self._fresh("b_h1")
            self._emit("Reshape", [b, shp], [b2])
            self.shapes[b2] = [sb[0], 1]
            return a, b2, list(sa)
        if len(sb) == 2 and len(sa) == 1 and sa[0] == sb[0] and sa[0] != 1:
            shp = self._const(np.array([sa[0], 1], dtype=np.int64), "bcast_h1")
            a2 = self._fresh("a_h1")
            self._emit("Reshape", [a, shp], [a2])
            self.shapes[a2] = [sa[0], 1]
            return a2, b, list(sb)
        return a, b, self._broadcast_shape(sa, sb)

    def _op_binary(self, l: ParamLayer) -> None:
        op_type = l.get_int(0, 0)
        with_scalar = l.get_int(1, 0)
        b_scalar = l.get_float(2, 0.0)

        a = self._resolve(l.bottoms[0])
        if with_scalar or len(l.bottoms) == 1:
            b = self._const(np.array(b_scalar, dtype=np.float32), "bin_b")
        else:
            b = self._resolve(l.bottoms[1])

        a, b, out_shp = self._align_ncnn_binary(a, b)
        out = l.tops[0]

        op_map = {
            0: ("Add", False),
            1: ("Sub", False),
            2: ("Mul", False),
            3: ("Div", False),
            4: ("Max", False),
            5: ("Min", False),
            6: ("Pow", False),
            7: ("Sub", True),
            8: ("Div", True),
            9: ("Pow", True),
        }
        if op_type in op_map:
            onnx_op, rev = op_map[op_type]
            ins = [b, a] if rev else [a, b]
            self._emit(onnx_op, ins, [out], name=l.name)
        elif op_type in (12, 13):  # FloorDiv / RFloorDiv
            ins = [b, a] if op_type == 13 else [a, b]
            d = self._fresh("fdiv")
            self._emit("Div", ins, [d])
            self._emit("Floor", [d], [out], name=l.name)
        else:
            raise NotImplementedError(f"Unsupported NCNN BinaryOp op_type={op_type} ({l.name})")
        self.shapes[out] = out_shp

    def _op_eltwise(self, l: ParamLayer) -> None:
        op_type = l.get_int(0, 0)  # 0=PROD, 1=SUM, 2=MAX
        coeffs = l.get_array(1, is_float=True)
        ins = [self._resolve(b) for b in l.bottoms]
        if op_type == 1 and coeffs:
            scaled = []
            for i, x in enumerate(ins):
                c = coeffs[i] if i < len(coeffs) else 1.0
                if c != 1.0:
                    cc = self._const(np.array(c, dtype=np.float32), "ew_c")
                    y = self._fresh("ew_s")
                    self._emit("Mul", [x, cc], [y])
                    self.shapes[y] = list(self.shapes[x])
                    scaled.append(y)
                else:
                    scaled.append(x)
            ins = scaled
        onnx_op = {0: "Mul", 1: "Add", 2: "Max"}[op_type]
        cur = ins[0]
        for i, nxt in enumerate(ins[1:]):
            dst = l.tops[0] if i == len(ins) - 2 else self._fresh("ew")
            self._emit(onnx_op, [cur, nxt], [dst], name=l.name if dst == l.tops[0] else "")
            self.shapes[dst] = self._broadcast_shape(self.shapes[cur], self.shapes[nxt])
            cur = dst

    # ------------------------------------------------------------------
    # Shape / Layout ops
    # ------------------------------------------------------------------
    def _op_reshape(self, l: ParamLayer) -> None:
        w = l.get_int(0, -233)
        h = l.get_int(1, -233)
        d = l.get_int(11, -233)
        c = l.get_int(2, -233)
        # NCNN orders dims as [c, d, h, w] omitting any -233
        target: List[int] = []
        if c != -233:
            target.append(c)
        if d != -233:
            target.append(d)
        if h != -233:
            target.append(h)
        if w != -233:
            target.append(w)

        x = self._resolve(l.bottoms[0])
        x_shp = self.shapes[x]
        total = int(np.prod(x_shp))

        # Resolve NCNN's 0 (keep dim? in NCNN 0 means copy input dim if matching, else -1) and -1
        resolved: List[int] = []
        neg_idx = -1
        known_prod = 1
        for i, v in enumerate(target):
            if v == -1:
                neg_idx = i
                resolved.append(-1)
            elif v == 0:
                # In NCNN Reshape, 0 means copy corresponding dim from input (counting from front)
                val = x_shp[i] if i < len(x_shp) else 1
                resolved.append(val)
                known_prod *= val
            else:
                resolved.append(v)
                known_prod *= v
        if neg_idx >= 0:
            resolved[neg_idx] = total // known_prod

        shp_c = self._const(np.array(resolved, dtype=np.int64), "rshp")
        out = l.tops[0]
        self._emit("Reshape", [x, shp_c], [out], name=l.name)
        self.shapes[out] = resolved

    def _op_permute(self, l: ParamLayer) -> None:
        order_type = l.get_int(0, 0)
        x = self._resolve(l.bottoms[0])
        x_shp = self.shapes[x]
        r = len(x_shp)
        if r == 2:
            perm = list(_PERM2_TABLE[order_type])
        elif r == 3:
            perm = list(_PERM3_TABLE[order_type])
        elif r == 4:
            perm = list(_PERM4_TABLE[order_type])
        else:
            raise NotImplementedError(f"Permute on rank {r} ({l.name})")
        out = l.tops[0]
        self._emit("Transpose", [x], [out], name=l.name, perm=perm)
        self.shapes[out] = [x_shp[i] for i in perm]

    def _op_flatten(self, l: ParamLayer) -> None:
        x = self._resolve(l.bottoms[0])
        total = int(np.prod(self.shapes[x]))
        shp_c = self._const(np.array([total], dtype=np.int64), "flat")
        out = l.tops[0]
        self._emit("Reshape", [x, shp_c], [out], name=l.name)
        self.shapes[out] = [total]

    def _op_expand_dims(self, l: ParamLayer) -> None:
        axes = l.get_array(3, is_float=False)
        if axes is None:
            axes = []
            if l.get_int(0, 0): axes.append(2)
            if l.get_int(1, 0): axes.append(1)
            if l.get_int(2, 0): axes.append(0)
        x = self._resolve(l.bottoms[0])
        x_shp = self.shapes[x]
        out_rank = len(x_shp) + len(axes)
        norm_axes = sorted(a if a >= 0 else out_rank + a for a in axes)
        ax_c = self._const(np.array(norm_axes, dtype=np.int64), "ex_ax")
        out = l.tops[0]
        self._emit("Unsqueeze", [x, ax_c], [out], name=l.name)
        out_shp = list(x_shp)
        for a in norm_axes:
            out_shp.insert(a, 1)
        self.shapes[out] = out_shp

    def _op_squeeze(self, l: ParamLayer) -> None:
        axes = l.get_array(3, is_float=False)
        x = self._resolve(l.bottoms[0])
        x_shp = self.shapes[x]
        if axes is None:
            axes = [i for i, d in enumerate(x_shp) if d == 1]
        # NCNN Squeeze (like PyTorch) ignores axes whose dim != 1; ONNX errors on them.
        norm_axes = sorted(set(a if a >= 0 else len(x_shp) + a for a in axes))
        norm_axes = [a for a in norm_axes if 0 <= a < len(x_shp) and x_shp[a] == 1]
        out = l.tops[0]
        if not norm_axes:
            self.alias[out] = x
            return
        ax_c = self._const(np.array(norm_axes, dtype=np.int64), "sq_ax")
        self._emit("Squeeze", [x, ax_c], [out], name=l.name)
        self.shapes[out] = [d for i, d in enumerate(x_shp) if i not in norm_axes]

    def _op_concat(self, l: ParamLayer) -> None:
        axis = l.get_int(0, 0)
        ins = [self._resolve(b) for b in l.bottoms]
        # NCNN treats 4D Mat with d=1 ([C, 1, H, W]) as layout-compatible with 3D [C, H, W] in Concat.
        ranks = [len(self.shapes[t]) for t in ins]
        if 3 in ranks and any(len(self.shapes[t]) == 4 and self.shapes[t][1] == 1 for t in ins):
            norm_ins: List[str] = []
            for t in ins:
                ts = self.shapes[t]
                if len(ts) == 4 and ts[1] == 1:
                    s3 = [ts[0], ts[2], ts[3]]
                    shp_c = self._const(np.array(s3, dtype=np.int64), "cat_rsh")
                    t3 = self._fresh("cat3")
                    self._emit("Reshape", [t, shp_c], [t3])
                    self.shapes[t3] = s3
                    norm_ins.append(t3)
                else:
                    norm_ins.append(t)
            ins = norm_ins
        s0 = list(self.shapes[ins[0]])
        ax = axis if axis >= 0 else len(s0) + axis
        s0[ax] = sum(self.shapes[x][ax] for x in ins)
        out = l.tops[0]
        self._emit("Concat", ins, [out], name=l.name, axis=ax)
        self.shapes[out] = s0

    def _op_slice_split(self, l: ParamLayer) -> None:
        slices = l.get_array(0, is_float=False)
        axis = l.get_int(1, 0)
        indices = l.get_array(2, is_float=False)
        x = self._resolve(l.bottoms[0])
        x_shp = self.shapes[x]
        ax = axis if axis >= 0 else len(x_shp) + axis
        dim_len = x_shp[ax]
        if indices is not None:
            # NCNN Slice param 2 = indices (split points, like torch.tensor_split)
            pts = [max(0, min(dim_len, idx if idx >= 0 else dim_len + idx)) for idx in indices]
            splits = []
            prev = 0
            for p in pts:
                splits.append(p - prev)
                prev = p
            splits.append(dim_len - prev)
        elif slices is None:
            # Equal split across len(l.tops)
            n = len(l.tops)
            base = dim_len // n
            rem = dim_len % n
            splits = [base + (1 if i < rem else 0) for i in range(n)]
        else:
            fixed_sum = sum(v for v in slices if v != -233)
            n_neg = sum(1 for v in slices if v == -233)
            rem = dim_len - fixed_sum
            splits = []
            neg_seen = 0
            for v in slices:
                if v == -233:
                    # NCNN distributes remaining size equally across all -233 chunks
                    base = rem // n_neg
                    extra = 1 if neg_seen < (rem % n_neg) else 0
                    splits.append(base + extra)
                    neg_seen += 1
                else:
                    splits.append(v)
        sp_c = self._const(np.array(splits, dtype=np.int64), "splits")
        self._emit("Split", [x, sp_c], list(l.tops), name=l.name, axis=ax)
        for t, s in zip(l.tops, splits):
            ts = list(x_shp)
            ts[ax] = s
            self.shapes[t] = ts

    def _op_crop(self, l: ParamLayer) -> None:
        x = self._resolve(l.bottoms[0])
        x_shp = self.shapes[x]
        starts = l.get_array(9, is_float=False)
        ends = l.get_array(10, is_float=False)
        axes = l.get_array(11, is_float=False)
        out = l.tops[0]

        if starts is not None and ends is not None:
            if axes is None:
                axes = list(range(len(starts)))
            norm_axes = [a if a >= 0 else len(x_shp) + a for a in axes]
            # NCNN uses -233 or INT_MAX for "to end"
            st_l, en_l = [], []
            out_shp = list(x_shp)
            for s, e, a in zip(starts, ends, norm_axes):
                d = x_shp[a]
                ss = s if s >= 0 else d + s
                if e == -233 or e >= d:
                    ee = d
                elif e < 0:
                    ee = d + e
                else:
                    ee = e
                st_l.append(ss)
                en_l.append(ee)
                out_shp[a] = max(0, ee - ss)
            st_c = self._const(np.array(st_l, dtype=np.int64), "cr_st")
            en_c = self._const(np.array(en_l, dtype=np.int64), "cr_en")
            ax_c = self._const(np.array(norm_axes, dtype=np.int64), "cr_ax")
            self._emit("Slice", [x, st_c, en_c, ax_c], [out], name=l.name)
            self.shapes[out] = out_shp
        else:
            # Legacy Crop: 0=woffset, 1=hoffset, 2=coffset, 3=outw, 4=outh, 5=outc
            woff = l.get_int(0, 0)
            hoff = l.get_int(1, 0)
            coff = l.get_int(2, 0)
            outw = l.get_int(3, 0)
            outh = l.get_int(4, 0)
            outc = l.get_int(5, 0)
            if len(l.bottoms) >= 2:
                ref_shp = self.shapes[self._resolve(l.bottoms[1])]
                if len(ref_shp) == 3:
                    outc, outh, outw = ref_shp
            if len(x_shp) == 3:
                ec = (coff + outc) if outc > 0 else (x_shp[0] + outc if outc < 0 else x_shp[0])
                eh = (hoff + outh) if outh > 0 else (x_shp[1] + outh if outh < 0 else x_shp[1])
                ew = (woff + outw) if outw > 0 else (x_shp[2] + outw if outw < 0 else x_shp[2])
                st_l, en_l, ax_l = [coff, hoff, woff], [ec, eh, ew], [0, 1, 2]
            else:
                raise NotImplementedError(f"Legacy Crop on rank {len(x_shp)} ({l.name})")
            st_c = self._const(np.array(st_l, dtype=np.int64), "cr_st")
            en_c = self._const(np.array(en_l, dtype=np.int64), "cr_en")
            ax_c = self._const(np.array(ax_l, dtype=np.int64), "cr_ax")
            self._emit("Slice", [x, st_c, en_c, ax_c], [out], name=l.name)
            self.shapes[out] = [e - s for s, e in zip(st_l, en_l)]

    # ------------------------------------------------------------------
    # Softmax / Norms
    # ------------------------------------------------------------------
    def _op_softmax(self, l: ParamLayer) -> None:
        axis = l.get_int(0, 0)
        x = self._resolve(l.bottoms[0])
        x_shp = self.shapes[x]
        ax = axis if axis >= 0 else len(x_shp) + axis
        out = l.tops[0]
        self._emit("Softmax", [x], [out], name=l.name, axis=ax)
        self.shapes[out] = list(x_shp)

    def _op_layernorm(self, l: ParamLayer) -> None:
        affine_size = l.get_int(0, 0)
        eps = l.get_float(1, 0.001)
        affine = l.get_int(2, 1)
        x = self._resolve(l.bottoms[0])
        x_shp = self.shapes[x]

        # Determine how many trailing dims product equals affine_size
        prod = 1
        axis = len(x_shp) - 1
        if affine_size > 0:
            for k in range(len(x_shp) - 1, -1, -1):
                prod *= x_shp[k]
                if prod == affine_size:
                    axis = k
                    break
        norm_shp = x_shp[axis:]
        if affine:
            g = self._const(self.bin.load(affine_size, 1).reshape(norm_shp), f"ln_g_{l.name}")
            b = self._const(self.bin.load(affine_size, 1).reshape(norm_shp), f"ln_b_{l.name}")
        else:
            g = self._const(np.ones(norm_shp, dtype=np.float32), f"ln_g_{l.name}")
            b = self._const(np.zeros(norm_shp, dtype=np.float32), f"ln_b_{l.name}")

        out = l.tops[0]
        # Use negative axis so MNNConvert recognizes ONNX LayerNormalization as native MNN LayerNorm
        # and batch-1 promotion preserves it without shifting.
        neg_axis = axis - len(x_shp)
        self._emit("LayerNormalization", [x, g, b], [out], name=l.name, axis=neg_axis, epsilon=eps)
        self.shapes[out] = list(x_shp)

    def _op_batchnorm(self, l: ParamLayer) -> None:
        channels = l.get_int(0, 0)
        eps = l.get_float(1, 0.0)
        slope = self._const(self.bin.load(channels, 1), f"bn_s_{l.name}")
        mean = self._const(self.bin.load(channels, 1), f"bn_m_{l.name}")
        var = self._const(self.bin.load(channels, 1), f"bn_v_{l.name}")
        bias = self._const(self.bin.load(channels, 1), f"bn_b_{l.name}")

        x = self._resolve(l.bottoms[0])
        x4 = self._unsqueeze0(x)
        y4 = self._fresh("bn4")
        self._emit("BatchNormalization", [x4, slope, bias, mean, var], [y4], name=l.name, epsilon=eps)
        self.shapes[y4] = [1] + list(self.shapes[x])
        self._squeeze0(y4, l.tops[0])

    def _op_groupnorm(self, l: ParamLayer) -> None:
        group = l.get_int(0, 1)
        channels = l.get_int(1, 0)
        eps = l.get_float(2, 0.001)
        affine = l.get_int(3, 1)
        if affine:
            g_arr = self.bin.load(channels, 1)
            b_arr = self.bin.load(channels, 1)
        else:
            g_arr = None
            b_arr = None

        # Emit opset-17 standard Reshape([1, G, -1]) -> InstanceNormalization -> Reshape([1, C, ...])
        # so MNNConvert restores MNN LayerNorm and pnnx fuses back to NCNN GroupNorm.
        x = self._resolve(l.bottoms[0])
        x_shp = self.shapes[x]
        c = x_shp[0]
        rest = int(np.prod(x_shp[1:])) if len(x_shp) > 1 else 1
        x4 = self._unsqueeze0(x)

        shp_g = self._const(np.array([1, group, (c // group) * rest], dtype=np.int64), "gn_s1")
        xg = self._fresh("gn_xg")
        self._emit("Reshape", [x4, shp_g], [xg])
        self.shapes[xg] = [1, group, (c // group) * rest]

        in_s = self._const(np.ones((group,), dtype=np.float32), "gn_in_s")
        in_b = self._const(np.zeros((group,), dtype=np.float32), "gn_in_b")
        norm = self._fresh("gn_norm")
        self._emit("InstanceNormalization", [xg, in_s, in_b], [norm], epsilon=eps)
        self.shapes[norm] = [1, group, (c // group) * rest]

        shp_orig = self._const(np.array([1] + list(x_shp), dtype=np.int64), "gn_so")
        xr = self._fresh("gn_xr")
        self._emit("Reshape", [norm, shp_orig], [xr])
        self.shapes[xr] = [1] + list(x_shp)

        if affine and g_arr is not None and b_arr is not None:
            tail_ones = [1] * (len(x_shp) - 1)
            gc = self._const(g_arr.reshape([1, c] + tail_ones), f"gn_g_{l.name}")
            bc = self._const(b_arr.reshape([1, c] + tail_ones), f"gn_b_{l.name}")
            xm = self._fresh("gn_xm")
            self._emit("Mul", [xr, gc], [xm])
            self.shapes[xm] = [1] + list(x_shp)
            y4 = self._fresh("gn_y4")
            self._emit("Add", [xm, bc], [y4], name=l.name)
            self.shapes[y4] = [1] + list(x_shp)
        else:
            y4 = xr

        self._squeeze0(y4, l.tops[0])

    def _op_instancenorm(self, l: ParamLayer) -> None:
        channels = l.get_int(0, 0)
        eps = l.get_float(1, 0.001)
        affine = l.get_int(2, 1)
        if affine:
            g = self._const(self.bin.load(channels, 1), f"in_g_{l.name}")
            b = self._const(self.bin.load(channels, 1), f"in_b_{l.name}")
        else:
            g = self._const(np.ones((channels,), dtype=np.float32), f"in_g_{l.name}")
            b = self._const(np.zeros((channels,), dtype=np.float32), f"in_b_{l.name}")
        x = self._resolve(l.bottoms[0])
        x4 = self._unsqueeze0(x)
        y4 = self._fresh("in4")
        self._emit("InstanceNormalization", [x4, g, b], [y4], name=l.name, epsilon=eps)
        self.shapes[y4] = [1] + list(self.shapes[x])
        self._squeeze0(y4, l.tops[0])

    def _op_scale(self, l: ParamLayer) -> None:
        scale_size = l.get_int(0, 0)
        bias_term = l.get_int(1, 0)
        x = self._resolve(l.bottoms[0])
        x_shp = self.shapes[x]
        tail_ones = [1] * (len(x_shp) - 1)

        if scale_size == -233:
            s_name = self._resolve(l.bottoms[1])
            s_shp = self.shapes[s_name]
            if len(s_shp) == 1 and len(x_shp) > 1 and s_shp[0] == x_shp[0]:
                sh = self._const(np.array([s_shp[0]] + tail_ones, dtype=np.int64), "sc_sh")
                s2 = self._fresh("sc_s2")
                self._emit("Reshape", [s_name, sh], [s2])
                s_name = s2
            out = l.tops[0]
            self._emit("Mul", [x, s_name], [out], name=l.name)
            self.shapes[out] = list(x_shp)
            return

        s_arr = self.bin.load(scale_size, 1).reshape([scale_size] + tail_ones)
        s_name = self._const(s_arr, f"sc_s_{l.name}")
        out = l.tops[0]
        if bias_term:
            b_arr = self.bin.load(scale_size, 1).reshape([scale_size] + tail_ones)
            b_name = self._const(b_arr, f"sc_b_{l.name}")
            xm = self._fresh("sc_m")
            self._emit("Mul", [x, s_name], [xm])
            self._emit("Add", [xm, b_name], [out], name=l.name)
        else:
            self._emit("Mul", [x, s_name], [out], name=l.name)
        self.shapes[out] = list(x_shp)

    # ------------------------------------------------------------------
    # SDPA / Reorg / PixelShuffle / ShuffleChannel
    # ------------------------------------------------------------------
    def _op_sdpa(self, l: ParamLayer) -> None:
        attn_mask = l.get_int(5, 0)
        scale = l.get_float(6, 0.0)
        q = self._resolve(l.bottoms[0])
        k = self._resolve(l.bottoms[1])
        v = self._resolve(l.bottoms[2])
        q_shp, k_shp, v_shp = self.shapes[q], self.shapes[k], self.shapes[v]

        head_dim = q_shp[-1]
        if scale == 0.0:
            scale = 1.0 / math.sqrt(float(head_dim))

        # Support GQA if k_heads != q_heads
        if len(q_shp) == 3 and k_shp[0] != q_shp[0]:
            rep = q_shp[0] // k_shp[0]
            # Repeat along axis 0
            rep_c = self._const(np.array([rep, 1, 1], dtype=np.int64), "gqa_r")
            k2, v2 = self._fresh("gqa_k"), self._fresh("gqa_v")
            self._emit("Tile", [k, rep_c], [k2])
            self._emit("Tile", [v, rep_c], [v2])
            k, v = k2, v2

        perm = list(range(len(k_shp)))
        perm[-2], perm[-1] = perm[-1], perm[-2]
        kt = self._fresh("sdpa_kt")
        self._emit("Transpose", [k], [kt], perm=perm)

        qk = self._fresh("sdpa_qk")
        self._emit("MatMul", [q, kt], [qk])
        sc_c = self._const(np.array(scale, dtype=np.float32), "sdpa_sc")
        qks = self._fresh("sdpa_qks")
        self._emit("Mul", [qk, sc_c], [qks])

        if attn_mask and len(l.bottoms) >= 4:
            m = self._resolve(l.bottoms[3])
            qkm = self._fresh("sdpa_qkm")
            self._emit("Add", [qks, m], [qkm])
            qks = qkm

        prob = self._fresh("sdpa_sm")
        self._emit("Softmax", [qks], [prob], axis=-1)
        out = l.tops[0]
        self._emit("MatMul", [prob, v], [out], name=l.name)
        self.shapes[out] = q_shp[:-1] + [v_shp[-1]]

    def _op_reorg(self, l: ParamLayer) -> None:
        stride = l.get_int(0, 1)
        mode = l.get_int(1, 0)  # 0=CRD (PyTorch PixelUnshuffle), 1=DCR (SpaceToDepth)
        x = self._resolve(l.bottoms[0])
        in_c, in_h, in_w = self.shapes[x]
        out_c, out_h, out_w = in_c * stride * stride, in_h // stride, in_w // stride
        out = l.tops[0]
        if mode == 1:
            x4 = self._unsqueeze0(x)
            y4 = self._fresh("reorg4")
            self._emit("SpaceToDepth", [x4], [y4], name=l.name, blocksize=stride)
            self.shapes[y4] = [1, out_c, out_h, out_w]
            self._squeeze0(y4, out)
        else:
            # CRD SpaceToDepth: [c, oh, s, ow, s] -> transpose(0, 2, 4, 1, 3) -> [c*s*s, oh, ow]
            s1 = self._const(np.array([in_c, out_h, stride, out_w, stride], dtype=np.int64), "rg_s1")
            s2 = self._const(np.array([out_c, out_h, out_w], dtype=np.int64), "rg_s2")
            t1, t2 = self._fresh("rg1"), self._fresh("rg2")
            self._emit("Reshape", [x, s1], [t1])
            self._emit("Transpose", [t1], [t2], perm=[0, 2, 4, 1, 3])
            self._emit("Reshape", [t2, s2], [out], name=l.name)
            self.shapes[out] = [out_c, out_h, out_w]

    def _op_pixelshuffle(self, l: ParamLayer) -> None:
        scale = l.get_int(0, 1)
        mode = l.get_int(1, 0)  # 0=CRD, 1=DCR in NCNN PixelShuffle!
        # Wait: in NCNN PixelShuffle, mode=0 is PyTorch PixelShuffle = CRD!
        x = self._resolve(l.bottoms[0])
        in_c, in_h, in_w = self.shapes[x]
        out_c, out_h, out_w = in_c // (scale * scale), in_h * scale, in_w * scale
        x4 = self._unsqueeze0(x)
        y4 = self._fresh("ps4")
        self._emit("DepthToSpace", [x4], [y4], name=l.name, blocksize=scale, mode="CRD" if mode == 0 else "DCR")
        self.shapes[y4] = [1, out_c, out_h, out_w]
        self._squeeze0(y4, l.tops[0])

    def _op_shuffle_channel(self, l: ParamLayer) -> None:
        group = l.get_int(0, 1)
        reverse = l.get_int(1, 0)
        x = self._resolve(l.bottoms[0])
        in_c, in_h, in_w = self.shapes[x]
        g = (in_c // group) if reverse else group
        s1 = self._const(np.array([g, in_c // g, in_h, in_w], dtype=np.int64), "shc1")
        s2 = self._const(np.array([in_c, in_h, in_w], dtype=np.int64), "shc2")
        t1, t2 = self._fresh("shc_t1"), self._fresh("shc_t2")
        self._emit("Reshape", [x, s1], [t1])
        self._emit("Transpose", [t1], [t2], perm=[1, 0, 2, 3])
        out = l.tops[0]
        self._emit("Reshape", [t2, s2], [out], name=l.name)
        self.shapes[out] = [in_c, in_h, in_w]

    def _op_tile(self, l: ParamLayer) -> None:
        axis = l.get_int(0, 0)
        tiles = l.get_int(1, 1)
        repeats = l.get_array(2, is_float=False)
        x = self._resolve(l.bottoms[0])
        x_shp = self.shapes[x]
        out = l.tops[0]
        if repeats is not None and len(repeats) > 0:
            reps = list(repeats)
            if len(reps) < len(x_shp):
                reps = [1] * (len(x_shp) - len(reps)) + reps
            elif len(reps) > len(x_shp):
                # NCNN Mat(w, h, d, c) rank promotion:
                # 3D [C, H, W] -> 4D [C, 1, H, W] (insert d=1 at axis 1);
                # 1D/2D -> prepend leading 1s.
                if len(x_shp) == 3 and len(reps) == 4:
                    prom_shp = [x_shp[0], 1, x_shp[1], x_shp[2]]
                else:
                    prom_shp = [1] * (len(reps) - len(x_shp)) + list(x_shp)
                shp_c = self._const(np.array(prom_shp, dtype=np.int64), "tile_rsh")
                xp = self._fresh("tile_in")
                self._emit("Reshape", [x, shp_c], [xp])
                self.shapes[xp] = prom_shp
                x = xp
                x_shp = prom_shp
        elif tiles > 1:
            ax = axis if axis >= 0 else len(x_shp) + axis
            reps = [1] * len(x_shp)
            reps[ax] = tiles
        else:
            self.alias[out] = x
            return
        if all(r == 1 for r in reps):
            self.alias[out] = x
            return
        rep_c = self._const(np.array(reps, dtype=np.int64), "tile_r")
        self._emit("Tile", [x, rep_c], [out], name=l.name)
        self.shapes[out] = [d * r for d, r in zip(x_shp, reps)]

    # ------------------------------------------------------------------
    # Interp / Padding / Reduction
    # ------------------------------------------------------------------
    def _op_interp(self, l: ParamLayer) -> None:
        rt = l.get_int(0, 1)  # 1=nearest, 2=bilinear, 3=bicubic
        hs = l.get_float(1, 1.0)
        ws = l.get_float(2, 1.0)
        oh = l.get_int(3, 0)
        ow = l.get_int(4, 0)
        dyn_sz = l.get_int(5, 0)
        align_corner = l.get_int(6, 0)

        x = self._resolve(l.bottoms[0])
        in_c, in_h, in_w = self.shapes[x]
        if dyn_sz and len(l.bottoms) >= 2:
            ref_shp = self.shapes[self._resolve(l.bottoms[1])]
            oh, ow = ref_shp[-2], ref_shp[-1]
        elif oh == 0 or ow == 0:
            oh = int(in_h * hs)
            ow = int(in_w * ws)

        mode = {1: "nearest", 2: "linear", 3: "cubic"}.get(rt, "linear")
        if mode == "nearest":
            ctm = "asymmetric"
        elif align_corner:
            ctm = "align_corners"
        else:
            ctm = "half_pixel"

        attrs: Dict[str, Any] = {"mode": mode, "coordinate_transformation_mode": ctm}
        if mode == "nearest":
            attrs["nearest_mode"] = "floor"
        elif mode == "cubic":
            attrs["cubic_coeff_a"] = -0.75

        x4 = self._unsqueeze0(x)
        sizes_c = self._const(np.array([1, in_c, oh, ow], dtype=np.int64), "interp_sz")
        y4 = self._fresh("interp4")
        self._emit("Resize", [x4, "", "", sizes_c], [y4], name=l.name, **attrs)
        self.shapes[y4] = [1, in_c, oh, ow]
        self._squeeze0(y4, l.tops[0])

    def _op_padding(self, l: ParamLayer) -> None:
        top = l.get_int(0, 0)
        bottom = l.get_int(1, 0)
        left = l.get_int(2, 0)
        right = l.get_int(3, 0)
        ptype = l.get_int(4, 0)  # 0=constant, 1=replicate(edge), 2=reflect
        val = l.get_float(5, 0.0)
        per_ch = l.get_int(6, 0)
        front = l.get_int(7, 0)
        behind = l.get_int(8, 0)
        if per_ch > 0:
            _ = self.bin.load(per_ch, 1)
            raise NotImplementedError(f"Per-channel Padding not supported ({l.name})")

        x = self._resolve(l.bottoms[0])
        x_shp = self.shapes[x]
        mode = {0: "constant", 1: "edge", 2: "reflect"}[ptype]
        if len(x_shp) == 3:
            pads = [front, top, left, behind, bottom, right]
            out_shp = [x_shp[0] + front + behind, x_shp[1] + top + bottom, x_shp[2] + left + right]
        elif len(x_shp) == 2:
            pads = [top, left, bottom, right]
            out_shp = [x_shp[0] + top + bottom, x_shp[1] + left + right]
        elif len(x_shp) == 1:
            pads = [left, right]
            out_shp = [x_shp[0] + left + right]
        else:
            raise NotImplementedError(f"Padding on rank {len(x_shp)} ({l.name})")

        pads_c = self._const(np.array(pads, dtype=np.int64), "pad_p")
        out = l.tops[0]
        if mode == "constant":
            val_c = self._const(np.array(val, dtype=np.float32), "pad_v")
            self._emit("Pad", [x, pads_c, val_c], [out], name=l.name, mode="constant")
        else:
            self._emit("Pad", [x, pads_c], [out], name=l.name, mode=mode)
        self.shapes[out] = out_shp

    def _op_reduction(self, l: ParamLayer) -> None:
        op = l.get_int(0, 0)
        reduce_all = l.get_int(1, 1)
        coeff = l.get_float(2, 1.0)
        axes = l.get_array(3, is_float=False)
        keepdims = l.get_int(4, 0)

        x = self._resolve(l.bottoms[0])
        x_shp = self.shapes[x]
        if reduce_all or axes is None:
            norm_axes = list(range(len(x_shp)))
        else:
            norm_axes = [a if a >= 0 else len(x_shp) + a for a in axes]

        out = l.tops[0]
        if not reduce_all and len(norm_axes) == 0:
            if len(x_shp) == 1:
                # On 1D tensors, NCNN Reduction with empty axes reduces axis 0 to [1]
                norm_axes = [0]
                keepdims = 1
            else:
                # On >=2D tensors, NCNN Reduction with reduce_all=0 and empty axes does not reduce
                if coeff != 1.0:
                    cc = self._const(np.array(coeff, dtype=np.float32), "red_c")
                    self._emit("Mul", [x, cc], [out], name=l.name)
                    self.shapes[out] = list(x_shp)
                else:
                    self.alias[out] = x
                return

        op_map = {
            0: "ReduceSum",
            2: "ReduceSumSquare",
            3: "ReduceMean",
            4: "ReduceMax",
            5: "ReduceMin",
            6: "ReduceProd",
            7: "ReduceL1",
            8: "ReduceL2",
            9: "ReduceLogSum",
            10: "ReduceLogSumExp",
        }
        if op == 1:  # ASum = ReduceL1
            onnx_op = "ReduceL1"
        elif op in op_map:
            onnx_op = op_map[op]
        else:
            raise NotImplementedError(f"Reduction op={op} ({l.name})")

        out = l.tops[0]
        red_out = self._fresh("red_pre") if coeff != 1.0 else out
        if onnx_op == "ReduceSum":
            ax_c = self._const(np.array(norm_axes, dtype=np.int64), "red_ax")
            self._emit("ReduceSum", [x, ax_c], [red_out], name=l.name, keepdims=keepdims)
        else:
            self._emit(onnx_op, [x], [red_out], name=l.name, axes=norm_axes, keepdims=keepdims)

        if coeff != 1.0:
            cc = self._const(np.array(coeff, dtype=np.float32), "red_c")
            self._emit("Mul", [red_out, cc], [out])

        if keepdims:
            out_shp = [1 if i in norm_axes else d for i, d in enumerate(x_shp)]
        else:
            out_shp = [d for i, d in enumerate(x_shp) if i not in norm_axes]
        self.shapes[out] = out_shp


def convert_ncnn_to_onnx(
    param_path: str | pathlib.Path,
    bin_path: str | pathlib.Path,
    onnx_path: str | pathlib.Path,
    input_shapes: Optional[Dict[str, List[int]]] = None,
    output_names: Optional[List[str]] = None,
    add_batch: bool = True,
    check: bool = True,
) -> onnx.ModelProto:
    param_text = pathlib.Path(param_path).read_text(encoding="utf-8")
    bin_bytes = pathlib.Path(bin_path).read_bytes()
    conv = NCNN2ONNXConverter(
        param_text,
        bin_bytes,
        input_shapes=input_shapes,
        output_names=output_names,
        add_batch=add_batch,
    )
    model = conv.convert()

    onnx_path = pathlib.Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    if model.ByteSize() > EXTERNAL_DATA_THRESHOLD:
        onnx.save_model(
            model,
            str(onnx_path),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=onnx_path.name + ".data",
            size_threshold=1024,
        )
        if check:
            onnx.checker.check_model(str(onnx_path))
    else:
        onnx.save_model(model, str(onnx_path))
        if check:
            onnx.checker.check_model(model)
    return model


def _parse_input_shapes(specs: Sequence[str]) -> Dict[str, List[int]]:
    out: Dict[str, List[int]] = {}
    for s in specs:
        name, dims = s.split(":", 1)
        out[name] = [int(x) for x in dims.split(",") if x]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert NCNN (.param + .bin) to ONNX (Opset 17)")
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("param", help="Path to .param")
    ap.add_argument("bin", help="Path to .bin")
    ap.add_argument("onnx", help="Output .onnx path")
    ap.add_argument("--input-shape", action="append", default=[], help="Input shape name:1,3,H,W")
    ap.add_argument("--no-batch", action="store_true", help="Keep NCNN batch-less shapes at graph boundary")
    ap.add_argument("--no-check", action="store_true", help="Skip onnx.checker.check_model")
    args = ap.parse_args()

    convert_ncnn_to_onnx(
        args.param,
        args.bin,
        args.onnx,
        input_shapes=_parse_input_shapes(args.input_shape),
        add_batch=not args.no_batch,
        check=not args.no_check,
    )
    print(f"Converted {args.param} -> {args.onnx}")


if __name__ == "__main__":
    main()
