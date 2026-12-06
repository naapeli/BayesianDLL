"""Model graph visualization using probabilistic-programming conventions."""

from __future__ import annotations

from collections import defaultdict
import inspect
from numbers import Number

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
import networkx as nx
import torch


_NODE_STYLE = {
    "random": {"facecolor": "#FFFFFF", "edgecolor": "#333333"},
    "observed": {"facecolor": "#D3D3D3", "edgecolor": "#333333"},
    "deterministic": {"facecolor": "#FFFFFF", "edgecolor": "#333333"},
    "data": {"facecolor": "#EEEEEE", "edgecolor": "#333333"},
}

_PREC_ADD = 1
_PREC_MUL = 2
_PREC_UNARY = 3
_PREC_POW = 4
_PREC_ATOM = 5

_UNARY_BLOCK_FUNCS = {
    "Exp": "exp",
    "Log": "log",
    "Sigmoid": "sigmoid",
    "Tanh": "tanh",
    "Softplus": "softplus",
    "ReLU": "relu",
    "GELU": "gelu",
    "SiLU": "silu",
    "Softmax": "softmax",
    "Sum": "sum",
    "Transpose": "transpose",
    "LayerNorm": "layernorm",
}


def _visible_graph(model, include_data):
    nodes = [
        node
        for node, attributes in model.graph.nodes(data=True)
        if include_data or attributes.get("type") != "data"
    ]
    return model.graph.subgraph(nodes).copy()


def _layered_layout(graph, node_sizes=None):
    """Return a stable, top-to-bottom layout for a directed model graph."""
    if not graph:
        return {}

    try:
        order = list(nx.topological_sort(graph))
    except nx.NetworkXUnfeasible:
        # A model graph should be a DAG, but still draw one that was manually
        # modified so it can be diagnosed.
        order = list(graph.nodes)

    insertion_order = {node: index for index, node in enumerate(graph.nodes)}
    depth = {}
    for node in order:
        parent_depths = [depth[parent] for parent in graph.predecessors(node) if parent in depth]
        depth[node] = max(parent_depths, default=-1) + 1

    layers = defaultdict(list)
    for node in order:
        layers[depth[node]].append(node)

    positions = {}
    for layer_index in sorted(layers):
        nodes = layers[layer_index]

        def sort_key(node):
            parent_x = [positions[parent][0] for parent in graph.predecessors(node) if parent in positions]
            return (sum(parent_x) / len(parent_x) if parent_x else 0.0, insertion_order[node])

        nodes.sort(key=sort_key)
        min_spacing = 2.8
        if node_sizes is None or len(nodes) <= 1:
            start = -min_spacing * (len(nodes) - 1) / 2
            xs = [start + index * min_spacing for index in range(len(nodes))]
        else:
            xs = [0.0]
            for prev_node, curr_node in zip(nodes[:-1], nodes[1:]):
                gap = (node_sizes[prev_node][0] + node_sizes[curr_node][0]) / 2 + 0.65
                xs.append(xs[-1] + max(min_spacing, gap))
            center = 0.5 * (xs[0] + xs[-1])
            xs = [x - center for x in xs]
        for x, node in zip(xs, nodes):
            positions[node] = (x, -layer_index * 2.15)

    return positions


def _format_scalar(value):
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    v = float(value)
    if v == 0.0:
        return "0"
    return f"{v:.3g}"


def _is_zero(value):
    if isinstance(value, torch.Tensor):
        return value.numel() == 1 and float(value.item()) == 0.0
    if isinstance(value, Number) and not isinstance(value, bool):
        return float(value) == 0.0
    return False


def _is_one(value):
    if isinstance(value, torch.Tensor):
        return value.numel() == 1 and float(value.item()) == 1.0
    if isinstance(value, Number) and not isinstance(value, bool):
        return float(value) == 1.0
    return False


def _format_index_item(item, max_depth):
    if item is Ellipsis:
        return "..."
    if item is None:
        return "None"
    if isinstance(item, slice):
        start = "" if item.start is None else str(item.start)
        stop = "" if item.stop is None else str(item.stop)
        if item.step is None:
            return f"{start}:{stop}"
        return f"{start}:{stop}:{item.step}"
    text, _ = _format_operand(item, max_depth=max_depth)
    return text


def _wrap_prec(text, prec, min_prec):
    return f"({text})" if prec < min_prec else text


def _format_operand(value, *, max_depth=4):
    if getattr(value, "_auto_named", False) and max_depth > 0:
        expr = _deterministic_expr_with_prec(value, max_depth=max_depth - 1)
        if expr is not None:
            return expr
    if hasattr(value, "name") and isinstance(value.name, str):
        return value.name, _PREC_ATOM
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            scalar = value.item()
            text = _format_scalar(scalar)
            return text, (_PREC_UNARY if text.startswith("-") else _PREC_ATOM)
        shape = "×".join(str(size) for size in value.shape)
        return f"Tensor({shape})", _PREC_ATOM
    if isinstance(value, Number) and not isinstance(value, bool):
        text = _format_scalar(value)
        return text, (_PREC_UNARY if text.startswith("-") else _PREC_ATOM)
    return str(value), _PREC_ATOM


def _deterministic_expr_with_prec(parameter, *, max_depth=4):
    """Return ``(expression, precedence)`` for known deterministic blocks, else ``None``."""
    if parameter is None:
        return None
    cls_name = type(parameter).__name__
    args = getattr(parameter, "_args", None)

    if cls_name == "Add" and args:
        parts = [_wrap_prec(*_format_operand(a, max_depth=max_depth), _PREC_ADD) for a in args]
        return " + ".join(parts), _PREC_ADD

    if cls_name == "Subtract" and args and len(args) == 2:
        lhs = _wrap_prec(*_format_operand(args[0], max_depth=max_depth), _PREC_ADD)
        rhs = _wrap_prec(*_format_operand(args[1], max_depth=max_depth), _PREC_ADD + 1)
        return f"{lhs} - {rhs}", _PREC_ADD

    if cls_name == "Multiply" and args:
        if getattr(parameter, "_is_negation", False) and len(args) == 2:
            inner = _wrap_prec(*_format_operand(args[1], max_depth=max_depth), _PREC_UNARY)
            return f"-{inner}", _PREC_UNARY
        parts = [_wrap_prec(*_format_operand(a, max_depth=max_depth), _PREC_MUL) for a in args]
        return " * ".join(parts), _PREC_MUL

    if cls_name == "Divide" and args and len(args) == 2:
        lhs = _wrap_prec(*_format_operand(args[0], max_depth=max_depth), _PREC_MUL)
        rhs = _wrap_prec(*_format_operand(args[1], max_depth=max_depth), _PREC_MUL + 1)
        return f"{lhs} / {rhs}", _PREC_MUL

    if cls_name == "MatMul" and args and len(args) == 2:
        lhs = _wrap_prec(*_format_operand(args[0], max_depth=max_depth), _PREC_MUL)
        rhs = _wrap_prec(*_format_operand(args[1], max_depth=max_depth), _PREC_MUL + 1)
        return f"{lhs} @ {rhs}", _PREC_MUL

    if cls_name == "Power" and args and len(args) == 2:
        lhs = _wrap_prec(*_format_operand(args[0], max_depth=max_depth), _PREC_POW + 1)
        rhs = _wrap_prec(*_format_operand(args[1], max_depth=max_depth), _PREC_POW)
        return f"{lhs} ** {rhs}", _PREC_POW

    if cls_name == "Index" and args:
        base = _wrap_prec(*_format_operand(args[0], max_depth=max_depth), _PREC_ATOM)
        index = getattr(parameter, "index", None)
        if isinstance(index, tuple):
            idx_text = ", ".join(_format_index_item(item, max_depth) for item in index)
        else:
            idx_text = _format_index_item(index, max_depth)
        return f"{base}[{idx_text}]", _PREC_ATOM

    if cls_name == "Affine" and args and len(args) == 3:
        x_val, loc_val, scale_val = args
        x_text, x_prec = _format_operand(x_val, max_depth=max_depth)
        if _is_one(scale_val):
            scaled, scaled_prec = x_text, x_prec
        else:
            s_text = _wrap_prec(*_format_operand(scale_val, max_depth=max_depth), _PREC_MUL)
            scaled = f"{s_text} * {_wrap_prec(x_text, x_prec, _PREC_MUL)}"
            scaled_prec = _PREC_MUL
        if _is_zero(loc_val):
            return scaled, scaled_prec
        l_text = _wrap_prec(*_format_operand(loc_val, max_depth=max_depth), _PREC_ADD)
        return f"{l_text} + {scaled}", _PREC_ADD

    if cls_name == "Linear" and hasattr(parameter, "regression_inputs"):
        x_val = parameter.regression_inputs
        c_val = parameter.coefficients
        x_tensor = getattr(x_val, "constrained_value", x_val)
        c_tensor = getattr(c_val, "constrained_value", c_val)
        scalar_slope = (
            isinstance(x_tensor, torch.Tensor)
            and x_tensor.ndim <= 1
            and (
                (isinstance(c_tensor, torch.Tensor) and c_tensor.numel() == 1)
                or (isinstance(c_tensor, Number) and not isinstance(c_tensor, bool))
            )
        )
        op = "*" if scalar_slope else "@"
        x_text = _wrap_prec(*_format_operand(x_val, max_depth=max_depth), _PREC_MUL)
        c_text = _wrap_prec(*_format_operand(c_val, max_depth=max_depth), _PREC_MUL + 1)
        prod = f"{x_text} {op} {c_text}"
        if _is_zero(parameter.intercept):
            return prod, _PREC_MUL
        b_text = _wrap_prec(*_format_operand(parameter.intercept, max_depth=max_depth), _PREC_ADD)
        return f"{prod} + {b_text}", _PREC_ADD

    if cls_name in _UNARY_BLOCK_FUNCS:
        target = args[0] if args else getattr(parameter, "input", None)
        if target is not None:
            inner, _ = _format_operand(target, max_depth=max_depth)
            return f"{_UNARY_BLOCK_FUNCS[cls_name]}({inner})", _PREC_ATOM

    if cls_name == "Reshape" and args:
        inner, _ = _format_operand(args[0], max_depth=max_depth)
        return f"reshape({inner}, {parameter.shape})", _PREC_ATOM

    if cls_name in {"Concat", "Stack"} and args:
        items = ", ".join(_format_operand(a, max_depth=max_depth)[0] for a in args)
        return f"{cls_name.lower()}({items})", _PREC_ATOM

    if cls_name == "CholeskyCovariance" and args and len(args) == 2:
        l_text, _ = _format_operand(args[0], max_depth=max_depth)
        s_text, _ = _format_operand(args[1], max_depth=max_depth)
        return f"diag({s_text}) @ {l_text}", _PREC_MUL

    if cls_name == "CovarianceFromCholesky" and args:
        l_text, _ = _format_operand(args[0], max_depth=max_depth)
        return f"{l_text} @ {l_text}.T", _PREC_MUL

    if cls_name == "Elementwise" and args:
        fn = getattr(parameter, "fn", None)
        fn_name = getattr(fn, "__name__", "")
        if fn_name and fn_name != "<lambda>":
            items = ", ".join(_format_operand(a, max_depth=max_depth)[0] for a in args)
            return f"{fn_name}({items})", _PREC_ATOM

    return None


def _wrap_expression(expr, max_width=28):
    """Wrap a long expression onto two lines at a top-level binary operator."""
    if len(expr) <= max_width:
        return expr
    depth = 0
    candidates = []
    for i in range(1, len(expr) - 2):
        ch = expr[i]
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        elif depth == 0 and expr[i:i + 3] in {" + ", " - ", " * ", " / ", " @ "}:
            candidates.append(i)
    if not candidates:
        return expr
    mid = len(expr) / 2
    split = min(candidates, key=lambda idx: abs(idx - mid))
    return f"{expr[:split + 2].rstrip()}\n{expr[split + 3:].lstrip()}"


def _deterministic_expression(parameter):
    result = _deterministic_expr_with_prec(parameter)
    if result is None:
        return None
    return _wrap_expression(result[0])


_ATTR_ALIASES = {
    "covariance": "covariance_matrix",
}

_KEYWORD_PARAM_NAMES = frozenset({
    "logits",
    "scale_tril",
    "low",
    "high",
    "event_size",
    "init_mu",
    "init_sigma",
    "init_mean",
    "init_cov",
    "noise_variance",
    "noise_cov",
    "mean",
    "exog",
})


def _format_dist_value(value, *, depth=0):
    if getattr(value, "_auto_named", False):
        expr = _deterministic_expr_with_prec(value)
        if expr is not None:
            return expr[0]
    if hasattr(value, "name") and isinstance(value.name, str):
        return value.name
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return _format_scalar(value.item())
        if value.ndim == 1 and value.numel() <= 3:
            items = ", ".join(_format_scalar(v) for v in value.tolist())
            return f"[{items}]"
        shape = "×".join(str(size) for size in value.shape)
        return f"Tensor({shape})"
    if isinstance(value, Number) and not isinstance(value, bool):
        return _format_scalar(value)
    if isinstance(value, (list, tuple)):
        if len(value) <= 3:
            items = ", ".join(_format_dist_value(v, depth=depth + 1) for v in value)
            return f"[{items}]"
        return f"[{len(value)} items]"
    if hasattr(value, "log_pdf") and depth < 2:
        return _format_distribution(value, depth=depth + 1)
    if type(value).__module__.startswith("BayesianDLL."):
        return type(value).__name__
    return str(value)


def _wrap_call(text, max_width=28):
    """Wrap a long distribution call at a top-level comma."""
    if len(text) <= max_width or "(" not in text:
        return text
    open_idx = text.index("(")
    depth = 0
    candidates = []
    for i in range(open_idx + 1, len(text) - 1):
        ch = text[i]
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        elif depth == 0 and text[i:i + 2] == ", ":
            candidates.append(i)
    if not candidates:
        return text
    mid = len(text) / 2
    split = min(candidates, key=lambda idx: abs(idx - mid))
    return f"{text[:split + 1]}\n{text[split + 2:]}"


def _format_distribution(distribution, *, depth=0):
    name = type(distribution).__name__
    try:
        sig = inspect.signature(type(distribution).__init__)
    except (TypeError, ValueError):
        return name

    params = [
        p for p in sig.parameters.values()
        if p.name != "self"
        and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    attrs = vars(distribution) if hasattr(distribution, "__dict__") else {}
    is_complex = len(params) > 4
    formatted = []
    for param in params:
        if param.name == "name":
            continue
        attr_name = param.name
        if attr_name in attrs:
            value = attrs[attr_name]
        elif attr_name in _ATTR_ALIASES and _ATTR_ALIASES[attr_name] in attrs:
            value = attrs[_ATTR_ALIASES[attr_name]]
        elif f"_{attr_name}" in attrs:
            value = attrs[f"_{attr_name}"]
        else:
            continue
        if value is None:
            continue
        if callable(value) and not hasattr(value, "name") and not type(value).__module__.startswith("BayesianDLL."):
            continue
        is_node = hasattr(value, "name") and isinstance(value.name, str)
        if is_complex and not is_node and param.default is not inspect.Parameter.empty:
            try:
                if value == param.default:
                    continue
            except Exception:  # noqa: BLE001
                pass
            if isinstance(value, (bool, str)):
                continue
        val_str = _format_dist_value(value, depth=depth)
        use_kw = (param.name in _KEYWORD_PARAM_NAMES or is_complex) and param.default is not inspect.Parameter.empty
        formatted.append(f"{param.name}={val_str}" if use_kw else val_str)

    if not formatted:
        return name
    call = f"{name}({', '.join(formatted)})"
    return _wrap_call(call) if depth == 0 else call


def _distribution_name(model, node, node_type):
    if node_type == "random":
        parameter = model.params.get(node) or getattr(model, "enumerated_params", {}).get(node)
    elif node_type == "observed":
        parameter = model.observed_params.get(node)
    else:
        return None
    distribution = getattr(parameter, "distribution", None)
    return _format_distribution(distribution) if distribution is not None else None


def _data_shape(model, node):
    data = model.data.get(node)
    if data is None:
        return None
    shape = tuple(data.value.shape)
    return "scalar" if not shape else " × ".join(str(size) for size in shape)


def _plate_members(model, visible_nodes):
    members = defaultdict(list)
    sizes = {}
    collections = (model.params, getattr(model, "enumerated_params", {}), model.observed_params, model.deterministic_params)
    for collection in collections:
        for node, parameter in collection.items():
            if node not in visible_nodes:
                continue
            for plate in getattr(parameter, "plates", ()):
                members[plate.name].append(node)
                try:
                    sizes[plate.name] = plate.size
                except (IndexError, ValueError):
                    sizes[plate.name] = "?"
    return members, sizes


def _draw_plates(ax, model, positions, node_sizes):
    members, sizes = _plate_members(model, positions)
    # Larger groups are drawn first so nested/smaller plates remain legible.
    groups = sorted(members.items(), key=lambda item: len(set(item[1])), reverse=True)
    for level, (name, plate_nodes) in enumerate(groups):
        plate_nodes = list(dict.fromkeys(plate_nodes))
        if not plate_nodes:
            continue
        left = min(positions[node][0] - node_sizes[node][0] / 2 for node in plate_nodes)
        right = max(positions[node][0] + node_sizes[node][0] / 2 for node in plate_nodes)
        bottom = min(positions[node][1] - node_sizes[node][1] / 2 for node in plate_nodes)
        top = max(positions[node][1] + node_sizes[node][1] / 2 for node in plate_nodes)
        padding = 0.34 + 0.10 * level
        rectangle = FancyBboxPatch(
            (left - padding, bottom - padding),
            right - left + 2 * padding,
            top - bottom + 2 * padding,
            boxstyle="round,pad=0.02,rounding_size=0.13",
            facecolor="none",
            edgecolor="#666666",
            linewidth=1.0,
            linestyle="solid",
            zorder=0,
        )
        ax.add_patch(rectangle)
        ax.text(
            right + padding - 0.08,
            bottom - padding + 0.09,
            f"{name}  [{sizes.get(name, '?')}]",
            ha="right",
            va="bottom",
            color="#333333",
            fontsize=9,
            fontfamily="serif",
            zorder=1,
        )


def _node_subtitle(model, node, node_type):
    subtitle = _distribution_name(model, node, node_type)
    if node_type == "deterministic":
        parameter = model.deterministic_params.get(node)
        if parameter is not None and not getattr(parameter, "_auto_named", False):
            expr = _deterministic_expression(parameter)
            if expr is not None:
                return expr
        return "Deterministic"
    if node_type == "data":
        shape = _data_shape(model, node)
        return f"Data · {shape}" if shape else "Data"
    return subtitle


def _node_label(model, node, node_type, show_distributions):
    if node_type == "deterministic":
        parameter = model.deterministic_params.get(node)
        is_auto = getattr(parameter, "_auto_named", False)
        expr = _deterministic_expression(parameter) if parameter is not None else None
        if is_auto and expr is not None:
            return f"{expr}\nDeterministic" if show_distributions else expr
        if not show_distributions:
            return str(node)
        if expr is not None:
            return f"{node}\n=\n{expr}"
        return f"{node}\nDeterministic"

    if not show_distributions:
        return str(node)
    subtitle = _node_subtitle(model, node, node_type)
    return f"{node}\n~\n{subtitle}" if subtitle else str(node)


def plot_model(
    model,
    *,
    ax=None,
    include_data=True,
    show_distributions=True,
    show_plates=True,
    legend=False,
):
    """Plot a probabilistic model's dependency graph.

    Ellipses are stochastic variables, shaded ellipses are observations,
    square boxes are deterministic values, and rounded grey boxes are named
    data inputs. Set ``include_data=False`` for a compact generative view.

    Parameters
    ----------
    model : Model
        The model to visualize.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into. A new figure and axes are created when omitted.
    include_data : bool, default True
        Whether named ``Data`` inputs are included.
    show_distributions : bool, default True
        Add distribution names, deterministic expressions, and data shapes
        below node names.
    show_plates : bool, default True
        Draw boxes around nodes created in a ``plate`` context.
    legend : bool, default False
        Show a compact key for node types.

    Returns
    -------
    matplotlib.axes.Axes
        The axes containing the graph.
    """
    graph = _visible_graph(model, include_data)
    if not graph:
        if ax is None:
            _, ax = plt.subplots(figsize=(8.0, 5.2), layout="constrained")
        ax.text(
            0.5, 0.5, "Empty model", transform=ax.transAxes,
            ha="center", va="center", color="#555555", fontfamily="serif",
        )
        ax.set_axis_off()
        return ax

    node_labels = {}
    node_sizes = {}
    for node in graph.nodes:
        node_type = graph.nodes[node].get("type", "deterministic")
        label = _node_label(model, node, node_type, show_distributions)
        node_labels[node] = label
        lines = label.splitlines()
        longest_line = max((len(line) for line in lines), default=1)
        if node_type in {"random", "observed"}:
            width = max(1.55, 0.138 * longest_line + 1.05)
            height = 0.82 if len(lines) <= 1 else (1.38 if len(lines) <= 3 else 1.38 + 0.34 * (len(lines) - 3))
        else:
            width = max(1.42, 0.112 * longest_line + 0.72)
            if len(lines) <= 1:
                height = 0.78
            elif len(lines) == 2:
                height = 1.08
            elif len(lines) == 3:
                height = 1.30
            else:
                height = 1.30 + 0.24 * (len(lines) - 3)
        node_sizes[node] = (width, height)

    positions = _layered_layout(graph, node_sizes)

    left = min(positions[node][0] - node_sizes[node][0] / 2 for node in positions)
    right = max(positions[node][0] + node_sizes[node][0] / 2 for node in positions)
    bottom = min(positions[node][1] - node_sizes[node][1] / 2 for node in positions)
    top = max(positions[node][1] + node_sizes[node][1] / 2 for node in positions)
    x_span = (right - left) + 1.5
    y_span = (top - bottom) + 1.35

    if ax is None:
        fig_w = max(8.0, min(13.0, x_span * 0.92))
        fig_h = max(5.2, min(10.0, y_span * 0.72))
        _, ax = plt.subplots(figsize=(fig_w, fig_h), layout="constrained")

    patches = {}
    for node, (x, y) in positions.items():
        node_type = graph.nodes[node].get("type", "deterministic")
        width, height = node_sizes[node]
        style = _NODE_STYLE.get(node_type, _NODE_STYLE["deterministic"])

        if node_type in {"random", "observed"}:
            patch = Ellipse((x, y), width, height, linewidth=1.5, zorder=3, **style)
        else:
            patch = FancyBboxPatch(
                (x - width / 2, y - height / 2),
                width,
                height,
                boxstyle=(
                    "round,pad=0.02,rounding_size=0.13"
                    if node_type == "data" else "square,pad=0.02"
                ),
                linewidth=1.4,
                linestyle="solid",
                zorder=3,
                **style,
            )
        patches[node] = patch

    if show_plates:
        _draw_plates(ax, model, positions, node_sizes)

    for source, target in graph.edges:
        ax.add_patch(FancyArrowPatch(
            positions[source], positions[target],
            patchA=patches[source], patchB=patches[target],
            arrowstyle="-|>", mutation_scale=12, linewidth=1.15,
            color="#555555", connectionstyle="arc3,rad=0.0",
            shrinkA=3, shrinkB=3, zorder=2,
        ))

    fig_w_in, fig_h_in = ax.figure.get_size_inches()
    bbox = ax.get_position()
    ax_w_in = max(1.0, fig_w_in * bbox.width)
    ax_h_in = max(1.0, fig_h_in * bbox.height)
    inches_per_unit = min(ax_w_in / x_span, ax_h_in / y_span)
    node_fontsize = max(7.0, min(10.0, 10.0 * inches_per_unit / 0.68))

    for node, patch in patches.items():
        ax.add_patch(patch)
        x, y = positions[node]
        node_type = graph.nodes[node].get("type", "deterministic")
        label = node_labels[node]
        linespacing = 1.15 if node_type == "deterministic" and "\n=\n" not in label else 0.85
        ax.text(
            x, y, label,
            ha="center", va="center", fontsize=node_fontsize, fontweight="normal",
            fontfamily="serif", linespacing=linespacing, color="#222222", zorder=4,
        )

    ax.set_xlim(left - 0.75, right + 0.75)
    ax.set_ylim(bottom - 0.75, top + 0.60)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()

    if legend:
        node_types = {graph.nodes[node].get("type") for node in graph}
        labels = {
            "random": "Latent",
            "observed": "Observed",
            "deterministic": "Deterministic",
            "data": "Data",
        }
        handles = [
            Line2D(
                [], [], marker="o" if node_type in {"random", "observed"} else "s",
                linestyle="None", markersize=8,
                markerfacecolor=_NODE_STYLE[node_type]["facecolor"],
                markeredgecolor=_NODE_STYLE[node_type]["edgecolor"],
                label=labels[node_type],
            )
            for node_type in labels if node_type in node_types
        ]
        ax.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.015),
            ncols=max(1, len(handles)), frameon=False, fontsize=8.5,
            handletextpad=0.35, columnspacing=1.1,
        )

    return ax
