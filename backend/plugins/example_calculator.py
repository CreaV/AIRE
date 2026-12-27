"""Example hot-reloadable Python plugin demonstrating @tool rapid extension."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

from app.tools.registry import tool

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_SAFE_FUNCS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "abs": abs,
    "round": round,
    "pi": math.pi,
    "e": math.e,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_FUNCS and isinstance(_SAFE_FUNCS[node.id], float):
        return _SAFE_FUNCS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right)))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_eval_node(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
        fn = _SAFE_FUNCS[node.func.id]
        if callable(fn):
            args = [_eval_node(a) for a in node.args]
            return float(fn(*args))
    raise ValueError("不支持的数学表达式节点")


@tool(
    name="safe_calculator",
    description="安全计算数学公式与数值表达式（支持加减乘除、幂、sqrt/sin/cos/log/pi）。",
    require_confirm=False,
)
def safe_calculator(expression: str) -> dict[str, Any]:
    tree = ast.parse(expression.strip(), mode="eval")
    val = _eval_node(tree.body)
    return {"expression": expression, "result": round(val, 8)}
